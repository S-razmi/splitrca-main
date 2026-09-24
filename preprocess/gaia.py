"""Preprocess the GAIA MicroSS July 2021 memory-fault dataset for SplitRCA."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import torch

from preprocess.aiops2020 import TRACE_FEATURES
from preprocess.traces import prep_trace_tt_ob
from utils.h5_io import save_sequence_h5


DATASET_NAME = "GAIA"
PHASE_NAME = "GAIA"
SOURCE_MONTH = "2021-07"
SOURCE_TIMEZONE = "Asia/Shanghai"
INPUT_FREQ = "30s"
STEP_SECONDS = 30
NORMAL_SECONDS = 3600
FAULT_SECONDS = 600
SEQUENCE_STEPS = (NORMAL_SECONDS + FAULT_SECONDS) // STEP_SECONDS
NORMAL_STEPS = NORMAL_SECONDS // STEP_SECONDS
FAULT_STEPS = FAULT_SECONDS // STEP_SECONDS
MIN_TRACE_BINS_PER_CLASS = 10
RAW_METRIC_FEATURE_COUNT = 183
# Cumulative GAIA counters. They are converted to per-step increments because
# their absolute level only encodes container uptime, which drifts between the
# chronological splits. Each was verified to never decrease within any July
# case/node; a decrease (counter reset) rejects the case.
COUNTER_FEATURES = tuple(f"docker_cpu_core_{core}_ticks" for core in range(32)) + (
    "docker_cpu_kernel_ticks",
    "docker_cpu_system_ticks",
    "docker_cpu_user_ticks",
    "docker_memory_stats_pgfault",
    "docker_memory_stats_pgmajfault",
    "docker_memory_stats_pgpgin",
    "docker_memory_stats_pgpgout",
    "docker_network_inbound_bytes",
    "docker_network_inbound_packets",
    "docker_network_outbound_bytes",
    "docker_network_outbound_packets",
)
TOTAL_MEMORY_STATS_PREFIX = "docker_memory_stats_total_"
MEMORY_STATS_PREFIX = "docker_memory_stats_"
NORM_PCT_SUFFIX = "_norm_pct"
PCT_SUFFIX = "_pct"
NODES = (
    "dbservice1",
    "dbservice2",
    "logservice1",
    "logservice2",
    "mobservice1",
    "mobservice2",
    "redisservice1",
    "redisservice2",
    "webservice1",
    "webservice2",
)

INJECTION_RE = re.compile(r"\[([^]]+_anomalies)\]")
START_RE = re.compile(r"start at ([0-9-]+ [0-9:.]+)")
DURATION_RE = re.compile(r"lasts ([0-9.]+) seconds")
METRIC_MEMBER_RE = re.compile(
    r"metric/([^_]+)_([0-9.]+)_(.+)_(2021-[0-9]{2}-[0-9]{2})_"
    r"(2021-[0-9]{2}-[0-9]{2})\.csv"
)


@dataclass(frozen=True)
class GaiaEvent:
    event_id: str
    root_cause: str
    fault_type: str
    source_inject_time: datetime
    inject_time: datetime
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.source_inject_time.tzinfo is not None:
            raise ValueError("source_inject_time must be a naive GAIA wall time")
        if self.inject_time.tzinfo is None:
            raise ValueError("inject_time must be timezone-aware UTC")
        if self.inject_time.utcoffset() != timedelta(0):
            raise ValueError("inject_time must be normalized to UTC")

    @property
    def start(self) -> datetime:
        return self.inject_time - timedelta(seconds=NORMAL_SECONDS)

    @property
    def stop(self) -> datetime:
        return self.inject_time + timedelta(seconds=FAULT_SECONDS)

    @property
    def split(self) -> str:
        day = self.source_inject_time.day
        if day <= 12:
            return "train"
        if day <= 21:
            return "validation"
        return "test"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required GAIA {label} not found: {path}")
    return path


def _source_wall_time_to_utc(value: str, label: str) -> tuple[datetime, datetime]:
    """Parse a naive GAIA Asia/Shanghai wall time and normalize it to UTC."""
    try:
        source_time = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid GAIA {label} timestamp: {value!r}") from exc
    if source_time.tzinfo is not None:
        raise ValueError(
            f"GAIA {label} timestamp must be naive {SOURCE_TIMEZONE} wall time, "
            f"got {value!r}"
        )
    utc_time = source_time.replace(tzinfo=ZoneInfo(SOURCE_TIMEZONE)).astimezone(
        timezone.utc
    )
    return source_time, utc_time


def _source_timestamp_series_to_utc(
    series: pd.Series, label: str
) -> pd.Series:
    """Normalize a series of naive GAIA Asia/Shanghai timestamps to UTC."""
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        bad = series[parsed.isna()].astype(str).tolist()[:5]
        raise ValueError(f"Invalid GAIA {label} timestamp(s): {bad}")
    if getattr(parsed.dt, "tz", None) is not None:
        raise ValueError(
            f"GAIA {label} timestamps must be naive {SOURCE_TIMEZONE} wall times"
        )
    return parsed.dt.tz_localize(SOURCE_TIMEZONE).dt.tz_convert("UTC")


def _split_archive_parts(last_disk: Path, expected_last_part: int) -> list[Path]:
    stem = last_disk.with_suffix("")
    parts = [Path(f"{stem}.z{i:02d}") for i in range(1, expected_last_part + 1)]
    parts.append(last_disk)
    missing = [str(path) for path in parts if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"GAIA split archive is incomplete; missing: {missing}")
    return parts


def _extract_split_archive(
    last_disk: Path, expected_last_part: int, work_dir: Path, output_name: str
) -> tuple[Path, list[dict]]:
    parts = _split_archive_parts(last_disk, expected_last_part)
    fingerprint = [
        {"name": path.name, "size": path.stat().st_size, "sha256": _sha256(path)}
        for path in parts
    ]
    output = work_dir / output_name
    sidecar = work_dir / f"{output_name}.sources.json"
    if output.exists() or sidecar.exists():
        if not output.is_dir() or not sidecar.is_file():
            raise FileExistsError(
                f"Incomplete extracted GAIA archive state: {output}, {sidecar}"
            )
        recorded = json.loads(sidecar.read_text())
        if recorded != fingerprint:
            raise ValueError(
                f"Extracted archive {output} does not match current source parts"
            )
        return output, fingerprint

    seven_zip = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")
    if seven_zip is None:
        raise FileNotFoundError(
            "7-Zip is required to extract GAIA's multi-volume ZIP archives; "
            "install p7zip-full or provide 7z/7zz/7za on PATH"
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    result = subprocess.run(
        [seven_zip, "x", "-y", f"-o{output}", str(last_disk)],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        shutil.rmtree(output)
        raise RuntimeError(
            f"7-Zip failed to extract {last_disk} (exit {result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )
    sidecar.write_text(json.dumps(fingerprint, indent=2) + "\n")
    return output, fingerprint


def _parse_run_records(run_zip: Path) -> tuple[list[GaiaEvent], list[dict]]:
    events: list[GaiaEvent] = []
    rejected: list[dict] = []
    with zipfile.ZipFile(run_zip) as archive:
        member = "run/run_table_2021-07.csv"
        if member not in archive.namelist():
            raise FileNotFoundError(f"{run_zip} does not contain {member}")
        stream = io.TextIOWrapper(
            archive.open(member), encoding="utf-8-sig", newline=""
        )
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {"datetime", "service", "message"}:
            raise ValueError(f"Unexpected GAIA July run schema: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=2):
            message = row["message"]
            type_match = INJECTION_RE.search(message)
            if type_match is None:
                continue
            start_match = START_RE.search(message)
            duration_match = DURATION_RE.search(message)
            if start_match is None or duration_match is None:
                rejected.append(
                    {
                        "event_id": "",
                        "stage": "metadata",
                        "reason": "unparseable injection",
                        "row": row_number,
                    }
                )
                continue
            source_inject_time, inject_time = _source_wall_time_to_utc(
                start_match.group(1), "injection"
            )
            duration = float(duration_match.group(1))
            fault_type = type_match.group(1)
            root = row["service"]
            event_id = f"{source_inject_time.strftime('%Y%m%dT%H%M%S%f')}_{root}"
            if root not in NODES:
                rejected.append(
                    {
                        "event_id": event_id,
                        "stage": "metadata",
                        "reason": f"unknown root service {root}",
                        "row": row_number,
                    }
                )
                continue
            if fault_type == "memory_anomalies":
                valid_duration = duration == FAULT_SECONDS
            elif fault_type == "cpu_anomalies":
                valid_duration = 2.0 <= duration <= 4.0
            else:
                valid_duration = False
            if not valid_duration:
                rejected.append(
                    {
                        "event_id": event_id,
                        "stage": "metadata",
                        "reason": f"invalid {fault_type} duration {duration}",
                        "row": row_number,
                    }
                )
                continue
            events.append(
                GaiaEvent(
                    event_id,
                    root,
                    fault_type,
                    source_inject_time,
                    inject_time,
                    duration,
                )
            )

    if len({event.event_id for event in events}) != len(events):
        raise ValueError("GAIA injection records produce duplicate event IDs")
    return sorted(events, key=lambda event: event.inject_time), rejected


def select_cases(
    run_zip: Path, case_ids: list[str] | None
) -> tuple[list[GaiaEvent], list[dict]]:
    all_valid, rejected = _parse_run_records(run_zip)
    memory = [event for event in all_valid if event.fault_type == "memory_anomalies"]
    selected = []
    for event in memory:
        conflict = next(
            (
                other
                for other in all_valid
                if other.event_id != event.event_id
                and event.start
                < other.inject_time + timedelta(seconds=other.duration_seconds)
                and other.inject_time < event.stop
            ),
            None,
        )
        if conflict is not None:
            rejected.append(
                {
                    "event_id": event.event_id,
                    "stage": "selection",
                    "reason": f"overlaps {conflict.event_id}",
                    "row": "",
                }
            )
        else:
            selected.append(event)
    if case_ids is not None:
        requested = set(case_ids)
        known = {event.event_id for event in selected}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Requested GAIA case IDs are not eligible: {unknown}")
        selected = [event for event in selected if event.event_id in requested]
    if not selected:
        raise ValueError("GAIA selection produced no eligible July memory cases")
    return selected, rejected


def _duplicate_metric_features(feature_names: list[str]) -> dict[str, str]:
    """Map every redundant GAIA metric to the retained metric it duplicates.

    ``docker_memory_stats_total_X`` equals ``docker_memory_stats_X``, and
    ``X_norm_pct`` is ``X_pct`` divided by the container's constant core count,
    so after per-run normalization neither carries additional information.
    """
    available = set(feature_names)
    duplicates = {}
    for feature in feature_names:
        if feature.startswith(TOTAL_MEMORY_STATS_PREFIX):
            kept = MEMORY_STATS_PREFIX + feature[len(TOTAL_MEMORY_STATS_PREFIX) :]
        elif feature.endswith(NORM_PCT_SUFFIX):
            kept = feature[: -len(NORM_PCT_SUFFIX)] + PCT_SUFFIX
        else:
            continue
        if kept not in available:
            raise ValueError(
                f"GAIA duplicate metric {feature} has no retained partner {kept}"
            )
        duplicates[feature] = kept
    return duplicates


def _load_metrics(
    metric_dir: Path, cases: list[GaiaEvent]
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict], dict[str, str]]:
    """Bin, fill, and validate the July service metrics of every case.

    Returns metric values [C, SEQUENCE_STEPS, N, F], complete-series masks
    [C, N, F], retained feature names, rejected case rows, and the dropped
    duplicate metrics ({dropped: retained}). Values of masked cells are
    placeholders that no model reads.
    """
    node_index = {node: idx for idx, node in enumerate(NODES)}
    step_ms = STEP_SECONDS * 1000
    # One leading bin before each case window so that the counter increment of
    # the first output step is observed rather than invented.
    metric_steps = SEQUENCE_STEPS + 1
    starts = np.array(
        [event.start.timestamp() * 1000 - step_ms for event in cases], dtype=np.float64
    )
    stops = np.array([event.stop.timestamp() * 1000 for event in cases])
    order = np.argsort(starts)
    starts, stops = starts[order], stops[order]
    ordered_case_indices = np.asarray(order)
    # Adjacent extended windows may overlap by less than one step; a sample may
    # then belong to two cases, but never to three.
    if len(starts) > 2 and np.any(starts[2:] < stops[:-2]):
        raise ValueError("GAIA metric windows overlap across more than two cases")
    rejected: list[dict] = []
    metric_root = metric_dir / "metric"
    if not metric_root.is_dir():
        raise NotADirectoryError(
            f"Extracted GAIA metric directory not found: {metric_root}"
        )
    member_entries = []
    raw_feature_set = set()
    for path in metric_root.glob("*.csv"):
        match = METRIC_MEMBER_RE.fullmatch(f"metric/{path.name}")
        if match is None:
            continue
        service, _ip, feature, start, _stop = match.groups()
        if service in NODES and start.startswith(SOURCE_MONTH):
            member_entries.append((path, service, feature))
            raw_feature_set.add(feature)
    if len(raw_feature_set) != RAW_METRIC_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RAW_METRIC_FEATURE_COUNT} GAIA July service metric features, "
            f"got {len(raw_feature_set)}"
        )
    duplicates = _duplicate_metric_features(sorted(raw_feature_set))
    feature_names = sorted(raw_feature_set - set(duplicates))
    missing_counters = sorted(set(COUNTER_FEATURES) - set(feature_names))
    if missing_counters:
        raise ValueError(f"GAIA counter features not found: {missing_counters}")
    member_entries = [entry for entry in member_entries if entry[2] not in duplicates]
    print(
        f"GAIA: dropped {len(duplicates)} duplicate metrics; "
        f"{len(feature_names)} retained, {len(COUNTER_FEATURES)} as counter increments"
    )
    feature_index = {feature: idx for idx, feature in enumerate(feature_names)}
    sums = np.zeros(
        (len(cases), metric_steps, len(NODES), len(feature_names)), dtype=np.float64
    )
    counts = np.zeros(sums.shape, dtype=np.uint16)
    print(f"GAIA: scanning {len(member_entries)} July service metric files")
    for member_number, (member, service, feature) in enumerate(member_entries, start=1):
        reader = pd.read_csv(member, chunksize=100_000)
        node_idx = node_index[service]
        feature_idx = feature_index[feature]
        for chunk in reader:
            if set(chunk.columns) != {"timestamp", "value"}:
                raise ValueError(
                    f"Unexpected metric schema in {member}: {list(chunk.columns)}"
                )
            timestamps = pd.to_numeric(chunk["timestamp"], errors="raise").to_numpy(
                dtype=np.int64
            )
            values = pd.to_numeric(chunk["value"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            latest = np.searchsorted(starts, timestamps, side="right") - 1
            for positions in (latest, latest - 1):
                safe = np.maximum(positions, 0)
                valid = (positions >= 0) & np.isfinite(values)
                valid &= timestamps >= starts[safe]
                valid &= timestamps < stops[safe]
                if not valid.any():
                    continue
                selected = positions[valid]
                case_idx = ordered_case_indices[selected]
                buckets = (
                    (timestamps[valid] - starts[selected]) // step_ms
                ).astype(int)
                np.add.at(
                    sums, (case_idx, buckets, node_idx, feature_idx), values[valid]
                )
                np.add.at(counts, (case_idx, buckets, node_idx, feature_idx), 1)
        if member_number % 500 == 0 or member_number == len(member_entries):
            print(f"GAIA: scanned {member_number}/{len(member_entries)} metric files")

    metric_x = np.divide(
        sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0
    )
    # Causal forward fill limited to one bin: only an originally observed
    # previous bin may fill an empty bin.
    previous = metric_x[:, :-1].copy()
    current = metric_x[:, 1:]
    fill = np.isnan(current) & ~np.isnan(previous)
    current[fill] = previous[fill]
    masks = ~np.isnan(metric_x).any(axis=1)

    counter_idx = [feature_index[feature] for feature in COUNTER_FEATURES]
    increments = np.diff(metric_x[..., counter_idx], axis=1)
    output_x = metric_x[:, 1:].copy()
    output_x[..., counter_idx] = increments

    # A metric seen complete for a node in any selected case is expected for
    # that node in every case; anything less is a collection outage.
    expected = masks.any(axis=0)
    for case_idx, event in enumerate(cases):
        missing = expected & ~masks[case_idx]
        if missing.any():
            per_node = {
                NODES[node]: int(missing[node].sum())
                for node in range(len(NODES))
                if missing[node].any()
            }
            rejected.append(
                {
                    "event_id": event.event_id,
                    "stage": "metrics",
                    "reason": f"incomplete metrics (missing count per node): {per_node}",
                    "row": "",
                }
            )
        decreasing = (increments[case_idx] < 0).any(axis=0) & masks[case_idx][
            :, counter_idx
        ]
        if decreasing.any():
            pairs = [
                f"{NODES[node]}:{COUNTER_FEATURES[k]}"
                for node, k in zip(*np.nonzero(decreasing))
            ]
            rejected.append(
                {
                    "event_id": event.event_id,
                    "stage": "metrics",
                    "reason": f"counter decreased: {pairs}",
                    "row": "",
                }
            )
    output_x[~masks[:, None, :, :].repeat(SEQUENCE_STEPS, axis=1)] = 0.0
    return output_x.astype(np.float32), masks, feature_names, rejected, duplicates


def _stream_trace_partitions(
    trace_dir: Path, work_dir: Path, cases: list[GaiaEvent]
) -> dict[int, Path]:
    starts_ns = np.array(
        [int(event.start.timestamp() * 1e9) for event in cases], dtype=np.int64
    )
    stops_ns = np.array(
        [int(event.stop.timestamp() * 1e9) for event in cases], dtype=np.int64
    )
    order = np.argsort(starts_ns)
    starts_ns, stops_ns = starts_ns[order], stops_ns[order]
    ordered_case_indices = np.asarray(order)
    partition_dir = work_dir / "trace_partitions"
    if partition_dir.exists():
        shutil.rmtree(partition_dir)
    partition_dir.mkdir(parents=True)
    writers: dict[int, pq.ParquetWriter] = {}
    paths: dict[int, Path] = {}
    columns = [
        "trace_id",
        "span_id",
        "parent_id",
        "service_name",
        "start_time",
        "end_time",
        "status_code",
    ]
    try:
        trace_root = trace_dir / "trace"
        if not trace_root.is_dir():
            raise NotADirectoryError(
                f"Extracted GAIA trace directory not found: {trace_root}"
            )
        members = sorted(trace_root.glob("trace_table_*_2021-07.csv"))
        if len(members) != len(NODES):
            raise ValueError(
                f"Expected {len(NODES)} GAIA July trace files, got {len(members)}"
            )
        for member in members:
            print(f"GAIA: scanning trace file {member.name}")
            reader = pa_csv.open_csv(
                member,
                read_options=pa_csv.ReadOptions(use_threads=False, block_size=16 << 20),
                convert_options=pa_csv.ConvertOptions(
                    include_columns=columns,
                    column_types={
                        "trace_id": pa.string(),
                        "span_id": pa.string(),
                        "parent_id": pa.string(),
                        "service_name": pa.string(),
                        "start_time": pa.timestamp("ns"),
                        "end_time": pa.timestamp("ns"),
                        "status_code": pa.int64(),
                    },
                    strings_can_be_null=True,
                ),
            )
            for batch in reader:
                frame = pd.DataFrame(batch.to_pydict())
                starts = _source_timestamp_series_to_utc(
                    frame["start_time"], f"trace start in {member.name}"
                )
                valid_time = np.ones(len(starts), dtype=bool)
                timestamp_ns = starts.astype("int64").to_numpy()
                positions = np.searchsorted(starts_ns, timestamp_ns, side="right") - 1
                valid = valid_time & (positions >= 0)
                valid &= np.where(
                    valid, timestamp_ns < stops_ns[np.maximum(positions, 0)], False
                )
                if not valid.any():
                    continue
                selected = frame.loc[valid].copy()
                selected["case_index"] = ordered_case_indices[positions[valid]]
                day_values = selected["case_index"].map(
                    lambda index: cases[index].source_inject_time.day
                )
                for day, group in selected.groupby(day_values):
                    table = pa.Table.from_pandas(group, preserve_index=False)
                    if day not in writers:
                        path = partition_dir / f"day_{int(day):02d}.parquet"
                        paths[int(day)] = path
                        writers[int(day)] = pq.ParquetWriter(
                            path, table.schema, compression="zstd"
                        )
                    writers[int(day)].write_table(table)
    finally:
        for writer in writers.values():
            writer.close()
    return paths


def _trace_for_case(
    frame: pd.DataFrame, event: GaiaEvent
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    frame = frame.copy()
    frame["datetime"] = _source_timestamp_series_to_utc(
        frame["start_time"], f"trace start for {event.event_id}"
    )
    ends = _source_timestamp_series_to_utc(
        frame["end_time"], f"trace end for {event.event_id}"
    )
    frame["duration"] = (ends - frame["datetime"]).dt.total_seconds() * 1000.0
    if (frame["duration"] < 0).any():
        raise ValueError(f"{event.event_id}: trace contains negative durations")
    frame = frame.rename(
        columns={
            "trace_id": "traceID",
            "span_id": "spanID",
            "parent_id": "parentSpanID",
            "service_name": "serviceName",
            "status_code": "statusCode",
        }
    )
    frame = frame[frame["serviceName"].isin(NODES)].copy()
    frame["raw_datetime"] = frame["datetime"]
    synthetic_origin = pd.Timestamp("2000-01-01", tz="UTC")
    relative = (frame["datetime"] - pd.Timestamp(event.inject_time)).dt.total_seconds()
    buckets = np.floor(relative / STEP_SECONDS).astype(int)
    observed_buckets = set(buckets.tolist())
    normal_bins = sum(-NORMAL_STEPS <= bucket < 0 for bucket in observed_buckets)
    fault_bins = sum(0 <= bucket < FAULT_STEPS for bucket in observed_buckets)
    if normal_bins < MIN_TRACE_BINS_PER_CLASS or fault_bins < MIN_TRACE_BINS_PER_CLASS:
        raise ValueError(
            f"{event.event_id}: insufficient trace coverage; normal_bins={normal_bins}, "
            f"fault_bins={fault_bins}, requires {MIN_TRACE_BINS_PER_CLASS} each"
        )
    frame["datetime"] = synthetic_origin + pd.to_timedelta(
        buckets * STEP_SECONDS, unit="s"
    )
    wide, _ = prep_trace_tt_ob(frame, input_freq=INPUT_FREQ, smooth_span=5)
    output_index = pd.date_range(
        synthetic_origin - pd.Timedelta(seconds=NORMAL_SECONDS),
        synthetic_origin + pd.Timedelta(seconds=FAULT_SECONDS),
        freq=INPUT_FREQ,
        inclusive="left",
    )
    wide = wide.reindex(output_index).fillna(0.0)
    trace_x = np.zeros(
        (SEQUENCE_STEPS, len(NODES), len(TRACE_FEATURES)), dtype=np.float32
    )
    trace_mask = np.zeros((len(NODES), len(TRACE_FEATURES)), dtype=bool)
    for node_idx, node in enumerate(NODES):
        for feature_idx, feature in enumerate(TRACE_FEATURES):
            column = f"{node}_{feature}"
            if column in wide.columns:
                trace_x[:, node_idx, feature_idx] = wide[column].to_numpy(
                    dtype=np.float32
                )
                trace_mask[node_idx, feature_idx] = True

    span_service = frame.drop_duplicates("spanID").set_index("spanID")["serviceName"]
    span_duration = frame.drop_duplicates("spanID").set_index("spanID")["duration"]
    children = frame.copy()
    children["caller"] = children["parentSpanID"].map(span_service)
    children = children[
        children["caller"].notna() & (children["caller"] != children["serviceName"])
    ].copy()
    child_counts = children.groupby("parentSpanID")["spanID"].transform("size")
    if (child_counts > 1).any():
        dropped = int((child_counts > 1).sum())
        warnings.warn(
            f"{event.event_id}: dropping {dropped} cross-service children with "
            "ambiguous shared parent latency",
            RuntimeWarning,
        )
        children = children[child_counts == 1].copy()
    children["callee"] = children["serviceName"]
    children["kind"] = "call"
    children["lat"] = children["parentSpanID"].map(span_duration)
    children["t"] = (
        (children["raw_datetime"] - pd.Timestamp(event.inject_time))
        .dt.total_seconds()
        .astype(float)
    )
    edges = children[["t", "caller", "callee", "kind", "lat"]].dropna()
    edges = edges.sort_values(["t", "caller", "callee"], ignore_index=True)
    if edges.empty:
        raise ValueError(f"{event.event_id}: no resolved cross-service trace edges")
    return trace_x, trace_mask, edges


def _write_case(
    output_root: Path,
    event: GaiaEvent,
    metric_x: np.ndarray,
    metric_mask: np.ndarray,
    metric_features: list[str],
    trace_frame: pd.DataFrame,
    overwrite: bool,
) -> set[tuple[str, str, str]]:
    case_dir = output_root / event.fault_type / event.event_id
    if case_dir.exists() and not overwrite:
        raise FileExistsError(
            f"GAIA output exists for {event.event_id}; pass --overwrite"
        )
    trace_x, trace_mask, edges = _trace_for_case(trace_frame, event)
    x = np.concatenate([trace_x, metric_x], axis=2)
    mask = np.concatenate([trace_mask, metric_mask], axis=1)
    feature_names = list(TRACE_FEATURES) + metric_features
    expected_shape = (SEQUENCE_STEPS, len(NODES), len(feature_names))
    if x.shape != expected_shape:
        raise ValueError(
            f"{event.event_id}: expected x shape {expected_shape}, got {x.shape}"
        )
    if not np.isfinite(x).all():
        raise ValueError(f"{event.event_id}: non-finite output features")
    timestamps = event.start.timestamp() + np.arange(SEQUENCE_STEPS) * STEP_SECONDS
    labels = np.concatenate(
        [np.zeros(NORMAL_STEPS, dtype=np.int8), np.ones(FAULT_STEPS, dtype=np.int8)]
    )
    node_info = {node: [idx, 1.0] for idx, node in enumerate(NODES)}
    case_dir.mkdir(parents=True, exist_ok=True)
    x_tensor = torch.from_numpy(x)
    mask_tensor = torch.from_numpy(mask)
    samples = [
        {
            "x": x_tensor[i],
            "label": int(labels[i]),
            "timestamp": float(timestamps[i]),
            "root_cause": event.root_cause,
            "fault_type": event.fault_type,
            "experiment": event.fault_type,
            "run": event.event_id,
            "node_info": node_info,
            "feature_names": feature_names,
            "node_feature_mask": mask_tensor,
        }
        for i in range(SEQUENCE_STEPS)
    ]
    sequence_tmp = case_dir / "sequence.h5.tmp"
    edges_tmp = case_dir / "trace_edges.parquet.tmp"
    save_sequence_h5(samples, sequence_tmp)
    edges.to_parquet(edges_tmp, index=False)
    sequence_tmp.replace(case_dir / "sequence.h5")
    edges_tmp.replace(case_dir / "trace_edges.parquet")
    return set(edges[["caller", "callee", "kind"]].itertuples(index=False, name=None))


def preprocess_gaia(
    source_root: Path,
    work_dir: Path,
    processed_dir: Path,
    input_freq: str,
    case_ids: list[str] | None,
    overwrite: bool,
) -> Path:
    source_root = Path(source_root)
    work_dir = Path(work_dir)
    if not source_root.is_dir():
        raise NotADirectoryError(f"GAIA source directory not found: {source_root}")
    if input_freq != INPUT_FREQ:
        raise ValueError(f"GAIA requires --input_freq {INPUT_FREQ}, got {input_freq!r}")
    micro = source_root / "MicroSS"
    run_zip = _require_file(micro / "run" / "run.zip", "run archive")
    cases, rejected = select_cases(run_zip, case_ids)
    output_root = Path(processed_dir) / PHASE_NAME / DATASET_NAME
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"GAIA output root already exists: {output_root}; pass --overwrite"
            )
    metric_dir, metric_sources = _extract_split_archive(
        _require_file(micro / "metric" / "metric_split.zip", "metric archive"),
        34,
        work_dir,
        "metric_extracted",
    )
    trace_dir, trace_sources = _extract_split_archive(
        _require_file(micro / "trace" / "trace_split.zip", "trace archive"),
        31,
        work_dir,
        "trace_extracted",
    )
    (
        metric_x,
        metric_masks,
        metric_features,
        metric_rejected,
        duplicate_metrics,
    ) = _load_metrics(metric_dir, cases)
    rejected.extend(metric_rejected)
    rejected_ids = {row["event_id"] for row in metric_rejected}
    accepted_indices = [
        idx for idx, event in enumerate(cases) if event.event_id not in rejected_ids
    ]
    accepted = [cases[idx] for idx in accepted_indices]
    if not accepted:
        raise ValueError("All selected GAIA cases failed metric coverage validation")
    partitions = _stream_trace_partitions(trace_dir, work_dir, accepted)
    if output_root.exists():
        shutil.rmtree(output_root)
    topology: set[tuple[str, str, str]] = set()
    written: list[GaiaEvent] = []
    by_day: dict[int, pd.DataFrame] = {
        day: pd.read_parquet(path) for day, path in partitions.items()
    }
    for accepted_idx, event in enumerate(accepted):
        day_frame = by_day.get(event.source_inject_time.day)
        try:
            if day_frame is None:
                raise ValueError(
                    f"{event.event_id}: no trace partition for injection day"
                )
            trace_frame = day_frame[day_frame["case_index"] == accepted_idx].drop(
                columns="case_index"
            )
            original_idx = cases.index(event)
            topology |= _write_case(
                output_root,
                event,
                metric_x[original_idx],
                metric_masks[original_idx],
                metric_features,
                trace_frame,
                overwrite,
            )
            written.append(event)
            print(f"GAIA: wrote {event.event_id}")
        except Exception as exc:
            rejected.append(
                {
                    "event_id": event.event_id,
                    "stage": "trace/output",
                    "reason": str(exc),
                    "row": "",
                }
            )
            print(f"GAIA: rejected {event.event_id}: {exc}")
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected, columns=["event_id", "stage", "reason", "row"]).to_csv(
        output_root / "rejected_cases.csv", index=False
    )
    if not written:
        raise ValueError(
            f"GAIA preprocessing wrote no cases; see {output_root / 'rejected_cases.csv'}"
        )
    topology_frame = pd.DataFrame(
        sorted(topology), columns=["caller", "callee", "kind"]
    )
    if topology_frame.empty:
        raise ValueError("GAIA preprocessing produced an empty topology")
    topology_frame.to_csv(output_root / "topology_edges.csv", index=False)
    manifest = {
        "format_version": 1,
        "dataset": DATASET_NAME,
        "source_month": SOURCE_MONTH,
        "source_timezone": SOURCE_TIMEZONE,
        "normalized_timezone": "UTC",
        "input_freq": INPUT_FREQ,
        "window": {
            "normal_seconds": NORMAL_SECONDS,
            "fault_seconds": FAULT_SECONDS,
            "interval": "[injection-3600s,injection+600s)",
        },
        "nodes": list(NODES),
        "feature_names": list(TRACE_FEATURES) + metric_features,
        "signals": {"metrics": True, "traces": True, "logs": False},
        "metric_fill": "mean-per-bin; causal-forward-fill-limit-1; incomplete-node-features-masked",
        "metric_completeness": (
            "a case is rejected when any node lacks a complete metric that is "
            "complete for that node in another selected case"
        ),
        "metric_counter_increments": list(COUNTER_FEATURES),
        "dropped_duplicate_metrics": duplicate_metrics,
        "minimum_trace_bins_per_class": MIN_TRACE_BINS_PER_CLASS,
        "cases": [
            {
                "event_id": event.event_id,
                "root_cause": event.root_cause,
                "fault_type": event.fault_type,
                "inject_time": event.inject_time.isoformat(),
                "split": event.split,
            }
            for event in written
        ],
        "archives": {"metric": metric_sources, "trace": trace_sources},
        "topology": "topology_edges.csv",
        "trace_edges": "per-case trace_edges.parquet",
    }
    manifest_tmp = output_root / "dataset_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_tmp.replace(output_root / "dataset_manifest.json")
    return output_root
