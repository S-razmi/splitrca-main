"""Preprocess the 2020 AIOps challenge archives for SplitRCA.

The source dataset is a set of six-hour ZIP archives.  This adapter reads the
official fault metadata, extracts fixed five-minute normal/fault windows, and
writes SplitRCA's sequence HDF5 files without expanding the daily archives.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocess.traces import prep_trace_tt_ob
from utils.h5_io import save_sequence_h5

DATASET_NAME = "AIOPS-2020"
PHASE_NAME = "AIOPS"
WINDOW_SECONDS = 300
METRIC_LOOKBACK_SECONDS = 600
EXPECTED_FAULT_IDS = set(range(100, 170))
SOURCE_TIMEZONE = "Asia/Shanghai"

METRIC_SOURCES = {
    "os_linux.csv": "2操作系统指标.xlsx",
    "db_oracle_11g.csv": "2数据库指标.xlsx",
    "mw_redis.csv": "2中间件指标.xlsx",
    "dcos_docker.csv": "2DCOS指标.xlsx",
}
METRIC_DEFINITION_SHEETS = {
    "2DCOS指标.xlsx": {"DCOS-docker"},
}
TRACE_FILES = (
    "trace_csf.csv",
    "trace_osb.csv",
    "trace_remote_process.csv",
    "trace_fly_remote.csv",
    "trace_jdbc.csv",
    "trace_local.csv",
)
TRACE_FEATURES = (
    "trace-cp-contribution",
    "trace-cp-ratio",
    "trace-in-edge-cv",
    "trace-in-edge-p95",
    "trace-in-edge-reqcount",
    "trace-lat-cv",
    "trace-lat-mean",
    "trace-lat-p95",
    "trace-lat-p99",
    "trace-out-edge-cv",
    "trace-out-edge-p95",
    "trace-out-edge-reqcount",
    "trace-reqcount",
)
FAULT_TYPE_SLUGS = {
    "CPU fault": "cpu-fault",
    "db  close": "db-close",
    "db connection limit": "db-connection-limit",
    "network delay": "network-delay",
    "network loss": "network-loss",
}


@dataclass(frozen=True)
class FaultCase:
    fault_id: int
    root_cause: str
    fault_type: str
    inject_time: pd.Timestamp
    duration_seconds: int

    @property
    def start(self) -> pd.Timestamp:
        return self.inject_time - pd.Timedelta(seconds=WINDOW_SECONDS)

    @property
    def stop(self) -> pd.Timestamp:
        return self.inject_time + pd.Timedelta(seconds=self.duration_seconds)

    @property
    def metric_start(self) -> pd.Timestamp:
        return self.start - pd.Timedelta(seconds=METRIC_LOOKBACK_SECONDS)

    @property
    def source_day(self) -> str:
        return self.inject_time.tz_convert(SOURCE_TIMEZONE).strftime("%Y_%m_%d")


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}")
    return path


def _parse_duration(value: object) -> int:
    match = re.fullmatch(r"\s*(\d+)\s*min\s*", str(value))
    if match is None:
        raise ValueError(f"Unsupported fault duration {value!r}; expected '<n>min'")
    seconds = int(match.group(1)) * 60
    if seconds != WINDOW_SECONDS:
        raise ValueError(
            f"AIOps-2020 requires five-minute faults, got {value!r} ({seconds}s)"
        )
    return seconds


def _as_utc(series: pd.Series, label: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        bad = series[parsed.isna()].astype(str).tolist()[:5]
        raise ValueError(f"Invalid {label} timestamp(s): {bad}")
    if getattr(parsed.dt, "tz", None) is not None:
        raise ValueError(
            f"{label} timestamps must be naive {SOURCE_TIMEZONE} local times"
        )
    return parsed.dt.tz_localize(SOURCE_TIMEZONE).dt.tz_convert("UTC")


def _metadata_paths(source_root: Path) -> tuple[Path, Path, Path]:
    challenge = source_root / "AIOps挑战赛数据"
    release = challenge / "data_release_v3.5"
    _require_file(source_root / "故障整理（预赛）.csv", "fault mapping CSV")
    _require_file(release / "0故障说明.xlsx", "official fault workbook")
    _require_file(release / "1应用部署架构清单.xlsx", "deployment workbook")
    return challenge, release, source_root / "故障整理（预赛）.csv"


def load_fault_cases(
    source_root: Path, fault_ids: list[int] | None = None
) -> list[FaultCase]:
    """Load and cross-check the 70 official fault labels."""
    challenge, release, mapping_path = _metadata_paths(source_root)
    del challenge
    mapping = pd.read_csv(mapping_path)
    required = {"index", "name", "fault_desrcibtion", "start_time", "duration"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"Fault mapping CSV is missing columns: {sorted(missing)}")
    mapping = mapping[mapping["index"].isin(EXPECTED_FAULT_IDS)].copy()
    if set(mapping["index"].astype(int)) != EXPECTED_FAULT_IDS or len(mapping) != 70:
        raise ValueError(
            "Fault mapping CSV must contain every official ID 100-169 exactly once"
        )
    if mapping["index"].duplicated().any():
        raise ValueError("Fault mapping CSV contains duplicate official fault IDs")

    official = pd.read_excel(release / "0故障说明.xlsx", sheet_name="初赛故障时间01")
    official_required = {"fault_id", "start_time", "duration"}
    missing = official_required - set(official.columns)
    if missing:
        raise ValueError(
            f"Official fault workbook is missing columns: {sorted(missing)}"
        )
    if (
        set(official["fault_id"].astype(int)) != EXPECTED_FAULT_IDS
        or len(official) != 70
    ):
        raise ValueError(
            "Official fault workbook must contain every ID 100-169 exactly once"
        )

    mapping["fault_id"] = mapping["index"].astype(int)
    mapping["inject_time"] = _as_utc(mapping["start_time"], "mapping")
    official["fault_id"] = official["fault_id"].astype(int)
    official["inject_time"] = _as_utc(official["start_time"], "official")
    official_by_id = official.set_index("fault_id")
    for row in mapping.itertuples(index=False):
        expected = official_by_id.loc[row.fault_id]
        if row.inject_time != expected.inject_time:
            raise ValueError(
                f"Fault {row.fault_id} timestamp mismatch: mapping={row.inject_time}, "
                f"official={expected.inject_time}"
            )
        if _parse_duration(row.duration) != _parse_duration(expected.duration):
            raise ValueError(f"Fault {row.fault_id} duration mismatch")

    requested = EXPECTED_FAULT_IDS if fault_ids is None else set(fault_ids)
    invalid = requested - EXPECTED_FAULT_IDS
    if invalid:
        raise ValueError(f"--fault_ids contains non-official IDs: {sorted(invalid)}")
    if not requested:
        raise ValueError("--fault_ids must contain at least one fault ID")

    cases = []
    for row in mapping.sort_values("fault_id").itertuples(index=False):
        if row.fault_id not in requested:
            continue
        if row.fault_desrcibtion not in FAULT_TYPE_SLUGS:
            raise ValueError(
                f"Fault {row.fault_id} has unknown description {row.fault_desrcibtion!r}"
            )
        cases.append(
            FaultCase(
                fault_id=row.fault_id,
                root_cause=str(row.name),
                fault_type=FAULT_TYPE_SLUGS[row.fault_desrcibtion],
                inject_time=row.inject_time,
                duration_seconds=_parse_duration(row.duration),
            )
        )
    return cases


def load_node_inventory(source_root: Path) -> list[str]:
    """Return the fixed 55-node RCA axis from the deployment inventory."""
    _, release, _ = _metadata_paths(source_root)
    deployment = pd.read_excel(release / "1应用部署架构清单.xlsx")
    if "name" not in deployment.columns:
        raise ValueError("Deployment workbook is missing the 'name' column")
    names = deployment["name"].dropna().astype(str)
    nodes = sorted(
        name for name in names if name.startswith(("os_", "db_", "redis_", "docker_"))
    )
    if len(nodes) != 55 or len(nodes) != len(set(nodes)):
        raise ValueError(
            f"Deployment workbook must define 55 unique OS/DB/Redis/Docker nodes; got {len(nodes)}"
        )
    return nodes


def load_metric_feature_axis(source_root: Path) -> list[str]:
    """Read the declared metric names so every case uses one stable feature axis."""
    _, release, _ = _metadata_paths(source_root)
    names: set[str] = set()
    for workbook_name in sorted(set(METRIC_SOURCES.values())):
        workbook = _require_file(release / workbook_name, "metric definition workbook")
        excel = pd.ExcelFile(workbook)
        expected_sheets = METRIC_DEFINITION_SHEETS.get(workbook_name)
        if expected_sheets is not None:
            missing_sheets = expected_sheets - set(excel.sheet_names)
            if missing_sheets:
                raise ValueError(
                    f"{workbook.name} is missing required sheet(s): {sorted(missing_sheets)}"
                )
            sheets = sorted(expected_sheets)
        else:
            sheets = excel.sheet_names
        for sheet in sheets:
            frame = pd.read_excel(workbook, sheet_name=sheet)
            if "指标名称" not in frame.columns:
                raise ValueError(
                    f"{workbook.name}/{sheet} is missing the 指标名称 column"
                )
            for raw_name in frame["指标名称"].dropna().astype(str):
                name = raw_name.split("[", 1)[0].strip()
                if not name:
                    raise ValueError(f"Empty metric name in {workbook.name}/{sheet}")
                names.add(name)
    if not names:
        raise ValueError("Metric definition workbooks contain no metric names")
    return sorted(names)


def _member_path(day: str, category: str, filename: str) -> str:
    return f"{day}/{category}/{filename}"


def _require_zip_members(archive: zipfile.ZipFile, members: list[str]) -> None:
    available = set(archive.namelist())
    missing = [member for member in members if member not in available]
    if missing:
        raise ValueError(f"{archive.filename} is missing archive members: {missing}")


def _append_by_case(
    chunk: pd.DataFrame,
    cases: list[FaultCase],
    timestamp_column: str,
    target: dict[int, list[pd.DataFrame]],
    metric: bool,
) -> None:
    for case in cases:
        start = case.metric_start if metric else case.start
        mask = (chunk[timestamp_column] >= start) & (
            chunk[timestamp_column] < case.stop
        )
        if mask.any():
            target[case.fault_id].append(chunk.loc[mask].copy())


def _read_day_metrics(
    archive: zipfile.ZipFile,
    day: str,
    cases: list[FaultCase],
    nodes: set[str],
    declared_features: set[str],
) -> dict[int, list[pd.DataFrame]]:
    by_case = {case.fault_id: [] for case in cases}
    members = [_member_path(day, "平台指标", name) for name in METRIC_SOURCES]
    _require_zip_members(archive, members)
    for member in members:
        for chunk in pd.read_csv(
            archive.open(member),
            usecols=["name", "timestamp", "value", "cmdb_id"],
            chunksize=250_000,
        ):
            chunk["cmdb_id"] = chunk["cmdb_id"].astype(str)
            unknown_nodes = set(chunk["cmdb_id"].dropna()) - nodes
            if unknown_nodes:
                raise ValueError(
                    f"{member} contains nodes absent from deployment inventory: {sorted(unknown_nodes)}"
                )
            chunk["name"] = chunk["name"].astype(str)
            unknown_features = set(chunk["name"].dropna()) - declared_features
            if unknown_features:
                raise ValueError(
                    f"{member} contains undeclared metrics: {sorted(unknown_features)}"
                )
            chunk["value"] = pd.to_numeric(chunk["value"], errors="coerce")
            if chunk["value"].isna().any():
                raise ValueError(f"{member} contains non-numeric metric values")
            chunk["datetime"] = pd.to_datetime(
                pd.to_numeric(chunk["timestamp"], errors="raise"), unit="ms", utc=True
            ).dt.floor("1s")
            _append_by_case(
                chunk[["datetime", "cmdb_id", "name", "value"]],
                cases,
                "datetime",
                by_case,
                True,
            )
    return by_case


def _success_to_status(series: pd.Series, member: str) -> pd.Series:
    lowered = series.astype(str).str.strip().str.lower()
    invalid = ~lowered.isin({"true", "false"})
    if invalid.any():
        raise ValueError(
            f"{member} contains invalid success values: {sorted(lowered[invalid].unique())}"
        )
    return (~lowered.eq("true")).astype(float)


def _read_day_traces(
    archive: zipfile.ZipFile,
    day: str,
    cases: list[FaultCase],
    nodes: set[str],
) -> dict[int, list[pd.DataFrame]]:
    by_case = {case.fault_id: [] for case in cases}
    members = [_member_path(day, "调用链指标", name) for name in TRACE_FILES]
    _require_zip_members(archive, members)
    base_columns = [
        "callType",
        "startTime",
        "elapsedTime",
        "success",
        "traceId",
        "id",
        "pid",
        "cmdb_id",
    ]
    for member in members:
        is_jdbc = member.endswith("trace_jdbc.csv")
        extra = "dsName" if is_jdbc else "serviceName"
        for chunk in pd.read_csv(
            archive.open(member),
            usecols=base_columns + [extra],
            chunksize=250_000,
            dtype={"traceId": "string", "id": "string", "pid": "string"},
        ):

            chunk["source_node"] = chunk["cmdb_id"].astype(str).replace("nan", None)
            chunk["callee_node"] = (
                chunk[extra].astype(str) if is_jdbc else chunk["source_node"]
            )
            unknown_sources = set(chunk["source_node"].dropna()) - nodes
            if unknown_sources:
                raise ValueError(
                    f"{member} contains unknown CMDB nodes: {sorted(unknown_sources)}"
                )
            if is_jdbc:
                unknown_callees = set(chunk["callee_node"].dropna()) - nodes
                if unknown_callees:
                    raise ValueError(
                        f"{member} contains unknown database callees: {sorted(unknown_callees)}"
                    )
            chunk["startTimeMillis"] = pd.to_numeric(
                chunk["startTime"], errors="raise"
            ).astype("int64")
            chunk["datetime"] = pd.to_datetime(
                chunk["startTimeMillis"], unit="ms", utc=True
            )
            chunk["duration"] = pd.to_numeric(
                chunk["elapsedTime"], errors="raise"
            ).astype(float)
            chunk["statusCode"] = _success_to_status(chunk["success"], member)
            chunk["traceID"] = chunk["traceId"].astype("string")
            chunk["spanID"] = chunk["id"].astype("string")
            chunk["parentSpanID"] = (
                chunk["pid"].replace({"None": pd.NA, "": pd.NA}).astype("string")
            )
            chunk["serviceName"] = chunk["callee_node"]
            chunk["operationName"] = chunk["callType"].astype(str)
            kept = chunk[
                [
                    "traceID",
                    "spanID",
                    "serviceName",
                    "operationName",
                    "startTimeMillis",
                    "datetime",
                    "duration",
                    "statusCode",
                    "parentSpanID",
                    "callType",
                    "source_node",
                    "callee_node",
                ]
            ]
            _append_by_case(kept, cases, "datetime", by_case, False)
    return by_case


def _metric_tensor(
    rows: list[pd.DataFrame],
    case: FaultCase,
    nodes: list[str],
    metric_features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        raise ValueError(f"Fault {case.fault_id} contains no platform metric rows")
    frame = pd.concat(rows, ignore_index=True)
    history_index = pd.date_range(
        case.metric_start, case.stop, freq="1s", inclusive="left"
    )
    output_index = pd.date_range(case.start, case.stop, freq="1s", inclusive="left")
    tensor = np.zeros(
        (len(output_index), len(nodes), len(metric_features)), dtype=np.float32
    )
    mask = np.zeros((len(nodes), len(metric_features)), dtype=bool)
    feature_index = {name: idx for idx, name in enumerate(metric_features)}
    for node_idx, node in enumerate(nodes):
        node_rows = frame[frame["cmdb_id"] == node]
        if node_rows.empty:
            continue
        grouped = node_rows.groupby(["datetime", "name"], sort=True)["value"].mean()
        wide = (
            grouped.unstack("name").reindex(history_index).ffill().reindex(output_index)
        )
        for name in wide.columns:
            feat_idx = feature_index[name]
            tensor[:, node_idx, feat_idx] = (
                wide[name].fillna(0.0).to_numpy(dtype=np.float32)
            )
            mask[node_idx, feat_idx] = True
    return tensor, mask


def _canonical_trace(rows: list[pd.DataFrame], case: FaultCase) -> pd.DataFrame:
    if not rows:
        raise ValueError(f"Fault {case.fault_id} contains no trace rows")
    frame = pd.concat(rows, ignore_index=True)
    if frame["spanID"].isna().any():
        raise ValueError(f"Fault {case.fault_id} contains trace rows without span IDs")
    duplicates = frame["spanID"].duplicated(keep=False)
    if duplicates.any():
        duplicate_rows = frame.loc[duplicates].sort_values("spanID")
        conflicts = (
            duplicate_rows.groupby("spanID")[["traceID", "serviceName", "parentSpanID"]]
            .nunique(dropna=False)
            .max(axis=1)
        )
        if (conflicts > 1).any():
            raise ValueError(
                f"Fault {case.fault_id} contains conflicting duplicate span IDs"
            )
        frame = frame.drop_duplicates("spanID", keep="first")
    return frame


def _trace_tensor(
    frame: pd.DataFrame,
    case: FaultCase,
    nodes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    wide, _ = prep_trace_tt_ob(frame.copy(), input_freq="1s")
    output_index = pd.date_range(case.start, case.stop, freq="1s", inclusive="left")
    wide = wide.reindex(output_index).fillna(0.0)
    tensor = np.zeros(
        (len(output_index), len(nodes), len(TRACE_FEATURES)), dtype=np.float32
    )
    mask = np.zeros((len(nodes), len(TRACE_FEATURES)), dtype=bool)
    for node_idx, node in enumerate(nodes):
        for feat_idx, feature in enumerate(TRACE_FEATURES):
            column = f"{node}_{feature}"
            if column in wide.columns:
                tensor[:, node_idx, feat_idx] = wide[column].to_numpy(dtype=np.float32)
                mask[node_idx, feat_idx] = True
    return tensor, mask


def build_aiops_edge_table(
    frame: pd.DataFrame,
    case: FaultCase,
    nodes: set[str],
) -> pd.DataFrame:
    """Build per-call known-node edges with time relative to injection."""
    span_node = frame.set_index("spanID")["serviceName"]
    span_duration = frame.set_index("spanID")["duration"]
    span_start = frame.set_index("spanID")["startTimeMillis"]
    non_jdbc = frame[frame["callType"] != "JDBC"].copy()
    non_jdbc["caller"] = non_jdbc["parentSpanID"].map(span_node)
    cross = non_jdbc[
        non_jdbc["caller"].notna() & (non_jdbc["caller"] != non_jdbc["serviceName"])
    ].copy()
    child_counts = cross.groupby("parentSpanID")["spanID"].transform("size")
    if (child_counts > 1).any():
        dropped = int((child_counts > 1).sum())
        warnings.warn(
            f"Fault {case.fault_id}: dropping {dropped} ambiguous fan-out trace children",
            RuntimeWarning,
        )
        cross = cross[child_counts == 1].copy()
    cross["callee"] = cross["serviceName"]
    cross["kind"] = "call"
    cross["lat"] = cross["parentSpanID"].map(span_duration)
    cross["edge_start"] = cross["parentSpanID"].map(span_start)
    if cross[["lat", "edge_start"]].isna().any().any():
        raise ValueError(
            f"Fault {case.fault_id} contains unresolved cross-node parent spans"
        )

    jdbc = frame[frame["callType"] == "JDBC"].copy()
    jdbc["caller"] = jdbc["source_node"]
    jdbc["callee"] = jdbc["callee_node"]
    jdbc["kind"] = "db"
    jdbc["lat"] = jdbc["duration"]
    jdbc["edge_start"] = jdbc["startTimeMillis"]
    edges = pd.concat(
        [
            cross[["caller", "callee", "kind", "lat", "edge_start"]],
            jdbc[["caller", "callee", "kind", "lat", "edge_start"]],
        ],
        ignore_index=True,
    )
    edges = edges[edges["caller"].isin(nodes) & edges["callee"].isin(nodes)].copy()
    if edges.empty:
        raise ValueError(f"Fault {case.fault_id} contains no known-node trace edges")
    inject_ms = int(case.inject_time.timestamp() * 1000)
    edges["t"] = (edges["edge_start"].astype(np.int64) - inject_ms) / 1000.0
    edges = edges[["t", "caller", "callee", "kind", "lat"]]
    return edges.sort_values(["t", "caller", "callee", "kind"], ignore_index=True)


def _write_case(
    output_root: Path,
    case: FaultCase,
    nodes: list[str],
    metric_features: list[str],
    metric_rows: list[pd.DataFrame],
    trace_rows: list[pd.DataFrame],
    overwrite: bool,
) -> set[tuple[str, str, str]]:
    case_dir = output_root / case.fault_type / str(case.fault_id)
    sequence_path = case_dir / "sequence.h5"
    edge_path = case_dir / "trace_edges.parquet"
    # if case_dir.exists() and not overwrite:
    #     raise FileExistsError(
    #         f"Output already exists for fault {case.fault_id}: {case_dir}; pass --overwrite to replace it"
    #     )
    case_dir.mkdir(parents=True, exist_ok=True)
    metric_x, metric_mask = _metric_tensor(metric_rows, case, nodes, metric_features)
    trace_frame = _canonical_trace(trace_rows, case)
    trace_x, trace_mask = _trace_tensor(trace_frame, case, nodes)
    feature_names = list(TRACE_FEATURES) + metric_features
    x = np.concatenate([trace_x, metric_x], axis=2)
    node_feature_mask = np.concatenate([trace_mask, metric_mask], axis=1)
    if x.shape != (600, 55, len(feature_names)):
        raise ValueError(f"Fault {case.fault_id} produced invalid x shape {x.shape}")
    if node_feature_mask.shape != (55, len(feature_names)):
        raise ValueError(
            f"Fault {case.fault_id} produced invalid mask shape {node_feature_mask.shape}"
        )
    if not np.isfinite(x).all():
        raise ValueError(f"Fault {case.fault_id} produced non-finite features")
    if case.root_cause not in nodes:
        raise ValueError(
            f"Fault {case.fault_id} root cause {case.root_cause} is not in the node axis"
        )
    root_idx = nodes.index(case.root_cause)
    if not node_feature_mask[root_idx].any():
        raise ValueError(
            f"Fault {case.fault_id} root cause {case.root_cause} has no available features"
        )

    timestamps = np.arange(
        int(case.start.timestamp()), int(case.stop.timestamp()), dtype=np.float64
    )
    labels = (timestamps >= case.inject_time.timestamp()).astype(np.int8)
    if int((labels == 0).sum()) != 300 or int((labels == 1).sum()) != 300:
        raise ValueError(f"Fault {case.fault_id} did not produce a 300/300 label split")
    node_info = {node: [idx, 1.0] for idx, node in enumerate(nodes)}
    x_tensor = torch.from_numpy(x)
    mask_tensor = torch.from_numpy(node_feature_mask)
    graph_samples = [
        {
            "x": x_tensor[i],
            "label": int(labels[i]),
            "timestamp": float(timestamps[i]),
            "root_cause": case.root_cause,
            "fault_type": case.fault_type,
            "experiment": case.fault_type,
            "run": str(case.fault_id),
            "node_info": node_info,
            "feature_names": feature_names,
            "node_feature_mask": mask_tensor,
        }
        for i in range(600)
    ]
    sequence_tmp = case_dir / "sequence.h5.tmp"
    edge_tmp = case_dir / "trace_edges.parquet.tmp"
    save_sequence_h5(graph_samples, sequence_tmp)
    edges = build_aiops_edge_table(trace_frame, case, set(nodes))
    edges.to_parquet(edge_tmp, index=False)
    sequence_tmp.replace(sequence_path)
    edge_tmp.replace(edge_path)
    return {
        (row.caller, row.callee, row.kind)
        for row in edges[["caller", "callee", "kind"]]
        .drop_duplicates()
        .itertuples(index=False)
    }


def _small_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_fingerprint(path: Path, archive: zipfile.ZipFile) -> dict:
    members = sorted(
        (info.filename, info.CRC, info.file_size)
        for info in archive.infolist()
        if info.filename.endswith(".csv")
    )
    encoded = json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "member_crc_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def preprocess_aiops2020(
    datapath: Path,
    processed_dir: Path,
    input_freq: str,
    fault_ids: list[int] | None,
    overwrite: bool,
) -> Path:
    """Preprocess selected official cases and return the processed dataset root."""
    source_root = Path(datapath / "AIOps-2020")
    if not source_root.is_dir():
        raise NotADirectoryError(
            f"AIOps-2020 source directory not found: {source_root}"
        )
    if input_freq != "1s":
        raise ValueError(f"AIOps-2020 requires --input_freq 1s, got {input_freq!r}")
    challenge, release, mapping_path = _metadata_paths(source_root)
    cases = load_fault_cases(source_root, fault_ids)
    nodes = load_node_inventory(source_root)
    node_set = set(nodes)
    for case in cases:
        if case.root_cause not in node_set:
            raise ValueError(
                f"Fault {case.fault_id} root cause {case.root_cause!r} is absent from the 55-node inventory"
            )
    metric_features = load_metric_feature_axis(source_root)
    output_root = Path(processed_dir) / PHASE_NAME / DATASET_NAME
    # for case in cases:
    #     case_dir = output_root / case.fault_type / str(case.fault_id)
    #     if case_dir.exists() and not overwrite:
    #         raise FileExistsError(
    #             f"Output already exists for fault {case.fault_id}: {case_dir}; pass --overwrite to replace it"
    #         )

    cases_by_day: dict[str, list[FaultCase]] = {}
    for case in cases:
        day = case.source_day
        cases_by_day.setdefault(day, []).append(case)
    topology: set[tuple[str, str, str]] = set()
    archive_fingerprints = []
    for day, day_cases in sorted(cases_by_day.items()):
        ordered = sorted(day_cases, key=lambda case: case.start)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.stop > current.start:
                raise ValueError(
                    f"Fault windows overlap on {day}: {previous.fault_id} and {current.fault_id}"
                )
        archive_path = _require_file(
            challenge / f"{day}.zip", "daily telemetry archive"
        )
        print(f"AIOps-2020: reading {archive_path.name} for {len(ordered)} fault(s)")
        with zipfile.ZipFile(archive_path) as archive:
            archive_fingerprints.append(_archive_fingerprint(archive_path, archive))
            metric_rows = _read_day_metrics(
                archive, day, ordered, node_set, set(metric_features)
            )
            trace_rows = _read_day_traces(archive, day, ordered, node_set)
        for case in ordered:
            topology |= _write_case(
                output_root,
                case,
                nodes,
                metric_features,
                metric_rows[case.fault_id],
                trace_rows[case.fault_id],
                overwrite,
            )
            print(f"AIOps-2020: wrote fault {case.fault_id}")

    output_root.mkdir(parents=True, exist_ok=True)
    topology_path = output_root / "topology_edges.csv"
    topology_frame = pd.DataFrame(
        sorted(topology), columns=["caller", "callee", "kind"]
    )
    if topology_frame.empty:
        raise ValueError("AIOps-2020 preprocessing produced no topology edges")
    topology_frame.to_csv(topology_path, index=False)
    metadata_files = [
        mapping_path,
        release / "0故障说明.xlsx",
        release / "1应用部署架构清单.xlsx",
        *(release / name for name in sorted(set(METRIC_SOURCES.values()))),
    ]
    manifest = {
        "format_version": 1,
        "dataset": DATASET_NAME,
        "fault_ids": [case.fault_id for case in cases],
        "fault_types": sorted({case.fault_type for case in cases}),
        "split_grouping": "fault_type",
        "nodes": nodes,
        "feature_names": list(TRACE_FEATURES) + metric_features,
        "signals": {"metrics": True, "traces": True, "logs": False, "esb": False},
        "preprocessing": {
            "source_timezone": SOURCE_TIMEZONE,
            "duplicate_metric_aggregation": "mean",
            "metric_fill": "past-only-forward-fill-then-zero",
            "excluded_sources": ["container_001", "container_002", "osb_001"],
            "split_seed": 123,
            "train_ratio": 0.4,
            "expected_split_sizes": {"train": 28, "validation": 20, "test": 22},
        },
        "window": {
            "input_freq": input_freq,
            "normal_seconds": WINDOW_SECONDS,
            "fault_seconds": WINDOW_SECONDS,
            "interval": "[injection-300s,injection+300s)",
        },
        "trace_edges": "per-case trace_edges.parquet",
        "topology": topology_path.name,
        "source_metadata_sha256": {
            str(path.relative_to(source_root)): _small_file_sha256(path)
            for path in metadata_files
        },
        "archives": archive_fingerprints,
    }
    manifest_path = output_root / "dataset_manifest.json"
    manifest_tmp = output_root / "dataset_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    manifest_tmp.replace(manifest_path)
    return output_root
