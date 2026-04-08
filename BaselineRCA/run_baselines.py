"""
run_baselines.py
================
Evaluate baseline RCA models (BARO, CIRCA, PDiagnose) against all
sequence.pkl files found in the processed data directory.

Usage
-----
  python BaselineRCA/run_baselines.py [options]

Options
-------
  --processed_dir  Path to the preprocessed data root (default: processed_data)
  --data_dir       Path to the raw data root used by PDiagnose (default: data)
  --outbase        Base output directory (default: outputs)
  --data_group     One or more dataset group names, e.g. RE2-OB RE2-SS RE2-TT
                   Use 'all' to run every group found under processed_dir.
  --models         Space-separated list of models to run (default: baro circa pdiagnose).
                   Choices: baro circa pdiagnose

Notes
-----
  - RCD is excluded: causallearn.utils.PCUtils.SkeletonDiscovery.local_skeleton_discovery
    is not available in the installed version of causallearn.
  - CIRCA uses causallearn's PC algorithm which may crash (segfault) due to
    near-singular correlation matrices. It is run in a subprocess with a timeout
    to prevent a single fault from aborting the whole evaluation.
"""

import sys
import os
import pickle
import argparse
import warnings
import logging
import traceback
import multiprocessing as mp
import signal
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# Suppress causallearn and sklearn warnings globally
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

# ─── Import path setup ───────────────────────────────────────────────────────
# Works whether invoked from repo root (python BaselineRCA/run_baselines.py)
# or from inside BaselineRCA/ (python run_baselines.py)
_HERE = Path(__file__).resolve().parent  # .../BaselineRCA/
_ROOT = _HERE.parent  # .../fedrca/
# Insert repo root first so `utils.misc` resolves to fedrca/utils/misc.py,
# not the local BaselineRCA/utils/ which shadows it when inserted at 0.
# Insert in reverse order: _HERE at 0 first, then _ROOT at 0 → _ROOT ends up first
for _p in [str(_HERE), str(_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Force non-interactive matplotlib backend before any model imports that may
# trigger matplotlib (causalrca / scipy / networkx).  Must happen before the
# first `import matplotlib` anywhere in the process.
import matplotlib

matplotlib.use("Agg")

from utils.misc import get_fault_type_splits
from BaselineRCA.models.baro import baro
from BaselineRCA.models.pdiagnose import pdiagnose
from BaselineRCA.models.microcause import microcause
from BaselineRCA.models.causalrca import causalrca
from BaselineRCA.models.circa import circa

# ─────────────────────────────────────────────────────────────────────────────
# Feature-category helpers
# ─────────────────────────────────────────────────────────────────────────────

# Feature names/prefixes that belong to log or trace signals — excluded when
# building the "metric" DataFrame that BARO/CIRCA consume.
_NON_METRIC = (
    "log_volume",
    "template_entropy",
    "num_templates",
    "trace",  # covers "trace" (single feature in SS) and "trace-*" (OB/TT)
)


def _is_metric_feature(name: str) -> bool:
    """Return True for purely metric/infra features (no trace or log signals)."""
    for prefix in _NON_METRIC:
        if name == prefix or name.startswith(prefix):
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# sequence.pkl helpers
# ─────────────────────────────────────────────────────────────────────────────


def load_pkl(pkl_path: Path):
    """Load and return a sequence.pkl list."""
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def aggregate_nodes(metric_list):
    """
    Convert ranked metric list → ranked unique nodes

    Strategy:
    - Earlier metrics = higher importance
    - Score = inverse rank (higher is better)
    - Aggregate scores per node
    """

    node_scores = defaultdict(float)

    for rank, metric in enumerate(metric_list):
        if metric == "time":
            continue

        # Extract node (service name)
        node = metric.split("_")[0]

        # Higher rank → higher score
        score = 1 / (rank + 1)

        node_scores[node] += score

    # Sort nodes by score (descending)
    ranked_nodes = sorted(node_scores.items(), key=lambda x: x[1], reverse=True)

    return [node for node, _ in ranked_nodes]


def sequence_to_metric_df(sequence: list) -> pd.DataFrame:
    """Convert a sequence list into a wide-format metric DataFrame.

    Columns: ``time``, then ``{service}_{feature}`` for every
    (service-node, metric-feature) pair.

    One row per 15-second window; ordered by timestamp.
    """
    import torch

    if not sequence:
        return pd.DataFrame()

    item0 = sequence[0]
    node_info = item0["node_info"]  # {name: [idx, is_service]}
    feat_names = item0["feature_names"]

    # Only service nodes (is_service == 1.0) — excludes k8s host nodes
    services = {
        name: info[0] for name, info in node_info.items() if float(info[1]) == 1.0
    }

    # Metric feature positions (exclude trace-* and log-derived features)
    metric_feat_idx = [
        (i, fname) for i, fname in enumerate(feat_names) if _is_metric_feature(fname)
    ]

    rows = []
    for item in sequence:
        x = item["x"]
        ts = item["timestamp"]
        row = {"time": float(ts)}

        x_np = x.numpy() if hasattr(x, "numpy") else np.array(x)

        for svc_name, svc_idx in services.items():
            for feat_idx, feat_name in metric_feat_idx:
                col = f"{svc_name}_{feat_name}"
                row[col] = float(x_np[svc_idx, feat_idx])

        rows.append(row)

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    return df


def get_inject_time(sequence: list) -> float:
    """Return unix timestamp of the first anomalous window."""
    for item in sequence:
        if item.get("label", 0) == 1:
            return float(item["timestamp"])
    # Fallback: use slightly-past-midpoint
    timestamps = [item["timestamp"] for item in sequence]
    return float(np.percentile(timestamps, 60))


def extract_root_cause(sequence: list) -> str:
    return sequence[0].get("root_cause", "")


def extract_dataset_meta(sequence: list):
    item0 = sequence[0]
    return item0.get("experiment", ""), str(item0.get("run", ""))


# ─────────────────────────────────────────────────────────────────────────────
# Service-name normalisation
# ─────────────────────────────────────────────────────────────────────────────


def _col_to_service(col: str) -> str:
    """Strip metric suffix: 'checkoutservice_cpu' → 'checkoutservice'."""
    parts = col.split("_")
    return "_".join(parts[:-1]) if len(parts) >= 2 else col


def normalise_ranks(ranks: list, known_services: set) -> list:
    """Map column-name ranks (e.g. 'svc_cpu') to plain service names."""
    seen, result = [], []
    for r in ranks:
        svc = r if r in known_services else _col_to_service(r)
        if svc not in seen:
            seen.append(svc)
            result.append(svc)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PDiagnose raw-data loader
# ─────────────────────────────────────────────────────────────────────────────


def _guess_dataset_type(dataset_name: str) -> str:
    upper = dataset_name.upper()
    if "SS" in upper:
        return "SS"
    if "TT" in upper:
        return "TT"
    return "OB"


def load_raw_for_pdiagnose(raw_fault_run_dir: Path, dataset_type: str):
    """Load raw CSVs for PDiagnose.

    Returns (metric_df, log_df, span_df, inject_time).
    span_df is None for SS datasets or when traces.csv is absent.
    Any component can be None if the file doesn't exist.
    """
    d = raw_fault_run_dir

    # inject_time
    it_path = d / "inject_time.txt"
    if not it_path.exists():
        return None, None, None, None
    with open(it_path) as f:
        inject_time = int(f.readline().strip())

    # metrics
    metrics_path = d / "simple_metrics.csv"
    metric_df = pd.read_csv(metrics_path) if metrics_path.exists() else None

    # logs
    logs_path = d / "logs.csv"
    log_df = pd.read_csv(logs_path) if logs_path.exists() else pd.DataFrame()

    # traces (OB / TT only).
    # Only load the 5 columns pdiagnose needs — traceID/spanID/statusCode/etc.
    # are not used and loading all 11 columns on ~365K-row files causes OOM.
    _TRACE_COLS = [
        "startTime",
        "duration",
        "serviceName",
        "methodName",
        "operationName",
    ]
    span_df = None
    if dataset_type.upper() in ("OB", "TT"):
        traces_path = d / "traces.csv"
        if traces_path.exists():
            # Read only needed columns; gracefully skip any that are absent
            header = pd.read_csv(traces_path, nrows=0).columns.tolist()
            usecols = [c for c in _TRACE_COLS if c in header]
            span_df = pd.read_csv(traces_path, usecols=usecols)
            if "methodName" in span_df.columns and "operationName" in span_df.columns:
                span_df["methodName"] = span_df["methodName"].fillna(
                    span_df["operationName"]
                )
            if "methodName" in span_df.columns:
                span_df["operation"] = (
                    span_df["serviceName"].astype(str)
                    + "_"
                    + span_df["methodName"].astype(str)
                )

    return metric_df, log_df, span_df, inject_time


# ─────────────────────────────────────────────────────────────────────────────
# CIRCA subprocess wrapper (guards against segfaults in causallearn's C ext)
# ─────────────────────────────────────────────────────────────────────────────


def _circa_worker(queue, metric_df_pkl, inject_time):
    """Run CIRCA inside a separate process and put the result in queue."""
    import pickle as _pkl
    import warnings as _w

    _w.filterwarnings("ignore")

    # Re-add path inside subprocess
    _root = Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from models.circa import circa

    metric_df = _pkl.loads(metric_df_pkl)
    try:
        # IMPORTANT: pass data as positional so rca_wrapper's fallback
        # (args[0]) is populated correctly.
        out = circa(metric_df, inject_time=inject_time, dataset="ob")
        queue.put(("ok", out))
    except Exception as e:
        queue.put(("err", str(e)))


def run_circa_safe(metric_df: pd.DataFrame, inject_time: float, timeout: int = 120):
    """Run CIRCA in an isolated subprocess, returning ranks or [] on failure."""
    import pickle as _pkl

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    serialised = _pkl.dumps(metric_df)

    proc = ctx.Process(target=_circa_worker, args=(q, serialised, inject_time))
    proc.start()
    proc.join(timeout)

    if proc.is_alive():
        proc.terminate()
        proc.join(2)
        raise TimeoutError(f"CIRCA timed out after {timeout}s")

    if proc.exitcode != 0:
        raise RuntimeError(
            f"CIRCA subprocess exited with code {proc.exitcode} (likely segfault)"
        )

    if q.empty():
        raise RuntimeError("CIRCA subprocess produced no output")

    status, payload = q.get_nowait()
    if status == "err":
        raise RuntimeError(f"CIRCA raised: {payload}")
    return payload


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation metric helpers
# ─────────────────────────────────────────────────────────────────────────────


def acc_at_k(ranks: list, ground_truth: str, k: int) -> int:
    return int(ground_truth in ranks[:k])


def avg_at_5(ranks: list, ground_truth: str) -> float:
    return float(np.mean([acc_at_k(ranks, ground_truth, k) for k in range(1, 6)]))


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample runner
# ─────────────────────────────────────────────────────────────────────────────


def run_sample(
    pkl_path: Path,
    dataset_name: str,
    dataset_type: str,
    raw_data_root: Path,
    models_to_run: list,
    logger,
    epochs: int = 100,
    k_max_iter: int = 10,
    split: str = "test",
) -> list:
    """Evaluate all enabled models on one sequence.pkl.

    Returns a list of result dicts, one per (model, sample).
    """
    logger.info(f"Loading {pkl_path} ...")
    try:
        sequence = load_pkl(pkl_path)
    except Exception as e:
        logger.error(f"  Failed to load {pkl_path}: {e}")
        return []

    if not sequence:
        logger.warning(f"  Empty sequence: {pkl_path}")
        return []

    # ── Metadata ──────────────────────────────────────────────────────────
    try:
        root_cause = extract_root_cause(sequence)
        experiment, run_id = extract_dataset_meta(sequence)
        node_info = sequence[0]["node_info"]
        known_svcs = {name for name, info in node_info.items() if float(info[1]) == 1.0}
        inject_time = get_inject_time(sequence)
    except Exception:
        logger.error(
            f"  Failed to extract metadata from {pkl_path}:\n{traceback.format_exc()}"
        )
        return []

    logger.info(
        f"[{dataset_name}] Fault: {experiment} | Run: {run_id} | "
        f"Root Cause: {root_cause} | Inject: {inject_time}"
    )

    # ── Shared metric DataFrame (BARO, CIRCA) ─────────────────────────────
    metric_df = sequence_to_metric_df(sequence)
    if metric_df.empty or "time" not in metric_df.columns:
        logger.warning("  Could not build metric DataFrame — skipping sample.")
        return []

    # Drop constant columns (identical value across all rows) — they cause
    # singular matrices inside causallearn and add no signal to BARO either.
    non_time = [c for c in metric_df.columns if c != "time"]
    varying = [c for c in non_time if metric_df[c].nunique() > 1]
    metric_df = metric_df[["time"] + varying]
    if not varying:
        logger.warning("  All metric columns are constant — skipping sample.")
        return []

    results = []

    def _make_row(model_name, ranks):
        row = {
            "dataset": dataset_name,
            "fault_type": experiment,
            "run": run_id,
            "root_cause": root_cause,
            "split": split,
            "model": model_name,
            "ac1": acc_at_k(ranks, root_cause, 1),
            "ac3": acc_at_k(ranks, root_cause, 3),
            "ac5": acc_at_k(ranks, root_cause, 5),
            "avg5": avg_at_5(ranks, root_cause),
        }
        for i in range(1, 11):
            row[f"pred_{i}"] = ranks[i - 1] if len(ranks) >= i else ""
        return row

    # ── BARO ──────────────────────────────────────────────────────────────
    if "baro" in models_to_run:
        try:
            out = baro(data=metric_df, inject_time=inject_time, dataset="mm-ob")
            ranks = normalise_ranks(out.get("ranks", []), known_svcs)
            row = _make_row("baro", ranks)
            results.append(row)
            logger.info(
                f"  -> BARO     | Pred: {row['pred_1']} | "
                f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
            )
        except Exception:
            logger.warning(f"  -> BARO FAILED:\n{traceback.format_exc()}")

    # ── CIRCA ─────────────────────────────────────────────────────────────
    if "circa" in models_to_run:
        try:
            out = run_circa_safe(metric_df, inject_time, timeout=120)
            ranks = normalise_ranks(out.get("ranks", []), known_svcs)
            row = _make_row("circa", ranks)
            results.append(row)
            logger.info(
                f"  -> CIRCA    | Pred: {row['pred_1']} | "
                f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
            )
        except TimeoutError:
            logger.warning("  -> CIRCA TIMED OUT (skipping sample)")
        except Exception:
            logger.warning(f"  -> CIRCA FAILED:\n{traceback.format_exc()}")
    # ── PDiagnose ─────────────────────────────────────────────────────────
    if "pdiagnose" in models_to_run:
        try:
            # Try to locate raw data: data/<DATASET>/<fault>/<run>/
            raw_dir = raw_data_root / dataset_name / experiment / run_id
            if not raw_dir.exists():
                # Some paths need the platform suffix (RE2-OB) rather than the
                # phase name (RE2); the data/ symlink already resolves to RCAEVAL/
                raw_dir = raw_data_root / dataset_name.upper() / experiment / run_id

            if raw_dir.exists():
                raw_metric, raw_log, raw_span, raw_inject = load_raw_for_pdiagnose(
                    raw_dir, dataset_type
                )
                eff_inject = raw_inject if raw_inject is not None else inject_time
                eff_metric = raw_metric if raw_metric is not None else metric_df
                eff_log = raw_log
                eff_span = raw_span
            else:
                logger.warning(
                    f"  PDiagnose: raw dir not found ({raw_dir}). "
                    "Falling back to pkl metrics (no log/trace scoring)."
                )
                eff_metric = metric_df
                eff_log = None
                eff_span = None
                eff_inject = inject_time

            out = pdiagnose(
                metric_df=eff_metric,
                log_df=eff_log,
                span_df=eff_span,
                inject_time=eff_inject,
                dataset=dataset_type,
            )
            ranks = out.get("ranks", [])
            row = _make_row("pdiagnose", ranks)
            results.append(row)
            logger.info(
                f"  -> PDIAGNOSE| Pred: {row['pred_1']} | "
                f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
            )
        except Exception:
            logger.warning(f"  -> PDIAGNOSE FAILED:\n{traceback.format_exc()}")
    if "microcause" in models_to_run:
        try:
            sli = None
            if "my-sock-shop" in dataset_name or "fse-ss" in dataset_name:
                sli = "front-end_cpu"
                if f"{root_cause}_latency" in metric_df:
                    sli = f"{root_cause}_latency"
            elif "sock-shop" in dataset_name:
                sli = "front-end_cpu"
                if f"{root_cause}_lat_90" in metric_df:
                    sli = f"{root_cause}_lat_90"
            elif (
                "train-ticket" in dataset_name
                or "fse-tt" in dataset_name
                or "RE2-TT" in dataset_name
            ):
                sli = "ts-ui-dashboard_latency"
                if f"{root_cause}_latency" in metric_df:
                    sli = f"{root_cause}_latency"
            elif (
                "online-boutique" in dataset_name
                or "fse-ob" in dataset_name
                or "RE2-OB" in dataset_name
                or "RE2-SS" in dataset_name
            ):
                sli = "frontend_istio-latency-50"
                if f"{root_cause}_latency" in metric_df:
                    sli = f"{root_cause}_latency"
                elif "frontend_1" in metric_df:
                    sli = "frontend_1"
            else:
                raise ValueError("SLI not implemented")

            mc_out = microcause(data=metric_df, inject_time=inject_time, sli=sli)
            mc_ranks = mc_out if isinstance(mc_out, list) else mc_out.get("ranks", [])
            mc_ranks = normalise_ranks(mc_ranks, known_svcs)
            row = _make_row("microcause", mc_ranks)
            results.append(row)
            logger.info(
                f"  -> MICROCAUSE| Pred: {row['pred_1']} | "
                f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
            )
        except Exception:
            logger.warning(f"  -> microcause FAILED:\n{traceback.format_exc()}")
    if "causalrca" in models_to_run:
        try:
            crca_out = causalrca(
                data=metric_df,
                inject_time=inject_time,
                dataset=dataset_name,
                epochs=epochs,
                k_max_iter=k_max_iter,
            )
            crca_ranks = aggregate_nodes(crca_out["ranks"])
            row = _make_row("causalrca", crca_ranks)
            results.append(row)
            logger.info(
                f"  -> CausalRCA | Pred: {row['pred_1']} | "
                f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
            )
        except Exception:
            logger.warning(f"  -> causalrca FAILED:\n{traceback.format_exc()}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Dataset discovery
# ─────────────────────────────────────────────────────────────────────────────


def find_pkl_files(group_dir: Path) -> list:
    """Return sorted sequence.pkl paths under <group_dir>/<fault>/<run>/."""
    pkls = []
    for fault_dir in sorted(group_dir.iterdir()):
        if not fault_dir.is_dir():
            continue
        for run_dir in sorted(fault_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            pkl = run_dir / "sequence.pkl"
            if pkl.exists():
                pkls.append(pkl)
    return pkls


# ─────────────────────────────────────────────────────────────────────────────
# Train / val / test split  (uses get_fault_type_splits from utils/misc.py)
# ─────────────────────────────────────────────────────────────────────────────


class _PklDatasetAdapter:
    """Minimal adapter so get_fault_type_splits can operate on a pkl file list.

    get_fault_type_splits only reads ds.fault_ids (list of experiment names).
    fault_id = pkl.parent.parent.name  (e.g. 'checkoutservice_cpu')
    """

    def __init__(self, pkl_files: list):
        self.pkl_files = pkl_files
        self.fault_ids = [p.parent.parent.name for p in pkl_files]


def split_pkl_files(pkl_files: list, seed: int = 42, train_ratio: float = 0.2):
    """Return a dict mapping each Path → 'train' | 'val' | 'test'.

    Uses the same get_fault_type_splits from utils/misc.py so the split is
    identical to the one used by the main training pipeline.
    """
    adapter = _PklDatasetAdapter(pkl_files)
    train_sub, val_sub, test_sub = get_fault_type_splits(
        adapter, seed=seed, train_ratio=train_ratio
    )
    split_map: dict = {}
    for idx in train_sub.indices:
        split_map[pkl_files[idx]] = "train"
    for idx in val_sub.indices:
        split_map[pkl_files[idx]] = "val"
    for idx in test_sub.indices:
        split_map[pkl_files[idx]] = "test"
    # Fallback for any unassigned (shouldn't happen)
    for p in pkl_files:
        split_map.setdefault(p, "test")
    return split_map


# ─────────────────────────────────────────────────────────────────────────────
# Parallel worker (must be module-level for ProcessPoolExecutor pickling)
# ─────────────────────────────────────────────────────────────────────────────


def _run_sample_worker(args_tuple):
    """Top-level wrapper so ProcessPoolExecutor can pickle it."""
    (
        pkl_path,
        ds_name,
        ds_type,
        raw_data_root,
        models_to_run,
        epochs,
        k_max_iter,
        split,
    ) = args_tuple
    worker_log = logging.getLogger(f"worker_{pkl_path.name}")
    if not worker_log.handlers:
        worker_log.setLevel(logging.INFO)
        worker_log.addHandler(logging.StreamHandler(sys.stdout))
    return run_sample(
        pkl_path=pkl_path,
        dataset_name=ds_name,
        dataset_type=ds_type,
        raw_data_root=raw_data_root,
        models_to_run=models_to_run,
        epochs=epochs,
        k_max_iter=k_max_iter,
        split=split,
        logger=worker_log,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────


def save_results(
    all_rows: list, base_out_dir: Path, dataset_names: list, logger, args=None
):
    """Write per-(dataset, model) output folders, each containing:
      - detailed.csv   : per-sample rows with top-10 predictions and AC metrics
      - summary.txt    : overall + per-fault-type PrettyTable stats
    The run.log is written by the logger to base_out_dir directly.
    """
    if not all_rows:
        logger.warning("No results to save.")
        return

    from prettytable import PrettyTable

    df = pd.DataFrame(all_rows).rename(
        columns={
            "ac1": "AC@1",
            "ac3": "AC@3",
            "ac5": "AC@5",
            "avg5": "Avg@5",
            "fault_type": "Fault Type",
            "root_cause": "Root Cause",
            "dataset": "Dataset",
            "run": "Run",
            "model": "Model",
            "split": "Split",
        }
    )

    pred_cols = [f"pred_{i}" for i in range(1, 11)]

    for model_name in df["Model"].unique():
        for ds_name in df["Dataset"].unique():
            sub = df[(df["Model"] == model_name) & (df["Dataset"] == ds_name)]
            if sub.empty:
                continue

            combo_dir = base_out_dir / f"{ds_name}_{model_name}_baseline"
            combo_dir.mkdir(parents=True, exist_ok=True)

            # ── detailed.csv ──────────────────────────────────────────────
            csv_cols = (
                ["Dataset", "Split", "Fault Type", "Run", "Root Cause"]
                + [c for c in pred_cols if c in sub.columns]
                + ["AC@1", "AC@3", "AC@5", "Avg@5"]
            )
            sub[csv_cols].to_csv(combo_dir / "detailed.csv", index=False)

            # ── summary.txt ───────────────────────────────────────────────
            def _stats_table(fields, rows_data):
                t = PrettyTable()
                t.field_names = fields
                for r in rows_data:
                    t.add_row(r)
                return str(t)

            def _split_section(label, sdf):
                lines = [f"[{label}]\n"]
                # Overall
                ot = PrettyTable()
                ot.field_names = ["Model", "Samples", "AC@1", "AC@3", "AC@5", "Avg@5"]
                ot.add_row(
                    [
                        model_name.upper(),
                        len(sdf),
                        f"{sdf['AC@1'].mean():.4f}",
                        f"{sdf['AC@3'].mean():.4f}",
                        f"{sdf['AC@5'].mean():.4f}",
                        f"{sdf['Avg@5'].mean():.4f}",
                    ]
                )
                lines.append(str(ot) + "\n")
                # Per-fault-type
                ft_table = PrettyTable()
                ft_table.field_names = [
                    "Fault Type",
                    "Samples",
                    "AC@1",
                    "AC@3",
                    "AC@5",
                    "Avg@5",
                ]
                for ftype in sorted(sdf["Fault Type"].unique()):
                    fs = sdf[sdf["Fault Type"] == ftype]
                    ft_table.add_row(
                        [
                            ftype,
                            len(fs),
                            f"{fs['AC@1'].mean():.4f}",
                            f"{fs['AC@3'].mean():.4f}",
                            f"{fs['AC@5'].mean():.4f}",
                            f"{fs['Avg@5'].mean():.4f}",
                        ]
                    )
                lines.append("[Per-Fault Type]\n" + str(ft_table) + "\n")
                return "\n".join(lines)

            with open(combo_dir / "summary.txt", "w", encoding="utf-8") as f:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write("=" * 70 + "\n")
                f.write(f"Experiment started : {ts}\n")
                if args is not None:
                    f.write("Arguments:\n")
                    for k, v in sorted(vars(args).items()):
                        f.write(f"  {k}: {v}\n")
                f.write("=" * 70 + "\n\n")
                f.write(f"[{ds_name} - {model_name.upper()}] Evaluation Results\n\n")

                # All splits combined
                f.write(_split_section("Overall Results (all splits)", sub))

                # Per split
                for sp in ("train", "val", "test"):
                    sp_sub = sub[sub["Split"] == sp]
                    if sp_sub.empty:
                        continue
                    f.write(_split_section(f"{sp.capitalize()} Split Results", sp_sub))

            logger.info(
                f"  Saved → {combo_dir / 'detailed.csv'} | {combo_dir / 'summary.txt'}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("baseline_eval")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S"
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate baseline RCA models against sequence.pkl data."
    )
    parser.add_argument(
        "--processed_dir",
        type=str,
        default="processed_data",
        help="Root of preprocessed data (default: processed_data)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Root of raw data for PDiagnose (default: data)",
    )
    parser.add_argument(
        "--outbase",
        type=str,
        default="outputs",
        help="Base output directory (default: outputs)",
    )
    parser.add_argument(
        "--data_group",
        nargs="+",
        default=["all"],
        help="Dataset group(s) to evaluate (e.g. RE2-OB RE2-SS). Use 'all' for all.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["causalrca"],
        help="Models to run (default: baro circa pdiagnose)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for sample evaluation (default: 4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=500,
        help="CausalRCA training epochs per outer iteration (default: 100)",
    )
    parser.add_argument(
        "--k_max_iter",
        type=int,
        default=100,
        help="CausalRCA max augmented Lagrangian outer iterations (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed for train/val/test split (default: 42)",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.2,
        help="Fraction of fault types assigned to train split (default: 0.2)",
    )
    args = parser.parse_args()

    processed_root = Path(args.processed_dir).resolve()
    raw_data_root = Path(args.data_dir).resolve()

    # ── Output directory ──────────────────────────────────────────────────
    group_tag = "_".join(args.data_group) if args.data_group != ["all"] else "all"
    model_tag = "_".join(args.models)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.outbase) / f"{group_tag}_{model_tag}_baseline" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = build_logger(out_dir / "run.log")
    logger.info(f"Output directory : {out_dir}")
    logger.info(f"Models           : {args.models}")
    logger.info(f"Processed data   : {processed_root}")
    logger.info(f"Raw data         : {raw_data_root}")

    # ── Discover dataset group directories ────────────────────────────────
    # Structured as: processed_root / <phase=RE2> / <group=RE2-OB>
    group_dirs = []
    if not processed_root.exists():
        logger.error(f"Processed data root not found: {processed_root}")
        sys.exit(1)

    for phase_dir in sorted(processed_root.iterdir()):
        if not phase_dir.is_dir():
            continue
        for grp_dir in sorted(phase_dir.iterdir()):
            if not grp_dir.is_dir():
                continue
            if args.data_group == ["all"] or grp_dir.name in args.data_group:
                group_dirs.append(grp_dir)

    if not group_dirs:
        logger.error(
            f"No matching dataset groups found under '{processed_root}' "
            f"for {args.data_group}."
        )
        sys.exit(1)

    logger.info(
        f"Found {len(group_dirs)} dataset group(s): " f"{[d.name for d in group_dirs]}"
    )

    # ── Evaluate ──────────────────────────────────────────────────────────
    all_rows = []
    dataset_names = []

    for grp_dir in group_dirs:
        ds_name = grp_dir.name  # e.g. RE2-OB
        ds_type = _guess_dataset_type(ds_name)
        dataset_names.append(ds_name)

        pkl_files = find_pkl_files(grp_dir)
        logger.info(
            f"\n{'='*60}\n  Dataset: {ds_name} ({ds_type})"
            f"  —  {len(pkl_files)} run(s)\n{'='*60}"
        )

        if not pkl_files:
            logger.warning(f"  No sequence.pkl files found under {grp_dir}")
            continue

        split_map = split_pkl_files(
            pkl_files, seed=args.seed, train_ratio=args.train_ratio
        )
        for sp in ("train", "val", "test"):
            count = sum(1 for v in split_map.values() if v == sp)
            logger.info(f"  Split [{sp}]: {count} sample(s)")

        worker_args = [
            (
                p,
                ds_name,
                ds_type,
                raw_data_root,
                args.models,
                args.epochs,
                args.k_max_iter,
                split_map[p],
            )
            for p in pkl_files
        ]

        if args.num_workers > 1:
            with ProcessPoolExecutor(
                max_workers=args.num_workers,
                mp_context=mp.get_context("spawn"),
            ) as executor:
                futures = {
                    executor.submit(_run_sample_worker, a): a[0] for a in worker_args
                }
                for future in as_completed(futures):
                    pkl_path = futures[future]
                    try:
                        all_rows.extend(future.result())
                    except Exception as e:
                        logger.warning(f"  Worker failed for {pkl_path}: {e}")
        else:
            for a in worker_args:
                try:
                    all_rows.extend(_run_sample_worker(a))
                except Exception as e:
                    logger.warning(
                        f"  Sample failed for {a[0]}: {e}\n{traceback.format_exc()}"
                    )

    # ── Save ──────────────────────────────────────────────────────────────
    save_results(all_rows, out_dir, dataset_names, logger, args=args)


if __name__ == "__main__":
    # Required for 'spawn' multiprocessing on all platforms
    # mp.set_start_method("spawn", force=True)
    main()
