"""
Anomaly-detection baseline runner.

Mirrors RCAEval/run_baselines.py but targets pure AD methods that produce no
RCA ranking.  Supported methods: nsigma, spot, birch, unibcp, bocpd.

Typical usage
-------------
    python run_ad.py --method nsigma --dataset re2-ob
    python run_ad.py --method bocpd  --dataset re2-ob --split test
    python run_ad.py --method spot   --dataset re2-ob --test       # smoke test

Output
------
outputs/<dataset>_<method>_ad/<timestamp>/
    results/               individual JSON per sample
    detailed.csv           one row per sample with AD metrics
    summary.txt            human-readable aggregate report
    run.log                full log
"""

import argparse
import glob
import json
import logging
import os
import random
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from multiprocessing import Pool
from os.path import abspath, basename, dirname, exists, join
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Project root on sys.path ───────────────────────────────────────────────────
_PROJECT_ROOT = dirname(abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

# ── Service-name lists (for column filtering) ──────────────────────────────────
from utils.service_names import (
    TT_BUSINESS_SERVICES,
    SS_BUSINESS_SERVICES,
    OB_BUSINESS_SERVICES,
)

_TT_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in TT_BUSINESS_SERVICES}
_SS_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in SS_BUSINESS_SERVICES}
_OB_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in OB_BUSINESS_SERVICES}

# ── AD methods ─────────────────────────────────────────────────────────────────
from baselines.ad import METHODS as _AD_METHODS

# ── Dataset maps ───────────────────────────────────────────────────────────────
_DATA_ROOT = join(_PROJECT_ROOT, "data")
_PROCESSED_ROOT = join(_PROJECT_ROOT, "processed_data", "RE2")

DATASET_MAP = {
    "online-boutique": join(_DATA_ROOT, "online-boutique"),
    "sock-shop-1": join(_DATA_ROOT, "sock-shop-1"),
    "sock-shop-2": join(_DATA_ROOT, "sock-shop-2"),
    "train-ticket": join(_DATA_ROOT, "train-ticket"),
    "re1-ob": join(_DATA_ROOT, "RE1-OB"),
    "re1-ss": join(_DATA_ROOT, "RE1-SS"),
    "re1-tt": join(_DATA_ROOT, "RE1-TT"),
    "re2-ob": join(_DATA_ROOT, "RE2-OB"),
    "re2-ss": join(_DATA_ROOT, "RE2-SS"),
    "re2-tt": join(_DATA_ROOT, "RE2-TT"),
    "re3-ob": join(_DATA_ROOT, "RE3-OB"),
    "re3-ss": join(_DATA_ROOT, "RE3-SS"),
    "re3-tt": join(_DATA_ROOT, "RE3-TT"),
}

PROCESSED_DATASET_MAP = {
    "re2-ob": join(_PROCESSED_ROOT, "RE2-OB"),
    "re2-ss": join(_PROCESSED_ROOT, "RE2-SS"),
    "re2-tt": join(_PROCESSED_ROOT, "RE2-TT"),
}

# ── Train/val/test split (mirrors run_baselines.py) ────────────────────────────
SPLIT_SEED = 123
SPLIT_TRAIN_RATIO = 0.2
SPLIT_MIN_TRAIN = 2


def _fault_type(fault_id: str) -> str:
    return fault_id.rsplit("_", 1)[-1]


def _split_data_paths(
    data_paths,
    seed=SPLIT_SEED,
    train_ratio=SPLIT_TRAIN_RATIO,
    min_train_size=SPLIT_MIN_TRAIN,
):
    """Return (train_paths, val_paths, test_paths) — identical to run_baselines.py."""
    rng = random.Random(seed)

    exp_to_paths = defaultdict(list)
    for p in data_paths:
        fid = basename(dirname(dirname(p)))
        exp_to_paths[fid].append(p)

    all_experiments = list(exp_to_paths.keys())
    total_exps = len(all_experiments)
    val_ratio = (1 - train_ratio) / 2
    target_train = round(total_exps * train_ratio)
    target_val = round(total_exps * val_ratio)
    target_test = total_exps - target_train - target_val

    remaining = defaultdict(list)
    for exp in all_experiments:
        remaining[_fault_type(exp)].append(exp)

    train_exps, val_exps, test_exps = [], [], []

    for _ in range(min_train_size):
        priority = [ft for ft, exps in remaining.items() if len(exps) > 2]
        pool = priority if priority else [ft for ft, exps in remaining.items() if exps]
        if not pool:
            break
        ft = rng.choice(pool)
        exp = rng.choice(remaining[ft])
        train_exps.append(exp)
        remaining[ft].remove(exp)

    for ft, exps in remaining.items():
        rng.shuffle(exps)
        if len(exps) >= 2:
            test_exps.append(exps.pop())
            val_exps.append(exps.pop())
        elif len(exps) == 1:
            test_exps.append(exps.pop())

    leftovers = [exp for exps in remaining.values() for exp in exps]
    rng.shuffle(leftovers)
    for exp in leftovers:
        defns = [
            ("train", target_train - len(train_exps)),
            ("val", target_val - len(val_exps)),
            ("test", target_test - len(test_exps)),
        ]
        defns.sort(key=lambda x: x[1], reverse=True)
        {"train": train_exps, "val": val_exps, "test": test_exps}[defns[0][0]].append(
            exp
        )

    def _collect(exps):
        return [p for exp in exps for p in exp_to_paths[exp]]

    return _collect(train_exps), _collect(val_exps), _collect(test_exps)


# ── Logging ────────────────────────────────────────────────────────────────────


def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("run_ad")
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


# ── Worker initialiser (multiprocessing) ───────────────────────────────────────


def _init_worker(_args, _result_path, _log_path):
    global args, result_path, _logger
    args = _args
    result_path = _result_path
    _wlogger = logging.getLogger(f"run_ad.worker.{os.getpid()}")
    if not _wlogger.handlers:
        _wlogger.setLevel(logging.DEBUG)
        fmt = logging.Formatter(
            "%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S"
        )
        fh = logging.FileHandler(_log_path, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        _wlogger.addHandler(fh)
    _logger = _wlogger


# ── Argument parsing ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Anomaly-detection baseline evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--method",
        type=str,
        default="nsigma",
        choices=list(_AD_METHODS.keys()),
        help="AD method to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="re2-ob",
        choices=list(DATASET_MAP.keys()),
        help="Dataset to evaluate on.",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=20,
        help="Window half-size in minutes (normal period = anomaly period = length min).",
    )
    parser.add_argument(
        "--tdelta",
        type=int,
        default=0,
        help="Artificial delay (seconds) added to inject_time to simulate late detection.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Data split to evaluate on.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Smoke-test mode: run on the first 2 samples only.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=1,
        dest="n_chunks",
        help="Split test cases into N chunks (for SLURM arrays).",
    )
    parser.add_argument(
        "--chunk-id",
        type=int,
        default=0,
        dest="chunk_id",
        help="0-based chunk index (used with --n-chunks).",
    )
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        dest="resume_dir",
        help="Resume from a previous run's output directory.",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default="supervised",
        choices=["supervised", "unsupervised"],
        dest="calibration",
        help=(
            "supervised (default): for SPOT/BIRCH, fit a global scaler+EVT on "
            "training normals once and reuse at val/test — no ground-truth leakage. "
            "For other methods, pass inject_time per-case (they ignore or use it safely). "
            "unsupervised: inject_time is never passed; each case uses its first half "
            "as the baseline window."
        ),
    )
    parser.add_argument(
        "--use-processed",
        action="store_true",
        dest="use_processed",
        help=(
            "Read multimodal features.csv (logs+traces+metrics) from "
            "processed_data/RE2/<DATASET>/ instead of the raw metrics.csv. "
            "Run build_multimodal_features.py first to generate those files. "
            "Only supported for re2-ob, re2-ss, re2-tt."
        ),
    )
    parser.add_argument(
        "--freq",
        type=int,
        default=None,
        help=(
            "Resample the time series to this interval in seconds before detection "
            "(e.g. --freq 10). Default: use raw data as-is (2 s for RE2 datasets)."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON config file (overrides --method / --dataset / injects params).",
    )
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "method" in cfg:
            args.method = cfg["method"]
        if "dataset" in cfg:
            args.dataset = cfg["dataset"]
        if "split" in cfg:
            args.split = cfg["split"]
        args.params = cfg.get("params", {})
    else:
        args.params = {}

    return args


# ── Per-sample preprocessing (shared between process() and calibration fitting) ─


def _preprocess_window(data_path: str):
    """Load, clean, resample, and window one CSV. Returns (data, inject_time)."""
    data_dir = dirname(data_path)
    data = pd.read_csv(data_path)

    if not getattr(args, "use_processed", False):
        data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
        if "mm-tt" in data_path:
            time_col_series = data["time"]
            data = data.loc[:, data.columns.str.startswith("ts-")]
            data["time"] = time_col_series
        if "RE2-TT" in data_path or "train-ticket" in data_path:
            _svc_base = _TT_SERVICE_BASE
        elif "RE2-SS" in data_path or "sock-shop" in data_path:
            _svc_base = _SS_SERVICE_BASE
        elif "RE2-OB" in data_path or "online-boutique" in data_path:
            _svc_base = _OB_SERVICE_BASE
        else:
            _svc_base = None
        if _svc_base is not None:
            data = data[
                [c for c in data.columns if c == "time" or c.split("_")[0].rsplit("-", 1)[0] in _svc_base]
            ]

    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    freq = getattr(args, "freq", None)
    if freq is not None and freq > 0:
        metric_cols = [c for c in data.columns if c != "time"]
        bins = (data["time"].values // freq) * freq
        data = (
            data.assign(_bin=bins)
            .groupby("_bin", sort=True)[metric_cols]
            .mean()
            .reset_index()
            .rename(columns={"_bin": "time"})
        )
        step_size = freq
    elif getattr(args, "use_processed", False):
        step_size = 15
    else:
        step_size = 2

    with open(join(data_dir, "inject_time.txt")) as f:
        inject_time = int(f.readlines()[0].strip()) + args.tdelta

    data_length = args.length * 60 // step_size

    normal_df = data[data["time"] < inject_time].tail(data_length)
    anomal_df = data[data["time"] >= inject_time].head(data_length)
    data = pd.concat([normal_df, anomal_df], ignore_index=True)

    if not getattr(args, "use_processed", False):
        data = data.rename(
            columns={c: c.replace("_latency-90", "_latency") for c in data.columns if c.endswith("_latency-90")}
        )

    return data, float(inject_time)


def _fit_supervised_calibration(method: str, train_paths: list) -> dict:
    """Fit a global calibration object on training normals for SPOT and BIRCH.

    For other methods returns {} (they use inject_time per-case or ignore it).
    """
    from baselines.ad import spot as _spot_mod, birch as _birch_mod

    fitters = {
        "spot":  _spot_mod.fit_calibration,
        "birch": _birch_mod.fit_calibration,
    }
    fitter = fitters.get(method)
    if fitter is None:
        return {}

    normal_dfs = []
    for p in train_paths:
        try:
            data, inject_time = _preprocess_window(p)
            normal_df = data[data["time"] < inject_time].copy()
            metric_cols = [c for c in normal_df.columns if c != "time"]
            if metric_cols and len(normal_df) > 0:
                normal_dfs.append(normal_df[metric_cols])
        except Exception:
            pass

    if not normal_dfs:
        return {}

    print(
        f"[calibration] Fitting global {method} calibration "
        f"on {len(normal_dfs)} training normal windows..."
    )
    return fitter(normal_dfs)


# ── Per-sample processing ──────────────────────────────────────────────────────


def process(data_path: str) -> dict | None:
    service, metric = basename(dirname(dirname(data_path))).split("_")
    case = basename(dirname(data_path))

    rp = join(result_path, f"{service}_{metric}_{case}.json")

    data, inject_time = _preprocess_window(data_path)

    _logger.info(f"[{args.dataset}] Fault: {service}_{metric} | Run: {case}")

    # ── Run AD method ────────────────────────────────────────────────────────
    detect_fn = _AD_METHODS[args.method]

    # Global supervised calibration (SPOT/BIRCH): pre-fitted scaler from training data.
    # No inject_time is passed to the detector — it uses the first half as its drift
    # window and the pre-fitted EVT/scaler params for thresholding.
    # For other methods (nsigma, unibcp, bocpd): pass inject_time when supervised so
    # they can use it for per-case calibration (they don't do a global fit).
    global_cal = getattr(args, "_global_calibration", None) or None
    if global_cal:
        detect_inject_time = None
    elif getattr(args, "calibration", "supervised") == "supervised":
        detect_inject_time = float(inject_time)
    else:
        detect_inject_time = None

    try:
        out = detect_fn(
            data,
            inject_time=detect_inject_time,
            calibration=global_cal,
            **args.params,
        )
    except Exception as exc:
        _logger.warning(
            f"  -> {args.method.upper()} FAILED on {service}_{metric}/{case}: {exc}"
        )
        with open(
            join(result_path, f"{service}_{metric}_{case}_failed.json"), "w"
        ) as f:
            json.dump({"error": str(exc)}, f)
        return None

    ad_detected = bool(out.get("ad_detected", False))
    ad_detected_time = out.get("ad_detected_time")
    ad_detected_steps = out.get("ad_detected_steps")

    ad_delay_s = (
        float(ad_detected_time) - float(inject_time)
        if (ad_detected and ad_detected_time is not None)
        else float("nan")
    )

    row = {
        "dataset": args.dataset,
        "fault_type": f"{service}_{metric}",
        "run": case,
        "root_cause": service,
        "split": args.split,
        "model": args.method,
        "ad_detected": int(ad_detected),
        "ad_detected_time": ad_detected_time,
        "ad_delay_s": ad_delay_s,
        "ad_delay_ts": (
            float(ad_detected_steps)
            if (ad_detected and ad_detected_steps is not None)
            else float("nan")
        ),
    }

    # ── Per-timestep binary-classification metrics (precision / recall / F1) ─
    if "time" in data.columns:
        t_arr = data["time"].values.astype(float)
        y_true = (t_arr >= float(inject_time)).astype(int)
        if ad_detected and ad_detected_time is not None:
            y_pred = (t_arr >= float(ad_detected_time)).astype(int)
        else:
            y_pred = np.zeros(len(t_arr), dtype=int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        denom_mcc = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        mcc = (tp * tn - fp * fn) / denom_mcc if denom_mcc > 0 else 0.0
        row["ad_precision"] = prec
        row["ad_recall"] = rec
        row["ad_f1"] = f1
        row["ad_mcc"] = mcc

    _logger.info(
        f"  -> {args.method.upper():<8} | "
        f"detected={ad_detected} | delay={ad_delay_s:.1f}s | "
        f"F1={row.get('ad_f1', float('nan')):.3f}"
    )

    # Write per-sample JSON for resume support
    with open(rp, "w") as f:
        json.dump(row, f, indent=2)

    return row


# ── Result aggregation & reporting ─────────────────────────────────────────────


def save_results(
    all_rows: list[dict], out_dir: Path, logger: logging.Logger, args=None
):
    if not all_rows:
        logger.warning("No results to save.")
        return

    try:
        from prettytable import PrettyTable
    except ImportError:
        PrettyTable = None

    df = pd.DataFrame(all_rows).rename(
        columns={
            "fault_type": "Fault Type",
            "root_cause": "Root Cause",
            "dataset": "Dataset",
            "run": "Run",
            "model": "Model",
            "split": "Split",
        }
    )

    # detailed.csv
    ad_cols = [
        c
        for c in [
            "ad_detected",
            "ad_delay_s",
            "ad_delay_ts",
            "ad_precision",
            "ad_recall",
            "ad_f1",
            "ad_mcc",
        ]
        if c in df.columns
    ]
    csv_cols = ["Dataset", "Split", "Fault Type", "Run", "Root Cause"] + ad_cols
    df[[c for c in csv_cols if c in df.columns]].to_csv(
        out_dir / "detailed.csv", index=False
    )

    # summary.txt
    try:
        with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write("=" * 70 + "\n")
            f.write(f"Generated : {ts}\n")
            if args is not None:
                f.write("Arguments:\n")
                for k, v in sorted(vars(args).items()):
                    f.write(f"  {k}: {v}\n")
            f.write("=" * 70 + "\n\n")

            for model_name in df["Model"].unique():
                sub = df[df["Model"] == model_name]
                f.write(f"[{args.dataset if args else ''} — {model_name.upper()}]\n\n")

                n_total = len(sub)
                n_det = (
                    int(sub["ad_detected"].sum()) if "ad_detected" in sub.columns else 0
                )

                if PrettyTable:
                    t1 = PrettyTable()
                    t1.field_names = [
                        "Split",
                        "N",
                        "Detection Rate",
                        "Mean Delay(s)",
                        "Median Delay(s)",
                        "Precision",
                        "Recall",
                        "F1",
                    ]

                    def _ad_row(label, sdf):
                        n = len(sdf)
                        nd = (
                            int(sdf["ad_detected"].sum())
                            if "ad_detected" in sdf.columns
                            else 0
                        )
                        delays = (
                            sdf["ad_delay_s"].dropna()
                            if "ad_delay_s" in sdf.columns
                            else pd.Series(dtype=float)
                        )
                        t1.add_row(
                            [
                                label,
                                n,
                                f"{nd/n:.4f}" if n > 0 else "N/A",
                                (
                                    f"{delays.abs().mean():.1f}"
                                    if len(delays) > 0
                                    else "N/A"
                                ),
                                (
                                    f"{delays.abs().median():.1f}"
                                    if len(delays) > 0
                                    else "N/A"
                                ),
                                (
                                    f"{sdf['ad_precision'].mean():.4f}"
                                    if "ad_precision" in sdf.columns
                                    else "N/A"
                                ),
                                (
                                    f"{sdf['ad_recall'].mean():.4f}"
                                    if "ad_recall" in sdf.columns
                                    else "N/A"
                                ),
                                (
                                    f"{sdf['ad_f1'].mean():.4f}"
                                    if "ad_f1" in sdf.columns
                                    else "N/A"
                                ),
                            ]
                        )

                    _ad_row("Overall", sub)
                    for sp in ("train", "val", "test"):
                        sp_sub = (
                            sub[sub["Split"] == sp]
                            if "Split" in sub.columns
                            else pd.DataFrame()
                        )
                        if not sp_sub.empty:
                            _ad_row(sp.capitalize(), sp_sub)
                    f.write(str(t1) + "\n\n")

                # Per-fault-type breakdown
                if "Fault Type" in sub.columns and PrettyTable:
                    ft_table = PrettyTable()
                    ft_table.field_names = [
                        "Fault Type",
                        "N",
                        "Det. Rate",
                        "Mean Delay(s)",
                        "F1",
                    ]
                    fault_kind = sub["Fault Type"].str.rsplit("_", n=1).str[-1]
                    for ftype in sorted(fault_kind.unique()):
                        fs = sub[fault_kind == ftype]
                        delays = (
                            fs["ad_delay_s"].dropna()
                            if "ad_delay_s" in fs.columns
                            else pd.Series(dtype=float)
                        )
                        nd_ft = (
                            int(fs["ad_detected"].sum())
                            if "ad_detected" in fs.columns
                            else 0
                        )
                        ft_table.add_row(
                            [
                                ftype,
                                len(fs),
                                f"{nd_ft/len(fs):.4f}" if len(fs) > 0 else "N/A",
                                (
                                    f"{delays.abs().mean():.1f}"
                                    if len(delays) > 0
                                    else "N/A"
                                ),
                                (
                                    f"{fs['ad_f1'].mean():.4f}"
                                    if "ad_f1" in fs.columns
                                    else "N/A"
                                ),
                            ]
                        )
                    f.write("[Per-Fault Type]\n" + str(ft_table) + "\n")

        logger.info(f"  Saved → {out_dir / 'detailed.csv'} | {out_dir / 'summary.txt'}")
    except Exception as exc:
        logger.error(f"  Failed to write summary.txt: {exc}", exc_info=True)


# ── Main runner ────────────────────────────────────────────────────────────────


def run_once(run_args, out_dir: Path):
    global args, result_path, _logger

    args = run_args

    if getattr(args, "use_processed", False):
        if args.dataset not in PROCESSED_DATASET_MAP:
            raise ValueError(
                f"--use-processed is only supported for "
                f"{list(PROCESSED_DATASET_MAP.keys())}, got {args.dataset!r}"
            )
        dataset_path = PROCESSED_DATASET_MAP[args.dataset]
        data_paths = sorted(
            glob.glob(join(dataset_path, "**/features.csv"), recursive=True)
        )
    else:
        dataset_path = DATASET_MAP[args.dataset]
        data_paths = sorted(
            glob.glob(join(dataset_path, "**/metrics.csv"), recursive=True)
        )

    if args.test:
        data_paths = data_paths[:2]
        args._global_calibration = {}
    else:
        train_paths, val_paths, test_paths = _split_data_paths(
            data_paths,
            seed=SPLIT_SEED,
            train_ratio=SPLIT_TRAIN_RATIO,
        )
        data_paths = {"train": train_paths, "val": val_paths, "test": test_paths}[
            args.split
        ]
        print(
            f"[split] seed={SPLIT_SEED}, ratio={SPLIT_TRAIN_RATIO} → {len(data_paths)} {args.split} paths"
        )

        # Fit global calibration from training normals (SPOT/BIRCH only).
        # For other methods, _global_calibration stays {} and they receive inject_time
        # per-case when calibration=="supervised".
        if getattr(args, "calibration", "supervised") == "supervised":
            args._global_calibration = _fit_supervised_calibration(
                args.method, train_paths
            )
        else:
            args._global_calibration = {}

    # Chunking for SLURM arrays
    n_chunks = getattr(args, "n_chunks", 1)
    chunk_id = getattr(args, "chunk_id", 0)
    if n_chunks > 1:
        chunk_size = -(-len(data_paths) // n_chunks)
        data_paths = data_paths[chunk_id * chunk_size : (chunk_id + 1) * chunk_size]
        print(f"[chunk] {chunk_id+1}/{n_chunks}: {len(data_paths)} cases")

    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = str(out_dir / "results")
    os.makedirs(result_path, exist_ok=True)

    _logger = _build_logger(out_dir / "run.log")

    # Resume: load previously completed rows
    _completed_keys: set[str] = set()
    all_rows: list[dict] = []
    for _rp in sorted(glob.glob(join(result_path, "*.json"))):
        if _rp.endswith("_failed.json"):
            continue
        try:
            _r = json.loads(Path(_rp).read_text())
            if isinstance(_r, dict) and "fault_type" in _r:
                all_rows.append(_r)
                _completed_keys.add(f"{_r['fault_type']}_{_r['run']}")
        except Exception:
            pass

    if all_rows:
        _logger.info(f"Resuming: {len(all_rows)} completed rows found.")

    _logger.info(f"Output dir : {out_dir}")
    _logger.info(f"Dataset    : {args.dataset}")
    _logger.info(f"Method     : {args.method}")
    _logger.info(f"Split      : {args.split}")
    _logger.info(f"Cases      : {len(data_paths)}")

    # Filter pending paths
    _pending = []
    for _p in sorted(data_paths):
        _svc, _met = basename(dirname(dirname(_p))).split("_")
        _case = basename(dirname(_p))
        if f"{_svc}_{_met}_{_case}" not in _completed_keys:
            _pending.append(_p)
    if len(_pending) < len(data_paths):
        _logger.info(
            f"Skipped {len(data_paths)-len(_pending)} already-completed samples."
        )

    n_workers = min(getattr(args, "workers", 1), max(len(_pending), 1))
    _logger.info(f"Workers    : {n_workers}")

    _pbar: "tqdm | None" = None

    def _record(row):
        if row is None:
            return
        all_rows.append(row)
        _completed_keys.add(f"{row['fault_type']}_{row['run']}")
        if _pbar is not None:
            f1_vals = [r["ad_f1"] for r in all_rows if "ad_f1" in r]
            mcc_vals = [r["ad_mcc"] for r in all_rows if "ad_mcc" in r]
            _pbar.set_postfix(
                F1=f"{sum(f1_vals)/len(f1_vals):.3f}" if f1_vals else "N/A",
                MCC=f"{sum(mcc_vals)/len(mcc_vals):.3f}" if mcc_vals else "N/A",
            )

    start = datetime.now()
    try:
        if n_workers > 1 and _pending:
            with Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(args, result_path, str(out_dir / "run.log")),
            ) as pool:
                with tqdm(
                    total=len(_pending),
                    desc=f"{args.method}@{args.dataset}",
                ) as _pbar:
                    for row in pool.imap_unordered(process, _pending):
                        _record(row)
                        _pbar.update(1)
        else:
            with tqdm(_pending, desc=f"{args.method}@{args.dataset}") as _pbar:
                for dp in _pbar:
                    _record(process(dp))
    except KeyboardInterrupt:
        _logger.warning("Interrupted — saving partial results.")
    finally:
        elapsed = datetime.now() - start
        avg_s = round(elapsed.total_seconds() / max(len(_pending), 1), 2)
        try:
            save_results(all_rows, out_dir, _logger, args=args)
        except Exception as exc:
            _logger.error(f"save_results failed: {exc}", exc_info=True)
        _logger.info(f"Avg speed: {avg_s}s/case | Total: {elapsed}")

    return all_rows


def _set_seed(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)


def main():
    args = parse_args()

    if args.seed is not None:
        _set_seed(args.seed)

    _run_tag = f"{args.dataset}_{args.method}_ad"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.resume_dir is not None:
        out_dir = Path(args.resume_dir)
        if not out_dir.exists():
            raise FileNotFoundError(f"Resume dir not found: {out_dir}")
    else:
        out_dir = Path(_PROJECT_ROOT) / "outputs" / _run_tag / timestamp

    run_once(args, out_dir)


if __name__ == "__main__":
    main()
