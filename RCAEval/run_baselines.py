import argparse
import glob
import json
import logging
import os
import random
import sys
import shutil
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from multiprocessing import Pool
from os.path import abspath, basename, dirname, exists, join
from pathlib import Path

# turn off all warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# causallearn uses np.mat which was removed in NumPy 2.0
if not hasattr(np, "mat"):
    np.mat = np.asmatrix

# ── Import business-service lists from the main project ───────────────────────
sys.path.insert(0, dirname(dirname(abspath(__file__))))
from utils.service_names import (
    TT_BUSINESS_SERVICES,
    SS_BUSINESS_SERVICES,
    OB_BUSINESS_SERVICES,
)

# Precompute service-family prefixes (mirrors extract_samples.py logic).
# A node is "primary" if node.rsplit("-", 1)[0] is in the prefix set.
# This keeps both business services AND their associated stateful components
# (e.g. ts-assurance-mongo shares prefix "ts-assurance" with ts-assurance-service).
_TT_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in TT_BUSINESS_SERVICES}
_SS_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in SS_BUSINESS_SERVICES}
_OB_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in OB_BUSINESS_SERVICES}


# ── Replicate the train/val/test split from the main training pipeline ─────────
# Mirrors get_fault_type_splits() in utils/misc.py (without the torch dependency).
# fault_id = basename two levels above the data file (e.g. "ts-auth-service_cpu").
# All cases under the same fault_id are assigned to the same split bucket,
# matching the behaviour of the main project.

SPLIT_SEED = 123
SPLIT_TRAIN_RATIO = 0.2
SPLIT_MIN_TRAIN = 2


_PROJECT_ROOT = dirname(dirname(abspath(__file__)))
_DATA_ROOT = join(_PROJECT_ROOT, "data")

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


def _fault_type(fault_id: str) -> str:
    return fault_id.rsplit("_", 1)[-1]


def _split_data_paths(
    data_paths,
    seed=SPLIT_SEED,
    train_ratio=SPLIT_TRAIN_RATIO,
    min_train_size=SPLIT_MIN_TRAIN,
):
    """Return (train_paths, val_paths, test_paths) using the same algorithm as
    get_fault_type_splits() in utils/misc.py."""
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


from rca_eval.io.time_series import drop_constant, drop_time, preprocess
from rca_eval.utility import (
    dump_json,
    is_py38,
    is_py312,
    load_json,
)

try:
    from rca_eval.utility import is_py310 as _is_py310
except ImportError:
    def _is_py310(): return False  # noqa: E731


if is_py312() or _is_py310():
    from rca_eval.e2e import (
        baro,
        mmbaro,
        causalrca,
        circa,
        cloudranger,
        cmlp_pagerank,
        dummy,
        e_diagnosis,
        easyrca,
        fci_pagerank,
        fci_randomwalk,
        ges_pagerank,
        granger_pagerank,
        granger_randomwalk,
        lingam_pagerank,
        lingam_randomwalk,
        micro_diag,
        microcause,
        microrca,
        microrank,
        mscred,
        nsigma,
        ntlr_pagerank,
        ntlr_randomwalk,
        pc_pagerank,
        pc_randomwalk,
        pdiagnose,
        rcd,
        run,
        tracerca,
    )

elif is_py38():
    from rca_eval.e2e import dummy, e_diagnosis, ht, rcd, mmrcd
else:
    print("Please use Python 3.8, 3.10, or 3.12")
    exit(1)

try:
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from rca_eval.e2e.causalrca import causalrca
except ImportError:
    pass


def _ad_from_ground_truth(inject_time):
    """For methods that have no built-in anomaly detection, treat the ground-truth
    inject_time as the detection time (zero-delay oracle).  This allows every
    method to produce the same unified output schema as baro / pdiagnose."""
    return {
        "ad_detected": True,
        "ad_detected_time": float(inject_time),
        "ad_detected_steps": 0,
        "_ad_source": "ground_truth",
    }


# ── Multiprocessing worker initialiser ────────────────────────────────────────
# On Linux, multiprocessing uses fork so globals are inherited from the parent
# process at fork time.  The initialiser is still needed to guarantee that
# args / result_path / _logger are set correctly in each worker even if the
# pool is created before those globals exist in the parent scope.
def _init_worker(_args, _result_path, _log_path):
    """Set per-worker globals so that process() works inside Pool workers."""
    global args, result_path, _logger
    args = _args
    result_path = _result_path
    # Give each worker its own logger that appends to the shared log file.
    _wlogger = logging.getLogger(f"rcaeval.worker.{os.getpid()}")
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


# Methods that require a multi-modal dict input instead of a plain metrics DataFrame
_MM_METHODS = frozenset({"mmbaro"})


def parse_args():
    parser = argparse.ArgumentParser(description="RCAEval evaluation")
    parser.add_argument(
        "--method",
        type=str,
        help="Choose a method.",
        default="nsigma",
        choices=[
            "baro",
            "causalrca",
            "circa",
            "cloudranger",
            "cmlp_pagerank",
            "dummy",
            "e_diagnosis",
            "easyrca",
            "fci_pagerank",
            "fci_randomwalk",
            "ges_pagerank",
            "granger_pagerank",
            "granger_randomwalk",
            "lingam_pagerank",
            "lingam_randomwalk",
            "micro_diag",
            "microcause",
            "microrca",
            "microrank",
            "mmbaro",
            "mscred",
            "nsigma",
            "ntlr_pagerank",
            "ntlr_randomwalk",
            "pc_pagerank",
            "pc_randomwalk",
            "pdiagnose",
            "rcd",
            "run",
            "tracerca",
        ],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Choose a dataset.",
        choices=[
            "online-boutique",
            "sock-shop-1",
            "sock-shop-2",
            "train-ticket",
            "re1-ob",
            "re1-ss",
            "re1-tt",
            "re2-ob",
            "re2-ss",
            "re2-tt",
            "re3-ob",
            "re3-ss",
            "re3-tt",
        ],
        default="re2-ob",
    )
    parser.add_argument(
        "--length", type=int, default=20, help="Time series length (RQ4)"
    )
    parser.add_argument(
        "--tdelta",
        type=int,
        default=0,
        help="Specify $t_delta$ to simulate delay in anomaly detection",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            "Smoke-test mode: run on the first 2 samples only.  Works for all methods "
            "and verifies the full pipeline (data loading → RCA → AD metrics → saving) "
            "without waiting for a complete evaluation."
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Which data split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        help="Resume from a previous run's output directory (skips already-completed samples)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON config file (overrides --method, --dataset, and injects params)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num_repeats",
        type=int,
        default=1,
        help="Number of times to repeat the experiment with different seeds (seed, seed+1, …).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for sample evaluation (default: 1 = sequential).",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=1,
        dest="n_chunks",
        help="Split the test cases into N chunks and run only one chunk per task (for Slurm arrays).",
    )
    parser.add_argument(
        "--chunk-id",
        type=int,
        default=0,
        dest="chunk_id",
        help="0-based index of the chunk this task should process (requires --n-chunks > 1).",
    )
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as _f:
            _cfg = json.load(_f)
        if "method" in _cfg:
            args.method = _cfg["method"]
        if "dataset" in _cfg:
            args.dataset = _cfg["dataset"]
        if "split" in _cfg:
            args.split = _cfg["split"]
        args.params = _cfg.get("params", {})
    else:
        args.params = {}

    if args.method not in globals():
        raise ValueError(f"{args.method=} not defined. Please check imported methods.")

    _MM_SS_DATASETS = {"sock-shop-1", "sock-shop-2", "re1-ss", "re2-ss", "re3-ss"}
    if args.method in _MM_METHODS and args.dataset in _MM_SS_DATASETS:
        parser.error(
            f"'{args.method}' requires multi-modal data (logs/traces) which is not "
            f"available for sock-shop datasets. Use an OB or TT dataset instead."
        )

    return args


# ── Logging ───────────────────────────────────────────────────────────────────
def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("rcaeval")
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


# ── Metric helpers (mirrors run_baselines.py) ─────────────────────────────────
def _acc_at_k(ranks, gt, k):
    return int(gt in ranks[:k])


def _avg_at_5(ranks, gt):
    return float(np.mean([_acc_at_k(ranks, gt, k) for k in range(1, 6)]))


# baro and pdiagnose self-detect; all other methods fall back to ground-truth
# inject_time via _ad_from_ground_truth().  The set is kept for documentation.
_AD_METHODS = {"baro", "pdiagnose"}  # noqa: F841 – informational only


def _col_to_service(col):
    parts = col.split("_")
    return "_".join(parts[:-1]) if len(parts) >= 2 else col


def _normalise_ranks(ranks, known_svcs):
    seen, result = [], []
    for r in ranks:
        svc = r if r in known_svcs else _col_to_service(r)
        if svc not in seen:
            seen.append(svc)
            result.append(svc)
    return result


# ── save_results (mirrors run_baselines.py) ───────────────────────────────────
def save_results(all_rows, base_out_dir, dataset_names, logger, args=None):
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

            combo_dir = base_out_dir
            combo_dir.mkdir(parents=True, exist_ok=True)

            # detailed.csv
            ad_cols = [c for c in ["ad_detected", "ad_delay_s", "ad_delay_ts", "ad_precision", "ad_recall", "ad_f1"] if c in sub.columns]
            csv_cols = (
                ["Dataset", "Split", "Fault Type", "Run", "Root Cause"]
                + [c for c in pred_cols if c in sub.columns]
                + ["AC@1", "AC@3", "AC@5", "Avg@5"]
                + ad_cols
            )
            sub[csv_cols].to_csv(combo_dir / "detailed.csv", index=False)

            # summary.txt
            def _split_section(label, sdf):
                lines = [f"[{label}]\n"]
                fault_kind = sdf["Fault Type"].str.rsplit("_", n=1).str[-1]
                ft_avg5_values = [
                    sdf[fault_kind == ftype]["Avg@5"].mean()
                    for ftype in fault_kind.unique()
                ]
                macro_avg5 = float(np.mean(ft_avg5_values)) if ft_avg5_values else 0.0
                ot = PrettyTable()
                ot.field_names = ["Model", "Samples", "AC@1", "AC@3", "AC@5", "Avg@5 (micro)", "Avg@5 (macro)"]
                ot.add_row(
                    [
                        model_name.upper(),
                        len(sdf),
                        f"{sdf['AC@1'].mean():.4f}",
                        f"{sdf['AC@3'].mean():.4f}",
                        f"{sdf['AC@5'].mean():.4f}",
                        f"{sdf['Avg@5'].mean():.4f}",
                        f"{macro_avg5:.4f}",
                    ]
                )
                lines.append(str(ot) + "\n")
                ft_table = PrettyTable()
                ft_table.field_names = [
                    "Fault Type",
                    "Samples",
                    "AC@1",
                    "AC@3",
                    "AC@5",
                    "Avg@5",
                ]
                for ftype in sorted(fault_kind.unique()):
                    fs = sdf[fault_kind == ftype]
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

            try:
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
                    try:
                        f.write(_split_section("Overall Results (all splits)", sub))
                    except Exception as e:
                        f.write(f"[ERROR generating overall section: {e}]\n")
                    for sp in ("train", "val", "test"):
                        sp_sub = sub[sub["Split"] == sp]
                        if sp_sub.empty:
                            continue
                        try:
                            f.write(_split_section(f"{sp.capitalize()} Split Results", sp_sub))
                        except Exception as e:
                            f.write(f"[ERROR generating {sp} section: {e}]\n")

                    # Anomaly detection report (only when the method produces AD metrics)
                    if "ad_detected" in sub.columns:
                        f.write("\n[Anomaly Detection Metrics]\n")
                        ad_table = PrettyTable()
                        ad_table.field_names = [
                            "Split",
                            "Samples",
                            "Detection Rate",
                            "Mean |Delay| (s)",
                            "Median |Delay| (s)",
                            "Mean |Delay| (ts)",
                            "Median |Delay| (ts)",
                            "Precision",
                            "Recall",
                            "F1",
                        ]

                        def _ad_row(label, sdf):
                            n_total = len(sdf)
                            n_det = int(sdf["ad_detected"].sum())
                            det_rate = n_det / n_total if n_total > 0 else float("nan")
                            delays = sdf["ad_delay_s"].dropna() if "ad_delay_s" in sdf.columns else pd.Series(dtype=float)
                            mean_delay = f"{delays.mean():.1f}" if len(delays) > 0 else "N/A"
                            med_delay = f"{delays.median():.1f}" if len(delays) > 0 else "N/A"
                            delays_ts = sdf["ad_delay_ts"].dropna() if "ad_delay_ts" in sdf.columns else pd.Series(dtype=float)
                            mean_delay_ts = f"{delays_ts.mean():.1f}" if len(delays_ts) > 0 else "N/A"
                            med_delay_ts = f"{delays_ts.median():.1f}" if len(delays_ts) > 0 else "N/A"
                            prec = f"{sdf['ad_precision'].mean():.4f}" if "ad_precision" in sdf.columns else "N/A"
                            rec  = f"{sdf['ad_recall'].mean():.4f}"    if "ad_recall"    in sdf.columns else "N/A"
                            f1   = f"{sdf['ad_f1'].mean():.4f}"        if "ad_f1"        in sdf.columns else "N/A"
                            ad_table.add_row([label, n_total, f"{det_rate:.4f}", mean_delay, med_delay, mean_delay_ts, med_delay_ts, prec, rec, f1])

                        _ad_row("Overall", sub)
                        for sp in ("train", "val", "test"):
                            sp_sub = sub[sub["Split"] == sp]
                            if not sp_sub.empty:
                                _ad_row(sp.capitalize(), sp_sub)
                        f.write(str(ad_table) + "\n")

                logger.info(
                    f"  Saved → {combo_dir / 'detailed.csv'} | {combo_dir / 'summary.txt'}"
                )
            except Exception as e:
                logger.error(f"  Failed to write summary.txt: {e}", exc_info=True)


def process(data_path):
    run_args = argparse.Namespace()
    run_args.root_path = os.getcwd()
    run_args.data_path = data_path
    for _k, _v in args.params.items():
        setattr(run_args, _k, _v)

    # convert length from minutes to seconds
    if args.length is None:
        args.length = 10
    data_length = args.length * 60 // 2

    data_dir = dirname(data_path)

    service, metric = basename(dirname(dirname(data_path))).split("_")
    case = basename(dirname(data_path))

    rp = join(result_path, f"{service}_{metric}_{case}.json")

    # == Load and Preprocess data ==
    data = pd.read_csv(data_path)

    # remove lat-50, only selecte lat-90
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]

    if "mm-tt" in data_path:
        time_col = data["time"]
        data = data.loc[:, data.columns.str.startswith("ts-")]
        data["time"] = time_col

    # == Filter to service-family nodes only (mirrors extract_samples.py logic) ==
    # A node is kept if node.rsplit("-", 1)[0] is in the service-base prefix set.
    # This retains both business services AND their stateful components
    # (e.g. ts-assurance-mongo kept alongside ts-assurance-service),
    # while dropping infra nodes (gke-*, loadgenerator, redis, etc.).
    if "RE2-TT" in data_path or "train-ticket" in data_path or "fse-tt" in data_path:
        _svc_base = _TT_SERVICE_BASE
    elif (
        "RE2-SS" in data_path
        or "sock-shop" in data_path
        or "fse-ss" in data_path
        or "my-sock-shop" in data_path
    ):
        _svc_base = _SS_SERVICE_BASE
    elif (
        "RE2-OB" in data_path or "online-boutique" in data_path or "fse-ob" in data_path
    ):
        _svc_base = _OB_SERVICE_BASE
    else:
        _svc_base = None

    if _svc_base is not None:
        data = data[
            [
                c
                for c in data.columns
                if c == "time" or c.split("_")[0].rsplit("-", 1)[0] in _svc_base
            ]
        ]

    # handle inf
    data = data.replace([np.inf, -np.inf], np.nan)

    # handle na
    data = data.ffill().fillna(0)

    with open(join(data_dir, "inject_time.txt")) as f:
        inject_time = int(f.readlines()[0].strip()) + args.tdelta
    # for metrics, minutes -> seconds // 2
    normal_df = data[data["time"] < inject_time].tail(args.length * 60 // 2)
    anomal_df = data[data["time"] >= inject_time].head(args.length * 60 // 2)

    data = pd.concat([normal_df, anomal_df], ignore_index=True)

    # num column, exclude time
    num_node = len(data.columns) - 1

    # rename latency
    data = data.rename(
        columns={
            c: c.replace("_latency-90", "_latency")
            for c in data.columns
            if c.endswith("_latency-90")
        }
    )

    # == Get SLI ===
    sli = None
    if "my-sock-shop" in data_path or "fse-ss" in data_path:
        sli = "front-end_cpu"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
    elif "sock-shop" in data_path:
        sli = "front-end_cpu"
        if f"{service}_lat_90" in data:
            sli = f"{service}_lat_90"
    elif "train-ticket" in data_path or "fse-tt" in data_path or "RE2-TT" in data_path:
        sli = "ts-ui-dashboard_latency"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
    elif (
        "online-boutique" in data_path
        or "fse-ob" in data_path
        or "RE2-OB" in data_path
        or "RE2-SS" in data_path
    ):
        sli = "frontend_latency"
        if f"{service}_latency" in data:
            sli = f"{service}_latency"
        elif "frontend_1" in data:
            sli = "frontend_1"
    else:
        raise ValueError("SLI not implemented")

    known_svcs = {c.split("_")[0] for c in data.columns if c != "time"}

    # Keep a reference to the preprocessed metric DataFrame for AD timestep metrics.
    # For multi-modal methods data is replaced with a dict below, so this must come first.
    _metric_df = data

    # For multi-modal methods, load all modalities and build the expected dict.
    # The metric key receives the already-preprocessed windowed DataFrame above.
    # Other modalities are loaded raw with basic NaN handling and split by inject_time
    # inside the method itself.
    if args.method in _MM_METHODS:
        def _load_modal(fname):
            fpath = join(data_dir, fname)
            _df = pd.read_csv(fpath)
            _df = _df.replace([np.inf, -np.inf], np.nan)
            _df = _df.ffill().fillna(0)
            return _df

        data = {
            "metric": _metric_df,
            "logs": _load_modal("logs.csv"),
            "logts": _load_modal("logts.csv"),
            "traces": _load_modal("traces.csv"),
            "tracets_err": _load_modal("tracets_err.csv"),
            "tracets_lat": _load_modal("tracets_lat.csv"),
            "cluster_info": None,
        }

    _logger.info(
        f"[{args.dataset}] Fault: {service}_{metric} | Run: {case} | Root Cause: {service}"
    )

    # == PROCESS ==
    func = globals()[args.method]

    try:
        out = func(
            data,
            inject_time,
            dataset=args.dataset,
            anomalies=None,
            dk_select_useful=False,
            sli=sli,
            verbose=False,
            n_iter=num_node,
            args=run_args,
            **args.params,
        )
        root_causes = out.get("ranks") or []
        ranks = _normalise_ranks(root_causes, known_svcs)
        row = {
            "dataset": args.dataset,
            "fault_type": f"{service}_{metric}",
            "run": case,
            "root_cause": service,
            "split": args.split,
            "model": args.method,
            "ac1": _acc_at_k(ranks, service, 1),
            "ac3": _acc_at_k(ranks, service, 3),
            "ac5": _acc_at_k(ranks, service, 5),
            "avg5": _avg_at_5(ranks, service),
        }
        for i in range(1, 11):
            row[f"pred_{i}"] = ranks[i - 1] if len(ranks) >= i else ""

        # ── Anomaly-detection metrics (all methods) ───────────────────────────
        # Methods in _AD_METHODS supply ad_detected / ad_detected_time themselves.
        # All other methods fall back to the ground-truth inject_time (oracle,
        # zero detection delay) so the output schema is uniform across methods.
        if "ad_detected" not in out:
            out.update(_ad_from_ground_truth(inject_time))

        ad_detected = out.get("ad_detected", False)
        ad_detected_time = out.get("ad_detected_time")
        ad_delay_s = (
            abs(float(ad_detected_time) - float(inject_time))
            if (ad_detected and ad_detected_time is not None)
            else float("nan")
        )
        row["ad_detected"] = int(ad_detected)
        row["ad_delay_s"] = ad_delay_s
        row["ad_delay_ts"] = (
            float(out["ad_detected_steps"])
            if (ad_detected and out.get("ad_detected_steps") is not None)
            else float("nan")
        )

        # Per-timestep binary-classification metrics (precision / recall / F1)
        if "time" in _metric_df.columns:
            t = _metric_df["time"].values.astype(float)
            y_true = (t >= float(inject_time)).astype(int)
            if ad_detected and ad_detected_time is not None:
                y_pred = (t >= float(ad_detected_time)).astype(int)
            else:
                y_pred = np.zeros(len(t), dtype=int)
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            ad_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            ad_recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            ad_f1 = (
                2 * ad_precision * ad_recall / (ad_precision + ad_recall)
                if (ad_precision + ad_recall) > 0
                else 0.0
            )
            row["ad_precision"] = ad_precision
            row["ad_recall"]    = ad_recall
            row["ad_f1"]        = ad_f1

        _logger.info(
            f"  -> {args.method.upper():<12} | Pred: {row['pred_1']} | "
            f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
        )
        # Write the full row so workers can resume independently from results/
        dump_json(filename=rp, data=row)
        return row

    except Exception as e:
        _logger.warning(
            f"  -> {args.method.upper()} FAILED on {service}_{metric}/{case}: {e}"
        )
        rp_fail = join(result_path, f"{service}_{metric}_{case}_failed.json")
        with open(rp_fail, "w") as f:
            json.dump({"error": str(e)}, f)
        return None


def _set_seed(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)


def run_once(run_args, out_dir):
    """Run baseline evaluation once, saving all outputs under out_dir."""
    global args, result_path, _logger

    args = run_args
    dataset = DATASET_MAP[args.dataset]

    data_paths = list(glob.glob(os.path.join(dataset, "**/metrics.csv"), recursive=True))
    if args.test is True:
        data_paths = data_paths[:2]
    else:
        data_paths = sorted(data_paths)
        train_paths, val_paths, test_paths = _split_data_paths(
            data_paths, seed=SPLIT_SEED, train_ratio=SPLIT_TRAIN_RATIO
        )
        data_paths = {"train": train_paths, "val": val_paths, "test": test_paths}[
            args.split
        ]
        print(
            f"[split] seed={SPLIT_SEED}, train_ratio={SPLIT_TRAIN_RATIO} → "
            f"{len(data_paths)} {args.split} paths"
        )

    # ── Chunk slicing (for Slurm array parallelism within one seed/dataset) ───
    n_chunks = getattr(args, "n_chunks", 1)
    chunk_id = getattr(args, "chunk_id", 0)
    if n_chunks > 1:
        data_paths = sorted(data_paths)
        chunk_size = -(-len(data_paths) // n_chunks)  # ceiling division
        data_paths = data_paths[chunk_id * chunk_size:(chunk_id + 1) * chunk_size]
        print(
            f"[chunk] {chunk_id + 1}/{n_chunks}: processing {len(data_paths)} cases"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result_path = str(out_dir / "results")
    os.makedirs(result_path, exist_ok=True)

    _logger = _build_logger(out_dir / "run.log")

    # ── Resume: scan results/ for previously completed full-row JSONs ─────────
    # Each worker writes the full row dict to results/{svc}_{met}_{case}.json.
    # This survives job kills and works safely across parallel workers since
    # every experiment has a unique filename.
    _completed_keys: set[str] = set()
    all_rows: list[dict] = []
    _prev_failed = 0
    for _rp in sorted(glob.glob(join(result_path, "*.json"))):
        if _rp.endswith("_failed.json"):
            _prev_failed += 1
            continue
        try:
            _r = load_json(_rp)
            # New format: full row dict with "fault_type" key.
            # Old format ({0: [ranks]}) is ignored and the experiment re-runs.
            if isinstance(_r, dict) and "fault_type" in _r:
                all_rows.append(_r)
                _completed_keys.add(f"{_r['fault_type']}_{_r['run']}")
        except Exception:
            pass

    if all_rows:
        _logger.info(
            f"Resuming: {len(all_rows)} completed rows found in results/"
            + (f", {_prev_failed} previously failed (will retry)" if _prev_failed else "")
        )
    else:
        _logger.info("Starting fresh — no completed results found in results/.")

    _logger.info(f"Output directory : {out_dir}")
    _logger.info(f"Dataset          : {args.dataset}")
    _logger.info(f"Method           : {args.method}")
    _logger.info(f"Split            : {args.split}")
    _logger.info(
        f"Cases            : {len(data_paths)} (seed={SPLIT_SEED}, train_ratio={SPLIT_TRAIN_RATIO})"
    )

    # Cap workers to the number of pending paths to avoid spawning idle processes
    n_workers = min(getattr(args, "workers", 1), max(len(data_paths), 1))
    _logger.info(f"Workers          : {n_workers}")

    start_time = datetime.now()
    _sorted_paths = sorted(data_paths)

    # Filter out already-completed samples so both sequential and parallel paths
    # benefit from the resume mechanism.
    _pending_paths = []
    _skipped = 0
    for _p in _sorted_paths:
        _svc, _met = basename(dirname(dirname(_p))).split("_")
        _case = basename(dirname(_p))
        _key = f"{_svc}_{_met}_{_case}"
        if _key in _completed_keys:
            _skipped += 1
        else:
            _pending_paths.append(_p)
    if _skipped:
        _logger.info(f"Skipped {_skipped} already-completed samples (resuming).")

    # Re-cap workers now that we know the pending count
    n_workers = min(n_workers, max(len(_pending_paths), 1))

    def _record_row(row):
        """Append result to the in-memory list. The JSON was written by the worker."""
        if row is None:
            return
        all_rows.append(row)
        _completed_keys.add(f"{row['fault_type']}_{row['run']}")

    try:
        if n_workers > 1 and _pending_paths:
            _logger.info(
                f"Parallel mode: dispatching {len(_pending_paths)} samples "
                f"across {n_workers} workers."
            )
            with Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(args, result_path, str(out_dir / "run.log")),
            ) as pool:
                for row in tqdm(
                    pool.imap_unordered(process, _pending_paths),
                    total=len(_pending_paths),
                    desc=f"{args.method}@{args.dataset}",
                ):
                    _record_row(row)
        else:
            # Sequential path — supports live resume via _completed_keys.
            for data_path in tqdm(_pending_paths, desc=f"{args.method}@{args.dataset}"):
                _record_row(process(data_path))
    except KeyboardInterrupt:
        _logger.warning("Run interrupted by user — saving partial results.")
    finally:
        end_time = datetime.now()
        time_taken = end_time - start_time
        processed = len(_pending_paths)
        avg_speed = round(time_taken.total_seconds() / max(processed, 1), 2)

        try:
            save_results(all_rows, out_dir, [args.dataset], _logger, args=args)
        except Exception as e:
            _logger.error(f"save_results failed: {e}", exc_info=True)
        _logger.info(f"Avg speed: {avg_speed}s/case | Total time: {time_taken}")

    return all_rows


def aggregate_repeat_results(repeat_dirs, repeats_root, run_args, parent_logger):
    """Average detailed.csv across all repeat dirs and write a summary report."""
    from prettytable import PrettyTable

    dfs = []
    for d in repeat_dirs:
        csv_path = Path(d) / "detailed.csv"
        if csv_path.exists():
            dfs.append(pd.read_csv(csv_path))

    if not dfs:
        parent_logger.warning("No detailed.csv files found across repeats — skipping aggregation.")
        return

    combined = pd.concat(dfs, ignore_index=True)
    numeric_cols = ["AC@1", "AC@3", "AC@5", "Avg@5"]
    ad_cols = [
        c for c in ["ad_precision", "ad_recall", "ad_f1", "ad_detected", "ad_delay_s", "ad_delay_ts"]
        if c in combined.columns
    ]

    # Averaged detailed CSV (grouped by fault type + run, averaged over repeats)
    group_keys = ["Dataset", "Fault Type", "Run", "Root Cause"]
    avg_cols = numeric_cols + ad_cols
    avg_detailed = combined.groupby(group_keys)[avg_cols].mean().reset_index()
    avg_csv = Path(repeats_root) / "repeats_avg_detailed.csv"
    avg_detailed.to_csv(avg_csv, index=False)
    parent_logger.info(f"  Averaged CSV    → {avg_csv}")

    # Human-readable report
    n = len(repeat_dirs)
    base_seed = run_args.seed
    report_file = Path(repeats_root) / "repeats_avg_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Average Report — {n} Repeat(s)\n")
        if base_seed is not None:
            f.write(f"Seeds : {base_seed} → {base_seed + n - 1}\n")
        f.write(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Arguments:\n")
        for k, v in sorted(vars(run_args).items()):
            f.write(f"  {k}: {v}\n")
        f.write("=" * 70 + "\n\n")

        for ds_name in combined["Dataset"].unique():
            sub = combined[combined["Dataset"] == ds_name]
            avg = sub[numeric_cols].mean()
            fault_kind = sub["Fault Type"].str.rsplit("_", n=1).str[-1]
            macro_avg5 = float(np.mean([
                sub[fault_kind == ft]["Avg@5"].mean()
                for ft in fault_kind.unique()
            ]))
            t = PrettyTable()
            t.field_names = ["Model", "Repeats", "AC@1", "AC@3", "AC@5", "Avg@5 (micro)", "Avg@5 (macro)"]
            t.add_row([
                run_args.method.upper(), n,
                f"{avg['AC@1']:.4f}", f"{avg['AC@3']:.4f}",
                f"{avg['AC@5']:.4f}", f"{avg['Avg@5']:.4f}",
                f"{macro_avg5:.4f}",
            ])
            f.write(f"[{ds_name}] Averaged Results (over {n} repeat(s))\n{t}\n\n")

            if ad_cols:
                ad_avg = sub[ad_cols].mean()
                f.write("[Anomaly Detection (averaged)]\n")
                for col in ad_cols:
                    f.write(f"  {col}: {ad_avg[col]:.4f}\n")
                f.write("\n")

        f.write("=" * 70 + "\n")

    parent_logger.info(f"  Averaged report → {report_file}")


def repeat_baselines(args):
    """Run run_once num_repeats times with different seeds, then aggregate results."""
    num_repeats = args.num_repeats
    base_seed = args.seed
    _run_tag = f"{args.dataset}_{args.method}_baseline"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if num_repeats == 1:
        if args.resume_dir is not None:
            out_dir = Path(args.resume_dir)
            if not out_dir.exists():
                raise FileNotFoundError(f"Resume directory not found: {out_dir}")
        else:
            out_dir = Path(_PROJECT_ROOT) / "outputs" / _run_tag / timestamp
        _set_seed(base_seed)
        run_once(args, out_dir)
        return

    repeats_root = (
        Path(_PROJECT_ROOT) / "outputs" / _run_tag
        / f"{timestamp}_repeats{num_repeats}_seed{base_seed}"
    )
    repeats_root.mkdir(parents=True, exist_ok=True)
    parent_logger = _build_logger(repeats_root / "repeats.log")

    repeat_dirs = []
    for i in range(num_repeats):
        seed = base_seed + i if base_seed is not None else None
        args.seed = seed
        _set_seed(seed)

        print(f"\n{'#'*70}")
        seed_str = f"  (seed={seed})" if seed is not None else ""
        print(f"  REPEAT {i + 1}/{num_repeats}{seed_str}")
        print(f"{'#'*70}")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repeats_root / (f"{ts}_seed{seed}" if seed is not None else f"{ts}_run{i+1}")
        run_once(args, out_dir)
        repeat_dirs.append(out_dir)

    args.seed = base_seed  # restore

    if repeat_dirs:
        print(f"\n{'='*70}")
        print(f"Aggregating results from {len(repeat_dirs)} repeat(s)…")
        aggregate_repeat_results(repeat_dirs, repeats_root, args, parent_logger)
        print(f"{'='*70}")


def main():
    args = parse_args()

    if args.seed is not None:
        _set_seed(args.seed)

    repeat_baselines(args)


if __name__ == "__main__":
    main()
