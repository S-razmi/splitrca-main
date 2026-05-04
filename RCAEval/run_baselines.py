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


if is_py312():
    from rca_eval.e2e import (
        baro,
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
    print("Please use Python 3.8 or 3.12")
    exit(1)

try:
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from rca_eval.e2e.causalrca import causalrca
except ImportError:
    pass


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
            "microrank",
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
        help="Perform smoke test on certain methods without fully run on all data",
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


# Methods that perform their own anomaly detection and return ad_* keys
_AD_METHODS = {"baro", "pdiagnose"}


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
            ad_cols = [c for c in ["ad_detected", "ad_delay_s", "ad_delay_ts"] if c in sub.columns]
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
                            "Mean Delay (s)",
                            "Median Delay (s)",
                            "Mean Delay (ts)",
                            "Median Delay (ts)",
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
                            ad_table.add_row([label, n_total, f"{det_rate:.4f}", mean_delay, med_delay, mean_delay_ts, med_delay_ts])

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
    data = data.fillna(method="ffill")
    data = data.fillna(0)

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
        dump_json(filename=rp, data={0: root_causes})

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

        # Anomaly detection metrics (only for methods that perform AD)
        if args.method in _AD_METHODS:
            ad_detected = out.get("ad_detected", False)
            ad_detected_time = out.get("ad_detected_time")
            ad_delay_s = (
                float(ad_detected_time) - float(inject_time)
                if (ad_detected and ad_detected_time is not None)
                else float("nan")
            )
            row["ad_detected"] = int(ad_detected)
            row["ad_delay_s"] = ad_delay_s
            row["ad_delay_ts"] = float(out["ad_detected_steps"]) if (ad_detected and out.get("ad_detected_steps") is not None) else float("nan")

        _logger.info(
            f"  -> {args.method.upper():<12} | Pred: {row['pred_1']} | "
            f"AC@1: {row['ac1']}, AC@3: {row['ac3']}, AC@5: {row['ac5']}"
        )
        return row

    except Exception as e:
        _logger.warning(
            f"  -> {args.method.upper()} FAILED on {service}_{metric}/{case}: {e}"
        )
        rp_fail = join(result_path, f"{service}_{metric}_{case}_failed.json")
        with open(rp_fail, "w") as f:
            json.dump({"error": str(e)}, f)
        return None


def main():
    global args, result_path, _logger

    args = parse_args()

    dataset = DATASET_MAP[args.dataset]

    # prepare input paths
    data_paths = list(glob.glob(os.path.join(dataset, "**/metrics.csv"), recursive=True))
    if args.test is True:
        data_paths = data_paths[:2]
    else:
        # Apply the same train/val/test split as the main training pipeline.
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

    # prepare output paths
    output_path = "output"
    result_path = join(output_path, "results")
    os.makedirs(result_path, exist_ok=True)

    start_time = datetime.now()
    _run_tag = f"{args.dataset}_{args.method}_baseline"

    if args.resume_dir is not None:
        _base_out_dir = Path(args.resume_dir)
        if not _base_out_dir.exists():
            raise FileNotFoundError(f"Resume directory not found: {_base_out_dir}")
    else:
        _timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _base_out_dir = Path(_PROJECT_ROOT) / "outputs" / _run_tag / _timestamp

    _base_out_dir.mkdir(parents=True, exist_ok=True)
    _logger = _build_logger(_base_out_dir / "run.log")

    _rows_jsonl = _base_out_dir / "rows.jsonl"

    # ── Load previously completed rows when resuming ─────────────────────────
    _completed_keys: set[str] = set()
    all_rows: list[dict] = []
    if _rows_jsonl.exists():
        with open(_rows_jsonl, "r", encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line:
                    _r = json.loads(_line)
                    all_rows.append(_r)
                    _completed_keys.add(f"{_r['fault_type']}_{_r['run']}")
        _logger.info(f"Resuming: loaded {len(all_rows)} previously completed rows.")

    _logger.info(f"Output directory : {_base_out_dir}")
    _logger.info(f"Dataset          : {args.dataset}")
    _logger.info(f"Method           : {args.method}")
    _logger.info(f"Split            : {args.split}")
    _logger.info(
        f"Cases            : {len(data_paths)} (seed={SPLIT_SEED}, train_ratio={SPLIT_TRAIN_RATIO})"
    )

    _sorted_paths = sorted(data_paths)
    _skipped = 0
    try:
        for data_path in tqdm(_sorted_paths):
            # Determine the sample key to check against completed set
            _svc, _met = basename(dirname(dirname(data_path))).split("_")
            _case = basename(dirname(data_path))
            _sample_key = f"{_svc}_{_met}_{_case}"
            if _sample_key in _completed_keys:
                _skipped += 1
                continue

            row = process(data_path)
            if row is not None:
                all_rows.append(row)
                _completed_keys.add(_sample_key)
                # Save immediately so progress survives a wallclock kill
                with open(_rows_jsonl, "a", encoding="utf-8") as _f:
                    _f.write(json.dumps(row) + "\n")
    except KeyboardInterrupt:
        _logger.warning("Run interrupted by user — saving partial results.")
    finally:
        if _skipped:
            _logger.info(f"Skipped {_skipped} already-completed samples.")

        end_time = datetime.now()
        time_taken = end_time - start_time
        avg_speed = round(
            time_taken.total_seconds() / max(len(_sorted_paths) - _skipped, 1), 2
        )

        # ======== SAVE RESULTS (same format as BaselineRCA/run_baselines.py) =====
        try:
            save_results(all_rows, _base_out_dir, [args.dataset], _logger, args=args)
        except Exception as e:
            _logger.error(f"save_results failed: {e}", exc_info=True)
        _logger.info(f"Avg speed: {avg_speed}s/case | Total time: {time_taken}")


if __name__ == "__main__":
    main()
