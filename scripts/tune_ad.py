"""
Hyperparameter tuning for anomaly-detection baselines.

Uses Optuna (TPE sampler) on the validation split — the same split produced
by run_ad.py — and maximises the mean per-timestep F1 score across all
validation cases.

Supported methods: nsigma, spot, birch, unibcp, bocpd

Usage
-----
    python tune_ad.py --method nsigma --dataset re2-ob
    python tune_ad.py --method bocpd  --dataset re2-ob --n_trials 200
    python tune_ad.py --method spot   --dataset re2-ob --n_trials 100 \\
                      --storage sqlite:///tune_ad_spot.db

Output
------
outputs/ad_tuning/<method>_<dataset>_<timestamp>/
    best_params.json     best hyperparameters + val metrics
    trials.csv           per-trial log
    study.db             Optuna SQLite storage (optional)
"""

import argparse
import glob
import json
import os
import sys
import warnings
from datetime import datetime
from os.path import abspath, basename, dirname, join
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

_PROJECT_ROOT = dirname(abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from utils.service_names import (
    TT_BUSINESS_SERVICES,
    SS_BUSINESS_SERVICES,
    OB_BUSINESS_SERVICES,
)
from scripts.run_ad import (
    _split_data_paths,
    DATASET_MAP,
    PROCESSED_DATASET_MAP,
    SPLIT_SEED,
    SPLIT_TRAIN_RATIO,
    _TT_SERVICE_BASE,
    _SS_SERVICE_BASE,
    _OB_SERVICE_BASE,
)
from baselines.ad import METHODS as _AD_METHODS
from baselines.ad import spot as _spot_mod, birch as _birch_mod

# ── Argument parsing ───────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Tune AD baseline hyperparameters with Optuna.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--method",
        required=True,
        choices=list(_AD_METHODS.keys()),
        help="AD method to tune.",
    )
    p.add_argument(
        "--dataset",
        default="re2-ob",
        choices=list(DATASET_MAP.keys()),
        help="Dataset to tune on (uses its validation split).",
    )
    p.add_argument(
        "--n_trials",
        type=int,
        default=100,
        help="Number of Optuna trials.",
    )
    p.add_argument(
        "--length",
        type=int,
        default=20,
        help="Window half-size in minutes (must match run_ad.py --length).",
    )
    p.add_argument(
        "--max_val_cases",
        type=int,
        default=None,
        help="Cap number of val cases for faster iteration (default: use all).",
    )
    p.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL, e.g. sqlite:///tune_ad.db (enables parallelism).",
    )
    p.add_argument(
        "--study_name",
        type=str,
        default=None,
        help="Optuna study name (auto-generated if omitted).",
    )
    p.add_argument(
        "--n_workers",
        type=int,
        default=1,
        help="Parallel Optuna workers (use with --storage for true parallelism).",
    )
    p.add_argument(
        "--objective",
        type=str,
        default="delay",
        choices=["f1", "detection_rate", "delay", "mcc"],
        help=(
            "Objective to optimise: "
            "'delay' (default) = minimise mean |detected_step - inject_step| "
            "(non-detection penalised with full window length); "
            "'f1' = maximise mean per-timestep F1; "
            "'detection_rate' = maximise fraction of detected cases; "
            "'mcc' = maximise mean Matthews correlation coefficient."
        ),
    )
    p.add_argument(
        "--calibration",
        type=str,
        default="supervised",
        choices=["supervised", "unsupervised"],
        dest="calibration",
        help=(
            "supervised (default): for SPOT/BIRCH, fit a global scaler+EVT on "
            "training normals once and reuse across val trials — no leakage. "
            "For other methods, inject_time is passed per-case (they ignore or use "
            "it safely). unsupervised: inject_time is never passed; each case uses "
            "its first half as the baseline window."
        ),
    )
    p.add_argument(
        "--use-processed",
        action="store_true",
        dest="use_processed",
        help=(
            "Tune on multimodal features.csv (logs+traces+metrics) from "
            "processed_data/RE2/<DATASET>/ instead of the raw metrics.csv. "
            "Run build_multimodal_features.py first. "
            "Only supported for re2-ob, re2-ss, re2-tt."
        ),
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=join(_PROJECT_ROOT, "outputs", "ad_tuning"),
        help="Root directory for tuning outputs.",
    )
    return p.parse_args()


# ── Data loading ───────────────────────────────────────────────────────────────


def _all_data_paths(dataset_key: str, use_processed: bool = False) -> list[str]:
    if use_processed:
        if dataset_key not in PROCESSED_DATASET_MAP:
            raise ValueError(
                f"--use-processed only supported for "
                f"{list(PROCESSED_DATASET_MAP.keys())}, got {dataset_key!r}"
            )
        root = PROCESSED_DATASET_MAP[dataset_key]
        return sorted(glob.glob(join(root, "**/features.csv"), recursive=True))
    return sorted(
        glob.glob(join(DATASET_MAP[dataset_key], "**/metrics.csv"), recursive=True)
    )


def _resolve_val_paths(dataset_key: str, use_processed: bool = False) -> list[str]:
    paths = _all_data_paths(dataset_key, use_processed)
    _, val_paths, _ = _split_data_paths(
        paths, seed=SPLIT_SEED, train_ratio=SPLIT_TRAIN_RATIO
    )
    return val_paths


def _fit_tune_supervised_calibration(
    method: str,
    train_paths: list,
    dataset_key: str,
    length_min: int,
    use_processed: bool,
) -> dict:
    """Fit a global calibration object from training normals for SPOT/BIRCH.

    Reuses _prepare_case() so preprocessing is identical to the tuning loop.
    Returns {} for methods that don't support global calibration.
    """
    fitters = {
        "spot": _spot_mod.fit_calibration,
        "birch": _birch_mod.fit_calibration,
    }
    fitter = fitters.get(method)
    if fitter is None:
        return {}

    normal_dfs = []
    for p in train_paths:
        c = _prepare_case(p, dataset_key, length_min, use_processed=use_processed)
        if c is None:
            continue
        normal_df = c["data"][c["data"]["time"] < c["inject_time"]].copy()
        metric_cols = [col for col in normal_df.columns if col != "time"]
        if metric_cols and len(normal_df) > 0:
            normal_dfs.append(normal_df[metric_cols])

    if not normal_dfs:
        return {}

    print(
        f"[tune_ad] Fitting global {method} calibration "
        f"on {len(normal_dfs)} training normal windows..."
    )
    return fitter(normal_dfs)


def _prepare_case(
    data_path: str,
    dataset_key: str,
    length_min: int,
    use_processed: bool = False,
) -> dict | None:
    """Load, preprocess, and cache one validation case.

    Mirrors the preprocessing in run_ad.py::process() exactly so that
    hyperparameter scores are comparable to the final evaluation.
    """
    try:
        data_dir = dirname(data_path)
        service, metric = basename(dirname(dirname(data_path))).split("_")
        case = basename(dirname(data_path))

        data = pd.read_csv(data_path)

        if not use_processed:
            data = data.loc[:, ~data.columns.str.endswith("_latency-50")]

            if "mm-tt" in data_path:
                tc = data["time"]
                data = data.loc[:, data.columns.str.startswith("ts-")]
                data["time"] = tc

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
                    [
                        c
                        for c in data.columns
                        if c == "time" or c.split("_")[0].rsplit("-", 1)[0] in _svc_base
                    ]
                ]

        data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        with open(join(data_dir, "inject_time.txt")) as f:
            inject_time = int(f.readlines()[0].strip())

        step_size = 15 if use_processed else 2
        data_length = length_min * 60 // step_size
        normal_df = data[data["time"] < inject_time].tail(data_length)
        anomal_df = data[data["time"] >= inject_time].head(data_length)
        data = pd.concat([normal_df, anomal_df], ignore_index=True)

        if not use_processed:
            data = data.rename(
                columns={
                    c: c.replace("_latency-90", "_latency")
                    for c in data.columns
                    if c.endswith("_latency-90")
                }
            )

        # Index of the first row in the anomaly period (= len of normal window).
        # Computed once here so _score_case never has to touch the time column.
        inject_step = int(np.sum(data["time"].values < float(inject_time)))

        return {
            "data": data,
            "inject_time": float(inject_time),
            "inject_step": inject_step,
            "service": service,
            "metric": metric,
            "case": case,
        }
    except Exception as exc:
        print(f"  [prepare] skip {data_path}: {exc}")
        return None


# ── Per-case scoring ───────────────────────────────────────────────────────────


def _score_case(
    prepared: dict,
    detect_fn,
    params: dict,
    calibration: str = "supervised",
    calibration_dict: dict = None,
) -> dict:
    """Run one AD method and return AD metrics for a single case."""
    data = prepared["data"]
    inject_time = prepared["inject_time"]
    inject_step = prepared["inject_step"]  # row index where anomaly period begins
    max_delay_ts = len(data)  # penalty for non-detection (worst case)

    # Global supervised calibration (SPOT/BIRCH): pre-fitted scaler — no inject_time.
    # Per-case supervised (other methods): pass inject_time for their own calibration.
    # Unsupervised: inject_time is never passed.
    global_cal = calibration_dict or None
    if global_cal:
        detect_inject_time = None
    elif calibration == "supervised":
        detect_inject_time = inject_time
    else:
        detect_inject_time = None

    try:
        out = detect_fn(
            data.copy(),
            inject_time=detect_inject_time,
            calibration=global_cal,
            **params,
        )
    except Exception:
        return {
            "ad_detected": 0,
            "f1": 0.0,
            "delay_s": float("nan"),
            "delay_ts": float(max_delay_ts),
            "detected": False,
        }

    ad_detected = bool(out.get("ad_detected", False))
    ad_detected_time = out.get("ad_detected_time")
    ad_detected_steps = out.get("ad_detected_steps")

    # ── Timestep delay ───────────────────────────────────────────────────────
    # Absolute difference between the detected row and the inject row.
    # Non-detection is penalised with the full window length so the optimiser
    # cannot "win" by never firing.
    if ad_detected and ad_detected_steps is not None:
        delay_ts = abs(int(ad_detected_steps) - inject_step)
    else:
        delay_ts = float(max_delay_ts)

    # ── Seconds delay (for reporting) ────────────────────────────────────────
    delay_s = (
        float(ad_detected_time) - inject_time
        if (ad_detected and ad_detected_time is not None)
        else float("nan")
    )

    # ── Per-timestep F1 ──────────────────────────────────────────────────────
    if "time" in data.columns:
        t_arr = data["time"].values.astype(float)
        y_true = (t_arr >= inject_time).astype(int)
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
    else:
        f1 = 0.0
        mcc = 0.0

    return {
        "ad_detected": int(ad_detected),
        "f1": f1,
        "mcc": mcc,
        "delay_s": delay_s,
        "delay_ts": delay_ts,
        "detected": ad_detected,
    }


# ── Search spaces ──────────────────────────────────────────────────────────────
# Each method returns a dict of params from a trial suggestion.


def _suggest_nsigma(trial) -> dict:
    """
    N-Sigma search space.

    k            : sigma multiplier — wider band → fewer false positives
                   but may miss subtle anomalies.
    startsfrom   : burn-in length — more data → stabler mean/std estimate.
    """
    return dict(
        # k: number of standard deviations for the anomaly band.
        #   Typical range: 2–6; smaller → more sensitive, larger → more conservative.
        k=trial.suggest_int("k", 2, 6),
        # startsfrom: index from which to start checking.
        #   Must be large enough for a stable mean/std (≥30 recommended).
        startsfrom=trial.suggest_categorical("startsfrom", [30, 50, 100, 150, 200]),
    )


def _suggest_spot(trial) -> dict:
    """
    dSPOT search space.

    q      : risk level (expected false-alarm rate per step per column).
    level  : quantile of calibration data for the initial POT threshold.
    depth  : moving-average window for drift subtraction (0 = plain SPOT).
    """
    return dict(
        # q: target false-alarm rate.  Smaller → higher threshold → fewer alarms.
        q=trial.suggest_categorical("q", [1e-5, 1e-4, 1e-3, 1e-2]),
        # level: POT quantile.  0.80–0.98; lower gives more exceedances for GPD fitting.
        level=trial.suggest_categorical("level", [0.80, 0.85, 0.90, 0.95]),
        # depth: drift window length (timesteps).  0 disables drift correction.
        depth=trial.suggest_categorical("depth", [0, 5, 10, 20]),
        # max_excess: max stored exceedances.  Higher → better GPD fit; slower refit.
        max_excess=trial.suggest_categorical("max_excess", [100, 200, 300]),
    )


def _suggest_birch(trial) -> dict:
    """
    BIRCH search space.

    threshold        : CF sub-cluster radius — smaller → finer clusters.
    branching_factor : max CF entries per node.
    score_percentile : percentile of training distances used as anomaly threshold.
    """
    return dict(
        # threshold: BIRCH branching threshold (CF radius).
        #   Smaller → more clusters; larger → coarser partitioning.
        threshold=trial.suggest_categorical("threshold", [0.3, 0.5, 0.7, 1.0, 1.5]),
        # branching_factor: max sub-clusters per node.  25–100 is typical.
        branching_factor=trial.suggest_categorical("branching_factor", [25, 50, 100]),
        # score_percentile: training-distance percentile used as anomaly cutoff.
        #   Higher → fewer positives (more conservative).
        score_percentile=trial.suggest_categorical(
            "score_percentile", [90.0, 95.0, 99.0]
        ),
    )


def _suggest_unibcp(trial) -> dict:
    """
    UniBCP search space (Normal-Gamma conjugate prior parameters).

    kappa0      : prior weight on mu0; small → non-informative mean prior.
    alpha0      : prior shape for precision (≈ half the pseudo-sample count).
    beta0       : prior rate for precision (scale of prior variance belief).
    min_segment : minimum allowed segment length; prevents degenerate splits.
    """
    return dict(
        # kappa0: prior precision weight on the mean.
        #   Very small (0.0001–0.01) = non-informative; data dominates.
        kappa0=trial.suggest_categorical("kappa0", [0.0001, 0.001, 0.01, 0.1]),
        # alpha0: prior shape parameter for the precision (Gamma prior).
        #   Larger → stronger prior belief that variance is near beta0/alpha0.
        alpha0=trial.suggest_categorical("alpha0", [0.5, 1.0, 2.0]),
        # beta0: prior rate parameter for the precision.
        #   Together with alpha0 sets the prior mean variance = beta0/alpha0.
        beta0=trial.suggest_categorical("beta0", [0.5, 1.0, 2.0]),
        # min_segment: minimum timesteps in each segment.
        #   Prevents trivially short segments at the series edges.
        min_segment=trial.suggest_categorical("min_segment", [5, 10, 20, 30]),
    )


def _suggest_bocpd(trial) -> dict:
    """
    BOCPD search space.

    hazard_lambda : expected run length (steps between changepoints).
                    Larger → assumes fewer changepoints → more conservative.
    col_filter    : if True, restrict to latency/error columns (BARO default).
    """
    return dict(
        # hazard_lambda: 1/hazard_lambda is the prior probability of a changepoint
        #   at each step.  Typical range: 50–500; larger = fewer false alarms.
        hazard_lambda=trial.suggest_categorical(
            "hazard_lambda", [50, 100, 150, 200, 250, 300, 400, 500]
        ),
        # col_filter: restrict to latency/error columns (True = BARO default).
        #   False uses all metric columns.
        col_filter=trial.suggest_categorical("col_filter", [True, False]),
    )


_SUGGEST_FNS = {
    "nsigma": _suggest_nsigma,
    "spot": _suggest_spot,
    "birch": _suggest_birch,
    "unibcp": _suggest_unibcp,
    "bocpd": _suggest_bocpd,
}


# ── Optuna objective ───────────────────────────────────────────────────────────


def build_objective(
    method: str,
    prepared_cases: list[dict],
    objective_metric: str,
    calibration: str = "supervised",
    calibration_dict: dict = None,
):
    detect_fn = _AD_METHODS[method]
    suggest_fn = _SUGGEST_FNS[method]

    def objective(trial):
        params = suggest_fn(trial)

        scores = []
        for case in prepared_cases:
            result = _score_case(
                case,
                detect_fn,
                params,
                calibration=calibration,
                calibration_dict=calibration_dict,
            )
            scores.append(result)

        n = len(scores)
        det_rate = float(np.mean([s["ad_detected"] for s in scores]))
        mean_f1 = float(np.mean([s["f1"] for s in scores]))
        mean_mcc = float(np.mean([s["mcc"] for s in scores]))
        # delay_ts: always defined (non-detection gets max_delay_ts penalty)
        mean_delay_ts = float(np.mean([s["delay_ts"] for s in scores]))
        # delay_s: only for reference; may contain NaN for non-detected cases
        delays_s = [
            s["delay_s"] for s in scores if not np.isnan(s.get("delay_s", float("nan")))
        ]
        mean_delay_s = float(np.mean(np.abs(delays_s))) if delays_s else float("nan")

        trial.set_user_attr("detection_rate", det_rate)
        trial.set_user_attr("mean_f1", mean_f1)
        trial.set_user_attr("mean_mcc", mean_mcc)
        trial.set_user_attr("mean_abs_delay_ts", mean_delay_ts)
        trial.set_user_attr("mean_abs_delay_s", mean_delay_s)
        trial.set_user_attr("n_cases", n)

        if objective_metric == "f1":
            return mean_f1
        elif objective_metric == "detection_rate":
            return det_rate
        elif objective_metric == "mcc":
            return mean_mcc
        else:  # "delay" — minimise mean absolute timestep delay
            return mean_delay_ts

    return objective


def _trial_callback(study, trial):
    direction = "↑" if study.direction.name == "MAXIMIZE" else "↓"
    delay_ts = trial.user_attrs.get("mean_abs_delay_ts", float("nan"))
    delay_s = trial.user_attrs.get("mean_abs_delay_s", float("nan"))
    print(
        f"  Trial {trial.number:>4d} | "
        f"|delay| {delay_ts:.1f} ts ({delay_s:.1f}s) | "
        f"F1: {trial.user_attrs.get('mean_f1', 0):.4f} | "
        f"MCC: {trial.user_attrs.get('mean_mcc', 0):.4f} | "
        f"Det: {trial.user_attrs.get('detection_rate', 0):.4f} | "
        f"[best {direction}: {study.best_value:.4f}]"
    )


# ── Reporting ──────────────────────────────────────────────────────────────────


def _print_report(result: dict):
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"  AD Hyperparameter Tuning — Best Trial Report")
    print(sep)
    print(f"  Method      : {result['method']}")
    print(f"  Dataset     : {result['dataset']}")
    print(f"  Objective   : {result['objective']}")
    print(f"  Val cases   : {result['n_val_cases']}")
    print(f"  Trials run  : {result['n_trials']}")
    print(sep)
    print("  Validation Metrics (best trial)")
    print(f"    Mean |delay| (ts)  : {result['best_mean_abs_delay_ts']:.2f}")
    print(f"    Mean |delay| (s)   : {result['best_mean_abs_delay_s']}")
    print(f"    Detection rate     : {result['best_detection_rate']:.4f}")
    print(f"    Mean F1            : {result['best_mean_f1']:.4f}")
    print(f"    Mean MCC           : {result['best_mean_mcc']:.4f}")
    print(sep)
    print("  Best Hyperparameters")
    for k, v in result["best_params"].items():
        print(f"    {k:<22} : {v}")
    print(sep)
    print(f"  Saved → {result['out_dir']}")
    print(sep)


# ── Entry point ────────────────────────────────────────────────────────────────


def main():
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    args = parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.method}_{args.dataset}_{run_id}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_processed = getattr(args, "use_processed", False)
    calibration = getattr(args, "calibration", "supervised")

    # Resolve all paths so we can split into train + val
    all_paths = _all_data_paths(args.dataset, use_processed=use_processed)
    train_paths, val_paths, _ = _split_data_paths(
        all_paths, seed=SPLIT_SEED, train_ratio=SPLIT_TRAIN_RATIO
    )
    if args.max_val_cases is not None:
        val_paths = val_paths[: args.max_val_cases]

    print(
        f"[tune_ad] method={args.method} | dataset={args.dataset} | "
        f"features={'multimodal' if use_processed else 'metrics'} | "
        f"val_cases={len(val_paths)} | n_trials={args.n_trials} | "
        f"objective={args.objective}"
    )
    print(f"[tune_ad] output: {out_dir}")

    # Fit global supervised calibration from training normals (SPOT/BIRCH only).
    # Must happen before loading val cases so we have the calibration_dict ready.
    if calibration == "supervised":
        global_calibration = _fit_tune_supervised_calibration(
            args.method, train_paths, args.dataset, args.length, use_processed
        )
    else:
        global_calibration = {}

    # Pre-load validation cases (avoids repeated I/O inside each trial)
    print("[tune_ad] loading validation cases...")
    prepared_cases = []
    for p in tqdm(val_paths):
        c = _prepare_case(p, args.dataset, args.length, use_processed=use_processed)
        if c is not None:
            prepared_cases.append(c)

    if not prepared_cases:
        raise RuntimeError("[tune_ad] no valid cases loaded — aborting.")

    print(f"[tune_ad] {len(prepared_cases)} cases ready.")

    # Optuna study
    storage = args.storage or f"sqlite:///{out_dir / 'study.db'}"
    study_name = args.study_name or run_name

    direction = "minimize" if args.objective == "delay" else "maximize"
    sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        direction=direction,
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        load_if_exists=True,
    )

    objective_fn = build_objective(
        args.method,
        prepared_cases,
        args.objective,
        calibration=calibration,
        calibration_dict=global_calibration or None,
    )

    study.optimize(
        objective_fn,
        n_trials=args.n_trials,
        n_jobs=args.n_workers,
        callbacks=[_trial_callback],
    )

    # Collect results
    best = study.best_trial

    result = {
        "method": args.method,
        "dataset": args.dataset,
        "objective": args.objective,
        "n_val_cases": len(prepared_cases),
        "n_trials": len(study.trials),
        "best_value": best.value,
        "best_mean_abs_delay_ts": best.user_attrs.get(
            "mean_abs_delay_ts", float("nan")
        ),
        "best_mean_abs_delay_s": best.user_attrs.get("mean_abs_delay_s", float("nan")),
        "best_detection_rate": best.user_attrs.get("detection_rate", float("nan")),
        "best_mean_f1": best.user_attrs.get("mean_f1", float("nan")),
        "best_mean_mcc": best.user_attrs.get("mean_mcc", float("nan")),
        "best_params": dict(best.params),
        "out_dir": str(out_dir),
    }

    # Save best params
    with open(out_dir / "best_params.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save per-trial log
    trial_rows = []
    for t in study.trials:
        row = {
            "number": t.number,
            "value": t.value,
            "mean_abs_delay_ts": t.user_attrs.get("mean_abs_delay_ts"),
            "mean_abs_delay_s": t.user_attrs.get("mean_abs_delay_s"),
            "mean_f1": t.user_attrs.get("mean_f1"),
            "mean_mcc": t.user_attrs.get("mean_mcc"),
            "detection_rate": t.user_attrs.get("detection_rate"),
            **t.params,
        }
        trial_rows.append(row)
    pd.DataFrame(trial_rows).to_csv(out_dir / "trials.csv", index=False)

    _print_report(result)


if __name__ == "__main__":
    main()
