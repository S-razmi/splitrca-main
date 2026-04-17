"""Optuna hyper-parameter tuning for CIRCA on the validation split.

Reuses the train/val/test split from run_baselines.py and optimises the
hyper-parameters of both the PC graph-construction step and the RHT scoring
step.  Objective: maximise mean Avg@5 over the validation cases.

Tunable parameters
------------------
PC algorithm (causallearn):
    alpha         -- significance level for conditional independence tests
    indep_test    -- independence test (fisherz | gsq | chisq)
    stable        -- stable PC skeleton (order-independent)
    with_bg       -- apply background-knowledge edge constraints
    uc_rule       -- unshielded-collider orientation rule (0-3)
    uc_priority   -- priority for orienting unshielded colliders (-1 to 4)

RHT scoring:
    tau_max       -- maximum time lag for lagged parents
    use_confidence -- rank by zscore_conf() instead of raw z-score
    aggregator    -- aggregate per-timestep z-scores (max | mean)

CaseData windows:
    lookup_window -- total history window in data points
    detect_window -- anomaly window in data points
    lookahead     -- seconds after inject_time used as "current" time
    interval_s    -- assumed sampling interval in seconds

Usage:
    python tune_circa.py --dataset re2-ob --n_trials 100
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

_SCRIPT_DIR = dirname(abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, dirname(_SCRIPT_DIR))

from utils.service_names import (
    TT_BUSINESS_SERVICES,
    SS_BUSINESS_SERVICES,
    OB_BUSINESS_SERVICES,
)

from RCAEval.run_baselines import (
    _split_data_paths,
    _acc_at_k,
    _avg_at_5,
    _col_to_service,
    _normalise_ranks,
    DATASET_MAP,
    SPLIT_SEED,
    SPLIT_TRAIN_RATIO,
)
from rca_eval.e2e.circa import circa


_TT_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in TT_BUSINESS_SERVICES}
_SS_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in SS_BUSINESS_SERVICES}
_OB_SERVICE_BASE = {n.rsplit("-", 1)[0] for n in OB_BUSINESS_SERVICES}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="re2-ob", choices=list(DATASET_MAP.keys()))
    p.add_argument("--n_trials", type=int, default=100)
    p.add_argument(
        "--length",
        type=int,
        default=20,
        help="Time-series length in minutes (matches run_baselines.py).",
    )
    p.add_argument("--study_name", type=str, default=None)
    p.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL, e.g. sqlite:///tune.db.",
    )
    p.add_argument(
        "--max_val_cases",
        type=int,
        default=None,
        help="Cap val cases for faster tuning (default: use all).",
    )
    p.add_argument(
        "--n_workers",
        type=int,
        default=1,
        help="Number of parallel Optuna trial workers (default: 1).",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=join(_SCRIPT_DIR, "outputs", "circa_tuning"),
    )
    return p.parse_args()


def _resolve_val_paths(dataset_key):
    dataset_dir = DATASET_MAP[dataset_key]
    paths = sorted(glob.glob(join(dataset_dir, "**/metrics.csv"), recursive=True))
    _, val_paths, _ = _split_data_paths(
        paths,
        seed=SPLIT_SEED,
        train_ratio=SPLIT_TRAIN_RATIO,
    )
    return val_paths


def _prepare_case(data_path, dataset_key, length_min):
    """Load and preprocess one validation case.

    Mirrors the preprocessing in run_baselines.process() so that the data
    passed to circa() is identical to what the baseline runner uses.
    Returns a dict with everything needed to call circa() plus the
    ground-truth service for scoring.  Heavy I/O is done once per case and
    reused across all trials.
    """
    service, metric = basename(dirname(dirname(data_path))).split("_")
    case = basename(dirname(data_path))

    data = pd.read_csv(data_path)
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]

    if "mm-tt" in data_path:
        time_col = data["time"]
        data = data.loc[:, data.columns.str.startswith("ts-")]
        data["time"] = time_col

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

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.fillna(method="ffill").fillna(0)

    with open(join(dirname(data_path), "inject_time.txt")) as f:
        inject_time = int(f.readlines()[0].strip())

    normal_df = data[data["time"] < inject_time].tail(length_min * 60 // 2)
    anomal_df = data[data["time"] >= inject_time].head(length_min * 60 // 2)
    data = pd.concat([normal_df, anomal_df], ignore_index=True)

    data = data.rename(
        columns={
            c: c.replace("_latency-90", "_latency")
            for c in data.columns
            if c.endswith("_latency-90")
        }
    )

    known_svcs = {c.split("_")[0] for c in data.columns if c != "time"}

    return {
        "data": data,
        "inject_time": inject_time,
        "dataset": dataset_key,
        "service": service,
        "metric": metric,
        "case": case,
        "known_svcs": known_svcs,
    }


def _score_case(prepared, hparams):
    try:
        out = circa(
            prepared["data"],
            prepared["inject_time"],
            dataset=prepared["dataset"],
            **hparams,
        )
        ranks = _normalise_ranks(out.get("ranks") or [], prepared["known_svcs"])
        gt = prepared["service"]
        return {
            "ac1": _acc_at_k(ranks, gt, 1),
            "ac3": _acc_at_k(ranks, gt, 3),
            "ac5": _acc_at_k(ranks, gt, 5),
            "avg5": _avg_at_5(ranks, gt),
        }
    except Exception as e:
        print(f"Exception for hparams {hparams}: {e}")
        return {"ac1": 0, "ac3": 0, "ac5": 0, "avg5": 0.0}


def build_objective(prepared_cases):
    def objective(trial):
        hparams = dict(
            # PC algorithm
            alpha=trial.suggest_float("alpha", 0.01, 0.2),
            indep_test=trial.suggest_categorical("indep_test", ["fisherz", "gsq", "chisq"]),
            stable=trial.suggest_categorical("stable", [True, False]),
            with_bg=trial.suggest_categorical("with_bg", [True, False]),
            uc_rule=trial.suggest_int("uc_rule", 0, 3),
            uc_priority=trial.suggest_int("uc_priority", -1, 4),
            # RHT scoring
            tau_max=trial.suggest_int("tau_max", 0, 3),
            use_confidence=trial.suggest_categorical("use_confidence", [True, False]),
            aggregator=trial.suggest_categorical("aggregator", ["max", "mean"]),
            # CaseData windows
            lookup_window=trial.suggest_int("lookup_window", 60, 240),
            detect_window=trial.suggest_int("detect_window", 5, 30),
            lookahead=trial.suggest_int("lookahead", 60, 600),
            interval_s=trial.suggest_int("interval_s", 1, 15),
        )

        results = []
        for case in tqdm(prepared_cases, leave=False):
            try:
                results.append(_score_case(case, hparams))
            except Exception as e:
                print(f"Exception for {hparams}: {e}")
                continue

        avg5 = float(np.mean([r["avg5"] for r in results]))
        ac1 = float(np.mean([r["ac1"] for r in results]))
        ac3 = float(np.mean([r["ac3"] for r in results]))
        ac5 = float(np.mean([r["ac5"] for r in results]))
        trial.set_user_attr("AC@1", ac1)
        trial.set_user_attr("AC@3", ac3)
        trial.set_user_attr("AC@5", ac5)
        return avg5

    return objective


def _trial_callback(study, trial):
    print(
        f"  Trial {trial.number:>4d} | "
        f"Avg@5: {trial.value:.4f} | "
        f"AC@1: {trial.user_attrs.get('AC@1', 0):.4f} | "
        f"AC@3: {trial.user_attrs.get('AC@3', 0):.4f} | "
        f"AC@5: {trial.user_attrs.get('AC@5', 0):.4f} | "
        f"[best so far: {study.best_value:.4f}]"
    )


def _print_best_report(result, out_dir):
    sep = "=" * 60
    print(f"\n{sep}")
    print("  CIRCA Hyper-Parameter Tuning — Best Trial Report")
    print(sep)
    print(f"  Dataset     : {result['dataset']}")
    print(f"  Val cases   : {result['n_val_cases']}")
    print(f"  Trials run  : {result['n_trials']}")
    print(sep)
    print("  Validation Metrics")
    print(f"    Avg@5  : {result['best_value_avg5']:.4f}")
    print(f"    AC@1   : {result['best_AC@1']:.4f}")
    print(f"    AC@3   : {result['best_AC@3']:.4f}")
    print(f"    AC@5   : {result['best_AC@5']:.4f}")
    print(sep)
    print("  Best Hyper-Parameters")
    bp = result["best_params"]
    print(f"    [PC algorithm]")
    print(f"    alpha          : {bp['alpha']:.4f}")
    print(f"    indep_test     : {bp['indep_test']}")
    print(f"    stable         : {bp['stable']}")
    print(f"    with_bg        : {bp['with_bg']}")
    print(f"    uc_rule        : {bp['uc_rule']}")
    print(f"    uc_priority    : {bp['uc_priority']}")
    print(f"    [RHT scoring]")
    print(f"    tau_max        : {bp['tau_max']}")
    print(f"    use_confidence : {bp['use_confidence']}")
    print(f"    aggregator     : {bp['aggregator']}")
    print(f"    [CaseData windows]")
    print(f"    lookup_window  : {bp['lookup_window']}")
    print(f"    detect_window  : {bp['detect_window']}")
    print(f"    lookahead      : {bp['lookahead']}")
    print(f"    interval_s     : {bp['interval_s']}")
    print(sep)
    print(f"  Saved → {out_dir}")
    print(sep)


def main():
    import optuna

    args = parse_args()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"circa_tune_{args.dataset}_{run_id}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    storage = args.storage or f"sqlite:///{out_dir / 'study.db'}"

    val_paths = _resolve_val_paths(args.dataset)
    if args.max_val_cases is not None:
        val_paths = val_paths[: args.max_val_cases]
    print(
        f"[tune] dataset={args.dataset} | val_cases={len(val_paths)} | "
        f"n_trials={args.n_trials} | n_workers={args.n_workers}"
    )
    print(f"[tune] run dir : {out_dir}")

    print("[tune] preparing validation cases (one-time I/O)...")
    prepared_cases = []
    for p in tqdm(val_paths):
        try:
            prepared_cases.append(_prepare_case(p, args.dataset, args.length))
        except Exception as e:
            print(f"  skip {p}: {e}")

    if not prepared_cases:
        raise RuntimeError("[tune] no validation cases could be loaded — aborting.")

    study_name = args.study_name or run_name
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        load_if_exists=True,
    )
    study.optimize(
        build_objective(prepared_cases),
        n_trials=args.n_trials,
        n_jobs=args.n_workers,
        callbacks=[_trial_callback],
    )

    best = study.best_trial
    result = {
        "dataset": args.dataset,
        "n_val_cases": len(prepared_cases),
        "n_trials": len(study.trials),
        "best_value_avg5": best.value,
        "best_AC@1": best.user_attrs.get("AC@1"),
        "best_AC@3": best.user_attrs.get("AC@3"),
        "best_AC@5": best.user_attrs.get("AC@5"),
        "best_params": dict(best.params),
    }

    with open(out_dir / "best_params.json", "w") as f:
        json.dump(result, f, indent=2)

    trials_rows = []
    for t in study.trials:
        row = {
            "number": t.number,
            "value_avg5": t.value,
            **t.params,
            "AC@1": t.user_attrs.get("AC@1"),
            "AC@3": t.user_attrs.get("AC@3"),
            "AC@5": t.user_attrs.get("AC@5"),
        }
        trials_rows.append(row)
    pd.DataFrame(trials_rows).to_csv(out_dir / "trials.csv", index=False)

    _print_best_report(result, out_dir)


if __name__ == "__main__":
    main()
