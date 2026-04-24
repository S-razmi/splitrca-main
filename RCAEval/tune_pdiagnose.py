"""Optuna hyper-parameter tuning for PDiagnose on the validation split.

Reuses the train/val/test split from main.py and optimises the hyper-parameters
listed in Table II of Hou et al. 2021 (plus the weights/threshold used inside
the anomaly score).  Objective: maximise mean Avg@5 over the validation cases.

Usage:
    python tune_pdiagnose.py --dataset re2-ob --n_trials 100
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
from rca_eval.e2e.pdiagnose import pdiagnose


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
        help="Time-series length in minutes (matches main.py).",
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
        help="Number of parallel worker processes for scoring validation cases (default: 1).",
    )
    p.add_argument(
        "--out_dir", type=str, default=join(_SCRIPT_DIR, "outputs", "pdiagnose_tuning")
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
    """Mirror main.process() up to (but not including) the func call.

    Returns a dict with the arguments needed to invoke pdiagnose, plus the
    ground-truth service for scoring.  Heavy I/O is done once per case and
    reused across trials.
    """
    service, metric = basename(dirname(dirname(data_path))).split("_")
    case = basename(dirname(data_path))
    data_dir = dirname(data_path)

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

    with open(join(data_dir, "inject_time.txt")) as f:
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

    run_args = argparse.Namespace()
    run_args.root_path = os.getcwd()
    run_args.data_path = data_path

    return {
        "data": data,
        "inject_time": inject_time,
        "dataset": dataset_key,
        "service": service,
        "metric": metric,
        "case": case,
        "known_svcs": known_svcs,
        "run_args": run_args,
    }


def _score_case(prepared, hparams):
    try:
        out = pdiagnose(
            prepared["data"],
            prepared["inject_time"],
            dataset=prepared["dataset"],
            anomalies=None,
            dk_select_useful=False,
            sli=None,
            verbose=False,
            args=prepared["run_args"],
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
        print(f"Exception for hp {hparams}, {e}")
        return {"ac1": 0, "ac3": 0, "ac5": 0, "avg5": 0.0}


def build_objective(prepared_cases):
    def objective(trial):
        T = trial.suggest_int("T", 10, 30)
        K = trial.suggest_int("K", 2, 20)
        ALPHA = trial.suggest_int("ALPHA", 1, 10)
        w1 = trial.suggest_float("W1", 0.05, 0.9)
        w2 = trial.suggest_float("W2", 0.05, max(0.05, 0.95 - w1))
        w3 = max(0.0, 1.0 - w1 - w2)
        # SCORE_THRESH = trial.suggest_float("SCORE_THRESH", 0.3, 0.8)
        # K_SIGMA = trial.suggest_float("K_SIGMA", 2.0, 5.0)
        # DENSITY_THRESH = trial.suggest_int("DENSITY_THRESH", 2, 30)
        # TIMESPAN_THRESH = trial.suggest_int("TIMESPAN_THRESH", 60, 300)
        # STDDEV_THRESH = trial.suggest_float("STDDEV_THRESH", 2.0, 15.0)

        hparams = dict(
            T=T,
            K=K,
            ALPHA=ALPHA,
            W1=w1,
            W2=w2,
            W3=w3,
            # SCORE_THRESH=SCORE_THRESH,
            # K_SIGMA=K_SIGMA,
            # DENSITY_THRESH=DENSITY_THRESH,
            # TIMESPAN_THRESH=TIMESPAN_THRESH,
            # STDDEV_THRESH=STDDEV_THRESH,
        )
        trial.set_user_attr("W3", w3)
        results = []
        for case in tqdm(prepared_cases):
            try:
                results.append(_score_case(case, hparams))
            except Exception as e:
                print(f"Exception for {hparams}, {e}")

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


def main():
    import optuna

    args = parse_args()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"pdiagnose_tune_{args.dataset}_{run_id}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Store the Optuna DB inside the run folder unless the caller overrides it.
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
    best_params = dict(best.params)
    best_params["W3"] = best.user_attrs.get("W3")

    result = {
        "dataset": args.dataset,
        "n_val_cases": len(prepared_cases),
        "n_trials": len(study.trials),
        "best_value_avg5": best.value,
        "best_AC@1": best.user_attrs.get("AC@1"),
        "best_AC@3": best.user_attrs.get("AC@3"),
        "best_AC@5": best.user_attrs.get("AC@5"),
        "best_params": best_params,
    }

    with open(out_dir / "best_params.json", "w") as f:
        json.dump(result, f, indent=2)

    trials_rows = []
    for t in study.trials:
        row = {
            "number": t.number,
            "value_avg5": t.value,
            **t.params,
            "W3": t.user_attrs.get("W3"),
            "AC@1": t.user_attrs.get("AC@1"),
            "AC@3": t.user_attrs.get("AC@3"),
            "AC@5": t.user_attrs.get("AC@5"),
        }
        trials_rows.append(row)
    pd.DataFrame(trials_rows).to_csv(out_dir / "trials.csv", index=False)

    _print_best_report(result, out_dir)


def _print_best_report(result, out_dir):
    sep = "=" * 60
    print(f"\n{sep}")
    print("  PDiagnose Hyper-Parameter Tuning — Best Trial Report")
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
    print(f"    T                : {bp['T']}")
    print(f"    K                : {bp['K']}")
    print(f"    ALPHA            : {bp['ALPHA']}")
    print(f"    W1 (KDE)         : {bp['W1']:.4f}")
    print(f"    W2 (WMA)         : {bp['W2']:.4f}")
    print(f"    W3 (mutation)    : {bp['W3']:.4f}")
    print(f"    SCORE_THRESH     : {bp['SCORE_THRESH']:.4f}")
    print(f"    K_SIGMA          : {bp['K_SIGMA']:.4f}")
    print(f"    DENSITY_THRESH   : {bp['DENSITY_THRESH']}")
    print(f"    TIMESPAN_THRESH  : {bp['TIMESPAN_THRESH']}")
    print(f"    STDDEV_THRESH    : {bp['STDDEV_THRESH']:.4f}")
    print(sep)
    print(f"  Saved → {out_dir}")
    print(sep)


if __name__ == "__main__":
    main()
