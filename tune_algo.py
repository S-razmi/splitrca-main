"""
tune_algo.py – Tune signal-detection / windowing parameters for FedRCA.

The following parameters are searched:
    window_size, normalization_window_size,
    ad_window, entropy_drop_thresh, entropy_floor,
    mean_elev_thresh, mean_floor,
    std_elev_thresh, std_floor,
    persistence, min_signals_for_anomaly.

ML model parameters (model, hidden, lr, etc.) are treated as *fixed*.
They are loaded from the JSON file produced by tune_ml.py
(--ml_params_file, default: outputs/fedrca_tune_ml/best_ml_params.json).
If that file does not exist, the built-in DEFAULT_ML_PARAMS are used.

Output
------
After the search the best Pareto-front params are written to:
    <outbase>/<study_name>/best_hyperparams.txt   ← same format as legacy tune.py

Usage examples
--------------
# 50 trials, RE2-SS, ML params from tune_ml.py output
python tune_algo.py --n_trials 50 --data_group RE2-SS

# Override the ML-params source
python tune_algo.py --n_trials 50 --data_group RE2-OB \\
    --ml_params_file outputs/fedrca_tune_ml_OB/best_ml_params.json

# Resume / parallel
python tune_algo.py --n_trials 100 --data_group RE2-TT \\
    --storage sqlite:///tune_algo.db --study_name fedrca_tune_algo --n_jobs 4
"""

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import optuna
from optuna.samplers import RandomSampler

from model.setup import prepare_datasets, setup_devices

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Default ML params  (used when best_ml_params.json is not found)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_ML_PARAMS: dict = {
    "model": "xlstm",
    "hidden": 16,
    "lr": 1e-3,
    "local_epoch": 1,
    "batch_size": 1,
    # model-specific defaults
    "xlstm_layers": 1,
    "xlstm_dropout": 0.1,
    # unused-model defaults (required by downstream namespace checks)
    "gru_layers": 1,
    "gru_dropout": 0.0,
    "tcn_levels": 3,
    "tcn_kernel": 3,
    "tcn_dropout": 0.1,
}


# ─────────────────────────────────────────────────────────────────────────────
# ML-params loader
# ─────────────────────────────────────────────────────────────────────────────


def _infer_ml_params_file(data_group: list[str] | str, outbase: str) -> str | None:
    """Derive a default ML-params path from the dataset name.

    RE2-OB  →  <outbase>/fedrca_tune_ml_OB/best_ml_params.json  (dataset-specific)
               <outbase>/fedrca_tune_ml/best_ml_params.json      (fallback)
    """
    key = data_group[0] if isinstance(data_group, list) else data_group
    suffix = key.split("-")[-1]
    for candidate in [
        os.path.join(outbase, f"fedrca_tune_ml_{suffix}", "best_ml_params.json"),
        os.path.join(outbase, "fedrca_tune_ml", "best_ml_params.json"),
    ]:
        if Path(candidate).exists():
            return candidate
    return None


def load_ml_params(filepath: str) -> dict:
    """Load ML params from a JSON file produced by tune_ml.py."""
    with open(filepath) as f:
        return json.load(f)


def _fill_model_defaults(params: dict) -> dict:
    """Ensure all model-family keys exist (set to sensible defaults)."""
    model = params.get("model", "xlstm")

    family_defaults: dict[str, dict] = {
        "xlstm": {"xlstm_layers": 1, "xlstm_dropout": 0.1},
        "gru": {"gru_layers": 1, "gru_dropout": 0.0,
                "tcn_levels": 3, "tcn_kernel": 3, "tcn_dropout": 0.1},
        "tcn": {"tcn_levels": 3, "tcn_kernel": 3, "tcn_dropout": 0.1,
                "gru_layers": 1, "gru_dropout": 0.0},
        "transformer": {"transformer_layers": 2, "transformer_nhead": 4,
                        "transformer_dropout": 0.1},
    }
    for k, v in family_defaults.get(model, {}).items():
        params.setdefault(k, v)

    params.setdefault("batch_size", 1)
    return params


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm search space
# ─────────────────────────────────────────────────────────────────────────────


def suggest_algo_hyperparams(trial: optuna.Trial) -> dict:
    """Sample signal-detection / windowing hyperparameters.

    ML model parameters are NOT part of this search space.
    """
    window_size = trial.suggest_int("window_size", 3, 19)
    min_norm_window = window_size + 1
    max_norm_window = max(min_norm_window + 1, 40 - window_size)

    return dict(
        window_size=window_size,
        normalization_window_size=trial.suggest_int(
            "normalization_window_size", min_norm_window, max_norm_window
        ),
        ad_window=trial.suggest_int("ad_window", 5, 20),
        entropy_drop_thresh=trial.suggest_float("entropy_drop_thresh", 0.2, 0.8),
        entropy_floor=trial.suggest_float("entropy_floor", 0.1, 1.0),
        mean_elev_thresh=trial.suggest_float("mean_elev_thresh", 0.5, 5.0),
        mean_floor=trial.suggest_float("mean_floor", 0.1, 1.0),
        std_elev_thresh=trial.suggest_float("std_elev_thresh", 0.5, 5.0),
        std_floor=trial.suggest_float("std_floor", 0.1, 1.0),
        persistence=trial.suggest_int("persistence", 1, 5),
        min_signals_for_anomaly=trial.suggest_int("min_signals_for_anomaly", 2, 4),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Build args
# ─────────────────────────────────────────────────────────────────────────────


def build_args(
    algo_hp: dict,
    ml_params: dict,
    cli_args: argparse.Namespace,
) -> SimpleNamespace:
    """Merge fixed ML params + tuned algo params + CLI settings."""
    return SimpleNamespace(
        # ── CLI fixed ─────────────────────────────────────────────────────
        seed=cli_args.seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
        data_group=cli_args.data_group,
        data_group_name=(
            "_".join(cli_args.data_group)
            if isinstance(cli_args.data_group, list)
            else cli_args.data_group
        ),
        processed_dir=cli_args.processed_dir,
        outbase=cli_args.outbase,
        num_rounds=cli_args.num_rounds,
        enable_fl=cli_args.enable_fl,
        use_logs=cli_args.use_logs,
        use_traces=cli_args.use_traces,
        use_metrics=cli_args.use_metrics,
        from_cache=cli_args.from_cache,
        input_freq=cli_args.input_freq,
        split_ratio=cli_args.split_ratio,
        repeat=None,
        save_weights=cli_args.save_weights,
        save_pickles=cli_args.save_pickles,
        load_weights=cli_args.load_weights,
        # ── fixed ML params ───────────────────────────────────────────────
        **ml_params,
        # ── tuned algo params (applied last to avoid key clashes) ─────────
        **algo_hp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────────────────────────────────────


def objective(
    trial: optuna.Trial,
    cli_args: argparse.Namespace,
    ml_params: dict,
) -> tuple[float, float]:
    """Minimise |avg_delay|, maximise GS RCA Macro-Avg@5."""
    algo_hp = suggest_algo_hyperparams(trial)
    args = build_args(algo_hp, ml_params, cli_args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    processed_root = Path(args.processed_dir)
    dirs = [
        tb
        for phase in sorted(processed_root.iterdir())
        if phase.is_dir()
        for tb in sorted(phase.iterdir())
        if tb.is_dir()
    ]
    dirs = [d for d in dirs if d.name in args.data_group]

    if not dirs:
        raise optuna.exceptions.TrialPruned(
            f"No datasets found matching {args.data_group}"
        )

    exclude_features = [
        "trace-in-edge-cv",
        "trace-out-edge-reqcount",
        "trace-in-edge-reqcount",
        "trace-in-edge-p95",
        "trace-cp-ratio",
        "trace-out-edge-cv",
        "trace-cp-contribution",
        "trace-out-edge-p95",
    ]

    for dataset_dir in dirs:
        try:
            splited_data = prepare_datasets(
                dataset=dataset_dir,
                batch_size=args.batch_size,
                seed=args.seed,
                train_ratio=args.split_ratio,
                use_logs=args.use_logs,
                use_traces=args.use_traces,
                use_metrics=args.use_metrics,
                from_cache=args.from_cache,
                input_freq=args.input_freq,
                exclude_features=exclude_features,
                normalization_window_size=args.normalization_window_size,
            )
        except Exception as exc:
            print(f"[Trial {trial.number}] Data loading failed for {dataset_dir.name}: {exc}")
            continue

        if not splited_data:
            continue

        try:
            clients, server, _ = setup_devices(splited_data, args)
        except Exception as exc:
            print(f"[Trial {trial.number}] setup_devices failed: {exc}")
            continue

        try:
            if args.enable_fl:
                for client in clients:
                    server.sync_to_client(client)

            for _ in range(1, args.num_rounds + 1):
                for client in clients:
                    client.local_train(args.local_epoch)
                if args.enable_fl:
                    server.aggregate_weights(clients, weighted=True)
                    for client in clients:
                        server.sync_to_client(client)
        except Exception as exc:
            print(f"[Trial {trial.number}] Training failed: {exc}")
            continue

        try:
            eval_res = client.evaluate(
                loader_name="val",
                ad_window=args.ad_window,
                entropy_drop_thresh=args.entropy_drop_thresh,
                entropy_floor=args.entropy_floor,
                mean_elev_thresh=args.mean_elev_thresh,
                mean_floor=args.mean_floor,
                std_elev_thresh=args.std_elev_thresh,
                std_floor=args.std_floor,
                persistence=args.persistence,
                min_signals_for_anomaly=args.min_signals_for_anomaly,
            )
            avg_delay = eval_res["avg_delay_steps"]
            abs_delay = abs(avg_delay)
            gs_avg5 = eval_res["gs_rca_macro_avg5"]

            print(
                f"\n[Trial {trial.number}] "
                f"|Delay|={abs_delay:.2f} | GS Avg@5={gs_avg5:.4f} | "
                f"Algo params: { {k: v for k, v in algo_hp.items()} }"
            )
            return abs_delay, gs_avg5
        except Exception as exc:
            print(f"[Trial {trial.number}] Evaluation failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optuna algo-parameter tuning for FedRCA (ML params fixed from file)"
    )

    # ── Optuna ────────────────────────────────────────────────────────────
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--study_name", type=str, default="fedrca_tune_algo")
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=None)

    # ── ML-params source ──────────────────────────────────────────────────
    parser.add_argument(
        "--ml_params_file",
        type=str,
        default=None,
        help=(
            "Path to best_ml_params.json produced by tune_ml.py. "
            "Searched automatically under <outbase>/fedrca_tune_ml*/. "
            "Falls back to DEFAULT_ML_PARAMS when not found."
        ),
    )

    # ── Dataset / experiment ──────────────────────────────────────────────
    parser.add_argument("--data_group", nargs="+", type=str, default=["RE2-SS"])
    parser.add_argument("--processed_dir", type=str, default="processed_data")
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_rounds", type=int, default=1)
    parser.add_argument("--enable_fl", type=bool, default=False)
    parser.add_argument("--use_logs", type=bool, default=True)
    parser.add_argument("--use_traces", type=bool, default=True)
    parser.add_argument("--use_metrics", type=bool, default=True)
    parser.add_argument("--from_cache", type=bool, default=True)
    parser.add_argument("--input_freq", type=str, default="15s")
    parser.add_argument("--split_ratio", type=float, default=0.4)
    parser.add_argument("--save_weights", action="store_true")
    parser.add_argument("--save_pickles", action="store_true", default=False)
    parser.add_argument("--load_weights", type=str, default="")

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli_args = parse_args()

    # ── Resolve ML params ─────────────────────────────────────────────────
    ml_file = cli_args.ml_params_file or _infer_ml_params_file(
        cli_args.data_group, cli_args.outbase
    )

    if ml_file and Path(ml_file).exists():
        ml_params = _fill_model_defaults(load_ml_params(ml_file))
        print(f"[tune_algo] Loaded ML params from: {ml_file}")
    else:
        ml_params = dict(DEFAULT_ML_PARAMS)
        source = ml_file or "(no path found)"
        print(
            f"[tune_algo] ML params file not found ({source}). "
            "Using DEFAULT_ML_PARAMS."
        )

    for k, v in ml_params.items():
        print(f"  {k} = {v}")

    # ── Optuna storage ────────────────────────────────────────────────────
    if cli_args.storage is None:
        opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
        os.makedirs(opt_dir, exist_ok=True)
        cli_args.storage = f"sqlite:///{os.path.join(opt_dir, cli_args.study_name + '.db')}"

    sampler = RandomSampler(seed=cli_args.seed)

    try:
        existing = optuna.load_study(
            study_name=cli_args.study_name, storage=cli_args.storage
        )
        if len(existing.directions) != 2:
            print(f"Dropping existing study '{cli_args.study_name}' (wrong # objectives).")
            optuna.delete_study(study_name=cli_args.study_name, storage=cli_args.storage)
    except Exception:
        pass

    study = optuna.create_study(
        study_name=cli_args.study_name,
        directions=["minimize", "maximize"],
        sampler=sampler,
        storage=cli_args.storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, cli_args, ml_params),
        n_trials=cli_args.n_trials,
        n_jobs=cli_args.n_jobs,
        timeout=cli_args.timeout,
        catch=(Exception,),
    )

    # ── Results summary ───────────────────────────────────────────────────
    pareto = study.best_trials
    print("\n" + "=" * 70)
    print(f"Pareto-optimal algo trials ({len(pareto)} total):")
    for t in pareto:
        abs_delay, gs5 = t.values
        print(f"  Trial #{t.number:3d} | |Delay|={abs_delay:.2f} | GS Avg@5={gs5:.4f}")
        for k, v in t.params.items():
            print(f"      {k:35s} = {v}")
    print("=" * 70)

    # ── Save Pareto front  (same format as legacy tune.py) ────────────────
    opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
    os.makedirs(opt_dir, exist_ok=True)

    results_path = os.path.join(opt_dir, "best_hyperparams.txt")
    with open(results_path, "w") as f:
        f.write(f"Study : {cli_args.study_name}\n")
        f.write("Objectives : minimize |avg_delay_steps|, maximize gs_rca_macro_avg5\n\n")
        f.write(f"Pareto-optimal trials ({len(pareto)}):\n\n")
        for t in pareto:
            abs_delay, gs5 = t.values
            f.write(f"Trial #{t.number} | |Delay|={abs_delay:.2f} steps | GS Avg@5={gs5:.4f}\n")
            for k, v in t.params.items():
                f.write(f"  {k} = {v}\n")
            f.write("\n")
    print(f"\nPareto front saved to: {results_path}")
