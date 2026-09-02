"""
tune_model.py – Tune ONE prediction model's architecture params for splitrca
using Optuna (RandomSampler).

Unlike tune_ml.py (which also searches over `model` as a categorical choice),
this script fixes --model to a single family (lstm / gru / tcn / transformer)
and searches only that family's architecture / optimisation parameters:
    hidden, lr, weight_decay, local_epoch, and the model-specific params
    (e.g. lstm_layers/lstm_dropout, tcn_levels/tcn_kernel/tcn_dropout, ...).

Windowing / signal-detection parameters (window_size, normalization_window_size,
ad_window, ...) are NOT tuned here — they are read from a best_hyperparams.txt
produced by a previous tune_algo.py run (--algo_params_file), or fall back to
built-in defaults.

Objective: minimise the average validation reconstruction loss (val_rec_loss).
Lower reconstruction error on normal pre-fault data means the model has learned
a tighter normality baseline, which improves anomaly sensitivity.

This is meant to be launched once per model family, e.g. as 4 separate SLURM
array tasks (see slurm/slurm_tune_model.sh).

Usage examples
--------------
# 50 trials tuning the LSTM architecture on RE2-SS
python tune_model.py --model lstm --n_trials 50 --data_group RE2-SS

# Tune the TCN ("cnn") architecture, explicit algo-params source
python tune_model.py --model tcn --n_trials 50 --data_group RE2-OB \\
    --algo_params_file outputs/splitrca_tune_RE2-OB/best_hyperparams.txt

# Resume / parallel
python tune_model.py --model transformer --n_trials 100 --data_group RE2-TT \\
    --storage sqlite:///tune_model_transformer.db \\
    --study_name splitrca_tune_model_transformer --n_jobs 4
"""

import argparse
import json
import os
import random
import re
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
# Algorithm-params loader  (reads best_hyperparams.txt, same as tune_ml.py)
# ─────────────────────────────────────────────────────────────────────────────

_ALGO_PARAMS = {
    "window_size",
    "normalization_window_size",
    "ad_window",
    "entropy_drop_thresh",
    "mean_elev_thresh",
    "std_elev_thresh",
    "rca_lookback",
}


def _infer_algo_params_file(data_group: list[str] | str, outbase: str) -> str | None:
    """Derive a default algo-params path from the dataset name.

    RE2-OB  →  <outbase>/splitrca_tune_RE2-OB/best_hyperparams.txt
    """
    key = data_group[0] if isinstance(data_group, list) else data_group
    candidate = os.path.join(outbase, f"splitrca_tune_{key}", "best_hyperparams.txt")
    return candidate if Path(candidate).exists() else None


def load_best_algo_params(filepath: str) -> dict:
    """Parse best_hyperparams.txt and return the best trial's algo params.

    Selects the Pareto trial with the highest GS Avg@5 score.
    Only keys that belong to *algorithm* parameters are returned.
    """
    text = Path(filepath).read_text()
    lines = text.splitlines()

    trials: list[dict] = []
    current: dict | None = None

    for line in lines:
        # Header line:  "Trial #N | Avg Delay=X.XX steps | GS Avg@5=Y.YYYY"
        m = re.match(r"Trial #\d+\s*\|.*Avg Delay=([0-9.]+).*GS Avg@5=([0-9.]+)", line)
        if m:
            current = {"_delay": float(m.group(1)), "_gs": float(m.group(2))}
            trials.append(current)
            continue

        if current is not None:
            # Param line:  "  param_name = value"
            m2 = re.match(r"\s+([\w_]+)\s*=\s*(\S+)", line)
            if m2:
                k, raw = m2.group(1), m2.group(2)
                try:
                    current[k] = int(raw)
                except ValueError:
                    current[k] = float(raw)

    if not trials:
        return {}

    best = max(trials, key=lambda t: t["_gs"])
    # Keep only recognised algo params
    return {k: v for k, v in best.items() if k in _ALGO_PARAMS}


# ─────────────────────────────────────────────────────────────────────────────
# Model search space
# ─────────────────────────────────────────────────────────────────────────────


def suggest_model_hyperparams(trial: optuna.Trial, model: str) -> dict:
    """Sample architecture / optimisation hyperparameters for a single fixed model."""
    params = dict(
        model=model,
        hidden=trial.suggest_categorical("hidden", [8, 16, 32, 64, 128]),
        lr=trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        local_epoch=trial.suggest_int("local_epoch", 1, 10),
        batch_size=1,
    )

    if model == "tcn":
        params.update(
            tcn_levels=trial.suggest_int("tcn_levels", 1, 5),
            tcn_kernel=trial.suggest_categorical("tcn_kernel", [2, 3, 5, 7]),
            tcn_dropout=trial.suggest_float("tcn_dropout", 0.0, 0.5),
        )
    elif model == "gru":
        params.update(
            gru_layers=trial.suggest_int("gru_layers", 1, 4),
            gru_dropout=trial.suggest_float("gru_dropout", 0.0, 0.5),
        )
    elif model == "lstm":
        params.update(
            lstm_layers=trial.suggest_int("lstm_layers", 1, 4),
            lstm_dropout=trial.suggest_float("lstm_dropout", 0.0, 0.5),
        )
    elif model == "transformer":
        params.update(
            transformer_layers=trial.suggest_int("transformer_layers", 1, 4),
            transformer_nhead=trial.suggest_categorical("transformer_nhead", [2, 4, 8]),
            transformer_dropout=trial.suggest_float("transformer_dropout", 0.0, 0.5),
        )
    else:
        raise ValueError(f"Unsupported model family for tuning: {model!r}")

    return params


# ─────────────────────────────────────────────────────────────────────────────
# Build args
# ─────────────────────────────────────────────────────────────────────────────


def build_args(
    model_hp: dict,
    algo_params: dict,
    cli_args: argparse.Namespace,
) -> SimpleNamespace:
    """Merge tuned model params + fixed algo params + CLI settings into a namespace."""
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
        horizon=cli_args.horizon,
        use_logs=cli_args.use_logs,
        use_traces=cli_args.use_traces,
        use_metrics=cli_args.use_metrics,
        from_cache=cli_args.from_cache,
        input_freq=cli_args.input_freq,
        split_ratio=cli_args.split_ratio,
        normalization=cli_args.normalization,
        repeat=None,
        save_weights=cli_args.save_weights,
        save_pickles=cli_args.save_pickles,
        load_weights=cli_args.load_weights,
        # ── LR scheduler (fixed — not part of the architecture search) ────
        lr_factor=cli_args.lr_factor,
        lr_patience=cli_args.lr_patience,
        # ── windowing / normalisation params (from algo-params file or defaults) ──
        window_size=algo_params.get("window_size", 10),
        normalization_window_size=algo_params.get("normalization_window_size", 27),
        # AD params are not used for the recon-loss objective but evaluate() needs them
        ad_window=algo_params.get("ad_window", 10),
        entropy_drop_thresh=algo_params.get("entropy_drop_thresh", 0.4),
        mean_elev_thresh=algo_params.get("mean_elev_thresh", 2.0),
        std_elev_thresh=algo_params.get("std_elev_thresh", 2.0),
        rca_lookback=algo_params.get("rca_lookback", 0),
        # ── tuned model params ─────────────────────────────────────────────
        **model_hp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────────────────────────────────────


def objective(
    trial: optuna.Trial,
    cli_args: argparse.Namespace,
    algo_params: dict,
) -> float:
    """Minimise the average validation reconstruction loss (val_rec_loss).

    Reconstruction loss is averaged across all clients / datasets, for the
    single model family fixed via --model.
    """
    model_hp = suggest_model_hyperparams(trial, cli_args.model)
    args = build_args(model_hp, algo_params, cli_args)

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

    rec_losses: list[float] = []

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
                normalization=args.normalization,
            )
        except Exception as exc:
            print(
                f"[Trial {trial.number}] Data loading failed for {dataset_dir.name}: {exc}"
            )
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
                    client.train(args.local_epoch)
                    client.calibrate()
                if args.enable_fl:
                    server.aggregate_weights(clients, weighted=True)
                    for client in clients:
                        server.sync_to_client(client)
        except Exception as exc:
            print(f"[Trial {trial.number}] Training failed: {exc}")
            continue

        try:
            for client in clients:
                eval_res = client.evaluate(
                    loader_name="val",
                    ad_window=args.ad_window,
                    entropy_drop_thresh=args.entropy_drop_thresh,
                    mean_elev_thresh=args.mean_elev_thresh,
                    std_elev_thresh=args.std_elev_thresh,
                    rca_lookback=args.rca_lookback,
                )
                rec_losses.append(eval_res["val_rec_loss"])
        except Exception as exc:
            print(f"[Trial {trial.number}] Evaluation failed: {exc}")

    if not rec_losses:
        raise optuna.exceptions.TrialPruned("No clients produced a valid result.")

    avg_rec_loss = float(np.mean(rec_losses))
    print(
        f"\n[Trial {trial.number}] "
        f"Model={cli_args.model} | Recon Loss={avg_rec_loss:.6f} | "
        f"params: { {k: v for k, v in model_hp.items()} }"
    )
    return avg_rec_loss


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optuna architecture-parameter tuning for a single splitrca "
        "prediction model (algo/windowing params fixed from file)."
    )

    parser.add_argument(
        "--model",
        type=str,
        # required=True,
        default="gru",
        choices=["lstm", "gru", "tcn", "transformer"],
        help="Model family to tune. 'tcn' is the CNN-based node model.",
    )

    # ── Optuna ────────────────────────────────────────────────────────────
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--study_name", type=str, default=None)
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=None)

    # ── Algo-params source ────────────────────────────────────────────────
    parser.add_argument(
        "--algo_params_file",
        type=str,
        default=None,
        help=(
            "Path to best_hyperparams.txt produced by tune_algo.py. "
            "Defaults to outputs/splitrca_tune_{DATASET_NAME}/best_hyperparams.txt "
            "(e.g. outputs/splitrca_tune_RE2-OB/best_hyperparams.txt)."
        ),
    )

    # ── LR scheduler (fixed, not tuned) ────────────────────────────────────
    parser.add_argument("--lr_factor", type=float, default=0.0)
    parser.add_argument("--lr_patience", type=int, default=8)

    # ── Dataset / experiment ──────────────────────────────────────────────
    parser.add_argument("--data_group", nargs="+", type=str, default=["RE2-TT"])
    parser.add_argument("--processed_dir", type=str, default="processed_data")
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_rounds", type=int, default=1)
    parser.add_argument("--enable_fl", type=bool, default=False)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--use_logs", type=bool, default=False)
    parser.add_argument("--use_traces", type=bool, default=False)
    parser.add_argument("--use_metrics", type=bool, default=True)
    parser.add_argument("--from_cache", type=bool, default=True)
    parser.add_argument("--input_freq", type=str, default="1s")
    parser.add_argument("--split_ratio", type=float, default=0.4)
    parser.add_argument(
        "--normalization",
        choices=[
            "rolling",
            "minmax",
            "zscore",
            "per_dataset_robust",
            "per_dataset_zscore",
            "per_dataset_first_n_score",
        ],
        default="minmax",
        help="Normalization strategy passed to prepare_datasets (see main.py --normalization).",
    )
    parser.add_argument("--save_weights", action="store_true")
    parser.add_argument("--save_pickles", action="store_true", default=False)
    parser.add_argument("--load_weights", type=str, default="")

    args = parser.parse_args()
    if args.study_name is None:
        args.study_name = f"splitrca_tune_model_{args.model}"
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli_args = parse_args()

    # ── Resolve algo params (optional — only window sizes are needed) ─────
    algo_file = cli_args.algo_params_file or _infer_algo_params_file(
        cli_args.data_group, cli_args.outbase
    )

    if algo_file and Path(algo_file).exists():
        algo_params = load_best_algo_params(algo_file)
        print(f"[tune_model] Loaded algo params from: {algo_file}")
        for k, v in algo_params.items():
            print(f"  {k} = {v}")
    else:
        algo_params = {}
        print(
            "[tune_model] No algo params file found — using built-in defaults for "
            "window_size and normalization_window_size."
        )

    # ── Optuna storage ────────────────────────────────────────────────────
    if cli_args.storage is None:
        opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
        os.makedirs(opt_dir, exist_ok=True)
        cli_args.storage = (
            f"sqlite:///{os.path.join(opt_dir, cli_args.study_name + '.db')}"
        )

    sampler = RandomSampler(seed=cli_args.seed)

    try:
        existing = optuna.load_study(
            study_name=cli_args.study_name, storage=cli_args.storage
        )
        if len(existing.directions) != 1:
            print(
                f"Dropping existing study '{cli_args.study_name}' (wrong # objectives)."
            )
            optuna.delete_study(
                study_name=cli_args.study_name, storage=cli_args.storage
            )
    except Exception:
        pass

    study = optuna.create_study(
        study_name=cli_args.study_name,
        direction="minimize",
        sampler=sampler,
        storage=cli_args.storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, cli_args, algo_params),
        n_trials=cli_args.n_trials,
        n_jobs=cli_args.n_jobs,
        timeout=cli_args.timeout,
        catch=(Exception,),
    )

    # ── Results summary ───────────────────────────────────────────────────
    best_trial = study.best_trial
    print("\n" + "=" * 70)
    print(
        f"Best trial: #{best_trial.number} | Model={cli_args.model} | "
        f"Recon Loss={best_trial.value:.6f}"
    )
    for k, v in best_trial.params.items():
        print(f"  {k:35s} = {v}")
    print("=" * 70)

    # ── Save text summary ─────────────────────────────────────────────────
    opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
    os.makedirs(opt_dir, exist_ok=True)

    summary_path = os.path.join(opt_dir, "best_model_params.txt")
    with open(summary_path, "w") as f:
        f.write(f"Study : {cli_args.study_name}\n")
        f.write(f"Model : {cli_args.model}\n")
        f.write("Objective : minimize val_rec_loss\n\n")
        f.write(
            f"Best trial: #{best_trial.number} | Recon Loss={best_trial.value:.6f}\n"
        )
        for k, v in best_trial.params.items():
            f.write(f"  {k} = {v}\n")
    print(f"Summary saved to: {summary_path}")

    # ── Save best model params as JSON (for use by tune_algo.py / main.py) ─
    json_path = os.path.join(opt_dir, "best_model_params.json")
    best_params = dict(best_trial.params)
    best_params["model"] = cli_args.model
    with open(json_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Best model params (Trial #{best_trial.number}) saved to: {json_path}")
