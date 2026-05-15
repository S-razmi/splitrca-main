"""
tune.py – Hyperparameter search for FedRCA using Optuna (RandomSampler).

Usage examples
--------------
# 30 random trials, RE2-TT dataset, maximise val AD-F1
python tune.py --n_trials 30 --data_group RE2-TT --study_name fedrca_tune

# resume a previous study stored in SQLite
python tune.py --n_trials 50 --data_group RE2-TT \\
               --storage sqlite:///tune_results.db --study_name fedrca_tune

# parallel workers (each process loads the same SQLite study)
python tune.py --n_jobs 4 --n_trials 50 --data_group RE2-TT \\
               --storage sqlite:///tune_results.db --study_name fedrca_tune
"""

import argparse
import os
import random
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import optuna
from optuna.samplers import RandomSampler

# ── FedRCA internals ────────────────────────────────────────────────────────
from model.setup import prepare_datasets, setup_devices

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Search space
# ─────────────────────────────────────────────────────────────────────────────


def suggest_hyperparams(trial: optuna.Trial) -> dict:
    """Return a dict of hyperparameters sampled by Optuna."""
    # model = trial.suggest_categorical("model", ["gru", "tcn", "xlstm", "transformer"])
    # model = trial.suggest_categorical("model", ["xlstm"])
    model = "xlstm"
    params = dict(
        # ── architecture ──────────────────────────────────────────────────
        model=model,
        # hidden=trial.suggest_categorical("hidden", [8, 16, 32, 64]),
        hidden=16,
        # ── optimisation ─────────────────────────────────────────────────
        # lr=trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        lr=1e-3,
        # local_epoch=trial.suggest_int("local_epoch", 1, 10),
        local_epoch=1,
    )

    window_size = trial.suggest_int("window_size", 3, 19)
    min_norm_window = window_size + 1
    max_norm_window = 40 - window_size
    normalization_window_size = trial.suggest_int(
        "normalization_window_size", min_norm_window, max_norm_window
    )

    params.update(
        dict(
            # ── data / windowing ─────────────────────────────────────────────
            window_size=window_size,
            normalization_window_size=normalization_window_size,
            batch_size=1,
            # ── signal-based anomaly detection ──────────────────────────────
            ad_window=trial.suggest_int("ad_window", 5, 20),
            entropy_drop_thresh=trial.suggest_float("entropy_drop_thresh", 0.2, 0.8),
            entropy_floor=trial.suggest_float("entropy_floor", 0.1, 1.0),
            mean_elev_thresh=trial.suggest_float("mean_elev_thresh", 0.5, 5.0),
            mean_floor=trial.suggest_float("mean_floor", 0.1, 1.0),
            std_elev_thresh=trial.suggest_float("std_elev_thresh", 0.5, 5.0),
            std_floor=trial.suggest_float("std_floor", 0.1, 1.0),
            persistence=trial.suggest_int("persistence", 1, 5),
            min_signals_for_anomaly=trial.suggest_int("min_signals_for_anomaly", 2, 4),
            # rca_lookback=trial.suggest_int("rca_lookback", 0, 5),
            # pagerank_alpha=trial.suggest_float("pagerank_alpha", 0.1, 0.99),
        )
    )

    # ── model-specific ────────────────────────────────────────────────────
    if model == "tcn":
        params.update(
            tcn_levels=trial.suggest_int("tcn_levels", 1, 5),
            tcn_kernel=trial.suggest_categorical("tcn_kernel", [2, 3, 5, 7]),
            tcn_dropout=trial.suggest_float("tcn_dropout", 0.0, 0.5),
            # GRU defaults (unused but required by argparse namespace)
            gru_layers=1,
            gru_dropout=0.0,
        )
    elif model == "gru":
        params.update(
            gru_layers=trial.suggest_int("gru_layers", 1, 4),
            gru_dropout=trial.suggest_float("gru_dropout", 0.0, 0.5),
            # TCN defaults (unused)
            tcn_levels=3,
            tcn_kernel=3,
            tcn_dropout=0.1,
        )
    elif model == "xlstm":
        params.update(
            # xlstm_layers=trial.suggest_int("xlstm_layers", 1, 4),
            # xlstm_dropout=trial.suggest_float("xlstm_dropout", 0.0, 0.5),
            xlstm_layers=1,
            xlstm_dropout=0.1,
        )
    elif model == "transformer":
        params.update(
            transformer_layers=trial.suggest_int("transformer_layers", 1, 4),
            transformer_nhead=trial.suggest_categorical("transformer_nhead", [2, 4, 8]),
            transformer_dropout=trial.suggest_float("transformer_dropout", 0.0, 0.5),
        )

    return params


# ─────────────────────────────────────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────────────────────────────────────


def build_args(hp: dict, cli_args: argparse.Namespace) -> SimpleNamespace:
    """Merge tuned hyper-parameters with the fixed CLI arguments."""
    args = SimpleNamespace(
        # ── fixed (from CLI) ──────────────────────────────────────────────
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
        # ── tuned ──────────────────────────────────────────────────────
        **hp,
    )
    return args


def objective(trial: optuna.Trial, cli_args: argparse.Namespace) -> tuple[float, float]:
    """
    Multi-objective: minimise avg detection delay (steps), maximise GS RCA Macro-Avg@5.
    Returns (avg_delay_steps, gs_macro_avg5).
    """
    hp = suggest_hyperparams(trial)
    args = build_args(hp, cli_args)

    # Seed everything for reproducibility within each trial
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

    for dataset_dir in dirs:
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
            # Initial Sync
            if args.enable_fl:
                for client in clients:
                    server.sync_to_client(client)

            # Training Loop
            for round_idx in range(1, args.num_rounds + 1):
                for client in clients:
                    client.local_train(args.local_epoch)

                if args.enable_fl:
                    server.aggregate_weights(clients, weighted=True)
                    for client in clients:
                        server.sync_to_client(client)
        except Exception as exc:
            print(f"[Trial {trial.number}] training failed: {exc}")
            continue

        # Collect final-round F1 from each client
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
                # rca_lookback=args.rca_lookback,
                # pagerank_alpha=args.pagerank_alpha,
            )
            avg_delay = eval_res["avg_delay_steps"]
            abs_delay = abs(avg_delay)
            gs_avg5 = eval_res["gs_rca_macro_avg5"]

            print(
                f"\n[Trial {trial.number}] "
                f"Avg Delay = {avg_delay:.2f} steps (|delay|={abs_delay:.2f}) | "
                f"GS Macro-Avg@5 = {gs_avg5:.4f} | "
                f"Params: { {k: v for k, v in hp.items()} }"
            )
            return abs_delay, gs_avg5
        except Exception as exc:
            print(
                f"[Trial {trial.number}] Evaluation failed for client {client.id}: {exc}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optuna random-search hyperparameter tuning for FedRCA"
    )

    # ── Optuna settings ───────────────────────────────────────────────────
    parser.add_argument(
        "--n_trials", type=int, default=50, help="Number of Optuna trials to run."
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Parallel workers (requires --storage for >1).",
    )
    parser.add_argument(
        "--study_name",
        type=str,
        default="fedrca_tune",
        help="Name of the Optuna study.",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URI, e.g. sqlite:///tune.db",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Stop after this many seconds (wall clock).",
    )

    # ── Fixed experiment settings (not tuned) ─────────────────────────────
    parser.add_argument(
        "--data_group",
        nargs="+",
        type=str,
        default=["RE2-SS"],
        help="Dataset group(s) to use, e.g. RE2-TT RE3-SS",
    )
    parser.add_argument("--processed_dir", type=str, default="processed_data")
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=1,
        help="FL communication rounds (kept fixed during search).",
    )
    parser.add_argument("--enable_fl", type=bool, default=False)
    parser.add_argument("--use_logs", type=bool, default=True)
    parser.add_argument("--use_traces", type=bool, default=True)
    parser.add_argument("--use_metrics", type=bool, default=True)
    parser.add_argument("--from_cache", type=bool, default=True)
    parser.add_argument("--input_freq", type=str, default="15s")
    parser.add_argument("--split_ratio", type=float, default=0.4)
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Save the best weights based on validation F1.",
    )
    parser.add_argument(
        "--save_pickles",
        action="store_true",
        default=False,
        help="Save optional diagnostic pickle artifacts.",
    )
    parser.add_argument(
        "--load_weights",
        type=str,
        default="",
        help="Path to weights file to load. If provided, skips training.",
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli_args = parse_args()

    if cli_args.storage is None:
        opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
        os.makedirs(opt_dir, exist_ok=True)
        db_path = os.path.join(opt_dir, f"{cli_args.study_name}.db")
        cli_args.storage = f"sqlite:///{db_path}"

    sampler = RandomSampler(seed=cli_args.seed)

    # If an existing study has a different number of objectives, drop and recreate it.
    try:
        existing = optuna.load_study(
            study_name=cli_args.study_name, storage=cli_args.storage
        )
        if len(existing.directions) != 2:
            print(
                f"Existing study '{cli_args.study_name}' has {len(existing.directions)} objective(s); "
                f"dropping it to recreate with 2 objectives."
            )
            optuna.delete_study(
                study_name=cli_args.study_name, storage=cli_args.storage
            )
    except Exception:
        pass  # study doesn't exist yet — create_study will make it

    study = optuna.create_study(
        study_name=cli_args.study_name,
        directions=["minimize", "maximize"],  # minimize |delay|, maximize GS Avg@5
        sampler=sampler,
        storage=cli_args.storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, cli_args),
        n_trials=cli_args.n_trials,
        n_jobs=cli_args.n_jobs,
        timeout=cli_args.timeout,
        catch=(Exception,),
    )

    # ── Results summary (Pareto front) ────────────────────────────────────
    pareto = study.best_trials
    print("\n" + "=" * 70)
    print(f"Pareto-optimal trials ({len(pareto)} total):")
    for t in pareto:
        abs_delay, gs5 = t.values
        print(
            f"  Trial #{t.number:3d} | |Delay|={abs_delay:.2f} steps | GS Avg@5={gs5:.4f}"
        )
        for k, v in t.params.items():
            print(f"      {k:35s} = {v}")
    print("=" * 70)

    # ── Save Pareto front to a text file ──────────────────────────────────
    opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
    os.makedirs(opt_dir, exist_ok=True)
    results_path = os.path.join(opt_dir, "best_hyperparams.txt")
    with open(results_path, "w") as f:
        f.write(f"Study : {cli_args.study_name}\n")
        f.write(
            f"Objectives : minimize |avg_delay_steps|, maximize gs_rca_macro_avg5\n\n"
        )
        f.write(f"Pareto-optimal trials ({len(pareto)}):\n\n")
        for t in pareto:
            abs_delay, gs5 = t.values
            f.write(
                f"Trial #{t.number} | |Delay|={abs_delay:.2f} steps | GS Avg@5={gs5:.4f}\n"
            )
            for k, v in t.params.items():
                f.write(f"  {k} = {v}\n")
            f.write("\n")
    print(f"\nPareto front saved to: {results_path}")
