"""
tune.py – Hyperparameter search for splitrca using Optuna (RandomSampler).

Usage examples
--------------
# 30 random trials, RE2-TT dataset, maximise val AD-F1
python tune.py --n_trials 30 --data_group RE2-TT --study_name splitrca_tune

# resume a previous study stored in SQLite
python tune.py --n_trials 50 --data_group RE2-TT \\
               --storage sqlite:///tune_results.db --study_name splitrca_tune

# parallel workers (each process loads the same SQLite study)
python tune.py --n_jobs 4 --n_trials 50 --data_group RE2-TT \\
               --storage sqlite:///tune_results.db --study_name splitrca_tune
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

# ── splitrca internals ────────────────────────────────────────────────────────
from model.setup import prepare_datasets, setup_devices
from utils.h5_io import load_sequence_h5

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Normal-step budget
# ─────────────────────────────────────────────────────────────────────────────


def get_min_normal_steps(processed_dir: str, data_group) -> int:
    """Peek at one sequence per matching dataset and return the minimum normal-step count."""
    processed_root = Path(processed_dir)
    dirs = [
        tb
        for phase in sorted(processed_root.iterdir())
        if phase.is_dir()
        for tb in sorted(phase.iterdir())
        if tb.is_dir()
    ]
    dirs = [d for d in dirs if d.name in data_group]

    min_normal = float("inf")
    for dataset_dir in dirs:
        for fault_dir in sorted(dataset_dir.iterdir()):
            if not fault_dir.is_dir() or fault_dir.name.startswith("_"):
                continue
            for run_dir in sorted(fault_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                seq_path = run_dir / "sequence.h5"
                if not seq_path.exists():
                    continue
                sequence = load_sequence_h5(seq_path)
                n_normal = sum(1 for item in sequence if item.get("label", 1) == 0)
                min_normal = min(min_normal, n_normal)
                break  # one sequence per dataset is sufficient
            if min_normal != float("inf"):
                break

    if min_normal == float("inf"):
        raise RuntimeError(
            f"No sequence.h5 files found under {processed_dir} for data_group {data_group}"
        )
    return int(min_normal)


# ─────────────────────────────────────────────────────────────────────────────
# Search space
# ─────────────────────────────────────────────────────────────────────────────


def suggest_hyperparams(trial: optuna.Trial, max_window_sum: int) -> dict:
    """Return a dict of hyperparameters sampled by Optuna."""
    # model = trial.suggest_categorical("model", ["gru", "tcn", "lstm", "transformer"])
    # model = trial.suggest_categorical("model", ["lstm"])
    model = "lstm"
    params = dict(
        # ── architecture ──────────────────────────────────────────────────
        model=model,
        # hidden=trial.suggest_categorical("hidden", [8, 16, 32, 64]),
        hidden=64,
        # ── optimisation ─────────────────────────────────────────────────
        # lr=trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        lr=1e-3,
        # local_epoch=trial.suggest_int("local_epoch", 1, 10),
        local_epoch=1,
    )

    # Joint constraint: window_size + normalization_window_size + ad_window <= max_window_sum
    # All upper bounds are derived from the normal-step budget; no hardcoded caps.
    # Solve ws + (ws+1) + 3 <= budget  =>  ws <= (budget - 4) / 2
    max_ws = (max_window_sum - 4) // 2
    window_size = trial.suggest_int("window_size", 3, max_ws)

    # Remaining after window_size, reserving 3 for minimum ad_window
    max_norm_window = max_window_sum - window_size - 3
    normalization_window_size = trial.suggest_int(
        "normalization_window_size", window_size + 1, max_norm_window
    )

    remaining = max_window_sum - window_size - normalization_window_size
    ad_window = trial.suggest_int("ad_window", 3, remaining)

    params.update(
        dict(
            # ── data / windowing ─────────────────────────────────────────────
            window_size=window_size,
            normalization_window_size=normalization_window_size,
            batch_size=1,
            # ── signal-based anomaly detection ──────────────────────────────
            ad_window=ad_window,
            entropy_drop_thresh=trial.suggest_float("entropy_drop_thresh", 0.2, 0.9),
            mean_elev_thresh=trial.suggest_float("mean_elev_thresh", 1.1, 5.0),
            std_elev_thresh=trial.suggest_float("std_elev_thresh", 1.1, 5.0),
            # disabled_signals=["errors", "traffic", "saturation"],
            signal_vote_threshold=3,
            rca_lookback=trial.suggest_int("rca_lookback", 0, 15, step=5),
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
    elif model == "lstm":
        params.update(
            # lstm_layers=trial.suggest_int("lstm_layers", 1, 4),
            # lstm_dropout=trial.suggest_float("lstm_dropout", 0.0, 0.5),
            lstm_layers=1,
            lstm_dropout=0.1,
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
        horizon=cli_args.horizon,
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
    Multi-objective: minimise avg detection delay, maximise RCA Macro-Avg@5.
    Returns (avg_delay_steps, rca_macro_avg5).
    """
    hp = suggest_hyperparams(trial, cli_args.max_window_sum)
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
            for _ in range(1, args.num_rounds + 1):
                for client in clients:
                    client.train(args.local_epoch)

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
                mean_elev_thresh=args.mean_elev_thresh,
                std_elev_thresh=args.std_elev_thresh,
                rca_lookback=args.rca_lookback,
                # pagerank_alpha=args.pagerank_alpha,
            )
            ad_f1 = eval_res["ad_f1_score"]
            ad_avg_delay = eval_res["avg_delay_steps"]
            rca_avg5 = eval_res["rca_macro_avg5"]

            window_sum = (
                hp["window_size"] + hp["normalization_window_size"] + hp["ad_window"]
            )
            print(
                f"\n[Trial {trial.number}] "
                f"Normal steps = {cli_args.min_normal_steps} | "
                f"max_window_sum = {cli_args.max_window_sum} | "
                f"window_sum = {window_sum} | "
                f"AD F1 = {ad_f1:.4f} | "
                f"AD AVG Delay per steps = {ad_avg_delay:.4f} | "
                f"RCA Macro-Avg@5 = {rca_avg5:.4f} | "
                f"Params: { {k: v for k, v in hp.items()} }"
            )
            return ad_avg_delay, rca_avg5
        except Exception as exc:
            print(
                f"[Trial {trial.number}] Evaluation failed for client {client.id}: {exc}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optuna random-search hyperparameter tuning for splitrca"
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
        default="splitrca_tune",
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
    parser.add_argument("--horizon", type=int, default=1)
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

    min_normal_steps = get_min_normal_steps(cli_args.processed_dir, cli_args.data_group)
    max_window_sum = min_normal_steps // 2  # floor at 12 (minimum feasible sum)
    cli_args.min_normal_steps = min_normal_steps
    cli_args.max_window_sum = max_window_sum
    print(
        f"[Dataset] Min normal steps = {min_normal_steps} | "
        f"max_window_sum (= normal_steps // 2) = {max_window_sum}"
    )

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
        directions=[
            "minimize",
            "maximize",
        ],  # minimize avg_delay_steps, maximize RCA Avg@5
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
        avg_delay, rca5 = t.values
        print(
            f"  Trial #{t.number:3d} | Avg Delay={avg_delay:.2f} steps | RCA Avg@5={rca5:.4f}"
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
        f.write(f"Objectives : minimize avg_delay_steps, maximize rca_macro_avg5\n\n")
        f.write(f"Pareto-optimal trials ({len(pareto)}):\n\n")
        for t in pareto:
            avg_delay, rca5 = t.values
            f.write(
                f"Trial #{t.number} | Avg Delay={avg_delay:.2f} steps | RCA Avg@5={rca5:.4f}\n"
            )
            for k, v in t.params.items():
                f.write(f"  {k} = {v}\n")
            f.write("\n")
    print(f"\nPareto front saved to: {results_path}")
