"""
tune_model.py – Tune ONE prediction model's architecture params for splitrca
using Optuna (RandomSampler).

This script fixes --model to a single family (lstm / gru / tcn / transformer)
and searches that family's architecture / optimisation parameters:
    hidden, lr, weight_decay, local_epoch, and the model-specific params
    (e.g. lstm_layers/lstm_dropout, tcn_levels/tcn_kernel/tcn_dropout, ...)
plus the windowing parameters:
    window_size, warmup_steps (calibration window) and the normalisation
    window of the active normalisation (baseline_window for
    per_dataset_zscore, normalization_window_size for rolling).
The windowing ranges are derived from the data so that every trial leaves at
least `min_normal_eval_steps` pre-fault steps for anomaly detection
(window_size + warmup_steps + min_normal_eval_steps <= earliest injection),
the same rule RCAClient.evaluate() enforces — so later detection results are
comparable across tuned configurations. The normalisation window is further
capped at window_size + warmup_steps, the burn-in the trial already claims.

local_epoch is deliberately NOT tuned: more epochs per round only buys
training time, and the reconstruction objective would always favour it. It
stays a config/CLI setting (--local_epoch) so every trial trains equally long.

Every other setting (data group, window size, normalisation, split ratio,
LR scheduler, ...) comes from the same YAML config that main.py uses
(--config, default configs/default.yaml). Any config key can be overridden on
the command line exactly like main.py, so a tuning run and a main.py run
built from the same config are guaranteed to use the same pipeline.

Objective: minimise the average validation reconstruction loss. Only the node
models are executed for the objective (RCAClient.reconstruction_loss) — no
anomaly detection and no root-cause analysis is run during tuning.

This is meant to be launched once per model family, e.g. as 4 separate SLURM
array tasks (see slurm/slurm_tune_model.sh).

Usage examples
--------------
# 50 trials tuning the LSTM architecture on RE2-SS
python scripts/tune_model.py --model lstm --n_trials 50 --data_group RE2-SS

# Different config preset, override the window size
python scripts/tune_model.py --model tcn --config configs/other.yaml --window_size 100

# Resume / parallel
python scripts/tune_model.py --model transformer --n_trials 100 --data_group RE2-TT \\
    --storage sqlite:///tune_model_transformer.db \\
    --study_name splitrca_tune_model_transformer --n_jobs 4
"""

import argparse
import datetime
import json
import os
import random
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import torch
import yaml
from optuna.samplers import RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.setup import prepare_datasets, setup_devices  # noqa: E402
from utils.utils import discover_dataset_dir  # noqa: E402

warnings.filterwarnings("ignore")

# Flags that existing slurm scripts pass as bare switches.
STORE_TRUE_FLAGS = {"save_weights", "eval_train", "save_pickles", "test"}

# Config keys that the trial overrides — a CLI value for these is ignored
# with a warning, since Optuna owns them.
TUNED_COMMON = {"hidden", "lr", "weight_decay", "window_size", "warmup_steps"}
# The normalisation window that is tuned depends on the active normalisation.
TUNED_NORM_WINDOW = {
    "per_dataset_zscore": "baseline_window",
    "rolling": "normalization_window_size",
}

# Lower bounds of the windowing search space (upper bounds come from the data).
WINDOW_SIZE_MIN = 20
WARMUP_STEPS_MIN = 50
NORM_WINDOW_MIN = 30
TUNED_BY_MODEL = {
    "tcn": {"tcn_levels", "tcn_kernel", "tcn_dropout"},
    "gru": {"gru_layers", "gru_dropout"},
    "lstm": {"lstm_layers", "lstm_dropout"},
    "transformer": {"transformer_layers", "transformer_nhead", "transformer_dropout"},
}

# Same trace features main.py excludes.
EXCLUDE_FEATURES = [
    "trace-in-edge-cv",
    "trace-out-edge-reqcount",
    "trace-in-edge-reqcount",
    "trace-in-edge-p95",
    "trace-cp-ratio",
    "trace-out-edge-cv",
    "trace-cp-contribution",
    "trace-out-edge-p95",
]


# ─────────────────────────────────────────────────────────────────────────────
# Model search space
# ─────────────────────────────────────────────────────────────────────────────


def min_injection_step(dirs: list) -> int:
    """Earliest fault-injection step over every run of the given datasets,
    read from the cached sequence labels. Every windowing constraint below
    is derived from it so no trial can eat into a run's fault period."""
    import h5py

    t_min = None
    for dataset_dir in dirs:
        for seq_path in sorted(Path(dataset_dir).glob("*/*/sequence.h5")):
            with h5py.File(seq_path, "r") as f:
                labels = f["label"][:]
            idx = np.flatnonzero(labels == 1)
            if len(idx) == 0:
                raise ValueError(f"{seq_path}: no injection point in labels")
            t_min = int(idx[0]) if t_min is None else min(t_min, int(idx[0]))
    if t_min is None:
        raise ValueError(f"No cached sequence.h5 found under {[str(d) for d in dirs]}")
    return t_min


def windowing_bounds(
    t_fault_min: int, min_normal_eval_steps: int, normalization: str
) -> dict:
    """Search bounds for window_size / warmup_steps / the normalisation window.

    Constraint shared with RCAClient.evaluate():
        window_size + warmup_steps + min_normal_eval_steps <= t_fault_min
    so every trial leaves the same guaranteed number of normal steps for the
    detector to be evaluated on, whatever windows it picks.
    """
    budget = t_fault_min - min_normal_eval_steps  # window_size + warmup_steps
    if budget < WINDOW_SIZE_MIN + WARMUP_STEPS_MIN:
        raise ValueError(
            f"min_normal_eval_steps={min_normal_eval_steps} leaves no room for "
            f"windowing: earliest injection at step {t_fault_min}, need at least "
            f"{WINDOW_SIZE_MIN + WARMUP_STEPS_MIN} steps for window + warm-up."
        )
    if normalization not in TUNED_NORM_WINDOW:
        raise ValueError(
            f"normalization={normalization!r} has no tunable window; "
            f"supported: {sorted(TUNED_NORM_WINDOW)}"
        )
    return {
        "t_fault_min": t_fault_min,
        "budget": budget,
        "window_size_max": budget - WARMUP_STEPS_MIN,
        "norm_window_key": TUNED_NORM_WINDOW[normalization],
        # per-trial upper bound is window_size + warmup_steps (<= budget)
        "norm_window_max": budget,
    }


def suggest_model_hyperparams(trial: optuna.Trial, model: str, bounds: dict) -> dict:
    """Architecture, optimisation and windowing params for the chosen family."""
    window_size = trial.suggest_int(
        "window_size", WINDOW_SIZE_MIN, bounds["window_size_max"]
    )
    # the warm-up gets whatever the window left of the budget
    warmup_steps = trial.suggest_int(
        "warmup_steps", WARMUP_STEPS_MIN, bounds["budget"] - window_size
    )
    hp = dict(
        window_size=window_size,
        warmup_steps=warmup_steps,
        hidden=trial.suggest_categorical("hidden", [8, 16, 32, 64, 128]),
        lr=trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    )
    # The normalisation window may not exceed the burn-in this trial already
    # claims (window + warm-up): every step the detector is later evaluated
    # on must lie outside every window the pipeline learns statistics from.
    hp[bounds["norm_window_key"]] = trial.suggest_int(
        bounds["norm_window_key"], NORM_WINDOW_MIN, window_size + warmup_steps
    )

    if model == "tcn":
        hp.update(
            tcn_levels=trial.suggest_int("tcn_levels", 1, 5),
            tcn_kernel=trial.suggest_categorical("tcn_kernel", [2, 3, 5, 7]),
            tcn_dropout=trial.suggest_float("tcn_dropout", 0.0, 0.5),
        )
    elif model == "gru":
        hp.update(
            gru_layers=trial.suggest_int("gru_layers", 1, 4),
            gru_dropout=trial.suggest_float("gru_dropout", 0.0, 0.5),
        )
    elif model == "lstm":
        hp.update(
            lstm_layers=trial.suggest_int("lstm_layers", 1, 4),
            lstm_dropout=trial.suggest_float("lstm_dropout", 0.0, 0.5),
        )
    elif model == "transformer":
        hp.update(
            transformer_layers=trial.suggest_int("transformer_layers", 1, 4),
            transformer_nhead=trial.suggest_categorical("transformer_nhead", [2, 4, 8]),
            transformer_dropout=trial.suggest_float("transformer_dropout", 0.0, 0.5),
        )
    else:
        raise ValueError(f"Unknown model family: {model}")
    return hp


def build_args(model_hp: dict, base_args: argparse.Namespace) -> SimpleNamespace:
    """Config + CLI settings with the trial's model params applied on top."""
    merged = dict(vars(base_args))
    merged.update(model_hp)
    merged["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    merged["data_group_name"] = (
        "_".join(merged["data_group"])
        if isinstance(merged["data_group"], list)
        else merged["data_group"]
    )
    return SimpleNamespace(**merged)


# ─────────────────────────────────────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────────────────────────────────────


def objective(
    trial: optuna.Trial, base_args: argparse.Namespace, bounds: dict
) -> float:
    """Minimise the average validation reconstruction loss across datasets."""
    model_hp = suggest_model_hyperparams(trial, base_args.model, bounds)
    args = build_args(model_hp, base_args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    dirs = discover_dataset_dir(
        data_group=args.data_group, preprocessed_data_dir=Path(args.processed_dir)
    )
    if not dirs:
        raise optuna.exceptions.TrialPruned(
            f"No datasets found matching {args.data_group}"
        )

    # Same guarantee evaluate() enforces, checked before any training happens.
    if (
        bounds["t_fault_min"] - args.window_size - args.warmup_steps
        < args.min_normal_eval_steps
    ):
        raise optuna.exceptions.TrialPruned(
            f"window_size={args.window_size} + warmup_steps={args.warmup_steps} leave "
            f"fewer than {args.min_normal_eval_steps} normal steps"
        )

    rec_losses: list[float] = []

    for dataset_dir in dirs:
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
            exclude_features=EXCLUDE_FEATURES,
            normalization_window_size=args.normalization_window_size,
            normalization=args.normalization,
            baseline_window=args.baseline_window,
            spread_floor_frac=args.spread_floor_frac,
        )
        if not splited_data:
            print(f"[Trial {trial.number}] no data for {dataset_dir.name}, skipping")
            continue

        clients, server, _ = setup_devices(splited_data, args)

        if args.enable_fl:
            for client in clients:
                server.sync_to_client(client)

        for _ in range(1, args.num_rounds + 1):
            for client in clients:
                client.train(args.local_epoch)
            if args.enable_fl:
                server.aggregate_weights(clients, weighted=True)
                for client in clients:
                    server.sync_to_client(client)

        # Model inference only: no detection, no RCA. Every trial is scored
        # on the same absolute stretch of each run, [budget, t_fault), which
        # is the region no trial's window or warm-up can reach.
        for client in clients:
            eval_res = client.reconstruction_loss(
                loader_name="val", eval_from_step=bounds["budget"]
            )
            rec_losses.append(eval_res["val_rec_loss"])

    if not rec_losses:
        raise optuna.exceptions.TrialPruned("No clients produced a valid result.")

    avg_rec_loss = float(np.mean(rec_losses))
    print(
        f"\n[Trial {trial.number}] "
        f"Model={base_args.model} | Recon Loss={avg_rec_loss:.6f} | params: {model_hp}"
    )
    return avg_rec_loss


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    # First pass: --config only, so the YAML can seed the defaults below.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="YAML file of pipeline settings (same file main.py uses).",
    )
    config_args, _ = config_parser.parse_known_args()
    with open(config_args.config) as f:
        config_defaults = yaml.safe_load(f)

    parser = argparse.ArgumentParser(
        parents=[config_parser],
        description="Optuna architecture-parameter tuning for a single splitrca "
        "prediction model; pipeline settings come from --config.",
    )

    # ── Optuna ────────────────────────────────────────────────────────────
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--study_name", type=str, default=None)
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URI for THIS run's new study (e.g. to share one "
        "SQLite file across --n_jobs parallel workers of the same launch). "
        "Not for continuing a previous study — use --resume/--resume_path.",
    )
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Continue a previous study instead of starting a new one. "
        "Requires --resume_path.",
    )
    parser.add_argument(
        "--resume_path",
        type=str,
        default=None,
        help="Optuna storage URI (or sqlite file path) of the previous study "
        "to continue. Requires --resume.",
    )

    # ── Every config key becomes a flag, exactly as in main.py ────────────
    for key, value in config_defaults.items():
        if key in STORE_TRUE_FLAGS:
            parser.add_argument(f"--{key}", action="store_true", default=None)
        elif isinstance(value, list):
            parser.add_argument(f"--{key}", nargs="+", type=str)
        elif value is None:
            parser.add_argument(f"--{key}", type=str)
        else:
            parser.add_argument(f"--{key}", type=type(value))
    parser.set_defaults(**config_defaults)

    args = parser.parse_args()
    args.config = config_args.config

    if args.model not in TUNED_BY_MODEL:
        raise ValueError(
            f"--model must be one of {sorted(TUNED_BY_MODEL)}, got {args.model!r}"
        )

    nullable_keys = {key for key, value in config_defaults.items() if value is None}
    missing = [
        key
        for key in config_defaults
        if getattr(args, key) is None and key not in nullable_keys
    ]
    if missing:
        raise ValueError(
            f"Missing value(s) for {missing}: not set in {args.config} "
            "and not passed on the command line."
        )

    if args.resume and not args.resume_path:
        raise ValueError("--resume requires --resume_path to be set.")
    if args.resume_path and not args.resume:
        raise ValueError("--resume_path was given but --resume was not set.")
    if args.resume and args.storage:
        raise ValueError(
            "--storage and --resume are mutually exclusive: the study being "
            "resumed already determines its storage — pass it via --resume_path."
        )

    if args.study_name is None:
        args.study_name = f"splitrca_tune_model_{args.model}"
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli_args = parse_args()

    tuned = TUNED_COMMON | TUNED_BY_MODEL[cli_args.model]
    if cli_args.normalization in TUNED_NORM_WINDOW:
        tuned = tuned | {TUNED_NORM_WINDOW[cli_args.normalization]}
    print(f"=== tune_model ({cli_args.config}, CLI overrides applied) ===")
    for key, value in sorted(vars(cli_args).items()):
        tag = "  [tuned by Optuna — value below is ignored]" if key in tuned else ""
        print(f"  {key}: {value}{tag}")
    print("=" * 50)

    # ── Windowing search space, derived from the data ─────────────────────
    data_dirs = discover_dataset_dir(
        data_group=cli_args.data_group,
        preprocessed_data_dir=Path(cli_args.processed_dir),
    )
    if not data_dirs:
        raise ValueError(f"No datasets found matching {cli_args.data_group}")
    bounds = windowing_bounds(
        min_injection_step(data_dirs),
        cli_args.min_normal_eval_steps,
        cli_args.normalization,
    )
    print(
        f"Windowing search space: earliest injection at step {bounds['t_fault_min']}, "
        f"min_normal_eval_steps={cli_args.min_normal_eval_steps} -> "
        f"window_size + warmup_steps <= {bounds['budget']} "
        f"(window_size in [{WINDOW_SIZE_MIN}, {bounds['window_size_max']}], "
        f"warmup_steps >= {WARMUP_STEPS_MIN}), "
        f"{bounds['norm_window_key']} in [{NORM_WINDOW_MIN}, window_size + warmup_steps]; "
        f"local_epoch fixed at {cli_args.local_epoch}"
    )

    # ── Optuna storage ────────────────────────────────────────────────────
    opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
    os.makedirs(opt_dir, exist_ok=True)

    sampler = RandomSampler(seed=cli_args.seed)

    if cli_args.resume:
        # Continue a specific, explicitly named previous study. No silent
        # fallback: if it doesn't exist (or has a mismatched objective
        # count), fail loudly rather than quietly starting a fresh one.
        cli_args.storage = (
            cli_args.resume_path
            if "://" in cli_args.resume_path
            else f"sqlite:///{cli_args.resume_path}"
        )
        existing = optuna.load_study(
            study_name=cli_args.study_name, storage=cli_args.storage
        )
        if len(existing.directions) != 1:
            raise ValueError(
                f"Study '{cli_args.study_name}' at {cli_args.resume_path} has "
                f"{len(existing.directions)} objective(s), expected 1 (minimize). "
                "Cannot resume it with tune_model.py."
            )
        study = optuna.create_study(
            study_name=cli_args.study_name,
            direction="minimize",
            sampler=sampler,
            storage=cli_args.storage,
            load_if_exists=True,
        )
    else:
        # Fresh run: always mint a brand-new DB file, never resume/overwrite
        # a prior one implicitly. --storage (if given) only lets --n_jobs
        # workers of THIS run share one file; it must not already contain a
        # study named `study_name`.
        if cli_args.storage is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            db_path = os.path.join(
                opt_dir, f"{cli_args.study_name}_{timestamp}.db"
            )
            cli_args.storage = f"sqlite:///{db_path}"
        study = optuna.create_study(
            study_name=cli_args.study_name,
            direction="minimize",
            sampler=sampler,
            storage=cli_args.storage,
            load_if_exists=False,
        )

    study.optimize(
        lambda trial: objective(trial, cli_args, bounds),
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

    summary_path = os.path.join(opt_dir, "best_model_params.txt")
    with open(summary_path, "w") as f:
        f.write(f"Study : {cli_args.study_name}\n")
        f.write(f"Model : {cli_args.model}\n")
        f.write(f"Config: {cli_args.config}\n")
        f.write("Objective : minimize val_rec_loss\n\n")
        f.write(
            f"Windowing constraint: window_size + warmup_steps <= {bounds['budget']} "
            f"(earliest injection {bounds['t_fault_min']}, "
            f"min_normal_eval_steps={cli_args.min_normal_eval_steps})\n"
        )
        f.write(
            f"Best trial: #{best_trial.number} | Recon Loss={best_trial.value:.6f}\n"
        )
        for k, v in best_trial.params.items():
            f.write(f"  {k} = {v}\n")
    print(f"Summary saved to: {summary_path}")

    # Best params as JSON — every key is a main.py / config flag.
    json_path = os.path.join(opt_dir, "best_model_params.json")
    best_params = dict(best_trial.params)
    best_params["model"] = cli_args.model
    with open(json_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Best model params (Trial #{best_trial.number}) saved to: {json_path}")
