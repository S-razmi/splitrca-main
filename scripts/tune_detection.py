"""
tune_detection.py – Tune the *anomaly-detection behaviour* of splitrca with
Optuna (RandomSampler).

Only the parameters that shape when an alarm is raised are searched:

    baseline_window   the normalisation calibration window (the key that is
                      tuned follows --normalization: baseline_window for
                      per_dataset_zscore, normalization_window_size for
                      rolling)
    warmup_steps      the per-run self-calibration window that gives each node
                      its own error mean/std
    z_thresh          the z-score an alarm candidate has to exceed
    persist_k         consecutive above-threshold steps required for a service
                      to broadcast an alarm
    node_alarm_count  distinct service alarms required to trigger RCA

Everything else — model family, hidden size, lr, window_size, split ratio,
data group, ... — is FIXED and comes from the same YAML config main.py uses
(--config), optionally with a tuned architecture loaded from the JSON that
scripts/tune_model.py writes (--model_params_file).

local_epoch is deliberately NOT tuned: more epochs per trial only buys
training time, so it stays a config/CLI setting (--local_epoch, pinned to 5 in
slurm/slurm_tune_detection.sh) and every trial trains equally long before it
is evaluated.

Why a full pipeline run per trial: baseline_window feeds preprocessing, so a
trial that changes it changes the data the node models are trained on. Each
trial therefore preprocesses, trains for --num_rounds rounds and evaluates,
exactly like main.py.

Windowing constraint, shared with RCAClient.evaluate() and tune_model.py:
    window_size + warmup_steps + min_normal_eval_steps <= earliest injection
so every trial leaves the same guaranteed stretch of normal steps for the
detector to be scored on. window_size is fixed here, so the constraint only
caps warmup_steps. The normalisation window is additionally capped at
window_size + warmup_steps — no step the detector is scored on may lie inside
a window the pipeline learned statistics from.

Objective (maximised):
    f1      the timestep-level AD F1 score
    det_fa  det_rate - fa_rate  (detected runs minus the pre-fault alarm rate)
optionally penalised by --delay_weight * avg_delay_steps / --delay_norm_steps.
Note that undetected runs contribute no delay at all, so a delay penalty is
only meaningful on top of an objective that already punishes misses.

Usage examples
--------------
# 100 trials on RE2-TT with the architecture from the config
python scripts/tune_detection.py --n_trials 100 --data_group RE2-TT

# Reuse the architecture tune_model.py found, penalise slow detections
python scripts/tune_detection.py --n_trials 100 \\
    --model_params_file outputs/splitrca_tune_model_lstm/best_model_params.json \\
    --objective det_fa --delay_weight 0.2 --delay_norm_steps 300

# Resume / parallel
python scripts/tune_detection.py --n_trials 200 --n_jobs 4 \\
    --study_name splitrca_tune_detection \\
    --storage sqlite:///outputs/splitrca_tune_detection/study.db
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model.setup import prepare_datasets, setup_devices  # noqa: E402
from utils.utils import discover_dataset_dir  # noqa: E402
from tune_model import (  # noqa: E402
    NORM_WINDOW_MIN,
    TUNED_NORM_WINDOW,
    WARMUP_STEPS_MIN,
    min_injection_step,
)

warnings.filterwarnings("ignore")

# Detection parameters owned by Optuna — a CLI/config value for these is
# reported as ignored when the search starts.
TUNED_DETECTION = {"warmup_steps", "z_thresh", "persist_k", "node_alarm_count"}

# Search bounds for the detection rule itself.
Z_THRESH_MIN, Z_THRESH_MAX = 1.5, 10.0
PERSIST_K_MIN, PERSIST_K_MAX = 1, 20
NODE_ALARM_COUNT_MIN, NODE_ALARM_COUNT_MAX = 1, 10

# Flags that are represented as bare switches by the project CLI.
STORE_TRUE_FLAGS = {
    "save_weights",
    "eval_train",
    "save_pickles",
    "test",
    "use_trace_blame",
}

OBJECTIVES = ("f1", "det_fa")


# ─────────────────────────────────────────────────────────────────────────────
# Search space
# ─────────────────────────────────────────────────────────────────────────────


def detection_bounds(
    t_fault_min: int,
    window_size: int,
    min_normal_eval_steps: int,
    normalization: str,
    min_service_count: int,
) -> dict:
    """Bounds for warmup_steps and the normalisation window, given a FIXED
    window_size, so that every trial keeps `min_normal_eval_steps` pre-fault
    steps to be evaluated on."""
    warmup_max = t_fault_min - min_normal_eval_steps - window_size
    if warmup_max < WARMUP_STEPS_MIN:
        raise ValueError(
            f"window_size={window_size} and min_normal_eval_steps="
            f"{min_normal_eval_steps} leave no room for a warm-up: earliest "
            f"injection at step {t_fault_min}, need at least {WARMUP_STEPS_MIN} "
            "warm-up steps."
        )
    if normalization not in TUNED_NORM_WINDOW:
        raise ValueError(
            f"normalization={normalization!r} has no tunable calibration window; "
            f"supported: {sorted(TUNED_NORM_WINDOW)}"
        )
    if min_service_count < NODE_ALARM_COUNT_MIN:
        raise ValueError(
            "Detection tuning requires at least one service in every sample; "
            f"minimum found was {min_service_count}."
        )
    return {
        "t_fault_min": t_fault_min,
        "window_size": window_size,
        "warmup_max": warmup_max,
        "norm_window_key": TUNED_NORM_WINDOW[normalization],
        "node_alarm_count_max": min(NODE_ALARM_COUNT_MAX, min_service_count),
    }


def minimum_service_count(dirs: list[Path]) -> int:
    """Return the smallest number of service nodes in any cached sample."""
    import h5py

    minimum = None
    for dataset_dir in dirs:
        for seq_path in sorted(Path(dataset_dir).glob("*/*/sequence.h5")):
            with h5py.File(seq_path, "r") as f:
                node_info = json.loads(f.attrs["node_info"])
            count = sum(bool(info[1]) for info in node_info.values())
            minimum = count if minimum is None else min(minimum, count)
    if minimum is None:
        raise ValueError(f"No cached sequence.h5 found under {[str(d) for d in dirs]}")
    return minimum


def suggest_detection_hyperparams(trial: optuna.Trial, bounds: dict) -> dict:
    """The calibration windows and the persistence rule."""
    warmup_steps = trial.suggest_int(
        "warmup_steps", WARMUP_STEPS_MIN, bounds["warmup_max"]
    )
    hp = dict(
        warmup_steps=warmup_steps,
        z_thresh=trial.suggest_float("z_thresh", Z_THRESH_MIN, Z_THRESH_MAX),
        persist_k=trial.suggest_int("persist_k", PERSIST_K_MIN, PERSIST_K_MAX),
        node_alarm_count=trial.suggest_int(
            "node_alarm_count",
            NODE_ALARM_COUNT_MIN,
            bounds["node_alarm_count_max"],
        ),
    )
    hp[bounds["norm_window_key"]] = trial.suggest_int(
        bounds["norm_window_key"],
        NORM_WINDOW_MIN,
        bounds["window_size"] + warmup_steps,
    )
    return hp


def build_args(detection_hp: dict, base_args: argparse.Namespace) -> SimpleNamespace:
    """Config + CLI settings with the trial's detection params applied on top."""
    merged = dict(vars(base_args))
    merged.update(detection_hp)
    merged["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    merged["data_group_name"] = (
        "_".join(merged["data_group"])
        if isinstance(merged["data_group"], list)
        else merged["data_group"]
    )
    # Tuning never writes diagnostics: evaluate() is called without a save_dir.
    merged["save_pickles"] = False
    return SimpleNamespace(**merged)


def score(eval_res: dict, base_args: argparse.Namespace) -> float:
    """Objective value (higher is better) for one evaluate() result."""
    if base_args.objective == "f1":
        base = eval_res["ad_f1_score"]
    elif base_args.objective == "det_fa":
        base = eval_res["det_rate"] - eval_res["fa_rate"]
    else:
        raise ValueError(f"Unknown objective: {base_args.objective!r}")
    if base_args.delay_weight == 0.0:
        return float(base)
    return float(
        base
        - base_args.delay_weight
        * eval_res["avg_delay_steps"]
        / base_args.delay_norm_steps
    )


# ─────────────────────────────────────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────────────────────────────────────


def objective(trial: optuna.Trial, base_args: argparse.Namespace, bounds: dict) -> float:
    detection_hp = suggest_detection_hyperparams(trial, bounds)
    args = build_args(detection_hp, base_args)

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

    scores: list[float] = []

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
            exclude_features=args.exclude_features,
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

        for client in clients:
            eval_res = client.evaluate(loader_name="val")
            scores.append(score(eval_res, args))

    if not scores:
        raise optuna.exceptions.TrialPruned("No clients produced a valid result.")

    avg_score = float(np.mean(scores))
    print(
        f"\n[Trial {trial.number}] objective({base_args.objective})={avg_score:.6f} "
        f"| {args.num_rounds}x{args.local_epoch} epochs | params: {detection_hp}"
    )
    return avg_score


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
        description="Optuna tuning of the splitrca detection behaviour "
        "(calibration windows, z_thresh, persist_k and node_alarm_count).",
    )

    # ── Optuna ────────────────────────────────────────────────────────────
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--study_name", type=str, default="splitrca_tune_detection")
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

    # ── Objective ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--objective",
        type=str,
        default="f1",
        choices=OBJECTIVES,
        help="f1: timestep AD F1. det_fa: det_rate - fa_rate.",
    )
    parser.add_argument(
        "--delay_weight",
        type=float,
        default=0.0,
        help="Weight of the detection-delay penalty (0 disables it).",
    )
    parser.add_argument(
        "--delay_norm_steps",
        type=float,
        default=None,
        help="Steps the delay penalty is normalised by. Required when "
        "--delay_weight is non-zero.",
    )

    # ── Fixed architecture from tune_model.py ─────────────────────────────
    parser.add_argument(
        "--model_params_file",
        type=str,
        default=None,
        help="JSON written by scripts/tune_model.py (best_model_params.json). "
        "Its keys overwrite the config's model settings; the detection "
        "parameters in it are ignored because Optuna owns them here.",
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

    if args.model_params_file is not None:
        params_path = Path(args.model_params_file)
        if not params_path.is_file():
            raise ValueError(f"--model_params_file not found: {params_path}")
        with open(params_path) as f:
            model_params = json.load(f)
        for key, value in model_params.items():
            if key in TUNED_DETECTION or key in TUNED_NORM_WINDOW.values():
                print(f"  [model_params_file] ignoring {key}={value} (tuned here)")
                continue
            if not hasattr(args, key):
                raise ValueError(
                    f"{params_path}: key {key!r} is not a config/CLI setting."
                )
            setattr(args, key, value)

    if args.delay_weight != 0.0 and args.delay_norm_steps is None:
        raise ValueError(
            "--delay_weight is non-zero but --delay_norm_steps was not given."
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
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli_args = parse_args()

    if cli_args.normalization not in TUNED_NORM_WINDOW:
        raise ValueError(
            f"normalization={cli_args.normalization!r} has no tunable calibration "
            f"window; supported: {sorted(TUNED_NORM_WINDOW)}"
        )
    tuned = TUNED_DETECTION | {TUNED_NORM_WINDOW[cli_args.normalization]}
    print(f"=== tune_detection ({cli_args.config}, CLI overrides applied) ===")
    for key, value in sorted(vars(cli_args).items()):
        tag = "  [tuned by Optuna — value below is ignored]" if key in tuned else ""
        print(f"  {key}: {value}{tag}")
    print("=" * 50)

    data_dirs = discover_dataset_dir(
        data_group=cli_args.data_group,
        preprocessed_data_dir=Path(cli_args.processed_dir),
    )
    if not data_dirs:
        raise ValueError(f"No datasets found matching {cli_args.data_group}")
    bounds = detection_bounds(
        min_injection_step(data_dirs),
        cli_args.window_size,
        cli_args.min_normal_eval_steps,
        cli_args.normalization,
        minimum_service_count(data_dirs),
    )
    print(
        f"Detection search space: earliest injection at step {bounds['t_fault_min']}, "
        f"window_size fixed at {bounds['window_size']}, "
        f"min_normal_eval_steps={cli_args.min_normal_eval_steps} -> "
        f"warmup_steps in [{WARMUP_STEPS_MIN}, {bounds['warmup_max']}], "
        f"{bounds['norm_window_key']} in [{NORM_WINDOW_MIN}, window_size + warmup_steps], "
        f"z_thresh in [{Z_THRESH_MIN}, {Z_THRESH_MAX}], "
        f"persist_k in [{PERSIST_K_MIN}, {PERSIST_K_MAX}], "
        f"node_alarm_count in [{NODE_ALARM_COUNT_MIN}, "
        f"{bounds['node_alarm_count_max']}]; "
        f"training fixed at {cli_args.num_rounds} round(s) x {cli_args.local_epoch} "
        "local epoch(s) per trial"
    )

    opt_dir = os.path.join(cli_args.outbase, cli_args.study_name)
    os.makedirs(opt_dir, exist_ok=True)

    sampler = RandomSampler(seed=cli_args.seed)

    if cli_args.resume:
        # Continue a specific, explicitly named previous study. No silent
        # fallback: if it doesn't exist (or has a mismatched objective count),
        # fail loudly rather than quietly starting a fresh one.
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
                f"{len(existing.directions)} objective(s), expected 1 (maximize). "
                "Cannot resume it with tune_detection.py."
            )
        study = optuna.create_study(
            study_name=cli_args.study_name,
            direction="maximize",
            sampler=sampler,
            storage=cli_args.storage,
            load_if_exists=True,
        )
    else:
        # Fresh run: always mint a brand-new DB file, never resume/overwrite a
        # prior one implicitly.
        if cli_args.storage is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            db_path = os.path.join(opt_dir, f"{cli_args.study_name}_{timestamp}.db")
            cli_args.storage = f"sqlite:///{db_path}"
        study = optuna.create_study(
            study_name=cli_args.study_name,
            direction="maximize",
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

    best_trial = study.best_trial
    print("\n" + "=" * 70)
    print(
        f"Best trial: #{best_trial.number} | "
        f"objective({cli_args.objective})={best_trial.value:.6f}"
    )
    for k, v in best_trial.params.items():
        print(f"  {k:35s} = {v}")
    print("=" * 70)

    summary_path = os.path.join(opt_dir, "best_detection_params.txt")
    with open(summary_path, "w") as f:
        f.write(f"Study : {cli_args.study_name}\n")
        f.write(f"Config: {cli_args.config}\n")
        f.write(
            f"Objective : maximize {cli_args.objective} "
            f"(delay_weight={cli_args.delay_weight})\n\n"
        )
        f.write(
            f"Windowing constraint: window_size({bounds['window_size']}) + "
            f"warmup_steps + min_normal_eval_steps({cli_args.min_normal_eval_steps}) "
            f"<= {bounds['t_fault_min']}\n"
        )
        f.write(
            f"Best trial: #{best_trial.number} | value={best_trial.value:.6f}\n"
        )
        for k, v in best_trial.params.items():
            f.write(f"  {k} = {v}\n")
    print(f"Summary saved to: {summary_path}")

    json_path = os.path.join(opt_dir, "best_detection_params.json")
    with open(json_path, "w") as f:
        json.dump(dict(best_trial.params), f, indent=2)
    print(f"Best detection params (Trial #{best_trial.number}) saved to: {json_path}")
