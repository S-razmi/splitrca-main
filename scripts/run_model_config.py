"""
run_model_config.py – Run ONE fixed hyperparameter configuration for a single
splitrca prediction model and record its validation reconstruction loss.

No Optuna: this is the per-job worker for a SLURM-array grid search. Each
array task picks one entry out of a manifest built by scripts/grid_configs.py
(one entry = one fixed model + hyperparameter combination) and:
    1. trains that config,
    2. calibrates + evaluates it on the validation split,
    3. writes the result to
       outputs/splitrca_grid_<model>/results/config_<idx>.json

Run scripts/aggregate_model_results.py afterwards to collect every job's
result and report the best config per model.

Windowing / signal-detection parameters (window_size, normalization_window_size,
ad_window, ...) are NOT part of the grid — they are read from a
best_hyperparams.txt produced by a previous tune_algo.py run
(--algo_params_file), or fall back to built-in defaults.

Usage
-----
# Manifest-driven (what the SLURM array script uses):
python run_model_config.py --manifest outputs/grid_manifest.json --index 0 \\
    --outbase outputs --num_rounds 5 --seed 123

# Manual single-config debug run (no manifest):
python run_model_config.py --model lstm --data_group RE2-SS \\
    --hidden 64 --lr 1e-3 --weight_decay 1e-4 --local_epoch 1 \\
    --lstm_layers 1 --lstm_dropout 0.1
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

from model.setup import prepare_datasets, setup_devices

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm-params loader  (reads best_hyperparams.txt, same as tune_model.py)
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
    key = data_group[0] if isinstance(data_group, list) else data_group
    candidate = os.path.join(outbase, f"splitrca_tune_{key}", "best_hyperparams.txt")
    return candidate if Path(candidate).exists() else None


def load_best_algo_params(filepath: str) -> dict:
    text = Path(filepath).read_text()
    lines = text.splitlines()

    trials: list[dict] = []
    current: dict | None = None

    for line in lines:
        m = re.match(r"Trial #\d+\s*\|.*Avg Delay=([0-9.]+).*GS Avg@5=([0-9.]+)", line)
        if m:
            current = {"_delay": float(m.group(1)), "_gs": float(m.group(2))}
            trials.append(current)
            continue

        if current is not None:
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
    return {k: v for k, v in best.items() if k in _ALGO_PARAMS}


# ─────────────────────────────────────────────────────────────────────────────
# Build args
# ─────────────────────────────────────────────────────────────────────────────


def build_args(
    model_params: dict,
    algo_params: dict,
    data_group: list[str],
    cli_args: argparse.Namespace,
) -> SimpleNamespace:
    return SimpleNamespace(
        seed=cli_args.seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
        data_group=data_group,
        data_group_name="_".join(data_group),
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
        lr_factor=cli_args.lr_factor,
        lr_patience=cli_args.lr_patience,
        window_size=algo_params.get("window_size", 10),
        normalization_window_size=algo_params.get("normalization_window_size", 27),
        ad_window=algo_params.get("ad_window", 10),
        entropy_drop_thresh=algo_params.get("entropy_drop_thresh", 0.4),
        mean_elev_thresh=algo_params.get("mean_elev_thresh", 2.0),
        std_elev_thresh=algo_params.get("std_elev_thresh", 2.0),
        rca_lookback=algo_params.get("rca_lookback", 0),
        **model_params,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Run one config
# ─────────────────────────────────────────────────────────────────────────────


def run_config(args: SimpleNamespace) -> float:
    """Train + calibrate + evaluate one fixed config. Returns avg val_rec_loss."""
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
        raise RuntimeError(f"No datasets found matching {args.data_group}")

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
            raise RuntimeError(f"Data loading failed for {dataset_dir}: {exc}") from exc
        if not splited_data:
            continue

        clients, server, _ = setup_devices(splited_data, args)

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

    if not rec_losses:
        raise RuntimeError("No clients produced a valid result.")

    return float(np.mean(rec_losses))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one fixed splitrca model config (grid-search worker, no Optuna)."
    )

    # ── Manifest-driven mode ───────────────────────────────────────────────
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to a JSON manifest from scripts/grid_configs.py.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Index into --manifest (normally $SLURM_ARRAY_TASK_ID).",
    )

    # ── Manual single-config mode (used when --manifest is not given) ─────
    parser.add_argument("--model", type=str, choices=["lstm", "gru", "tcn", "transformer"])
    parser.add_argument("--data_group", nargs="+", type=str, default=["RE2-SS"])
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--local_epoch", type=int, default=1)
    parser.add_argument("--lstm_layers", type=int, default=1)
    parser.add_argument("--lstm_dropout", type=float, default=0.1)
    parser.add_argument("--gru_layers", type=int, default=1)
    parser.add_argument("--gru_dropout", type=float, default=0.1)
    parser.add_argument("--tcn_levels", type=int, default=3)
    parser.add_argument("--tcn_kernel", type=int, default=3)
    parser.add_argument("--tcn_dropout", type=float, default=0.1)
    parser.add_argument("--transformer_layers", type=int, default=1)
    parser.add_argument("--transformer_nhead", type=int, default=4)
    parser.add_argument("--transformer_dropout", type=float, default=0.1)

    # ── Algo-params source ────────────────────────────────────────────────
    parser.add_argument("--algo_params_file", type=str, default=None)

    # ── LR scheduler (fixed) ────────────────────────────────────────────────
    parser.add_argument("--lr_factor", type=float, default=0.0)
    parser.add_argument("--lr_patience", type=int, default=8)

    # ── Dataset / experiment (same defaults as tune_model.py) ─────────────
    parser.add_argument("--processed_dir", type=str, default="processed_data")
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_rounds", type=int, default=1)
    parser.add_argument("--enable_fl", type=bool, default=False)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--use_logs", type=bool, default=True)
    parser.add_argument("--use_traces", type=bool, default=True)
    parser.add_argument("--use_metrics", type=bool, default=True)
    parser.add_argument("--from_cache", type=bool, default=True)
    parser.add_argument("--input_freq", type=str, default="15s")
    parser.add_argument("--split_ratio", type=float, default=0.4)
    parser.add_argument(
        "--normalization",
        choices=[
            "rolling",
            "minmax",
            "zscore",
            "diff",
            "per_dataset_robust",
            "per_dataset_zscore",
            "per_dataset_first_n_score",
        ],
        default="minmax",
    )
    parser.add_argument("--save_weights", action="store_true")
    parser.add_argument("--save_pickles", action="store_true", default=False)
    parser.add_argument("--load_weights", type=str, default="")

    return parser.parse_args()


_MODEL_PARAM_KEYS = {
    "lstm": ["lstm_layers", "lstm_dropout"],
    "gru": ["gru_layers", "gru_dropout"],
    "tcn": ["tcn_levels", "tcn_kernel", "tcn_dropout"],
    "transformer": ["transformer_layers", "transformer_nhead", "transformer_dropout"],
}


def resolve_job(cli_args: argparse.Namespace) -> tuple[str, dict, list[str], int]:
    """Return (model, params, data_group, idx) from either the manifest or CLI flags."""
    if cli_args.manifest is not None:
        if cli_args.index is None:
            raise ValueError("--index is required when --manifest is given.")
        manifest = json.loads(Path(cli_args.manifest).read_text())
        if not (0 <= cli_args.index < len(manifest)):
            raise IndexError(
                f"--index {cli_args.index} out of range for manifest of size {len(manifest)}"
            )
        entry = manifest[cli_args.index]
        return entry["model"], entry["params"], entry["data_group"], entry["idx"]

    if cli_args.model is None:
        raise ValueError("Either --manifest/--index or --model must be given.")

    params = dict(
        model=cli_args.model,
        hidden=cli_args.hidden,
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        local_epoch=cli_args.local_epoch,
        batch_size=1,
    )
    for key in _MODEL_PARAM_KEYS[cli_args.model]:
        params[key] = getattr(cli_args, key)
    return cli_args.model, params, cli_args.data_group, -1


if __name__ == "__main__":
    cli_args = parse_args()

    model, model_params, data_group, idx = resolve_job(cli_args)

    algo_file = cli_args.algo_params_file or _infer_algo_params_file(
        data_group, cli_args.outbase
    )
    if algo_file and Path(algo_file).exists():
        algo_params = load_best_algo_params(algo_file)
        print(f"[run_model_config] Loaded algo params from: {algo_file}")
    else:
        algo_params = {}
        print(
            "[run_model_config] No algo params file found — using built-in "
            "defaults for window_size and normalization_window_size."
        )

    args = build_args(model_params, algo_params, data_group, cli_args)

    print(f"[run_model_config] idx={idx} model={model} data_group={data_group}")
    print(f"[run_model_config] params: {model_params}")

    study_name = f"splitrca_grid_{model}"
    results_dir = os.path.join(cli_args.outbase, study_name, "results")
    os.makedirs(results_dir, exist_ok=True)
    result_path = os.path.join(results_dir, f"config_{idx}.json")

    try:
        avg_rec_loss = run_config(args)
        status = "ok"
        error = None
    except Exception as exc:
        avg_rec_loss = None
        status = "failed"
        error = str(exc)
        print(f"[run_model_config] FAILED: {exc}")

    result = {
        "idx": idx,
        "model": model,
        "data_group": data_group,
        "params": model_params,
        "val_rec_loss": avg_rec_loss,
        "status": status,
        "error": error,
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    if status == "ok":
        print(f"[run_model_config] Recon Loss={avg_rec_loss:.6f} -> {result_path}")
    else:
        print(f"[run_model_config] Result (failed) saved to: {result_path}")
        raise SystemExit(1)
