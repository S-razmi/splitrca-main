"""
grid_configs.py – Build a fixed hyperparameter GRID manifest for the splitrca
prediction models (lstm / gru / tcn / transformer), for a SLURM-array grid
search (no Optuna): one job per (model, config) combination.

Run this once, on the login node, before submitting the array job:

    python scripts/grid_configs.py --outbase outputs --data_group RE2-TT

It writes outputs/grid_manifest.json — a flat JSON list where element i is
the job description for SLURM_ARRAY_TASK_ID=i:

    {"idx": 0, "model": "lstm", "data_group": ["RE2-TT"], "params": {...}}

Then submit the array with a size matching the printed total, e.g.:

    sbatch --array=0-863 slurm/slurm_tune_model_grid.sh

Edit COMMON_GRID / MODEL_GRIDS below to change coverage vs. job count.
"""

import argparse
import itertools
import json
import os

# ─────────────────────────────────────────────────────────────────────────────
# Grid definition — edit these lists to trade off coverage vs. total job count.
# ─────────────────────────────────────────────────────────────────────────────

# Swept for every model family.
COMMON_GRID = {
    "hidden": [16, 32, 64],
    "lr": [1e-3, 1e-2],
    "weight_decay": [1e-4, 1e-3],
    "local_epoch": [1, 5],
}

# Swept only for the matching --model family.
MODEL_GRIDS = {
    "lstm": {
        "lstm_layers": [1, 2],
        "lstm_dropout": [0.0, 0.2],
    },
    "gru": {
        "gru_layers": [1, 2],
        "gru_dropout": [0.0, 0.2],
    },
    "tcn": {
        "tcn_levels": [2, 4],
        "tcn_kernel": [3, 5],
        "tcn_dropout": [0.0, 0.2],
    },
    "transformer": {
        "transformer_layers": [1, 2],
        "transformer_nhead": [2, 4],
        "transformer_dropout": [0.0, 0.2],
    },
}

ALL_MODELS = list(MODEL_GRIDS.keys())


def _product_dicts(grid: dict) -> list[dict]:
    """Cartesian product of a {key: [values]} dict -> list of {key: value} dicts."""
    keys = list(grid.keys())
    combos = itertools.product(*(grid[k] for k in keys))
    return [dict(zip(keys, combo)) for combo in combos]


def iter_configs(model: str) -> list[dict]:
    """All (common x model-specific) hyperparameter combinations for one model family."""
    if model not in MODEL_GRIDS:
        raise ValueError(f"Unknown model family: {model!r} (expected one of {ALL_MODELS})")

    common_combos = _product_dicts(COMMON_GRID)
    specific_combos = _product_dicts(MODEL_GRIDS[model])

    configs = []
    for common, specific in itertools.product(common_combos, specific_combos):
        params = dict(model=model, batch_size=1)
        params.update(common)
        params.update(specific)
        configs.append(params)
    return configs


def build_manifest(models: list[str], data_group: list[str]) -> list[dict]:
    manifest = []
    idx = 0
    for model in models:
        for params in iter_configs(model):
            manifest.append(
                {
                    "idx": idx,
                    "model": model,
                    "data_group": data_group,
                    "params": params,
                }
            )
            idx += 1
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the grid-search manifest for scripts/run_model_config.py"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        help="Model families to include in the manifest.",
    )
    parser.add_argument("--data_group", nargs="+", type=str, default=["RE2-SS"])
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument(
        "--manifest_name",
        type=str,
        default="grid_manifest.json",
        help="Filename written under --outbase.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()

    manifest = build_manifest(cli_args.models, cli_args.data_group)

    os.makedirs(cli_args.outbase, exist_ok=True)
    manifest_path = os.path.join(cli_args.outbase, cli_args.manifest_name)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    per_model_counts = {m: len(iter_configs(m)) for m in cli_args.models}
    print(f"Manifest written to: {manifest_path}")
    print(f"Total jobs: {len(manifest)}")
    for m, n in per_model_counts.items():
        print(f"  {m:12s} : {n} configs")
    print(f"\nSubmit with:\n  sbatch --array=0-{len(manifest) - 1} slurm/slurm_tune_model_grid.sh")
