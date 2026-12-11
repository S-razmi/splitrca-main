"""
tune_model.py – Stage 1 of the tuning: the forecaster (per-pod LSTM), by random search on the tuning slice.

Candidates: candidate 0 is the forecaster of the config; the others are drawn at random (fixed by the config seed):
window_size uniform in [2, largest window the runs allow], hidden from HIDDEN, lr log-uniform in [1e-4, 1e-1],
weight_decay log-uniform in [1e-6, 1e-2], lstm_dropout uniform in [0, 0.5]. Not searched: local_epoch (a training
budget, the same for every candidate), warmup_steps (set by the run length) and lstm_layers.

--index i   trains candidate i on the three inner folds of the tuning slice (one process per fold) and writes its
            forecast loss on the fault-free steps of the validation runs. No detection, no ranking, no fault label.
            Every candidate is scored on the same steps of each run: from the largest window_size to the fault.
--select    takes the candidate with the lowest loss (mean over the folds), then trains it once more on every
            inner fold and saves these forecasters; the later stages score all their candidates on them.

All other settings come from --config with CLI overrides, exactly as in main.py.

    python scripts/tune_model.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --n_candidates 60 --index 0
    python scripts/tune_model.py --config configs/rcabench.yaml --tuning_dir outputs/tuning_x --n_candidates 60 --select
"""

from pathlib import Path

import h5py
import numpy as np

from tune_common import forecast_loss, on_folds, parse_args, read_candidates, train_and_save, write_best, write_candidate
from utils.utils import discover_dataset_dir

HIDDEN = [8, 16, 32, 64, 128]
WINDOW_SIZE_MIN = 2
KEYS = ["window_size", "hidden", "lr", "weight_decay", "lstm_dropout"]


def window_size_max(args):
    """Largest window_size that RCAClient.evaluate() accepts on every run:
    window_size + warmup_steps + min_normal_eval_steps <= earliest fault step (read from the run labels)."""
    fault_steps = []
    for dataset_dir in discover_dataset_dir(data_group=args.data_group, preprocessed_data_dir=Path(args.processed_dir)):
        for path in sorted(dataset_dir.glob("*/*/sequence.h5")):
            with h5py.File(path, "r") as f:
                fault_steps.append(int(np.flatnonzero(f["label"][:] == 1)[0]))
    if not fault_steps:
        raise ValueError(f"no sequence.h5 found for {args.data_group} in {args.processed_dir}")
    largest = min(fault_steps) - args.warmup_steps - args.min_normal_eval_steps
    if largest < WINDOW_SIZE_MIN:
        raise ValueError(f"no room for a window: earliest fault at step {min(fault_steps)}, warmup_steps "
                         f"{args.warmup_steps}, min_normal_eval_steps {args.min_normal_eval_steps}")
    return largest


def candidates(args, count, window_max):
    """Candidate 0: the forecaster of the config. Candidates 1..count-1: random draws, the same on every call."""
    rng = np.random.default_rng(args.seed)
    drawn = [{"window_size": int(rng.integers(WINDOW_SIZE_MIN, window_max + 1)),
              "hidden": int(rng.choice(HIDDEN)),
              "lr": float(10 ** rng.uniform(-4, -1)),
              "weight_decay": float(10 ** rng.uniform(-6, -2)),
              "lstm_dropout": float(rng.uniform(0.0, 0.5))} for _ in range(count - 1)]
    return [{key: getattr(args, key) for key in KEYS}] + drawn


if __name__ == "__main__":
    args, own = parse_args({"--n_candidates": dict(type=int, required=True, help="size of the random search")})
    if args.model != "lstm":
        raise ValueError(f"the final method uses the LSTM forecaster, got model={args.model!r}")
    stage_dir = own.tuning_dir / "model"
    window_max = window_size_max(args)
    if not WINDOW_SIZE_MIN <= args.window_size <= window_max:
        raise ValueError(f"window_size {args.window_size} of the config is outside [{WINDOW_SIZE_MIN}, {window_max}]")
    all_candidates = candidates(args, own.n_candidates, window_max)

    if own.select:
        table = read_candidates(stage_dir, all_candidates)
        best = all_candidates[int(table.loc[table["val_rec_loss"].idxmin(), "index"])]
        write_best(stage_dir, table, best)
        for key, value in best.items():
            setattr(args, key, value)
        print(on_folds(train_and_save, args, own.tuning_dir))
    else:
        settings = all_candidates[own.index]
        for key, value in settings.items():
            setattr(args, key, value)
        write_candidate(stage_dir, own.index, settings, on_folds(forecast_loss, args, window_max))
