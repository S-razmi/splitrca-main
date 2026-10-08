"""Centralized splitrca baseline.

Same CLI / configs as main.py, e.g. from the repo root:
    python -m baselines.centralized.run --config configs/re2-tt.yaml

One SLURM-array task can run one repeat/fold combination:
    python -m baselines.centralized.run --config configs/re2-tt.yaml \
        --fold 0 --repeat_index 0 --run_group slurm_12345_repeats5_cv3_seed123

Results go to <outbase>/centralized/<data_group>/... so they never mix with
the splitrca runs.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from baselines.centralized.setup import setup_centralized
from main import parse_args, prepare_output_root, process_splitrca, repeat_splitrca
from model.ablation import AblationConfig
from preprocess.misc import CV_NUM_PARTITIONS


def main():
    task_parser = argparse.ArgumentParser(add_help=False)
    task_parser.add_argument("--fold", type=int)
    task_parser.add_argument("--repeat_index", type=int)
    task_parser.add_argument("--run_group")
    task, remaining = task_parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]

    args = parse_args()
    args.outbase = os.path.join(args.outbase, "centralized")
    prepare_output_root(args)

    task_values = (task.fold, task.repeat_index, task.run_group)
    if all(value is None for value in task_values):
        repeat_splitrca(args, setup_fn=setup_centralized)
        return
    if any(value is None for value in task_values):
        raise ValueError(
            "--fold, --repeat_index, and --run_group must be provided together"
        )
    if not 0 <= task.fold < CV_NUM_PARTITIONS:
        raise ValueError(
            f"fold must be in [0, {CV_NUM_PARTITIONS}), got {task.fold}"
        )
    if not 0 <= task.repeat_index < args.num_repeats:
        raise ValueError(
            f"repeat_index must be in [0, num_repeats={args.num_repeats}), "
            f"got {task.repeat_index}"
        )
    if not args.cross_validation:
        raise ValueError("single-fold execution requires cross_validation=true")
    if not args.test:
        raise ValueError("single-fold execution requires test=true")
    if args.seed is None:
        raise ValueError("single-fold execution requires a base seed")
    if not isinstance(args.data_group, list) or len(args.data_group) != 1:
        raise ValueError(
            f"single-fold execution requires exactly one data_group, got {args.data_group!r}"
        )
    if Path(task.run_group).name != task.run_group:
        raise ValueError(f"run_group must be a single path component, got {task.run_group!r}")

    base_seed = args.seed
    args.seed = base_seed + task.repeat_index
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    parent_dir = os.path.join(
        args.outbase,
        args.data_group_name,
        AblationConfig.from_args(args).name(),
        task.run_group,
    )
    os.makedirs(parent_dir, exist_ok=True)
    out_dir = process_splitrca(
        args,
        parent_dir=parent_dir,
        split_seed=base_seed,
        cv_fold=task.fold,
        setup_fn=setup_centralized,
    )
    print(f"Centralized repeat/fold output: {out_dir}")


if __name__ == "__main__":
    main()
