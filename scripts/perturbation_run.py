"""One (method, dataset, CV fold, repeat) of the onset-perturbation experiment: train and
test like repeat `repeat_index` / fold `fold` of main.py's repeat_splitrca, then re-rank
the fold's test cases under every onset shift (scripts/onset_perturbation.py).

    python scripts/perturbation_run.py --method splitrca|centralized --fold F \
        --repeat_index I [--keep_h5] --config configs/re2-tt.yaml [main.py flags]

Writes <outbase>/onset_perturbation/<method>/<dataset>/<ts>_seed<s>_fold<f>/per_case.csv.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.centralized.setup import setup_centralized  # noqa: E402
from main import parse_args, process_splitrca  # noqa: E402
from model.setup import setup_devices  # noqa: E402
from preprocess.misc import CV_NUM_PARTITIONS  # noqa: E402
from scripts.onset_perturbation import perturb_fold  # noqa: E402

SETUP_FNS = {"splitrca": setup_devices, "centralized": setup_centralized}


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--method", choices=list(SETUP_FNS), required=True)
    own.add_argument("--fold", type=int, required=True)
    own.add_argument("--repeat_index", type=int, required=True)
    own.add_argument("--keep_h5", action="store_true", help="keep the fold's node_loss_map h5 files")
    cli, rest = own.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = parse_args()

    if not 0 <= cli.fold < CV_NUM_PARTITIONS:
        raise ValueError(f"fold must be in [0, {CV_NUM_PARTITIONS}), got {cli.fold}")
    if not 0 <= cli.repeat_index < args.num_repeats:
        raise ValueError(f"repeat_index must be in [0, num_repeats={args.num_repeats}), got {cli.repeat_index}")
    if not (args.cross_validation and args.test and args.save_pickles):
        raise ValueError("needs cross_validation, test and save_pickles all true")
    if args.seed is None:
        raise ValueError("seed is required")
    if isinstance(args.data_group, list) and len(args.data_group) != 1:
        raise ValueError(f"one dataset per run, got {args.data_group}")

    # Same seeding as repeat_splitrca: the CV split uses the base seed, the rest base + i.
    base_seed = args.seed
    args.seed = base_seed + cli.repeat_index
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    parent_dir = os.path.join(args.outbase, "onset_perturbation", cli.method, args.data_group_name)
    os.makedirs(parent_dir, exist_ok=True)
    out_dir = Path(process_splitrca(
        args, parent_dir=parent_dir, split_seed=base_seed, cv_fold=cli.fold,
        setup_fn=SETUP_FNS[cli.method],
    ))

    df = perturb_fold(out_dir, args)
    df.insert(0, "method", cli.method)
    df.insert(2, "seed", args.seed)
    df.insert(3, "fold", cli.fold)
    df.to_csv(out_dir / "per_case.csv", index=False)
    print(f"Perturbation: {len(df) // df.shift_sec.nunique()} cases x {df.shift_sec.nunique()} shifts -> {out_dir / 'per_case.csv'}")

    if not cli.keep_h5:
        for h5 in out_dir.glob("node_loss_map_*.h5"):
            h5.unlink()


if __name__ == "__main__":
    main()
