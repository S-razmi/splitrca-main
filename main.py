import os
import argparse
import random
import numpy as np
import torch
import yaml
from pathlib import Path
from datetime import datetime

from model.ablation import AblationConfig, str2bool
from model.setup import prepare_datasets, setup_devices
from preprocess.misc import CV_NUM_PARTITIONS
from model.training import run_env
from utils.utils import discover_dataset_dir
from utils.report import (
    aggregate_eval_details,
    aggregate_repeat_results,
    generate_avg_report,
)


def process_splitrca(
    args, parent_dir=None, split_seed=None, cv_fold=None, setup_fn=setup_devices
):
    ablation_config = AblationConfig.from_args(args)
    preprocessed_root = Path(args.processed_dir)
    all_dirs = discover_dataset_dir(
        data_group=args.data_group, preprocessed_data_dir=preprocessed_root
    )

    # Create output folder — inside parent_dir when running repeats
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fold_tag = f"_fold{cv_fold}" if cv_fold is not None else ""
    if parent_dir is not None:
        out_dir = os.path.join(parent_dir, f"{timestamp}_seed{args.seed}{fold_tag}")
    else:
        out_dir = os.path.join(
            args.outbase,
            args.data_group_name,
            ablation_config.name(),
            f"{timestamp}_seed{args.seed}",
        )
    os.makedirs(out_dir, exist_ok=True)

    # --- Process each dataset independently ---
    for dataset_dir in all_dirs:
        print(f"\n{'='*60}")
        print(f"  Dataset: {dataset_dir.name}")
        print(f"{'='*60}")

        # 1. Load + split + normalise this one dataset
        print(f"  🚫 Excluding features: {args.exclude_features}")

        dataset = prepare_datasets(
            dataset=dataset_dir,
            batch_size=args.batch_size,
            seed=split_seed,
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
            normalization_use_run_correction=args.normalization_use_run_correction,
            normalization_use_train_global=args.normalization_use_train_global,
            normalization_use_asinh=args.normalization_use_asinh,
            cv_fold=cv_fold,
            calib_fraction=args.ad_calib_fraction,
            calib_seed=args.seed,
        )
        if not dataset:
            print(f"  ⚠️  No data loaded for {dataset_dir.name}, skipping.")
            continue

        # 2. Build per-node models + server for this dataset
        clients, server, _ = setup_fn(dataset, args)

        # 3. Train + evaluate (shared output folder, tagged with dataset name)
        run_env(
            clients,
            server,
            args.num_rounds,
            args.local_epoch,
            args,
            out_dir=out_dir,
            dataset=dataset_dir.name,
        )

    return out_dir


def repeat_splitrca(args, setup_fn=setup_devices):
    """Run process_splitrca num_repeats times with different seeds, then average results.

    With args.cross_validation, every repeat runs CV_NUM_PARTITIONS folds: the
    dataset is split into CV_NUM_PARTITIONS partitions and each fold trains,
    validates and tests on a different one (see preprocess.misc.cv_fold_split).
    The test results of all folds (of all repeats) are averaged.

    setup_fn(splited_data, args) -> (clients, server, idx_clients) builds the
    models for one dataset; baselines (e.g. baselines/centralized) swap it.
    """
    num_repeats = args.num_repeats
    base_seed = args.seed
    ablation_config = AblationConfig.from_args(args)
    if args.cross_validation and not args.test:
        raise ValueError(
            "cross_validation averages the per-fold test results; it needs test=true."
        )
    folds = list(range(CV_NUM_PARTITIONS)) if args.cross_validation else [None]

    # All repeats live under one shared root folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv_tag = f"_cv{CV_NUM_PARTITIONS}" if args.cross_validation else ""
    repeats_root = os.path.join(
        args.outbase,
        args.data_group_name,
        ablation_config.name(),
        f"{timestamp}_repeats{num_repeats}{cv_tag}_seed{base_seed}",
    )
    os.makedirs(repeats_root, exist_ok=True)

    repeat_dirs = []
    for i in range(num_repeats):
        seed = base_seed + i if base_seed is not None else None
        for fold in folds:
            # Re-seed before every fold so each fold starts from the same RNG state.
            if seed is not None:
                args.seed = seed
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)

            print(f"\n{'#'*70}")
            seed_str = f"  (seed={seed})" if seed is not None else ""
            fold_str = (
                f"  FOLD {fold + 1}/{CV_NUM_PARTITIONS}" if fold is not None else ""
            )
            print(f"  REPEAT {i + 1}/{num_repeats}{fold_str}{seed_str}")
            print(f"{'#'*70}")

            out_dir = process_splitrca(
                args,
                parent_dir=repeats_root,
                split_seed=base_seed,
                cv_fold=fold,
                setup_fn=setup_fn,
            )
            if out_dir is not None:
                repeat_dirs.append(out_dir)

    args.seed = base_seed  # restore

    if repeat_dirs:
        print(f"\n{'='*70}")
        print(f"Aggregating results from {len(repeat_dirs)} run(s)…")
        aggregate_repeat_results(repeat_dirs, repeats_root)
        avg_eval_df = aggregate_eval_details(repeat_dirs, repeats_root)
        generate_avg_report(repeat_dirs, args, repeats_root, avg_eval_df=avg_eval_df)
        print(f"{'='*70}")


def parse_args():
    """Parse the CLI (defaults from --config), seed the RNGs and derive
    device / data_group_name. Shared with the baselines' entry points."""
    # First pass: pull out just --config so its values can seed the defaults
    # of the real parser below. Any flag also passed on the command line
    # still overrides the config file value.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=str,
        default="configs/microcerl.yaml",
        help="Path to a YAML file of default argument values.",
    )
    config_args, _ = config_parser.parse_known_args()

    with open(config_args.config) as f:
        config_defaults = yaml.safe_load(f)

    parser = argparse.ArgumentParser(parents=[config_parser])

    # Flags invoked as a bare switch (no value) by existing slurm scripts.
    STORE_TRUE_FLAGS = {
        "save_weights",
        "eval_train",
        "save_pickles",
        "test",
    }

    for key, value in config_defaults.items():
        if key in STORE_TRUE_FLAGS:
            parser.add_argument(f"--{key}", action="store_true", default=None)
            parser.add_argument(f"--no_{key}", dest=key, action="store_false")
        elif isinstance(value, list):
            parser.add_argument(f"--{key}", nargs="+", type=str)
        elif value is None:
            parser.add_argument(f"--{key}", type=str)
        elif isinstance(value, bool):
            parser.add_argument(f"--{key}", type=str2bool)
        else:
            parser.add_argument(f"--{key}", type=type(value))

    parser.set_defaults(**config_defaults)

    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

    args.datapath = Path(args.datapath)

    nullable_keys = {key for key, value in config_defaults.items() if value is None}
    missing = [
        key
        for key in config_defaults
        if getattr(args, key) is None and key not in nullable_keys
    ]
    if missing:
        raise ValueError(
            f"Missing value(s) for {missing}: not set in {config_args.config} "
            "and not passed on the command line."
        )

    print(f"=== Config ({config_args.config}, CLI overrides applied) ===")
    for key, value in sorted(vars(args).items()):
        print(f"  {key}: {value}")
    print("=" * 50)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if isinstance(args.data_group, list):
        args.data_group_name = "_".join(args.data_group)
    else:
        args.data_group_name = args.data_group

    return args


def prepare_output_root(args):
    outpath = os.path.join(args.outbase, args.data_group_name)
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")
    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    args = parse_args()
    prepare_output_root(args)
    repeat_splitrca(args)
