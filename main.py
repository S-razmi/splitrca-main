import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

from model.ablation import AblationConfig, SIGNAL_KEYS, str2bool
from model.setup import prepare_datasets, setup_devices
from model.training import run_env
from utils.report import (
    aggregate_eval_details,
    aggregate_repeat_results,
    generate_avg_report,
)


def discover_dataset_dir(preprocessed_data_dir: Path):
    # --- Discover all candidate dataset directories (2 levels deep under processed_dir) ---
    all_dirs = [
        tb
        for phase in sorted(preprocessed_data_dir.iterdir())
        if phase.is_dir()
        for tb in sorted(phase.iterdir())
        if tb.is_dir()
    ]
    if args.data_group != ["all"]:
        all_dirs = [d for d in all_dirs if d.name in args.data_group]

    if not all_dirs:
        print(
            f"⚠️  No datasets found under '{args.processed_dir}' matching {args.data_group}"
        )
        return None

    print(f"\n📂 Found {len(all_dirs)} dataset(s): {[d.name for d in all_dirs]}\n")
    return all_dirs


def process_splitrca(args, parent_dir=None, split_seed=None):
    ablation_config = AblationConfig.from_args(args)
    preprocessed_root = Path(args.processed_dir)
    all_dirs = discover_dataset_dir(preprocessed_root)

    # Create output folder — inside parent_dir when running repeats
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if parent_dir is not None:
        out_dir = os.path.join(parent_dir, f"{timestamp}_seed{args.seed}")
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
        exclude_features = [
            # 'trace-lat-p95',
            "trace-in-edge-cv",
            #  'trace-lat-p99',
            "trace-out-edge-reqcount",
            "trace-in-edge-reqcount",
            #  'trace-lat-mean',
            "trace-in-edge-p95",
            "trace-cp-ratio",
            #  'trace-reqcount',
            "trace-out-edge-cv",
            "trace-cp-contribution",
            #  'trace-lat-cv',
            "trace-out-edge-p95",
        ]
        if exclude_features:
            print(f"  🚫 Excluding features: {exclude_features}")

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
            exclude_features=exclude_features,
            normalization_window_size=args.normalization_window_size,
            normalization=args.normalization,
        )
        if not dataset:
            print(f"  ⚠️  No data loaded for {dataset_dir.name}, skipping.")
            continue

        # 2. Build per-node models + server for this dataset
        clients, server, _ = setup_devices(dataset, args)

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


def repeat_splitrca(args):
    """Run process_splitrca num_repeats times with different seeds, then average results."""
    num_repeats = args.num_repeats
    base_seed = args.seed
    ablation_config = AblationConfig.from_args(args)

    # All repeats live under one shared root folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    repeats_root = os.path.join(
        args.outbase,
        args.data_group_name,
        ablation_config.name(),
        f"{timestamp}_repeats{num_repeats}_seed{base_seed}",
    )
    os.makedirs(repeats_root, exist_ok=True)

    repeat_dirs = []
    for i in range(num_repeats):
        seed = base_seed + i if base_seed is not None else None
        if seed is not None:
            args.seed = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)

        print(f"\n{'#'*70}")
        seed_str = f"  (seed={seed})" if seed is not None else ""
        print(f"  REPEAT {i + 1}/{num_repeats}{seed_str}")
        print(f"{'#'*70}")

        out_dir = process_splitrca(args, parent_dir=repeats_root, split_seed=base_seed)
        if out_dir is not None:
            repeat_dirs.append(out_dir)

    args.seed = base_seed  # restore

    if repeat_dirs:
        print(f"\n{'='*70}")
        print(f"Aggregating results from {len(repeat_dirs)} repeat(s)…")
        aggregate_repeat_results(repeat_dirs, repeats_root)
        avg_eval_df = aggregate_eval_details(repeat_dirs, repeats_root)
        generate_avg_report(repeat_dirs, args, repeats_root, avg_eval_df=avg_eval_df)
        print(f"{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=[
            "dummy",
            "splitrca",
            "tcn",
            "gru",
            "lstm",
            "problstm",
            "transformer",
        ],
        default="lstm",
        help="Which model to use",
    )
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument(
        "--enable_fl",
        type=bool,
        default=False,
        help="enable federated learning;",
    )

    parser.add_argument(
        "--num_rounds", type=int, default=3, help="number of rounds to simulate;"
    )
    parser.add_argument(
        "--local_epoch", type=int, default=5, help="number of local epochs;"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="learning rate for inner solver; 0.1 was tuned for problstm's "
        "variance-clamped NLL loss and destabilizes plain MSE/Huber "
        "regression (e.g. --model lstm), causing training to collapse to a "
        "near-constant prediction.",
    )
    parser.add_argument(
        "--hidden", type=int, default=64, help="Number of hidden units."
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size.")

    parser.add_argument("--seed", help="seed for randomness;", type=int, default=123)
    parser.add_argument(
        "--num_repeats",
        help="Number of times to repeat the experiment with different seeds (seed, seed+1, …).",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--datapath",
        type=Path,
        default="data",
        help="The input path of data.",
    )
    parser.add_argument(
        "--outbase", type=str, default="outputs", help="The base path for outputting."
    )
    parser.add_argument(
        "--processed_dir",
        type=str,
        default="processed_data",
        help="The base path for saving preprocessed data.",
    )
    parser.add_argument("--repeat", help="index of repeating;", type=int, default=None)
    parser.add_argument(
        "--data_group",
        nargs="+",
        help="specify the group of datasets",
        type=str,
        default=["RE2-TT"],
    )
    parser.add_argument(
        "--window_size", help="Window size for historical graphs", type=int, default=200
    )
    parser.add_argument(
        "--normalization_window_size",
        help="Window size for historical graphs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--normalization",
        choices=[
            "rolling_zscore",
            "minmax",
            "zscore",
            "per_dataset_robust",
        ],
        default="per_dataset_robust",
        help=(
            "Normalization strategy: 'rolling' = sliding-window z-score; "
            "'minmax' = per-experiment global min-max scaling to [0, 1]."
            "'zscore' = per-experiment global zscore scaling to [0, 1]. based on pre fault statistics"
        ),
    )
    parser.add_argument(
        "--input_freq",
        help="Input frequency for preprocessing",
        type=str,
        default="1s",
    )
    parser.add_argument(
        "--split_ratio", help="Split ratio for train dataset", type=float, default=0.4
    )
    parser.add_argument(
        "--use_logs", help="include logs in input", type=bool, default=True
    )
    parser.add_argument(
        "--use_metrics", help="include metrics in input", type=bool, default=True
    )
    parser.add_argument(
        "--use_traces", help="include traces in input", type=bool, default=True
    )

    parser.add_argument("--from_cache", help="use cached data", type=bool, default=True)
    parser.add_argument(
        "--ad_window",
        help="Rolling history window for signal anomaly detection",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--entropy_drop_thresh",
        help="Entropy collapse threshold",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--mean_elev_thresh", help="Mean elevation threshold", type=float, default=2.0
    )
    parser.add_argument(
        "--std_elev_thresh", help="Std expansion threshold", type=float, default=2.0
    )
    parser.add_argument(
        "--rca_lookback",
        help="Number of steps before the first detected anomaly"
        "to include in RCA loss accumulation (0 = start exactly at detection)",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--rca_use_gt_anomaly",
        action="store_true",
        default=False,
        help="Use ground-truth fault labels to trigger RCA instead of the predicted anomaly alarm. "
        "AD metrics are still computed from predictions; only the RCA loss accumulation window changes.",
    )
    parser.add_argument(
        "--pagerank_alpha",
        help="Teleport probability for PageRank ranking.",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--ablation_config",
        type=str,
        default=None,
        help="Path to a JSON file containing ablation switches.",
    )
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--use_floor_removal", type=str2bool, default=None)
    parser.add_argument("--use_confidence_weighting", type=str2bool, default=None)
    parser.add_argument("--use_pagerank", type=str2bool, default=None)
    parser.add_argument("--num_probe_channels", type=int, choices=[1, 4], default=None)
    parser.add_argument(
        "--disabled_signals",
        nargs="*",
        choices=SIGNAL_KEYS,
        default=None,
        help="Golden signals to exclude from AD and RCA.",
    )
    parser.add_argument("--use_entropy_trigger", type=str2bool, default=None)
    parser.add_argument("--use_std_trigger", type=str2bool, default=None)
    parser.add_argument("--use_mean_trigger", type=str2bool, default=None)
    parser.add_argument(
        "--ad_mode",
        choices=["geometry", "percentile"],
        default=None,
    )
    parser.add_argument(
        "--signal_vote_threshold",
        type=int,
        default=None,
        help="Number of enabled golden signals that must fire for a system anomaly.",
    )
    parser.add_argument("--signal_vote_window", type=int, default=None)
    parser.add_argument(
        "--per_signal_trigger_threshold",
        type=int,
        default=None,
        help="Number of geometry triggers required for a per-signal flag.",
    )
    parser.add_argument(
        "--no_pagerank",
        action="store_true",
        default=True,
        help="Disable PageRank and rank nodes by raw anomaly score only.",
    )
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Save the best weights based on validation F1.",
        default=False,
    )
    parser.add_argument(
        "--eval_train",
        action="store_true",
        default=True,
        help="Run full RCA evaluation on the training split each round. "
        "When disabled (default), only the training reconstruction loss is reported.",
    )
    parser.add_argument(
        "--save_pickles",
        action="store_true",
        default=True,
        help="Save optional diagnostic pickle artifacts such as node loss maps.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        default=False,
        help="After training, load best weights and evaluate on the test split.",
    )
    parser.add_argument(
        "--load_weights",
        type=str,
        default=None,
        help="Path to weights file to load. If provided, skips training.",
    )
    # ---- TCN-specific hyper-parameters (only used when --model tcn) ----------
    parser.add_argument(
        "--tcn_levels",
        type=int,
        default=3,
        help="Number of TCN residual blocks (dilation doubles each level).",
    )
    parser.add_argument(
        "--tcn_kernel",
        type=int,
        default=3,
        help="Kernel size for causal convolutions in TCN blocks.",
    )
    parser.add_argument(
        "--tcn_dropout",
        type=float,
        default=0.1,
        help="Dropout probability inside TCN causal conv layers.",
    )
    parser.add_argument(
        "--gru_layers",
        type=int,
        default=1,
        help="Number of layers in GRU.",
    )
    parser.add_argument(
        "--gru_dropout",
        type=float,
        default=0.1,
        help="Dropout probability for GRU (only applied if gru_layers > 1).",
    )
    parser.add_argument(
        "--lstm_layers",
        type=int,
        default=1,
        help="Number of layers in the LSTM (used by both --model lstm and --model problstm).",
    )
    parser.add_argument(
        "--lstm_dropout",
        type=float,
        default=0.1,
        help="Dropout probability for the LSTM (used by both --model lstm and --model problstm).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="L2 weight decay (Adam) applied to every per-node optimizer.",
    )
    parser.add_argument(
        "--lr_factor",
        type=float,
        default=0.5,
        help="Factor by which each per-node LR is reduced on plateau (ReduceLROnPlateau).",
    )
    parser.add_argument(
        "--lr_patience",
        type=int,
        default=3,
        help="Number of local epochs with no train-loss improvement before reducing a node's LR.",
    )
    parser.add_argument(
        "--transformer_layers",
        type=int,
        default=1,
        help="Number of layers in Transformer.",
    )
    parser.add_argument(
        "--transformer_nhead",
        type=int,
        default=4,
        help="Number of attention heads in Transformer.",
    )
    parser.add_argument(
        "--transformer_dropout",
        type=float,
        default=0.1,
        help="Dropout for Transformer.",
    )
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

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

    outpath = os.path.join(args.outbase, args.data_group_name)
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")
    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)

    repeat_splitrca(args)
