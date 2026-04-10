import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from model.setup import prepare_datasets, setup_devices
from model.training import run_env


def process_fedrca(args):
    # --- Discover all candidate dataset directories (2 levels deep under processed_dir) ---
    processed_root = Path(args.processed_dir)
    all_dirs = [
        tb
        for phase in sorted(processed_root.iterdir())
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
        return

    print(f"\n📂 Found {len(all_dirs)} dataset(s): {[d.name for d in all_dirs]}\n")

    # Create ONE shared output folder for the whole run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(
        args.outbase, args.data_group_name, f"{timestamp}_seed{args.seed}"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["dummy", "fedrca", "tcn", "gru", "xlstm", "transformer"],
        default="xlstm",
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
        "--num_rounds", type=int, default=7, help="number of rounds to simulate;"
    )
    parser.add_argument(
        "--local_epoch", type=int, default=1, help="number of local epochs;"
    )
    parser.add_argument(
        "--lr", type=float, default=0.01, help="learning rate for inner solver;"
    )
    parser.add_argument(
        "--hidden", type=int, default=64, help="Number of hidden units."
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size.")

    parser.add_argument("--seed", help="seed for randomness;", type=int, default=123)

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
        "--window_size", help="Window size for historical graphs", type=int, default=3
    )
    parser.add_argument(
        "--normalization_window_size",
        help="Window size for historical graphs",
        type=int,
        default=27,
    )
    parser.add_argument(
        "--input_freq",
        help="Input frequency for preprocessing",
        type=str,
        default="15s",
    )
    parser.add_argument(
        "--split_ratio", help="Split ratio for train dataset", type=float, default=0.2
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
        "--baseline_samples", help="Number of baseline samples", type=int, default=3
    )
    parser.add_argument(
        "--threshold_multiplier",
        help="Temperature for evaluation",
        type=float,
        default=1.12,
    )
    parser.add_argument(
        "--consecutive_anomaly_steps",
        help="Number of consecutive steps to flag anomaly",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--rca_lookback",
        help="Number of steps before the first detected anomaly to include in RCA loss accumulation (0 = start exactly at detection)",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--pagerank_alpha",
        help="Teleport probability for PageRank ranking.",
        type=float,
        default=0.22,
    )
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Save the best weights based on validation F1.",
        default=True,
    )
    parser.add_argument(
        "--test",
        action="store_true",
        default=True,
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
        "--xlstm_layers", type=int, default=1, help="Number of layers in xLSTM."
    )
    parser.add_argument(
        "--xlstm_dropout",
        type=float,
        default=0.1,
        help="Dropout probability for xLSTM.",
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

    process_fedrca(args)
