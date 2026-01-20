import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from model import setupGC
from model.training import run_env
from utils.extract_graph_samples import extract_graph_samples


def process_fedrca(args):
    print("\nDone setting up FedAvg devices.")

    splitedData = setupGC.prepare_datasets(
        data_dir=args.processed_dir,
        data_groups=args.data_group,
        batch_size=args.batch_size,
        seed=args.seed,
        test_ratio=args.split_ratio,
        val_ratio=args.split_ratio,
        use_logs=args.use_logs,
        use_traces=args.use_traces,
        use_metrics=args.use_metrics,
        from_cache=args.from_cache,
    )

    init_clients, init_server, init_idx_clients = setupGC.setup_devices(
        splitedData, args
    )
    run_env(init_clients, init_server, args.num_rounds, args.local_epoch, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["dummy", "fedrca"],
        default="fedrca",
        help="Which model to use",
    )
    # parser.add_argument(
    #     "--mode",
    #     choices=["preprocess", "train", "eval"],
    #     default="train",
    #     help="Which stage to run: preprocess | train | eval",
    # )
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument(
        "--enable_fl",
        type=bool,
        default=False,
        help="enable federated learning and codebook sync;",
    )

    parser.add_argument(
        "--num_rounds", type=int, default=1000, help="number of rounds to simulate;"
    )
    parser.add_argument(
        "--local_epoch", type=int, default=1, help="number of local epochs;"
    )
    parser.add_argument(
        "--lr", type=float, default=0.01, help="learning rate for inner solver;"
    )
    parser.add_argument(
        "--hidden", type=int, default=256, help="Number of hidden units."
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
    parser.add_argument(
        "--recon_round",
        type=int,
        default=1000,
        help="reconstruction rounds",
    )
    parser.add_argument("--repeat", help="index of repeating;", type=int, default=None)
    parser.add_argument(
        "--data_group",
        nargs="+",
        help="specify the group of datasets",
        type=str,
        default="all",
    )
    parser.add_argument(
        "--window_size", help="Window size for historical graphs", type=int, default=7
    )
    parser.add_argument(
        "--temperature",
        help="Temperature Variable for calculating prototype contrastive loss",
        type=int,
        default=0.07,
    )
    parser.add_argument(
        "--split_ratio", help="Split ratio for train dataset", type=float, default=0.2
    )
    parser.add_argument(
        "--lambda_rec", help="Reconstruction Loss constant", type=float, default=1
    )
    parser.add_argument(
        "--lambda_con", help="Contrastive Loss constant", type=float, default=1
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
    parser.add_argument(
        "--error_safety_margin", help="error safety margin", type=float, default=1.5
    )

    parser.add_argument(
        "--from_cache", help="use cached data", type=bool, default=True
    )
    parser.add_argument(
        "--feature_mask_ratio",
        help="Making ratio for node features",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--edge_dropout",
        help="Edge dropout ratio",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--top_k", help="Top k for evaluation", type=int, default=3
    )
    parser.add_argument(
        "--eps", help="Epsilon for evaluation", type=float, default=1e-6
    )
    parser.add_argument(
        "--baseline_samples", help="Number of baseline samples", type=int, default=3
    )
    parser.add_argument(
        "--fault_detection_threshold", help="Fault detection threshold", type=int, default=10
    )
    parser.add_argument(
        "--tau", help="Temperature for evaluation", type=float, default=6.0
    )
    parser.add_argument(
        "--consecutive_anomaly_steps",
        help="Number of consecutive steps to flag anomaly",
        type=int,
        default=2,
    )
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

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
