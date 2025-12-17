import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from utils.extract_graph_samples import extract_graph_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")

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
        "--processed_dir",
        type=str,
        default="processed_data",
        help="The base path for saving preprocessed data.",
    )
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
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    outpath = os.path.join(args.outbase, "_".join(f"{n}" for n in args.data_group))
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")
    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)

    extract_graph_samples(data_root=args.datapath, save_root=args.processed_dir)
