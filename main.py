import os
import argparse
import random
import copy
import numpy as np
import torch
from pathlib import Path
from model import setupGC
from model.training import run_env


def process_fedrca(clients, server):
    print("\nDone setting up FedAvg devices.")

    frame = run_env(clients, server, args.num_rounds, args.local_epoch, args)
    if args.repeat is None:
        outfile = os.path.join(outpath, f"accuracy_fedavg_GC.csv")
    else:
        outfile = os.path.join(
            outpath, "repeats", f"{args.repeat}_accuracy_fedavg_GC.csv"
        )

    garph_nums = []
    for c in clients:
        garph_nums.append(c.train_size)

    graph_nums_tensor = torch.tensor(garph_nums, dtype=torch.float32)
    test_accs = torch.tensor(frame["test_acc"].values, dtype=torch.float32)
    weighted_avg = torch.sum(graph_nums_tensor * test_accs) / torch.sum(
        graph_nums_tensor
    )
    print(f"average test accuracy: {weighted_avg.item():.4f}")

    frame.to_csv(outfile)
    print(f"Wrote to file: {outfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument(
        "--num_repeat",
        type=int,
        default=5,
        help="number of repeating rounds to simulate;",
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
        "--nlayer", type=int, default=3, help="Number of GINconv layers"
    )
    parser.add_argument(
        "--hidden", type=int, default=512, help="Number of hidden units."
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout rate (1 - keep probability).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1, help="Batch size for node classification."
    )
    parser.add_argument("--seed", help="seed for randomness;", type=int, default=123)

    parser.add_argument(
        "--datapath",
        type=Path,
        default="processed_data",
        help="The input path of data.",
    )
    parser.add_argument(
        "--outbase", type=str, default="outputs", help="The base path for outputting."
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
        "--mode",
        choices=["preprocess", "train", "eval", "fit_drain_parser"],
        default="eval",
        help="Which stage to run: preprocess | train | eval",
    )
    parser.add_argument(
        "--window_size", help="Window size for historical graphs", type=int, default=5
    )
    parser.add_argument(
        "--split_ratio", help="Split ratio for train dataset", type=float, default=0.2
    )
    parser.add_argument(
        "--lambda_rec", help="Reconstruction Loss constant", type=float, default=1
    )
    parser.add_argument(
        "--lambda_orth", help="Orthogonalitiy Loss constant", type=float, default=0
    )
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

    seed_dataSplit = 123

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    outbase = os.path.join(args.outbase)
    outpath = os.path.join(outbase, "_".join(f"{n}" for n in args.data_group))
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")
    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)

    splitedData, df_stats = setupGC.prepare_datasets(
        data_dir=args.datapath,
        data_groups=args.data_group,
        batch_size=args.batch_size,
        seed=seed_dataSplit,
        test_ratio=args.split_ratio,
        val_ratio=args.split_ratio,
    )
    print("Done")

    if args.repeat is None:
        outf = os.path.join(outpath, f"stats_trainData.csv")
    else:
        outf = os.path.join(outpath, "repeats", f"{args.repeat}_stats_trainData.csv")

    df_stats.to_csv(outf)
    print(f"Wrote to {outf}")

    init_clients, init_server, init_idx_clients = setupGC.setup_devices(
        splitedData, args
    )
    print("\nDone setting up devices.")
    process_fedrca(
        clients=copy.deepcopy(init_clients), server=copy.deepcopy(init_server)
    )
