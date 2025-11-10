import os
import argparse
import random
import copy
import numpy as np
import torch
from pathlib import Path

from model import setupGC
from model.training import run_fedigl


def process_fedigl(clients, server):
    print("\nDone setting up FedAvg devices.")

    frame = run_fedigl(
        clients, server, args.num_rounds, args.local_epoch, args, samp=None
    )
    if args.repeat is None:
        outfile = os.path.join(outpath, f"accuracy_fedavg_GC{suffix}.csv")
    else:
        outfile = os.path.join(
            outpath, "repeats", f"{args.repeat}_accuracy_fedavg_GC{suffix}.csv"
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
        "--lr", type=float, default=0.001, help="learning rate for inner solver;"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=5e-4,
        help="Weight decay (L2 loss on parameters).",
    )
    parser.add_argument(
        "--nlayer", type=int, default=3, help="Number of GINconv layers"
    )
    parser.add_argument(
        "--hidden", type=int, default=64, help="Number of hidden units."
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout rate (1 - keep probability).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for node classification."
    )
    parser.add_argument("--seed", help="seed for randomness;", type=int, default=123)

    parser.add_argument(
        "--datapath",
        type=str,
        default="./processed_data",
        help="The input path of data.",
    )
    parser.add_argument(
        "--outbase", type=str, default="./outputs", help="The base path for outputting."
    )
    parser.add_argument("--repeat", help="index of repeating;", type=int, default=None)
    parser.add_argument(
        "--data_group", help="specify the group of datasets", type=str, default="mix"
    )

    parser.add_argument(
        "--convert_x",
        help="whether to convert original node features to one-hot degree features",
        type=bool,
        default=False,
    )
    parser.add_argument(
        "--overlap",
        help="whether clients have overlapped data",
        type=bool,
        default=False,
    )
    parser.add_argument(
        "--standardize",
        help="whether to standardize the distance matrix",
        type=bool,
        default=False,
    )
    parser.add_argument(
        "--seq_length",
        help="the length of the gradient norm sequence",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--mode",
        choices=["preprocess", "train", "eval", "fit_drain_parser"],
        default="eval",
        help="Which stage to run: preprocess | train | eval",
    )
    parser.add_argument(
        "--epsilon2", help="the threshold epsilon2 for GCFL", type=float, default=0.1
    )
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=1.0)

    parser.add_argument("--lambda3", type=float, default=0.15)

    parser.add_argument("--subgraph_ration", type=float, default=0.25)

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

    EPS_1 = args.epsilon1
    EPS_2 = args.epsilon2

    outbase = os.path.join(args.outbase, f"seqLen{args.seq_length}")

    if args.overlap and args.standardize:
        outpath = os.path.join(outbase, f"standardizedDTW/multiDS-overlap")
    elif args.overlap:
        outpath = os.path.join(outbase, f"multiDS-overlap")
    elif args.standardize:
        outpath = os.path.join(outbase, f"standardizedDTW/multiDS-nonOverlap")
    else:
        outpath = os.path.join(outbase, f"multiDS-nonOverlap")
    outpath = os.path.join(outpath, args.data_group, f"eps_{EPS_1}_{EPS_2}")
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")

    if not args.convert_x:
        """using original features"""
        suffix = ""
        print("Preparing data (original features) ...")
    else:
        """using node degree features"""
        suffix = "_degrs"
        print("Preparing data (one-hot degree features) ...")

    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)

    splitedData, df_stats = setupGC.prepare_datasets(
        args.datapath,
        args.data_group,
        args.batch_size,
        convert_x=args.convert_x,
        seed=seed_dataSplit,
    )
    print("Done")

    if args.repeat is None:
        outf = os.path.join(outpath, f"stats_trainData{suffix}.csv")
    else:
        outf = os.path.join(
            outpath, "repeats", f"{args.repeat}_stats_trainData{suffix}.csv"
        )
    df_stats.to_csv(outf)
    print(f"Wrote to {outf}")

    init_clients, init_server, init_idx_clients = setupGC.setup_devices(
        splitedData, args
    )
    print("\nDone setting up devices.")
    process_fedigl(
        clients=copy.deepcopy(init_clients), server=copy.deepcopy(init_server)
    )
