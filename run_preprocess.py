import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from functools import partial

from utils.extract_graph_samples import extract_graph_samples, drain_logs
from preprocess.metrics import find_feature_union
from utils.misc import get_processed_path
def process_run(task, processed_dir):
    run, feature_union = task
    try:
        path = get_processed_path(run,processed_dir)
        logts_path = path
        # if not (logts_path/"logsts.csv").exists():
        #     print(f"Draining logs for {run}...")
        #     experiment_name = "OB" if "OB" in str(run) else "TT"
        #     drain_logs(run,logts_path,[experiment_name])
        # print(f"Extracting graph samples for {run}...")

        extract_graph_samples(
            fault_folder=run,
            logsts_path=logts_path,
            metrics_path=run,
            traces_path=run,
            delta_minutes=0,
            save=True,
        )
    except Exception as e:
        print(f"\n❌ Error processing {run}: {e}")

def main(args):
    dataset_names = [phase for phase in Path(args.datapath).iterdir() if phase.is_dir()]
    if args.data_group != "all":
        dataset_names = [
            data_dir
            for data_dir in dataset_names
            for client in args.data_group
            if data_dir.name == client
        ]
    
    tasks = []
    for experiment_name in dataset_names:
        if "SS" in str(experiment_name) or "RE1" in str(experiment_name):
            print(f"Path {experiment_name} Skipped!")
            continue
        if not experiment_name.exists():
            print(f"⚠️ Skipping {experiment_name}, not found")
            continue
        
        print(f"🔍 Pre-calculating feature union for {experiment_name}...")
        feature_union = find_feature_union(experiment_name)
        
        fault_dirs = [p for p in experiment_name.iterdir() if p.is_dir()]
        for path in fault_dirs:
            for run in path.iterdir():
                if run.is_dir():
                    tasks.append((run, feature_union))

    if not tasks:
        print("No tasks found to process.")
        return

    print(f"🚀 Found {len(tasks)} runs to process.")
    
    worker_fn = partial(process_run, processed_dir=args.processed_dir)
    
    if args.num_workers > 1:
        print(f"Using {args.num_workers} processes.")
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            # list() forces the generator to execute
            list(tqdm(executor.map(worker_fn, tasks), total=len(tasks), desc="Processing runs"))
    else:
        print("Using sequential processing.")
        for task in tqdm(tasks, desc="Processing runs"):
            worker_fn(task)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument("--num_workers", type=int, default=os.cpu_count(), help="Number of workers for parallel processing.")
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

    main(args)
