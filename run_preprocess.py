import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from functools import partial
from concurrent.futures import ProcessPoolExecutor

from preprocess.extract_samples import extract_samples, run_heads
from preprocess.log_features import TEMPLATE_MAP_FILE, fit_template_map
from preprocess.metrics import find_common_features
from preprocess.misc import get_processed_path
from preprocess.aiops2020 import preprocess_aiops2020
from preprocess.gaia import preprocess_gaia
from preprocess.rcabench import INPUT_FREQ as RCABENCH_INPUT_FREQ, preprocess_rcabench
from preprocess.microcerl import (
    INPUT_FREQ as MICROCERL_INPUT_FREQ,
    preprocess_microcerl,
)


def process_run(task, processed_dir, input_freq):
    run, feature_union = task
    try:
        extract_samples(
            fault_folder=run,
            metrics_path=run,
            traces_path=run,
            save=True,
            load_from_cache=args.load_from_cache,
            input_freq=input_freq,
            feature_union=feature_union,
        )
    except Exception as e:
        print(f"\n❌ Error processing {run}: {e}")


def main(args):
    normalized_groups = {group.lower() for group in args.data_group}
    if "aiops-2020" in normalized_groups:

        output = preprocess_aiops2020(
            datapath=args.datapath,
            processed_dir=Path(args.processed_dir),
            input_freq=args.input_freq,
            fault_ids=args.fault_ids,
            overwrite=args.overwrite,
        )
        print(f"AIOps-2020 preprocessing complete: {output}")
        return

    if "rcabench" in normalized_groups:
        if len(normalized_groups) != 1:
            raise ValueError(
                "RCABench preprocessing cannot be mixed with other data groups"
            )
        if args.mode != "extract":
            raise ValueError("RCABench preprocessing supports only --mode extract")
        if args.input_freq != RCABENCH_INPUT_FREQ:
            raise ValueError(
                f"RCABench preprocessing uses --input_freq {RCABENCH_INPUT_FREQ}, "
                f"got {args.input_freq!r}"
            )
        output = preprocess_rcabench(
            datapath=Path(args.datapath),
            processed_dir=Path(args.processed_dir),
            case_ids=args.rcabench_case_ids,
            overwrite=args.overwrite,
            num_workers=args.num_workers,
        )
        print(f"RCABench preprocessing complete: {output}")
        return

    if "microcerl" in normalized_groups:
        if len(normalized_groups) != 1:
            raise ValueError(
                "MicroCERL preprocessing cannot be mixed with other data groups"
            )
        if args.mode != "extract":
            raise ValueError("MicroCERL preprocessing supports only --mode extract")
        if args.input_freq != MICROCERL_INPUT_FREQ:
            raise ValueError(
                f"MicroCERL preprocessing uses --input_freq {MICROCERL_INPUT_FREQ}, "
                f"got {args.input_freq!r}"
            )
        output = preprocess_microcerl(
            datapath=Path(args.datapath),
            processed_dir=Path(args.processed_dir),
            case_ids=args.microcerl_case_ids,
            overwrite=args.overwrite,
            num_workers=args.num_workers,
            all_apps=args.microcerl_all_apps,
        )
        print(f"MicroCERL preprocessing complete: {output}")
        return

    if "gaia" in normalized_groups:
        if len(normalized_groups) != 1:
            raise ValueError(
                "GAIA preprocessing cannot be mixed with other data groups"
            )
        if args.gaia_source is None:
            raise ValueError("--gaia_source is required for GAIA preprocessing")
        if args.gaia_work_dir is None:
            raise ValueError("--gaia_work_dir is required for GAIA preprocessing")
        if args.mode != "extract":
            raise ValueError("GAIA preprocessing supports only --mode extract")
        if args.num_workers != 1:
            raise ValueError("GAIA preprocessing requires --num_workers 1")
        output = preprocess_gaia(
            source_root=args.gaia_source,
            work_dir=args.gaia_work_dir,
            processed_dir=Path(args.processed_dir),
            input_freq=args.input_freq,
            case_ids=args.gaia_case_ids,
            overwrite=args.overwrite,
        )
        print(f"GAIA preprocessing complete: {output}")
        return

    dataset_names = [phase for phase in Path(args.datapath).iterdir() if phase.is_dir()]
    dataset_names = [
        data_dir
        for data_dir in dataset_names
        for client in args.data_group
        if data_dir.name == client
    ]

    # NEW: Find Common Features across All Selected Datasets
    print(
        f"🔍 Calculating Intersection of Metrics across {len(dataset_names)} datasets..."
    )
    # Filter only valid datasets first
    valid_datasets = [d for d in dataset_names if not ("RE1" in str(d)) and d.exists()]
    common_features = find_common_features(valid_datasets)
    print(f"✅ Found {len(common_features)} common metrics.")
    # print(f"Sample: {common_features[:5]}")

    tasks = []
    for experiment_name in dataset_names:
        if "RE1" in str(experiment_name):
            print(f"Path {experiment_name} Skipped!")
            continue
        if not experiment_name.exists():
            print(f"⚠️ Skipping {experiment_name}, not found")
            continue

        # print(f"🔍 Pre-calculating feature union for {experiment_name}...")
        # feature_union = find_feature_union(experiment_name)

        fault_dirs = [p for p in experiment_name.iterdir() if p.is_dir()]
        for path in fault_dirs:
            for run in path.iterdir():
                if run.is_dir():
                    tasks.append((run, common_features))

    # One Drain template map per dataset, fitted on all its runs (before sharding, so every
    # shard gets the same deterministic map); refitted only with --overwrite.
    for experiment_name in dataset_names:
        runs = sorted(run for run, _ in tasks if run.parent.parent == experiment_name)
        if not runs:
            continue
        map_path = (
            get_processed_path(runs[0], args.processed_dir).parent.parent
            / TEMPLATE_MAP_FILE
        )
        if map_path.exists() and not args.overwrite:
            print(f"Reusing {map_path}")
            continue
        map_path.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            fit_template_map(executor.map(run_heads, runs), map_path)

    if args.num_shards > 1:
        total_tasks = len(tasks)
        tasks = sorted(tasks, key=lambda t: str(t[0]))[
            args.shard_idx :: args.num_shards
        ]
        print(
            f"🔀 Shard {args.shard_idx}/{args.num_shards}: "
            f"{len(tasks)} of {total_tasks} runs."
        )

    # --- FEATURE EXTRACTION ---
    if args.mode == "extract":
        print("\n" + "=" * 40)
        print("      FEATURE EXTRACTION")
        print("=" * 40)

        if not tasks:
            print("No tasks found to process.")
            return

        print(f"🚀 Found {len(tasks)} runs to process.")

        worker_fn = partial(
            process_run, processed_dir=args.processed_dir, input_freq=args.input_freq
        )

        if args.num_workers > 1:
            print(f"Using {args.num_workers} processes.")
            with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
                # list() forces the generator to execute
                list(
                    tqdm(
                        executor.map(worker_fn, tasks),
                        total=len(tasks),
                        desc="Processing runs",
                    )
                )
        else:
            print("Using sequential processing.")
            for task in tqdm(tasks, desc="Processing runs"):
                worker_fn(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of workers for parallel processing.",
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
        "--fault_ids",
        nargs="+",
        type=int,
        default=None,
        help="Optional bounded list of official AIOps-2020 fault IDs (100-169).",
    )
    parser.add_argument(
        "--gaia_source",
        type=Path,
        default="data/GAIA",
        help="Required GAIA-DataSet-main source directory for GAIA preprocessing.",
    )
    parser.add_argument(
        "--gaia_work_dir",
        type=Path,
        default="processed_data/tmp",
        help="Required work directory for reconstructed GAIA split archives.",
    )
    parser.add_argument(
        "--gaia_case_ids",
        nargs="+",
        default=None,
        help="Optional exact eligible GAIA event IDs to preprocess.",
    )
    parser.add_argument(
        "--rcabench_case_ids",
        nargs="+",
        default=None,
        help="Optional exact RCABench case directory names to preprocess.",
    )
    parser.add_argument(
        "--microcerl_all_apps",
        action="store_true",
        help="MicroCERL: write MICROCERL-<SYSTEM>-ALL, with the services of every namespace as candidates",
    )
    parser.add_argument(
        "--microcerl_case_ids",
        nargs="+",
        default=None,
        help="Optional MicroCERL case IDs (<service>_<fault>_<N>, e.g. carts-cloud_cpu_1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing dataset case artifacts.",
    )
    parser.add_argument(
        "--data_group",
        nargs="+",
        help="specify the group of datasets",
        type=str,
        default=["microcerl"],
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["extract"],
        help="Execution mode: 'extract' (log templates are fitted as part of it).",
        default="extract",
    )
    parser.add_argument(
        "--load_from_cache",
        action="store_true",
        help="Load preprocessed data from cache.",
        default=False,
    )
    parser.add_argument(
        "--input_freq",
        help="Input frequency for preprocessing",
        type=str,
        default="5s",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Split the run list for the selected data_group(s) into this many shards.",
    )
    parser.add_argument(
        "--shard_idx",
        type=int,
        default=0,
        help="0-indexed shard to process out of --num_shards.",
    )
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

    if not (0 <= args.shard_idx < args.num_shards):
        parser.error(
            f"--shard_idx must be in [0, {args.num_shards}) but got {args.shard_idx}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    main(args)
