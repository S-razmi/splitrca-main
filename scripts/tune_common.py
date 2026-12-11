"""Shared by scripts/tune_model.py, tune_detection.py and tune_protocol.py.

Every stage has a list of candidates. One call with --index i scores candidate i on the three inner folds of the
tuning slice, one process per fold, and writes <tuning_dir>/<stage>/candidate_<i>.json. A call with --select reads
all candidate files of the stage and writes the chosen values to <tuning_dir>/<stage>/best_params.json.
slurm/launch_tuning.sh runs the --index calls as array tasks and the --select calls after them.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from model.setup import prepare_datasets, setup_devices  # noqa: E402
from preprocess.misc import CV_NUM_PARTITIONS  # noqa: E402
from utils.utils import discover_dataset_dir  # noqa: E402

# Results of RCAClient.evaluate() kept for every candidate of the detection and protocol stages.
METRICS = ["fa_rate", "det_rate", "avg_delay_steps", "ad_f1_score", "rca_avg5", "trig_avg5"]


# --- Settings ---------------------------------------------------------------------


def parse_args(own_flags):
    """(settings, own): the settings of --config with CLI overrides, read by main.py's own parser, and the flags
    of the tuning scripts (--tuning_dir, --index, --select, plus own_flags {flag: argparse keyword arguments})."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--tuning_dir", type=Path, required=True, help="folder of this tuning run, shared by all stages")
    own.add_argument("--index", type=int, default=None, help="score this candidate")
    own.add_argument("--select", action="store_true", help="choose among the scored candidates")
    for flag, kwargs in own_flags.items():
        own.add_argument(flag, **kwargs)
    own_args, rest = own.parse_known_args()
    if own_args.select == (own_args.index is not None):
        raise ValueError("give either --index (score one candidate) or --select (choose among them)")
    sys.argv = [sys.argv[0]] + rest
    args = main.parse_args()
    if args.enable_fl or args.num_rounds != 1:
        raise ValueError("the tuning scripts train as the final method: enable_fl false and num_rounds 1")
    args.data_part = "tuning"  # only the tuning slice
    args.save_pickles = False  # evaluate() is called without a save_dir
    return args, own_args


def apply_best(args, tuning_dir, stage):
    """Overwrite settings with the values an earlier stage chose (<tuning_dir>/<stage>/best_params.json)."""
    path = tuning_dir / stage / "best_params.json"
    for key, value in json.loads(path.read_text()).items():
        if not hasattr(args, key):
            raise ValueError(f"{path}: {key!r} is not a config setting")
        setattr(args, key, value)
        print(f"  {key} = {value}  (chosen by the {stage} stage)")


# --- One inner fold of the tuning slice (run in a worker process) -------------------


def build_client(args, dataset_dir, fold):
    """The client of one inner fold: data loaded and split as main.py does on a fold, forecasters untrained.
    Its val loader holds the calibration runs, its test loader the runs to score."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    data = prepare_datasets(dataset_dir, args, seed=args.seed, cv_fold=fold, exclude_features=args.exclude_features)
    clients, _, _ = setup_devices(data, args)
    if len(clients) != 1:
        raise RuntimeError(f"expected one client for {dataset_dir.name}, got {len(clients)}")
    return clients[0]


def weights_path(tuning_dir, dataset_dir, fold):
    return tuning_dir / "weights" / f"{dataset_dir.name}_fold{fold}.pt"


def forecast_loss(args, dataset_dir, fold, eval_from_step):
    """Train the forecasters of one inner fold; return their loss on the fault-free steps of its validation runs."""
    client = build_client(args, dataset_dir, fold)
    client.train(args.local_epoch)
    return {"val_rec_loss": client.reconstruction_loss(loader_name="val", eval_from_step=eval_from_step)["val_rec_loss"]}


def train_and_save(args, dataset_dir, fold, tuning_dir):
    """Train the forecasters of one inner fold and save them, so every later candidate is scored on the same models."""
    client = build_client(args, dataset_dir, fold)
    client.train(args.local_epoch)
    path = weights_path(tuning_dir, dataset_dir, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(client.get_public_weights(), path)
    return {"weights": str(path)}


def evaluate_saved(args, dataset_dir, fold, tuning_dir):
    """Detection and ranking results of one inner fold's test runs, with the saved forecasters and the settings in args."""
    client = build_client(args, dataset_dir, fold)
    weights = torch.load(weights_path(tuning_dir, dataset_dir, fold), map_location=args.device)
    if set(weights) != set(client.node_models):
        raise ValueError(f"the saved forecasters of {dataset_dir.name} fold {fold} do not match the nodes of the fold")
    client.set_public_weights(weights)
    result = client.evaluate(loader_name="test")
    return {m: float(result[m]) for m in METRICS}


def limit_threads(threads):
    torch.set_num_threads(threads)


def on_folds(worker, args, *extra):
    """Run worker(args, dataset_dir, fold, *extra) for every dataset and inner fold, one process per fold.
    Returns one row per fold: {dataset, fold, **result of the worker}."""
    dirs = discover_dataset_dir(data_group=args.data_group, preprocessed_data_dir=Path(args.processed_dir))
    if not dirs:
        raise ValueError(f"no dataset found for {args.data_group} in {args.processed_dir}")
    jobs = [(d, fold) for d in dirs for fold in range(CV_NUM_PARTITIONS)]
    threads = max(1, len(os.sched_getaffinity(0)) // len(jobs))  # the CPUs SLURM gave this task, shared out
    # spawn: a forked process cannot use CUDA
    with multiprocessing.get_context("spawn").Pool(len(jobs), initializer=limit_threads, initargs=(threads,)) as pool:
        results = pool.starmap(worker, [(args, d, fold, *extra) for d, fold in jobs])
    return [{"dataset": d.name, "fold": fold, **result} for (d, fold), result in zip(jobs, results)]


# --- Candidate files ----------------------------------------------------------------


def write_candidate(stage_dir, index, settings, fold_rows):
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / f"candidate_{index}.json"
    path.write_text(json.dumps({"index": index, "settings": settings, "folds": fold_rows}, indent=1))
    print(f"candidate {index}: {settings}\n{pd.DataFrame(fold_rows).to_string(index=False)}\nwritten to {path}")


def read_candidates(stage_dir, candidates):
    """One row per candidate: index, its settings and the mean of every result over the inner folds. Stops when a
    candidate file is missing or was written for other settings."""
    missing = [i for i in range(len(candidates)) if not (stage_dir / f"candidate_{i}.json").is_file()]
    if missing:
        raise FileNotFoundError(f"{stage_dir}: no result for candidate(s) {missing}")
    rows = []
    for i, settings in enumerate(candidates):
        saved = json.loads((stage_dir / f"candidate_{i}.json").read_text())
        if saved["settings"] != settings:
            raise ValueError(f"{stage_dir}/candidate_{i}.json was written for {saved['settings']}, expected {settings}")
        means = pd.DataFrame(saved["folds"]).drop(columns=["dataset", "fold"]).mean().to_dict()
        rows.append({"index": i, **settings, **means})
    return pd.DataFrame(rows)


def write_best(stage_dir, table, best):
    """Save the table of all candidates and the chosen values (config keys of main.py)."""
    table.to_csv(stage_dir / "candidates.csv", index=False)
    (stage_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    print(table.round(4).to_string(index=False))
    print(f"\nChosen: {best}\nwritten to {stage_dir / 'best_params.json'}")
