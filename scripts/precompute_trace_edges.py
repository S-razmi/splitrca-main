#!/usr/bin/env python3
"""Build all trace-edge caches sequentially before parallel experiments run."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import h5py

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocess.trace_edges import (
    build_run_edge_table,
    edge_table_path,
    read_inject_time,
)


def collect_service_nodes(processed_dataset: Path) -> set[str]:
    sequence_paths = sorted(processed_dataset.glob("*/*/sequence.h5"))
    if not sequence_paths:
        raise FileNotFoundError(
            f"No sequence.h5 files found under {processed_dataset}"
        )
    nodes: set[str] = set()
    for sequence_path in sequence_paths:
        with h5py.File(sequence_path, "r") as handle:
            if "node_info" not in handle.attrs:
                raise ValueError(f"{sequence_path}: missing node_info attribute")
            node_info = json.loads(handle.attrs["node_info"])
        nodes.update(name for name, info in node_info.items() if info[1] == 1)
    if not nodes:
        raise ValueError(f"No service nodes found under {processed_dataset}")
    return nodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datapath", type=Path, required=True)
    parser.add_argument("--processed_dir", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--bucket_sec", type=int, nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bucket_sizes = sorted(set(args.bucket_sec))
    if any(size < 1 for size in bucket_sizes):
        raise ValueError(f"All bucket sizes must be positive: {bucket_sizes}")

    raw_dataset = args.datapath / args.dataset
    if not raw_dataset.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dataset}")
    processed_candidates = sorted(
        path
        for path in args.processed_dir.glob(f"*/{args.dataset}")
        if path.is_dir()
    )
    if len(processed_candidates) != 1:
        raise ValueError(
            f"Expected exactly one processed directory named {args.dataset!r} "
            f"under {args.processed_dir}, found {processed_candidates}"
        )
    processed_dataset = processed_candidates[0]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.cache_dir / ".precompute.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        build_all(args, raw_dataset, processed_dataset, bucket_sizes)


def build_all(
    args: argparse.Namespace,
    raw_dataset: Path,
    processed_dataset: Path,
    bucket_sizes: list[int],
) -> None:
    nodes = collect_service_nodes(processed_dataset)
    trace_paths = sorted(raw_dataset.glob("*/*/traces.csv"))
    if not trace_paths:
        raise FileNotFoundError(f"No traces.csv files found under {raw_dataset}")

    total = len(trace_paths) * len(bucket_sizes)
    completed = 0
    print(
        f"Building {total} trace-edge tables for {args.dataset}: "
        f"{len(trace_paths)} runs x buckets {bucket_sizes}"
    )
    for trace_path in trace_paths:
        case_dir = trace_path.parent
        case = case_dir.parent.name
        run = case_dir.name
        inject_time = read_inject_time(case_dir)
        for bucket_sec in bucket_sizes:
            table = build_run_edge_table(
                trace_path, inject_time, bucket_sec, nodes
            )
            output = edge_table_path(
                args.cache_dir, args.dataset, case, run, bucket_sec
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(f".{output.name}.precompute.tmp")
            if temporary.exists():
                raise FileExistsError(
                    f"Stale temporary cache file exists: {temporary}"
                )
            try:
                table.to_csv(temporary, index=False)
                temporary.replace(output)
            finally:
                if temporary.exists():
                    temporary.unlink()
            completed += 1
            print(f"[{completed}/{total}] {output}")

    print(f"Successfully built all {completed} trace-edge tables")


if __name__ == "__main__":
    main()
