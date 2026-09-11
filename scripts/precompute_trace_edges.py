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
    build_window_edge_summary,
    build_run_edge_table,
    edge_table_path,
    read_inject_time,
    window_edge_summary_path,
)


def collect_known_nodes(processed_dataset: Path) -> set[str]:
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
        nodes.update(node_info)
    if not nodes:
        raise ValueError(f"No nodes found under {processed_dataset}")
    return nodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datapath", type=Path, required=True)
    parser.add_argument("--processed_dir", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bucket_sec", type=int, nargs="+")
    mode.add_argument("--window_sec", type=int, nargs="+")
    parser.add_argument("--onset_offset_sec", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bucket_sec is not None:
        sizes = sorted(set(args.bucket_sec))
        mode = "bucket"
        if args.onset_offset_sec is not None:
            raise ValueError("--onset_offset_sec is valid only with --window_sec")
    else:
        sizes = sorted(set(args.window_sec))
        mode = "window"
        if args.onset_offset_sec is None:
            raise ValueError("--window_sec requires --onset_offset_sec")
    if any(size < 1 for size in sizes):
        raise ValueError(f"All {mode} sizes must be positive: {sizes}")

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
        build_all(args, raw_dataset, processed_dataset, sizes, mode)


def build_all(
    args: argparse.Namespace,
    raw_dataset: Path,
    processed_dataset: Path,
    sizes: list[int],
    mode: str,
) -> None:
    if mode not in {"bucket", "window"}:
        raise ValueError(f"mode must be bucket or window, got {mode!r}")
    nodes = collect_known_nodes(processed_dataset)
    trace_paths = sorted(raw_dataset.glob("*/*/traces.csv"))
    if not trace_paths:
        raise FileNotFoundError(f"No traces.csv files found under {raw_dataset}")

    total = len(trace_paths) * len(sizes)
    completed = 0
    print(
        f"Building {total} {mode} trace-edge tables for {args.dataset}: "
        f"{len(trace_paths)} runs x sizes {sizes}"
    )
    for trace_path in trace_paths:
        case_dir = trace_path.parent
        case = case_dir.parent.name
        run = case_dir.name
        inject_time = read_inject_time(case_dir)
        for size in sizes:
            if mode == "bucket":
                table = build_run_edge_table(trace_path, inject_time, size, nodes)
                output = edge_table_path(
                    args.cache_dir, args.dataset, case, run, size
                )
            else:
                table = build_window_edge_summary(
                    trace_csv=trace_path,
                    inject_time=inject_time,
                    onset_offset_sec=args.onset_offset_sec,
                    window_sec=size,
                    known_nodes=nodes,
                )
                output = window_edge_summary_path(
                    args.cache_dir,
                    args.dataset,
                    case,
                    run,
                    args.onset_offset_sec,
                    size,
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
