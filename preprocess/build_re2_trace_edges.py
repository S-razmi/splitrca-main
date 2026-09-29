"""Precompute trace_edges.parquet for every RE2 run (the trace-PageRank edge cache).

Evaluation reads <processed_dir>/RE2/<dataset>/<case>/<run>/trace_edges.parquet
and never parses the raw traces.csv, so this must run once before experiments.
Each file is written to a .tmp and renamed, so a crashed build leaves no partial cache.

Usage:
    python preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --workers 8
    python preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.trace_edges import extract_call_edges, read_inject_time  # noqa: E402


def run_dirs(processed_dir: Path, dataset: str) -> list[Path]:
    root = processed_dir / "RE2" / dataset
    dirs = sorted(p.parent for p in root.glob("*/*/sequence.h5"))
    if not dirs:
        raise FileNotFoundError(f"no RE2 runs (*/*/sequence.h5) under {root}")
    return dirs


def build_one(job):
    run_dir, raw_dir = job
    with h5py.File(run_dir / "sequence.h5", "r") as f:
        node_info = json.loads(f.attrs["node_info"])
    # The same service-node filter as utils/dataset.py uses for the model.
    known_nodes = {n for n, v in node_info.items() if v[1] == 1}
    edges = extract_call_edges(raw_dir / "traces.csv", read_inject_time(raw_dir), known_nodes)
    if edges.empty:
        raise ValueError(f"{raw_dir}: no call edges between known nodes")
    tmp = run_dir / "trace_edges.parquet.tmp"
    edges.to_parquet(tmp, index=False)
    tmp.replace(run_dir / "trace_edges.parquet")
    return f"{run_dir}: {len(edges)} edges"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--processed_dir", default="processed_data")
    ap.add_argument("--datapath", default="data")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true", help="only verify the cache is complete")
    a = ap.parse_args()

    jobs, missing = [], []
    for ds in a.datasets:
        for run_dir in run_dirs(Path(a.processed_dir), ds):
            done = (run_dir / "trace_edges.parquet").is_file()
            if not done:
                missing.append(run_dir)
            if a.overwrite or not done:
                jobs.append((run_dir, Path(a.datapath) / ds / run_dir.parent.name / run_dir.name))
    if a.check:
        if missing:
            raise SystemExit(
                f"{len(missing)} RE2 runs have no trace_edges.parquet (first: {missing[0]}); "
                f"run: python preprocess/build_re2_trace_edges.py --datasets {' '.join(a.datasets)}"
            )
        print(f"trace edge cache complete for {a.datasets}")
        return
    print(f"building {len(jobs)} trace edge files with {a.workers} worker(s)", flush=True)
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(build_one, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
