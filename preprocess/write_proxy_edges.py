"""Write proxy_edges.parquet into every processed MicroCERL run folder (preprocess.microcerl.proxy_edges): the link
latency table of the proxy, p50 per link and 5 s. Proxy links whose names map to no node of the run are listed.

    python preprocess/write_proxy_edges.py --datasets MICROCERL-HIPSTER-ALL MICROCERL-SOCKSHOP-ALL --workers 8
"""

import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.microcerl import proxy_edges  # noqa: E402
from scripts.fault_signal_check import DATASETS, jobs_for  # noqa: E402


def write_one(job):
    """(rows written, unmatched proxy columns) of one run."""
    dataset, seq, (case, _) = job
    with h5py.File(seq, "r") as f:
        nodes = set(json.loads(f.attrs["node_info"]))
    table, unmatched = proxy_edges(case, nodes, all_apps=dataset.endswith("-ALL"))
    table.to_parquet(seq.parent / "proxy_edges.parquet", index=False)
    return len(table), unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, choices=[d for d in DATASETS if d.startswith("MICROCERL")])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    for ds in a.datasets:
        jobs = jobs_for(ds, None)
        with Pool(a.workers) as pool:
            out = pool.map(write_one, jobs, chunksize=4)
        unmatched = Counter(c for _, u in out for c in u)
        print(f"{ds}: {len(jobs)} runs, {sum(n for n, _ in out)} rows; proxy links without two nodes "
              f"({len(unmatched)} names, runs where each appears): {dict(unmatched.most_common())}")


if __name__ == "__main__":
    main()
