"""Write placement.json into every processed run folder: {pod: [host, flag]} by the rules of preprocess/placement.py.

A run already placed by scripts/agent_protocol_study.py (outputs/agent_protocol/placement_cache, same code and pods) is
copied from that cache; the others are computed from the raw data.

    python preprocess/write_placement.py --datasets RE2-OB RE2-TT RCABENCH MICROCERL-HIPSTER-ALL --workers 8
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.placement import placement  # noqa: E402
from scripts.fault_signal_check import DATASETS, jobs_for  # noqa: E402

CACHE = Path("outputs/agent_protocol/placement_cache")


def write_one(job):
    """Placement of one run, written next to its sequence.h5. Returns 'cache' or 'computed'."""
    dataset, seq, raw = job
    with h5py.File(seq, "r") as f:
        pods = list(json.loads(f.attrs["node_info"]))
    cached = CACHE / dataset / (str(seq.parent).replace("/", "__") + ".json")
    source = "computed"
    if cached.is_file():
        pl = json.loads(cached.read_text())
        if set(pods) <= set(pl):
            source = "cache"
    if source == "computed":
        group = "RE2" if dataset.startswith("RE2") else ("RCABENCH" if dataset == "RCABENCH" else "MICROCERL")
        pl = placement(group, raw, pods, all_apps=dataset.endswith("-ALL"))
    (seq.parent / "placement.json").write_text(json.dumps({p: list(pl[p]) for p in pods}))
    return source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(DATASETS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    for ds in a.datasets:
        jobs = jobs_for(ds, None)
        with Pool(a.workers) as pool:
            sources = pool.map(write_one, jobs, chunksize=4)
        print(f"{ds}: {len(jobs)} runs, {sources.count('cache')} from the cache, {sources.count('computed')} computed")


if __name__ == "__main__":
    main()
