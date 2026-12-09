"""Per-pod features of the pod's own outgoing calls, one file call_features.h5 per run (read with call_features: true).

From the caller-side link table (trace_edges_local.parquet: one row per outgoing call) and the run's sequence.h5, per
pod and step:
  trace-out-count  number of outgoing calls
  trace-out-lat    mean latency of the outgoing calls; a step without calls keeps the last value
  trace-out-err    failed share of the outgoing calls with an error record, 0 without any
  trace-out-share  (outgoing calls + 1) / (trace-reqcount + 1): outgoing calls relative to all spans of the pod
The first three are smoothed over time like the other trace features (preprocess/traces.py smooth_over_time). A pod
without outgoing calls in the run has no such features (mask False, values 0).

    python -m preprocess.call_features processed_data/RCABENCH/RCABENCH --workers 8
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from preprocess.traces import smooth_over_time

NAMES = ["trace-out-count", "trace-out-lat", "trace-out-err", "trace-out-share"]
TABLE, OUT = "trace_edges_local.parquet", "call_features.h5"


def call_features(run_dir):
    """Writes call_features.h5 of one run; returns the number of pods with outgoing calls."""
    run_dir = Path(run_dir)
    with h5py.File(run_dir / "sequence.h5", "r") as f:
        label, timestamp = f["label"][:], f["timestamp"][:]
        node_info, names = json.loads(f.attrs["node_info"]), json.loads(f.attrs["feature_names"])
        reqcount = f["x"][:, :, names.index("trace-reqcount")]  # [T, N] all spans of the pod, smoothed
    T, t_fault = len(label), int(np.nonzero(label == 1)[0][0])
    step_sec = float(np.median(np.diff(timestamp)))
    calls = pd.read_parquet(run_dir / TABLE, columns=["t", "caller", "lat", "err"])
    calls["step"] = np.floor(calls["t"] / step_sec).astype(int) + t_fault  # the table's t is seconds from the fault
    calls = calls[(calls["step"] >= 0) & (calls["step"] < T)]
    x = np.zeros((T, len(node_info), len(NAMES)), dtype=np.float32)
    mask = np.zeros((len(node_info), len(NAMES)), dtype=bool)
    for pod, g in calls.groupby("caller"):
        if pod not in node_info:
            raise ValueError(f"{run_dir}: caller {pod!r} is not a node of the run")
        i = node_info[pod][0]
        per = g.groupby("step").agg(n=("lat", "size"), lat=("lat", "mean"), err=("err", "mean")).reindex(range(T))
        per = pd.DataFrame({"n": per["n"].fillna(0.0), "lat": per["lat"].ffill().bfill(), "err": per["err"].fillna(0.0)})
        per = smooth_over_time(per)
        x[:, i, 0], x[:, i, 1], x[:, i, 2] = per["n"], per["lat"], per["err"]
        x[:, i, 3] = (per["n"].to_numpy() + 1.0) / (reqcount[:, i] + 1.0)
        mask[i] = True
    with h5py.File(run_dir / OUT, "w") as f:
        f.create_dataset("x", data=x, compression="gzip", compression_opts=4, shuffle=True)
        f.create_dataset("node_feature_mask", data=mask)
        f.attrs["feature_names"] = json.dumps(NAMES)
    return int(mask[:, 0].sum())


def load_call_features(run_dir):
    """(x [T, N, 4], mask [N, 4], names) of one run, written by call_features()."""
    path = Path(run_dir) / OUT
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m preprocess.call_features <dataset folder> first")
    with h5py.File(path, "r") as f:
        return f["x"][:], f["node_feature_mask"][:], json.loads(f.attrs["feature_names"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", help="folder with <fault type>/<run>/sequence.h5")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    runs = sorted(p.parent for p in Path(a.dataset_dir).glob("*/*/sequence.h5"))
    with Pool(a.workers) as pool:
        pods = pool.map(call_features, runs, chunksize=8)
    print(f"{a.dataset_dir}: {len(runs)} runs written, pods with outgoing calls per run: mean {np.mean(pods):.1f}, "
          f"min {min(pods)}, max {max(pods)}; runs without any: {sum(p == 0 for p in pods)}")
