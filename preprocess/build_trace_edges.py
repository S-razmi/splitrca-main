"""Build the per-run link tables from the raw traces, for every dataset.

  --table joined  trace_edges.parquet: caller from the parent span, callee from the child span (a join over all hosts)
  --table local   trace_edges_local.parquet: caller-only table of preprocess/local_edges.py (method spec 11.0)
Both carry an err column taken from the caller's span. Evaluation reads these files and never parses raw traces.
Each file is written to a .tmp and renamed, so a crashed build leaves no partial table.

    python preprocess/build_trace_edges.py --datasets RE2-OB RE2-TT --workers 3
    python preprocess/build_trace_edges.py --datasets RE2-OB RE2-TT --check
    python preprocess/build_trace_edges.py --datasets RCABENCH --overwrite --keep_old trace_edges_before_m3.parquet
    python preprocess/build_trace_edges.py --datasets RCABENCH RE2-OB --table local --workers 6
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess import local_edges, microcerl, rcabench  # noqa: E402
from preprocess.trace_edges import extract_call_edges, read_inject_time  # noqa: E402
from scripts.fault_signal_check import jobs_for  # noqa: E402

FILES = {"joined": "trace_edges.parquet", "local": "trace_edges_local.parquet"}


def microcerl_window(seq, case):
    """(first step from injection, number of steps) of a MicroCERL case's sequence (its edges are clipped to it)."""
    with h5py.File(seq, "r") as f:
        ts = f["timestamp"][:]
    return int(round((ts[0] - case.inject_time) / microcerl.STEP_SECONDS)), len(ts)


def build_one(job):
    dataset, seq, raw, table, keep_old = job
    with h5py.File(seq, "r") as f:
        node_info = json.loads(f.attrs["node_info"])
    known = {n for n, v in node_info.items() if v[1] == 1}  # the service-node filter of utils/dataset.py
    if dataset.startswith("RE2"):
        if table == "joined":
            edges = extract_call_edges(raw / "traces.csv", read_inject_time(raw), known)
        else:
            edges = local_edges.re2_local(raw / "traces.csv", read_inject_time(raw), known, local_edges.NAMING[dataset])
    elif dataset == "RCABENCH":
        case = rcabench.load_case(raw)
        edges = rcabench.call_edges(rcabench._trace_frame(case)[0], case) if table == "joined" \
            else local_edges.rcabench_local(case, known)
    else:
        case, nodes = raw
        start, steps = microcerl_window(seq, case)
        if table == "joined":
            edges = microcerl.clip_edges(microcerl.load_spans(case, nodes)[1], case.case_id, start, steps)
        else:
            edges = local_edges.microcerl_local(case, nodes, start, steps)
    if edges.empty:
        raise ValueError(f"{seq.parent}: no call edges between known nodes")
    out = seq.parent / FILES[table]
    tmp = out.with_suffix(".parquet.tmp")
    edges.to_parquet(tmp, index=False)
    if keep_old and out.is_file() and not (seq.parent / keep_old).is_file():  # the first rebuild keeps the original
        out.replace(seq.parent / keep_old)
    tmp.replace(out)
    return f"{seq.parent}: {len(edges)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--table", default="joined", choices=list(FILES))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true", help="only verify every run has the table")
    ap.add_argument("--keep_old", default=None, help="file name the existing table is renamed to before it is replaced")
    ap.add_argument("--max_runs", type=int, default=None, help="runs per dataset (smoke test)")
    ap.add_argument("--out_name", default=None, help="write to this file name instead (smoke test)")
    a = ap.parse_args()
    if a.out_name:
        FILES[a.table] = a.out_name
    jobs, missing = [], []
    for ds in a.datasets:
        for dataset, seq, raw in jobs_for(ds, a.max_runs):
            done = (seq.parent / FILES[a.table]).is_file()
            if not done:
                missing.append(seq.parent)
            if a.overwrite or not done:
                jobs.append((dataset, seq, raw, a.table, a.keep_old))
    if a.check:
        if missing:
            raise SystemExit(f"{len(missing)} runs have no {FILES[a.table]} (first: {missing[0]}); run: python "
                             f"preprocess/build_trace_edges.py --datasets {' '.join(a.datasets)} --table {a.table}")
        print(f"{FILES[a.table]} complete for {a.datasets}")
        return
    print(f"building {len(jobs)} {FILES[a.table]} files with {a.workers} worker(s)", flush=True)
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(build_one, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
