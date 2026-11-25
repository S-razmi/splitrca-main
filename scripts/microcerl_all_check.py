"""Check MICROCERL-<SYSTEM>-ALL against the existing one-application datasets, case by case.

For the faulty namespace: same timestamps and labels, same features and masks for every one of its services (model
features, i.e. all but the run's exclude_features, and all features), and the same calls between its services. Also per
case: nodes, nodes with features, calls between namespaces, namespaces without metrics.

    python scripts/microcerl_all_check.py --workers 6
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path("processed_data/MICROCERL")
NAMESPACE = {"MICROCERL-BOOKINFO": "bookinfo", "MICROCERL-HIPSTER": "hipster", "MICROCERL-SOCKSHOP": "cloud-sock-shop"}
EXCLUDED = set(yaml.safe_load(open("configs/microcerl-all.yaml"))["exclude_features"])


def check(job):
    dataset, rel = job
    ns = NAMESPACE[dataset]
    old_d, new_d = ROOT / dataset / rel, ROOT / f"{dataset}-ALL" / rel
    with h5py.File(old_d / "sequence.h5") as fo, h5py.File(new_d / "sequence.h5") as fn:
        io, inn = json.loads(fo.attrs["node_info"]), json.loads(fn.attrs["node_info"])
        feat = json.loads(fo.attrs["feature_names"])
        xo, xn, mo, mn = fo["x"][:], fn["x"][:], fo["node_feature_mask"][:], fn["node_feature_mask"][:]
        mo, mn = (mo if mo.ndim == 2 else mo[0]), (mn if mn.ndim == 2 else mn[0])
        same_axis = np.array_equal(fo["timestamp"][:], fn["timestamp"][:]) and np.array_equal(fo["label"][:], fn["label"][:])
        root_old, root_new = str(fo.attrs.get("root_cause", "")), str(fn.attrs.get("root_cause", ""))
    model_f = [f for f, name in enumerate(feat) if name not in EXCLUDED]
    diff_model, diff_any, diff_names = 0, 0, set()
    for n, (i, _) in io.items():
        j = inn[f"{ns}/{n}"][0]
        bad = [f for f in range(len(feat)) if not np.allclose(xo[:, i, f], xn[:, j, f], equal_nan=True) or mo[i, f] != mn[j, f]]
        diff_any += bool(bad)
        diff_model += bool(set(bad) & set(model_f))
        diff_names |= {feat[f] for f in bad}
    eo, en = pd.read_parquet(old_d / "trace_edges.parquet"), pd.read_parquet(new_d / "trace_edges.parquet")
    p = ns + "/"
    inside = en[en.caller.str.startswith(p) & en.callee.str.startswith(p)].assign(
        caller=lambda d: d.caller.str[len(p):], callee=lambda d: d.callee.str[len(p):])
    cols = ["t", "caller", "callee", "kind", "lat"]
    srt = lambda d: d[cols].sort_values(cols, ignore_index=True)
    info = json.loads((new_d / "all_apps_info.json").read_text())
    return dict(dataset=dataset, case=str(rel), same_window_labels=same_axis, root_old=root_old, root_new=root_new,
                nodes=len(inn), nodes_with_features=info["nodes_with_features"],
                faulty_ns_services=len(io), services_diff_model_features=diff_model, services_diff_any_feature=diff_any,
                differing_features=";".join(sorted(diff_names)), links_inside_identical=srt(inside).equals(srt(eo)),
                calls_inside=len(eo), calls_all=len(en), calls_cross_namespace=info["cross_namespace_calls"],
                absent_namespaces=";".join(info["absent_namespaces"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    jobs = [(ds, p.parent.relative_to(ROOT / ds)) for ds in NAMESPACE for p in sorted((ROOT / ds).glob("*/*/sequence.h5"))]
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(check, jobs, chunksize=4))
    out = Path("outputs/microcerl_all_check")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_case.csv", index=False)
    g = df.groupby("dataset")
    t = pd.DataFrame({
        "cases": g.size(), "same window and labels": g.same_window_labels.mean(),
        "nodes": g.nodes.max(), "nodes with features (mean per case)": g.nodes_with_features.mean(),
        "cases with a service whose model features differ": g.services_diff_model_features.apply(lambda s: (s > 0).sum()),
        "cases with a service whose any feature differs": g.services_diff_any_feature.apply(lambda s: (s > 0).sum()),
        "cases with identical links inside the namespace": g.links_inside_identical.sum(),
        "calls between namespaces (mean per case)": g.calls_cross_namespace.mean(),
        "cases with a namespace without metrics": g.absent_namespaces.apply(lambda s: (s.fillna("") != "").sum()),
    }).reset_index()
    names = sorted({n for s in df.differing_features.fillna("") for n in s.split(";") if n})
    text = "\n".join(["# MICROCERL-ALL against the one-application datasets", "", t.to_markdown(index=False, floatfmt=".3f"), "",
                      f"Features that differ in some case (all of them): {names}.",
                      f"Model features excluded by the run config: {sorted(EXCLUDED)}.",
                      f"Namespaces without metrics in some case: {df.absent_namespaces.fillna('').replace('', np.nan).dropna().value_counts().to_dict()}."])
    (out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
