"""Table of scripts/service_adaptation.py results: mean ± std over (service, seed)
per experiment and condition, plus the recovery R = (P_local - P_frozen) / (P_original - P_frozen)."""
import argparse

import pandas as pd

METRICS = ["ad_f1", "ac1", "ac3", "avg5"]
ORDER = ["original", "frozen", "local", "full"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.results)
    df = df[df.experiment != "-"]

    for (dataset, method, experiment), g in df.groupby(["dataset", "method", "experiment"]):
        print(f"\n=== {dataset} | {method} | {experiment} | {g.service.nunique()} services x {g.seed.nunique()} seeds ===")
        rows = []
        for cond in [c for c in ORDER if c in set(g.condition)]:
            c = g[g.condition == cond]
            row = {"condition": cond}
            for m in METRICS:
                row[m] = f"{c[m].mean():.3f} ± {c[m].std(ddof=0):.3f}"
            row["models_retrained"] = int(c.models_retrained.iloc[0])
            row["param_frac"] = f"{c.param_frac_retrained.mean():.3f}"
            row["train_sec"] = f"{c.train_sec.mean():.1f}"
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

        # Recovery per (service, seed), then averaged; undefined when the shift did not hurt.
        wide = g.pivot_table(index=["service", "seed"], columns="condition", values=METRICS)
        for m in METRICS:
            lost = wide[(m, "original")] - wide[(m, "frozen")]
            rec = ((wide[(m, "local")] - wide[(m, "frozen")]) / lost)[lost > 0]
            print(f"  R({m}) local: {rec.mean():.2f} over {len(rec)}/{len(lost)} cases where the shift lowered {m}")


if __name__ == "__main__":
    main()
