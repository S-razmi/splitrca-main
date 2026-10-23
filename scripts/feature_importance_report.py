"""Summarize scripts/feature_importance.py: metrics per variant and the importance of each feature
(metric with all features minus metric without it; > 0 means the feature helps), with a paired
bootstrap 95% CI over runs, for one per_run_<dataset><tag>.csv set.

Usage: python scripts/feature_importance_report.py --tag _val_fold0
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("outputs/feature_importance")
BASE = "all features"
B = 1000
# Headline metrics with a bootstrap CI: (column name, function of the per-run table).
def mcc(d):
    tp, fp, fn, tn = (getattr(d, c).sum(axis=-1) for c in ("tp", "fp", "fn", "tn"))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1.0), 0.0)


METRICS = {
    "AD MCC": mcc,
    "AD F1": lambda d: 2 * d.tp.sum(axis=-1) / (2 * d.tp.sum(axis=-1) + d.fp.sum(axis=-1) + d.fn.sum(axis=-1)),
    "RCA Avg@5": lambda d: d.avg5.mean(axis=-1),
    "E2E Avg@5": lambda d: d.e2e.mean(axis=-1),
}


class Runs:
    """Per-run arrays of one variant, aligned on the base variant's run order."""

    def __init__(self, part, idx=None):
        self.tp, self.fp, self.fn, self.tn = (part[c].to_numpy(float) for c in ("tp", "fp", "fn", "tn"))
        self.avg5 = part[[f"ac{k}" for k in range(1, 6)]].mean(axis=1).to_numpy()
        self.e2e = part[[f"trig_ac{k}" for k in range(1, 6)]].mean(axis=1).fillna(0.0).to_numpy()
        if idx is not None:
            for c in ("tp", "fp", "fn", "tn", "avg5", "e2e"):
                setattr(self, c, getattr(self, c)[idx])


def summary_row(part):
    det = part[part.detected]
    trig = det[[f"trig_ac{k}" for k in range(1, 6)]].mean(axis=1)
    r = Runs(part)
    return {
        "n": len(part), "AD MCC": float(mcc(r)), "AD F1": METRICS["AD F1"](r), "Det": part.detected.mean(),
        "Delay (s)": det.delay_s.mean(), "FA rate": part.fa_rate.mean(), "FA runs": part.fa_run.mean(),
        "AC@1": part.ac1.mean(), "AC@3": part.ac3.mean(), "RCA Avg@5": METRICS["RCA Avg@5"](r),
        "Trig Avg@5": trig.mean(), "E2E Avg@5": METRICS["E2E Avg@5"](r),
    }


def importance(df, rng):
    """Importance (base - variant) with paired bootstrap CIs, per dataset, split and variant."""
    rows = []
    for (ds, split), part in df.groupby(["dataset", "split"]):
        key = ["fold", "id"]
        base = part[part.variant == BASE].sort_values(key).reset_index(drop=True)
        idx = rng.integers(0, len(base), size=(B, len(base)))
        b_runs, b_boot = Runs(base), Runs(base, idx)
        for v, vp in part.groupby("variant"):
            if v == BASE:
                continue
            vp = vp.sort_values(key).reset_index(drop=True)
            if not (vp[key].values == base[key].values).all():
                raise ValueError(f"{ds}/{split}/{v}: runs differ from the base variant")
            v_runs, v_boot = Runs(vp), Runs(vp, idx)
            row = {"dataset": ds, "split": split, "variant": v, "n": len(base)}
            for m, fn in METRICS.items():
                delta = fn(b_boot) - fn(v_boot)
                row[m] = fn(b_runs) - fn(v_runs)
                row[f"{m} lo"], row[f"{m} hi"] = np.nanpercentile(delta, [2.5, 97.5])
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(row, m):
    if row[f"{m} lo"] > 0:
        return "helps"
    if row[f"{m} hi"] < 0:
        return "hurts"
    return "-"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="per_run file suffix, e.g. _val_fold0")
    cli = p.parse_args()
    files = sorted(OUT_DIR.glob(f"per_run_*{cli.tag}.csv"))
    if not files:
        raise FileNotFoundError(f"no per_run_*{cli.tag}.csv under {OUT_DIR}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    summ = pd.DataFrame([{"dataset": ds, "split": sp, "variant": v, **summary_row(part)}
                         for (ds, sp, v), part in df.groupby(["dataset", "split", "variant"])])
    imp = importance(df, np.random.default_rng(0))
    for m in METRICS:
        imp[f"{m} verdict"] = imp.apply(verdict, axis=1, m=m)
    summ.to_csv(OUT_DIR / f"summary{cli.tag}.csv", index=False)
    imp.to_csv(OUT_DIR / f"importance{cli.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[summ.variant.isin([BASE, "-[trace]", "-[metric]", "-[log]"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
