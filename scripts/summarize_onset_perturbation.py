"""Report of the onset-perturbation experiment (scripts/perturbation_run.py), in the format
of the baselines' perturbation_report.txt.

Per (dataset, method, offset, seed) the metrics pool all test cases of the 3 CV folds;
the table shows their mean and sample std over the five seeds. The +/-90-second
offsets are excluded from all generated summaries.
    python scripts/summarize_onset_perturbation.py [--root outputs/onset_perturbation]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_NAMES = {"splitrca": "SplitRCA", "centralized": "Centralized"}
DATASET_ORDER = ["RE2-OB", "RE2-TT", "RCABENCH"]
KEY = ["dataset", "method", "seed", "fold", "fault_type", "root_cause", "run"]
EXCLUDED_OFFSETS = {-90, 90}
EXPECTED_SEEDS = 5
ROS_OFFSETS = {-60, -30, -15, -5, 5, 15, 30, 60}
SUMMARY_METRICS = ["AC@1", "AC@3", "AC@5", "Avg@5", "dAvg@5", "RankChanged", "MeanRank"]


def load(root: Path) -> pd.DataFrame:
    paths = sorted(root.glob("*/*/*/per_case.csv"))
    if not paths:
        raise FileNotFoundError(f"no per_case.csv under {root}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    dup = df.duplicated(KEY + ["shift_sec"])
    if dup.any():
        raise ValueError(f"{dup.sum()} duplicate case rows: a (seed, fold) was run twice; remove the stale run dir")
    return df


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """Metrics per (dataset, method, seed, offset), pooled over folds and fault types."""
    base = df[df.shift_sec == 0].set_index(KEY)["rank"]
    rows = []
    for (dataset, method, seed, s), part in df.groupby(["dataset", "method", "seed", "shift_sec"]):
        b = base.reindex(part.set_index(KEY).index).to_numpy()
        r = part["rank"].to_numpy()
        changed = ~((r == b) | (np.isnan(r) & np.isnan(b)))
        rows.append({
            "dataset": dataset, "method": method, "seed": seed, "offset": s,
            "cases": len(part), "folds": part.fold.nunique(),
            "AC@1": part.ac1.mean(), "AC@3": part.ac3.mean(), "AC@5": part.ac5.mean(),
            "Avg@5": part.avg5.mean(), "RankChanged": changed.mean(),
            "MeanRank": part["rank"].mean(), "Failed": int(part["rank"].isna().sum()),
        })
    out = pd.DataFrame(rows)
    zero = out[out.offset == 0].set_index(["dataset", "method", "seed"])["Avg@5"]
    out["dAvg@5"] = out["Avg@5"] - zero.reindex(out.set_index(["dataset", "method", "seed"]).index).to_numpy()
    return out


def seed_mean(ps: pd.DataFrame) -> pd.DataFrame:
    g = ps.groupby(["dataset", "method", "offset"])
    seed_counts = g["seed"].nunique()
    incomplete = seed_counts[seed_counts != EXPECTED_SEEDS]
    if not incomplete.empty:
        raise ValueError(
            f"expected {EXPECTED_SEEDS} seeds for every dataset/method/offset, found:\n"
            f"{incomplete.to_string()}"
        )

    out = g[SUMMARY_METRICS].mean()
    std = g[SUMMARY_METRICS].std(ddof=1).rename(columns=lambda column: f"{column}sd")
    out = out.join(std)
    out["Cases"] = g["cases"].mean()  # cases per seed (all folds)
    out["Failed"] = g["Failed"].sum()
    out["Folds"] = g["folds"].min()
    out["Seeds"] = seed_counts
    return out.reset_index()


def sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    """Scalar summaries of each seed-averaged Avg@5 curve (definitions in the report header)."""
    rows = []
    for (dataset, method), part in table.groupby(["dataset", "method"], sort=False):
        offsets = set(part.offset)
        expected_offsets = ROS_OFFSETS | {0}
        if offsets != expected_offsets:
            raise ValueError(
                f"{dataset} {method}: expected ROS offsets {sorted(expected_offsets)}, "
                f"found {sorted(offsets)}"
            )
        nz = part[part.offset != 0]
        a0 = part.loc[part.offset == 0, "Avg@5"].item()
        if a0 <= 0:
            raise ValueError(f"{dataset} {method}: Avg@5 at offset 0 must be positive, found {a0}")
        minutes = nz.offset.abs() / 60
        rows.append({
            "dataset": dataset, "method": method, "cases": round(part.Cases.iloc[0]), "seeds": part.Seeds.iloc[0],
            "Avg@5(0)": a0, "ROS": (nz["Avg@5"] - a0).abs().div(a0).mean(),
            "S": nz["dAvg@5"].abs().mean(),
            "WorstDrop": max(0.0, -nz["dAvg@5"].min()),
            "Slope/min": (minutes * nz["dAvg@5"]).sum() / (minutes ** 2).sum(),
            "Early": nz.loc[nz.offset < 0, "dAvg@5"].mean(), "Late": nz.loc[nz.offset > 0, "dAvg@5"].mean(),
            "RankInstab": nz.RankChanged.mean(), "Retention": part["Avg@5"].min() / a0,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/onset_perturbation")
    parser.add_argument("--out", default=None, help="default: <root>/summary")
    cli = parser.parse_args()
    root = Path(cli.root)
    out_dir = Path(cli.out) if cli.out else root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load(root)
    zero = df[df.shift_sec == 0]
    stored = zero[["stored_ac1", "stored_ac3", "stored_ac5"]].to_numpy()
    reproduced = (zero[["ac1", "ac3", "ac5"]].to_numpy() == stored).all(axis=1)
    if not reproduced.all():
        print(zero.loc[~reproduced, KEY + ["ac1", "stored_ac1", "ac3", "stored_ac3"]].to_string())
        raise ValueError(f"offset 0 does not reproduce the stored test hits for {(~reproduced).sum()} cases")

    included = df[~df.shift_sec.isin(EXCLUDED_OFFSETS)].copy()
    ps = per_seed(included)
    table = seed_mean(ps)
    table["dataset"] = pd.Categorical(table.dataset, DATASET_ORDER + sorted(set(table.dataset) - set(DATASET_ORDER)))
    table["method"] = table.method.map(METHOD_NAMES)
    table = table.sort_values(["dataset", "method", "offset"], ascending=[True, False, True])
    table["dataset"] = table.dataset.astype(str)
    sens = sensitivity(table)

    ps.to_csv(out_dir / "perturbation_per_seed.csv", index=False)
    table.to_csv(out_dir / "perturbation_table.csv", index=False)
    sens.to_csv(out_dir / "sensitivity.csv", index=False)

    cols = [
        "dataset", "method", "offset", "Cases",
        "AC@1", "AC@1sd", "AC@3", "AC@3sd", "AC@5", "AC@5sd", "Avg@5", "Avg@5sd",
        "dAvg@5", "dAvg@5sd", "RankChanged", "RankChangedsd", "MeanRank", "MeanRanksd",
        "Failed", "Folds", "Seeds",
    ]
    shown = table[cols].rename(columns={"dataset": "Dataset", "method": "Method", "offset": "Offset(s)"})
    shown["Cases"] = shown.Cases.round().astype(int)
    lines = [
        "Onset perturbation (oracle RCA onset = ground-truth injection + offset). Metrics pool all test cases",
        "of the CV folds per seed, then report mean and sample std (sd) over five seeds; Cases are per seed.",
        "Offsets -90 s and +90 s are excluded from the table and sensitivity summary.",
        "Failed: case-offset pairs whose root cause is missing from the ranking (counted as misses).",
        "",
        shown.to_string(index=False, float_format="%.3f"),
        "",
        "Sensitivity to the onset (on the seed-averaged curves)",
        "  ROS = mean |Avg@5(offset) - Avg@5(0)| / Avg@5(0) over offsets +/-{5,15,30,60} s;",
        "  S = mean |dAvg@5| over the same offsets; WorstDrop = largest Avg@5 loss; Slope/min = least-squares slope",
        "  (through 0) of dAvg@5 on |offset| in minutes; Early/Late = mean dAvg@5 for negative/positive offsets;",
        "  RankInstab = mean share of cases whose root-cause rank moved; Retention = worst Avg@5 / Avg@5 at offset 0.",
        "",
        sens.to_string(index=False, float_format="%.3f"),
        "",
        f"Offset 0 reproduces the stored test hits for all {len(zero)} case-seed pairs.",
    ]
    (out_dir / "perturbation_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
