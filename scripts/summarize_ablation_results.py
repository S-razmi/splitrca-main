import argparse
import json
from pathlib import Path

import pandas as pd


def _read_config(run_dir: Path) -> dict:
    path = run_dir / "ablation_config.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def summarize(root: Path, output: Path) -> pd.DataFrame:
    root = root.resolve()
    rows = []
    for csv_path in root.rglob("evaluation_details.csv"):
        run_dir = csv_path.parent
        cfg = _read_config(run_dir)
        df = pd.read_csv(csv_path)
        test = df[(df["Phase"] == "test") & (df["Fault Type"] != "Normal")].copy()
        if test.empty:
            continue
        for col in [
            "AC@1",
            "AC@3",
            "AC@5",
            "Avg@5",
            "GS@1",
            "GS@3",
            "GS@5",
            "GS Avg@5",
            "GS Entropy",
            "TP",
            "FN",
            "FP",
        ]:
            if col in test.columns:
                test[col] = pd.to_numeric(test[col], errors="coerce")
        recall = test["TP"].mean() if "TP" in test else 0.0
        fp_rate = test["FP"].mean() if "FP" in test else 0.0
        precision = recall / (recall + fp_rate) if (recall + fp_rate) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        try:
            dataset = run_dir.resolve().relative_to(root).parts[0]
        except Exception:
            dataset = ""
        rows.append(
            {
                "experiment": cfg.get("experiment_name", run_dir.parent.name),
                "dataset": dataset,
                "run_dir": str(run_dir),
                "AC@1": test["GS@1"].mean(),
                "AC@3": test["GS@3"].mean(),
                "AC@5": test["GS@5"].mean(),
                "Avg@5": test["GS Avg@5"].mean(),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "entropy_mean": (
                    test["GS Entropy"].mean() if "GS Entropy" in test else 0.0
                ),
            }
        )

    summary = pd.DataFrame(rows)
    if not summary.empty:
        output.parent.mkdir(parents=True, exist_ok=True)
        summary.sort_values(["dataset", "experiment", "run_dir"]).to_csv(
            output, index=False
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one CSV summary for ablation runs."
    )
    parser.add_argument("--root", type=Path, default=Path("outputs/ablation_study"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/ablation_study/ablation_summary.csv"),
    )
    args = parser.parse_args()
    summary = summarize(args.root, args.output)
    print(f"Wrote {len(summary)} rows to {args.output}")


if __name__ == "__main__":
    main()
