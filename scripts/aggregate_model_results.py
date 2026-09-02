"""
aggregate_model_results.py – Collect the per-config results written by
scripts/run_model_config.py (one JSON file per SLURM array task) and report
the best hyperparameter configuration per model family.

Run after the grid-search array job(s) have finished:

    python scripts/aggregate_model_results.py --outbase outputs

For each model family, this reads every
    outputs/splitrca_grid_<model>/results/config_*.json
ranks the successful runs by val_rec_loss (ascending), and writes:
    outputs/splitrca_grid_<model>/best_model_params.json
    outputs/splitrca_grid_<model>/best_model_params.txt
    outputs/splitrca_grid_<model>/all_results.csv

A combined ranking across all requested models is printed and saved to:
    outputs/grid_summary.txt
"""

import argparse
import csv
import json
import os
from pathlib import Path

ALL_MODELS = ["lstm", "gru", "tcn", "transformer"]


def load_results(outbase: str, model: str) -> list[dict]:
    results_dir = Path(outbase) / f"splitrca_grid_{model}" / "results"
    if not results_dir.exists():
        return []
    results = []
    for path in sorted(results_dir.glob("config_*.json")):
        try:
            results.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            print(f"  ! skipping malformed result file: {path}")
    return results


def summarize_model(outbase: str, model: str) -> dict | None:
    results = load_results(outbase, model)
    if not results:
        print(f"[{model}] no result files found under "
              f"{outbase}/splitrca_grid_{model}/results/")
        return None

    ok_results = [r for r in results if r.get("status") == "ok" and r.get("val_rec_loss") is not None]
    failed = [r for r in results if r.get("status") != "ok"]

    print(f"[{model}] {len(results)} configs total | {len(ok_results)} ok | {len(failed)} failed")
    for r in failed:
        print(f"  ! idx={r.get('idx')} failed: {r.get('error')}")

    if not ok_results:
        return None

    ok_results.sort(key=lambda r: r["val_rec_loss"])
    best = ok_results[0]

    model_dir = Path(outbase) / f"splitrca_grid_{model}"
    model_dir.mkdir(parents=True, exist_ok=True)

    # ── all_results.csv ─────────────────────────────────────────────────
    param_keys = sorted({k for r in ok_results for k in r["params"].keys()})
    csv_path = model_dir / "all_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "val_rec_loss"] + param_keys)
        for r in ok_results:
            writer.writerow(
                [r["idx"], r["val_rec_loss"]] + [r["params"].get(k, "") for k in param_keys]
            )

    # ── best_model_params.json / .txt (same shape as tune_model.py output) ─
    json_path = model_dir / "best_model_params.json"
    with open(json_path, "w") as f:
        json.dump(best["params"], f, indent=2)

    txt_path = model_dir / "best_model_params.txt"
    with open(txt_path, "w") as f:
        f.write(f"Model : {model}\n")
        f.write("Objective : minimize val_rec_loss (grid search, no Optuna)\n\n")
        f.write(f"Best config: idx={best['idx']} | Recon Loss={best['val_rec_loss']:.6f}\n")
        for k, v in best["params"].items():
            f.write(f"  {k} = {v}\n")
        f.write(f"\nTop 10 configs:\n")
        for r in ok_results[:10]:
            f.write(f"  idx={r['idx']:4d} | Recon Loss={r['val_rec_loss']:.6f} | {r['params']}\n")

    print(f"[{model}] best: idx={best['idx']} | Recon Loss={best['val_rec_loss']:.6f}")
    for k, v in best["params"].items():
        print(f"    {k:25s} = {v}")
    print(f"[{model}] all results -> {csv_path}")
    print(f"[{model}] best params -> {json_path}")

    return {"model": model, **best}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate scripts/run_model_config.py grid-search results."
    )
    parser.add_argument("--outbase", type=str, default="outputs")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()

    summaries = []
    for model in cli_args.models:
        summary = summarize_model(cli_args.outbase, model)
        if summary is not None:
            summaries.append(summary)
        print()

    if summaries:
        summaries.sort(key=lambda s: s["val_rec_loss"])
        print("=" * 70)
        print("Overall ranking (best per model, lowest Recon Loss first):")
        for s in summaries:
            print(f"  {s['model']:12s} | Recon Loss={s['val_rec_loss']:.6f} | idx={s['idx']}")
        print("=" * 70)

        summary_path = os.path.join(cli_args.outbase, "grid_summary.txt")
        with open(summary_path, "w") as f:
            f.write("Overall ranking (best per model, lowest Recon Loss first):\n\n")
            for s in summaries:
                f.write(f"{s['model']:12s} | Recon Loss={s['val_rec_loss']:.6f} | idx={s['idx']}\n")
                for k, v in s["params"].items():
                    f.write(f"    {k} = {v}\n")
                f.write("\n")
        print(f"Combined summary saved to: {summary_path}")
    else:
        print("No successful results found for any requested model.")
