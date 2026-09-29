#!/usr/bin/env python3
"""Emit one active-pipeline component ablation for the SLURM launcher."""
import argparse
import json
from pathlib import Path
import yaml


def load_experiments(path: str) -> list[dict]:
    with open(path) as f:
        spec = yaml.safe_load(f)
    required = {"main_config", "base", "experiments"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"{path}: missing required keys: {sorted(missing)}")
    with open(spec["main_config"]) as f:
        api_keys = set(yaml.safe_load(f))
    experiments = []
    for entry in spec["experiments"]:
        missing_entry = {"name", "subsystem"} - set(entry)
        if missing_entry:
            raise ValueError(f"{path}: experiment missing {sorted(missing_entry)}")
        overrides = dict(spec["base"])
        overrides.update(entry.get("overrides", {}))
        unknown = set(overrides) - api_keys
        if unknown:
            raise ValueError(f"{entry['name']}: unknown main config keys: {sorted(unknown)}")
        experiments.append({
            "experiment_name": entry["name"],
            "main_config": spec["main_config"],
            "subsystem": entry["subsystem"],
            "overrides": overrides,
        })
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--index", type=int)
    parser.add_argument("--write_config")
    parser.add_argument("--print_count", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    experiments = load_experiments(args.config)
    if args.print_count:
        print(len(experiments)); return
    if args.list:
        for i, cfg in enumerate(experiments):
            print(f"{i}\t{cfg['subsystem']}\t{cfg['experiment_name']}")
        return
    if args.index is None:
        raise ValueError("--index is required unless --print_count or --list is used")
    if not 0 <= args.index < len(experiments):
        raise IndexError(f"--index must be in [0, {len(experiments) - 1}]")
    payload = json.dumps(experiments[args.index], indent=2, sort_keys=True)
    if args.write_config is None:
        print(payload); return
    output = Path(args.write_config)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload + "\n")
    print(output)


if __name__ == "__main__":
    main()
