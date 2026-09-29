#!/usr/bin/env python3
"""Emit one current-API, one-factor-at-a-time sensitivity experiment."""
import argparse
import json
from pathlib import Path
import yaml


def load_experiments(path: str) -> list[dict]:
    with open(path) as f:
        spec = yaml.safe_load(f)
    missing = {"main_config", "dataset", "base", "parameters"} - set(spec)
    if missing:
        raise ValueError(f"{path}: missing required keys: {sorted(missing)}")
    with open(spec["main_config"]) as f:
        api_keys = set(yaml.safe_load(f))
    unknown_base = set(spec["base"]) - api_keys
    if unknown_base:
        raise ValueError(f"{path}: unknown base keys: {sorted(unknown_base)}")
    experiments = []
    for param, definition in spec["parameters"].items():
        if param not in api_keys:
            raise ValueError(f"{path}: unknown sensitivity parameter: {param}")
        missing_definition = {"subsystem", "label", "values"} - set(definition)
        if missing_definition:
            raise ValueError(
                f"{path}: {param} missing keys: {sorted(missing_definition)}"
            )
        fixed = definition.get("fixed", {})
        unknown_fixed = set(fixed) - api_keys
        if unknown_fixed:
            raise ValueError(
                f"{path}: {param} has unknown fixed keys: {sorted(unknown_fixed)}"
            )
        for label, value in definition["values"].items():
            overrides = dict(spec["base"])
            overrides.update(fixed)
            overrides[param] = value
            experiments.append({
                "experiment_name": f"sens_{definition['subsystem']}_{param}_{label}",
                "main_config": spec["main_config"],
                "dataset": spec["dataset"], "subsystem": definition["subsystem"],
                "param": param, "param_label": definition["label"],
                "scale_label": label, "overrides": overrides,
            })
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sensitivity.yaml")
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
            print(f"{i:3d}  {cfg['subsystem']:12s}  {cfg['param']:24s}  {cfg['scale_label']:4s}  {cfg['experiment_name']}")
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
