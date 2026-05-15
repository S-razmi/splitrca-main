import argparse
import json
from pathlib import Path


def default_experiments() -> list[dict]:
    base = {
        "use_floor_removal": True,
        "use_confidence_weighting": True,
        "use_pagerank": False,
        "pagerank_alpha": 0.85,
        "num_probe_channels": 4,
        "enabled_signals": {
            "latency": True,
            "errors": True,
            "traffic": True,
            "saturation": True,
        },
        "use_entropy_trigger": True,
        "use_std_trigger": True,
        "use_mean_trigger": True,
        "ad_mode": "geometry",
        "signal_vote_threshold": 3,
        "signal_vote_window": 5,
        "per_signal_trigger_threshold": 2,
        "use_persistence": True,
        "use_cusum": True,
        "cusum_drift": 0.3,
        "cusum_threshold": 1.5,
    }

    def exp(name: str, **overrides) -> dict:
        cfg = json.loads(json.dumps(base))
        cfg.update(overrides)
        cfg["experiment_name"] = name
        return cfg

    experiments = [
        exp("GS_default"),
        exp("GS_no_floor", use_floor_removal=False),
        exp("GS_no_confidence", use_confidence_weighting=False),
        exp("GS_pagerank_alpha_085", use_pagerank=True, pagerank_alpha=0.85),
        exp("GS_one_scalar", num_probe_channels=1),
        exp("GS_percentile_ad", ad_mode="percentile"),
    ]

    for signal in ["latency", "errors", "traffic", "saturation"]:
        enabled = dict(base["enabled_signals"])
        enabled[signal] = False
        experiments.append(exp(f"GS_no_{signal}", enabled_signals=enabled))

    for trigger in ["entropy", "std", "mean"]:
        experiments.append(exp(f"GS_no_{trigger}_trigger", **{f"use_{trigger}_trigger": False}))

    for threshold in [1, 2, 3, 4]:
        experiments.append(
            exp(f"GS_vote_{threshold}of4", signal_vote_threshold=threshold)
        )

    experiments.extend(
        [
            exp("GS_no_persistence", use_persistence=False),
            exp("GS_no_cusum", use_cusum=False),
            exp("GS_no_persistence_no_cusum", use_persistence=False, use_cusum=False),
        ]
    )
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit config for one ablation job.")
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--write_config", type=str, default=None)
    parser.add_argument("--print_count", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    experiments = default_experiments()
    if args.print_count:
        print(len(experiments))
        return
    if args.list:
        for i, cfg in enumerate(experiments):
            print(f"{i}\t{cfg['experiment_name']}")
        return
    if args.index is None:
        raise SystemExit("--index is required unless --print_count or --list is used")
    if args.index < 0 or args.index >= len(experiments):
        raise SystemExit(f"--index must be in [0, {len(experiments) - 1}]")

    cfg = experiments[args.index]
    if args.write_config:
        path = Path(args.write_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        print(path)
    else:
        print(json.dumps(cfg, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
