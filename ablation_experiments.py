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
        "use_persistence": False,
        "use_cusum": False,
        "cusum_drift": 0.3,
        "cusum_threshold": 1.5,
        "use_gap_ratio": True,
        "use_ad_floors": False,
    }

    def exp(name: str, **overrides) -> dict:
        cfg = json.loads(json.dumps(base))
        cfg.update(overrides)
        cfg["experiment_name"] = name
        return cfg

    experiments = [
        # --- Core baseline ---
        exp("GS_default"),
        # --- Remove individual components ---
        exp("GS_no_floor", use_floor_removal=False),
        exp("GS_no_confidence", use_confidence_weighting=False),
        exp("GS_one_scalar", num_probe_channels=1),
        exp("GS_pagerank_alpha_085", use_pagerank=True, pagerank_alpha=0.85),
        # --- Disable individual golden signals ---
        exp(
            "GS_no_latency",
            enabled_signals={**base["enabled_signals"], "latency": False},
        ),
        exp(
            "GS_no_errors", enabled_signals={**base["enabled_signals"], "errors": False}
        ),
        exp(
            "GS_no_traffic",
            enabled_signals={**base["enabled_signals"], "traffic": False},
        ),
        exp(
            "GS_no_saturation",
            enabled_signals={**base["enabled_signals"], "saturation": False},
        ),
        # --- Disable individual AD sub-triggers ---
        exp("GS_no_entropy_trigger", use_entropy_trigger=False),
        exp("GS_no_std_trigger", use_std_trigger=False),
        exp("GS_no_mean_trigger", use_mean_trigger=False),
        # --- Persistence / CUSUM (additive from default-off baseline) ---
        exp("GS_with_persistence", use_persistence=True),
        exp("GS_with_cusum", use_cusum=True),
        exp("GS_with_persistence_and_cusum", use_persistence=True, use_cusum=True),
        # --- Confidence-scoring variants ---
        exp("GS_no_gap_ratio", use_gap_ratio=False),
        # --- AD floor variants (additive from default-off baseline) ---
        exp("GS_with_floors", use_ad_floors=True),
    ]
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
