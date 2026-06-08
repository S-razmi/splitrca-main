#!/usr/bin/env python3
"""
sensitivity_experiments.py

One-factor-at-a-time sensitivity analysis around the tuned operating point.
Mirrors ablation_experiments.py in interface (--index / --write_config / etc.).

The emitted JSON doubles as the ablation config passed to main.py:
  - AblationConfig fields (experiment_name, rca_lookback, signal_vote_window,
    signal_vote_threshold) are applied by AblationConfig.from_args().
  - Remaining fields (dataset, subsystem, param, scale, window_size, …)
    are read by the SLURM script and forwarded as explicit CLI args.

Subsystems and swept parameters
--------------------------------
Localization (metric: mean Avg@5):
  rca_lookback (l)                 — lookback window fed into Alg. 3
  ad_window    (D)                 — probe history window for per-signal AD
  hidden       (d_h)               — xLSTM hidden capacity

Detection (metric: mean detection delay):
  normalization_window_size (W_b)  — baseline / normalisation window
  theta_multiplier                 — joint multiplier for all three deviation
                                     thresholds (entropy_drop, mean_elev, std_elev)
  signal_vote_window        (W_V)  — temporal voting window for system alarm

Each parameter is swept at 0.5×, 1×, 2× of the tuned base value.
All other parameters are held at their tuned values (OFAT design).

Total: 3 datasets × 6 params × 3 scales = 54 jobs.
"""
import argparse
import json
from pathlib import Path

# ── Per-dataset tuned base values (from slurm_dataset_config.sh) ────────────
#   RE2-OB: Trial #142  (Delay=8.81,  GS Avg@5=1.0000)
#   RE2-SS: Trial #24   (Delay=2.26,  GS Avg@5=0.9630)
#   RE2-TT: Trial #79   (Delay=3.52,  GS Avg@5=0.7593)

DATASETS = ["RE2-OB", "RE2-SS", "RE2-TT"]

BASE: dict[str, dict] = {
    "RE2-OB": {
        "window_size": 6,
        "normalization_window_size": 22,
        "ad_window": 8,
        "entropy_drop_thresh": 0.24130701171368224,
        "mean_elev_thresh": 2.3849699409562124,
        "std_elev_thresh": 2.456209040974164,
        "rca_lookback": 15,
        "hidden": 64,
        "signal_vote_window": 5,
        "signal_vote_threshold": 3,
    },
    "RE2-SS": {
        "window_size": 13,
        "normalization_window_size": 24,
        "ad_window": 7,
        "entropy_drop_thresh": 0.7874077735046485,
        "mean_elev_thresh": 1.142880227015202,
        "std_elev_thresh": 1.9380166560741223,
        "rca_lookback": 5,
        "hidden": 64,
        "signal_vote_window": 5,
        "signal_vote_threshold": 3,
    },
    "RE2-TT": {
        "window_size": 9,
        "normalization_window_size": 24,
        "ad_window": 12,
        "entropy_drop_thresh": 0.20122557398138102,
        "mean_elev_thresh": 1.558160586243851,
        "std_elev_thresh": 4.582057874234655,
        "rca_lookback": 30,
        "hidden": 64,
        "signal_vote_window": 5,
        "signal_vote_threshold": 3,
    },
}

SCALES = [0.5, 1.0, 2.0]

LOCALIZATION_PARAMS = ["rca_lookback", "ad_window", "hidden"]
DETECTION_PARAMS = ["normalization_window_size", "theta_multiplier", "signal_vote_window"]

# human-readable labels for the report
PARAM_LABELS = {
    "rca_lookback": "l (RCA lookback)",
    "ad_window": "D (probe history)",
    "hidden": "d_h (xLSTM capacity)",
    "normalization_window_size": "W_b (baseline window)",
    "theta_multiplier": "θ (deviation thresholds)",
    "signal_vote_window": "W_V (vote window)",
}


def _scale_label(scale: float) -> str:
    if scale == int(scale):
        return f"{int(scale)}x"
    return f"{scale}x"


def _scale_int(base: int, scale: float) -> int:
    return max(1, round(base * scale))


def _apply_scale(base: dict, param: str, scale: float) -> dict:
    """Return a copy of base with one parameter (or parameter group) scaled."""
    cfg = dict(base)
    if param == "theta_multiplier":
        cfg["entropy_drop_thresh"] = base["entropy_drop_thresh"] * scale
        cfg["mean_elev_thresh"] = base["mean_elev_thresh"] * scale
        cfg["std_elev_thresh"] = base["std_elev_thresh"] * scale
    elif param in LOCALIZATION_PARAMS + DETECTION_PARAMS:
        cfg[param] = _scale_int(base[param], scale)
    return cfg


def default_experiments() -> list[dict]:
    experiments: list[dict] = []
    for dataset in DATASETS:
        base = BASE[dataset]
        ds_tag = dataset.replace("RE2-", "")  # OB / SS / TT
        for param in LOCALIZATION_PARAMS + DETECTION_PARAMS:
            subsystem = "localization" if param in LOCALIZATION_PARAMS else "detection"
            ss_tag = "loc" if subsystem == "localization" else "det"
            for scale in SCALES:
                sl = _scale_label(scale)
                cfg = _apply_scale(base, param, scale)
                name = f"sens_{ss_tag}_{param}_{sl}_{ds_tag}"
                entry: dict = {
                    # metadata (read by SLURM / aggregation scripts)
                    "experiment_name": name,
                    "dataset": dataset,
                    "subsystem": subsystem,
                    "param": param,
                    "param_label": PARAM_LABELS[param],
                    "scale": scale,
                    "scale_label": sl,
                    # ── full hyperparameter snapshot ──────────────────────
                    # AblationConfig fields (applied via --ablation_config):
                    "rca_lookback": cfg["rca_lookback"],
                    "signal_vote_window": cfg["signal_vote_window"],
                    "signal_vote_threshold": cfg["signal_vote_threshold"],
                    # Pure CLI args (forwarded explicitly by SLURM script):
                    "window_size": cfg["window_size"],
                    "normalization_window_size": cfg["normalization_window_size"],
                    "ad_window": cfg["ad_window"],
                    "entropy_drop_thresh": cfg["entropy_drop_thresh"],
                    "mean_elev_thresh": cfg["mean_elev_thresh"],
                    "std_elev_thresh": cfg["std_elev_thresh"],
                    "hidden": cfg["hidden"],
                }
                experiments.append(entry)
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit config for one sensitivity job.")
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
            print(
                f"{i:3d}  {cfg['dataset']:8s}  {cfg['subsystem']:12s}"
                f"  {cfg['param']:28s}  {cfg['scale_label']:4s}"
                f"  {cfg['experiment_name']}"
            )
        return
    if args.index is None:
        raise SystemExit("--index is required unless --print_count or --list is used")
    if not 0 <= args.index < len(experiments):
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
