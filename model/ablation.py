import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SIGNAL_KEYS = ["latency", "errors", "traffic", "saturation"]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


@dataclass
class AblationConfig:
    use_floor_removal: bool = True
    use_confidence_weighting: bool = True
    use_pagerank: bool = False
    pagerank_alpha: float = 0.85
    use_trace_blame: bool = False
    num_probe_channels: int = 4
    use_gs_rca: bool = True
    enabled_signals: dict[str, bool] = field(
        default_factory=lambda: {sig: True for sig in SIGNAL_KEYS}
    )
    use_entropy_trigger: bool = True
    use_std_trigger: bool = True
    use_mean_trigger: bool = True
    ad_mode: str = "geometry"
    signal_vote_threshold: int = 3
    signal_vote_window: int = 5
    per_signal_trigger_threshold: int = 2
    rca_lookback: int | None = None  # None = defer to args.rca_lookback
    experiment_name: str | None = None

    @classmethod
    def from_args(cls, args) -> "AblationConfig":
        cached = getattr(args, "_ablation_config_cache", None)
        if cached is not None:
            return cached

        cfg = cls()
        config_path = getattr(args, "ablation_config", None)
        json_keys: set[str] = set()
        if config_path:
            with open(config_path) as f:
                loaded = json.load(f)
            cfg.update(loaded)
            json_keys = set(loaded.keys())

        # CLI args override defaults, but JSON-set fields take priority over CLI.
        overrides: dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in json_keys:
                continue  # JSON already set this field; don't let CLI clobber it
            if hasattr(args, field_name):
                value = getattr(args, field_name)
                if value is not None:
                    overrides[field_name] = value

        if getattr(args, "disabled_signals", None):
            enabled = dict(cfg.enabled_signals)
            for sig in args.disabled_signals:
                if sig not in enabled:
                    raise ValueError(f"Unknown signal in --disabled_signals: {sig}")
                enabled[sig] = False
            overrides["enabled_signals"] = enabled

        cfg.update(overrides)
        cfg.validate()

        # Propagate any ablation-overridden fields back to args so downstream
        # code that reads args directly (e.g. training.py) sees the right value.
        for field_name in json_keys:
            if hasattr(args, field_name) and hasattr(cfg, field_name):
                try:
                    setattr(args, field_name, getattr(cfg, field_name))
                except Exception:
                    pass

        try:
            setattr(args, "_ablation_config_cache", cfg)
        except Exception:
            pass
        return cfg

    def update(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if key == "enabled_signals":
                merged = {sig: True for sig in SIGNAL_KEYS}
                merged.update(value)
                value = merged
            if hasattr(self, key):
                setattr(self, key, value)

    def validate(self) -> None:
        if not 0.0 <= float(self.pagerank_alpha) < 1.0:
            raise ValueError("pagerank_alpha must be in [0, 1)")
        self.pagerank_alpha = float(self.pagerank_alpha)
        if self.ad_mode not in {"geometry", "percentile"}:
            raise ValueError("ad_mode must be 'geometry' or 'percentile'")
        if self.num_probe_channels not in {1, 4}:
            raise ValueError("num_probe_channels must be 1 or 4")
        unknown = set(self.enabled_signals) - set(SIGNAL_KEYS)
        if unknown:
            raise ValueError(f"Unknown enabled_signals keys: {sorted(unknown)}")
        if not 1 <= int(self.signal_vote_threshold) <= len(SIGNAL_KEYS):
            raise ValueError("signal_vote_threshold must be in [1, 4]")
        if int(self.signal_vote_window) < 1:
            raise ValueError("signal_vote_window must be >= 1")
        if not 1 <= int(self.per_signal_trigger_threshold) <= 3:
            raise ValueError("per_signal_trigger_threshold must be in [1, 3]")
        self.signal_vote_threshold = int(self.signal_vote_threshold)
        self.signal_vote_window = int(self.signal_vote_window)
        self.per_signal_trigger_threshold = int(self.per_signal_trigger_threshold)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def active_signals(self) -> list[str]:
        return [sig for sig in SIGNAL_KEYS if self.enabled_signals.get(sig, False)]

    def name(self) -> str:
        if self.experiment_name:
            return self.experiment_name

        parts = []
        if not self.use_floor_removal:
            parts.append("no_floor")
        if not self.use_confidence_weighting:
            parts.append("no_confidence")
        if self.use_pagerank:
            parts.append(f"pagerank_alpha_{str(self.pagerank_alpha).replace('.', '')}")
        if self.use_trace_blame:
            parts.append("trace_blame")
        if self.num_probe_channels == 1:
            parts.append("one_scalar")
        disabled = [sig for sig, enabled in self.enabled_signals.items() if not enabled]
        if disabled:
            parts.append("no_" + "_".join(disabled))
        disabled_triggers = []
        if not self.use_entropy_trigger:
            disabled_triggers.append("entropy")
        if not self.use_std_trigger:
            disabled_triggers.append("std")
        if not self.use_mean_trigger:
            disabled_triggers.append("mean")
        if disabled_triggers:
            parts.append("no_" + "_".join(disabled_triggers) + "_trigger")
        if self.ad_mode != "geometry":
            parts.append(self.ad_mode + "_ad")
        if self.signal_vote_threshold != 3:
            parts.append(f"vote_{self.signal_vote_threshold}of4")
        return "_".join(parts) if parts else "default"

    def save(self, out_dir: str | Path) -> str:
        path = Path(out_dir) / "ablation_config.json"
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
        return str(path)
