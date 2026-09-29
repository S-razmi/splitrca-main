from __future__ import annotations

import pytest
import yaml

from scripts.ablation_experiments import load_experiments as load_ablations
from scripts.sensitivity_experiments import load_experiments as load_sensitivities


def test_sensitivity_manifest_contains_only_active_parameters() -> None:
    experiments = load_sensitivities("configs/sensitivity.yaml")
    parameters = {experiment["param"] for experiment in experiments}

    assert parameters == {
        "window_size",
        "warmup_steps",
        "z_std_floor",
        "ad_fa_target",
        "persist_k",
        "rca_window",
        "rca_pre_trigger_sec",
        "tpr_alpha",
        "tpr_backward_weight",
    }
    assert len(experiments) == 27
    for experiment in experiments:
        overrides = experiment["overrides"]
        assert overrides["node_alarm_count"] == 1
        assert overrides["use_trace_pagerank"] is True
        if experiment["param"] != "tpr_backward_weight":
            assert overrides["tpr_backward_weight"] == 0.3
        assert overrides["tpr_weighting"] == "calls_latency"


def test_ablation_manifest_isolates_trace_pagerank_components() -> None:
    experiments = load_ablations("configs/ablation.yaml")
    by_name = {experiment["experiment_name"]: experiment for experiment in experiments}

    assert len(experiments) == 4
    assert set(by_name) == {
        "full_pipeline",
        "tpr_node_scores_only",
        "tpr_no_backward_edges",
        "tpr_uniform_edges",
    }
    full = by_name["full_pipeline"]["overrides"]
    assert full["use_trace_pagerank"] is True
    assert full["tpr_alpha"] == 0.6
    assert full["tpr_backward_weight"] == 0.3
    assert by_name["tpr_node_scores_only"]["overrides"]["use_trace_pagerank"] is False
    assert by_name["tpr_no_backward_edges"]["overrides"]["tpr_backward_weight"] == 0.0
    assert by_name["tpr_uniform_edges"]["overrides"]["tpr_weighting"] == "uniform"


@pytest.mark.parametrize("manifest", ["configs/ablation.yaml", "configs/sensitivity.yaml"])
def test_manifest_base_matches_main_config(manifest: str) -> None:
    """The pinned base must be the current method, i.e. equal main_config."""
    with open(manifest) as f:
        spec = yaml.safe_load(f)
    with open(spec["main_config"]) as f:
        main_config = yaml.safe_load(f)
    drift = {
        key: (value, main_config[key])
        for key, value in spec["base"].items()
        if main_config[key] != value
    }
    assert not drift, f"{manifest} base differs from {spec['main_config']}: {drift}"
