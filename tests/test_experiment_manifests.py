from __future__ import annotations

from scripts.ablation_experiments import load_experiments as load_ablations
from scripts.sensitivity_experiments import load_experiments as load_sensitivities


def test_sensitivity_manifest_contains_only_active_parameters() -> None:
    experiments = load_sensitivities("configs/sensitivity.yaml")
    parameters = {experiment["param"] for experiment in experiments}

    assert parameters == {
        "window_size",
        "warmup_steps",
        "z_std_floor",
        "z_thresh",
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
