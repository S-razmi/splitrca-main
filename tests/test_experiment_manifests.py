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
        "tb_propagation_share",
    }
    assert len(experiments) == 24
    for experiment in experiments:
        overrides = experiment["overrides"]
        assert overrides["node_alarm_count"] == 1
        assert overrides["use_trace_blame"] is True
        assert overrides["tb_rule"] == "mean_p95_worst_callee"
        assert overrides["use_pagerank"] is False


def test_ablation_manifest_isolates_new_trace_method_components() -> None:
    experiments = load_ablations("configs/ablation.yaml")
    by_name = {experiment["experiment_name"]: experiment for experiment in experiments}

    assert len(experiments) == 5
    assert set(by_name) == {
        "full_pipeline",
        "tb_node_scores_only",
        "tb_post_median",
        "tb_no_worst_callee_reduction",
        "simple_pagerank",
    }
    assert by_name["full_pipeline"]["overrides"]["tb_rule"] == (
        "mean_p95_worst_callee"
    )
    assert by_name["tb_node_scores_only"]["overrides"]["use_trace_blame"] is False
    assert by_name["tb_post_median"]["overrides"]["tb_rule"] == (
        "median_p95_worst_callee"
    )
    assert by_name["tb_no_worst_callee_reduction"]["overrides"]["tb_rule"] == (
        "mean_p95_all_callees"
    )
    pagerank = by_name["simple_pagerank"]["overrides"]
    assert pagerank["use_trace_blame"] is False
    assert pagerank["use_pagerank"] is True
    assert pagerank["pagerank_alpha"] == 0.85
