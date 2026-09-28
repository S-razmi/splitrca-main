from __future__ import annotations

import numpy as np
import pytest
import torch

from model.client import (
    apply_level_offsets,
    fit_level_offset_distribution,
    normal_levels,
    sample_level_offsets,
)


NODE_INFO = {"a": [0, 1.0], "b": [1, 1.0]}


def sequence() -> torch.Tensor:
    x = torch.zeros(6, 2, 3)
    x[:, 0, 0] = torch.tensor([1.0, 1.0, 1.0, 1.0, 5.0, 5.0])   # node a, shifted feature
    x[:, 0, 1] = 7.0                                             # node a, not shifted
    x[:, 1, 0] = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 9.0])   # node b, shifted feature
    return x


def test_normal_levels_uses_only_the_normal_part() -> None:
    levels = normal_levels(sequence(), 4, NODE_INFO, [0])

    assert levels["a"].tolist() == [1.0]
    assert levels["b"].tolist() == [2.0]


def test_normal_levels_rejects_empty_normal_part() -> None:
    with pytest.raises(ValueError, match="normal_end"):
        normal_levels(sequence(), 0, NODE_INFO, [0])


def test_distribution_matches_pairwise_level_differences() -> None:
    # two selected features that move together across runs
    runs = [{"a": np.array([0.0, 0.0])}, {"a": np.array([1.0, 2.0])}, {"a": np.array([2.0, 4.0])}]

    dist = fit_level_offset_distribution(runs, {"a": [0, 2]}, [0, 2])

    cols, factor = dist["a"]
    assert cols == [0, 1]
    lv = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
    diffs = np.array([lv[i] - lv[j] for i in range(3) for j in range(3) if i != j])
    np.testing.assert_allclose(factor @ factor.T, diffs.T @ diffs / len(diffs), atol=1e-12)


def test_offsets_keep_the_joint_structure() -> None:
    runs = [{"a": np.array([0.0, 0.0])}, {"a": np.array([1.0, 2.0])}, {"a": np.array([2.0, 4.0])}]
    dist = fit_level_offset_distribution(runs, {"a": [0, 2]}, [0, 2])

    _, offset = sample_level_offsets(dist, np.random.default_rng(0))["a"]

    assert offset[1] == pytest.approx(2 * offset[0])   # second feature always moves twice as far


def test_nodes_in_fewer_than_two_runs_or_without_selected_features_get_no_distribution() -> None:
    runs = [{"a": np.array([0.0]), "b": np.array([1.0])}, {"a": np.array([1.0])}]

    dist = fit_level_offset_distribution(runs, {"a": [1], "b": [0]}, [0])

    assert dist == {}   # a's model does not use feature 0, b appears in one run only


def test_offsets_are_constant_over_the_sequence_and_only_touch_selected_features() -> None:
    x = sequence()
    offsets = {"a": ([0], np.array([2.0])), "b": ([0], np.array([-1.5]))}

    out = apply_level_offsets(x, offsets, NODE_INFO, [0])

    assert out[:, 0, 0].tolist() == [3.0, 3.0, 3.0, 3.0, 7.0, 7.0]
    assert out[:, 1, 0].tolist() == [0.5, 0.5, 0.5, 0.5, 0.5, 7.5]
    assert torch.equal(out[:, 0, 1], x[:, 0, 1])
    assert torch.equal(x, sequence())   # input not modified in place


def test_nodes_without_offset_are_unchanged() -> None:
    x = sequence()

    out = apply_level_offsets(x, {"a": ([0], np.array([2.0]))}, NODE_INFO, [0])

    assert torch.equal(out[:, 1], x[:, 1])
