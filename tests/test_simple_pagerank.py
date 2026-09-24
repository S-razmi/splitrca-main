from __future__ import annotations

import numpy as np
import pytest

from model.simple_pagerank import SimplePageRankConfig, personalized_pagerank


def test_personalized_pagerank_uses_topology_and_preserves_probability_mass() -> None:
    adjacency = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    evidence = np.asarray([1.0, 0.0, 0.0])
    present = np.asarray([True, True, True])

    ranks = personalized_pagerank(
        adjacency,
        evidence,
        present,
        SimplePageRankConfig(alpha=0.85),
    )

    assert ranks.sum() == pytest.approx(1.0)
    assert ranks[1] > 0.0
    assert ranks[2] > 0.0


def test_personalized_pagerank_excludes_absent_nodes() -> None:
    adjacency = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    evidence = np.asarray([1.0, 4.0])
    present = np.asarray([True, False])

    with pytest.raises(ValueError, match="no topology edges"):
        personalized_pagerank(
            adjacency,
            evidence,
            present,
            SimplePageRankConfig(alpha=0.85),
        )


def test_pagerank_configuration_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError, match="alpha must be"):
        SimplePageRankConfig(alpha=1.0)
