"""Tests for SOTA graph and linear autoencoder recommenders (RP3Beta, ELSA, SANSA, GF-CF)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse as sp

from rusket import _rusket as _rust
from rusket.recommenders.elsa import ELSA
from rusket.recommenders.gfcf import GFCF
from rusket.recommenders.rp3beta import RP3Beta
from rusket.recommenders.sansa import SANSA


def _clustered_interactions() -> sp.csr_matrix:
    """Two clean clusters: users 0..3 prefer items 0..3; users 4..7 prefer items 4..7."""
    rows = np.array(
        [
            0,
            0,
            0,
            1,
            1,
            1,
            2,
            2,
            2,
            3,
            3,
            3,
            4,
            4,
            4,
            5,
            5,
            5,
            6,
            6,
            6,
            7,
            7,
            7,
        ],
        dtype=np.int32,
    )
    cols = np.array(
        [
            0,
            1,
            2,
            0,
            1,
            3,
            0,
            2,
            3,
            1,
            2,
            3,
            4,
            5,
            6,
            4,
            5,
            7,
            4,
            6,
            7,
            5,
            6,
            7,
        ],
        dtype=np.int32,
    )
    vals = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((vals, (rows, cols)), shape=(8, 8))


@pytest.mark.parametrize(
    ("cls", "rust_fn", "kwargs", "expected_peer"),
    [
        (RP3Beta, "rp3beta_fit", {"alpha": 0.85, "beta": 0.4, "top_k": 10}, 3),
        (ELSA, "elsa_fit", {"factors": 4, "iterations": 200, "learning_rate": 0.02, "batch_size": 8, "seed": 42}, 3),
        (SANSA, "sansa_fit", {"l2": 1.0, "density": 1.0, "target_nnz_per_row": 8, "refinement_steps": 4}, 3),
        (GFCF, "gfcf_fit", {"factors": 2, "alpha": 0.5, "n_iter": 2, "seed": 42}, 3),
    ],
)
def test_sota_recommender_clusters_and_api(
    cls: type,
    rust_fn: str,
    kwargs: dict,
    expected_peer: int,
) -> None:
    if not hasattr(_rust, rust_fn):
        pytest.skip(f"PyO3 binding _rusket.{rust_fn} is not wired yet")

    mat = _clustered_interactions()
    model = cls(**kwargs)
    assert not model.fitted
    with pytest.raises(RuntimeError, match="not been fitted"):
        model.recommend_items(0, n=3)

    fitted = model.fit(mat)
    assert fitted is model
    assert model.fitted

    with pytest.raises(RuntimeError, match="already fitted"):
        model.fit(mat)

    ids, scores = model.recommend_items(0, n=3, exclude_seen=True)
    assert ids[0] == expected_peer
    assert np.all(np.isfinite(scores))
    seen = set(mat.getrow(0).indices.tolist())
    assert seen.isdisjoint(set(ids.tolist()))

    with pytest.raises(ValueError, match="out of bounds"):
        model.recommend_items(99, n=3)

    batch_ids, batch_scores = model.recommend_batch([0, 4], n=2, exclude_seen=True)
    assert len(batch_ids) == 2
    assert len(batch_scores) == 2
    assert batch_ids[0][0] == 3
    assert batch_ids[1][0] == 7

    sim_ids, sim_scores = model.similar_items(0, n=3)
    assert len(sim_ids) == 3
    assert 0 not in sim_ids.tolist()
    if cls is ELSA:
        assert sum(1 for i in sim_ids if 1 <= int(i) <= 3) >= 2
    else:
        assert all(1 <= int(i) <= 3 for i in sim_ids)
    assert np.all(np.isfinite(sim_scores))

    with pytest.raises(ValueError, match="out of bounds"):
        model.similar_items(99, n=3)


def test_sota_recommender_repr_and_unfitted_guards() -> None:
    models = [
        RP3Beta(alpha=0.8, beta=0.3, top_k=50),
        ELSA(factors=16, iterations=3, learning_rate=0.02, batch_size=128, seed=7),
        SANSA(l2=50.0, density=0.05, target_nnz_per_row=32, refinement_steps=2),
        GFCF(factors=16, alpha=0.6, n_iter=3, seed=11),
    ]
    for m in models:
        text = repr(m)
        assert type(m).__name__ in text
        with pytest.raises(ValueError, match="No interactions provided"):
            m.fit()
        with pytest.raises(RuntimeError, match="not been fitted"):
            m.similar_items(0, n=3)
        with pytest.raises(RuntimeError, match="not been fitted"):
            m.recommend_batch([0, 1], n=3)
