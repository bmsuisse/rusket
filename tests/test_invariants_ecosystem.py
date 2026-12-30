"""Ecosystem edge-case & invariance tests (implicit, rectools, mlxtend, ranx, lenskit patterns)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse as sp

import rusket
from rusket import _rusket as _rust


def test_duplicate_interactions_and_noncanonical_csr() -> None:
    # Duplicate (0, 1) entries in unsorted COO should sum consistently across models.
    rows = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    cols = np.array([1, 0, 1, 0, 2, 3, 4, 3, 5], dtype=np.int32)
    vals = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    canonical = sp.csr_matrix((vals, (rows, cols)), shape=(4, 6))
    canonical.sum_duplicates()
    canonical.sort_indices()

    specs: list[tuple[type[Any], dict[str, Any]]] = [
        (rusket.ALS, {"factors": 4, "iterations": 5, "seed": 42}),
        (rusket.eALS, {"factors": 4, "iterations": 5, "seed": 42}),
        (rusket.BPR, {"factors": 4, "iterations": 5, "seed": 42}),
        (rusket.EASE, {"regularization": 1.0}),
        (rusket.RP3Beta, {"alpha": 0.8, "beta": 0.4}),
        (rusket.ItemKNN, {"method": "bm25", "k": 3}),
        (rusket.UserKNN, {"method": "bm25", "k": 3}),
        (rusket.ELSA, {"factors": 2, "iterations": 5, "seed": 42}),
        (rusket.SANSA, {"l2": 1.0, "density": 1.0, "target_nnz_per_row": 6}),
        (rusket.GFCF, {"factors": 2, "alpha": 0.5, "seed": 42}),
        (rusket.LightFM, {"factors": 4, "epochs": 10, "seed": 42}),
    ]
    for cls, kwargs in specs:
        m1 = cls(**kwargs).fit(canonical)
        raw_csr = sp.coo_matrix((vals, (rows, cols)), shape=(4, 6)).tocsr()
        raw_csr._has_canonical_format = False
        orig_data = raw_csr.data.copy()
        orig_indices = raw_csr.indices.copy()
        orig_indptr = raw_csr.indptr.copy()
        m2 = cls(**kwargs).fit(raw_csr)
        np.testing.assert_array_equal(raw_csr.data, orig_data)
        np.testing.assert_array_equal(raw_csr.indices, orig_indices)
        np.testing.assert_array_equal(raw_csr.indptr, orig_indptr)
        ids1, s1 = m1.recommend_items(0, n=3, exclude_seen=True)
        ids2, s2 = m2.recommend_items(0, n=3, exclude_seen=True)
        assert list(ids1) == list(ids2)
        np.testing.assert_allclose(s1, s2, rtol=1e-4, atol=1e-5)


def test_explicit_zero_weight_interactions_are_finite() -> None:
    csr = sp.csr_matrix(
        (
            np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32),
            ([0, 0, 1, 2, 2, 3], [0, 1, 0, 2, 3, 3]),
        ),
        shape=(4, 4),
    )
    for model in [
        rusket.ALS(factors=2, iterations=5, seed=7).fit(csr),
        rusket.EASE(regularization=1.0).fit(csr),
        rusket.RP3Beta(alpha=0.8, beta=0.4).fit(csr),
        rusket.ItemKNN(k=2).fit(csr),
    ]:
        _, scores = model.recommend_items(0, n=2, exclude_seen=False)
        assert np.all(np.isfinite(scores))


def test_cold_start_and_saturated_user_matrix() -> None:
    # User 0 has 0 interactions; User 1 consumed every item; Item 4 has 0 interactions.
    csr = sp.csr_matrix(
        (
            np.ones(6, dtype=np.float32),
            ([1, 1, 1, 1, 2, 2], [0, 1, 2, 3, 0, 1]),
        ),
        shape=(3, 5),
    )
    for model in [
        rusket.ALS(factors=2, iterations=5, seed=42).fit(csr),
        rusket.EASE(regularization=1.0).fit(csr),
        rusket.RP3Beta(alpha=0.8, beta=0.4).fit(csr),
        rusket.ItemKNN(k=3).fit(csr),
    ]:
        # Cold-start user returns finite scores or empty without crashing.
        _, s0 = model.recommend_items(0, n=3, exclude_seen=True)
        assert np.all(np.isfinite(s0))

        # User 1 has seen {0,1,2,3}; with exclude_seen=True none of those appear.
        ids1, s1 = model.recommend_items(1, n=3, exclude_seen=True)
        assert {0, 1, 2, 3}.isdisjoint({int(i) for i in ids1})
        assert np.all(np.isfinite(s1))


def test_deterministic_tie_breaking_on_constant_matrix() -> None:
    csr = sp.csr_matrix(np.ones((4, 6), dtype=np.float32))
    m1 = rusket.EASE(regularization=10.0).fit(csr)
    m2 = rusket.EASE(regularization=10.0).fit(csr)
    ids1, s1 = m1.recommend_items(0, n=4, exclude_seen=False)
    ids2, s2 = m2.recommend_items(0, n=4, exclude_seen=False)
    assert list(ids1) == list(ids2)
    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)


def test_large_id_sparseness_no_oom() -> None:
    # 50k users x 50k items with only 20 interactions.
    rows = np.arange(0, 20, dtype=np.int32) * 100
    cols = np.arange(0, 20, dtype=np.int32) * 100
    csr = sp.csr_matrix((np.ones(20, dtype=np.float32), (rows, cols)), shape=(50_000, 50_000))
    als = rusket.ALS(factors=4, iterations=2, seed=42).fit(csr)
    ids, scores = als.recommend_items(0, n=5, exclude_seen=True)
    assert len(ids) == 5
    assert np.all(np.isfinite(scores))


def test_ranking_metric_identities_no_duplicate_inflation() -> None:
    actual = [1, 2, 3]
    # Duplicate prediction of relevant item 1 MUST NOT inflate Precision, Recall, or NDCG!
    dup_pred = [1, 1, 1, 1, 1]
    assert _rust.precision_at_k(actual, dup_pred, 5) == pytest.approx(1.0 / 5.0)
    assert _rust.recall_at_k(actual, dup_pred, 5) == pytest.approx(1.0 / 3.0)
    assert _rust.hit_rate_at_k(actual, dup_pred, 5) == pytest.approx(1.0)
    assert _rust.ndcg_at_k(actual, dup_pred, 5) < 1.0

    # Perfect ranking identities
    assert _rust.ndcg_at_k(actual, [1, 2, 3, 4], 4) == pytest.approx(1.0)
    assert _rust.precision_at_k(actual, [1, 2, 3, 4], 3) == pytest.approx(1.0)
    assert _rust.recall_at_k(actual, [1, 2, 3, 4], 3) == pytest.approx(1.0)
    assert _rust.precision_at_k(actual, [1, 2, 3], 0) == 0.0
    assert _rust.recall_at_k(actual, [1, 2, 3], 0) == 0.0
    assert _rust.hit_rate_at_k(actual, [1, 2, 3], 0) == 0.0


def test_ease_woodbury_boundary_parity() -> None:
    rng = np.random.default_rng(7)
    x = (rng.random((8, 8)) < 0.4).astype(np.float32)
    csr_eq = sp.csr_matrix(x)
    # 7 users x 8 items triggers Woodbury; 8x8 triggers direct Cholesky.
    m_eq = rusket.EASE(regularization=2.0).fit(csr_eq)
    x_np = x.astype(np.float64)
    g = x_np.T @ x_np + 2.0 * np.eye(8)
    p = np.linalg.inv(g)
    b = -p / np.diag(p)[None, :]
    np.fill_diagonal(b, 0.0)
    np.testing.assert_allclose(m_eq.item_weights, b, rtol=1e-4, atol=1e-5)


def test_integer_id_portable_persistence_roundtrip(tmp_path: Path) -> None:
    seqs = [[100, 200, 300], [400, 500, 600]] * 5
    users = [10, 20] * 5
    contexts = [1, 2] * 5

    tr = rusket.NextItemTransition(window=4, first_item_weight=1.0).fit(seqs, users=users, contexts=contexts)
    tr_path = tmp_path / "tr_int.rusket"
    tr.save(tr_path)
    tr_loaded = rusket.load_model(tr_path)
    i1, s1 = tr.recommend_items([100, 200], n=2, user=10, context=1)
    i2, s2 = tr_loaded.recommend_items([100, 200], n=2, user=10, context=1)
    assert list(i1) == list(i2)
    np.testing.assert_allclose(s1, s2, rtol=1e-5, atol=1e-6)

    gru = rusket.GRU4Rec(factors=8, epochs=5, batch_size=4, seed=42).fit(seqs, users=users, contexts=contexts)
    gru_path = tmp_path / "gru_int.rusket"
    gru.save(gru_path)
    gru_loaded = rusket.load_model(gru_path)
    gi1, gs1 = gru.recommend_items([100], n=2, user=10, context=1)
    gi2, gs2 = gru_loaded.recommend_items([100], n=2, user=10, context=1)
    assert list(gi1) == list(gi2)
    np.testing.assert_allclose(gs1, gs2, rtol=1e-5, atol=1e-6)


def test_pca_large_mean_offset_f64_fallback() -> None:
    rng = np.random.default_rng(12)
    x = (rng.normal(scale=1.0, size=(200, 8)) + 1e5).astype(np.float32)
    pca = rusket.PCA(n_components=3, svd_solver="covariance").fit(x)
    z = pca.transform(x)
    assert np.all(np.isfinite(z))
    assert np.all(pca.explained_variance_ >= 0.0)


def test_basket_edge_cases_and_association_rules_zero_div() -> None:
    # Empty basket mixed with non-empty baskets & duplicate items within a basket.
    baskets = [[], ["milk", "bread", "milk"], ["milk", "bread"], ["eggs"]]
    fp = rusket.FPGrowth.from_transactions(baskets, min_support=0.5).mine(use_colnames=True)
    assert len(fp) > 0
    rules = rusket.association_rules(fp, num_itemsets=len(baskets), metric="confidence", min_threshold=0.5)
    if len(rules) > 0:
        assert np.all(np.isfinite(rules["lift"].to_numpy(dtype=np.float64)))
