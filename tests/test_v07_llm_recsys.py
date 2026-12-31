"""Comprehensive tests for rusket v0.7.0 LLM-ready RecSys features.

Covers:
1. EmbeddingAligner / align_embeddings / blend_embeddings (primal, dual, intercept
   invariance, weighting, NaN-safe cold blending, .rusket persistence).
2. SparsePrior & apply_prior on ItemKNN, RP3Beta, and CoVisitation (directed typed
   edges, DataFrame construction, row norms, metadata preservation, descending row
   order, ONNX export & parity, .rusket persistence keeping SparsePrior provenance).
3. Exact additive explain() identity and JSON serialization across ItemKNN, RP3Beta,
   CoVisitation, EASE (user_id & basket), ELSA, ALS, BPR, SVD, including top_k=0.
4. SemanticIDTokenizer stable TIGER IDs (incremental assign_unique_codes stability,
   assigned_count, get_assigned_code, suffix-tolerant decode, to_prefix_tokens,
   .rusket persistence preserving collision registry, stateless encode_unique).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp

import rusket
from rusket.export.alignment import EmbeddingAligner, align_embeddings, blend_embeddings
from rusket.export.semantic_ids import SemanticIDTokenizer, to_prefix_tokens
from rusket.recommenders.graph_prior import (
    FactorExplanation,
    ItemContribution,
    ScoreExplanation,
    SparsePrior,
)


def _numpy_weighted_ridge_f64(
    source: np.ndarray,
    target: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    regularization: float = 1.0,
    fit_intercept: bool = True,
    normalize_weights: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form weighted ridge reference solver in float64 matching Rust."""
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    n_samples, d_in = src.shape

    if weights is None:
        mask = np.ones(n_samples, dtype=bool)
        w = np.ones(n_samples, dtype=np.float64)
    else:
        raw_w = np.asarray(weights, dtype=np.float64)
        mask = raw_w > 0.0
        w = raw_w[mask].copy()
        if normalize_weights:
            w *= float(w.size) / float(np.sum(w))

    src_a = src[mask]
    tgt_a = tgt[mask]

    if fit_intercept:
        w_sum = float(np.sum(w))
        e_mean = (w[:, None] * src_a).sum(axis=0) / w_sum
        v_mean = (w[:, None] * tgt_a).sum(axis=0) / w_sum
    else:
        e_mean = np.zeros(d_in, dtype=np.float64)
        v_mean = np.zeros(tgt_a.shape[1], dtype=np.float64)

    sqrt_w = np.sqrt(w)[:, None]
    x = sqrt_w * (src_a - e_mean)
    y = sqrt_w * (tgt_a - v_mean)

    if d_in <= x.shape[0]:
        gram = x.T @ x + regularization * np.eye(d_in, dtype=np.float64)
        coef = np.linalg.solve(gram, x.T @ y)
    else:
        gram = x @ x.T + regularization * np.eye(x.shape[0], dtype=np.float64)
        coef = x.T @ np.linalg.solve(gram, y)

    bias = v_mean - e_mean @ coef if fit_intercept else np.zeros(tgt_a.shape[1], dtype=np.float64)
    return coef, bias


def _make_two_cluster_csr() -> sp.csr_matrix:
    """7 users x 6 items with disconnected clusters {0, 1, 2} and {3, 4, 5}.

    User 0 interacts only with item 0, so prior edge 0 -> 5 has zero CF baseline.
    """
    rows = [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6]
    cols = [0, 0, 1, 2, 0, 1, 2, 0, 1, 3, 4, 5, 3, 4, 5, 3, 4]
    vals = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((vals, (rows, cols)), shape=(7, 6))


def _make_weighted_csr() -> sp.csr_matrix:
    """Small weighted interaction matrix for explanation and factor tests."""
    rng = np.random.default_rng(123)
    dense = (rng.random((12, 10)) > 0.55).astype(np.float32)
    # Guarantee every user has at least two interactions.
    for u in range(dense.shape[0]):
        dense[u, u % dense.shape[1]] = 1.0
        dense[u, (u + 3) % dense.shape[1]] = 2.0
    return sp.csr_matrix(dense)


def _csr_to_dense(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, n_items: int) -> np.ndarray:
    out = np.zeros((n_items, n_items), dtype=np.float32)
    for r in range(n_items):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if s < e:
            np.add.at(out[r], indices[s:e], data[s:e])
    return out


def _assert_explanation_identity(exp: ScoreExplanation | FactorExplanation, expected_score: float) -> None:
    contrib_sum = sum(c.contribution for c in exp.contributions)
    assert exp.total_score == pytest.approx(exp.bias + contrib_sum + exp.residual, abs=1e-4)
    assert exp.total_score == pytest.approx(expected_score, abs=1e-4)
    payload = exp.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["item_id"] == exp.item_id
    assert decoded["total_score"] == pytest.approx(exp.total_score, abs=1e-6)


# ---------------------------------------------------------------------------
# 1. EmbeddingAligner / align_embeddings / blend_embeddings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples,d_in", [(24, 6), (8, 20)], ids=["primal_d_le_n", "dual_d_gt_n"])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_embedding_aligner_primal_dual_matches_numpy_f64(
    n_samples: int,
    d_in: int,
    fit_intercept: bool,
) -> None:
    rng = np.random.default_rng(7)
    d_out = 4
    sem = rng.normal(size=(n_samples, d_in)).astype(np.float32)
    true_w = rng.normal(size=(d_in, d_out)).astype(np.float32)
    true_b = rng.normal(size=(d_out,)).astype(np.float32)
    cf = (sem @ true_w + true_b + 0.05 * rng.normal(size=(n_samples, d_out))).astype(np.float32)
    weights = rng.uniform(0.1, 3.0, size=(n_samples,)).astype(np.float32)
    weights[0] = 0.0  # verify zero-weight exclusion matches reference

    reg = 2.5
    aligner = align_embeddings(
        sem,
        cf,
        weights=weights,
        regularization=reg,
        fit_intercept=fit_intercept,
        normalize_weights=True,
    )
    preds = aligner.transform(sem)
    assert preds.dtype == np.float32
    assert preds.shape == (n_samples, d_out)

    coef_ref, bias_ref = _numpy_weighted_ridge_f64(
        sem,
        cf,
        weights=weights,
        regularization=reg,
        fit_intercept=fit_intercept,
        normalize_weights=True,
    )
    expected = (sem.astype(np.float64) @ coef_ref + bias_ref).astype(np.float32)
    np.testing.assert_allclose(preds, expected, rtol=1e-4, atol=1e-4)


def test_embedding_aligner_primal_dual_boundary_equivalence() -> None:
    rng = np.random.default_rng(99)
    d_in, d_out = 10, 3
    sem = rng.normal(size=(d_in, d_in)).astype(np.float32)
    cf = rng.normal(size=(d_in, d_out)).astype(np.float32)
    query = rng.normal(size=(5, d_in)).astype(np.float32)

    # Exact primal boundary (n_eff == d_in) vs exact dual boundary (n_eff == d_in - 1).
    reg = 0.75
    a_primal = align_embeddings(sem, cf, regularization=reg)
    coef_p, bias_p = _numpy_weighted_ridge_f64(sem, cf, regularization=reg)
    np.testing.assert_allclose(
        a_primal.transform(query),
        (query.astype(np.float64) @ coef_p + bias_p).astype(np.float32),
        rtol=1e-4,
        atol=1e-4,
    )

    weights_drop_last = np.ones(d_in, dtype=np.float32)
    weights_drop_last[-1] = 0.0
    a_dual_masked = align_embeddings(sem, cf, weights=weights_drop_last, regularization=reg)
    a_dual_sliced = align_embeddings(sem[:-1], cf[:-1], regularization=reg)
    np.testing.assert_allclose(a_dual_masked.transform(query), a_dual_sliced.transform(query), rtol=1e-5, atol=1e-5)
    coef_d, bias_d = _numpy_weighted_ridge_f64(sem[:-1], cf[:-1], regularization=reg)
    np.testing.assert_allclose(
        a_dual_sliced.transform(query),
        (query.astype(np.float64) @ coef_d + bias_d).astype(np.float32),
        rtol=1e-4,
        atol=1e-4,
    )


def test_embedding_aligner_intercept_shift_invariance() -> None:
    rng = np.random.default_rng(11)
    sem = rng.normal(size=(16, 5)).astype(np.float32)
    cf = rng.normal(size=(16, 3)).astype(np.float32)
    sem_shift = np.array([10.0, -5.0, 3.0, 7.0, -2.0], dtype=np.float32)
    cf_shift = np.array([4.0, -8.0, 12.0], dtype=np.float32)

    base = align_embeddings(sem, cf, regularization=1.5, fit_intercept=True)
    shifted_sem = align_embeddings(sem + sem_shift, cf, regularization=1.5, fit_intercept=True)
    shifted_cf = align_embeddings(sem, cf + cf_shift, regularization=1.5, fit_intercept=True)

    probe = rng.normal(size=(6, 5)).astype(np.float32)
    base_pred = base.transform(probe)
    np.testing.assert_allclose(shifted_sem.transform(probe + sem_shift), base_pred, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(shifted_cf.transform(probe), base_pred + cf_shift, rtol=1e-4, atol=1e-4)


def test_embedding_aligner_weighted_ridge_high_weight_dominates() -> None:
    rng = np.random.default_rng(21)
    sem = rng.normal(size=(20, 4)).astype(np.float32)
    w_a = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5], [-0.5, 0.5]], dtype=np.float32)
    w_b = -w_a
    cf = np.empty((20, 2), dtype=np.float32)
    cf[:10] = sem[:10] @ w_a
    cf[10:] = sem[10:] @ w_b

    heavy_a = np.concatenate([np.full(10, 100.0, dtype=np.float32), np.full(10, 0.01, dtype=np.float32)])
    heavy_b = np.concatenate([np.full(10, 0.01, dtype=np.float32), np.full(10, 100.0, dtype=np.float32)])

    model_a = EmbeddingAligner(regularization=0.1, normalize_weights=False).fit(sem, cf, weights=heavy_a)
    model_b = EmbeddingAligner(regularization=0.1, normalize_weights=False).fit(sem, cf, weights=heavy_b)

    err_a_on_a = float(np.mean(np.square(model_a.transform(sem[:10]) - cf[:10])))
    err_a_on_b = float(np.mean(np.square(model_a.transform(sem[10:]) - cf[10:])))
    err_b_on_b = float(np.mean(np.square(model_b.transform(sem[10:]) - cf[10:])))
    assert err_a_on_a < 1e-4
    assert err_b_on_b < 1e-4
    assert err_a_on_a < err_a_on_b * 1e-3


def test_blend_embeddings_cold_nan_safe_and_monotonic_shrinkage() -> None:
    aligned = np.array(
        [
            [1.0, -2.0, 3.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    observed = np.array(
        [
            [np.nan, np.inf, -np.inf],
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
        ],
        dtype=np.float32,
    )
    counts = np.array([0.0, 1.0, 5.0, 20.0, 200.0], dtype=np.float32)

    blended = blend_embeddings(observed, aligned, counts, prior_strength=10.0)
    assert blended.dtype == np.float32
    assert np.all(np.isfinite(blended))
    np.testing.assert_allclose(blended[0], aligned[0], rtol=0.0, atol=0.0)

    # Monotonic convergence from aligned (0) toward observed (10) as count grows.
    warm_vals = blended[1:, 0]
    assert np.all(np.diff(warm_vals) > 0.0)
    expected_warm = 10.0 * counts[1:] / (counts[1:] + 10.0)
    np.testing.assert_allclose(warm_vals, expected_warm, rtol=1e-5, atol=1e-5)

    # Also verify EmbeddingAligner.blend() safely skips NaN/Inf on cold rows.
    rng = np.random.default_rng(5)
    sem = rng.normal(size=(5, 4)).astype(np.float32)
    cf = rng.normal(size=(5, 3)).astype(np.float32)
    aligner = align_embeddings(sem[1:], cf[1:], regularization=1.0)
    obs_with_nan = cf.copy()
    obs_with_nan[0] = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    b2 = aligner.blend(obs_with_nan, sem, counts, prior_strength=10.0)
    assert np.all(np.isfinite(b2))
    np.testing.assert_allclose(b2[0], aligner.transform(sem[:1])[0], rtol=1e-5, atol=1e-5)


def test_embedding_aligner_rusket_save_load_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    sem = rng.normal(size=(15, 6)).astype(np.float32)
    cf = rng.normal(size=(15, 4)).astype(np.float32)
    aligner = EmbeddingAligner(regularization=1.75, fit_intercept=True, normalize_weights=True)
    expected = aligner.fit_transform(sem, cf)

    save_path = tmp_path / "aligner.rusket"
    aligner.save(save_path)
    assert save_path.is_dir()

    loaded_generic = rusket.load_model(save_path)
    loaded_typed = EmbeddingAligner.load(save_path)
    assert isinstance(loaded_generic, EmbeddingAligner)
    assert isinstance(loaded_typed, EmbeddingAligner)
    assert loaded_generic.fitted is True
    assert loaded_typed.fitted is True
    np.testing.assert_allclose(loaded_generic.transform(sem), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loaded_typed.transform(sem), expected, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. SparsePrior + apply_prior
# ---------------------------------------------------------------------------


def test_sparse_prior_from_edges_dataframe_norms_and_validation() -> None:
    p_l1 = SparsePrior.from_edges(
        src=[0, 0, 1, 2],
        dst=[1, 2, 2, 0],
        weights=[1.0, 3.0, 2.0, 5.0],
        n_items=4,
        relations=["compatible_with", "substitute_for", "compatible_with", "accessory_of"],
        row_norm="l1",
    )
    assert p_l1.n_items == 4
    assert p_l1.nnz == 4
    assert p_l1.relation_names == ["accessory_of", "compatible_with", "substitute_for"]
    assert p_l1.relations_for_edge(0, 1) == ["compatible_with"]
    assert p_l1.relations_for_edge(0, 2) == ["substitute_for"]
    assert p_l1.relations_for_edge(1, 0) == []

    indptr, indices, data = p_l1.to_csr()
    assert indptr.dtype == np.int64
    assert indices.dtype == np.int32
    assert data.dtype == np.float32
    np.testing.assert_allclose(data[indptr[0] : indptr[1]].sum(), 1.0, atol=1e-6)

    p_none = SparsePrior.from_edges([0, 0], [1, 2], [1.0, 3.0], n_items=3, row_norm="none")
    _, _, d_none = p_none.to_csr()
    np.testing.assert_allclose(d_none, np.array([1.0, 3.0], dtype=np.float32), atol=1e-6)

    p_l2 = SparsePrior.from_edges([0, 0], [1, 2], [3.0, 4.0], n_items=3, row_norm="l2")
    _, _, d_l2 = p_l2.to_csr()
    np.testing.assert_allclose(np.linalg.norm(d_l2), 1.0, atol=1e-6)

    with pytest.raises(ValueError):
        SparsePrior.from_edges([0], [1], [1.0], n_items=2, row_norm="max")

    # Pandas DataFrame construction with explicit pd.Index columns for Python 3.10 ty.
    df = pd.DataFrame(
        [
            (0, 1, 2.0, "compatible_with"),
            (0, 2, 1.0, "used_with"),
            (0, 1, 1.0, "used_with"),
        ],
        columns=pd.Index(["src", "dst", "weight", "relation"]),
    )
    p_df = SparsePrior.from_dataframe(
        df,
        "src",
        "dst",
        "weight",
        relation_col="relation",
        n_items=4,
        row_norm="l1",
    )
    assert p_df.nnz == 2
    assert set(p_df.relations_for_edge(0, 1)) == {"compatible_with", "used_with"}
    assert p_df.relations_for_edge(0, 2) == ["used_with"]


def test_apply_prior_itemknn_rp3beta_covisit_and_rusket_roundtrip(tmp_path: Path) -> None:
    csr = _make_two_cluster_csr()
    prior = SparsePrior.from_edges(
        src=[0, 1],
        dst=[5, 5],
        weights=[10.0, 10.0],
        n_items=6,
        relations=["compatible_with", "compatible_with"],
        row_norm="l1",
    )

    # ItemKNN
    knn = rusket.ItemKNN(method="cosine", k=5).fit(csr)
    before_ids, _ = knn.recommend_items(0, n=3, exclude_seen=True)
    assert 5 not in set(map(int, before_ids))
    knn.apply_prior(prior, weight=0.85)
    after_ids, after_scores = knn.recommend_items(0, n=3, exclude_seen=True)
    assert int(after_ids[0]) == 5
    assert float(after_scores[0]) > 0.0

    knn_path = tmp_path / "knn_prior.rusket"
    knn.save(knn_path)
    knn_loaded = rusket.load_model(knn_path)
    assert isinstance(knn_loaded, rusket.ItemKNN)
    assert isinstance(knn_loaded._prior, SparsePrior)
    knn_exp = knn_loaded.explain(0, 5, top_k=5)
    assert isinstance(knn_exp, ScoreExplanation)
    assert any("compatible_with" in c.relations for c in knn_exp.contributions)
    knn_cand = knn_loaded.score_candidates(0, [5])
    _assert_explanation_identity(knn_exp, float(knn_cand[0]))

    # RP3Beta
    rp3 = rusket.RP3Beta(alpha=0.8, beta=0.4, top_k=6).fit(csr)
    before_rp3, _ = rp3.recommend_items(0, n=3, exclude_seen=True)
    assert 5 not in set(map(int, before_rp3))
    rp3.apply_prior(prior, weight=0.85)
    after_rp3, after_rp3_scores = rp3.recommend_items(0, n=3, exclude_seen=True)
    assert int(after_rp3[0]) == 5
    assert float(after_rp3_scores[0]) > 0.0

    rp3_path = tmp_path / "rp3_prior.rusket"
    rp3.save(rp3_path)
    rp3_loaded = rusket.load_model(rp3_path)
    assert isinstance(rp3_loaded, rusket.RP3Beta)
    assert isinstance(rp3_loaded._prior, SparsePrior)
    rp3_exp = rp3_loaded.explain(0, 5, top_k=5)
    assert isinstance(rp3_exp, ScoreExplanation)
    assert any("compatible_with" in c.relations for c in rp3_exp.contributions)
    rp3_cand = rp3_loaded.score_candidates(0, [5])
    _assert_explanation_identity(rp3_exp, float(rp3_cand[0]))

    # CoVisitation with metadata & descending row ordering check
    sessions = [[0, 1, 2], [0, 1, 2], [3, 4, 5], [3, 4, 5]]
    session_times = [[0.0, 10.0, 20.0], [100.0, 110.0, 120.0], [0.0, 10.0, 20.0], [100.0, 110.0, 120.0]]
    session_events = [
        ["view", "cart", "view"],
        ["view", "cart", "view"],
        ["view", "cart", "view"],
        ["view", "cart", "view"],
    ]
    cov = rusket.CoVisitation(
        top_k_neighbors=5,
        recency_half_life=3600.0,
        event_weights={("view", "cart"): 3.0},
    ).fit(sessions, session_times=session_times, session_events=session_events)
    before_cov, _ = cov.recommend_items([0], n=3, exclude_seen=True)
    assert 5 not in set(map(int, before_cov))

    cov.apply_prior(prior, weight=0.85)
    after_cov, _ = cov.recommend_items([0], n=3, exclude_seen=True)
    assert int(after_cov[0]) == 5

    # Verify metadata preserved inside Rust JSON state as well as Python attributes.
    assert cov.recency_half_life == pytest.approx(3600.0)
    assert cov.event_weights == {("view", "cart"): 3.0}
    raw_state: dict[str, Any] = json.loads(cov._rust_model.to_json_str())
    assert raw_state["recency_half_life"] == pytest.approx(3600.0)
    assert len(raw_state["event_weights"]) == 1

    # Verify descending score order within every CSR row after apply_prior.
    ip, ix, dt, n_items = cov._rust_model.csr()
    for r in range(int(n_items)):
        row_scores = np.asarray(dt[ip[r] : ip[r + 1]], dtype=np.float32)
        assert np.all(row_scores[:-1] >= row_scores[1:])

    cov_path = tmp_path / "cov_prior.rusket"
    cov.save(cov_path)
    cov_loaded = rusket.load_model(cov_path)
    assert isinstance(cov_loaded, rusket.CoVisitation)
    assert isinstance(cov_loaded._prior, SparsePrior)
    cov_exp = cov_loaded.explain([0], 5, top_k=5)
    assert isinstance(cov_exp, ScoreExplanation)
    assert any("compatible_with" in c.relations for c in cov_exp.contributions)
    cov_cand = cov_loaded.score_candidates([0], [5])
    _assert_explanation_identity(cov_exp, float(cov_cand[0]))


def test_apply_prior_onnx_export_and_parity(tmp_path: Path) -> None:
    csr = _make_two_cluster_csr()
    dense_x = csr.toarray().astype(np.float32)
    prior = SparsePrior.from_edges([0, 1], [5, 4], [2.0, 1.0], n_items=6, relations=["compatible_with", "used_with"])

    knn = rusket.ItemKNN(method="cosine", k=5).fit(csr).apply_prior(prior, weight=0.6)
    rp3 = rusket.RP3Beta(alpha=0.8, beta=0.4, top_k=6).fit(csr).apply_prior(prior, weight=0.6)

    knn_onnx = tmp_path / "itemknn_prior.onnx"
    rp3_onnx = tmp_path / "rp3beta_prior.onnx"
    knn.export_onnx(knn_onnx)
    rp3.export_onnx(rp3_onnx)
    assert knn_onnx.is_file() and knn_onnx.stat().st_size > 0
    assert rp3_onnx.is_file() and rp3_onnx.stat().st_size > 0

    pytest.importorskip("onnxruntime")

    assert knn.w_indptr is not None and knn.w_indices is not None and knn.w_data is not None
    w_knn = _csr_to_dense(knn.w_indptr, knn.w_indices, knn.w_data, 6)
    out_knn = rusket.OnnxSession(knn_onnx).run({"user_history": dense_x})[0]
    np.testing.assert_allclose(out_knn, dense_x @ w_knn, rtol=1e-4, atol=1e-5)

    w_rp3 = _csr_to_dense(
        np.asarray(rp3.w_indptr, dtype=np.int64),
        np.asarray(rp3.w_indices, dtype=np.int32),
        np.asarray(rp3.w_data, dtype=np.float32),
        6,
    )
    out_rp3 = rusket.OnnxSession(rp3_onnx).run({"user_history": dense_x})[0]
    np.testing.assert_allclose(out_rp3, dense_x @ w_rp3, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. explain() exact additive identity + JSON serialization
# ---------------------------------------------------------------------------


def test_explain_additive_identity_all_models() -> None:
    csr = _make_weighted_csr()
    n_items = int(csr.shape[1]) if csr.shape is not None else 0
    prior = SparsePrior.from_edges(
        src=[0, 3],
        dst=[1, 4],
        weights=[1.0, 2.0],
        n_items=n_items,
        relations=["compatible_with", "substitute_for"],
        row_norm="l1",
    )

    # Item-item models (user_id + basket + top_k=0)
    knn = rusket.ItemKNN(method="cosine", k=8).fit(csr).apply_prior(prior, weight=0.4)
    rp3 = rusket.RP3Beta(alpha=0.8, beta=0.4, top_k=8).fit(csr).apply_prior(prior, weight=0.4)
    ease = rusket.EASE(regularization=10.0).fit(csr)

    for model in (knn, rp3, ease):
        target = 1
        cand_score = float(model.score_candidates(0, [target])[0])
        exp = model.explain(0, target, top_k=3)
        assert isinstance(exp, ScoreExplanation)
        assert len(exp.contributions) <= 3
        _assert_explanation_identity(exp, cand_score)

        if model is not ease:
            assert all(isinstance(c, ItemContribution) for c in exp.contributions)
            full_exp = model.explain(0, target, top_k=n_items)
            assert any("compatible_with" in c.relations for c in full_exp.contributions)

        # top_k=0 leaves full score in bias + residual
        exp_zero = model.explain(0, target, top_k=0)
        assert exp_zero.contributions == ()
        _assert_explanation_identity(exp_zero, cand_score)
        assert exp_zero.residual == pytest.approx(cand_score - exp_zero.bias, abs=1e-4)

        # Basket mode with explicit weights
        basket_items = [0, 3]
        basket_weights = [1.5, 0.5]
        b_exp = model.explain(basket_items, 4, top_k=2, weights=basket_weights)
        assert isinstance(b_exp, ScoreExplanation)
        if isinstance(model, rusket.EASE):
            expected_basket = float(np.asarray(basket_weights, dtype=np.float32) @ model.item_weights[basket_items, 4])
        else:
            b_ids, b_scores = model.recommend_from_items(
                basket_items, n=n_items, exclude_seen=False, weights=basket_weights
            )
            pos = np.where(b_ids == 4)[0]
            expected_basket = float(b_scores[pos[0]]) if pos.size else 0.0
        _assert_explanation_identity(b_exp, expected_basket)

    # CoVisitation (session history + prior provenance + top_k=0)
    sessions = [[0, 1, 2, 4], [0, 3, 4], [1, 2, 4], [3, 4, 5]]
    cov_prior = SparsePrior.from_edges([0], [4], [5.0], n_items=6, relations=["compatible_with"])
    cov = rusket.CoVisitation(top_k_neighbors=5).fit(sessions).apply_prior(cov_prior, weight=0.5)
    cov_score = float(cov.score_candidates([0, 3], [4])[0])
    cov_exp = cov.explain([0, 3], 4, top_k=1)
    assert isinstance(cov_exp, ScoreExplanation)
    assert len(cov_exp.contributions) == 1
    _assert_explanation_identity(cov_exp, cov_score)
    cov_full = cov.explain([0, 3], 4, top_k=5)
    assert any("compatible_with" in c.relations for c in cov_full.contributions)
    cov_zero = cov.explain([0, 3], 4, top_k=0)
    assert cov_zero.contributions == ()
    assert cov_zero.residual == pytest.approx(cov_score, abs=1e-4)

    # Factor models (ELSA, ALS biased, BPR, SVD) + top_k=0
    elsa = rusket.ELSA(factors=6, iterations=5, seed=7).fit(csr)
    als = rusket.ALS(factors=6, iterations=5, use_biases=True, seed=7).fit(csr)
    bpr = rusket.BPR(factors=6, iterations=10, seed=7).fit(csr)
    svd = rusket.SVD(factors=6, iterations=10, seed=7).fit(csr)

    for factor_model in (elsa, als, bpr, svd):
        target = 0  # interacted by user 0 so ELSA diagonal bias is non-zero
        expected = float(factor_model.score_candidates(0, [target])[0])
        exp = factor_model.explain(0, target, top_k=3)
        assert isinstance(exp, FactorExplanation)
        assert len(exp.contributions) == 3
        _assert_explanation_identity(exp, expected)

        exp_zero = factor_model.explain(0, target, top_k=0)
        assert exp_zero.contributions == ()
        _assert_explanation_identity(exp_zero, expected)
        assert exp_zero.residual == pytest.approx(expected - exp_zero.bias, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. SemanticIDTokenizer stable TIGER IDs
# ---------------------------------------------------------------------------


def test_semantic_id_tokenizer_stable_assignments_and_decode(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Small codebook (2 x 2 = 4 cells) forces collisions across 10 vectors.
    batch1_emb = rng.normal(size=(10, 8)).astype(np.float32)
    batch1_keys = [f"sku_{i}" for i in range(10)]

    tok = SemanticIDTokenizer(n_levels=2, codebook_size=2, max_iter=10, projected=True, seed=42).fit(batch1_emb)
    codes1 = tok.assign_unique_codes(batch1_keys, batch1_emb)
    assert codes1.shape == (10, 3)
    assert codes1.dtype == np.int32
    assert tok.assigned_count == 10
    assert len({tuple(row) for row in codes1.tolist()}) == 10
    assert tok.get_assigned_code("unknown_sku") is None

    # Save baseline copy before incremental batch 2 containing duplicates & changed vector for sku_0.
    original_map = {k: tok.get_assigned_code(k) for k in batch1_keys}
    for _k, c in original_map.items():
        assert c is not None
        assert c.shape == (3,)

    batch2_keys = ["sku_0", "sku_dup_0", "sku_dup_1", "sku_new_0"]
    batch2_emb = np.vstack(
        [
            rng.normal(size=(1, 8)).astype(np.float32),  # changed vector for existing sku_0
            batch1_emb[0:1],  # exact duplicate of sku_0
            batch1_emb[1:2],  # exact duplicate of sku_1
            batch1_emb[0:1],  # second duplicate of sku_0
        ]
    )
    codes2 = tok.assign_unique_codes(batch2_keys, batch2_emb)
    assert codes2.shape == (4, 3)
    assert tok.assigned_count == 13

    # Existing keys never drift even when re-submitted with different vectors.
    for idx, k in enumerate(batch1_keys):
        orig = original_map[k]
        curr = tok.get_assigned_code(k)
        assert orig is not None and curr is not None
        np.testing.assert_array_equal(curr, orig)
        np.testing.assert_array_equal(codes1[idx], curr)
    orig_0 = original_map["sku_0"]
    assert orig_0 is not None
    np.testing.assert_array_equal(codes2[0], orig_0)

    # Colliding new SKUs share the base prefix and receive strictly incremented suffixes.
    np.testing.assert_array_equal(codes2[1, :2], orig_0[:2])
    np.testing.assert_array_equal(codes2[3, :2], orig_0[:2])
    assert int(codes2[1, 2]) > int(orig_0[2])
    assert int(codes2[3, 2]) > int(codes2[1, 2])

    all_keys = batch1_keys + ["sku_dup_0", "sku_dup_1", "sku_new_0"]
    all_codes: list[tuple[int, ...]] = []
    for k in all_keys:
        code = tok.get_assigned_code(k)
        assert code is not None
        all_codes.append(tuple(int(x) for x in code.tolist()))
    assert len(all_codes) == len(set(all_codes)) == 13

    # Suffix-tolerant decode works identically with (n, n_levels) and (n, n_levels + 1).
    dec_full = tok.decode(codes1)
    dec_base = tok.decode(codes1[:, :2])
    assert dec_full.shape == batch1_emb.shape
    np.testing.assert_allclose(dec_full, dec_base, rtol=1e-6, atol=1e-6)

    # to_prefix_tokens standalone & method with include_suffix=False / True.
    sample = np.array([[1, 0, 2], [0, 1, 0]], dtype=np.int32)
    expected_no_suf = [["t_0_1", "t_1_1_0"], ["t_0_0", "t_1_0_1"]]
    expected_with_suf = [["t_0_1", "t_1_1_0", "t_s_1_0_2"], ["t_0_0", "t_1_0_1", "t_s_0_1_0"]]
    assert to_prefix_tokens(sample, n_levels=2, prefix="t", include_suffix=False) == expected_no_suf
    assert tok.to_prefix_tokens(sample, prefix="t", include_suffix=False) == expected_no_suf
    assert to_prefix_tokens(sample, n_levels=2, prefix="t", include_suffix=True) == expected_with_suf
    assert tok.to_prefix_tokens(sample, prefix="t", include_suffix=True) == expected_with_suf

    # .rusket save/load round-trip preserves registry & suffix counter continuity.
    save_path = tmp_path / "sid_tokenizer.rusket"
    tok.save(save_path)
    loaded = rusket.load_model(save_path)
    assert isinstance(loaded, SemanticIDTokenizer)
    assert loaded.assigned_count == tok.assigned_count
    for k in all_keys:
        c_before = tok.get_assigned_code(k)
        c_after = loaded.get_assigned_code(k)
        assert c_before is not None and c_after is not None
        np.testing.assert_array_equal(c_after, c_before)

    post_code = loaded.assign_unique_codes(["sku_after_reload"], batch1_emb[0:1])
    np.testing.assert_array_equal(post_code[0, :2], orig_0[:2])
    assert int(post_code[0, 2]) > int(codes2[3, 2])
    assert loaded.assigned_count == 14

    # Stateless encode_unique() remains deterministic and does not mutate the registry.
    count_before = loaded.assigned_count
    u1 = loaded.encode_unique(batch1_emb)
    u2 = loaded.encode_unique(batch1_emb)
    assert u1.shape == (10, 3)
    assert len({tuple(r) for r in u1.tolist()}) == 10
    np.testing.assert_array_equal(u1, u2)
    assert loaded.assigned_count == count_before
