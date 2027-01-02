"""Contract tests for ImplicitRecommender scoring, ranking, similarity, and explanation."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

import rusket
from rusket.model import ImplicitRecommender


class MinimalImplicit(ImplicitRecommender):
    """Minimal concrete ImplicitRecommender implementing only required abstract methods."""

    def fit(self, interactions: Any = None) -> MinimalImplicit:
        self.fitted = True
        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0, 2], dtype=np.int32), np.array([1.5, 0.75], dtype=np.float32)


def make_factor_model() -> rusket.ALS:
    user_factors = np.array(
        [
            [1.0, 2.0, -1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    item_factors = np.array(
        [
            [1.0, 0.0, 0.0],  # u0 dot = 1.0
            [0.0, 0.5, 0.0],  # u0 dot = 1.0 (tie with 0 before biases)
            [0.5, 1.0, -0.5],  # u0 dot = 3.0
            [0.0, 0.0, 1.0],  # u0 dot = -1.0
        ],
        dtype=np.float32,
    )
    return rusket.ALS.from_factors(
        user_factors,
        item_factors,
        user_labels=["u0", "u1"],
        item_labels=["alpha", "beta", "gamma", "delta"],
        global_bias=0.5,
        user_biases=np.array([0.2, -0.1], dtype=np.float32),
        item_biases=np.array([0.1, 0.1, -0.2, 0.0], dtype=np.float32),
    )


def test_implicit_recommender_abstract_and_base_defaults() -> None:
    """ImplicitRecommender is abstract; minimal subclass gets base predict and NotImplementedError defaults."""
    assert issubclass(rusket.ALS, ImplicitRecommender)
    with pytest.raises(TypeError):
        ImplicitRecommender()  # type: ignore[abstract]  # ty: ignore[abstract-class-instantiation]

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        MinimalImplicit(bad_kwarg=1)

    model = MinimalImplicit()
    assert model.fitted is False

    with pytest.raises(NotImplementedError):
        model.recommend_users(0, n=5)
    with pytest.raises(NotImplementedError):
        _ = model.item_factors
    with pytest.raises(NotImplementedError):
        _ = model.user_factors
    with pytest.raises(NotImplementedError):
        _ = model.item_embeddings

    # Before fitting, scoring methods fail with RuntimeError
    with pytest.raises(RuntimeError):
        model.score_candidates(0, [0])
    with pytest.raises(RuntimeError):
        model.rank_candidates(0, [0])
    with pytest.raises(RuntimeError):
        model.recommend_from_items([0])
    with pytest.raises(RuntimeError):
        model.explain(0, 0)

    # After fitting, methods requiring factors raise NotImplementedError on minimal subclass
    model.fit()
    assert model.fitted is True
    assert model.predict(0, 0) == pytest.approx(1.5)
    assert model.predict(0, 2) == pytest.approx(0.75)
    assert model.predict(0, 1) == pytest.approx(0.0)

    with pytest.raises(NotImplementedError):
        model.score_candidates(0, [0])
    with pytest.raises(NotImplementedError):
        model.recommend_from_items([0])
    with pytest.raises(NotImplementedError):
        model.explain(0, 0)


def test_item_embeddings_and_predict_match_factors() -> None:
    """item_embeddings aliases item_factors and predict matches exact factor+bias score."""
    model = make_factor_model()
    np.testing.assert_allclose(model.item_embeddings, model.item_factors)

    # u0 on item 2: dot = 0.5 + 2.0 + 0.5 = 3.0; biases = 0.5 + 0.2 - 0.2 = 0.5 -> 3.5
    assert model.predict(0, 2) == pytest.approx(3.5, abs=1e-5)
    # u1 on item 3: dot = 1.0; biases = 0.5 - 0.1 + 0.0 = 0.4 -> 1.4
    assert model.predict(1, 3) == pytest.approx(1.4, abs=1e-5)


def test_score_candidates_exact_duplicates_and_validation() -> None:
    """score_candidates preserves order and duplicates, includes biases, and validates inputs."""
    model = make_factor_model()
    # u0: item0 = 1.0 + 0.8 = 1.8; item1 = 1.0 + 0.8 = 1.8; item2 = 3.0 + 0.5 = 3.5; item3 = -1.0 + 0.7 = -0.3
    scores = model.score_candidates(0, [2, 0, 2, 3, 1])
    assert scores.dtype == np.float32
    np.testing.assert_allclose(scores, np.array([3.5, 1.8, 3.5, -0.3, 1.8], dtype=np.float32), atol=1e-5)

    empty = model.score_candidates(0, [])
    assert empty.dtype == np.float32
    assert empty.size == 0

    for bad_uid in (-1, 2, True, 0.5, "0"):
        with pytest.raises(ValueError):
            model.score_candidates(cast(Any, bad_uid), [0])

    for bad_cids in (None, "01", {0, 1}, {0: 1}, np.array([[0, 1]]), [True], [0.5], [-1], [4]):
        with pytest.raises(ValueError):
            model.score_candidates(0, bad_cids)

    unfitted = rusket.ALS(factors=2, use_cuda=False)
    with pytest.raises(RuntimeError):
        unfitted.score_candidates(0, [0])


def test_rank_candidates_ordering_tie_breaking_and_limits() -> None:
    """rank_candidates sorts descending by score with ascending item-ID tie breaking."""
    model = make_factor_model()
    # For u0: item2=3.5, item0=1.8, item1=1.8 (tie -> 0 before 1), item3=-0.3
    ids, scores = model.rank_candidates(0, [3, 1, 0, 2])
    assert ids.dtype == np.int32
    assert scores.dtype == np.float32
    assert ids.tolist() == [2, 0, 1, 3]
    np.testing.assert_allclose(scores, np.array([3.5, 1.8, 1.8, -0.3], dtype=np.float32), atol=1e-5)

    top2_ids, top2_scores = model.rank_candidates(0, [3, 1, 0, 2], n=2)
    assert top2_ids.tolist() == [2, 0]
    np.testing.assert_allclose(top2_scores, np.array([3.5, 1.8], dtype=np.float32), atol=1e-5)

    zero_ids, zero_scores = model.rank_candidates(0, [0, 1], n=0)
    assert zero_ids.size == 0 and zero_scores.size == 0

    empty_ids, empty_scores = model.rank_candidates(0, [], n=5)
    assert empty_ids.size == 0 and empty_scores.size == 0

    for bad_n in (-1, True, 1.5):
        with pytest.raises(ValueError):
            model.rank_candidates(0, [0, 1], n=cast(Any, bad_n))


def test_recommend_from_items_weights_active_items_and_edges() -> None:
    """recommend_from_items computes weighted query scores, handles duplicates, active_items, and edges."""
    item_factors = np.array(
        [
            [1.0, 0.0],  # 0
            [0.0, 1.0],  # 1
            [0.9, 0.1],  # 2: close to 0
            [0.1, 0.9],  # 3: close to 1
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(user_factors, item_factors)

    # Duplicate items without weights are deduplicated (weight 1 each -> q = [0.5, 0.5])
    ids_dup, scores_dup = model.recommend_from_items([0, 0, 1], n=4, exclude_seen=True)
    ids_uniq, scores_uniq = model.recommend_from_items([0, 1], n=4, exclude_seen=True)
    assert ids_dup.tolist() == ids_uniq.tolist() == [2, 3]
    np.testing.assert_allclose(scores_dup, scores_uniq, atol=1e-6)
    np.testing.assert_allclose(scores_dup, np.array([0.5, 0.5], dtype=np.float32), atol=1e-6)

    # With explicit weights, duplicates are summed: item 0 gets weight 3.0, item 1 gets weight 1.0 -> q = [0.75, 0.25]
    ids_w, scores_w = model.recommend_from_items([0, 0, 1], n=4, exclude_seen=True, weights=[1.0, 2.0, 1.0])
    assert ids_w.tolist() == [2, 3]
    # item2: 0.75*0.9 + 0.25*0.1 = 0.70; item3: 0.75*0.1 + 0.25*0.9 = 0.30
    np.testing.assert_allclose(scores_w, np.array([0.70, 0.30], dtype=np.float32), atol=1e-6)

    # exclude_seen=False includes seed items
    ids_inc, _ = model.recommend_from_items([0], n=4, exclude_seen=False)
    assert ids_inc[0] == 0

    # active_items restricts output
    ids_act, _ = model.recommend_from_items([0], n=4, exclude_seen=True, active_items=[3])
    assert ids_act.tolist() == [3]

    # Edge cases returning empty arrays
    for args in (
        ([], 4, None, None),
        ([0], 0, None, None),
        ([0], 4, None, []),
        ([0, 1], 4, [0.0, 0.0], None),
        ([0, 0], 4, [1.0, -1.0], None),
    ):
        items_arg, n_arg, w_arg, act_arg = args
        e_ids, e_scores = model.recommend_from_items(items_arg, n=n_arg, weights=w_arg, active_items=act_arg)
        assert e_ids.dtype == np.int32 and e_ids.size == 0
        assert e_scores.dtype == np.float32 and e_scores.size == 0

    # Validation errors
    with pytest.raises(ValueError):
        model.recommend_from_items([0], n=-1)
    for bad_weights in ([1.0, 2.0], [math.nan], [math.inf], [True], "1", {1.0}):
        with pytest.raises(ValueError):
            model.recommend_from_items([0], weights=bad_weights)
    for bad_active in ("01", np.array([[0, 1]]), [True], [0.5], [-1], [4]):
        with pytest.raises(ValueError):
            model.recommend_from_items([0], active_items=bad_active)


def test_similar_items_and_similar_items_batch_padding() -> None:
    """similar_items and similar_items_batch compute cosine neighbors and pad missing slots."""
    item_factors = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(user_factors, item_factors)

    s_ids, s_scores = model.similar_items(0, n=5)
    assert s_ids.tolist() == [1, 2]
    np.testing.assert_allclose(s_scores, np.array([0.8, 0.0], dtype=np.float32), atol=1e-6)

    # Active items filter
    sa_ids, sa_scores = model.similar_items(0, n=5, active_items=[2])
    assert sa_ids.tolist() == [2]
    np.testing.assert_allclose(sa_scores, np.array([0.0], dtype=np.float32), atol=1e-6)

    # Batch asks for n=4 neighbors when only 2 exist -> last 2 columns padded with -1 and -inf
    b_ids, b_scores = model.similar_items_batch([0, 2], n=4)
    assert b_ids.shape == (2, 4) and b_ids.dtype == np.int32
    assert b_scores.shape == (2, 4) and b_scores.dtype == np.float32
    assert b_ids[0].tolist() == [1, 2, -1, -1]
    assert b_ids[1].tolist() == [1, 0, -1, -1]
    np.testing.assert_allclose(b_scores[0, :2], np.array([0.8, 0.0], dtype=np.float32), atol=1e-6)
    assert bool(np.all(np.isneginf(b_scores[0, 2:])))
    np.testing.assert_allclose(b_scores[1, :2], np.array([0.6, 0.0], dtype=np.float32), atol=1e-6)
    assert bool(np.all(np.isneginf(b_scores[1, 2:])))

    # Edge cases: empty query, n=0, empty active_items
    e_ids, e_scores = model.similar_items_batch([], n=3)
    assert e_ids.shape == (0, 3) and e_scores.shape == (0, 3)

    z_ids, z_scores = model.similar_items_batch([0, 1], n=0)
    assert z_ids.shape == (2, 0) and z_scores.shape == (2, 0)

    na_ids, na_scores = model.similar_items_batch([0], n=2, active_items=[])
    assert na_ids.tolist() == [[-1, -1]]
    assert bool(np.all(np.isneginf(na_scores)))

    with pytest.raises(ValueError):
        model.similar_items_batch([0], n=-1)


def test_explain_additive_decomposition_and_validation() -> None:
    """explain returns an exact additive FactorExplanation sorted by absolute contribution."""
    model = make_factor_model()
    # u0 = [1.0, 2.0, -1.0], item2 = [0.5, 1.0, -0.5]
    # factor products: f0 = 0.5, f1 = 2.0, f2 = 0.5; bias = 0.5 + 0.2 - 0.2 = 0.5; total = 3.5
    exp_all = model.explain(0, 2, top_k=5)
    assert isinstance(exp_all, rusket.FactorExplanation)
    assert exp_all.item_id == 2
    assert exp_all.item_label == "gamma"
    assert exp_all.bias == pytest.approx(0.5, abs=1e-5)
    assert exp_all.total_score == pytest.approx(3.5, abs=1e-5)
    assert exp_all.residual == pytest.approx(0.0, abs=1e-5)
    assert len(exp_all.contributions) == 3
    assert exp_all.contributions[0].factor_index == 1
    assert exp_all.contributions[0].contribution == pytest.approx(2.0, abs=1e-5)
    recon = exp_all.bias + sum(c.contribution for c in exp_all.contributions) + exp_all.residual
    assert recon == pytest.approx(exp_all.total_score, abs=1e-5)

    # Truncating to top_k=1 places remaining factors into residual
    exp_top1 = model.explain(0, 2, top_k=1)
    assert len(exp_top1.contributions) == 1
    assert exp_top1.contributions[0].factor_index == 1
    assert exp_top1.residual == pytest.approx(1.0, abs=1e-5)
    assert exp_top1.bias + exp_top1.contributions[0].contribution + exp_top1.residual == pytest.approx(
        exp_top1.total_score, abs=1e-5
    )

    # top_k=0 puts entire factor dot product into residual
    exp_zero = model.explain(0, 2, top_k=0)
    assert len(exp_zero.contributions) == 0
    assert exp_zero.residual == pytest.approx(3.0, abs=1e-5)

    # Validation errors
    for bad_u in (True, "u0", -1, 2):
        with pytest.raises(ValueError):
            model.explain(bad_u, 0)
    for bad_i in (True, "alpha", -1, 4):
        with pytest.raises(ValueError):
            model.explain(0, cast(Any, bad_i))
    for bad_k in (-1, True, 1.5):
        with pytest.raises(ValueError):
            model.explain(0, 0, top_k=cast(Any, bad_k))
