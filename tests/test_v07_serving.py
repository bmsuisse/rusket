"""Unified v0.7.0 serving contract, tie-breaking, Pipeline parity, and transition lift tests."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp

import rusket
from rusket import (
    ALS,
    BPR,
    EASE,
    ELSA,
    GFCF,
    NMF,
    SANSA,
    SVD,
    CoVisitation,
    ItemKNN,
    LightFM,
    LightGCN,
    NextItemTransition,
    Pipeline,
    PopularityRecommender,
    RP3Beta,
    RuleBasedRecommender,
    UserKNN,
    eALS,
)
from rusket import _rusket as _rust  # type: ignore[attr-defined]
from rusket._internal.similarity import similar_items as factor_similar_items

_N_USERS = 12
_N_ITEMS = 10
_SEED = 202607


def _make_interactions(n_users: int = _N_USERS, n_items: int = _N_ITEMS) -> sp.csr_matrix:
    """Build a deterministic connected CSR matrix with varied positive ratings."""
    rng = np.random.default_rng(_SEED)
    dense = np.zeros((n_users, n_items), dtype=np.float32)
    for u in range(n_users):
        # Overlapping 4-item cyclic blocks guarantee connectivity and >= 4 seen/unseen items per user.
        start = (u * 2) % n_items
        for offset in range(4):
            item = (start + offset) % n_items
            dense[u, item] = float(rng.integers(1, 6))
    return sp.csr_matrix(dense)


def _make_rules_df(n_items: int = _N_ITEMS) -> pd.DataFrame:
    """Build deterministic directed item rules yielding multiple positive scores per user."""
    rows: list[tuple[int, int, float]] = []
    for src in range(n_items):
        rows.append((src, (src + 1) % n_items, 2.0))
        rows.append((src, (src + 2) % n_items, 1.5))
        rows.append((src, (src + 3) % n_items, 1.0))
    return pd.DataFrame(rows, columns=pd.Index(["antecedent", "consequent", "score"]))


_IMPLICIT_FACTORIES: list[tuple[str, Callable[[sp.csr_matrix], Any]]] = [
    ("ALS", lambda csr: ALS(factors=4, iterations=4, seed=_SEED, use_biases=True).fit(csr)),
    ("eALS", lambda csr: eALS(factors=4, iterations=4, seed=_SEED).fit(csr)),
    ("BPR", lambda csr: BPR(factors=4, iterations=20, seed=_SEED).fit(csr)),
    ("EASE", lambda csr: EASE(regularization=10.0).fit(csr)),
    ("ELSA", lambda csr: ELSA(factors=4, iterations=5, seed=_SEED).fit(csr)),
    ("SANSA", lambda csr: SANSA(l2=10.0, density=0.8, target_nnz_per_row=10, refinement_steps=2).fit(csr)),
    ("GFCF", lambda csr: GFCF(factors=4, alpha=0.5, n_iter=2, seed=_SEED).fit(csr)),
    ("RP3Beta", lambda csr: RP3Beta(alpha=0.85, beta=0.4, top_k=10).fit(csr)),
    ("ItemKNN", lambda csr: ItemKNN(method="cosine", k=10).fit(csr)),
    ("UserKNN", lambda csr: UserKNN(method="cosine", k=10).fit(csr)),
    ("SVD", lambda csr: SVD(factors=4, iterations=12, learning_rate=0.02, regularization=0.02, seed=_SEED).fit(csr)),
    ("NMF", lambda csr: NMF(factors=4, iterations=20, seed=_SEED).fit(csr)),
    ("LightGCN", lambda csr: LightGCN(factors=4, k_layers=2, iterations=5, seed=_SEED).fit(csr)),
    ("LightFM", lambda csr: LightFM(factors=4, loss="warp", epochs=10, seed=_SEED).fit(csr)),
    ("PopularityRecommender", lambda csr: PopularityRecommender().fit(csr)),
    (
        "RuleBasedRecommender",
        lambda csr: RuleBasedRecommender(
            rules=_make_rules_df(_N_ITEMS),
            antecedent_col="antecedent",
            consequent_col="consequent",
            score_col="score",
        ).fit(csr),
    ),
]

_NO_SIMILAR_ITEMS = frozenset({"PopularityRecommender", "RuleBasedRecommender", "UserKNN"})


@pytest.fixture(scope="module")
def shared_csr() -> sp.csr_matrix:
    return _make_interactions()


@pytest.fixture(scope="module")
def fitted_implicit_models(shared_csr: sp.csr_matrix) -> dict[str, Any]:
    return {name: factory(shared_csr) for name, factory in _IMPLICIT_FACTORIES}


@pytest.fixture(scope="module")
def fitted_covisit() -> CoVisitation:
    sessions = [
        ["a", "b", "c"],
        ["a", "b", "d"],
        ["a", "c", "e"],
        ["b", "c", "d", "f"],
        ["c", "d", "e", "f"],
        ["a", "e", "f"],
    ]
    return CoVisitation(top_k_neighbors=10, max_time_gap=0.0, alpha=0.5, beta=0.5).fit(sessions)


class _BiasedFactorStub:
    """Lightweight factor model exposing non-zero global, user, and item biases."""

    def __init__(
        self,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        *,
        global_bias: float = 0.0,
        user_biases: np.ndarray | None = None,
        item_biases: np.ndarray | None = None,
        item_labels: list[Any] | None = None,
        fit_indptr: np.ndarray | None = None,
        fit_indices: np.ndarray | None = None,
        n_items_override: int | None = None,
    ) -> None:
        self.user_factors = np.ascontiguousarray(user_factors, dtype=np.float32)
        self.item_factors = np.ascontiguousarray(item_factors, dtype=np.float32)
        self.global_bias = float(global_bias)
        self.user_biases = None if user_biases is None else np.ascontiguousarray(user_biases, dtype=np.float32)
        self.item_biases = None if item_biases is None else np.ascontiguousarray(item_biases, dtype=np.float32)
        self._n_users = int(self.user_factors.shape[0])
        self._n_items = int(self.item_factors.shape[0]) if n_items_override is None else int(n_items_override)
        self._item_labels = item_labels
        self._fit_indptr = (
            np.zeros(self._n_users + 1, dtype=np.int64)
            if fit_indptr is None
            else np.asarray(fit_indptr, dtype=np.int64)
        )
        self._fit_indices = (
            np.empty(0, dtype=np.int32) if fit_indices is None else np.asarray(fit_indices, dtype=np.int32)
        )
        self.fitted = True

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if n <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        scores = (self.item_factors @ self.user_factors[user_id]).astype(np.float64)
        scores = scores + self.global_bias
        if self.user_biases is not None:
            scores = scores + float(self.user_biases[user_id])
        if self.item_biases is not None:
            scores = scores + self.item_biases.astype(np.float64)
        if exclude_seen:
            s, e = int(self._fit_indptr[user_id]), int(self._fit_indptr[user_id + 1])
            scores[self._fit_indices[s:e]] = -np.inf
        if active_items is not None:
            mask = np.zeros(scores.shape[0], dtype=np.bool_)
            for idx in active_items:
                mask[int(idx)] = True
            scores[~mask] = -np.inf
        finite = np.flatnonzero(np.isfinite(scores))
        if finite.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        order = np.lexsort((finite, -scores[finite]))[:n]
        chosen = finite[order]
        return chosen.astype(np.int64), scores[chosen].astype(np.float64)


def _assert_sorted_desc_id_asc(ids: np.ndarray, scores: np.ndarray, *, allow_duplicates: bool = False) -> None:
    for pos in range(len(ids) - 1):
        s_cur, s_nxt = float(scores[pos]), float(scores[pos + 1])
        assert s_cur >= s_nxt
        if s_cur == s_nxt:
            if allow_duplicates:
                assert int(ids[pos]) <= int(ids[pos + 1])
            else:
                assert int(ids[pos]) < int(ids[pos + 1])


# ── 1. Uniform ImplicitRecommender serving contract (all 16 subclasses) ───────


@pytest.mark.parametrize("model_name", [name for name, _ in _IMPLICIT_FACTORIES])
def test_implicit_active_items_filtering_and_validation(
    fitted_implicit_models: dict[str, Any],
    model_name: str,
) -> None:
    model = fitted_implicit_models[model_name]
    allowed = [1, 4, 6, 8]
    ids, scores = model.recommend_items(0, n=5, exclude_seen=False, active_items=allowed)
    assert len(ids) == len(scores)
    assert len(ids) >= 1
    assert {int(i) for i in ids}.issubset(set(allowed))
    assert np.all(np.isfinite(scores))
    _assert_sorted_desc_id_asc(ids, scores)

    empty_ids, empty_scores = model.recommend_items(0, n=5, exclude_seen=False, active_items=[])
    assert len(empty_ids) == 0 and len(empty_scores) == 0

    for bad_active in ([True, False], [0.5], [-1], [_N_ITEMS], np.array([True, False], dtype=np.bool_)):
        with pytest.raises(ValueError):
            model.recommend_items(0, n=3, exclude_seen=False, active_items=bad_active)


@pytest.mark.parametrize("model_name", [name for name, _ in _IMPLICIT_FACTORIES])
def test_implicit_score_and_rank_candidates_contract(
    fitted_implicit_models: dict[str, Any],
    model_name: str,
) -> None:
    model = fitted_implicit_models[model_name]

    empty_scores = model.score_candidates(0, [])
    assert isinstance(empty_scores, np.ndarray)
    assert empty_scores.shape == (0,)
    assert empty_scores.dtype == np.float32

    rec_ids, rec_scores = model.recommend_items(0, n=_N_ITEMS, exclude_seen=False)
    assert len(rec_ids) >= 2
    rec_list = [int(i) for i in rec_ids]
    # Include duplicates and reversed order to verify exact alignment.
    cands = [rec_list[-1], rec_list[0], rec_list[1], rec_list[0], rec_list[-1]]
    cand_scores = model.score_candidates(0, cands)
    assert cand_scores.shape == (len(cands),)
    assert cand_scores.dtype == np.float32
    assert np.allclose(
        cand_scores,
        np.array([rec_scores[-1], rec_scores[0], rec_scores[1], rec_scores[0], rec_scores[-1]], dtype=np.float32),
        atol=1e-4,
    )

    ranked_ids, ranked_scores = model.rank_candidates(0, list(reversed(rec_list)))
    assert len(ranked_ids) == len(rec_list)
    assert ranked_ids.dtype == np.int32 and ranked_scores.dtype == np.float32
    assert np.allclose(ranked_scores, np.asarray(rec_scores, dtype=np.float32), atol=1e-4)
    _assert_sorted_desc_id_asc(ranked_ids, ranked_scores)

    top2_ids, top2_scores = model.rank_candidates(0, rec_list, n=2)
    assert top2_ids.tolist() == ranked_ids[:2].tolist()
    assert np.allclose(top2_scores, ranked_scores[:2], atol=1e-6)

    # Duplicate identical item forces an exact tie on score; n=0 returns empty.
    dup_ids, dup_scores = model.rank_candidates(0, [rec_list[1], rec_list[0], rec_list[1]], n=3)
    _assert_sorted_desc_id_asc(dup_ids, dup_scores, allow_duplicates=True)

    r0_ids, r0_scores = model.rank_candidates(0, rec_list, n=0)
    assert r0_ids.size == 0 and r0_scores.size == 0


@pytest.mark.parametrize("model_name", [name for name, _ in _IMPLICIT_FACTORIES])
def test_implicit_recommend_from_items_contract(
    fitted_implicit_models: dict[str, Any],
    model_name: str,
) -> None:
    model = fitted_implicit_models[model_name]
    seed_items = [0, 1]
    active = [0, 2, 4, 5, 7]

    ids, scores = model.recommend_from_items(
        seed_items,
        n=3,
        exclude_seen=True,
        weights=[1.0, 2.0],
        active_items=active,
    )
    assert len(ids) == len(scores)
    assert len(ids) <= 3
    assert {int(i) for i in ids}.isdisjoint(set(seed_items))
    assert {int(i) for i in ids}.issubset(set(active))
    assert np.all(np.isfinite(scores))
    _assert_sorted_desc_id_asc(ids, scores)

    empty_ids, empty_scores = model.recommend_from_items(seed_items, n=3, active_items=[])
    assert len(empty_ids) == 0 and len(empty_scores) == 0


@pytest.mark.parametrize("model_name", [name for name, _ in _IMPLICIT_FACTORIES])
def test_implicit_export_neighbors_and_similar_items_batch(
    fitted_implicit_models: dict[str, Any],
    model_name: str,
) -> None:
    model = fitted_implicit_models[model_name]

    if model_name in _NO_SIMILAR_ITEMS:
        with pytest.raises(NotImplementedError):
            model.export_neighbors(n=2)
        with pytest.raises(NotImplementedError):
            model.similar_items_batch([0, 1], n=2)
        return

    active = [1, 3, 5, 7]
    nbr_ids, nbr_scores = model.similar_items_batch([0, 2, 5], n=2, active_items=active)
    assert nbr_ids.shape == (3, 2)
    assert nbr_scores.shape == (3, 2)
    assert nbr_ids.dtype == np.int32
    assert nbr_scores.dtype == np.float32
    for row_idx, query_id in enumerate([0, 2, 5]):
        for col_idx in range(2):
            nid = int(nbr_ids[row_idx, col_idx])
            nsc = float(nbr_scores[row_idx, col_idx])
            if nid == -1:
                assert nsc == -np.inf
            else:
                assert nid != query_id
                assert nid in active
                assert math.isfinite(nsc)

    # Querying self as the sole active item forces (-1, -inf) padding.
    pad_ids, pad_scores = model.similar_items_batch([0], n=2, active_items=[0])
    assert pad_ids.shape == (1, 2)
    assert pad_ids.tolist() == [[-1, -1]]
    assert np.all(pad_scores == -np.inf)

    df_idx = model.export_neighbors(n=2, active_items=active, include_labels=False)
    assert isinstance(df_idx, pd.DataFrame)
    assert list(df_idx.columns) == ["item_id", "neighbor_id", "score"]
    assert set(df_idx["neighbor_id"].tolist()).issubset(set(active))
    assert (df_idx["item_id"] != df_idx["neighbor_id"]).all()
    if len(df_idx) > 0:
        assert int(df_idx.groupby("item_id").size().max()) <= 2

    saved_labels = model._item_labels
    try:
        model._item_labels = [f"sku_{i}" for i in range(_N_ITEMS)]
        df_lbl = model.export_neighbors(n=2, active_items=active, include_labels=True)
        assert list(df_lbl.columns) == ["item_id", "neighbor_id", "score"]
        assert set(df_lbl["neighbor_id"].tolist()).issubset({f"sku_{i}" for i in active})
        assert set(df_lbl["item_id"].tolist()).issubset({f"sku_{i}" for i in range(_N_ITEMS)})
    finally:
        model._item_labels = saved_labels


def test_lightgcn_external_vs_internal_id_alignment() -> None:
    df = pd.DataFrame(
        {
            "user": ["u10", "u10", "u20", "u20", "u30", "u30", "u10", "u30"],
            "item": [100, 101, 101, 102, 102, 103, 104, 100],
        },
        columns=pd.Index(["user", "item"]),
    )
    model = LightGCN.from_transactions(df, transaction_col="user", item_col="item", factors=4, iterations=4, seed=_SEED)
    model.fit()

    u_ext: Any = "u10"
    ext_ids, ext_scores = model.recommend_items(u_ext, n=5, exclude_seen=False)
    assert {int(i) for i in ext_ids}.issubset({100, 101, 102, 103, 104})
    assert len(ext_ids) == 5

    user_map: dict[Any, int] = cast(dict[Any, int], model._user_map)
    internal_u = user_map["u10"]
    internal_cands = [model._item_map[int(it)] for it in ext_ids]
    cand_scores = model.score_candidates(internal_u, internal_cands)
    assert np.allclose(cand_scores, ext_scores, atol=1e-5)

    # active_items on LightGCN filters by internal item indices, returning external labels.
    allowed_internal = [model._item_map[102], model._item_map[103]]
    f_ids, _ = model.recommend_items(u_ext, n=5, exclude_seen=False, active_items=allowed_internal)
    assert {int(i) for i in f_ids}.issubset({102, 103})


# ── 2. CoVisitation serving contract ─────────────────────────────────────────


def test_covisit_serving_contract(fitted_covisit: CoVisitation) -> None:
    model = fitted_covisit
    allowed = ["b", "d", "f"]

    r_ids, r_sc = model.recommend_items(["a"], n=5, exclude_seen=True, active_items=allowed)
    assert len(r_ids) == len(r_sc) and len(r_ids) >= 1
    assert set(r_ids.tolist()).issubset(set(allowed))

    empty_ids, empty_sc = model.recommend_items(["a"], n=5, active_items=[])
    assert empty_ids.size == 0 and empty_sc.size == 0

    b_ids, b_sc = model.recommend_batch([["a"], ["c"]], n=3, exclude_seen=True, active_items=allowed)
    assert len(b_ids) == 2 and len(b_sc) == 2
    for row in b_ids:
        assert set(row).issubset(set(allowed))

    s_ids, s_sc = model.similar_items("a", n=5, active_items=allowed)
    assert set(s_ids.tolist()).issubset(set(allowed))
    assert np.all(np.isfinite(s_sc))

    sb_ids, sb_sc = model.similar_items_batch(["a", "unknown_item", "c"], n=2, active_items=allowed)
    assert len(sb_ids) == 3 and len(sb_sc) == 3
    assert set(sb_ids[0]).issubset(set(allowed))
    assert sb_ids[1] == []
    assert set(sb_ids[2]).issubset(set(allowed))

    rf_ids, rf_sc = model.recommend_from_items(
        ["a", "c"],
        n=4,
        exclude_seen=True,
        weights=[1.0, 2.0],
        active_items=allowed,
    )
    assert len(rf_ids) == len(rf_sc)
    assert set(rf_ids.tolist()).isdisjoint({"a", "c"})
    assert set(rf_ids.tolist()).issubset(set(allowed))

    # Boolean mask accepted as active_items too.
    mask = np.zeros(len(model._rev_item_map), dtype=np.bool_)
    mask[model._item_map["f"]] = True
    m_ids, _ = model.recommend_items(["a"], n=5, active_items=mask)
    assert set(m_ids.tolist()).issubset({"f"})

    df_lbl = model.export_neighbors(n=2, active_items=allowed, include_labels=True)
    assert isinstance(df_lbl, pd.DataFrame)
    assert list(df_lbl.columns) == ["item_id", "neighbor_id", "score"]
    assert set(df_lbl["neighbor_id"].tolist()).issubset(set(allowed))
    assert (df_lbl["item_id"] != df_lbl["neighbor_id"]).all()

    df_idx = model.export_neighbors(n=2, active_items=allowed, include_labels=False)
    assert list(df_idx.columns) == ["item_id", "neighbor_id", "score"]
    allowed_idx = {model._item_map[lbl] for lbl in allowed}
    assert set(df_idx["neighbor_id"].tolist()).issubset(allowed_idx)

    # score_candidates preserves exact order and duplicates; unknown items score 0.0.
    empty_cs = model.score_candidates(["a"], [])
    assert empty_cs.shape == (0,) and empty_cs.dtype == np.float32

    cands = ["f", "unknown", "b", "f", "d", "missing"]
    cs = model.score_candidates(["a"], cands)
    assert cs.shape == (len(cands),) and cs.dtype == np.float32
    assert cs[1] == 0.0 and cs[5] == 0.0
    assert cs[0] == cs[3]

    rk_ids, rk_sc = model.rank_candidates(["a"], ["unknown", "d", "b", "f"])
    assert len(rk_ids) == 4 and rk_sc.dtype == np.float32
    assert np.all(rk_sc[:-1] >= rk_sc[1:])

    rk0_ids, rk0_sc = model.rank_candidates(["a"], ["b", "d"], n=0)
    assert rk0_ids.size == 0 and rk0_sc.size == 0


# ── 3. Deterministic ascending-ID tie-breaking ────────────────────────────────


def test_similarity_and_pipeline_deterministic_tie_breaking() -> None:
    class _FactorHolder:
        def __init__(self, factors: np.ndarray) -> None:
            self.item_factors = factors
            self._item_labels: list[Any] | None = None

    # Six identical rows -> all cosine similarities equal 1.0; must break ties ascending.
    identical = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (6, 1))
    holder = _FactorHolder(identical)

    ids, scores = factor_similar_items(holder, item_id=2, n=3)
    assert ids.tolist() == [0, 1, 3]
    assert np.allclose(scores, np.ones(3, dtype=np.float32), atol=1e-6)

    mask = np.array([False, True, True, False, True, True], dtype=np.bool_)
    m_ids, m_scores = factor_similar_items(holder, item_id=2, n=4, active_mask=mask)
    assert m_ids.tolist() == [1, 4, 5]
    assert np.allclose(m_scores, np.ones(3, dtype=np.float32), atol=1e-6)

    z_ids, z_scores = factor_similar_items(holder, item_id=2, n=0)
    assert z_ids.size == 0 and z_scores.size == 0

    with pytest.raises(ValueError):
        factor_similar_items(holder, item_id=2, n=2, active_mask=np.ones(4, dtype=np.bool_))

    # Pipeline tie-breaking across Python and Rust batch paths.
    tie_uf = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    tie_if = np.tile(np.array([[1.5, 0.0]], dtype=np.float32), (5, 1))
    tie_stub = _BiasedFactorStub(tie_uf, tie_if, global_bias=0.5)
    pipe = Pipeline(retrieve=[tie_stub], rerank=tie_stub)

    p_ids, p_sc = pipe.recommend(0, n=3, exclude_seen=False, retrieve_k=5)
    assert p_ids.tolist() == [0, 1, 2]
    assert np.allclose(p_sc, np.full(3, 2.0), atol=1e-6)

    rust_records = pipe._try_rust_batch([0, 1], n=3, retrieve_k=5, exclude_seen=False)
    assert rust_records is not None
    assert rust_records[0]["item_ids"] == [0, 1, 2]
    assert rust_records[1]["item_ids"] == [0, 1, 2]


# ── 4. Pipeline bias parity, validation & candidate_features() ────────────────


@pytest.mark.parametrize("merge_strategy", ["max", "sum", "mean", "rrf"])
@pytest.mark.parametrize("exclude_seen", [False, True])
def test_pipeline_rust_python_bias_parity_stubs(merge_strategy: str, exclude_seen: bool) -> None:
    rng = np.random.default_rng(_SEED)
    n_users, n_items, k = 4, 8, 3
    indptr = np.array([0, 2, 3, 5, 6], dtype=np.int64)
    indices = np.array([0, 3, 1, 2, 5, 4], dtype=np.int32)

    ret_a = _BiasedFactorStub(
        rng.normal(size=(n_users, k)),
        rng.normal(size=(n_items, k)),
        global_bias=1.25,
        user_biases=np.array([0.4, -0.7, 1.1, 0.2], dtype=np.float32),
        item_biases=np.linspace(-1.5, 2.0, n_items, dtype=np.float32),
        fit_indptr=indptr,
        fit_indices=indices,
    )
    ret_b = _BiasedFactorStub(
        rng.normal(size=(n_users, k)),
        rng.normal(size=(n_items, k)),
        global_bias=-0.6,
        user_biases=np.array([-0.3, 0.9, 0.1, -1.2], dtype=np.float32),
        item_biases=np.linspace(1.2, -0.8, n_items, dtype=np.float32),
        fit_indptr=indptr,
        fit_indices=indices,
    )
    reranker = _BiasedFactorStub(
        rng.normal(size=(n_users, k)),
        rng.normal(size=(n_items, k)),
        global_bias=2.5,
        user_biases=np.array([0.8, -0.5, 0.3, 1.4], dtype=np.float32),
        item_biases=np.array([-2.0, 1.5, -0.4, 3.0, 0.2, -1.1, 2.2, 0.7], dtype=np.float32),
        fit_indptr=indptr,
        fit_indices=indices,
    )

    strategy = cast(Literal["max", "mean", "sum", "rrf"], merge_strategy)
    pipe = Pipeline(
        retrieve={"ret_a": ret_a, "ret_b": ret_b},
        rerank=reranker,
        merge_strategy=strategy,
    )
    rust_records = pipe._try_rust_batch([0, 1, 2, 3], n=4, retrieve_k=5, exclude_seen=exclude_seen)
    assert rust_records is not None
    for uid in range(n_users):
        py_ids, py_scores = pipe.recommend(uid, n=4, exclude_seen=exclude_seen, retrieve_k=5)
        rec = rust_records[uid]
        assert rec["user_id"] == uid
        assert rec["item_ids"] == py_ids.tolist()
        assert np.allclose(rec["scores"], py_scores, atol=1e-4)

    # Also verify retriever-only biased parity (no reranker).
    pipe_no_rr = Pipeline(retrieve={"ret_a": ret_a, "ret_b": ret_b}, merge_strategy=strategy)
    rr_none = pipe_no_rr._try_rust_batch([0, 1, 2, 3], n=4, retrieve_k=5, exclude_seen=exclude_seen)
    assert rr_none is not None
    for uid in range(n_users):
        py_ids, py_scores = pipe_no_rr.recommend(uid, n=4, exclude_seen=exclude_seen, retrieve_k=5)
        assert rr_none[uid]["item_ids"] == py_ids.tolist()
        assert np.allclose(rr_none[uid]["scores"], py_scores, atol=1e-4)


def test_pipeline_rust_python_bias_parity_svd(shared_csr: sp.csr_matrix) -> None:
    svd_ret = SVD(factors=4, iterations=12, learning_rate=0.02, regularization=0.02, seed=_SEED).fit(shared_csr)
    svd_rr = SVD(factors=4, iterations=12, learning_rate=0.03, regularization=0.01, seed=_SEED + 1).fit(shared_csr)
    assert svd_ret.global_mean != 0.0 and svd_rr.global_mean != 0.0

    pipe = Pipeline(retrieve={"svd_ret": svd_ret}, rerank=svd_rr)
    rust_records = pipe._try_rust_batch([0, 1, 2], n=4, retrieve_k=6, exclude_seen=True)
    assert rust_records is not None
    for uid in range(3):
        py_ids, py_scores = pipe.recommend(uid, n=4, exclude_seen=True, retrieve_k=6)
        assert rust_records[uid]["item_ids"] == py_ids.tolist()
        assert np.allclose(rust_records[uid]["scores"], py_scores, atol=1e-4)


def test_pipeline_validation_named_retrievers_and_alignment() -> None:
    base_uf = np.ones((2, 2), dtype=np.float32)
    base_if = np.ones((4, 2), dtype=np.float32)
    m1 = _BiasedFactorStub(base_uf, base_if, item_labels=["a", "b", "c", "d"])
    m2 = _BiasedFactorStub(base_uf, base_if, item_labels=["a", "b", "c", "d"])
    m_wrong_n = _BiasedFactorStub(base_uf, np.ones((5, 2), dtype=np.float32))
    m_wrong_lbl = _BiasedFactorStub(base_uf, base_if, item_labels=["a", "b", "d", "c"])

    # Dict and list-of-pairs named retrievers.
    p_dict = Pipeline(retrieve={"first": m1, "second": m2})
    assert p_dict.retriever_names == ("first", "second")

    p_pairs = Pipeline(retrieve=[("alpha", m1), ("beta", m2)])
    assert p_pairs.retriever_names == ("alpha", "beta")

    with pytest.raises(ValueError):
        Pipeline(retrieve=[("dup", m1), ("dup", m2)])
    with pytest.raises(ValueError):
        Pipeline(retrieve=[("", m1)])
    with pytest.raises(ValueError):
        Pipeline(retrieve=[("named", m1), m2])

    # n_items and _item_labels alignment errors across retrievers and reranker.
    with pytest.raises(ValueError):
        Pipeline(retrieve=[m1, m_wrong_n])
    with pytest.raises(ValueError):
        Pipeline(retrieve=[m1], rerank=m_wrong_n)
    with pytest.raises(ValueError):
        Pipeline(retrieve=[m1, m_wrong_lbl])
    with pytest.raises(ValueError):
        Pipeline(retrieve=[m1], rerank=m_wrong_lbl)

    # Negative / invalid item indices rejected in candidate_features().
    with pytest.raises(ValueError):
        p_dict.candidate_features(0, active_items=[-1])
    with pytest.raises(ValueError):
        p_dict.candidate_features(0, candidate_ids=[-1])
    with pytest.raises(ValueError):
        p_dict.candidate_features(0, active_items=[True])
    with pytest.raises(ValueError):
        p_dict.candidate_features(0, candidate_ids=[4])

    # Reserved retriever names rejected in candidate_features().
    with pytest.raises(ValueError):
        Pipeline(retrieve={"rrf": m1}).candidate_features(0)
    with pytest.raises(ValueError):
        Pipeline(retrieve={"reranker": m1}, rerank=m2).candidate_features(0)


def test_pipeline_candidate_features_schema_cross_scoring_and_empty() -> None:
    # Two retrievers prefer disjoint top-2 items so cross-scoring is directly exercised.
    uf = np.array([[1.0, 0.0]], dtype=np.float32)
    itf_a = np.array(
        [[5.0, 0.0], [4.0, 0.0], [1.0, 0.0], [0.5, 0.0], [0.2, 0.0]],
        dtype=np.float32,
    )
    itf_b = np.array(
        [[0.1, 0.0], [0.3, 0.0], [2.0, 0.0], [6.0, 0.0], [7.0, 0.0]],
        dtype=np.float32,
    )
    itf_rr = np.array(
        [[1.0, 0.0], [3.0, 0.0], [0.0, 0.0], [3.0, 0.0], [2.0, 0.0]],
        dtype=np.float32,
    )
    ret_a = _BiasedFactorStub(uf, itf_a)
    ret_b = _BiasedFactorStub(uf, itf_b)
    reranker = _BiasedFactorStub(uf, itf_rr, global_bias=0.5)

    # Without reranker.
    pipe_no_rr = Pipeline(retrieve={"a": ret_a, "b": ret_b})
    df_no_rr = pipe_no_rr.candidate_features(0, n_candidates=2, exclude_seen=False, rrf_k=10.0)
    expected_no_rr_cols = ["item_id", "a_score", "a_rank", "a_rrf", "b_score", "b_rank", "b_rrf", "rrf_score"]
    assert list(df_no_rr.columns) == expected_no_rr_cols
    assert str(df_no_rr["item_id"].dtype) == "int64"
    for col in expected_no_rr_cols[1:]:
        assert str(df_no_rr[col].dtype) == "float64"

    # Union is {0, 1} U {3, 4} = {0, 1, 3, 4}.
    assert set(df_no_rr["item_id"].tolist()) == {0, 1, 3, 4}
    # Cross-scoring fills finite scores even when the other retriever did not retrieve the item.
    assert np.all(np.isfinite(df_no_rr["a_score"].to_numpy()))
    assert np.all(np.isfinite(df_no_rr["b_score"].to_numpy()))

    row_0 = df_no_rr.loc[df_no_rr["item_id"] == 0].iloc[0]
    assert row_0["a_rank"] == 1.0
    assert row_0["a_rrf"] == pytest.approx(1.0 / 11.0)
    assert math.isnan(float(row_0["b_rank"]))
    assert row_0["b_rrf"] == 0.0
    assert row_0["b_score"] == pytest.approx(0.1, abs=1e-5)
    assert row_0["rrf_score"] == pytest.approx(row_0["a_rrf"] + row_0["b_rrf"])

    # Deterministic tie-breaking: items 0 and 4 both rank 1st in their retriever -> 0 before 4, then 1 before 3.
    assert df_no_rr["item_id"].tolist() == [0, 4, 1, 3]

    # With reranker.
    pipe_rr = Pipeline(retrieve={"a": ret_a, "b": ret_b}, rerank=reranker)
    df_rr = pipe_rr.candidate_features(0, n_candidates=2, exclude_seen=False, rrf_k=10.0)
    expected_rr_cols = [*expected_no_rr_cols, "reranker_score"]
    assert list(df_rr.columns) == expected_rr_cols
    assert str(df_rr["reranker_score"].dtype) == "float64"
    # Reranker scores: item 1=3.5, item 3=3.5 (tie -> 1 before 3), item 4=2.5, item 0=1.5.
    assert df_rr["item_id"].tolist() == [1, 3, 4, 0]
    assert np.allclose(df_rr["reranker_score"].to_numpy(), [3.5, 3.5, 2.5, 1.5], atol=1e-5)

    # Empty candidate DataFrame preserves full schema and dtypes.
    df_empty = pipe_rr.candidate_features(0, active_items=[], exclude_seen=False)
    assert len(df_empty) == 0
    assert list(df_empty.columns) == expected_rr_cols
    assert str(df_empty["item_id"].dtype) == "int64"
    for col in expected_rr_cols[1:]:
        assert str(df_empty[col].dtype) == "float64"

    # Invalid rrf_k / n_candidates.
    for bad_rrf_k in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            pipe_rr.candidate_features(0, rrf_k=bad_rrf_k)  # type: ignore[arg-type]
    for bad_n in (-1, True):
        with pytest.raises(ValueError):
            pipe_rr.candidate_features(0, n_candidates=bad_n)


# ── 5. NextItemTransition user_purchase_weight ────────────────────────────────


def _fit_transition(user_purchase_weight: float | None = None) -> NextItemTransition:
    # Mirrors crates/rusket/src/sequential/transition_tests.rs:
    # User u1 counts: a->2, b->1, c->2, d->4 (total 9); starts: a->2, d->2, c->1 (total 5).
    # Transitions from ["a"] (window=1): b->0.5, c->0.5 (item d is unreached).
    # Item e belongs only to u2 and has no outgoing transitions.
    seqs = [["a", "b"], ["a", "c"], ["d", "d"], ["d", "d"], ["c"], ["e"]]
    users = ["u1", "u1", "u1", "u1", "u1", "u2"]
    kwargs: dict[str, Any] = {
        "window": 1,
        "user_weight": 10.0,
        "context_weight": 0.0,
        "start_weight": 0.0,
        "popularity_weight": 0.0,
    }
    if user_purchase_weight is not None:
        kwargs["user_purchase_weight"] = user_purchase_weight
    return NextItemTransition(**kwargs).fit(seqs, users=users)


def test_transition_user_purchase_weight_scoring_and_validation() -> None:
    m_default = _fit_transition(None)
    m_zero = _fit_transition(0.0)
    m_lifted = _fit_transition(0.5)

    assert m_default.user_purchase_weight == 0.0
    def_items, def_scores = m_default.recommend_items(["a"], n=4, user="u1", exclude_seen=True)
    z_items, z_scores = m_zero.recommend_items(["a"], n=4, user="u1", exclude_seen=True)
    assert def_items.tolist() == z_items.tolist()
    assert np.allclose(def_scores, z_scores, atol=1e-6)
    # Without purchase lift, user_prior_dist pushes unreached "d" to the top (10 * 2/5 = 4.0).
    assert z_items.tolist()[:3] == ["d", "c", "b"]
    assert z_scores[0] == pytest.approx(4.0, abs=1e-6)
    assert z_scores[1] == pytest.approx(2.5, abs=1e-6)
    assert z_scores[2] == pytest.approx(0.5, abs=1e-6)

    # With user_purchase_weight=0.5, purchase-share lift boosts transition candidates without double-counting prior.
    l_items, l_scores = m_lifted.recommend_items(["a"], n=4, user="u1", exclude_seen=True)
    l_map = {str(it): float(sc) for it, sc in zip(l_items.tolist(), l_scores.tolist(), strict=True)}
    assert l_items.tolist()[:2] == ["c", "b"]
    assert l_map["c"] == pytest.approx(0.5 + 0.5 * (2.0 / 9.0), abs=1e-6)
    assert l_map["b"] == pytest.approx(0.5 + 0.5 * (1.0 / 9.0), abs=1e-6)
    assert l_map["d"] == pytest.approx(0.0, abs=1e-6)

    # Empty transition candidate set falls back to user_prior_dist.
    fb_items, fb_scores = m_lifted.recommend_items(["e"], n=4, user="u1", exclude_seen=True)
    assert fb_items.tolist()[:3] == ["a", "d", "c"]
    assert np.allclose(fb_scores[:3], [4.0, 4.0, 2.0], atol=1e-6)

    # Cold-start empty prefix ignores user_purchase_weight.
    c0_i, c0_s = m_zero.recommend_items([], n=4, user="u1", exclude_seen=False)
    c1_i, c1_s = m_lifted.recommend_items([], n=4, user="u1", exclude_seen=False)
    assert c0_i.tolist() == c1_i.tolist()
    assert np.allclose(c0_s, c1_s, atol=1e-6)

    # Validation rejects negative, NaN, and +/-Inf in Python and Rust.
    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            NextItemTransition(user_purchase_weight=bad)
        with pytest.raises(ValueError):
            _rust.transition_fit_model([[0, 1]], 2, user_purchase_weight=bad)


def test_transition_user_purchase_weight_persistence_and_legacy_load(tmp_path: Path) -> None:
    model = _fit_transition(0.5)
    save_dir = tmp_path / "nit_lifted.rusket"
    model.save(save_dir)

    loaded = NextItemTransition.load(save_dir)
    assert loaded.user_purchase_weight == 0.5

    for prefix in (["a"], ["e"], []):
        orig_i, orig_s = model.recommend_items(prefix, n=4, user="u1", exclude_seen=bool(prefix))
        load_i, load_s = loaded.recommend_items(prefix, n=4, user="u1", exclude_seen=bool(prefix))
        assert orig_i.tolist() == load_i.tolist()
        assert np.allclose(orig_s, load_s, atol=1e-6)

    # Simulate legacy .rusket artifact lacking user_purchase_weight / user_purchase_dist.
    legacy_dir = tmp_path / "nit_legacy.rusket"
    model.save(legacy_dir)

    manifest_path = legacy_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["attrs"].pop("user_purchase_weight", None)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rust_json_path = legacy_dir / manifest["rust_models"]["_rust_model"]["file"]
    rust_payload = json.loads(rust_json_path.read_text(encoding="utf-8"))
    rust_payload.pop("user_purchase_weight", None)
    rust_payload.pop("user_purchase_dist", None)
    rust_json_path.write_text(json.dumps(rust_payload), encoding="utf-8")

    legacy = rusket.load_model(legacy_dir)
    assert isinstance(legacy, NextItemTransition)
    assert legacy.user_purchase_weight == 0.0
    leg_i, leg_s = legacy.recommend_items(["a"], n=3, user="u1", exclude_seen=True)
    assert leg_i.tolist() == ["d", "c", "b"]
    assert leg_s[0] == pytest.approx(4.0, abs=1e-6)
