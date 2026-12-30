"""Shared cross-model and cross-input-type contract tests for rusket v0.4.0."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse as sp

import rusket
from rusket import (
    ALS,
    BPR,
    EASE,
    ELSA,
    FIN,
    FM,
    FPMC,
    GFCF,
    HUPM,
    LCM,
    NMF,
    SANSA,
    SVD,
    BERT4Rec,
    ContentBased,
    CoVisitation,
    Eclat,
    FPGrowth,
    GRU4Rec,
    ItemKNN,
    LightFM,
    LightGCN,
    NegFIN,
    NextItemTransition,
    PopularityRecommender,
    PrefixSpan,
    RP3Beta,
    RuleBasedRecommender,
    SASRec,
    UserKNN,
    eALS,
    load_model,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_ONEHOT_PD = pd.DataFrame(
    {
        "bread": [True, True, False, True, True, False],
        "milk": [True, True, True, True, False, True],
        "butter": [True, False, True, False, True, True],
        "eggs": [False, True, True, False, True, False],
    }
)
_GROUPED_ONEHOT_PD = _ONEHOT_PD.assign(store_id=["A", "A", "A", "B", "B", "B"])

_TXN_ROWS: list[tuple[str, str]] = [
    ("t1", "bread"),
    ("t1", "milk"),
    ("t1", "butter"),
    ("t2", "bread"),
    ("t2", "milk"),
    ("t3", "milk"),
    ("t3", "butter"),
    ("t4", "bread"),
    ("t4", "butter"),
]
_TXN_PD = pd.DataFrame(_TXN_ROWS, columns=pd.Index(["txn_id", "item"]))
_TXN_PL = pl.DataFrame({"txn_id": [t for t, _ in _TXN_ROWS], "item": [i for _, i in _TXN_ROWS]})
_TXN_LISTS = [["bread", "milk", "butter"], ["bread", "milk"], ["milk", "butter"], ["bread", "butter"]]

_REC_STR_PD = pd.DataFrame(
    {
        "user_id": ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4"],
        "item_id": ["a", "b", "b", "c", "c", "d", "a", "d"],
    }
)
_REC_INT_PD = pd.DataFrame(
    {
        "user_id": [10, 10, 20, 20, 30, 30, 40, 40],
        "item_id": [100, 200, 200, 300, 300, 400, 100, 400],
    }
)
_REC_STR_PL = pl.from_pandas(_REC_STR_PD)
_REC_INT_PL = pl.from_pandas(_REC_INT_PD)

_SEQ_INT_PD = pd.DataFrame(
    {
        "user_id": [10, 10, 10, 20, 20, 20, 30, 30, 30],
        "item_id": [100, 200, 300, 200, 300, 400, 100, 300, 400],
        "timestamp": pd.to_datetime(
            [
                "2024-01-01",
                "2024-01-02",
                "2024-01-04",
                "2024-01-01",
                "2024-01-03",
                "2024-01-05",
                "2024-01-02",
                "2024-01-03",
                "2024-01-06",
            ]
        ).astype("datetime64[us]"),
    }
)
_SEQ_STR_PD = pd.DataFrame(
    {
        "user_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3", "u3"],
        "item_id": ["a", "b", "c", "b", "c", "d", "a", "c", "d"],
        "timestamp": [10, 20, 30, 10, 25, 40, 15, 30, 45],
    }
)

_CSR = sp.csr_matrix(
    np.array(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        dtype=np.float32,
    )
)

_FREQ_MINERS = [FPGrowth, Eclat, FIN, NegFIN, LCM]
_IMPLICIT_SPECS: list[tuple[type, dict[str, Any]]] = [
    (ALS, {"factors": 4, "iterations": 2, "seed": 42}),
    (eALS, {"factors": 4, "iterations": 2, "seed": 42}),
    (BPR, {"factors": 4, "iterations": 2, "seed": 42}),
    (EASE, {"regularization": 10.0}),
    (ELSA, {"factors": 3, "iterations": 2, "seed": 42}),
    (SANSA, {"l2": 1.0, "density": 1.0, "target_nnz_per_row": 4, "refinement_steps": 2}),
    (GFCF, {"factors": 2, "alpha": 0.5, "seed": 42}),
    (ItemKNN, {"k": 3}),
    (UserKNN, {"k": 3, "method": "cosine"}),
    (SVD, {"factors": 4, "iterations": 2, "seed": 42}),
    (LightGCN, {"factors": 4, "iterations": 2, "seed": 42}),
    (NMF, {"factors": 3, "iterations": 2, "seed": 42}),
    (RP3Beta, {"top_k": 4}),
    (PopularityRecommender, {}),
    (LightFM, {"factors": 4, "epochs": 2, "seed": 42}),
    (RuleBasedRecommender, {"rules": {}}),
]
_SEQ_CLASSES = [FPMC, SASRec, BERT4Rec, GRU4Rec, NextItemTransition, CoVisitation]


# ---------------------------------------------------------------------------
# 1. Unknown kwargs rejected everywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("miner_cls", _FREQ_MINERS, ids=lambda c: c.__name__)
def test_freq_miner_rejects_unknown_kwargs(miner_cls: type[Any]) -> None:
    with pytest.raises(TypeError, match="min_suport"):
        miner_cls(_ONEHOT_PD, min_suport=0.5)
    with pytest.raises(TypeError, match="min_suport"):
        miner_cls.from_transactions(_TXN_PD, transaction_col="txn_id", item_col="item", min_suport=0.5)
    m = miner_cls(_ONEHOT_PD, min_support=0.5)
    with pytest.raises(TypeError, match="min_suport"):
        m.mine(min_suport=0.5)
    with pytest.raises(TypeError, match="min_suport"):
        m.fit(min_suport=0.5)
    # Must also reject unknown kwargs after fitting!
    m.mine()
    assert m.fitted
    with pytest.raises(TypeError, match="min_suport"):
        m.predict(min_suport=0.5)
    grouped = miner_cls(_GROUPED_ONEHOT_PD, min_support=0.5)
    with pytest.raises(TypeError, match="bogus_arg"):
        grouped.mine_grouped("store_id", bogus_arg=True)


def test_prefixspan_and_hupm_reject_unknown_kwargs() -> None:
    ps = PrefixSpan([[1, 2], [2, 3]], min_support=1)
    with pytest.raises(TypeError, match="bogus"):
        ps.mine(bogus=1)
    ev = pd.DataFrame({"user": [1, 1, 2, 2], "ts": [1, 2, 1, 2], "item": ["a", "b", "b", "c"]})
    with pytest.raises(TypeError, match="bogus"):
        PrefixSpan.from_transactions(ev, transaction_col="user", item_col="item", timestamp_col="ts", bogus=1)
    # timestamp_col alias should work cleanly (matches docs/algorithms.md)
    ps2 = PrefixSpan.from_transactions(ev, transaction_col="user", item_col="item", timestamp_col="ts", min_support=1)
    assert len(ps2.mine()) > 0

    hupm = HUPM([[0, 1], [1, 2]], [[1.0, 2.0], [3.0, 4.0]], min_utility=2.0)
    with pytest.raises(TypeError, match="bogus"):
        hupm.mine(bogus=1)
    # HUPM.mine(min_utility=...) must actually override instance min_utility
    df_low = hupm.mine(min_utility=1.0)
    df_high = hupm.mine(min_utility=100.0)
    assert len(df_low) > len(df_high) == 0


@pytest.mark.parametrize(
    ("cls", "base_kw"),
    _IMPLICIT_SPECS,
    ids=lambda x: x.__name__ if isinstance(x, type) else "",
)
def test_implicit_recommender_rejects_unknown_kwargs(cls: type[Any], base_kw: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="bogus_param"):
        cls(**base_kw, bogus_param=123)
    with pytest.raises(TypeError, match="bogus_param"):
        cls.from_transactions(_REC_STR_PD, transaction_col="user_id", item_col="item_id", **base_kw, bogus_param=123)


@pytest.mark.parametrize("cls", _SEQ_CLASSES + [FM, ContentBased], ids=lambda c: c.__name__)
def test_sequential_and_standalone_reject_unknown_kwargs(cls: type[Any]) -> None:
    with pytest.raises(TypeError, match="bogus_param"):
        cls(bogus_param=123)
    if cls in _SEQ_CLASSES:
        with pytest.raises(TypeError, match="bogus_param"):
            cls.from_transactions(_SEQ_STR_PD, transaction_col="user_id", item_col="item_id", bogus_param=123)


# ---------------------------------------------------------------------------
# 2. Validation & miners across all input types + LCM.mine_grouped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("miner_cls", _FREQ_MINERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("bad_support", [0.0, -0.1, 1.5, math.nan, math.inf])
def test_freq_miner_validates_min_support_and_max_len(miner_cls: type, bad_support: float) -> None:
    with pytest.raises(ValueError, match="min_support"):
        miner_cls(_ONEHOT_PD, min_support=bad_support).mine()
    with pytest.raises(ValueError, match="max_len"):
        miner_cls(_ONEHOT_PD, min_support=0.5, max_len=0).mine()


@pytest.mark.parametrize("miner_cls", _FREQ_MINERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("input_kind", ["pandas", "polars", "pyarrow", "numpy", "csr", "txn_pd", "txn_pl", "txn_list"])
def test_freq_miner_input_type_matrix(miner_cls: type[Any], input_kind: str) -> None:
    if input_kind == "pandas":
        m = miner_cls(_ONEHOT_PD, min_support=0.5)
    elif input_kind == "polars":
        m = miner_cls(pl.from_pandas(_ONEHOT_PD), min_support=0.5)
    elif input_kind == "pyarrow":
        pa = pytest.importorskip("pyarrow")
        m = miner_cls(pa.Table.from_pandas(_ONEHOT_PD), min_support=0.5)
    elif input_kind == "numpy":
        m = miner_cls(_ONEHOT_PD.to_numpy(dtype=bool), item_names=list(_ONEHOT_PD.columns), min_support=0.5)
    elif input_kind == "csr":
        m = miner_cls(
            sp.csr_matrix(_ONEHOT_PD.to_numpy(dtype=bool)), item_names=list(_ONEHOT_PD.columns), min_support=0.5
        )
    elif input_kind == "txn_pd":
        m = miner_cls.from_transactions(_TXN_PD, transaction_col="txn_id", item_col="item", min_support=0.5)
    elif input_kind == "txn_pl":
        m = miner_cls.from_transactions(_TXN_PL, transaction_col="txn_id", item_col="item", min_support=0.5)
    else:
        m = miner_cls.from_transactions(_TXN_LISTS, min_support=0.5)

    res = m.mine()
    assert m.fitted
    assert len(res) > 0


def test_lcm_mine_grouped_returns_closed_itemsets_only() -> None:
    df = pd.DataFrame(
        {
            "g": ["s1", "s1", "s1"],
            "a": [True, True, False],
            "b": [True, True, False],
            "c": [True, False, True],
        }
    )
    fpg = FPGrowth(df, min_support=0.5).mine_grouped("g")
    lcm = LCM(df, min_support=0.5).mine_grouped("g")
    # {a} and {b} have the exact same support/tidset as {a, b}, so LCM must emit only {a, b}.
    assert len(lcm) < len(fpg)
    lcm_sets = {frozenset(s) for s in lcm["itemsets"]}
    assert frozenset({"a", "b"}) in lcm_sets
    assert frozenset({"a"}) not in lcm_sets


def test_transactions_handles_over_128_duplicates_without_int8_overflow() -> None:
    df = pd.DataFrame({"txn": [1] * 256 + [2], "item": ["x"] * 256 + ["y"]})
    ohe = rusket.from_transactions(df, transaction_col="txn", item_col="item")
    assert bool(ohe.loc[0, "x"]) is True


def test_prefixspan_and_fpminer_validation_edge_cases() -> None:
    # 2-tuple of Python lists must not be misread as CSR arrays
    ps = PrefixSpan(cast(Any, ([1, 2], [2, 3])), min_support=1)
    assert len(ps.mine()) > 0
    # Float min_support uses ceil (0.5 of 3 = 2, not 1)
    ps3 = PrefixSpan([[1, 2], [2, 3], [1]], min_support=0.5)
    df = ps3.mine()
    assert (df["support"] >= 2).all()
    for bad in (0.0, -0.5, 1.5, math.nan):
        with pytest.raises(ValueError, match="min_support"):
            PrefixSpan([[1, 2]], min_support=bad).mine()

    fp = rusket.FPMiner(n_items=5)
    with pytest.raises(ValueError, match="min_support"):
        fp.mine(min_support=2.0)
    with pytest.raises(ValueError, match="max_len"):
        fp.mine(max_len=0)


# ---------------------------------------------------------------------------
# 3. Implicit recommenders across input types + UserKNN cosine check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "base_kw"),
    _IMPLICIT_SPECS,
    ids=lambda x: x.__name__ if isinstance(x, type) else "",
)
@pytest.mark.parametrize(
    "input_kind", ["csr", "numpy", "pandas_str", "pandas_int", "polars_str", "polars_int", "arrow", "duckdb"]
)
def test_implicit_recommender_input_type_matrix(cls: type[Any], base_kw: dict[str, Any], input_kind: str) -> None:
    if input_kind == "csr":
        model = cls(**base_kw).fit(_CSR)
    elif input_kind == "numpy":
        model = cls(**base_kw).fit(_CSR.toarray())
    elif input_kind == "pandas_str":
        model = cls.from_transactions(_REC_STR_PD, transaction_col="user_id", item_col="item_id", **base_kw).fit()
    elif input_kind == "pandas_int":
        model = cls.from_transactions(_REC_INT_PD, transaction_col="user_id", item_col="item_id", **base_kw).fit()
    elif input_kind == "polars_str":
        model = cls.from_transactions(_REC_STR_PL, transaction_col="user_id", item_col="item_id", **base_kw).fit()
    elif input_kind == "polars_int":
        model = cls.from_transactions(_REC_INT_PL, transaction_col="user_id", item_col="item_id", **base_kw).fit()
    elif input_kind == "arrow":
        pa = pytest.importorskip("pyarrow")
        model = cls.from_transactions(
            pa.Table.from_pandas(_REC_STR_PD), transaction_col="user_id", item_col="item_id", **base_kw
        ).fit()
    else:
        duckdb = pytest.importorskip("duckdb")
        con = duckdb.connect(":memory:")
        con.register("events", _REC_STR_PD)
        model = cls.from_transactions(
            con.sql("SELECT user_id, item_id FROM events"), transaction_col="user_id", item_col="item_id", **base_kw
        ).fit()

    assert model.fitted
    user_arg: Any = 0
    if cls is LightGCN:
        user_arg = next(iter(model._user_map.keys()))
    ids, scores = model.recommend_items(user_arg, n=10, exclude_seen=True)
    assert len(ids) == len(scores)
    assert np.all(np.isfinite(scores))
    # recommend_table must succeed for every implicit recommender (including LightGCN).
    tbl = model.recommend_table(n=2)
    assert tbl is not None


def test_user_knn_cosine_normalizes_rows_not_columns() -> None:
    # Users 0 and 1 have identical item vectors [1, 1, 0]; User 2 has [1, 1, 100].
    # With row-normalization, cosine(0, 1) == 1.0 >> cosine(0, 2) (~0.014).
    # With column-normalization (the old bug), item 2 had norm 100 so u0 & u2 got distorted.
    X = sp.csr_matrix(
        np.array(
            [
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 100.0],
            ],
            dtype=np.float32,
        )
    )
    model = UserKNN(method="cosine", k=3).fit(X)
    assert model.w_indptr is not None and model.w_indices is not None and model.w_data is not None
    row_start, row_end = int(model.w_indptr[0]), int(model.w_indptr[1])
    neigh = dict(
        zip(
            model.w_indices[row_start:row_end].tolist(),
            model.w_data[row_start:row_end].tolist(),
            strict=True,
        )
    )
    assert neigh[1] == pytest.approx(1.0, abs=1e-4)
    assert neigh[2] < 0.05


# ---------------------------------------------------------------------------
# 4. Sequential models across input types + weight_decay/lambda_
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", _SEQ_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("input_kind", ["pandas_str", "pandas_int", "polars_str", "arrow", "duckdb"])
def test_sequential_input_type_matrix(cls: type[Any], input_kind: str) -> None:
    extra: dict[str, Any] = {}
    if cls in (SASRec, BERT4Rec):
        extra = {"factors": 8, "iterations": 1, "seed": 42}
    elif cls is FPMC:
        extra = {"factors": 8, "iterations": 2, "seed": 42}
    elif cls is GRU4Rec:
        extra = {"factors": 8, "epochs": 1, "seed": 42}

    df = _SEQ_INT_PD if input_kind == "pandas_int" else _SEQ_STR_PD
    if input_kind in ("pandas_str", "pandas_int"):
        src: Any = df
    elif input_kind == "polars_str":
        src = pl.from_pandas(df)
    elif input_kind == "arrow":
        pa = pytest.importorskip("pyarrow")
        src = pa.Table.from_pandas(df)
    else:
        duckdb = pytest.importorskip("duckdb")
        con = duckdb.connect(":memory:")
        con.register("seq_events", df)
        src = con.sql("SELECT user_id, item_id, timestamp FROM seq_events")

    model = cls.from_transactions(
        src,
        transaction_col="user_id",
        item_col="item_id",
        timestamp_col="timestamp",
        **extra,
    ).fit()
    assert model.fitted

    model_any: Any = model
    if cls in (GRU4Rec, NextItemTransition, CoVisitation):
        ids, scores = model_any.recommend_items(["a", "b"], n=2)
    elif cls is FPMC:
        ids, scores = model_any.recommend_items(0, n=2)
    else:
        query_seq: list[Any] = [100, 200] if input_kind == "pandas_int" else ["a", "b"]
        ids, scores = model_any.recommend_items(query_seq, n=2)
    assert len(ids) == len(scores)
    assert np.all(np.isfinite(scores))


@pytest.mark.parametrize("cls", [SASRec, BERT4Rec], ids=lambda c: c.__name__)
def test_transformer_weight_decay_and_lambda_effective_in_python(cls: type) -> None:
    seqs = [[1, 2, 3, 4], [2, 3, 4, 5], [1, 3, 5, 6], [2, 4, 5, 6]]
    m0 = cls(factors=8, n_layers=1, max_seq=4, learning_rate=0.05, weight_decay=0.0, iterations=4, seed=7).fit(seqs)
    m_hi = cls(factors=8, n_layers=1, max_seq=4, learning_rate=0.05, weight_decay=0.5, iterations=4, seed=7).fit(seqs)
    assert float(np.sum(m0.item_factors**2)) > float(np.sum(m_hi.item_factors**2))

    # lambda_ takes effect when weight_decay is omitted
    ml0 = cls(factors=8, n_layers=1, max_seq=4, learning_rate=0.05, lambda_=0.0, iterations=4, seed=7).fit(seqs)
    ml_hi = cls(factors=8, n_layers=1, max_seq=4, learning_rate=0.05, lambda_=0.5, iterations=4, seed=7).fit(seqs)
    np.testing.assert_allclose(m0.item_factors, ml0.item_factors)
    np.testing.assert_allclose(m_hi.item_factors, ml_hi.item_factors)

    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="weight_decay"):
            cls(weight_decay=bad)
        with pytest.raises(ValueError, match="lambda_"):
            cls(lambda_=bad)


# ---------------------------------------------------------------------------
# 5. Persistence round-trips (.rusket & .pkl, before fit & after fit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "make_unfitted"),
    [
        (
            "als",
            lambda: ALS.from_transactions(
                _REC_INT_PL, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "ease",
            lambda: EASE.from_transactions(
                _REC_INT_PL, transaction_col="user_id", item_col="item_id", regularization=10.0
            ),
        ),
        (
            "svd",
            lambda: SVD.from_transactions(
                _REC_INT_PL, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "lightgcn_str",
            lambda: LightGCN.from_transactions(
                _REC_STR_PD, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "lightgcn_int",
            lambda: LightGCN.from_transactions(
                _REC_INT_PL, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "covisit",
            lambda: CoVisitation.from_transactions(
                _SEQ_STR_PD,
                transaction_col="user_id",
                item_col="item_id",
                timestamp_col="timestamp",
                event_weights={("a", "b"): 2.0},
            ),
        ),
        (
            "fpmc",
            lambda: FPMC.from_transactions(
                _SEQ_INT_PD,
                transaction_col="user_id",
                item_col="item_id",
                timestamp_col="timestamp",
                factors=4,
                iterations=2,
                seed=42,
            ),
        ),
        (
            "sasrec",
            lambda: SASRec.from_transactions(
                _SEQ_STR_PD, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "bert4rec",
            lambda: BERT4Rec.from_transactions(
                _SEQ_STR_PD, transaction_col="user_id", item_col="item_id", factors=4, iterations=2, seed=42
            ),
        ),
        (
            "gru4rec",
            lambda: GRU4Rec.from_transactions(
                _SEQ_INT_PD,
                transaction_col="user_id",
                item_col="item_id",
                user_col="user_id",
                factors=4,
                epochs=1,
                seed=42,
            ),
        ),
        (
            "transition",
            lambda: NextItemTransition.from_transactions(
                _SEQ_INT_PD, transaction_col="user_id", item_col="item_id", user_col="user_id"
            ),
        ),
        (
            "rules",
            lambda: RuleBasedRecommender.from_transactions(
                _REC_STR_PD, transaction_col="user_id", item_col="item_id", rules={"a": ["c"]}
            ),
        ),
    ],
)
@pytest.mark.parametrize("ext", [".rusket", ".pkl"])
def test_persistence_before_and_after_fit(name: str, make_unfitted: Any, ext: str, tmp_path: Path) -> None:
    unfitted = make_unfitted()
    unfit_path = tmp_path / f"{name}_unfit{ext}"
    unfitted.save(unfit_path)
    loaded_unfit = load_model(unfit_path)
    assert not loaded_unfit.fitted
    # Loading and fitting an unfitted saved model must succeed cleanly.
    fitted_from_loaded = loaded_unfit.fit()
    assert fitted_from_loaded.fitted

    fit_path = tmp_path / f"{name}_fit{ext}"
    fitted_from_loaded.save(fit_path)
    loaded_fit = load_model(fit_path)
    assert loaded_fit.fitted

    if name == "lightgcn_str":
        q: Any = "u1"
    elif name == "lightgcn_int":
        q = 10
    elif name in ("covisit", "gru4rec", "transition"):
        q = ["a", "b"] if name == "covisit" else [100, 200]
    elif name == "sasrec":
        q = ["a", "b"]
    elif name == "bert4rec":
        q = ["a", "b"]
    else:
        q = 0

    exp_i, exp_s = fitted_from_loaded.recommend_items(q, n=2)
    got_i, got_s = loaded_fit.recommend_items(q, n=2)
    assert list(got_i) == list(exp_i)
    np.testing.assert_allclose(got_s, exp_s, rtol=1e-5, atol=1e-5)


def test_fpmc_legacy_032_rusket_compat(tmp_path: Path) -> None:
    """Simulate 0.3.2 .rusket directories where _user_last_items/_user_seen_items were skipped."""
    # Unfitted 0.3.2 archive: missing _user_last_items and _user_seen_items -> fit() must still work.
    unfitted_dir = tmp_path / "fpmc_032_unfit.rusket"
    FPMC(factors=4, iterations=2, seed=42).save(unfitted_dir)
    manifest = json.loads((unfitted_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["attrs"].pop("_user_last_items", None)
    manifest["attrs"].pop("_user_seen_items", None)
    (unfitted_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    loaded_unfit = load_model(unfitted_dir)
    loaded_unfit.fit([[0, 1, 2], [1, 2, 3]])
    assert loaded_unfit.fitted
    ids, _ = loaded_unfit.recommend_items(0, n=2)
    assert len(ids) > 0

    # Fitted 0.3.2 archive with no _pending_sequences -> clear RuntimeError instead of AttributeError.
    fitted_dir = tmp_path / "fpmc_032_fit.rusket"
    FPMC(factors=4, iterations=2, seed=42).fit([[0, 1, 2], [1, 2, 3]]).save(fitted_dir)
    manifest_fit = json.loads((fitted_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_fit["attrs"].pop("_user_last_items", None)
    manifest_fit["attrs"].pop("_user_seen_items", None)
    manifest_fit["attrs"]["_pending_sequences"] = None
    (fitted_dir / "manifest.json").write_text(json.dumps(manifest_fit), encoding="utf-8")

    loaded_fit = load_model(fitted_dir)
    with pytest.raises(RuntimeError, match="older .rusket format"):
        loaded_fit.recommend_items(0, n=2)
