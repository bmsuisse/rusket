"""Regression tests for v0.5.0 safety, correctness, and ergonomics fixes."""

from __future__ import annotations

import importlib
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from scipy import sparse as sp

import rusket
from rusket import _rusket as _rust


def test_sequential_models_reject_corrupt_json_state() -> None:
    # Corrupted dimensions / truncated buffers must raise ValueError instead of panicking.
    for cls_name in ("SasRecModel", "Bert4RecModel", "Gru4RecModel", "NextItemTransitionModel"):
        cls = getattr(_rust, cls_name)
        with pytest.raises(ValueError):
            cls.from_json_str("{}")

    sasrec = rusket.SASRec(factors=4, n_layers=1, n_heads=2, max_seq=4, iterations=1, seed=42).fit(
        [[0, 1, 2], [1, 2, 0]]
    )
    assert sasrec._rust_model is not None
    bad_sasrec = json.loads(sasrec._rust_model.to_json_str())
    bad_sasrec["item_emb"] = bad_sasrec["item_emb"][:-1]
    with pytest.raises(ValueError, match="item_emb"):
        _rust.SasRecModel.from_json_str(json.dumps(bad_sasrec))

    bert = rusket.BERT4Rec(factors=4, n_layers=1, n_heads=2, max_seq=4, iterations=1, seed=42).fit(
        [[0, 1, 2], [1, 2, 0]]
    )
    assert bert._rust_model is not None
    bad_bert = json.loads(bert._rust_model.to_json_str())
    bad_bert["pos_emb"] = []
    with pytest.raises(ValueError, match="pos_emb"):
        _rust.Bert4RecModel.from_json_str(json.dumps(bad_bert))

    gru = rusket.GRU4Rec(factors=4, max_seq=4, epochs=1, batch_size=2, seed=42).fit([[0, 1, 2], [1, 2, 0]])
    assert gru._rust_model is not None
    bad_gru = json.loads(gru._rust_model.to_json_str())
    bad_gru["w_ir"] = [0.0]
    with pytest.raises(ValueError, match="w_ir"):
        _rust.Gru4RecModel.from_json_str(json.dumps(bad_gru))

    tr = rusket.NextItemTransition(window=2).fit([[0, 1, 2], [1, 2, 0]])
    assert tr._rust_model is not None
    bad_tr = json.loads(tr._rust_model.to_json_str())
    bad_tr["window"] = 0
    with pytest.raises(ValueError, match="window"):
        _rust.NextItemTransitionModel.from_json_str(json.dumps(bad_tr))


def test_svd_batch_recommend_maps_external_labels() -> None:
    train_df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "item_id": ["a", "b", "b", "c", "a", "c"],
            "rating": [5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
        }
    )
    model = rusket.SVD.from_transactions(
        train_df, user_col="user_id", item_col="item_id", rating_col="rating", factors=4, iterations=5, seed=42
    ).fit()
    for fmt in ("pandas", "polars"):
        recs = model.batch_recommend(n=2, exclude_seen=False, format=fmt)
        users = set(recs["user_id"].to_list() if fmt == "polars" else recs["user_id"].tolist())
        items = set(recs["item_id"].to_list() if fmt == "polars" else recs["item_id"].tolist())
        assert users == {"u1", "u2", "u3"}
        assert items.issubset({"a", "b", "c"})


def test_hupm_string_items_pandas_and_polars() -> None:
    df_pd = pd.DataFrame(
        {
            "tx": [1, 1, 2, 2, 3, 3],
            "item": ["apple", "bread", "apple", "milk", "bread", "milk"],
            "profit": [5.0, 10.0, 5.0, 8.0, 10.0, 8.0],
        }
    )
    res_pd = rusket.HUPM.from_transactions(
        df_pd, transaction_col="tx", item_col="item", utility_col="profit", min_utility=10.0
    ).mine()
    assert not res_pd.empty
    assert all(isinstance(x, str) for row in res_pd["itemset"] for x in row)

    df_pl = pl.from_pandas(df_pd)
    res_pl = rusket.HUPM.from_transactions(
        df_pl, transaction_col="tx", item_col="item", utility_col="profit", min_utility=10.0
    ).mine()
    assert not res_pl.empty
    assert all(isinstance(x, str) for row in res_pl["itemset"] for x in row)


def test_mine_grouped_and_rules_grouped_dispatch_pandas() -> None:
    df_hupm = pd.DataFrame(
        {
            "store": ["A", "A", "A", "A", "B", "B"],
            "tx": [1, 1, 2, 2, 1, 1],
            "item": [1, 2, 1, 3, 2, 3],
            "util": [5.0, 6.0, 5.0, 7.0, 4.0, 9.0],
        }
    )
    res_hupm = rusket.HUPM.mine_grouped(
        df_hupm, group_col="store", transaction_col="tx", item_col="item", utility_col="util", min_utility=8.0
    )
    assert "store" in res_hupm.columns
    assert not res_hupm.empty

    df_ps = pd.DataFrame(
        {
            "store": ["A", "A", "A", "A", "B", "B"],
            "user": [1, 1, 2, 2, 1, 1],
            "ts": [1, 2, 1, 2, 1, 2],
            "item": [10, 20, 10, 20, 30, 40],
        }
    )
    res_ps = rusket.PrefixSpan.mine_grouped(
        df_ps, group_col="store", user_col="user", time_col="ts", item_col="item", min_support=1
    )
    assert "store" in res_ps.columns
    assert not res_ps.empty

    df_freq = pd.DataFrame(
        {
            "store": ["A", "A", "A"],
            "support": [0.8, 0.8, 0.6],
            "itemsets": [frozenset(["a"]), frozenset(["b"]), frozenset(["a", "b"])],
        }
    )
    miner = rusket.FPGrowth(pd.DataFrame({"a": [True]}), min_support=0.5)
    rules = miner.rules_grouped(df_freq, group_col="store", num_itemsets=10, metric="confidence", min_threshold=0.5)
    assert "store" in rules.columns
    assert not rules.empty


def test_transactions_drops_nulls_and_arrow_without_polars() -> None:
    df_nulls = pd.DataFrame(
        {
            "tx": [1, 1, None, 2, 2],
            "item": ["a", None, "b", "a", "c"],
        }
    )
    ohe = rusket.from_transactions(df_nulls, transaction_col="tx", item_col="item")
    assert set(ohe.columns) == {"a", "c"}

    csr, names = rusket.from_transactions_csr(
        pd.DataFrame({"tx": ["t1", "t1", None, "t2", "t2"], "item": ["a", None, "b", "a", "c"]}),
        transaction_col="tx",
        item_col="item",
    )
    assert sorted(names) == ["a", "c"]
    assert csr.shape == (2, 2)

    tbl = pa.table({"tx": [1, 1, 2, 2], "item": ["x", "y", "x", "z"]})
    with patch.dict(sys.modules, {"polars": None}):
        res_tbl = rusket.from_transactions(tbl, transaction_col="tx", item_col="item")
    assert isinstance(res_tbl, pa.Table)
    assert set(res_tbl.column_names) == {"x", "y", "z"}


def test_recommender_hybrid_handles_large_n_zero_n_and_all_seen() -> None:
    csr = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float32))
    als = rusket.ALS(factors=2, iterations=3, seed=42).fit(csr)
    emb = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], dtype=np.float32)
    rec = rusket.Recommender(model=als, item_embeddings=emb)

    ids_large, scores_large = rec.recommend_for_user(0, n=10, alpha=0.5)
    assert list(ids_large) == [2]
    assert np.all(np.isfinite(scores_large))

    ids_zero, scores_zero = rec.recommend_for_user(0, n=0, alpha=0.5)
    assert ids_zero.size == 0
    assert scores_zero.size == 0


def test_legacy_mining_shims_and_lazy_evaluation() -> None:
    fpgrowth_mod = importlib.import_module("rusket.fpgrowth")
    eclat_mod = importlib.import_module("rusket.eclat")
    hupm_mod = importlib.import_module("rusket.hupm")
    prefixspan_mod = importlib.import_module("rusket.prefixspan")

    assert fpgrowth_mod.FPGrowth is rusket.FPGrowth
    assert eclat_mod.Eclat is rusket.Eclat
    assert hupm_mod.HUPM is rusket.HUPM
    assert prefixspan_mod.PrefixSpan is rusket.PrefixSpan
