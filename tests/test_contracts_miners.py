"""Contract tests for Miner and RuleMinerMixin."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import rusket
from rusket.model import Miner, RuleMinerMixin

pl = pytest.importorskip("polars")


def make_onehot_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bread": [True, True, True, False, True, False],
            "milk": [True, True, True, True, False, False],
            "butter": [True, True, False, False, False, True],
            "eggs": [False, False, False, True, False, True],
        }
    )


def test_miner_abstract_and_init_validation() -> None:
    """Miner is abstract and rejects unknown kwargs in __init__."""
    assert issubclass(rusket.FPGrowth, Miner)
    assert issubclass(rusket.FPGrowth, RuleMinerMixin)

    df = make_onehot_df()
    with pytest.raises(TypeError):
        Miner(df)  # type: ignore[abstract]  # ty: ignore[abstract-class-instantiation]

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        rusket.FPGrowth(df, bogus_kwarg=123)

    # Item names inferred from Pandas, Polars, PyArrow, or explicit list
    m_pd = rusket.FPGrowth(df, min_support=0.5)
    assert m_pd.item_names == ["bread", "milk", "butter", "eggs"]
    assert m_pd.fitted is False

    m_pa = rusket.FPGrowth(pa.Table.from_pandas(df), min_support=0.5)
    assert m_pa.item_names == ["bread", "milk", "butter", "eggs"]

    m_np = rusket.FPGrowth(df.to_numpy(dtype=bool), item_names=["a", "b", "c", "d"], min_support=0.5)
    assert m_np.item_names == ["a", "b", "c", "d"]


def test_miner_from_transactions_types_and_type_preservation() -> None:
    """Miner.from_transactions supports lists, Pandas, Polars, PyArrow and preserves output types."""
    txns = [
        ["bread", "milk", "butter"],
        ["bread", "milk"],
        ["bread", "milk"],
        ["milk", "eggs"],
    ]
    rows = [(f"t{idx}", item) for idx, basket in enumerate(txns) for item in basket]
    txn_pd = pd.DataFrame(rows, columns=pd.Index(["txn_id", "item"]))
    txn_pl = pl.DataFrame({"txn_id": [r[0] for r in rows], "item": [r[1] for r in rows]})
    txn_pa = pa.Table.from_pandas(txn_pd)

    m_list = rusket.FPGrowth.from_transactions(txns, min_support=0.5)
    res_list = m_list.mine()
    assert isinstance(res_list, pd.DataFrame)
    assert frozenset({"bread", "milk"}) in {frozenset(s) for s in res_list["itemsets"]}

    m_pd = rusket.FPGrowth.from_transactions(txn_pd, transaction_col="txn_id", item_col="item", min_support=0.5)
    res_pd = m_pd.mine()
    assert isinstance(res_pd, pd.DataFrame)
    assert {frozenset(s) for s in res_pd["itemsets"]} == {frozenset(s) for s in res_list["itemsets"]}

    # Polars input preserves Polars output
    m_pl = rusket.FPGrowth.from_transactions(txn_pl, transaction_col="txn_id", item_col="item", min_support=0.5)
    res_pl = m_pl.mine()
    assert isinstance(res_pl, pl.DataFrame)
    assert {frozenset(s) for s in res_pl["itemsets"].to_list()} == {frozenset(s) for s in res_list["itemsets"]}

    # PyArrow input preserves PyArrow Table output
    m_pa = rusket.FPGrowth.from_transactions(txn_pa, transaction_col="txn_id", item_col="item", min_support=0.5)
    res_pa = m_pa.mine()
    assert isinstance(res_pa, pa.Table)
    assert "itemsets" in res_pa.column_names
    assert "support" in res_pa.column_names

    # min_item_count filters rare items
    m_filtered = rusket.FPGrowth.from_transactions(txns, min_item_count=3, min_support=0.25)
    assert m_filtered.item_names is not None
    assert set(m_filtered.item_names) == {"bread", "milk"}

    # Invalid input type raises TypeError
    with pytest.raises(TypeError):
        rusket.FPGrowth.from_transactions({"a": 1})  # type: ignore[arg-type]


def test_miner_fit_predict_and_rule_cache_invalidation_sequence() -> None:
    """predict auto-fits, caches results, re-fits on kwargs, and fit invalidates rule cache."""
    df = pd.DataFrame(
        {
            "bread": [True, True, True, False, False],
            "milk": [True, True, True, False, False],
            "eggs": [True, False, False, True, True],
        }
    )
    miner = rusket.FPGrowth(df, min_support=0.5, use_colnames=True)
    assert miner.fitted is False

    # First predict auto-fits
    res1 = miner.predict()
    assert miner.fitted is True
    sets1 = {frozenset(s) for s in res1["itemsets"]}
    assert frozenset({"bread", "milk"}) in sets1

    # Second predict with no kwargs returns identical result
    res2 = miner.predict()
    assert {frozenset(s) for s in res2["itemsets"]} == sets1

    # Cart recommendation uses mined rules
    recs_before = miner.recommend_for_cart(["bread"], n=5)
    assert recs_before == ["milk"]

    # Re-fitting with a stricter threshold where no 2-itemset survives invalidates cached rules
    fitted_self = miner.fit(min_support=0.9)
    assert isinstance(fitted_self, rusket.FPGrowth)
    assert len(miner.predict()) == 0
    assert miner.recommend_for_cart(["bread"], n=5) == []

    # predict with explicit kwargs re-fits to lower threshold
    res_low = miner.predict(min_support=0.5)
    assert frozenset({"bread", "milk"}) in {frozenset(s) for s in res_low["itemsets"]}


def test_miner_mine_grouped_and_fit_grouped_pandas_polars_and_validation() -> None:
    """mine_grouped and fit_grouped preserve DataFrame types, handle empty outputs, and validate args."""
    df = pd.DataFrame(
        {
            "store": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "a": [True, True, True, False, False, False],
            "b": [True, True, False, True, True, True],
            "c": [False, False, False, True, True, True],
        }
    )
    miner_pd = rusket.FPGrowth(df, min_support=0.6, use_colnames=True)
    grouped_pd = miner_pd.mine_grouped("store")
    assert isinstance(grouped_pd, pd.DataFrame)
    assert list(grouped_pd.columns) == ["store", "support", "itemsets"]
    s1_sets = {frozenset(s) for s in grouped_pd[grouped_pd["store"] == "S1"]["itemsets"]}
    s2_sets = {frozenset(s) for s in grouped_pd[grouped_pd["store"] == "S2"]["itemsets"]}
    assert frozenset({"a", "b"}) in s1_sets
    assert frozenset({"b", "c"}) in s2_sets
    assert frozenset({"a"}) not in s2_sets

    # fit_grouped returns the miner instance
    returned = miner_pd.fit_grouped("store")
    assert isinstance(returned, rusket.FPGrowth)

    # Empty result when threshold excludes all patterns
    empty_pd = miner_pd.mine_grouped("store", min_support=1.0, max_len=1)
    assert isinstance(empty_pd, pd.DataFrame)
    # Only items with 100% support in a group survive
    assert frozenset({"a"}) in {frozenset(s) for s in empty_pd[empty_pd["store"] == "S1"]["itemsets"]}

    all_false = pd.DataFrame({"store": ["S1", "S1"], "a": [False, False], "b": [False, False]})
    empty_all_pd = rusket.FPGrowth(all_false, min_support=0.5).mine_grouped("store")
    assert isinstance(empty_all_pd, pd.DataFrame)
    assert len(empty_all_pd) == 0
    assert list(empty_all_pd.columns) == ["store", "support", "itemsets"]

    # Polars path preserves Polars type (non-empty and empty)
    pl_df = pl.from_pandas(df)
    grouped_pl = rusket.FPGrowth(pl_df, min_support=0.6, use_colnames=True).mine_grouped("store")
    assert isinstance(grouped_pl, pl.DataFrame)
    assert grouped_pl.columns == ["store", "support", "itemsets"]
    assert grouped_pl.height == len(grouped_pd)

    empty_all_pl = rusket.FPGrowth(pl.from_pandas(all_false), min_support=0.5).mine_grouped("store")
    assert isinstance(empty_all_pl, pl.DataFrame)
    assert empty_all_pl.height == 0
    assert empty_all_pl.columns == ["store", "support", "itemsets"]

    # Validation errors
    for bad_support in (0.0, -0.1, 1.5, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="min_support"):
            miner_pd.mine_grouped("store", min_support=bad_support)

    for bad_len in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="max_len"):
            miner_pd.mine_grouped("store", max_len=bad_len)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        miner_pd.mine_grouped("store", unknown_flag=True)

    with pytest.raises(TypeError):
        rusket.FPGrowth(np.array([[1, 0], [0, 1]], dtype=bool), min_support=0.5).mine_grouped("store")


def test_rule_miner_mixin_association_rules_and_rules_grouped() -> None:
    """RuleMinerMixin generates association rules, preserves Polars type, and supports rules_grouped."""
    df = pd.DataFrame(
        {
            "bread": [True, True, True, False, False, False],
            "milk": [True, True, True, False, False, False],
            "eggs": [True, True, False, True, False, False],
        }
    )
    # Auto-fits when association_rules is called before fit()
    miner = rusket.FPGrowth(df, min_support=0.3, use_colnames=True)
    rules = miner.association_rules(
        metric="confidence", min_threshold=0.8, return_metrics=["support", "confidence", "lift"]
    )
    assert miner.fitted is True
    assert isinstance(rules, pd.DataFrame)
    assert list(rules.columns) == ["antecedents", "consequents", "support", "confidence", "lift"]
    assert len(rules) > 0
    assert bool((rules["confidence"] >= 0.8 - 1e-9).all())

    # Empty mined itemsets -> empty rules DataFrame with requested columns
    empty_miner = rusket.FPGrowth(pd.DataFrame({"a": [False, False], "b": [False, False]}), min_support=0.5)
    empty_rules = empty_miner.association_rules(return_metrics=["support", "confidence"])
    assert isinstance(empty_rules, pd.DataFrame)
    assert len(empty_rules) == 0
    assert list(empty_rules.columns) == ["antecedents", "consequents", "support", "confidence"]

    # Polars input -> Polars rules DataFrame
    pl_miner = rusket.FPGrowth(pl.from_pandas(df), min_support=0.3, use_colnames=True)
    pl_rules = pl_miner.association_rules(metric="confidence", min_threshold=0.8)
    assert isinstance(pl_rules, pl.DataFrame)
    assert pl_rules.height > 0

    # rules_grouped on Pandas and Polars grouped frequent itemsets
    grouped_df = pd.DataFrame(
        {
            "store": ["A", "A", "A", "B", "B", "B"],
            "x": [True, True, False, True, True, True],
            "y": [True, True, False, True, True, True],
            "z": [False, False, True, False, False, False],
        }
    )
    g_miner = rusket.FPGrowth(grouped_df, min_support=0.5, use_colnames=True)
    freq_pd = g_miner.mine_grouped("store")
    rules_g_pd = g_miner.rules_grouped(freq_pd, group_col="store", num_itemsets={"A": 3, "B": 3}, min_threshold=0.8)
    assert isinstance(rules_g_pd, pd.DataFrame)
    assert set(rules_g_pd["store"].unique()) == {"A", "B"}

    # Default num_itemsets=None falls back to miner transaction count
    rules_g_default = g_miner.rules_grouped(freq_pd, group_col="store", min_threshold=0.8)
    assert isinstance(rules_g_default, pd.DataFrame)
    assert len(rules_g_default) > 0

    freq_pl = rusket.FPGrowth(pl.from_pandas(grouped_df), min_support=0.5, use_colnames=True).mine_grouped("store")
    rules_g_pl = g_miner.rules_grouped(freq_pl, group_col="store", num_itemsets=3, min_threshold=0.8)
    assert isinstance(rules_g_pl, pl.DataFrame)
    assert rules_g_pl.height > 0


def test_rule_miner_mixin_recommend_for_cart_and_deprecated_recommend_items() -> None:
    """recommend_for_cart ranks unseen consequents and recommend_items warns as deprecated alias."""
    df = pd.DataFrame(
        {
            "a": [True, True, True, True, False, False],
            "b": [True, True, True, False, False, False],
            "c": [True, True, False, True, True, False],
            "d": [False, False, False, False, True, True],
        }
    )
    miner = rusket.FPGrowth(df, min_support=0.3, use_colnames=True)
    recs_all = miner.recommend_for_cart(["a"], n=5)
    assert "a" not in recs_all
    assert "b" in recs_all
    assert len(recs_all) <= 5

    # Respects n limit
    recs_one = miner.recommend_for_cart(["a"], n=1)
    assert len(recs_one) == 1
    assert recs_one[0] == recs_all[0]

    # Empty cart or unknown item yields no suggestions
    assert miner.recommend_for_cart([], n=5) == []
    assert miner.recommend_for_cart(["unknown_item"], n=5) == []

    # Deprecated alias emits DeprecationWarning and matches recommend_for_cart
    with pytest.warns(DeprecationWarning, match="recommend_for_cart"):
        deprecated_recs = miner.recommend_items(["a"], n=5)
    assert deprecated_recs == recs_all

    # Works when miner was constructed from Polars DataFrame too
    pl_miner = rusket.FPGrowth(pl.from_pandas(df), min_support=0.3, use_colnames=True)
    assert pl_miner.recommend_for_cart(["a"], n=5) == recs_all
