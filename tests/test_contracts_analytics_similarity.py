"""Contract tests for CUDA/GPU config, analytics helpers, similarity, and lazy package surface."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import rusket


def test_top_level_package_dir_contains_public_exports() -> None:
    """Top-level rusket dir() returns sorted public export names."""
    exported = dir(rusket)
    assert exported == sorted(exported)
    for name in (
        "ALS",
        "BaseModel",
        "FPGrowth",
        "Table",
        "customer_saturation",
        "disable_cuda",
        "enable_cuda",
        "find_substitutes",
        "is_cuda_enabled",
        "load_model",
        "similar_items",
    ):
        assert name in exported


def test_find_substitutes_filters_sorts_and_handles_boundaries() -> None:
    """find_substitutes keeps single-item rules with lift < max_lift, sorted by (lift, confidence)."""
    rules = pd.DataFrame(
        {
            "antecedents": [{"A"}, {"B"}, {"C"}, {"D", "E"}, {"F"}, {"G"}],
            "consequents": [{"X"}, {"Y"}, {"Z"}, {"W"}, {"P", "Q"}, {"R"}],
            "support": [0.1, 0.2, 0.3, 0.1, 0.1, 0.2],
            "confidence": [0.5, 0.2, 0.4, 0.1, 0.1, 0.3],
            "lift": [0.5, 0.5, 0.8, 0.2, 0.3, 0.25],
        }
    )
    original_copy = rules.copy()

    subs = rusket.find_substitutes(rules, max_lift=0.8)

    assert isinstance(subs, pd.DataFrame)
    assert list(subs.index) == [0, 1, 2]
    assert list(subs["antecedents"]) == [{"G"}, {"B"}, {"A"}]
    assert list(subs["consequents"]) == [{"R"}, {"Y"}, {"X"}]
    assert np.allclose(subs["lift"].to_numpy(), [0.25, 0.5, 0.5])
    assert np.allclose(subs["confidence"].to_numpy(), [0.3, 0.2, 0.5])
    # Caller DataFrame must remain unmodified
    assert list(rules["lift"]) == list(original_copy["lift"])


def test_find_substitutes_empty_and_no_matches() -> None:
    """find_substitutes returns an empty DataFrame when nothing qualifies or input is empty."""
    high_lift = pd.DataFrame(
        {
            "antecedents": [{"A"}],
            "consequents": [{"B"}],
            "support": [0.5],
            "confidence": [0.9],
            "lift": [1.2],
        }
    )
    res = rusket.find_substitutes(high_lift, max_lift=0.8)
    assert isinstance(res, pd.DataFrame)
    assert len(res) == 0

    empty_rules = pd.DataFrame(columns=pd.Index(["antecedents", "consequents", "support", "confidence", "lift"]))
    res_empty = rusket.find_substitutes(empty_rules)
    assert isinstance(res_empty, pd.DataFrame)
    assert len(res_empty) == 0


def test_customer_saturation_category_item_and_precedence() -> None:
    """customer_saturation computes unique_count, saturation_pct, deciles, and category precedence."""
    rows: list[tuple[int, str, str]] = [
        (1, "C1", "I1"),
        (1, "C1", "I2"),  # duplicate category for user 1
        (1, "C2", "I3"),
        (1, "C3", "I4"),
        (1, "C4", "I5"),
        (2, "C1", "I1"),
        (2, "C2", "I2"),
    ]
    for uid in range(3, 11):
        rows.append((uid, "C1", "I1"))
    df = pd.DataFrame(rows, columns=pd.Index(["user_id", "cat", "item"]))

    sat_cat = rusket.customer_saturation(df, user_col="user_id", category_col="cat")
    assert list(sat_cat.columns) == ["user_id", "unique_count", "saturation_pct", "decile"]
    assert len(sat_cat) == 10
    assert list(sat_cat.index) == list(range(10))
    # Sorted descending by saturation_pct
    pcts = sat_cat["saturation_pct"].to_numpy()
    assert bool(np.all(pcts[:-1] >= pcts[1:]))
    assert int(sat_cat.iloc[0]["user_id"]) == 1
    assert int(sat_cat.iloc[0]["unique_count"]) == 4
    assert math.isclose(float(sat_cat.iloc[0]["saturation_pct"]), 1.0, rel_tol=1e-6)
    assert int(sat_cat.iloc[0]["decile"]) == 1
    assert int(sat_cat.iloc[1]["user_id"]) == 2
    assert int(sat_cat.iloc[1]["unique_count"]) == 2
    assert math.isclose(float(sat_cat.iloc[1]["saturation_pct"]), 0.5, rel_tol=1e-6)
    assert int(sat_cat.iloc[-1]["decile"]) == 10

    # item_col only: user 1 has 5 unique items out of 5
    sat_item = rusket.customer_saturation(df, user_col="user_id", item_col="item")
    u1_item = sat_item[sat_item["user_id"] == 1].iloc[0]
    assert int(u1_item["unique_count"]) == 5
    assert math.isclose(float(u1_item["saturation_pct"]), 1.0, rel_tol=1e-6)

    # Both provided: category_col takes precedence
    sat_both = rusket.customer_saturation(df, user_col="user_id", category_col="cat", item_col="item")
    assert list(sat_both["unique_count"]) == list(sat_cat["unique_count"])


def test_customer_saturation_rejects_missing_target_columns() -> None:
    """customer_saturation raises ValueError when neither category_col nor item_col is given."""
    df = pd.DataFrame({"user_id": [1, 2], "item": ["a", "b"]})
    with pytest.raises(ValueError, match="category_col or item_col"):
        rusket.customer_saturation(df, user_col="user_id")


def test_similar_items_cosine_tie_breaking_and_active_mask() -> None:
    """similar_items computes exact cosine similarity with ascending-ID tie breaks and active_mask."""
    item_factors = np.array(
        [
            [1.0, 0.0],  # 0: target
            [0.6, 0.8],  # 1: cos = 0.6
            [0.6, -0.8],  # 2: cos = 0.6 (tie with item 1 -> 1 before 2)
            [0.0, 0.0],  # 3: zero norm -> cos = 0.0
            [-1.0, 0.0],  # 4: opposite -> cos = -1.0
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(user_factors, item_factors)

    ids, scores = rusket.similar_items(model, item_id=0, n=10)
    assert ids.dtype == np.int32
    assert scores.dtype == np.float32
    assert ids.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(scores, np.array([0.6, 0.6, 0.0, -1.0], dtype=np.float32), atol=1e-6)

    # Active mask restricts candidates to items 2 and 4
    mask = np.array([True, False, True, False, True], dtype=np.bool_)
    m_ids, m_scores = rusket.similar_items(model, item_id=0, n=5, active_mask=mask)
    assert m_ids.tolist() == [2, 4]
    np.testing.assert_allclose(m_scores, np.array([0.6, -1.0], dtype=np.float32), atol=1e-6)

    # All-False mask returns empty arrays
    empty_ids, empty_scores = rusket.similar_items(model, item_id=0, n=5, active_mask=np.zeros(5, dtype=np.bool_))
    assert empty_ids.tolist() == []
    assert empty_scores.tolist() == []


def test_similar_items_edge_cases_and_validation() -> None:
    """similar_items handles n<=0, zero-norm target, and rejects invalid arguments."""
    item_factors = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(user_factors, item_factors)

    # n == 0 and n < 0 return empty typed arrays
    for bad_n in (0, -3):
        ids, scores = rusket.similar_items(model, item_id=0, n=bad_n)
        assert ids.dtype == np.int32 and ids.size == 0
        assert scores.dtype == np.float32 and scores.size == 0

    # Zero-norm target vector yields empty arrays
    z_ids, z_scores = rusket.similar_items(model, item_id=1, n=5)
    assert z_ids.size == 0 and z_scores.size == 0

    # Out-of-bounds item_id
    for bad_id in (-1, 3):
        with pytest.raises(ValueError, match="out of bounds"):
            rusket.similar_items(model, item_id=bad_id, n=2)

    # Invalid active_mask shapes/dtypes
    with pytest.raises(ValueError, match="active_mask"):
        rusket.similar_items(model, item_id=0, n=2, active_mask=np.array([True, False], dtype=np.bool_))
    with pytest.raises(ValueError, match="active_mask"):
        rusket.similar_items(model, item_id=0, n=2, active_mask=np.array([1, 0, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="active_mask"):
        rusket.similar_items(model, item_id=0, n=2, active_mask=np.ones((1, 3), dtype=np.bool_))

    # Unfitted model raises RuntimeError
    unfitted = rusket.ALS(factors=2, use_cuda=False)
    with pytest.raises(RuntimeError):
        rusket.similar_items(unfitted, item_id=0, n=2)
