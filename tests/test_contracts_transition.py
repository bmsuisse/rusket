"""Contract tests for NextItemTransition sequential recommender."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import rusket

pl = pytest.importorskip("polars")


def test_transition_repr_unfitted_guards_and_validation() -> None:
    default_model = rusket.NextItemTransition()
    assert repr(default_model) == (
        "NextItemTransition(window=4, distance_decay=1.0, first_item_weight=0.0, "
        "min_item_groups=1, user_purchase_weight=0.0)"
    )
    assert default_model.fitted is False

    custom = rusket.NextItemTransition(
        window=2, distance_decay=0.5, first_item_weight=1.5, min_item_groups=2, user_purchase_weight=0.25
    )
    assert repr(custom) == (
        "NextItemTransition(window=2, distance_decay=0.5, first_item_weight=1.5, "
        "min_item_groups=2, user_purchase_weight=0.25)"
    )

    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rusket.NextItemTransition(user_purchase_weight=bad)

    with pytest.raises(TypeError):
        rusket.NextItemTransition(not_a_param=1)

    with pytest.raises(RuntimeError):
        default_model.recommend_items(["a"], n=3)
    with pytest.raises(RuntimeError):
        default_model.recommend_batch([["a"]], n=3)
    with pytest.raises(RuntimeError):
        default_model.recommend_table([["a"]], n=3)
    with pytest.raises(RuntimeError):
        default_model.predict_end_probability(["a"])
    with pytest.raises(RuntimeError):
        default_model.predict_end_probabilities([["a"]])
    with pytest.raises(RuntimeError):
        default_model.set_active_items(["a"])
    with pytest.raises(RuntimeError):
        _ = default_model.eligible_items
    with pytest.raises(NotImplementedError):
        _ = default_model.item_factors

    with pytest.raises(ValueError):
        default_model.fit()
    with pytest.raises(ValueError):
        rusket.NextItemTransition().fit([])
    with pytest.raises(ValueError):
        rusket.NextItemTransition().fit([[], []])

    fitted = default_model.fit([["a", "b"], ["b", "c"]])
    assert isinstance(fitted, rusket.NextItemTransition)
    assert default_model.fitted is True
    with pytest.raises(RuntimeError):
        default_model.fit([["a", "b"]])
    with pytest.raises(NotImplementedError):
        _ = default_model.item_factors


def test_transition_exact_distance_decay_and_anchor_scoring() -> None:
    seqs = [["a", "b", "c"], ["a", "b", "c"], ["a", "d"]]

    # distance_decay = 0.0 -> all look-back steps within window=2 weighted equally.
    m0 = rusket.NextItemTransition(
        window=2,
        distance_decay=0.0,
        first_item_weight=0.0,
        user_weight=0.0,
        context_weight=0.0,
        start_weight=0.0,
        popularity_weight=0.0,
    ).fit(seqs)
    i0, s0 = m0.recommend_items(["a", "b"], n=4)
    assert i0.tolist() == ["c", "b", "d", "a"]
    np.testing.assert_allclose(s0, [1.4, 0.4, 0.2, 0.0], rtol=1e-5, atol=1e-5)

    # distance_decay = 1.0 -> weight 1/d: from [a, b], c = 1*1.0 + 0.5*0.25 = 1.125.
    m1 = rusket.NextItemTransition(
        window=2,
        distance_decay=1.0,
        first_item_weight=0.0,
        user_weight=0.0,
        context_weight=0.0,
        start_weight=0.0,
        popularity_weight=0.0,
    ).fit(seqs)
    i1_a, s1_a = m1.recommend_items(["a"], n=4)
    assert i1_a.tolist() == ["b", "c", "d", "a"]
    np.testing.assert_allclose(s1_a, [0.5, 0.25, 0.25, 0.0], rtol=1e-5, atol=1e-5)

    i1_ab, s1_ab = m1.recommend_items(["a", "b"], n=4)
    assert i1_ab.tolist() == ["c", "b", "d", "a"]
    np.testing.assert_allclose(s1_ab, [1.125, 0.25, 0.125, 0.0], rtol=1e-5, atol=1e-5)

    # exclude_seen=True omits "a" and "b".
    excl_i, excl_s = m1.recommend_items(["a", "b"], n=4, exclude_seen=True)
    assert excl_i.tolist() == ["c", "d"]
    np.testing.assert_allclose(excl_s, [1.125, 0.125], rtol=1e-5, atol=1e-5)

    # distance_decay = 2.0 -> weight 1/d^2: from [a], b=4/7, d=2/7, c=1/7.
    m2 = rusket.NextItemTransition(
        window=2,
        distance_decay=2.0,
        first_item_weight=0.0,
        user_weight=0.0,
        context_weight=0.0,
        start_weight=0.0,
        popularity_weight=0.0,
    ).fit(seqs)
    i2, s2 = m2.recommend_items(["a"], n=4)
    assert i2.tolist() == ["b", "d", "c", "a"]
    np.testing.assert_allclose(s2, [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0, 0.0], rtol=1e-5, atol=1e-5)

    # First-item anchor transitions differentiate sequences sharing the same recent item "b".
    m_anc = rusket.NextItemTransition(
        window=1,
        distance_decay=1.0,
        first_item_weight=2.0,
        anchor_positions=2,
        user_weight=0.0,
        context_weight=0.0,
        start_weight=0.0,
        popularity_weight=0.0,
    ).fit([["a", "b", "c", "z"], ["x", "b", "y", "z"]])
    ia, sa = m_anc.recommend_items(["a", "b"], n=2)
    ix, sx = m_anc.recommend_items(["x", "b"], n=2)
    assert ia.tolist() == ["c", "y"]
    assert ix.tolist() == ["y", "c"]
    np.testing.assert_allclose(sa, [2.5, 0.5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sx, [2.5, 0.5], rtol=1e-5, atol=1e-5)


def test_transition_priors_active_items_sequence_and_batch_table() -> None:
    mp = rusket.NextItemTransition(
        window=1, user_weight=2.0, context_weight=1.0, start_weight=0.5, popularity_weight=0.25
    ).fit(
        [["a", "b"], ["a", "b"], ["c", "b"]],
        users=["u1", "u1", "u2"],
        contexts=["web", "web", "app"],
    )

    # Cold-start exact prior math: a=5/12, c=5/24, b=1/8; with u1+web adds 2.0+1.0 to a.
    cold_i, cold_s = mp.recommend_items([], n=3)
    assert cold_i.tolist() == ["a", "c", "b"]
    np.testing.assert_allclose(cold_s, [5.0 / 12.0, 5.0 / 24.0, 1.0 / 8.0], rtol=1e-5, atol=1e-5)

    u1_i, u1_s = mp.recommend_items([], n=3, user="u1", context="web")
    assert u1_i.tolist() == ["a", "c", "b"]
    np.testing.assert_allclose(u1_s, [3.0 + 5.0 / 12.0, 5.0 / 24.0, 1.0 / 8.0], rtol=1e-5, atol=1e-5)

    # Sequential state transitions for set_active_items and per-call active_items override.
    m = rusket.NextItemTransition(
        window=2,
        min_item_groups=2,
        user_weight=0.0,
        context_weight=0.0,
        start_weight=0.0,
        popularity_weight=0.0,
    ).fit(
        [["a", "b", "c"], ["a", "b", "c"], ["a", "rare"]],
        groups=["g1", "g2", "g3"],
        active_items=["a", "b"],
    )
    assert m.eligible_items == ["a", "b", "c"]

    # Initially active_items=["a", "b"] excludes "c".
    step1_i, _ = m.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert len(step1_i) == 0

    # Per-call active_items overrides the default filter without mutating model state.
    override_i, _ = m.recommend_items(["a", "b"], n=3, exclude_seen=True, active_items=["c"])
    assert override_i.tolist() == ["c"]
    after_override_i, _ = m.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert len(after_override_i) == 0

    # Updating default active_items to ["b", "c"] makes "c" appear.
    m.set_active_items(["b", "c"])
    step2_i, _ = m.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert step2_i.tolist() == ["c"]

    # Setting active_items to empty returns no results.
    m.set_active_items([])
    step3_i, step3_s = m.recommend_items(["a"], n=3)
    assert len(step3_i) == 0 and len(step3_s) == 0

    # Clearing active_items restores full eligible catalog.
    m.set_active_items(None)
    step4_i, _ = m.recommend_items(["a"], n=5)
    assert set(step4_i.tolist()) == {"a", "b", "c"}

    # Ragged recommend_batch and recommend_table output.
    b_items, b_scores = m.recommend_batch([["a"], ["a", "b", "c"]], n=2, exclude_seen=True)
    assert b_items == [["b", "c"], []]
    assert len(b_scores[0]) == 2 and len(b_scores[1]) == 0

    tbl = m.recommend_table([["a"], ["a", "b"]], n=2, users=["u1", "u2"])
    assert isinstance(tbl, rusket.Table)
    pa_dict = pa.table(tbl).to_pydict()
    assert pa_dict["user_id"] == ["u1", "u1", "u2", "u2"]
    assert pa_dict["item_id"] == ["b", "c", "c", "b"]


def test_transition_profiles_boosts_end_probs_and_from_transactions(tmp_path: Path) -> None:
    m_prof = rusket.NextItemTransition(recency_half_life=10.0, profile_top_k=5).fit(
        [["old_item"], ["fresh_item"], ["fresh_item"], ["boost_item"], ["boost_item"]],
        timestamps=[0.0, 100.0, 100.0, 100.0, 100.0],
        profile_tiers=[
            (2, ["u1|north", "u1|north", "u1|north", "u2|north", "u2|south"]),
            (1, ["north", "north", "north", "north", "south"]),
        ],
        boost_profiles=[
            (5.0, 2, ["p1", None, None, "p1", "p1"]),
        ],
    )

    t0_i, t0_s = m_prof.recommend_items([], n=3, profile=["u1|north", "north"])
    assert t0_i.tolist() == ["fresh_item", "old_item", "boost_item"]
    np.testing.assert_allclose(t0_s, [1.0, 0.5, 1.0 / 3.0], rtol=1e-5, atol=1e-5)

    # u2|north has count 1 < min_count 2 -> backs off to tier 1 ("north").
    t1_i, t1_s = m_prof.recommend_items([], n=3, profile=["u2|north", "north"])
    assert t1_i.tolist() == ["fresh_item", "boost_item", "old_item"]
    np.testing.assert_allclose(t1_s, [1.0, 0.5, 1.0 / 3.0], rtol=1e-5, atol=1e-5)

    # Applying boost=["p1"] adds 5.0 * RRF rank for p1 ("boost_item" rank 1, "old_item" rank 2).
    boost_i, boost_s = m_prof.recommend_items([], n=3, profile=["u1|north", "north"], boost=["p1"])
    assert boost_i.tolist() == ["boost_item", "old_item", "fresh_item"]
    np.testing.assert_allclose(boost_s, [5.0 + 1.0 / 3.0, 3.0, 1.0], rtol=1e-5, atol=1e-5)

    # End probability with and without context + batch parity.
    end_m = rusket.NextItemTransition().fit(
        [["a", "b"], ["a", "b"], ["a", "b", "c"], ["a", "b", "c"]],
        contexts=["short", "short", "long", "long"],
    )
    p_empty = end_m.predict_end_probability([])
    p_none = end_m.predict_end_probability(["a", "b"])
    p_short = end_m.predict_end_probability(["a", "b"], context="short")
    p_long = end_m.predict_end_probability(["a", "b"], context="long")
    p_full = end_m.predict_end_probability(["a", "b", "c"])
    assert p_empty == pytest.approx(0.0, abs=1e-6)
    assert p_short == pytest.approx(0.5802469, abs=1e-5)
    assert p_none == pytest.approx(0.4567901, abs=1e-5)
    assert p_long == pytest.approx(0.3580247, abs=1e-5)
    assert p_full == pytest.approx(0.6326531, abs=1e-5)
    assert p_short > p_none > p_long

    batch_probs = end_m.predict_end_probabilities(
        [["a"], ["a", "b"], ["a", "b", "c"]], contexts=["short", "short", "long"]
    )
    np.testing.assert_allclose(batch_probs, [0.1234568, 0.5802469, 0.7376093], rtol=1e-5, atol=1e-5)

    # from_transactions with datetime timestamps (pandas & polars) and portable persistence.
    df_pd = pd.DataFrame(
        {
            "doc": [1, 1, 2, 2, 3, 3],
            "ts": pd.to_datetime(
                ["2025-01-01", "2025-01-01", "2025-03-01", "2025-03-01", "2025-03-02", "2025-03-02"], utc=True
            ),
            "user": ["u1", "u1", "u1", "u1", "u2", "u2"],
            "region": ["eu", "eu", "eu", "eu", "us", "us"],
            "item": ["old", "x", "new", "x", "new", "y"],
        }
    )
    m_pd = rusket.NextItemTransition.from_transactions(
        df_pd,
        transaction_col="doc",
        item_col="item",
        timestamp_col="ts",
        user_col="user",
        profile_cols=["region"],
        profile_min_counts=[1],
        recency_half_life=15.0,
    ).fit()
    m_pl = rusket.NextItemTransition.from_transactions(
        pl.from_pandas(df_pd),
        transaction_col="doc",
        item_col="item",
        timestamp_col="ts",
        user_col="user",
        profile_cols=["region"],
        profile_min_counts=[1],
        recency_half_life=15.0,
    ).fit()

    pd_i, pd_s = m_pd.recommend_items([], n=3, profile={"region": "eu"})
    pl_i, pl_s = m_pl.recommend_items([], n=3, profile={"region": "eu"})
    assert pd_i[0] == "new"
    assert pl_i.tolist() == pd_i.tolist()
    np.testing.assert_allclose(pl_s, pd_s, rtol=1e-6, atol=1e-6)

    save_dir = tmp_path / "transition.rusket"
    m_pd.save(save_dir)
    loaded = rusket.load_model(save_dir)
    assert isinstance(loaded, rusket.NextItemTransition)
    l_i, l_s = loaded.recommend_items([], n=3, profile={"region": "eu"})
    assert l_i.tolist() == pd_i.tolist()
    np.testing.assert_allclose(l_s, pd_s, rtol=1e-6, atol=1e-6)
