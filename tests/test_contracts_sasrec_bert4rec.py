"""Contract tests for SASRec and BERT4Rec sequential recommenders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rusket
from rusket.sequential.sasrec import SASRec as SubmoduleSASRec

pl = pytest.importorskip("polars")


def test_sasrec_repr_and_init_validation() -> None:
    default_model = rusket.SASRec(use_cuda=False)
    assert repr(default_model) == (
        "SASRec(factors=64, n_layers=2, n_heads=1, max_seq=50, n_negatives=16, gbce_t=0.75, iterations=20)"
    )

    custom = SubmoduleSASRec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        lambda_=0.02,
        iterations=5,
        n_negatives=4,
        gbce_t=0.5,
        use_cuda=False,
    )
    assert repr(custom) == (
        "SASRec(factors=8, n_layers=1, n_heads=2, max_seq=6, n_negatives=4, gbce_t=0.5, iterations=5)"
    )
    assert custom.weight_decay == pytest.approx(0.02)
    assert custom.lambda_ == pytest.approx(0.02)

    explicit_wd = rusket.SASRec(lambda_=0.05, weight_decay=0.01, use_cuda=False)
    assert explicit_wd.weight_decay == pytest.approx(0.01)
    assert explicit_wd.lambda_ == pytest.approx(0.05)

    for bad in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rusket.SASRec(lambda_=bad, use_cuda=False)
        with pytest.raises(ValueError):
            rusket.SASRec(weight_decay=bad, use_cuda=False)

    with pytest.raises(TypeError):
        rusket.SASRec(unknown_param=123, use_cuda=False)


def test_sasrec_lifecycle_and_rust_validation() -> None:
    model = rusket.SASRec(factors=4, n_layers=1, max_seq=4, iterations=1, seed=42, use_cuda=False)
    assert model.fitted is False

    with pytest.raises(RuntimeError):
        model.recommend_items(0, n=3)
    with pytest.raises(RuntimeError):
        _ = model.item_factors
    with pytest.raises(ValueError):
        model.fit()

    fitted = model.fit([[1, 2, 3], [2, 3, 4]])
    assert isinstance(fitted, rusket.SASRec)
    assert model.fitted is True

    with pytest.raises(RuntimeError):
        model.fit([[1, 2, 3]])

    with pytest.raises(TypeError):
        model.recommend_items(True, n=2)

    bad_cases: list[dict[str, Any]] = [
        {"factors": 0},
        {"factors": 5, "n_heads": 2},
        {"factors": 4, "dropout": -0.1},
        {"factors": 4, "dropout": 1.0},
        {"factors": 4, "gbce_t": -0.1},
        {"factors": 4, "gbce_t": 1.1},
    ]
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            rusket.SASRec(iterations=1, seed=42, use_cuda=False, **bad_kwargs).fit([[1, 2, 3], [2, 3, 4]])


def test_sasrec_deterministic_fit_recommend_and_edges(tmp_path: Path) -> None:
    seqs = [[1, 2, 3, 4], [2, 3, 4, 5], [1, 3, 4, 5], [1, 2, 4, 5]] * 4
    m1 = rusket.SASRec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        iterations=5,
        n_negatives=4,
        gbce_t=0.75,
        seed=42,
        use_cuda=False,
    ).fit(seqs)
    m2 = SubmoduleSASRec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        iterations=5,
        n_negatives=4,
        gbce_t=0.75,
        seed=42,
        use_cuda=False,
    ).fit(seqs)

    assert m1.item_factors.shape == (6, 8)
    assert np.all(np.isfinite(m1.item_factors))
    np.testing.assert_allclose(m1.item_factors, m2.item_factors, rtol=1e-6, atol=1e-6)

    u0_ids, u0_scores = m1.recommend_items(0, n=5, exclude_seen=True)
    assert u0_ids.tolist() == [5]
    assert len(u0_scores) == 1 and np.all(np.isfinite(u0_scores))
    u0_ids_2, u0_scores_2 = m2.recommend_items(0, n=5, exclude_seen=True)
    assert u0_ids_2.tolist() == u0_ids.tolist()
    np.testing.assert_allclose(u0_scores_2, u0_scores, rtol=1e-6, atol=1e-6)

    all_ids, all_scores = m1.recommend_items(0, n=5, exclude_seen=False)
    assert len(all_ids) == 5
    assert set(all_ids.tolist()) == {1, 2, 3, 4, 5}
    assert len(all_scores) == 5 and np.all(np.isfinite(all_scores))
    assert np.all(np.diff(all_scores) <= 0.0)
    np.testing.assert_allclose(all_scores[all_ids.tolist().index(5)], u0_scores[0], rtol=1e-6, atol=1e-6)
    all_ids_2, all_scores_2 = m2.recommend_items(0, n=5, exclude_seen=False)
    assert all_ids_2.tolist() == all_ids.tolist()
    np.testing.assert_allclose(all_scores_2, all_scores, rtol=1e-6, atol=1e-6)

    seq_ids, seq_scores = m1.recommend_items([1, 2], n=3, exclude_seen=True)
    assert len(seq_ids) == 3
    assert set(seq_ids.tolist()) == {3, 4, 5}
    assert len(seq_scores) == 3 and np.all(np.isfinite(seq_scores))
    assert np.all(np.diff(seq_scores) <= 0.0)
    seq_ids_2, seq_scores_2 = m2.recommend_items([1, 2], n=3, exclude_seen=True)
    assert seq_ids_2.tolist() == seq_ids.tolist()
    np.testing.assert_allclose(seq_scores_2, seq_scores, rtol=1e-6, atol=1e-6)

    # Edge cases: n=0, empty sequence, unknown user ID, all-seen exclusion produces no pad ID 0.
    empty_n0_ids, empty_n0_scores = m1.recommend_items([1, 2], n=0)
    assert len(empty_n0_ids) == 0 and len(empty_n0_scores) == 0

    empty_seq_ids, empty_seq_scores = m1.recommend_items([], n=3)
    assert len(empty_seq_ids) == 0 and len(empty_seq_scores) == 0

    unk_ids, unk_scores = m1.recommend_items(999, n=3)
    assert len(unk_ids) == 0 and len(unk_scores) == 0

    all_seen_ids, all_seen_scores = m1.recommend_items([1, 2, 3, 4, 5], n=5, exclude_seen=True)
    assert len(all_seen_ids) == 0 and len(all_seen_scores) == 0

    # Save / load round-trip via portable .rusket format preserves recommendations.
    save_dir = tmp_path / "sasrec.rusket"
    m1.save(save_dir)
    loaded = rusket.load_model(save_dir)
    assert isinstance(loaded, rusket.SASRec)
    l_ids, l_scores = loaded.recommend_items([1, 2], n=3, exclude_seen=True)
    assert l_ids.tolist() == seq_ids.tolist()
    np.testing.assert_allclose(l_scores, seq_scores, rtol=1e-5, atol=1e-5)


def test_sasrec_from_transactions_pandas_polars_and_time_aware() -> None:
    df_pd = pd.DataFrame(
        {
            "user": ["u1", "u1", "u1", "u2", "u2", "u2"],
            "item": ["apple", "banana", "cherry", "banana", "cherry", "date"],
            "ts": [1000 + 86400 * 2, 1000, 1000 + 86400, 2000, 2000 + 86400, 2000 + 86400 * 4],
        }
    )

    with pytest.raises(ValueError, match="timestamp_col"):
        rusket.SASRec.from_transactions(df_pd, transaction_col="user", item_col="item", time_aware=True, use_cuda=False)

    unfitted = SubmoduleSASRec.from_transactions(
        df_pd,
        transaction_col="user",
        item_col="item",
        timestamp_col="ts",
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=5,
        iterations=3,
        seed=11,
        time_aware=True,
        max_time_steps=10,
        use_cuda=False,
    )
    assert unfitted.fitted is False
    fitted_pd = unfitted.fit()
    assert fitted_pd.fitted is True
    assert fitted_pd.item_factors.shape == (5, 8)

    recs_pd, scores_pd = fitted_pd.recommend_items(
        ["banana", "cherry"], timestamps=[1000, 1000 + 86400], n=4, exclude_seen=True
    )
    assert set(recs_pd.tolist()) == {"apple", "date"}
    assert np.all(np.isfinite(scores_pd))

    # Unknown string items only -> empty result.
    unk_recs, unk_scores = fitted_pd.recommend_items(["nonexistent"], n=3)
    assert len(unk_recs) == 0 and len(unk_scores) == 0

    # Polars DataFrame input gives identical recommendations.
    df_pl = pl.from_pandas(df_pd)
    fitted_pl = rusket.SASRec.from_transactions(
        df_pl,
        transaction_col="user",
        item_col="item",
        timestamp_col="ts",
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=5,
        iterations=3,
        seed=11,
        time_aware=True,
        max_time_steps=10,
        use_cuda=False,
    ).fit()
    recs_pl, scores_pl = fitted_pl.recommend_items(
        ["banana", "cherry"], timestamps=[1000, 1000 + 86400], n=4, exclude_seen=True
    )
    assert recs_pl.tolist() == recs_pd.tolist()
    np.testing.assert_allclose(scores_pl, scores_pd, rtol=1e-6, atol=1e-6)


def test_bert4rec_repr_validation_and_lifecycle() -> None:
    default_model = rusket.BERT4Rec(use_cuda=False)
    assert repr(default_model) == (
        "BERT4Rec(factors=64, n_layers=2, n_heads=1, max_seq=50, "
        "mask_prob=0.2, n_negatives=16, gbce_t=0.75, iterations=20)"
    )

    custom = rusket.BERT4Rec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        mask_prob=0.3,
        lambda_=0.02,
        iterations=5,
        n_negatives=4,
        gbce_t=0.5,
        use_cuda=False,
    )
    assert repr(custom) == (
        "BERT4Rec(factors=8, n_layers=1, n_heads=2, max_seq=6, mask_prob=0.3, n_negatives=4, gbce_t=0.5, iterations=5)"
    )
    assert custom.weight_decay == pytest.approx(0.02)

    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            rusket.BERT4Rec(lambda_=bad, use_cuda=False)
        with pytest.raises(ValueError):
            rusket.BERT4Rec(weight_decay=bad, use_cuda=False)

    with pytest.raises(TypeError):
        rusket.BERT4Rec(bad_arg=1, use_cuda=False)

    unfitted = rusket.BERT4Rec(factors=4, n_layers=1, max_seq=4, iterations=1, seed=42, use_cuda=False)
    with pytest.raises(RuntimeError):
        unfitted.recommend_items(0, n=3)
    with pytest.raises(RuntimeError):
        _ = unfitted.item_factors
    with pytest.raises(ValueError):
        unfitted.fit()

    fitted = unfitted.fit([["a", "b", "c"], ["b", "c", "d"]])
    assert isinstance(fitted, rusket.BERT4Rec)
    assert unfitted.fitted is True
    with pytest.raises(RuntimeError):
        unfitted.fit([["a", "b", "c"]])

    bad_bert_cases: list[dict[str, Any]] = [
        {"factors": 0},
        {"factors": 5, "n_heads": 2},
        {"factors": 4, "mask_prob": -0.1},
        {"factors": 4, "mask_prob": 1.1},
        {"factors": 4, "dropout": 1.0},
        {"factors": 4, "gbce_t": 1.5},
    ]
    for bad_kwargs in bad_bert_cases:
        with pytest.raises(ValueError):
            rusket.BERT4Rec(iterations=1, seed=42, use_cuda=False, **bad_kwargs).fit([[1, 2, 3], [2, 3, 4]])


def test_bert4rec_deterministic_recommend_from_transactions_and_persistence(tmp_path: Path) -> None:
    seqs = [["a", "b", "c", "d"], ["b", "c", "d", "e"], ["a", "c", "d", "e"]] * 4
    model = rusket.BERT4Rec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        mask_prob=0.25,
        iterations=5,
        n_negatives=4,
        gbce_t=0.75,
        seed=42,
        use_cuda=False,
    ).fit(seqs)

    model2 = rusket.BERT4Rec(
        factors=8,
        n_layers=1,
        n_heads=2,
        max_seq=6,
        mask_prob=0.25,
        iterations=5,
        n_negatives=4,
        gbce_t=0.75,
        seed=42,
        use_cuda=False,
    ).fit(seqs)

    # n_items=5 -> item_factors has n_items + 2 = 7 rows (pad + 5 items + MASK).
    assert model.item_factors.shape == (7, 8)
    assert np.all(np.isfinite(model.item_factors))
    np.testing.assert_allclose(model.item_factors, model2.item_factors, rtol=1e-6, atol=1e-6)

    u0_ids, u0_scores = model.recommend_items(0, n=5, exclude_seen=True)
    assert u0_ids.tolist() == ["e"]
    assert len(u0_scores) == 1 and np.all(np.isfinite(u0_scores))
    u0_ids_2, u0_scores_2 = model2.recommend_items(0, n=5, exclude_seen=True)
    assert u0_ids_2.tolist() == u0_ids.tolist()
    np.testing.assert_allclose(u0_scores_2, u0_scores, rtol=1e-6, atol=1e-6)

    seq_ids, seq_scores = model.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert len(seq_ids) == 3
    assert set(seq_ids.tolist()) == {"c", "d", "e"}
    assert len(seq_scores) == 3 and np.all(np.isfinite(seq_scores))
    assert np.all(np.diff(seq_scores) <= 0.0)
    seq_ids_2, seq_scores_2 = model2.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert seq_ids_2.tolist() == seq_ids.tolist()
    np.testing.assert_allclose(seq_scores_2, seq_scores, rtol=1e-6, atol=1e-6)

    incl_ids, incl_scores = model.recommend_items(["a", "b"], n=5, exclude_seen=False)
    assert len(incl_ids) == 5
    assert set(incl_ids.tolist()) == {"a", "b", "c", "d", "e"}
    assert np.all(np.isfinite(incl_scores))
    assert np.all(np.diff(incl_scores) <= 0.0)

    # Empty prefix and unseen-only prefix produce identical global predictions.
    empty_ids, empty_scores = model.recommend_items([], n=3, exclude_seen=True)
    unseen_ids, unseen_scores = model.recommend_items(["zzz"], n=3, exclude_seen=True)
    assert len(empty_ids) == 3
    assert len(set(empty_ids.tolist())) == 3
    assert set(empty_ids.tolist()).issubset({"a", "b", "c", "d", "e"})
    assert len(empty_scores) == 3 and np.all(np.isfinite(empty_scores))
    assert np.all(np.diff(empty_scores) <= 0.0)
    assert unseen_ids.tolist() == empty_ids.tolist()
    np.testing.assert_allclose(unseen_scores, empty_scores, rtol=1e-6, atol=1e-6)

    # n=0 and all-seen with exclude_seen=True return empty arrays.
    n0_ids, n0_scores = model.recommend_items(["a", "b"], n=0)
    assert len(n0_ids) == 0 and len(n0_scores) == 0
    seen_all_ids, seen_all_scores = model.recommend_items(["a", "b", "c", "d", "e"], n=5, exclude_seen=True)
    assert len(seen_all_ids) == 0 and len(seen_all_scores) == 0

    # from_transactions with pandas & polars + timestamp sorting.
    df_pd = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u2"],
            "item_id": ["c", "a", "b", "b", "c", "d"],
            "ts": [3, 1, 2, 1, 2, 3],
        }
    )
    m_pd = rusket.BERT4Rec.from_transactions(
        df_pd,
        transaction_col="user_id",
        item_col="item_id",
        timestamp_col="ts",
        factors=8,
        n_layers=1,
        iterations=3,
        seed=7,
        use_cuda=False,
    ).fit()
    m_pl = rusket.BERT4Rec.from_transactions(
        pl.from_pandas(df_pd),
        transaction_col="user_id",
        item_col="item_id",
        timestamp_col="ts",
        factors=8,
        n_layers=1,
        iterations=3,
        seed=7,
        use_cuda=False,
    ).fit()
    pd_ids, pd_scores = m_pd.recommend_items(0, n=3, exclude_seen=True)
    pl_ids, pl_scores = m_pl.recommend_items(0, n=3, exclude_seen=True)
    assert pd_ids.tolist() == ["d"]
    assert pl_ids.tolist() == pd_ids.tolist()
    np.testing.assert_allclose(pl_scores, pd_scores, rtol=1e-6, atol=1e-6)

    # Persistence round-trip.
    save_dir = tmp_path / "bert4rec.rusket"
    model.save(save_dir)
    loaded = rusket.load_model(save_dir)
    assert isinstance(loaded, rusket.BERT4Rec)
    l_ids, l_scores = loaded.recommend_items(["a", "b"], n=3, exclude_seen=True)
    assert l_ids.tolist() == seq_ids.tolist()
    np.testing.assert_allclose(l_scores, seq_scores, rtol=1e-5, atol=1e-5)
