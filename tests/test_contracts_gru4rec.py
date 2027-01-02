"""Contract tests for GRU4Rec sequential recommender."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import rusket

pl = pytest.importorskip("polars")


def test_gru4rec_repr_unfitted_guards_and_fit_validation() -> None:
    default_model = rusket.GRU4Rec()
    assert repr(default_model) == (
        "GRU4Rec(factors=64, max_seq=32, epochs=10, batch_size=64, learning_rate=0.003, predict_end=True)"
    )
    assert default_model.fitted is False
    assert default_model.is_quantized is False
    assert default_model.context_slot_names == []

    with pytest.raises(TypeError):
        rusket.GRU4Rec(not_a_param=1)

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
        default_model.quantize_int8()
    with pytest.raises(RuntimeError):
        _ = default_model.item_factors
    with pytest.raises(RuntimeError):
        _ = default_model.aux_token_embeddings
    with pytest.raises(RuntimeError):
        _ = default_model.raw_item_embeddings
    with pytest.raises(RuntimeError):
        _ = default_model.user_factors
    with pytest.raises(ValueError):
        default_model.fit()

    # No eligible items after min_item_groups raises ValueError.
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=4, epochs=1, min_item_groups=3, seed=1).fit([["a", "b"], ["a", "c"]])

    # Length mismatches for users and contexts raise ValueError.
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=4, epochs=1, seed=1).fit([["a", "b"], ["b", "c"]], users=["u1"])
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=4, epochs=1, seed=1).fit([["a", "b"], ["b", "c"]], contexts=["web"])
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=4, epochs=1, seed=1).fit([["a", "b"], ["b", "c"]], contexts={"ch": ["web"]})
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=4, epochs=1, seed=1).fit([["a", "b"], ["b", "c"]], contexts=[{"ch": "web"}, "bad_row"])

    # Double fit raises RuntimeError.
    m = rusket.GRU4Rec(factors=4, epochs=1, batch_size=2, seed=42)
    fitted = m.fit([["a", "b"], ["b", "c"]])
    assert isinstance(fitted, rusket.GRU4Rec)
    assert m.fitted is True
    with pytest.raises(RuntimeError):
        m.fit([["a", "b"]])


def test_gru4rec_full_and_sampled_softmax_eos_and_table() -> None:
    seqs = [["a", "b", "c"], ["b", "c", "d"], ["c", "d", "e"]] * 4
    g_full = rusket.GRU4Rec(
        factors=8,
        max_seq=4,
        epochs=15,
        batch_size=4,
        learning_rate=0.02,
        sampled_softmax_threshold=1024,
        unknown_dropout=0.0,
        context_dropout=0.0,
        predict_end=True,
        seed=42,
    ).fit(seqs)

    g_full_2 = rusket.GRU4Rec(
        factors=8,
        max_seq=4,
        epochs=15,
        batch_size=4,
        learning_rate=0.02,
        sampled_softmax_threshold=1024,
        unknown_dropout=0.0,
        context_dropout=0.0,
        predict_end=True,
        seed=42,
    ).fit(seqs)

    assert g_full.item_factors.shape == (5, 8)
    assert g_full.aux_token_embeddings.shape == (0, 8)
    assert g_full.raw_item_embeddings.shape == (8, 8)
    assert g_full.user_factors.shape == (1, 8)
    np.testing.assert_allclose(g_full.item_factors, g_full_2.item_factors, rtol=1e-6, atol=1e-6)

    ids_full, scores_full = g_full.recommend_items(["a"], n=3)
    assert len(ids_full) == 3
    assert "b" in ids_full.tolist()
    assert len(set(ids_full.tolist())) == 3
    assert set(ids_full.tolist()).issubset({"a", "b", "c", "d", "e"})
    assert len(scores_full) == 3 and np.all(np.isfinite(scores_full))
    assert np.all(np.diff(scores_full) <= 0.0)

    ids_full_b, scores_full_b = g_full.recommend_items(["b"], n=3)
    assert len(ids_full_b) == 3 and "c" in ids_full_b.tolist()
    assert len(scores_full_b) == 3 and np.all(np.isfinite(scores_full_b))
    assert np.all(np.diff(scores_full_b) <= 0.0)

    ids_full_2, scores_full_2 = g_full_2.recommend_items(["a"], n=3)
    assert ids_full_2.tolist() == ids_full.tolist()
    np.testing.assert_allclose(scores_full_2, scores_full, rtol=1e-6, atol=1e-6)

    # prefix= alias produces identical result; passing both or neither raises TypeError.
    ids_kw, scores_kw = g_full.recommend_items(prefix=["a"], n=3)
    assert ids_kw.tolist() == ids_full.tolist()
    np.testing.assert_allclose(scores_kw, scores_full, rtol=1e-6, atol=1e-6)

    with pytest.raises(TypeError):
        g_full.recommend_items()
    with pytest.raises(TypeError):
        g_full.recommend_items(["a"], prefix=["a"])

    # EOS head predictions and batch parity.
    p_end = g_full.predict_end_probability(["c", "d", "e"])
    p_empty = g_full.predict_end_probability(sequence=[])
    assert 0.0 <= p_empty <= 1.0
    assert 0.0 <= p_end <= 1.0
    assert p_end > p_empty
    assert g_full_2.predict_end_probability(["c", "d", "e"]) == pytest.approx(p_end, rel=1e-6, abs=1e-6)
    assert g_full_2.predict_end_probability(sequence=[]) == pytest.approx(p_empty, rel=1e-6, abs=1e-6)

    batch_p = g_full.predict_end_probabilities([[], ["c", "d", "e"]])
    np.testing.assert_allclose(batch_p, [p_empty, p_end], rtol=1e-6, atol=1e-6)

    with pytest.raises(TypeError):
        g_full.predict_end_probability()
    with pytest.raises(TypeError):
        g_full.predict_end_probability(["a"], sequence=["a"])

    # Sampled softmax path (n_items=5 > threshold=2) produces finite deterministic scores and Table.
    g_sampled = rusket.GRU4Rec(
        factors=8,
        max_seq=4,
        epochs=15,
        batch_size=4,
        learning_rate=0.02,
        sampled_softmax_threshold=2,
        n_negatives=2,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit(seqs)
    g_sampled_2 = rusket.GRU4Rec(
        factors=8,
        max_seq=4,
        epochs=15,
        batch_size=4,
        learning_rate=0.02,
        sampled_softmax_threshold=2,
        n_negatives=2,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit(seqs)
    s_ids, s_scores = g_sampled.recommend_items(["a"], n=3)
    assert len(s_ids) == 3
    assert "b" in s_ids.tolist()
    assert len(set(s_ids.tolist())) == 3
    assert set(s_ids.tolist()).issubset({"a", "b", "c", "d", "e"})
    assert len(s_scores) == 3 and np.all(np.isfinite(s_scores))
    assert np.all(np.diff(s_scores) <= 0.0)
    s_ids_2, s_scores_2 = g_sampled_2.recommend_items(["a"], n=3)
    assert s_ids_2.tolist() == s_ids.tolist()
    np.testing.assert_allclose(s_scores_2, s_scores, rtol=1e-6, atol=1e-6)

    batch_items, batch_scores = g_sampled.recommend_batch([["a"], ["b"]], n=2)
    assert "b" in batch_items[0]
    assert "c" in batch_items[1]
    tbl = g_sampled.recommend_table([["a"], ["b"]], n=2)
    assert isinstance(tbl, rusket.Table)
    pa_dict = pa.table(tbl).to_pydict()
    assert pa_dict["user_id"] == ["0", "0", "1", "1"]
    assert pa_dict["item_id"] == [*batch_items[0], *batch_items[1]]
    np.testing.assert_allclose(
        pa_dict["score"],
        np.concatenate([batch_scores[0], batch_scores[1]]),
        rtol=1e-5,
        atol=1e-5,
    )

    tbl_users = g_sampled.recommend_table([["a"], ["b"]], n=1, users=["u1", "u2"])
    pa_users = pa.table(tbl_users).to_pydict()
    assert pa_users["user_id"] == ["u1", "u2"]
    assert pa_users["item_id"] == [batch_items[0][0], batch_items[1][0]]

    # Ragged recommend_batch, empty active_items, unknown active_items, n=0, and long prefix truncation.
    r_items, r_scores = g_full.recommend_batch([["a"], ["a", "b", "c", "d", "e"]], n=3, exclude_seen=True)
    assert len(r_items) == 2
    assert "a" not in r_items[0] and len(r_items[0]) == 3
    assert r_items[1] == []
    assert len(r_scores[0]) == 3 and len(r_scores[1]) == 0

    for empty_case in (
        g_full.recommend_items(["a"], n=0),
        g_full.recommend_items(["a"], n=3, active_items=[]),
        g_full.recommend_items(["a"], n=3, active_items=["not_in_vocab"]),
    ):
        assert len(empty_case[0]) == 0 and len(empty_case[1]) == 0

    # Long prefix exceeding max_seq=4 still succeeds with finite scores.
    long_ids, long_scores = g_full.recommend_items(["a", "b", "c", "d", "a", "b"], n=2)
    assert len(long_ids) == 2 and np.all(np.isfinite(long_scores))


def test_gru4rec_group_filtering_multislot_contexts_and_validation() -> None:
    mg = rusket.GRU4Rec(factors=4, epochs=2, min_item_groups=2, min_user_groups=2, seed=42).fit(
        [["a", "b"], ["a", "c"], ["a", "b"]],
        users=["u1", "u2", "u1"],
        groups=["g1", "g2", "g3"],
    )
    # Items "a" and "b" appear in >=2 groups; "c" is filtered out. Only "u1" appears in >=2 groups.
    assert mg.item_factors.shape == (2, 4)
    assert mg.user_factors.shape == (2, 4)
    recs, _ = mg.recommend_items(["a"], n=5, user="u1")
    assert set(recs.tolist()) == {"a", "b"}

    gm = rusket.GRU4Rec(factors=8, epochs=2, seed=42).fit(
        [["a", "b"], ["b", "c"]],
        contexts={"ch": ["web", "app"], "rg": ["eu", "us"]},
    )
    assert gm.context_slot_names == ["ch", "rg"]

    seq_ids, seq_scores = gm.recommend_items(["a"], n=2, contexts=["web", "eu"])
    dict_ids, dict_scores = gm.recommend_items(["a"], n=2, contexts={"ch": "web", "rg": "eu"})
    assert seq_ids.tolist() == dict_ids.tolist()
    np.testing.assert_allclose(seq_scores, dict_scores, rtol=1e-6, atol=1e-6)

    # All-None row contexts are accepted cleanly.
    none_ids, _ = gm.recommend_batch([["a"], ["b"]], n=2, contexts=[None, None])
    assert len(none_ids) == 2 and len(none_ids[0]) == 2

    # Validation errors on conflicting/malformed context arguments.
    with pytest.raises(ValueError):
        gm.recommend_items(["a"], context="web", contexts={"ch": "web"})
    with pytest.raises(ValueError):
        gm.recommend_items(["a"], context="web")
    with pytest.raises(ValueError):
        gm.recommend_items(["a"], contexts=["only_one"])
    bad_scalar_ctx: Any = "scalar_str"
    with pytest.raises(ValueError):
        gm.recommend_items(["a"], contexts=bad_scalar_ctx)
    with pytest.raises(ValueError):
        gm.recommend_batch([["a"], ["b"]], contexts=["web", "app"])
    with pytest.raises(ValueError):
        gm.recommend_batch([["a"], ["b"]], contexts={"ch": ["web"]})
    with pytest.raises(ValueError):
        gm.recommend_batch([["a"], ["b"]], contexts=[{"ch": "web"}, "not_a_dict"])


def test_gru4rec_quantize_inplace_copy_warm_start_and_from_transactions(tmp_path: Path) -> None:
    seqs = [["a", "b", "c"], ["x", "y", "z"]] * 8
    base = rusket.GRU4Rec(
        factors=8,
        max_seq=6,
        epochs=20,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        predict_end=True,
        seed=42,
    ).fit(seqs)

    assert base.is_quantized is False
    q_copy = base.quantize_int8(inplace=False)
    assert base.is_quantized is False
    assert q_copy.is_quantized is True

    fp_ids, _ = base.recommend_items(["a"], n=3)
    qc_ids, qc_scores = q_copy.recommend_items(["a"], n=3)
    assert fp_ids[0] == "b"
    assert qc_ids[0] == "b"
    assert np.all(np.isfinite(qc_scores))

    # In-place quantization mutates state and remains valid if invoked again.
    q_in = base.quantize_int8(inplace=True)
    assert isinstance(q_in, rusket.GRU4Rec)
    assert base.is_quantized is True
    assert q_in.is_quantized is True
    qi_ids, qi_scores = base.recommend_items(["a"], n=3)
    assert qi_ids.tolist() == qc_ids.tolist()
    np.testing.assert_allclose(qi_scores, qc_scores, rtol=1e-6, atol=1e-6)

    # Calling quantize_int8 again on already-quantized model preserves behavior.
    base.quantize_int8(inplace=True)
    assert base.is_quantized is True
    qi2_ids, _ = base.recommend_items(["a"], n=3)
    assert qi2_ids.tolist() == qc_ids.tolist()

    # Warm-start error cases: unfitted source or mismatched factors.
    unfitted_src = rusket.GRU4Rec(factors=8, epochs=1)
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=8, epochs=1, seed=1).fit(seqs, warm_start=unfitted_src)
    with pytest.raises(ValueError):
        rusket.GRU4Rec(factors=16, epochs=1, seed=1).fit(seqs, warm_start=q_copy)

    # Warm-start with typed events transfers target + auxiliary tokens.
    typed_seqs = [
        [("sec", "home"), ("item", "a"), ("item", "b")],
        [("sec", "work"), ("item", "x"), ("item", "y")],
    ] * 8
    m_typed = rusket.GRU4Rec(factors=8, epochs=15, batch_size=4, learning_rate=0.02, unknown_dropout=0.0, seed=7).fit(
        typed_seqs, target_event_type="item"
    )
    assert m_typed.aux_token_embeddings.shape == (2, 8)
    assert m_typed.item_factors.shape == (4, 8)
    assert m_typed.raw_item_embeddings.shape == (3 + 4 + 2, 8)

    m_typed_ws = rusket.GRU4Rec(factors=8, epochs=2, batch_size=4, seed=9).fit(
        [*typed_seqs, [("sec", "home"), ("sec", "garden"), ("item", "a"), ("item", "c")]],
        target_event_type="item",
        warm_start=m_typed,
    )
    assert m_typed_ws.item_factors.shape == (5, 8)
    assert m_typed_ws.aux_token_embeddings.shape == (3, 8)
    ws_ids, _ = m_typed_ws.recommend_items([("sec", "home")], n=10)
    assert set(ws_ids.tolist()) == {"a", "b", "c", "x", "y"}

    # from_transactions with polars and pandas produce identical results.
    df_pd = pd.DataFrame(
        {
            "doc": [1, 1, 2, 2, 3, 3, 4, 4],
            "pos": [2, 1, 1, 2, 1, 2, 1, 2],
            "user": ["u1", "u1", "u1", "u1", "u2", "u2", "u2", "u2"],
            "ctx": ["web", "web", "web", "web", "app", "app", "app", "app"],
            "item": ["b", "a", "a", "b", "x", "y", "x", "y"],
        }
    )
    m_pd = rusket.GRU4Rec.from_transactions(
        df_pd,
        transaction_col="doc",
        item_col="item",
        timestamp_col="pos",
        user_col="user",
        context_col="ctx",
        factors=8,
        epochs=10,
        batch_size=4,
        seed=5,
        predict_end=False,
    ).fit()
    m_pl = rusket.GRU4Rec.from_transactions(
        pl.from_pandas(df_pd),
        transaction_col="doc",
        item_col="item",
        timestamp_col="pos",
        user_col="user",
        context_col="ctx",
        factors=8,
        epochs=10,
        batch_size=4,
        seed=5,
        predict_end=False,
    ).fit()
    pd_i, pd_s = m_pd.recommend_items(["a"], n=4, user="u1", context="web")
    pl_i, pl_s = m_pl.recommend_items(["a"], n=4, user="u1", context="web")
    assert pd_i.tolist() == pl_i.tolist()
    np.testing.assert_allclose(pd_s, pl_s, rtol=1e-6, atol=1e-6)
    with pytest.raises(RuntimeError):
        m_pd.predict_end_probability(["a"])

    # Portable persistence round-trip preserves quantization state and predictions.
    save_dir = tmp_path / "gru_q.rusket"
    q_copy.save(save_dir)
    loaded = rusket.load_model(save_dir)
    assert isinstance(loaded, rusket.GRU4Rec)
    assert loaded.is_quantized is True
    l_ids, l_scores = loaded.recommend_items(["a"], n=3)
    assert l_ids.tolist() == qc_ids.tolist()
    np.testing.assert_allclose(l_scores, qc_scores, rtol=1e-6, atol=1e-6)
