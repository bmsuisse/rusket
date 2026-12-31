"""Deterministic synthetic regression tests for Wave 1-5b audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import rusket
from rusket import _rusket as _rust  # type: ignore[attr-defined]

# ── GRU4Rec, ONNX, MLflow, evaluate_next_item ─────────────────────────────────


def test_gru4rec_v050_positional_compat_and_eos_negative() -> None:
    # v0.5.0 positional __init__ order: (..., min_user_groups=1, seed=42, verbose=0)
    m = rusket.GRU4Rec(8, 8, 2, 4, 0.01, 1e-4, 4, 16, 0.0, 0.0, 5.0, 1, 1, 99, 0)
    assert m.seed == 99
    assert m.verbose == 0

    df = pd.DataFrame(
        {
            "txn": ["t1", "t1", "t2", "t2"],
            "item": ["a", "b", "b", "a"],
            "ts": [1, 2, 1, 2],
            "u": ["u1", "u1", "u2", "u2"],
            "c": ["c1", "c1", "c2", "c2"],
            "g": ["g1", "g1", "g2", "g2"],
        }
    )
    # v0.5.0 positional from_transactions order: (data, txn, item, ts, user, context, group, verbose)
    m_tx = rusket.GRU4Rec.from_transactions(df, "txn", "item", "ts", "u", "c", "g", 0, factors=8, epochs=1, max_seq=6)
    assert m_tx.verbose == 0
    m_tx.fit()
    # Positional recommend_batch on Rust model: (prefixes, k, users, contexts, exclude_seen, active_items, multi_contexts)
    ids, scores = m_tx._rust_model.recommend_batch([[0]], 2, [0], [0], False)
    assert ids.shape == (1, 2)
    assert np.all(np.isfinite(scores))

    # Typed events with non-target aux prefix token: EOS head must still fit cleanly.
    seqs = [[("section", "ext"), ("item", "x"), ("item", "y")]] * 8
    tm = rusket.GRU4Rec(
        factors=8,
        max_seq=8,
        epochs=15,
        batch_size=4,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=7,
    ).fit(seqs, target_event_type="item")
    p_start = tm.predict_end_probability([("section", "ext")])
    p_end = tm.predict_end_probability([("section", "ext"), ("item", "x"), ("item", "y")])
    assert 0.0 <= p_start <= 1.0
    assert 0.0 <= p_end <= 1.0
    assert p_end > p_start


def test_gru4rec_overflow_k_and_context_guards() -> None:
    seqs = [[("item", "a"), ("item", "b")]] * 4
    m = rusket.GRU4Rec(factors=8, max_seq=8, epochs=1, batch_size=2, seed=3).fit(seqs, target_event_type="item")
    with pytest.raises((ValueError, OverflowError)):
        m._rust_model.recommend_batch([[0]], 2**62)

    # All-None / pd.NA / mixed NaN+dict multi-slot batch contexts must encode cleanly.
    ws1 = rusket.GRU4Rec(factors=8, max_seq=8, epochs=2, batch_size=2, seed=1).fit(
        [["a", "b"], ["b", "c"]],
        contexts=[{"slot_a": "x"}, {"slot_a": "y"}],
    )
    b_ids, _ = ws1.recommend_batch([["a"], ["b"]], n=2, contexts=[None, None])
    assert len(b_ids) == 2
    b_na, _ = ws1.recommend_batch([["a"], ["b"]], n=2, contexts=[pd.NA, pd.NA])
    assert len(b_na) == 2
    b_mix, _ = ws1.recommend_batch([["a"], ["b"]], n=2, contexts=[float("nan"), {"slot_a": "x"}])
    assert len(b_mix) == 2

    # Warm start with different explicit slot names must NOT transfer slot_a into slot_b.
    ws2 = rusket.GRU4Rec(factors=8, max_seq=8, epochs=0, batch_size=2, seed=2).fit(
        [["a", "b"], ["b", "c"]],
        contexts=[{"slot_b": "x"}, {"slot_b": "y"}],
        warm_start=ws1,
    )
    # Check context embeddings for slot_b remained freshly initialized (not identical to ws1's slot_a).
    ws_fresh = rusket.GRU4Rec(factors=8, max_seq=8, epochs=0, batch_size=2, seed=2).fit(
        [["a", "b"], ["b", "c"]],
        contexts=[{"slot_b": "x"}, {"slot_b": "y"}],
    )
    s1_raw = json.loads(ws1._rust_model.to_json_str())
    s2_raw = json.loads(ws2._rust_model.to_json_str())
    sf_raw = json.loads(ws_fresh._rust_model.to_json_str())
    assert s2_raw.get("multi_ctx_emb") == sf_raw.get("multi_ctx_emb")
    assert (
        s1_raw.get("multi_ctx_emb") != sf_raw.get("multi_ctx_emb") or ws1._context_slot_names != ws2._context_slot_names
    )


def test_onnx_metadata_and_fail_fast_and_nan_filter(tmp_path: Path) -> None:
    gru = rusket.GRU4Rec(factors=8, max_seq=11, epochs=1, batch_size=2, seed=5).fit([["a", "b"], ["b", "a"]])
    out = gru.export_onnx(tmp_path / "gru.onnx")
    raw = out.read_bytes()
    assert b"max_seq" in raw
    assert b"11" in raw

    # SASRec with time awareness must fail fast on ONNX export.
    sas = rusket.SASRec(factors=8, max_seq=8, n_heads=2, n_layers=1, time_aware=True, iterations=1, seed=5)
    sas.fit([[0, 1, 2], [1, 2, 0]], timestamps=[[1, 2, 3], [1, 3, 5]])
    with pytest.raises(ValueError):
        sas.export_onnx(tmp_path / "sas_time.onnx")

    # FPMC with time awareness must fail fast on ONNX export.
    fpmc = rusket.FPMC(factors=8, time_aware=True, iterations=1, seed=5)
    fpmc.fit([[0, 1, 2], [1, 2, 0]], timestamps=[[1, 2, 3], [1, 2, 3]])
    with pytest.raises(ValueError):
        fpmc.export_onnx(tmp_path / "fpmc_time.onnx")

    # OnnxSession.recommend filters non-finite scores before top-k selection.
    from rusket.export.onnx import OnnxSession

    sess = object.__new__(OnnxSession)
    sess.path = tmp_path / "dummy.onnx"

    class _FakeSession:
        def run(self, _outputs: Any, _feeds: Any) -> list[np.ndarray]:
            return [np.array([[np.nan, 1.0, np.inf, 3.0, -np.inf]], dtype=np.float32)]

    sess._session = _FakeSession()
    rec_ids, rec_scores = sess.recommend({}, k=5)
    assert rec_ids.tolist() == [[3, 1]]
    assert np.allclose(rec_scores, [[3.0, 1.0]])


def test_mlflow_wrapper_gru4rec_and_sasrec_portable(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from rusket.export.mlflow import save_model

    gru = rusket.GRU4Rec(factors=8, max_seq=6, epochs=2, batch_size=2, seed=42).fit(
        [["a", "b", "c", "d"], ["b", "c", "d", "a"]],
        contexts=[{"slot_a": "x"}, {"slot_a": "y"}],
    )
    gru_dir = tmp_path / "mlflow_gru"
    save_model(gru, str(gru_dir))
    assert (gru_dir / "artifacts" / "model.rusket").is_dir() or (gru_dir / "model.rusket").is_dir()
    loaded_gru = mlflow.pyfunc.load_model(str(gru_dir))
    out_gru = loaded_gru.predict(
        pd.DataFrame({"prefix": [["a", "b"], ["b"]], "n": [1, 2], "contexts": [{"slot_a": "x"}, float("nan")]})
    )
    assert isinstance(out_gru, pd.DataFrame)
    assert len(out_gru) == 2
    assert len(out_gru.iloc[0]["items"]) == 1
    assert len(out_gru.iloc[1]["items"]) == 2

    sas_df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u2"],
            "item_id": ["x", "y", "z", "y", "z", "w"],
        }
    )
    sas = rusket.SASRec.from_transactions(
        sas_df,
        user_col="user_id",
        item_col="item_id",
        factors=8,
        max_seq=6,
        n_heads=2,
        n_layers=1,
        iterations=2,
        seed=42,
    ).fit()
    sas_dir = tmp_path / "mlflow_sas"
    save_model(sas, str(sas_dir))
    loaded_sas = mlflow.pyfunc.load_model(str(sas_dir))
    out_sas = loaded_sas.predict(pd.DataFrame({"user": ["u1"]}))
    assert isinstance(out_sas, pd.DataFrame)
    assert len(out_sas) == 1
    assert len(out_sas.iloc[0]["items"]) > 0
    assert set(out_sas.iloc[0]["items"]).issubset({"x", "y", "z", "w"})
    out_sas_seq = loaded_sas.predict(pd.DataFrame({"prefix": [["x", "y"]]}))
    assert isinstance(out_sas_seq, pd.DataFrame)
    assert len(out_sas_seq) == 1
    assert len(out_sas_seq.iloc[0]["items"]) > 0


def test_evaluate_next_item_chunked() -> None:
    seqs = [["a", "b", "c"], ["b", "c", "a"]] * 20
    m = rusket.GRU4Rec(factors=8, max_seq=2, epochs=2, batch_size=8, seed=1).fit(seqs)
    metrics = rusket.evaluate_next_item(m, seqs, k=2, exclude_seen=False)
    assert metrics["all"]["count"] == len(seqs) * 3


# ── Sequential: FPMC, SASRec, BERT4Rec, Transition ────────────────────────────


def test_fpmc_stable_timestamp_sort() -> None:
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "item_id": ["first", "second", "third"],
            "ts": [10, 10, 5],
        }
    )
    m = rusket.FPMC.from_transactions(
        df, user_col="user_id", item_col="item_id", timestamp_col="ts", factors=4, iterations=1
    )
    assert m._pending_sequences is not None
    assert m._rev_item_map is not None
    assert [m._rev_item_map[i] for i in m._pending_sequences[0]] == ["third", "first", "second"]


def test_sasrec_bert4rec_bounds_timestamps_and_transition_validation() -> None:
    sas = rusket.SASRec(factors=8, max_seq=4, n_heads=2, n_layers=1, time_aware=True, iterations=2, seed=7)
    sas.fit([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], timestamps=[[1, 2, 3, 4, 5], [1, 2, 4, 8, 16]])
    # Out-of-range item IDs must not panic and full history is excluded by pool_and_topk.
    ids, scores = sas.recommend_items([0, 9999, 1, 2, 3], n=2, exclude_seen=True)
    assert np.all(np.isfinite(scores))
    assert 0 not in set(ids.tolist())

    sas_bad = rusket.SASRec(factors=8, max_seq=4, n_heads=2, n_layers=1, time_aware=True, iterations=1, seed=7)
    with pytest.raises(ValueError):
        sas_bad.fit([[0, 1, 2]], timestamps=[[1, 2]])

    bert = rusket.BERT4Rec(factors=8, max_seq=4, n_heads=2, n_layers=1, iterations=2, seed=7)
    bert.fit([[0, 1, 2, 3], [1, 2, 3, 0]])
    b_ids, b_scores = bert.recommend_items([0, 9999, 1], n=2, exclude_seen=True)
    assert np.all(np.isfinite(b_scores))
    assert 0 not in set(b_ids.tolist())

    # Malformed NextItemTransitionModel JSON must be rejected.
    bad_transition = json.dumps(
        {
            "n_items": 2,
            "n_users": 1,
            "n_contexts": 1,
            "half_life": 1.0,
            "first_half_life": 1.0,
            "smooth": 1.0,
            "ctx_reached_by_len": {"0": [10]},
            "ctx_ended_by_len": {"0": [10, 20]},
        }
    )
    with pytest.raises(ValueError):
        _rust.NextItemTransitionModel.from_json_str(bad_transition)


# ── Recommenders ──────────────────────────────────────────────────────────────


def test_fm_dup_csr_and_als_bias_validation() -> None:
    x_clean = sp.csr_matrix(([2.0, 1.0], ([0, 1], [0, 1])), shape=(2, 2), dtype=np.float32)
    x_dup = sp.csr_matrix(([1.0, 1.0, 1.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2), dtype=np.float32)
    orig_nnz = x_dup.nnz
    y = np.array([1.0, 0.0], dtype=np.float32)
    fm1 = rusket.FM(factors=4, iterations=3, seed=11).fit(x_clean, y)
    fm2 = rusket.FM(factors=4, iterations=3, seed=11).fit(x_dup, y)
    assert x_dup.nnz == orig_nnz
    np.testing.assert_allclose(fm1.predict_proba(x_clean), fm2.predict_proba(x_dup), rtol=1e-5, atol=1e-5)

    uf = np.ones((2, 3), dtype=np.float32)
    itf = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        rusket.ALS.from_factors(uf, itf, user_biases=np.zeros(99, dtype=np.float32))
    with pytest.raises(ValueError):
        rusket.ALS.from_factors(uf, itf, item_biases=np.zeros(99, dtype=np.float32))


def test_svdpp_y_factors_ease_prior_and_lightfm_checks() -> None:
    # svdpp_recommend_users must incorporate y_factors when scoring users.
    uf = np.zeros((2, 2), dtype=np.float32)
    itf = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_f = np.array([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32)
    ub = np.zeros(2, dtype=np.float32)
    ib = np.zeros(2, dtype=np.float32)
    indptr = np.array([0, 1, 1], dtype=np.int64)
    indices = np.array([1], dtype=np.int32)
    uids, scores = _rust.svdpp_recommend_users(uf.ravel(), itf.ravel(), y_f.ravel(), ub, ib, 0.0, 0, 2, indptr, indices)
    assert int(uids[0]) == 0
    assert float(scores[0]) > 4.0

    # Empty-user SVD++ returns empty arrays instead of raising ValueError.
    e_uids, e_scores = _rust.svdpp_recommend_users(
        np.empty(0, dtype=np.float32),
        itf.ravel(),
        y_f.ravel(),
        np.empty(0, dtype=np.float32),
        ib,
        0.0,
        0,
        2,
        np.array([0], dtype=np.int64),
        np.empty(0, dtype=np.int32),
    )
    assert e_uids.size == 0 and e_scores.size == 0

    # EASE rejects NaN or malformed content_prior.
    csr = sp.csr_matrix(np.eye(3, dtype=np.float32))
    bad_prior = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        _rust.ease_fit(
            csr.indptr.astype(np.int64),
            csr.indices.astype(np.int32),
            csr.data.astype(np.float32),
            3,
            1.0,
            None,
            bad_prior,
            0.5,
        )
    nan_prior = np.full((3, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        _rust.ease_fit(
            csr.indptr.astype(np.int64),
            csr.indices.astype(np.int32),
            csr.data.astype(np.float32),
            3,
            1.0,
            None,
            nan_prior,
            0.5,
        )

    # LightFM duplicate/zero CSR + recommend_cold_user validation and n=0.
    inter = sp.csr_matrix(([1.0, 0.0, 1.0, 1.0], ([0, 0, 1, 1], [0, 1, 1, 1])), shape=(2, 3), dtype=np.float32)
    lfm = rusket.LightFM(factors=4, epochs=3, seed=42).fit(inter)
    empty_ids, empty_scores = lfm.recommend_cold_user([0], n=0)
    assert empty_ids.size == 0 and empty_scores.size == 0
    with pytest.raises(ValueError):
        lfm.recommend_cold_user([0], n=-1)
    with pytest.raises(ValueError):
        lfm.recommend_cold_user([0], feature_values=[np.nan])
    with pytest.raises(ValueError):
        lfm.recommend_cold_user([999], n=2)


def test_knn_covisit_lightgcn_hybrid_and_external_recommend() -> None:
    # ItemKNN duplicate CSR cosine similarity <= 1.0.
    mat = sp.csr_matrix(([1.0, 1.0, 1.0, 1.0], ([0, 0, 1, 1], [0, 0, 1, 0])), shape=(2, 2), dtype=np.float32)
    knn = rusket.ItemKNN(k=2, method="cosine").fit(mat)
    _, sim_scores = knn.similar_items(0, n=2)
    assert np.all(sim_scores <= 1.0 + 1e-5)

    # CoVisitationModel rejects invalid JSON on deser.
    with pytest.raises(ValueError):
        _rust.CoVisitationModel.from_json_str('{"n_items":2,"indptr":[0],"indices":[],"data":[]}')

    # LightGCN rejects invalid ssl_weight / ssl_temp.
    inter = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.float32))
    with pytest.raises(ValueError):
        rusket.LightGCN(factors=4, iterations=1, ssl_weight=float("inf")).fit(inter)
    with pytest.raises(ValueError):
        rusket.LightGCN(factors=4, iterations=1, ssl_temp=0.0).fit(inter)

    # HybridRecommender rejects NaN/Inf/negative weights and handles 1e308 without overflow.
    p = rusket.PopularityRecommender().fit(inter)
    with pytest.raises(ValueError):
        rusket.HybridRecommender([(p, float("nan"))])
    with pytest.raises(ValueError):
        rusket.HybridRecommender([(p, -1.0)])
    hyb = rusket.HybridRecommender([(p, 1e308), (p, 1e308)])
    h_ids, h_scores = hyb.recommend_items(0, n=2)
    assert len(h_ids) > 0 and np.all(np.isfinite(h_scores))

    # Recommender.recommend_for_user resolves external user/item IDs for LightGCN.
    df = pd.DataFrame(
        {
            "u": ["alice", "alice", "bob", "bob"],
            "i": ["sku_1", "sku_2", "sku_2", "sku_3"],
        }
    )
    lgcn = rusket.LightGCN.from_transactions(df, user_col="u", item_col="i", factors=4, iterations=2, seed=1).fit()
    rec = rusket.Recommender(lgcn)
    rec_items, rec_scores = rec.recommend_for_user("alice", n=2)
    assert len(rec_items) > 0
    assert np.all(np.isfinite(rec_scores))
    assert set(rec_items).issubset({"sku_1", "sku_2", "sku_3"})


# ── Mining & Rules ────────────────────────────────────────────────────────────


def test_mining_float_support_hupm_rules_transactions_and_negfin() -> None:
    # Exact float min_support=0.07 on n=100 (7/100 == 0.07, IEEE754 0.07*100 = 7.000000000000001).
    rows = [[1 if i < 7 else 0] for i in range(100)]
    df100 = pd.DataFrame(rows, columns=pd.Index(["x"])).astype(bool)
    res = rusket.fpgrowth(df100, min_support=0.07, use_colnames=True)
    assert len(res) == 1
    assert res.iloc[0]["support"] == pytest.approx(0.07)

    # HUPM: retain zero-utility merged items, f64 precision 0.1+0.2 >= 0.3, reject mismatched outer lengths.
    utils, pats = _rust.hupm_mine_py([[0, 1], [0]], [[0.1, 0.0], [0.2]], 0.3, None)
    assert any(p == [0] and math.isclose(u, 0.3, rel_tol=1e-9) for u, p in zip(utils, pats, strict=True))
    with pytest.raises(ValueError):
        _rust.hupm_mine_py([[0]], [[1.0], [2.0]], 0.5, None)

    # association_rules: 0/0 -> NaN (never Inf), 4/5 >= 0.8 confidence, out-of-range support rejected.
    itemsets = [[0], [1], [0, 1]]
    supports = [0.0, 0.5, 0.0]
    _ant, _con, vals = _rust.association_rules_inner(itemsets, supports, 10, "confidence", 0.8, False, ["confidence"])
    assert len(_ant) == 0
    ant_c, _con_c, _vals_c = _rust.association_rules_inner(
        itemsets, supports, 10, "certainty", 0.0, False, ["certainty"]
    )
    # {0} -> {1} has s_a=0 (NaN certainty) and must be excluded; {1} -> {0} has valid certainty 0.0.
    assert [0] not in ant_c

    itemsets_ok = [[0], [1], [0, 1]]
    supports_ok = [0.5, 0.4, 0.4]
    ant2, con2, vals2 = _rust.association_rules_inner(
        itemsets_ok, supports_ok, 10, "confidence", 0.8, False, ["confidence"]
    )
    rules_map = {(tuple(a), tuple(c)): v for a, c, v in zip(ant2, con2, vals2[0], strict=True)}
    assert rules_map[((0,), (1,))] == pytest.approx(0.8)
    assert rules_map[((1,), (0,))] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        _rust.association_rules_inner([[0]], [1.5], 10, "support", 0.1, True, ["support"])

    # from_transactions min_item_count preserves empty post-filter transactions in denominator.
    tx = pd.DataFrame(
        {
            "tid": [1, 1, 2, 3],
            "item": ["rare", "common", "common", "other"],
        }
    )
    fp = rusket.FPGrowth.from_transactions(
        tx, transaction_col="tid", item_col="item", min_item_count=2, min_support=0.6
    )
    out_tx = fp.mine(use_colnames=True)
    # "common" appears in 2 of 3 transactions (0.6667), NOT 2 of 2 (1.0).
    assert out_tx.iloc[0]["support"] == pytest.approx(2.0 / 3.0)

    # NegFIN max_len=2 emits len 1 and 2 only.
    basket = pd.DataFrame([[True, True, True], [True, True, True]], columns=pd.Index(["a", "b", "c"]))
    nf = rusket.mine(basket, min_support=0.5, max_len=2, method="negfin", use_colnames=True)
    assert max(len(s) for s in nf["itemsets"]) == 2
    assert min(len(s) for s in nf["itemsets"]) == 1


# ── Embed, Eval, Persistence, Arrow, Validation ──────────────────────────────


def test_embed_nndescent_pca_rqkmeans_ann_and_hybrid_index() -> None:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((24, 6)).astype(np.float32)
    nbrs, _dists = _rust.nn_descent_build(data, 4, 6, 0.001, 42, 12)
    for row in range(data.shape[0]):
        assert row not in set(nbrs[row].tolist())

    # pca_transform: k=0, bad shape, and large offset 1e7 precision.
    x0 = np.zeros((3, 4), dtype=np.float32)
    assert _rust.pca_transform(x0, np.zeros(4, dtype=np.float32), np.zeros((0, 4), dtype=np.float32)).shape == (3, 0)
    with pytest.raises(ValueError):
        _rust.pca_transform(x0, np.zeros(2, dtype=np.float32), np.zeros((1, 4), dtype=np.float32))
    offset = 1e7
    x_off = np.array([[offset, offset], [offset + 1.0, offset]], dtype=np.float32)
    mean_off = np.array([offset, offset], dtype=np.float32)
    comp = np.array([[1.0, 0.0]], dtype=np.float32)
    proj = _rust.pca_transform(x_off, mean_off, comp)
    np.testing.assert_allclose(proj, [[0.0], [1.0]], atol=1e-4)

    # RqKMeansModel rejects malformed JSON.
    with pytest.raises(ValueError):
        _rust.RqKMeansModel.from_json_str('{"n_levels":0,"codebook_size":2,"dim":2,"global_mean":[],"codebooks":[]}')

    # AnnIndex skips NaN row 0 as entry point.
    ann_data = rng.standard_normal((16, 4)).astype(np.float32)
    ann_data[0] = np.nan
    ann = rusket.ApproximateNearestNeighbors(n_trees=4, leaf_size=16, metric="inner_product", seed=1).fit(ann_data)
    a_ids, a_dists = ann.kneighbors(ann_data[1:2], n_neighbors=3)
    assert a_ids.shape == (1, 3)
    assert np.any(np.isfinite(a_dists))

    # HybridEmbeddingIndex.query_vector(n=0) returns empty arrays.
    hidx = rusket.HybridEmbeddingIndex(data[:, :3], data[:, 3:])
    q_ids, q_scores = hidx.query_vector(np.ones(6, dtype=np.float32), n=0)
    assert q_ids.size == 0 and q_scores.size == 0


def test_eval_pipeline_grouped_ndcg_and_loo() -> None:
    uf = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    itf = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]], dtype=np.float32)
    indptr = np.zeros(3, dtype=np.int64)
    indices = np.array([], dtype=np.int32)
    uids_dup = np.array([0, 0, 1], dtype=np.uintp)
    out_u, out_i, out_s = _rust.pipeline_batch_recommend(
        [uf], [itf], 2, [4], [2], 2, 4, 0, indptr, indices, None, None, 0, 0, uids_dup
    )
    # 3 requested users (with duplicate 0), top_k=2 each -> 6 rows, NOT retrieve_k=4!
    assert len(out_u) == 6
    assert out_u.tolist() == [0, 0, 0, 0, 1, 1]
    assert np.all(np.isfinite(out_s))
    assert len(out_i) == 6

    # Polars grouped.mine_grouped.
    pl = pytest.importorskip("polars")
    from rusket.integrations.grouped import mine_grouped as ext_mine_grouped

    pl_df = pl.DataFrame({"g": ["a", "a", "b", "b"], "x": [True, True, False, True], "y": [True, False, True, True]})
    gm = ext_mine_grouped(pl_df, "g", min_support=0.5)
    assert isinstance(gm, pl.DataFrame)
    assert not gm.is_empty()
    pl_null_int = pl.DataFrame(
        {"g": [None, None, 1, 1], "x": [True, True, False, True], "y": [True, False, True, True]}
    )
    gm_null = ext_mine_grouped(pl_null_int, "g", min_support=0.5)
    assert isinstance(gm_null, pl.DataFrame)
    assert not gm_null.is_empty()

    # Pipeline.recommend_batch handles n=-1 with filter_fn and avoids OverflowError on float("inf") user_id.
    inter = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.float32))
    als_p = rusket.ALS(factors=2, iterations=2, seed=1).fit(inter)
    pipe = rusket.Pipeline(retrieve=[als_p], filter=lambda i, s: (i, s))
    neg_out = pipe.recommend_batch(user_ids=[0], n=-1, retrieve_k=2, format="records")
    assert neg_out[0]["item_ids"] == []
    try:
        pipe.recommend_batch(user_ids=[float("inf")], n=2, format="records")
    except OverflowError as err:
        pytest.fail(f"Unexpected OverflowError for float('inf') user_id: {err}")
    except (ValueError, IndexError, TypeError):
        pass

    # ndcg_at_k with short predicted list uses k.min(n_rel), not len(predicted).
    score = _rust.ndcg_at_k([0, 1, 2, 3], [0], 4)
    expected = 1.0 / sum(1.0 / math.log2(2.0 + i) for i in range(4))
    assert score == pytest.approx(expected, rel=1e-5)

    # leave_one_out_split preserves float and int64 timestamp precision and rejects int32 overflow.
    df_f = pd.DataFrame({"u": [1, 1, 2, 2], "i": [10, 11, 20, 21], "t": [1.1, 1.9, 2.9, 2.1]})
    _tr, te_f = rusket.leave_one_out_split(df_f, "u", "i", timestamp_col="t")
    assert set(te_f["i"].tolist()) == {11, 20}

    df_i64 = pd.DataFrame({"u": [1, 1], "i": [10, 11], "t": [10**16 + 1, 10**16 + 2]})
    _tr2, te_i = rusket.leave_one_out_split(df_i64, "u", "i", timestamp_col="t")
    assert te_i["i"].tolist() == [11]

    df_ovf = pd.DataFrame({"u": [1, 2**32 + 1], "i": [0, 1]})
    with pytest.raises(ValueError):
        rusket.leave_one_out_split(df_ovf, "u", "i")

    df_u64 = pd.DataFrame({"u": [1, 1], "i": [10, 11], "t": np.array([1, 2**64 - 1], dtype=np.uint64)})
    with pytest.raises(ValueError):
        rusket.leave_one_out_split(df_u64, "u", "i", timestamp_col="t")

    df_obj = pd.DataFrame({"u": np.array([1, 1], dtype=object), "i": np.array([10, 11], dtype=object), "t": [1, 2]})
    _tr_o, te_o = rusket.leave_one_out_split(df_obj, "u", "i", timestamp_col="t")
    assert te_o["i"].tolist() == [11]


def test_persistence_security_atomic_arrow_and_validation(tmp_path: Path) -> None:
    # Path traversal & disallowed Rust model class rejection.
    bad_dir = tmp_path / "bad.rusket"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(
        json.dumps(
            {
                "__rusket_version__": 2,
                "class": "ALS",
                "module": "rusket.recommenders.als",
                "tensor_format": "npz",
                "tensor_file": "../escape.npz",
                "attrs": {},
                "rust_models": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe"):
        rusket.ALS.load(bad_dir)

    bad_cls_dir = tmp_path / "bad_cls.rusket"
    bad_cls_dir.mkdir()
    (bad_cls_dir / "manifest.json").write_text(
        json.dumps(
            {
                "__rusket_version__": 2,
                "class": "GRU4Rec",
                "module": "rusket.sequential.gru4rec",
                "tensor_format": "npz",
                "tensor_file": "tensors.npz",
                "attrs": {},
                "rust_models": {"_rust_model": {"class": "EvilClass", "file": "evil.json"}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed"):
        rusket.GRU4Rec.load(bad_cls_dir)

    # Atomic overwrite preserves existing model directory if save fails midway.
    inter = sp.csr_matrix(np.eye(3, dtype=np.float32))
    model = rusket.ALS(factors=2, iterations=2, seed=1).fit(inter)
    target = tmp_path / "atomic.rusket"
    model.save(target)
    assert (target.stat().st_mode & 0o777) == 0o755
    orig_manifest = (target / "manifest.json").read_text(encoding="utf-8")

    class _Boom:
        def to_json_str(self) -> str:
            raise RuntimeError("boom")

    model.__dict__["_boom"] = _Boom()
    with pytest.raises(RuntimeError, match="boom"):
        model.save(target)
    assert (target / "manifest.json").read_text(encoding="utf-8") == orig_manifest

    # arrow_to_csr handles uint64 max without negative wraparound.
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table(
        {
            "u": pa.array([2**64 - 1, 2**64 - 2], type=pa.uint64()),
            "i": pa.array([1, 2], type=pa.uint64()),
        }
    )
    _ip, _ix, _dt, r_lbls, _c_lbls = _rust.arrow_to_csr(tbl, "u", "i")
    assert str(2**64 - 1) in r_lbls
    assert not any(lbl.startswith("-") for lbl in r_lbls)

    # valid_input_check handles pandas nullable Int64 with pd.NA when null_values=True.
    from rusket._internal._validation import valid_input_check

    df_na = pd.DataFrame({"a": pd.array([1, 0, pd.NA], dtype="Int64"), "b": pd.array([0, 1, 1], dtype="Int64")})
    with pytest.warns(DeprecationWarning):
        valid_input_check(df_na, null_values=True)

    # _prepare_transactions filters null user/item IDs cleanly.
    tx_null = pd.DataFrame({"u": ["u1", None, "u2"], "i": ["i1", "i2", None]})
    als_tx = rusket.ALS.from_transactions(tx_null, user_col="u", item_col="i", factors=2, iterations=1)
    assert als_tx._prepared_interactions.nnz == 1

    # Miner.mine_grouped: NaN does not turn into True; Polars None group is preserved.
    pl = pytest.importorskip("polars")
    df_grp_nan = pd.DataFrame({"g": ["a", "a"], "x": [1.0, float("nan")], "y": [1.0, 1.0]})
    with pytest.raises(ValueError):
        rusket.FPGrowth(df_grp_nan, min_support=0.5).mine_grouped("g")

    pl_null_grp = pl.DataFrame(
        {"g": [None, None, "a", "a"], "x": [True, True, False, True], "y": [True, False, True, True]}
    )
    res_null = rusket.FPGrowth(pl_null_grp, min_support=0.5).mine_grouped("g")
    assert res_null.filter(pl.col("g").is_null()).height > 0
