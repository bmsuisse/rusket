"""Real onnxruntime parity tests for zero-dependency pure-Rust ONNX export across all model families."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse as sp

ort = pytest.importorskip("onnxruntime")

import rusket  # noqa: E402


def _make_cluster_csr() -> sp.csr_matrix:
    rows = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4]
    cols = [0, 1, 2, 0, 1, 3, 4, 5, 3, 4, 1, 2]
    vals = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((vals, (rows, cols)), shape=(5, 6))


def test_mf_family_onnx_parity(tmp_path: Path) -> None:
    csr = _make_cluster_csr()
    models = [
        ("als_unbiased", rusket.ALS(factors=4, iterations=5, use_biases=False, seed=42).fit(csr)),
        ("als_biased", rusket.ALS(factors=4, iterations=5, use_biases=True, seed=42).fit(csr)),
        ("bpr", rusket.BPR(factors=4, iterations=10, seed=42).fit(csr)),
        ("svd", rusket.SVD(factors=4, iterations=10, seed=42).fit(csr)),
        ("nmf", rusket.NMF(factors=3, iterations=10, seed=42).fit(csr)),
        ("lightgcn", rusket.LightGCN(factors=4, k_layers=2, iterations=5, seed=42).fit(csr)),
        ("lightfm", rusket.LightFM(factors=4, loss="warp", epochs=10, seed=42).fit(csr)),
    ]

    for name, model in models:
        onnx_path = tmp_path / f"{name}.onnx"
        model.export_onnx(onnx_path)
        assert onnx_path.is_file()

        sess = rusket.OnnxSession(onnx_path)
        assert "user_ids" in sess.input_names

        # Check dynamic batch sizes 1 and 5
        for user_ids in ([0], [0, 1, 2, 3, 4]):
            onnx_scores = sess.score_users(user_ids)
            uf = getattr(model, "_user_factors", None)
            if uf is None:
                uf = getattr(model, "user_factors_", None)
            if uf is None:
                uf = model.user_factors
            itf = getattr(model, "_item_factors", None)
            if itf is None:
                itf = getattr(model, "item_factors_", None)
            if itf is None:
                itf = model.item_factors
            expected = np.asarray(uf)[user_ids] @ np.asarray(itf).T
            ub = getattr(model, "_user_biases", None)
            ib = getattr(model, "_item_biases", None)
            gb = getattr(model, "_global_bias", None)
            if ub is not None:
                expected = expected + np.asarray(ub)[user_ids, None]
            if ib is not None:
                expected = expected + np.asarray(ib)[None, :]
            if gb is not None:
                expected = expected + float(gb)
            elif isinstance(model, rusket.SVD):
                expected = expected + float(model._global_mean)

            np.testing.assert_allclose(onnx_scores, expected, rtol=1e-4, atol=1e-5, err_msg=f"mismatch in {name}")


def test_linear_and_graph_family_onnx_parity(tmp_path: Path) -> None:
    csr = _make_cluster_csr()
    dense_x = csr.toarray().astype(np.float32)

    # EASE
    ease = rusket.EASE(regularization=10.0).fit(csr)
    p = tmp_path / "ease.onnx"
    ease.export_onnx(p)
    out = rusket.OnnxSession(p).run({"user_history": dense_x})[0]
    np.testing.assert_allclose(out, dense_x @ ease.item_weights, rtol=1e-4, atol=1e-5)

    # ELSA (exact zero-diagonal: (x @ A) @ A^T - x)
    elsa = rusket.ELSA(factors=3, iterations=5, seed=7).fit(csr)
    p = tmp_path / "elsa.onnx"
    elsa.export_onnx(p)
    out = rusket.OnnxSession(p).run({"user_history": dense_x})[0]
    expected = (dense_x @ elsa.item_factors) @ elsa.item_factors.T - dense_x
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)

    # SANSA
    sansa = rusket.SANSA(l2=1.0, density=1.0, target_nnz_per_row=6, refinement_steps=4).fit(csr)
    p = tmp_path / "sansa.onnx"
    sansa.export_onnx(p)
    out = rusket.OnnxSession(p).run({"user_history": dense_x})[0]
    ids_o, scores_o = rusket.OnnxSession(p).recommend({"user_history": dense_x[:1]}, k=3, exclude_seen=[{0, 1, 2}])
    ids_r, scores_r = sansa.recommend_items(0, n=3, exclude_seen=True)
    np.testing.assert_allclose(scores_o[0], scores_r, rtol=1e-4, atol=1e-5)
    assert set(map(int, ids_o[0])) == set(map(int, ids_r))
    assert out.shape == (5, 6)

    # RP3Beta
    rp3 = rusket.RP3Beta(alpha=0.8, beta=0.4, top_k=6).fit(csr)
    p = tmp_path / "rp3.onnx"
    rp3.export_onnx(p)
    sess = rusket.OnnxSession(p)
    ids_o, scores_o = sess.recommend({"user_history": dense_x[:1]}, k=3, exclude_seen=[{0, 1, 2}])
    ids_r, scores_r = rp3.recommend_items(0, n=3, exclude_seen=True)
    np.testing.assert_allclose(scores_o[0], scores_r, rtol=1e-4, atol=1e-5)
    assert set(map(int, ids_o[0])) == set(map(int, ids_r))

    # ItemKNN
    knn = rusket.ItemKNN(k=4, method="cosine").fit(csr)
    p = tmp_path / "itemknn.onnx"
    knn.export_onnx(p)
    out = rusket.OnnxSession(p).run({"user_history": dense_x[:2]})[0]
    assert out.shape == (2, 6)

    # GFCF
    gfcf = rusket.GFCF(alpha=0.5, factors=2, seed=42).fit(csr)
    p = tmp_path / "gfcf.onnx"
    gfcf.export_onnx(p)
    sess = rusket.OnnxSession(p)
    ids_o, scores_o = sess.recommend({"user_history": dense_x[:1]}, k=3, exclude_seen=[{0, 1, 2}])
    ids_r, scores_r = gfcf.recommend_items(0, n=3, exclude_seen=True)
    np.testing.assert_allclose(scores_o[0], scores_r, rtol=1e-4, atol=1e-5)
    assert set(map(int, ids_o[0])) == set(map(int, ids_r))

    # CoVisitation
    cov = rusket.CoVisitation(top_k_neighbors=5).fit([[0, 1, 2], [0, 1, 2], [3, 4, 5], [3, 4, 5]])
    p = tmp_path / "covisit.onnx"
    cov.export_onnx(p)
    hist = np.zeros((1, 6), dtype=np.float32)
    hist[0, 0] = 1.0
    ids_o, scores_o = rusket.OnnxSession(p).recommend({"user_history": hist}, k=2, exclude_seen=[{0}])
    ids_r, scores_r = cov.recommend_items([0], n=2, exclude_seen=True)
    np.testing.assert_allclose(scores_o[0], scores_r, rtol=1e-4, atol=1e-5)
    assert set(map(int, ids_o[0])) == set(map(int, ids_r))


def test_gru4rec_onnx_parity_empty_and_nonempty(tmp_path: Path) -> None:
    seqs = [[0, 1, 2, 3], [3, 2, 1, 0], [0, 2, 4, 5]] * 4
    users = ["u1", "u2", "u1"] * 4
    contexts = ["order", "quote", "order"] * 4
    model = rusket.GRU4Rec(
        factors=8, max_seq=6, epochs=5, batch_size=4, unknown_dropout=0.0, context_dropout=0.0, seed=42
    ).fit(seqs, users=users, contexts=contexts)

    onnx_path = tmp_path / "gru4rec.onnx"
    model.export_onnx(onnx_path)
    sess = rusket.OnnxSession(onnx_path)

    # Compare raw logits AND EOS stop probabilities for empty prefix [] (BOS only) and non-empty prefixes.
    assert "end_prob" in sess.output_names
    for prefix, u_lbl, c_lbl in [([], "u1", "order"), ([0, 1], "u1", "order"), ([3, 2, 1], "u2", "quote")]:
        enc_prefix = [model._item_map[it] for it in prefix]
        u_id = model._user_map[u_lbl]
        c_id = model._context_map[c_lbl]
        rust_logits = model._rust_model.score_batch([enc_prefix], users=[u_id], contexts=[c_id])[0]
        rust_end_prob = float(
            model._rust_model.predict_end_probabilities([enc_prefix], users=[u_id], contexts=[c_id])[0]
        )

        toks = np.array([[1, *(i + 3 for i in enc_prefix)]], dtype=np.int64).T  # [seq_len, batch=1]
        lens = np.array([toks.shape[0]], dtype=np.int32)
        outputs = sess.run(
            {
                "tokens": toks,
                "sequence_lens": lens,
                "user_ids": np.array([u_id], dtype=np.int64),
                "context_ids": np.array([c_id], dtype=np.int64),
            }
        )
        onnx_logits = outputs[0][0]
        onnx_end_prob = float(outputs[1][0])
        np.testing.assert_allclose(onnx_logits, rust_logits, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(onnx_end_prob, rust_end_prob, rtol=1e-4, atol=1e-4)


def test_gru4rec_typed_multicontext_eos_and_int8_onnx_parity(tmp_path: Path) -> None:
    seqs = [
        [("section", "ext"), ("item", "sku_1"), ("item", "sku_2")],
        [("section", "int"), ("item", "sku_3"), ("promo", "bundle"), ("item", "sku_4")],
    ] * 8
    users = ["u1", "u2"] * 8
    ctxs = [
        {"channel": "web", "doc_type": "order", "region": "eu"},
        {"channel": "app", "doc_type": "quote", "region": "us"},
    ] * 8
    model = rusket.GRU4Rec(
        factors=16,
        max_seq=12,
        epochs=30,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        predict_end=True,
        seed=42,
    ).fit(seqs, users=users, contexts=ctxs, target_event_type="item")

    fp32_path = tmp_path / "gru_multi_fp32.onnx"
    int8_path = tmp_path / "gru_multi_int8.onnx"
    int8_from_q_path = tmp_path / "gru_multi_int8_from_q.onnx"
    model.export_onnx(fp32_path)
    model.export_onnx(int8_path, quantize="int8")
    q_model = model.quantize_int8()
    q_model.export_onnx(int8_from_q_path)

    assert int8_path.stat().st_size < fp32_path.stat().st_size

    fp32_sess = rusket.OnnxSession(fp32_path)
    int8_sess = rusket.OnnxSession(int8_path)
    int8_q_sess = rusket.OnnxSession(int8_from_q_path)
    assert fp32_sess.input_names == ["tokens", "sequence_lens", "user_ids", "context_ids"]
    assert fp32_sess.output_names == ["scores", "end_prob"]
    assert fp32_sess.metadata["n_context_slots"] == "3"
    assert fp32_sess.metadata["has_eos_head"] == "true"
    assert fp32_sess.metadata["quantization"] == "fp32"
    assert int8_sess.metadata["quantization"] == "int8"
    assert int8_q_sess.metadata["quantization"] == "int8"

    cases = [
        ([("section", "ext")], "u1", ctxs[0]),
        ([("section", "ext"), ("item", "sku_1"), ("item", "sku_2")], "u1", ctxs[0]),
        ([("section", "int"), ("item", "sku_3"), ("promo", "bundle")], "u2", ctxs[1]),
    ]
    for prefix, u_lbl, c_dict in cases:
        enc_prefix = model._encode_sequence(prefix)
        u_id = model._user_map[u_lbl]
        c_vec = model._encode_single_context(None, c_dict)
        assert c_vec is not None
        rust_logits = model._rust_model.score_batch([enc_prefix], users=[u_id], multi_contexts=[c_vec])[0]
        rust_end = float(
            model._rust_model.predict_end_probabilities([enc_prefix], users=[u_id], multi_contexts=[c_vec])[0]
        )
        rust_q_logits = q_model._rust_model.score_batch([enc_prefix], users=[u_id], multi_contexts=[c_vec])[0]

        toks = np.array([[1, *(i + 3 for i in enc_prefix)]], dtype=np.int64).T
        lens = np.array([toks.shape[0]], dtype=np.int32)
        feeds = {
            "tokens": toks,
            "sequence_lens": lens,
            "user_ids": np.array([u_id], dtype=np.int64),
            "context_ids": np.array([c_vec], dtype=np.int64),
        }
        fp_out = fp32_sess.run(feeds)
        np.testing.assert_allclose(fp_out[0][0], rust_logits, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(float(fp_out[1][0]), rust_end, rtol=1e-4, atol=1e-4)

        q_out = int8_sess.run(feeds)
        assert q_out[0].shape == (1, 4)
        assert int(np.argmax(q_out[0][0])) == int(np.argmax(rust_logits))
        assert int(np.argmax(q_out[0][0])) == int(np.argmax(rust_q_logits))
        assert abs(float(q_out[1][0]) - rust_end) < 0.05


def test_sasrec_and_bert4rec_onnx_parity(tmp_path: Path) -> None:
    seqs = [[1, 2, 3, 4], [4, 3, 2, 1], [1, 3, 5, 6], [2, 4, 6, 1]] * 3

    # SASRec (causal Pre-LN Transformer, variable seq_len)
    sas = rusket.SASRec(factors=8, n_layers=2, n_heads=2, max_seq=6, iterations=3, seed=42).fit(seqs)
    sas_path = tmp_path / "sasrec.onnx"
    sas.export_onnx(sas_path)
    sas_sess = rusket.OnnxSession(sas_path)
    for seq in ([1, 2], [1, 2, 3, 4]):
        rust_items, rust_scores = sas.recommend_items(seq, n=3, exclude_seen=False)
        item_ids = np.array([[i - 1 for i in seq]], dtype=np.int64)
        onnx_scores = sas_sess.run({"item_ids": item_ids})[0][0]
        np.testing.assert_allclose(onnx_scores[[int(i) - 1 for i in rust_items]], rust_scores, rtol=1e-3, atol=1e-4)

    # BERT4Rec (bidirectional Pre-LN Transformer, opset-17 tanh-GELU)
    bert = rusket.BERT4Rec(factors=8, n_layers=1, n_heads=2, max_seq=6, iterations=3, seed=42).fit(seqs)
    bert_path = tmp_path / "bert4rec.onnx"
    bert.export_onnx(bert_path)
    bert_sess = rusket.OnnxSession(bert_path)
    seq = [1, 2, 3]
    rust_items, rust_scores = bert.recommend_items(seq, n=3, exclude_seen=False)
    n_items = bert._n_items
    # Append [MASK] token id (= n_items) at last position to match Bert4RecModel.forward_all
    item_ids = np.array([[*(i - 1 for i in seq), n_items]], dtype=np.int64)
    onnx_scores = bert_sess.run({"item_ids": item_ids})[0][0]
    np.testing.assert_allclose(onnx_scores[[int(i) - 1 for i in rust_items]], rust_scores, rtol=1e-3, atol=1e-4)


def test_fm_fpmc_and_pca_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 6)).astype(np.float32)
    X_bin = (X > 0.0).astype(np.float32)
    y = (X_bin[:, 0] + X_bin[:, 1] > 1.0).astype(np.float32)

    fm = rusket.FM(factors=4, iterations=10, seed=42).fit(sp.csr_matrix(X_bin), y)
    fm_path = tmp_path / "fm.onnx"
    fm.export_onnx(fm_path)
    onnx_p = rusket.OnnxSession(fm_path).run({"x": X_bin})[0].ravel()
    rust_p = fm.predict_proba(sp.csr_matrix(X_bin))
    np.testing.assert_allclose(onnx_p, rust_p, rtol=1e-4, atol=1e-5)

    pca = rusket.PCA(n_components=3).fit(X)
    pca_path = tmp_path / "pca.onnx"
    rusket.export_onnx(pca, pca_path)
    onnx_z = rusket.OnnxSession(pca_path).run({"x": X})[0]
    rust_z = pca.transform(X)
    np.testing.assert_allclose(onnx_z, rust_z, rtol=1e-4, atol=1e-5)

    ipca = rusket.IncrementalPCA(n_components=3).fit(X)
    ipca_path = tmp_path / "ipca.onnx"
    rusket.export_onnx(ipca, ipca_path)
    onnx_iz = rusket.OnnxSession(ipca_path).run({"x": X})[0]
    rust_iz = ipca.transform(X)
    np.testing.assert_allclose(onnx_iz, rust_iz, rtol=1e-4, atol=1e-5)

    fpmc = rusket.FPMC(factors=4, iterations=5, seed=42).fit([[1, 2, 3], [2, 3, 4], [1, 3, 4]])
    fpmc_path = tmp_path / "fpmc.onnx"
    fpmc.export_onnx(fpmc_path)
    fpmc_sess = rusket.OnnxSession(fpmc_path)
    out = fpmc_sess.run(
        {
            "user_ids": np.array([0, 1], dtype=np.int64),
            "last_item_ids": np.array([fpmc._user_last_items[0], fpmc._user_last_items[1]], dtype=np.int64),
        }
    )[0]
    assert out.shape == (2, fpmc._n_items)
    assert np.all(np.isfinite(out))
    for row, u in enumerate((0, 1)):
        rust_items, rust_scores = fpmc.recommend_items(u, n=fpmc._n_items, exclude_seen=False)
        np.testing.assert_allclose(out[row, rust_items], rust_scores, rtol=1e-4, atol=1e-5)


def test_onnx_session_recommend_excludes_seen_and_handles_k_zero(tmp_path: Path) -> None:
    inter = sp.csr_matrix(np.eye(3, dtype=np.float32))
    ease = rusket.EASE(regularization=1.0).fit(inter)
    p = tmp_path / "ease3.onnx"
    ease.export_onnx(p)
    sess = rusket.OnnxSession(p)
    x = np.array([[1.0, 1.0, 0.0]], dtype=np.float32)

    ids, scores = sess.recommend({"user_history": x}, k=3, exclude_seen=[{0, 1}])
    assert ids.shape == (1, 1)
    assert ids[0, 0] == 2
    assert np.isfinite(scores[0, 0])

    ids_all, scores_all = sess.recommend({"user_history": x}, k=3, exclude_seen=[{0, 1, 2}])
    assert ids_all.shape == (1, 0)
    assert scores_all.shape == (1, 0)

    ids_zero, scores_zero = sess.recommend({"user_history": x}, k=0, exclude_seen=[{0}])
    assert ids_zero.shape == (1, 0)
    assert scores_zero.shape == (1, 0)


def test_svd_onnx_matches_native_predict(tmp_path: Path) -> None:
    csr = _make_cluster_csr()
    svd = rusket.SVD(factors=4, iterations=10, seed=42).fit(csr)
    p = tmp_path / "svd.onnx"
    svd.export_onnx(p)
    assert csr.shape is not None
    n_users, n_items = int(csr.shape[0]), int(csr.shape[1])
    onnx_scores = rusket.OnnxSession(p).score_users(list(range(n_users)))
    for u in range(n_users):
        for i in range(n_items):
            np.testing.assert_allclose(onnx_scores[u, i], svd.predict(u, i), rtol=1e-4, atol=1e-5)
