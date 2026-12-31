"""Tests for GRU4Rec v0.6.0 capabilities (Issue #12):
- Typed / heterogeneous sequence events (non-target auxiliary tokens)
- Native EOS stop-probability head (predict_end_probability / predict_end_probabilities)
- Multi-slot header context conditioning (context_cols, dict/row contexts, warm start, persistence)
- Pure-Rust symmetric per-row INT8 quantization
- Validation errors and backward compatibility with v0.5.0 .rusket archives
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rusket


def test_gru4rec_typed_events_via_fit_and_aux_never_leaks() -> None:
    seqs: list[list[tuple[str, str]]] = [
        [("section", "exterior"), ("item", "sku_101"), ("item", "sku_204")],
        [("section", "interior"), ("item", "sku_305"), ("promo", "bundle"), ("item", "sku_309")],
    ] * 12

    unfitted_init = rusket.GRU4Rec(
        factors=16,
        max_seq=16,
        epochs=0,
        batch_size=8,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit(seqs, target_event_type="item")
    init_aux = unfitted_init.aux_token_embeddings.copy()

    model = rusket.GRU4Rec(
        factors=16,
        max_seq=16,
        epochs=45,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit(seqs, target_event_type="item")

    target_vocab = {"sku_101", "sku_204", "sku_305", "sku_309"}
    assert model.item_factors.shape == (4, 16)
    assert model.aux_token_embeddings.shape == (3, 16)
    assert model.raw_item_embeddings.shape == (3 + 4 + 3, 16)
    # Auxiliary token embeddings must receive BPTT gradients during training.
    assert not np.allclose(model.aux_token_embeddings, init_aux)

    ext_ids, ext_scores = model.recommend_items([("section", "exterior")], n=10)
    int_ids, _ = model.recommend_items([("section", "interior")], n=10)
    promo_ids, _ = model.recommend_items([("section", "interior"), ("item", "sku_305"), ("promo", "bundle")], n=10)
    assert ext_ids[0] == "sku_101"
    assert int_ids[0] == "sku_305"
    assert promo_ids[0] == "sku_309"
    assert np.all(np.isfinite(ext_scores))

    # Auxiliary tokens must never leak into recommend_items, recommend_batch, recommend_table, or evaluate_next_item.
    assert set(ext_ids.tolist()) == target_vocab
    batch_ids, _ = model.recommend_batch([[("section", "exterior")], [("section", "interior")]], n=10)
    for row in batch_ids:
        assert set(row) == target_vocab
    tbl = model.recommend_table([[("section", "exterior")], [("promo", "bundle")]], n=10)  # noqa: F841
    tbl_items = set(tbl.to_pydict()["item_id"]) if hasattr(tbl, "to_pydict") else None
    if tbl_items is None:
        duckdb = pytest.importorskip("duckdb")
        con = duckdb.connect(":memory:")
        tbl_items = {r[0] for r in con.sql("SELECT DISTINCT item_id FROM tbl").fetchall()}
    assert tbl_items == target_vocab

    metrics = rusket.evaluate_next_item(model, seqs[:4], k=2)
    assert metrics["all"]["count"] == 8
    assert metrics["all"]["hit_at_1"] == pytest.approx(1.0)


def test_gru4rec_typed_events_from_transactions() -> None:
    rows: list[dict[str, Any]] = []
    for order_idx in range(10):
        rows.extend(
            [
                {"order_id": f"e{order_idx}", "line_no": 1, "event_type": "section", "val": "exterior"},
                {"order_id": f"e{order_idx}", "line_no": 2, "event_type": "item", "val": "paint_ext"},
                {"order_id": f"e{order_idx}", "line_no": 3, "event_type": "item", "val": "brush_ext"},
                {"order_id": f"i{order_idx}", "line_no": 1, "event_type": "section", "val": "interior"},
                {"order_id": f"i{order_idx}", "line_no": 2, "event_type": "item", "val": "paint_int"},
                {"order_id": f"i{order_idx}", "line_no": 3, "event_type": "item", "val": "roller_int"},
            ]
        )
    df = pd.DataFrame(rows)
    model = rusket.GRU4Rec.from_transactions(
        df,
        transaction_col="order_id",
        item_col="val",
        timestamp_col="line_no",
        event_type_col="event_type",
        target_event_type="item",
        factors=16,
        max_seq=12,
        epochs=40,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=7,
    ).fit()

    ids_ext, _ = model.recommend_items(prefix=[("section", "exterior")], n=4)
    ids_int, _ = model.recommend_items(prefix=[("section", "interior")], n=4)
    assert ids_ext[0] == "paint_ext"
    assert ids_int[0] == "paint_int"
    assert "exterior" not in set(ids_ext.tolist())
    assert "interior" not in set(ids_int.tolist())


def test_gru4rec_eos_stop_probability_calibrated_and_disabled() -> None:
    seqs = [["a", "b"], ["c"], ["c", "d"]] * 16
    model = rusket.GRU4Rec(
        factors=16,
        max_seq=8,
        epochs=60,
        batch_size=12,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        predict_end=True,
        seed=19,
    ).fit(seqs)

    p_empty = model.predict_end_probability(prefix=[])
    p_a = model.predict_end_probability(prefix=["a"])
    p_ab = model.predict_end_probability(prefix=["a", "b"])
    p_c = model.predict_end_probability(prefix=["c"])
    assert 0.0 <= p_empty <= 1.0
    assert 0.0 <= p_a <= 1.0
    assert 0.0 <= p_ab <= 1.0
    assert p_empty < 0.2
    assert p_a < p_ab
    assert p_ab > 0.8
    assert 0.25 < p_c < 0.75

    batch_probs = model.predict_end_probabilities([[], ["a"], ["a", "b"]])
    np.testing.assert_allclose(batch_probs, [p_empty, p_a, p_ab], rtol=1e-6, atol=1e-6)

    recs, _ = model.recommend_items(["a", "b"], n=10)
    assert set(recs.tolist()) == {"a", "b", "c", "d"}

    no_eos = rusket.GRU4Rec(factors=8, epochs=2, predict_end=False, seed=42).fit(seqs[:4])
    with pytest.raises(RuntimeError, match="EOS head"):
        no_eos.predict_end_probability([])
    with pytest.raises(RuntimeError, match="EOS head"):
        no_eos.predict_end_probabilities([[]])


def test_gru4rec_multislot_contexts_warm_start_and_persistence(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    combos = [
        ("web", "order", "eu", "sku_1"),
        ("web", "quote", "eu", "sku_2"),
        ("app", "order", "us", "sku_3"),
        ("app", "quote", "us", "sku_4"),
    ]
    doc_id = 0
    for _ in range(12):
        for ch, dt, rg, sku in combos:
            doc_id += 1
            rows.append(
                {
                    "doc_id": doc_id,
                    "line_no": 1,
                    "user_id": "cust_42",
                    "channel": ch,
                    "document_type": dt,
                    "region": rg,
                    "item_id": sku,
                }
            )
            rows.append(
                {
                    "doc_id": doc_id,
                    "line_no": 2,
                    "user_id": "cust_42",
                    "channel": ch,
                    "document_type": dt,
                    "region": rg,
                    "item_id": "finish",
                }
            )
    df = pd.DataFrame(rows)
    model = rusket.GRU4Rec.from_transactions(
        df,
        transaction_col="doc_id",
        item_col="item_id",
        timestamp_col="line_no",
        user_col="user_id",
        context_cols=["channel", "document_type", "region"],
        context_dropout=0.0,
        unknown_dropout=0.0,
        factors=16,
        max_seq=8,
        epochs=45,
        batch_size=8,
        learning_rate=0.02,
        seed=23,
    ).fit()

    assert model.context_slot_names == ["channel", "document_type", "region"]
    for ch, dt, rg, expected_sku in combos:
        ctx = {"channel": ch, "document_type": dt, "region": rg}
        ids, _ = model.recommend_items(prefix=[], n=1, user="cust_42", contexts=ctx)
        assert ids[0] == expected_sku

    # Unseen / missing slot values fall back cleanly to index 0 without error.
    ids_unk, scores_unk = model.recommend_items(
        prefix=[], n=3, user="unknown_cust", contexts={"channel": "web", "region": "apac"}
    )
    assert len(ids_unk) == 3 and np.all(np.isfinite(scores_unk))

    # Row-oriented & column-oriented context APIs in fit() and recommend_batch().
    col_model = rusket.GRU4Rec(factors=8, epochs=2, context_dropout=0.15, seed=5).fit(
        [["a", "b"], ["c", "d"]],
        contexts={"channel": ["web", "app"], "region": ["eu", "us"]},
    )
    assert col_model.context_slot_names == ["channel", "region"]
    col_batch, _ = col_model.recommend_batch(
        [[], []], n=2, contexts={"channel": ["web", "app"], "region": ["eu", "us"]}
    )
    assert len(col_batch) == 2

    # Warm-start into reordered + expanded context slots.
    ws_model = rusket.GRU4Rec(factors=16, max_seq=8, epochs=1, seed=99).fit(
        [["sku_1", "finish"], ["sku_2", "sku_new"]],
        users=["cust_42", "cust_99"],
        contexts=[
            {"region": "eu", "channel": "web", "tier": "pro"},
            {"region": "us", "channel": "app", "tier": "std"},
        ],
        warm_start=model,
    )
    assert ws_model.context_slot_names == ["channel", "region", "tier"]
    assert ws_model.item_factors.shape[0] == 4

    # Portable .rusket and legacy .pkl round-trip preserve exact predictions and EOS probabilities.
    probe_ctx = {"channel": "web", "document_type": "order", "region": "eu"}
    exp_ids, exp_scores = model.recommend_items(["sku_1"], n=4, user="cust_42", contexts=probe_ctx)
    exp_p = model.predict_end_probability(["sku_1", "finish"], user="cust_42", contexts=probe_ctx)
    for ext in (".rusket", ".pkl"):
        path = tmp_path / f"gru_multi{ext}"
        model.save(path)
        loaded = rusket.load_model(path)
        assert loaded.context_slot_names == ["channel", "document_type", "region"]
        got_ids, got_scores = loaded.recommend_items(["sku_1"], n=4, user="cust_42", contexts=probe_ctx)
        got_p = loaded.predict_end_probability(["sku_1", "finish"], user="cust_42", contexts=probe_ctx)
        assert list(got_ids) == list(exp_ids)
        np.testing.assert_allclose(got_scores, exp_scores, rtol=1e-5, atol=1e-5)
        assert got_p == pytest.approx(exp_p, abs=1e-6)


def test_gru4rec_int8_quantization_and_persistence(tmp_path: Path) -> None:
    seqs = [["a", "b", "c"], ["d", "e", "f"]] * 12
    fp32 = rusket.GRU4Rec(
        factors=16,
        max_seq=8,
        epochs=40,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=31,
    ).fit(seqs)

    assert not fp32.is_quantized
    q = fp32.quantize_int8()
    assert not fp32.is_quantized
    assert q.is_quantized

    for prefix in ([], ["a"], ["a", "b"], ["d"], ["d", "e"]):
        fp_ids, _ = fp32.recommend_items(prefix, n=3)
        q_ids, q_scores = q.recommend_items(prefix, n=3)
        assert fp_ids[0] == q_ids[0]
        assert len(set(fp_ids.tolist()) & set(q_ids.tolist())) >= 2
        assert np.all(np.isfinite(q_scores))
        assert abs(fp32.predict_end_probability(prefix) - q.predict_end_probability(prefix)) < 0.05

    save_dir = tmp_path / "gru_int8.rusket"
    q.save(save_dir)
    loaded = rusket.load_model(save_dir)
    assert loaded.is_quantized
    assert list(loaded.recommend_items(["a"], n=3)[0]) == list(q.recommend_items(["a"], n=3)[0])


def test_gru4rec_v050_rusket_backward_compat_and_validation(tmp_path: Path) -> None:
    model = rusket.GRU4Rec(factors=8, epochs=2, predict_end=False, seed=42).fit(
        [["a", "b"], ["b", "c"]], contexts=["web", "app"]
    )
    archive = tmp_path / "gru_v050.rusket"
    model.save(archive)
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in (
        "_aux_labels",
        "_aux_map",
        "_context_slot_names",
        "_context_slot_labels",
        "_context_slot_maps",
        "_target_event_type",
        "target_event_type",
        "predict_end",
    ):
        manifest["attrs"].pop(key, None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = rusket.load_model(archive)
    ids, scores = loaded.recommend_items(["a"], n=2, context="web")
    assert len(ids) == 2 and np.all(np.isfinite(scores))

    df = pd.DataFrame({"txn": [1, 1], "item": ["a", "b"], "et": ["s", "i"], "c1": ["w", "w"], "c2": ["x", "x"]})
    with pytest.raises(ValueError, match="not both"):
        rusket.GRU4Rec.from_transactions(
            df, transaction_col="txn", item_col="item", context_col="c1", context_cols=["c1", "c2"]
        )
    with pytest.raises(ValueError, match="target_event_type"):
        rusket.GRU4Rec.from_transactions(df, transaction_col="txn", item_col="item", event_type_col="et")
    with pytest.raises(ValueError, match="duplicate"):
        rusket.GRU4Rec.from_transactions(df, transaction_col="txn", item_col="item", context_cols=["c1", "c1"])
    with pytest.raises(ValueError, match="quantize"):
        model.export_onnx(tmp_path / "bad.onnx", quantize="fp16")  # type: ignore[arg-type]

    multi = rusket.GRU4Rec.from_transactions(
        df, transaction_col="txn", item_col="item", context_cols=["c1", "c2"], epochs=1
    ).fit()
    with pytest.raises(ValueError, match="context slots"):
        multi.recommend_items(["a"], n=2, context="w")
    with pytest.raises(TypeError, match="not both"):
        multi.recommend_items(["a"], prefix=["a"], n=2)
