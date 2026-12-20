"""End-to-end tests for GRU4Rec, NextItemTransition, group_temporal_split, and evaluate_next_item."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import rusket


def test_next_item_transition_decay_anchor_and_eligibility() -> None:
    sequences = [
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["a", "rare_sku"],
        ["x", "b", "y"],
        ["x", "b", "y"],
    ]
    model = rusket.NextItemTransition(
        window=4,
        distance_decay=1.0,
        first_item_weight=2.0,
        min_item_groups=2,
    ).fit(sequences, groups=[0, 1, 2, 3, 4])

    assert "rare_sku" not in model.eligible_items
    items_a, _ = model.recommend_items(["a", "b"], n=2)
    items_x, _ = model.recommend_items(["x", "b"], n=2)
    assert items_a[0] == "c"
    assert items_x[0] == "y"

    # Active-catalog filter removes "c".
    filtered, _ = model.recommend_items(["a", "b"], n=2, active_items={"a", "b", "x", "y"})
    assert "c" not in list(filtered)


def test_next_item_transition_cold_start_backoff_boost_and_end_prob() -> None:
    df = pd.DataFrame(
        [
            {"doc_id": 1, "ts": 1.0, "user": "u1", "region": "north", "proj": "p1", "ctx": "order", "item": "old"},
            {"doc_id": 2, "ts": 100.0, "user": "u1", "region": "north", "proj": None, "ctx": "order", "item": "new"},
            {"doc_id": 3, "ts": 100.0, "user": "u1", "region": "north", "proj": None, "ctx": "order", "item": "new"},
            {
                "doc_id": 4,
                "ts": 100.0,
                "user": "u2",
                "region": "north",
                "proj": "p1",
                "ctx": "order",
                "item": "proj_hit",
            },
            {
                "doc_id": 5,
                "ts": 100.0,
                "user": "u2",
                "region": "south",
                "proj": "p1",
                "ctx": "quote",
                "item": "proj_hit",
            },
        ]
    )
    model = rusket.NextItemTransition.from_transactions(
        df,
        transaction_col="doc_id",
        item_col="item",
        timestamp_col="ts",
        user_col="user",
        context_col="ctx",
        profile_cols=[("user", "region"), ("region",)],
        profile_min_counts=[2, 1],
        boost_cols={"proj": (5.0, 2)},
        recency_half_life=10.0,
    ).fit()

    # Empty prefix cold start: recent "new" beats stale "old".
    items, _ = model.recommend_items([], n=3, profile={"user": "u1", "region": "north"})
    assert items[0] == "new"

    # With secondary project RRF boost, "proj_hit" takes top spot.
    boosted, _ = model.recommend_items([], n=3, profile={"user": "u1", "region": "north"}, boost={"proj": "p1"})
    assert boosted[0] == "proj_hit"

    # Empirical end probability is bounded and higher after terminal items.
    end_seqs = [["s1", "s2", "s3"]] * 20
    end_model = rusket.NextItemTransition().fit(end_seqs)
    p_start = end_model.predict_end_probability(["s1"])
    p_end = end_model.predict_end_probability(["s1", "s2", "s3"])
    assert 0.0 <= p_start <= 1.0
    assert 0.0 <= p_end <= 1.0
    assert p_end > p_start


def test_next_item_transition_persistence(tmp_path: Path) -> None:
    seqs = [["a", "b", "c"], ["a", "b", "c"], ["x", "y", "z"]]
    model = rusket.NextItemTransition(window=4, first_item_weight=1.0).fit(seqs)
    expected_items, expected_scores = model.recommend_items(["a", "b"], n=3)

    # Portable .rusket directory format (no pickle).
    portable_path = tmp_path / "transition.rusket"
    model.save(portable_path)
    loaded_portable = rusket.load_model(portable_path)
    got_items, got_scores = loaded_portable.recommend_items(["a", "b"], n=3)
    assert list(got_items) == list(expected_items)
    assert list(got_scores) == pytest.approx(list(expected_scores))

    # Legacy pickle format.
    pkl_path = tmp_path / "transition.pkl"
    model.save(pkl_path)
    loaded_pkl = rusket.load_model(pkl_path)
    got_items_p, _ = loaded_pkl.recommend_items(["a", "b"], n=3)
    assert list(got_items_p) == list(expected_items)


def test_gru4rec_bos_convergence_warm_start_and_persistence(tmp_path: Path) -> None:
    seqs = [["a", "b", "c"], ["x", "y", "z"]] * 8
    users = ["u1", "u2"] * 8
    contexts = ["order", "quote"] * 8

    model = rusket.GRU4Rec(
        factors=16,
        max_seq=8,
        epochs=40,
        batch_size=8,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit(seqs, users=users, contexts=contexts)

    # Position-0 cold start (empty prefix []) via BOS + user/context conditioning.
    u1_first, _ = model.recommend_items([], n=1, user="u1", context="order")
    u2_first, _ = model.recommend_items([], n=1, user="u2", context="quote")
    assert u1_first[0] == "a"
    assert u2_first[0] == "x"

    # Next-item prediction after prefix ["a"].
    after_a, _ = model.recommend_items(["a"], n=1, user="u1", context="order")
    assert after_a[0] == "b"

    # Warm-start into an expanded vocabulary.
    seqs_v2 = [*seqs, ["a", "b", "new_sku"]]
    users_v2 = [*users, "u3"]
    contexts_v2 = [*contexts, "order"]
    model_v2 = rusket.GRU4Rec(factors=16, max_seq=8, epochs=2, batch_size=8, seed=7).fit(
        seqs_v2, users=users_v2, contexts=contexts_v2, warm_start=model
    )
    assert model_v2.item_factors.shape[0] == 7
    assert model_v2.raw_item_embeddings.shape[0] == 7 + 3

    # Portable .rusket round-trip (zero pickle).
    portable_path = tmp_path / "gru4rec.rusket"
    model.save(portable_path)
    loaded = rusket.load_model(portable_path)
    got_items, got_scores = loaded.recommend_items(["a"], n=3, user="u1", context="order")
    exp_items, exp_scores = model.recommend_items(["a"], n=3, user="u1", context="order")
    assert list(got_items) == list(exp_items)
    assert list(got_scores) == pytest.approx(list(exp_scores))

    # Active-catalog filter.
    filtered, _ = model.recommend_items(["a"], n=2, user="u1", context="order", active_items={"a", "c", "x", "y", "z"})
    assert "b" not in list(filtered)


def test_group_temporal_split_excludes_spanning_groups() -> None:
    df = pd.DataFrame(
        {
            "group_id": ["g_train", "g_train", "g_span", "g_span", "g_val", "g_test"],
            "ts": pd.to_datetime(
                [
                    "2026-01-01T00:00:00Z",
                    "2026-01-15T00:00:00Z",
                    "2026-01-25T00:00:00Z",
                    "2026-02-05T00:00:00Z",
                    "2026-02-10T00:00:00Z",
                    "2026-03-05T00:00:00Z",
                ]
            ),
            "item": ["a", "b", "c", "d", "e", "f"],
        }
    )
    val_from = pd.Timestamp("2026-02-01T00:00:00Z")
    test_from = pd.Timestamp("2026-03-01T00:00:00Z")
    train_df, val_df, test_df, excluded = rusket.group_temporal_split(df, "group_id", "ts", val_from, test_from)

    assert excluded == 1
    assert set(train_df["group_id"]) == {"g_train"}
    assert set(val_df["group_id"]) == {"g_val"}
    assert set(test_df["group_id"]) == {"g_test"}


def test_evaluate_next_item_slices() -> None:
    seqs = [["a", "b", "c"], ["a", "b", "c"], ["x", "y", "z"], ["x", "y", "z"]]
    contexts = ["order", "order", "quote", "quote"]
    model = rusket.NextItemTransition(window=4, first_item_weight=1.0).fit(seqs, contexts=contexts)

    metrics = rusket.evaluate_next_item(model, seqs, k=2, contexts=contexts)
    assert {"all", "first", "first_five", "second", "third", "context_order", "context_quote"} <= set(metrics)
    assert metrics["all"]["count"] == 12
    assert metrics["second"]["hit_at_1"] == pytest.approx(1.0)
    assert metrics["third"]["hit_at_1"] == pytest.approx(1.0)
    assert metrics["all"]["mrr_at_2"] >= metrics["all"]["hit_at_1"]


def test_next_item_duckdb_roundtrip() -> None:
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE products (item_id VARCHAR, category VARCHAR);
        INSERT INTO products VALUES
            ('drill', 'tools'), ('bits', 'tools'), ('gloves', 'safety'),
            ('paint', 'decor'), ('roller', 'decor'), ('tape', 'decor');

        CREATE TABLE orders (doc_id INT, seq_pos INT, user_id VARCHAR, ctx VARCHAR, item_id VARCHAR);
        INSERT INTO orders VALUES
            (1, 1, 'u1', 'order', 'drill'),  (1, 2, 'u1', 'order', 'bits'),   (1, 3, 'u1', 'order', 'gloves'),
            (2, 1, 'u1', 'order', 'drill'),  (2, 2, 'u1', 'order', 'bits'),   (2, 3, 'u1', 'order', 'gloves'),
            (3, 1, 'u2', 'quote', 'paint'),  (3, 2, 'u2', 'quote', 'roller'), (3, 3, 'u2', 'quote', 'tape'),
            (4, 1, 'u2', 'quote', 'paint'),  (4, 2, 'u2', 'quote', 'roller'), (4, 3, 'u2', 'quote', 'tape');
    """)

    rel = con.sql("SELECT doc_id, seq_pos, user_id, ctx, item_id FROM orders")
    tr_model = rusket.NextItemTransition.from_transactions(
        rel,
        transaction_col="doc_id",
        item_col="item_id",
        timestamp_col="seq_pos",
        user_col="user_id",
        context_col="ctx",
    ).fit()
    tr_recs = tr_model.recommend_table([["drill", "bits"], ["paint", "roller"]], n=2, users=["u1", "u2"])  # noqa: F841
    rows = con.sql("""
        SELECT r.user_id, r.item_id, p.category, r.score
        FROM tr_recs r
        JOIN products p USING (item_id)
        ORDER BY r.user_id, r.score DESC
    """).fetchall()
    assert len(rows) == 4
    assert [r[1] for r in rows if r[0] == "u1"][0] == "gloves"
    assert [r[1] for r in rows if r[0] == "u2"][0] == "tape"

    gru_model = rusket.GRU4Rec.from_transactions(
        con.sql("SELECT doc_id, seq_pos, user_id, ctx, item_id FROM orders"),
        transaction_col="doc_id",
        item_col="item_id",
        timestamp_col="seq_pos",
        user_col="user_id",
        context_col="ctx",
        factors=8,
        epochs=25,
        batch_size=4,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit()
    gru_recs = gru_model.recommend_table([[], []], n=1, users=["u1", "u2"], contexts=["order", "quote"])  # noqa: F841
    start_rows = con.sql("SELECT user_id, item_id FROM gru_recs ORDER BY user_id").fetchall()
    assert start_rows == [("u1", "drill"), ("u2", "paint")]
