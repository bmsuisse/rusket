"""Next-item prediction with pure-Rust GRU4Rec and NextItemTransition.

Demonstrates:
1. Leakage-free ``group_temporal_split()`` over linked document groups
2. ``NextItemTransition`` with distance decay, first-item anchors, recency-decayed
   cold-start profiles, active-catalog filtering, and ``predict_end_probability()``
3. ``GRU4Rec`` with ``BOS``/``UNK`` tokens for position-0 cold start (empty prefix ``[]``)
   and exact analytical BPTT in pure Rust
4. Sliced prefix evaluation via ``evaluate_next_item()``
5. Portable ``.rusket`` directory persistence (zero pickle)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

import rusket


def _build_demo_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    # Two clear workflows: workshop tools (u1, order) and painting (u2, quote).
    patterns = [
        ("u1", "north", "p_shop", "order", ["drill", "bits", "anchors", "gloves"]),
        ("u2", "south", "p_home", "quote", ["primer", "paint", "roller", "tape"]),
    ]
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    doc_id = 0
    for day in range(0, 90, 3):
        ts = base + pd.Timedelta(days=day)
        for user, region, project, ctx, items in patterns:
            doc_id += 1
            for pos, sku in enumerate(items):
                rows.append(
                    {
                        "doc_id": doc_id,
                        "group_id": f"grp-{doc_id}",
                        "timestamp": ts + pd.Timedelta(minutes=pos),
                        "user_id": user,
                        "region": region,
                        "project_id": project,
                        "context": ctx,
                        "item_id": sku,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    df = _build_demo_df()

    print("=== 1. Leakage-free group_temporal_split ===")
    train_df, val_df, test_df, excluded = rusket.group_temporal_split(
        df,
        group_col="group_id",
        timestamp_col="timestamp",
        val_from=pd.Timestamp("2026-02-20T00:00:00Z"),
        test_from=pd.Timestamp("2026-03-10T00:00:00Z"),
    )
    print(f"Rows: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, excluded_groups={excluded}")

    test_grouped = test_df.sort_values(["doc_id", "timestamp"]).groupby("doc_id", sort=False)
    test_seqs = [g["item_id"].tolist() for _, g in test_grouped]
    test_users = [g["user_id"].iloc[0] for _, g in test_grouped]
    test_ctx = [g["context"].iloc[0] for _, g in test_grouped]
    test_profiles = [{"user_id": g["user_id"].iloc[0], "region": g["region"].iloc[0]} for _, g in test_grouped]

    print("\n=== 2. NextItemTransition (distance decay + cold-start backoff + end probability) ===")
    tr_model = rusket.NextItemTransition.from_transactions(
        train_df,
        transaction_col="doc_id",
        item_col="item_id",
        timestamp_col="timestamp",
        user_col="user_id",
        context_col="context",
        group_col="group_id",
        profile_cols=[("user_id", "region"), ("region",)],
        profile_min_counts=[2, 2],
        boost_cols={"project_id": (0.5, 2)},
        window=4,
        first_item_weight=1.0,
        min_item_groups=2,
    ).fit()

    tr_metrics = rusket.evaluate_next_item(
        tr_model, test_seqs, k=3, users=test_users, contexts=test_ctx, profiles=test_profiles
    )
    print(
        f"Transition all Hit@1={tr_metrics['all']['hit_at_1']:.3f}, first Hit@1={tr_metrics['first']['hit_at_1']:.3f}"
    )
    print(
        f"End probability: mid={tr_model.predict_end_probability(['drill']):.3f}, "
        f"end={tr_model.predict_end_probability(['drill', 'bits', 'anchors', 'gloves']):.3f}"
    )

    print("\n=== 3. GRU4Rec (pure-Rust BPTT + BOS position-0 cold start) ===")
    gru_model = rusket.GRU4Rec.from_transactions(
        train_df,
        transaction_col="doc_id",
        item_col="item_id",
        timestamp_col="timestamp",
        user_col="user_id",
        context_col="context",
        group_col="group_id",
        factors=16,
        max_seq=8,
        epochs=30,
        batch_size=16,
        learning_rate=0.02,
        unknown_dropout=0.0,
        context_dropout=0.0,
        seed=42,
    ).fit()

    gru_metrics = rusket.evaluate_next_item(gru_model, test_seqs, k=3, users=test_users, contexts=test_ctx)
    print(
        f"GRU4Rec    all Hit@1={gru_metrics['all']['hit_at_1']:.3f}, first Hit@1={gru_metrics['first']['hit_at_1']:.3f}"
    )
    print("Position-0 (empty prefix []) for u1:", gru_model.recommend_items([], n=3, user="u1", context="order")[0])
    print("Position-0 (empty prefix []) for u2:", gru_model.recommend_items([], n=3, user="u2", context="quote")[0])

    print("\n=== 4. Portable .rusket save/load (zero pickle) ===")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gru4rec.rusket"
        gru_model.save(path)
        reloaded = rusket.load_model(path)
        items, _ = reloaded.recommend_items(["drill", "bits"], n=2, user="u1", context="order")
        print("Reloaded next items after ['drill', 'bits']:", list(items))


if __name__ == "__main__":
    main()
