"""Contract tests for evaluation metrics and evaluate_next_item."""

from __future__ import annotations

import math
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest

import rusket
from rusket import (
    ALS,
    GRU4Rec,
    ItemKNN,
    LightGCN,
    NextItemTransition,
    coverage_at_k,
    evaluate,
    evaluate_next_item,
    novelty_at_k,
)
from rusket.evaluation import MetricName
from rusket.evaluation import coverage_at_k as eval_coverage_at_k
from rusket.evaluation import evaluate as eval_evaluate
from rusket.evaluation import novelty_at_k as eval_novelty_at_k

pl = pytest.importorskip("polars")


class FixedRecommender:
    """Simple public recommender returning fixed ranked lists per user."""

    def __init__(self, recs: dict[int, list[int]]) -> None:
        self.recs = recs

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        del exclude_seen
        items = self.recs.get(int(user_id), [])[:n]
        scores = np.linspace(1.0, 0.1, len(items), dtype=np.float32) if items else np.empty(0, dtype=np.float32)
        return np.asarray(items, dtype=np.int32), scores


def test_metric_name_literal_values() -> None:
    assert set(get_args(MetricName)) == {"ndcg", "hr", "precision", "recall"}


def test_evaluate_exact_metrics_and_input_formats() -> None:
    # User 0: pred=[1, 2, 3, 5], actual=[1, 3, 4]
    #   hr@4 = 1.0, precision@4 = 2/4 = 0.5, recall@4 = 2/3
    #   dcg = 1/log2(2) + 1/log2(4) = 1.5
    #   idcg = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1.5 + 1/log2(3)
    # User 1: pred=[0, 1, 2, 3], actual=[9] -> all 0.0
    model = FixedRecommender({0: [1, 2, 3, 5], 1: [0, 1, 2, 3]})
    pdf = pd.DataFrame({"user": [0, 0, 0, 1], "item": [1, 3, 4, 9]})
    pldf = pl.DataFrame({"user": [0, 0, 0, 1], "item": [1, 3, 4, 9]})
    arr = np.array([[0, 1], [0, 3], [0, 4], [1, 9]], dtype=np.int32)

    expected_ndcg = 0.5 * (1.5 / (1.5 + 1.0 / math.log2(3.0)))
    expected = {
        "ndcg": expected_ndcg,
        "hr": 0.5,
        "precision": 0.25,
        "recall": 1.0 / 3.0,
    }

    for test_input in (pdf, pldf, arr):
        res = evaluate(model, test_input, k=4)
        assert set(res.keys()) == {"ndcg", "hr", "precision", "recall"}
        for name, val in expected.items():
            assert res[name] == pytest.approx(val, abs=1e-6)

    # Submodule re-export produces identical values
    sub_res = eval_evaluate(model, pdf, k=4, metrics=["ndcg", "hr"])
    assert set(sub_res.keys()) == {"ndcg", "hr"}
    assert sub_res["ndcg"] == pytest.approx(expected["ndcg"], abs=1e-6)
    assert sub_res["hr"] == pytest.approx(expected["hr"], abs=1e-6)

    # k=1 cutoff: User 0 hits item 1 at rank 1 (hr=1, p@1=1, r@1=1/3, ndcg=1.0); User 1 = 0
    res_k1 = evaluate(model, pdf, k=1)
    assert res_k1["hr"] == pytest.approx(0.5, abs=1e-6)
    assert res_k1["precision"] == pytest.approx(0.5, abs=1e-6)
    assert res_k1["recall"] == pytest.approx(1.0 / 6.0, abs=1e-6)
    assert res_k1["ndcg"] == pytest.approx(0.5, abs=1e-6)

    # Repeated calls are deterministic and side-effect free
    res_again = evaluate(model, pdf, k=4)
    for name in expected:
        assert res_again[name] == pytest.approx(expected[name], abs=1e-6)


def test_evaluate_empty_and_validation_errors() -> None:
    model = FixedRecommender({0: [1, 2]})

    empty_df = pd.DataFrame({"user": pd.Series([], dtype="int64"), "item": pd.Series([], dtype="int64")})
    res_empty = evaluate(model, empty_df, k=5, metrics=["precision", "ndcg"])
    assert res_empty == {"precision": 0.0, "ndcg": 0.0}

    empty_arr = np.empty((0, 2), dtype=np.int32)
    assert evaluate(model, empty_arr, k=5) == {"ndcg": 0.0, "hr": 0.0, "precision": 0.0, "recall": 0.0}

    with pytest.raises(ValueError, match="user"):
        evaluate(model, pd.DataFrame({"uid": [0], "item": [1]}))

    with pytest.raises(ValueError, match="user"):
        evaluate(model, pl.DataFrame({"uid": [0], "item": [1]}))

    with pytest.raises(ValueError, match="shape"):
        evaluate(model, np.array([1, 2, 3]))

    with pytest.raises(ValueError, match="shape"):
        evaluate(model, np.array([[1], [2]]))

    with pytest.raises(TypeError, match="recommend_items"):
        evaluate(object(), np.array([[0, 1]]))


def test_evaluate_real_models_labels_and_unknown_warnings() -> None:
    train_df = pd.DataFrame(
        {
            "u": ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4", "u1", "u2"],
            "i": ["a", "b", "b", "c", "c", "d", "a", "d", "c", "d"],
        }
    )
    test_known = pd.DataFrame({"user": ["u1", "u2", "u3"], "item": ["d", "a", "a"]})
    # u1 saw {a, b, c} -> only 'd' unseen (rank 1); u2 saw {b, c, d} -> only 'a' unseen (rank 1);
    # u3 saw {c, d} -> only {'a', 'b'} unseen (rank 1 or 2 at k=2).
    min_expected_ndcg = (2.0 + 1.0 / math.log2(3.0)) / 3.0

    # ALS uses batch_recommend path with label maps
    als = ALS.from_transactions(train_df, user_col="u", item_col="i", factors=4, iterations=4, seed=42).fit()
    als_res = evaluate(als, test_known, k=2)
    assert set(als_res.keys()) == {"ndcg", "hr", "precision", "recall"}
    assert als_res["hr"] == pytest.approx(1.0, abs=1e-6)
    assert als_res["recall"] == pytest.approx(1.0, abs=1e-6)
    assert als_res["precision"] == pytest.approx(0.5, abs=1e-6)
    assert min_expected_ndcg - 1e-6 <= als_res["ndcg"] <= 1.0 + 1e-6

    # ItemKNN uses recommend_items path (no batch_recommend) with label maps
    knn = ItemKNN.from_transactions(train_df, user_col="u", item_col="i", k=4).fit()
    knn_res = evaluate(knn, test_known, k=2)
    assert knn_res["hr"] == pytest.approx(1.0, abs=1e-6)
    assert knn_res["recall"] == pytest.approx(1.0, abs=1e-6)
    assert knn_res["precision"] == pytest.approx(0.5, abs=1e-6)
    assert min_expected_ndcg - 1e-6 <= knn_res["ndcg"] <= 1.0 + 1e-6

    # LightGCN uses external-id recommend_items path
    lgcn = LightGCN.from_transactions(
        train_df, transaction_col="u", item_col="i", factors=4, iterations=3, seed=42
    ).fit()
    lgcn_res = evaluate(lgcn, test_known, k=2)
    assert lgcn_res["hr"] == pytest.approx(1.0, abs=1e-6)
    assert lgcn_res["recall"] == pytest.approx(1.0, abs=1e-6)
    assert lgcn_res["precision"] == pytest.approx(0.5, abs=1e-6)
    assert min_expected_ndcg - 1e-6 <= lgcn_res["ndcg"] <= 1.0 + 1e-6

    # Unknown user and unknown item warnings (only u1 -> 'd' survives, rank 1 of 1 unseen item)
    test_unknown = pd.DataFrame(
        {
            "user": ["u1", "u_missing", "u2"],
            "item": ["d", "a", "item_missing"],
        }
    )
    with pytest.warns(UserWarning) as record:
        mixed_res = evaluate(als, test_unknown, k=2)
    msgs = [str(w.message) for w in record]
    assert any("unknown user labels" in m for m in msgs)
    assert any("unknown item labels" in m for m in msgs)
    assert mixed_res["hr"] == pytest.approx(1.0, abs=1e-6)
    assert mixed_res["recall"] == pytest.approx(1.0, abs=1e-6)
    assert mixed_res["ndcg"] == pytest.approx(1.0, abs=1e-6)
    assert mixed_res["precision"] == pytest.approx(0.5, abs=1e-6)

    # All-unknown interactions return all zeros
    all_unknown = pd.DataFrame({"user": ["ghost"], "item": ["phantom"]})
    with pytest.warns(UserWarning, match="unknown user labels"):
        zero_res = evaluate(als, all_unknown, k=2)
    assert zero_res == {"ndcg": 0.0, "hr": 0.0, "precision": 0.0, "recall": 0.0}


def test_coverage_at_k_values_and_edges() -> None:
    preds = [[0, 1, 2], [2, 3], [0, 3]]
    assert coverage_at_k(preds, 8) == pytest.approx(0.5)
    assert eval_coverage_at_k(preds, 8) == pytest.approx(0.5)
    assert coverage_at_k(preds, 4) == pytest.approx(1.0)
    assert coverage_at_k([], 5) == 0.0
    assert coverage_at_k([[], []], 5) == 0.0
    assert coverage_at_k(preds, 0) == 0.0
    assert coverage_at_k(preds, -3) == 0.0


def test_novelty_at_k_values_and_edges() -> None:
    # total_users = 3 -> denominator = 4
    # item 1 freq=3 -> p = 4/4 = 1.0 -> -log2(1.0) = 0.0
    # item 2 freq=1 -> p = 2/4 = 0.5 -> -log2(0.5) = 1.0
    # item 99 missing -> freq=0 -> p = 1/4 = 0.25 -> -log2(0.25) = 2.0
    pop = {1: 3, 2: 1}
    # User 0: (0.0 + 1.0) / 2 = 0.5
    # User 1: empty -> skipped
    # User 2: (2.0) / 1 = 2.0
    # Mean over 2 valid users = (0.5 + 2.0) / 2 = 1.25
    preds = [[1, 2], [], [99]]
    assert novelty_at_k(preds, pop, total_users=3) == pytest.approx(1.25, abs=1e-9)
    assert eval_novelty_at_k(preds, pop, total_users=3) == pytest.approx(1.25, abs=1e-9)

    # Rarer items produce strictly higher novelty than popular items
    assert novelty_at_k([[99]], pop, total_users=3) > novelty_at_k([[1]], pop, total_users=3)

    # Edge cases returning 0.0
    assert novelty_at_k([], pop, total_users=3) == 0.0
    assert novelty_at_k([[], []], pop, total_users=3) == 0.0
    assert novelty_at_k(preds, pop, total_users=0) == 0.0
    assert novelty_at_k(preds, pop, total_users=-5) == 0.0


def test_evaluate_next_item_slices_filters_and_unseen() -> None:
    train_seqs = [
        ["a", "b", "c", "d", "e", "f"],
        ["a", "b", "c", "d", "e", "f"],
        ["x", "y", "z"],
        ["x", "y", "z"],
    ]
    train_ctx = ["order", "order", "mobile", "mobile"]
    train_users = ["u1", "u1", "u2", "u2"]

    model = NextItemTransition(window=3, first_item_weight=1.0).fit(train_seqs, users=train_users, contexts=train_ctx)

    eval_seqs = [["a", "b", "c", "d", "e", "f", "unseen_sku"], ["x", "y", "z"]]
    eval_ctx = ["order", "mobile"]
    eval_users = ["u1", "u2"]

    res = evaluate_next_item(model, eval_seqs, k=3, users=eval_users, contexts=eval_ctx)

    # Position slices: 7 items in seq 0 + 3 items in seq 1 = 10 total
    assert res["all"]["count"] == 10
    assert res["first"]["count"] == 2
    assert res["second"]["count"] == 2
    assert res["third"]["count"] == 2
    assert res["fourth"]["count"] == 1
    assert res["first_five"]["count"] == 8  # positions 0..4 in seq0 (5) + 0..2 in seq1 (3)
    assert res["all"]["unseen_item"] == 1
    assert res["first"]["unseen_item"] == 0

    assert "context_order" in res
    assert res["context_order"]["count"] == 7
    assert "first_order" in res
    assert res["first_order"]["count"] == 1
    assert "context_mobile" in res
    assert res["context_mobile"]["count"] == 3
    assert "second_mobile" in res
    assert res["second_mobile"]["hit_at_1"] == pytest.approx(1.0)
    assert res["second_mobile"]["hit_at_3"] == pytest.approx(1.0)
    assert res["second_mobile"]["mrr_at_3"] == pytest.approx(1.0)

    # max_positions restricts prefix positions evaluated
    res_max2 = evaluate_next_item(model, eval_seqs, k=2, max_positions=2)
    assert res_max2["all"]["count"] == 4
    assert "first" in res_max2 and "second" in res_max2
    assert "third" not in res_max2

    # active_targets restricts evaluated targets
    res_active = evaluate_next_item(model, eval_seqs, k=2, active_targets={"b", "y"})
    assert res_active["all"]["count"] == 2
    assert res_active["second"]["count"] == 2
    assert "first" not in res_active

    # Empty evaluations return {}
    assert evaluate_next_item(model, [], k=3) == {}
    assert evaluate_next_item(model, [[]], k=3) == {}
    assert evaluate_next_item(model, eval_seqs, k=3, max_positions=0) == {}
    assert evaluate_next_item(model, eval_seqs, k=3, active_targets=set()) == {}

    # exclude_seen=True vs False on repeated-item sequences where 'a' -> 'a' dominates 'a' -> 'b'
    rep_seqs = [["a", "a", "a", "b"], ["a", "a", "a", "b"]]
    rep_model = NextItemTransition(window=1).fit(rep_seqs)
    m_incl = evaluate_next_item(rep_model, [["a", "a"]], k=1, exclude_seen=False)
    m_excl = evaluate_next_item(rep_model, [["a", "a"]], k=1, exclude_seen=True)
    assert m_incl["second"]["hit_at_1"] == pytest.approx(1.0)
    assert m_excl["second"]["hit_at_1"] == pytest.approx(0.0)


def test_evaluate_next_item_gru4rec_and_profiles_boosts() -> None:
    # Verify GRU4Rec works with evaluate_next_item (including max_seq windowing and mapping contexts)
    seqs = [["a", "b", "c", "d"], ["x", "y", "z", "w"]] * 4
    ctxs: list[Any] = [{"tier": "pro", "channel": "web"}, {"tier": "free", "channel": "app"}] * 4
    gru = GRU4Rec(factors=8, max_seq=2, epochs=15, batch_size=4, learning_rate=0.05, seed=42).fit(seqs, contexts=ctxs)
    gru_res = rusket.evaluate_next_item(
        gru,
        [["a", "b", "c", "d"]],
        k=3,
        contexts=[{"tier": "pro", "channel": "web"}],
        exclude_seen=False,
    )
    assert gru_res["all"]["count"] == 4
    assert gru_res["all"]["hit_at_1"] == pytest.approx(1.0)
    assert gru_res["all"]["hit_at_3"] == pytest.approx(1.0)
    assert gru_res["all"]["mrr_at_3"] == pytest.approx(1.0)
    assert gru_res["all"]["unseen_item"] == 0
    assert "context_channel=web,tier=pro" in gru_res
    assert "first_channel=web,tier=pro" in gru_res
    assert gru_res["context_channel=web,tier=pro"]["count"] == 4
    assert gru_res["context_channel=web,tier=pro"]["hit_at_1"] == pytest.approx(1.0)
    assert gru_res["first_channel=web,tier=pro"]["hit_at_1"] == pytest.approx(1.0)

    # Verify profiles and boosts forwarding on NextItemTransition:
    # Global majority starts with 'n1' (5 docs in north/p_north).
    # In region 'south', 's1' is majority (3 docs in p_south) over 'b1' (2 docs in p_special).
    rows: list[dict[str, Any]] = []
    doc = 1
    for idx in range(5):
        rows.append(
            {"doc": doc, "ts": float(doc * 10), "user": f"un{idx}", "region": "north", "proj": "p_north", "item": "n1"}
        )
        rows.append(
            {
                "doc": doc,
                "ts": float(doc * 10 + 1),
                "user": f"un{idx}",
                "region": "north",
                "proj": "p_north",
                "item": "n2",
            }
        )
        doc += 1
    for idx in range(3):
        rows.append(
            {"doc": doc, "ts": float(doc * 10), "user": f"us{idx}", "region": "south", "proj": "p_south", "item": "s1"}
        )
        rows.append(
            {
                "doc": doc,
                "ts": float(doc * 10 + 1),
                "user": f"us{idx}",
                "region": "south",
                "proj": "p_south",
                "item": "s2",
            }
        )
        doc += 1
    for idx in range(2):
        rows.append(
            {
                "doc": doc,
                "ts": float(doc * 10),
                "user": f"ub{idx}",
                "region": "south",
                "proj": "p_special",
                "item": "b1",
            }
        )
        rows.append(
            {
                "doc": doc,
                "ts": float(doc * 10 + 1),
                "user": f"ub{idx}",
                "region": "south",
                "proj": "p_special",
                "item": "b2",
            }
        )
        doc += 1
    df = pd.DataFrame(rows)
    nit = NextItemTransition.from_transactions(
        df,
        transaction_col="doc",
        item_col="item",
        timestamp_col="ts",
        user_col="user",
        profile_cols=[("region",)],
        profile_min_counts=[1],
        boost_cols={"proj": (5.0, 1)},
    ).fit()

    # Without profiles, global start prior picks 'n1', missing 's1' at rank 1
    no_prof_res = evaluate_next_item(nit, [["s1", "s2"]], k=2)
    assert no_prof_res["first"]["hit_at_1"] == pytest.approx(0.0)

    # Forwarding profiles=[{"region": "south"}] shifts rank-1 prediction to 's1'
    prof_res = evaluate_next_item(nit, [["s1", "s2"]], k=2, profiles=[{"region": "south"}])
    assert prof_res["all"]["count"] == 2
    assert prof_res["first"]["hit_at_1"] == pytest.approx(1.0)
    assert prof_res["second"]["hit_at_1"] == pytest.approx(1.0)

    # With profile 'south' alone, 's1' beats 'b1'; forwarding boosts=[{"proj": "p_special"}] promotes 'b1' to rank 1
    no_boost_res = evaluate_next_item(nit, [["b1", "b2"]], k=2, profiles=[{"region": "south"}])
    assert no_boost_res["first"]["hit_at_1"] == pytest.approx(0.0)

    pb_res = evaluate_next_item(
        nit,
        [["b1", "b2"]],
        k=2,
        profiles=[{"region": "south"}],
        boosts=[{"proj": "p_special"}],
    )
    assert pb_res["all"]["count"] == 2
    assert pb_res["first"]["hit_at_1"] == pytest.approx(1.0)
    assert pb_res["second"]["hit_at_1"] == pytest.approx(1.0)
