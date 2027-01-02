from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp

from rusket import (
    ALS,
    ContentBased,
    CoVisitation,
    HybridRecommender,
    NextBestAction,
    PopularityRecommender,
    Recommender,
    RuleBasedRecommender,
    Table,
    score_potential,
)

pl = pytest.importorskip("polars")


def test_covisitation_sessions_times_events_and_full_api() -> None:
    sessions = [
        ["a", "b", "c"],
        ["a", "b", "d"],
        ["a", "b"],
        ["c", "d"],
    ]
    times = [
        [0.0, 10.0, 500.0],
        [100.0, 110.0, 120.0],
        [200.0, 205.0],
        [300.0, 310.0],
    ]
    events = [
        ["view", "cart", "buy"],
        ["view", "cart", "view"],
        ["view", "buy"],
        ["view", "buy"],
    ]

    model = CoVisitation(
        max_time_gap=1000.0,
        time_decay="exponential",
        time_decay_tau=100.0,
        recency_half_life=500.0,
        alpha=0.5,
        beta=0.5,
        top_k_neighbors=10,
        symmetric=False,
        event_weights={("view", "cart"): 3.0, ("view", "buy"): 5.0},
    ).fit(sessions, session_times=times, session_events=events)
    assert model.fitted is True

    # recommend_items
    recs, scores = model.recommend_items(["a"], n=3, history_times=[400.0], history_events=["view"], exclude_seen=True)
    assert "a" not in set(recs.tolist())
    assert len(recs) >= 1
    assert recs[0] == "b"
    assert all(scores[i] >= scores[i + 1] - 1e-6 for i in range(len(scores) - 1))

    # score_candidates & rank_candidates consistency (unknown candidate gets 0.0)
    cand_scores = model.score_candidates(["a"], ["b", "c", "d", "unknown"])
    assert cand_scores.shape == (4,)
    assert float(cand_scores[3]) == 0.0
    assert float(cand_scores[0]) > float(cand_scores[1])

    ranked_items, ranked_scores = model.rank_candidates(["a"], ["unknown", "d", "c", "b"], n=2)
    assert len(ranked_items) == 2
    assert ranked_items[0] == "b"
    assert ranked_scores[0] == pytest.approx(float(cand_scores[0]), abs=1e-5)

    # recommend_from_items with weights and active_items
    rf_items, rf_scores = model.recommend_from_items(["a"], weights=[2.0], n=3, active_items=["b", "c"])
    assert rf_items.tolist() == ["b", "c"]
    assert rf_scores.shape == (2,)
    assert np.all(np.isfinite(rf_scores))
    assert float(rf_scores[0]) > float(rf_scores[1]) > 0.0
    np.testing.assert_allclose(rf_scores, 2.0 * cand_scores[:2], rtol=1e-5, atol=1e-5)

    # similar_items & similar_items_batch (unknown item yields empty row)
    sim_ids, sim_scores = model.similar_items("a", n=2)
    assert "a" not in set(sim_ids.tolist())
    assert len(sim_ids) >= 1
    u_sim_ids, u_sim_scores = model.similar_items("never_seen", n=2)
    assert len(u_sim_ids) == 0
    assert len(u_sim_scores) == 0

    sb_items, sb_scores = model.similar_items_batch(["a", "never_seen"], n=2)
    assert len(sb_items) == 2
    assert sb_items[0] == sim_ids.tolist()
    assert sb_items[1] == []
    assert len(sb_scores) == 2

    # recommend_batch & recommend_table & export_neighbors
    rb_items, rb_scores = model.recommend_batch([["a"], ["c"]], n=2, exclude_seen=True)
    assert len(rb_items) == 2
    assert rb_items == [["b", "d"], ["d"]]
    assert "a" not in rb_items[0]
    assert "c" not in rb_items[1]
    assert len(rb_scores) == 2
    r_a_items, r_a_scores = model.recommend_items(["a"], n=2, exclude_seen=True)
    r_c_items, r_c_scores = model.recommend_items(["c"], n=2, exclude_seen=True)
    assert rb_items[0] == r_a_items.tolist()
    assert rb_items[1] == r_c_items.tolist()
    np.testing.assert_allclose(rb_scores[0], r_a_scores, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rb_scores[1], r_c_scores, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rb_scores[0], [cand_scores[0], cand_scores[2]], rtol=1e-5, atol=1e-5)
    assert float(rb_scores[0][0]) > float(rb_scores[0][1]) > 0.0
    assert float(rb_scores[1][0]) > 0.0

    tbl = model.recommend_table([["a"], ["c"]], n=2, users=["u0", "u1"])
    assert isinstance(tbl, Table)
    assert tbl.column_names == ["user_id", "item_id", "score"]
    assert tbl.num_columns == 3
    assert tbl.num_rows == 3
    tbl_df = pl.DataFrame(tbl)
    assert tbl_df.columns == ["user_id", "item_id", "score"]
    assert tbl_df.height == 3
    assert tbl_df["user_id"].to_list() == ["u0", "u0", "u1"]
    assert tbl_df["item_id"].to_list() == ["b", "d", "d"]
    np.testing.assert_allclose(
        tbl_df["score"].to_numpy(), np.concatenate([rb_scores[0], rb_scores[1]]), rtol=1e-5, atol=1e-5
    )

    nbr_df = model.export_neighbors(n=2, include_labels=True)
    assert isinstance(nbr_df, pd.DataFrame)
    assert list(nbr_df.columns) == ["item_id", "neighbor_id", "score"]
    assert len(nbr_df) > 0
    empty_nbr = model.export_neighbors(n=0)
    assert len(empty_nbr) == 0

    # from_transactions with pandas & polars
    tx_pd = pd.DataFrame(
        {
            "sess": [1, 1, 2, 2],
            "item": ["x", "y", "x", "z"],
            "ts": [10.0, 20.0, 30.0, 40.0],
            "ev": ["view", "buy", "view", "view"],
        }
    )
    m_tx = CoVisitation.from_transactions(
        tx_pd, transaction_col="sess", item_col="item", timestamp_col="ts", event_col="ev"
    ).fit()
    tx_recs, _ = m_tx.recommend_items(["x"], n=2, exclude_seen=True)
    assert set(tx_recs.tolist()) == {"y", "z"}

    m_pl = CoVisitation.from_transactions(pl.from_pandas(tx_pd), transaction_col="sess", item_col="item").fit()
    pl_recs, _ = m_pl.recommend_items(["x"], n=2, exclude_seen=True)
    assert set(pl_recs.tolist()) == {"y", "z"}

    # Error paths
    with pytest.raises(RuntimeError, match="already fitted"):
        model.fit(sessions)
    with pytest.raises(ValueError, match="empty sessions"):
        CoVisitation().fit([[], []])
    with pytest.raises(ValueError, match="history_times length"):
        model.score_candidates(["a", "b"], ["c"], history_times=[1.0])
    with pytest.raises(ValueError, match="history_events length"):
        model.score_candidates(["a", "b"], ["c"], history_events=["view"])
    with pytest.raises(ValueError):
        model.rank_candidates(["a"], ["b"], n=-1)
    with pytest.raises(RuntimeError, match="not been fitted"):
        CoVisitation().recommend_items(["a"])


def test_content_based_tfidf_similarity_and_errors() -> None:
    with pytest.raises(NotImplementedError):
        ContentBased.from_transactions(pd.DataFrame({"u": [0], "i": [0]}))
    with pytest.raises(ValueError, match="No text data"):
        ContentBased().fit()
    with pytest.raises(TypeError):
        ContentBased.from_dataframe([{"id": 1, "text": "hello"}], item_col="id", text_col="text")

    df = pd.DataFrame(
        {
            "sku": ["espresso", "latte", "drill", "hammer"],
            "desc": [
                "dark roast espresso coffee beans",
                "creamy latte espresso coffee drink",
                "cordless power drill woodworking tool",
                "heavy steel claw hammer woodworking tool",
            ],
        }
    )
    model = ContentBased.from_dataframe(df, item_col="sku", text_col="desc", max_features=100, ngram_range=(1, 2))
    with pytest.raises(RuntimeError, match="not been fitted"):
        _ = model.similarity_matrix

    model.fit()
    assert model.fitted is True
    sim = model.similarity_matrix
    assert sim.shape == (4, 4)
    np.testing.assert_allclose(sim, sim.T, atol=1e-5)
    np.testing.assert_allclose(np.diag(sim), np.zeros(4), atol=1e-5)

    items, scores = model.recommend_similar("espresso", n=2)
    assert "espresso" not in set(items.tolist())
    assert items[0] == "latte"
    assert float(scores[0]) > float(scores[1])

    # Polars input works identically
    pl_model = ContentBased.from_dataframe(pl.from_pandas(df), item_col="sku", text_col="desc").fit()
    pl_items, pl_scores = pl_model.recommend_similar("drill", n=2)
    assert pl_items[0] == "hammer"
    assert float(pl_scores[0]) > float(pl_scores[1])

    with pytest.raises(RuntimeError, match="already fitted"):
        model.fit()
    with pytest.raises(ValueError, match="not found"):
        model.recommend_similar("nonexistent", n=2)


def test_rule_based_recommender_dict_dataframe_labels_and_scoring() -> None:
    x = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )

    # Dict rules with out-of-bounds entries ignored
    dict_model = RuleBasedRecommender({0: [1, 2, 99], 1: [3]}, default_score=2.5).fit(x)
    assert dict_model.fitted is True
    ids0, scores0 = dict_model.recommend_items(0, n=5, exclude_seen=True)
    assert ids0.tolist() == [1, 2]
    np.testing.assert_allclose(scores0, [2.5, 2.5], atol=1e-5)

    cand = dict_model.score_candidates(2, [2, 3, 0])
    np.testing.assert_allclose(cand, [2.5, 2.5, 0.0], atol=1e-5)

    rf_ids, rf_scores = dict_model.recommend_from_items([0], weights=[2.0], n=5, exclude_seen=True, active_items=[2])
    assert rf_ids.tolist() == [2]
    np.testing.assert_allclose(rf_scores, [5.0], atol=1e-5)

    # DataFrame rules with custom columns & duplicate summation
    rules_df = pd.DataFrame(
        {
            "src": [0, 0, 0],
            "dst": [2, 2, 3],
            "w": [1.5, 0.5, 3.0],
        }
    )
    df_model = RuleBasedRecommender(rules_df, antecedent_col="src", consequent_col="dst", score_col="w").fit(x)
    df_ids, df_scores = df_model.recommend_items(0, n=5, exclude_seen=True)
    assert df_ids.tolist() == [3, 2]
    np.testing.assert_allclose(df_scores, [3.0, 2.0], atol=1e-5)

    # DataFrame rules with score_col=None uses default_score
    df_default = RuleBasedRecommender(
        rules_df[["src", "dst"]], antecedent_col="src", consequent_col="dst", score_col=None, default_score=4.0
    ).fit(x)
    np.testing.assert_allclose(df_default.score_candidates(0, [3]), [4.0], atol=1e-5)

    # String labels via from_transactions
    tx = pd.DataFrame({"u": ["u0", "u1"], "i": ["bread", "butter"]})
    str_model = RuleBasedRecommender.from_transactions(
        tx, user_col="u", item_col="i", rules={"bread": ["butter"]}, default_score=3.0
    ).fit()
    s_ids, s_scores = str_model.recommend_items(0, n=2, exclude_seen=True)
    assert len(s_ids) == 1
    assert float(s_scores[0]) == pytest.approx(3.0, abs=1e-5)

    # Errors
    with pytest.raises(TypeError, match="dict or a pandas DataFrame"):
        RuleBasedRecommender(cast(Any, ["bad"])).fit(x)
    with pytest.raises(RuntimeError, match="not been fitted"):
        RuleBasedRecommender({0: [1]}).recommend_items(0)


def test_hybrid_recommender_exact_blending_and_validation() -> None:
    # Model A scores user 0: item 0 -> 10, item 1 -> 5, item 2 -> 0
    # Model B scores user 0: item 0 -> 0,  item 1 -> 2, item 2 -> 4
    # Min-max normalized A: [1.0, 0.5, 0.0], B: [0.0, 0.5, 1.0]
    # Weights (0.75, 0.25): item 0 -> 0.75, item 1 -> 0.50, item 2 -> 0.25
    m_a = ALS.from_factors(
        np.array([[1.0]], dtype=np.float32),
        np.array([[10.0], [5.0], [0.0]], dtype=np.float32),
    )
    m_b = ALS.from_factors(
        np.array([[1.0]], dtype=np.float32),
        np.array([[0.0], [2.0], [4.0]], dtype=np.float32),
    )
    hybrid = HybridRecommender([(m_a, 3.0), (m_b, 1.0)]).fit()
    assert "ALS(w=0.75)" in repr(hybrid)
    assert "ALS(w=0.25)" in repr(hybrid)

    ids, scores = hybrid.recommend_items(0, n=3, exclude_seen=False)
    assert ids.tolist() == [0, 1, 2]
    np.testing.assert_allclose(scores, [0.75, 0.50, 0.25], rtol=1e-5, atol=1e-5)

    # Validation errors
    with pytest.raises(ValueError, match="At least one"):
        HybridRecommender([])
    with pytest.raises(ValueError, match="finite and non-negative"):
        HybridRecommender([(m_a, -1.0)])
    with pytest.raises(ValueError, match="finite and non-negative"):
        HybridRecommender([(m_a, float("nan"))])
    with pytest.raises(ValueError, match="Total weight must be positive"):
        HybridRecommender([(m_a, 0.0)])


def test_recommender_next_best_action_and_score_potential() -> None:
    uf = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    itf = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.1, 0.9],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    als = ALS.from_factors(uf, itf)
    # Embeddings where item 3 is identical to anchor item 0, while items 1 and 2 are orthogonal to item 0
    embs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    rules_df = pd.DataFrame(
        {
            "antecedents": [frozenset({0}), frozenset({0}), frozenset({1, 2})],
            "consequents": [frozenset({2}), frozenset({1}), frozenset({3})],
            "lift": [2.0, 5.0, 10.0],
            "confidence": [0.8, 0.6, 0.9],
        }
    )

    rec = Recommender(model=als, rules_df=rules_df, item_embeddings=embs)
    nba = NextBestAction(model=als, rules_df=rules_df, item_embeddings=embs)
    assert isinstance(nba, Recommender)

    # alpha=1.0 -> pure CF (item 0 highest for user 0)
    cf_ids, _ = rec.recommend_for_user(0, n=2, alpha=1.0)
    assert cf_ids[0] == 0

    # alpha=0.0 with target_item_for_semantic=0 -> pure semantic (items 0 and 3 tie at 1.0)
    sem_ids, sem_scores = rec.recommend_for_user(0, n=2, alpha=0.0, target_item_for_semantic=0)
    assert set(sem_ids.tolist()) == {0, 3}
    np.testing.assert_allclose(sem_scores, [1.0, 1.0], atol=1e-5)

    # alpha=0.5 blends CF and semantic
    hyb_ids, hyb_scores = rec.recommend_for_user(0, n=4, alpha=0.5, target_item_for_semantic=0)
    assert hyb_ids[0] == 0
    assert hyb_scores[0] == pytest.approx(1.0, abs=1e-5)

    # predict_next_chunk
    hist_df = pd.DataFrame({"uid": [0, 0, 1]})
    chunk = rec.predict_next_chunk(hist_df, user_col="uid", k=2)
    assert isinstance(chunk, pd.DataFrame)
    assert list(chunk.columns) == ["uid", "recommended_items"]
    assert chunk["uid"].tolist() == [0, 1]
    assert all(len(row) == 2 for row in chunk["recommended_items"])

    # recommend_for_cart orders by lift descending and excludes cart items
    assert rec.recommend_for_cart([0], n=5) == [1, 2]
    assert rec.recommend_for_cart([0, 1], n=5) == [2]
    assert rec.recommend_for_cart([99], n=5) == []

    # Errors in Recommender
    with pytest.raises(ValueError, match="Dimension mismatch"):
        Recommender(model=als, item_embeddings=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Model is not provided"):
        Recommender().recommend_for_user(0)
    with pytest.raises(ValueError, match="Association rules are not provided"):
        Recommender(model=als).recommend_for_cart([0])

    # score_potential exact matrix with -inf masking and target_categories subsetting
    pot = score_potential([[0, 1], [3]], als)
    assert pot.shape == (2, 4)
    assert np.isneginf(pot[0, 0])
    assert np.isneginf(pot[0, 1])
    assert pot[0, 2] == pytest.approx(0.1, abs=1e-5)
    assert pot[0, 3] == pytest.approx(0.0, abs=1e-5)
    assert np.isneginf(pot[1, 3])
    assert pot[1, 2] == pytest.approx(0.9, abs=1e-5)

    pot_sub = score_potential([[1], [3]], als, target_categories=[1, 3])
    assert pot_sub.shape == (2, 2)
    assert np.isneginf(pot_sub[0, 0])
    assert pot_sub[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert pot_sub[1, 0] == pytest.approx(0.2, abs=1e-5)
    assert np.isneginf(pot_sub[1, 1])

    with pytest.raises(ValueError, match="user_factors"):
        score_potential([[0]], ContentBased())
    with pytest.raises(NotImplementedError):
        score_potential([[0]], PopularityRecommender())


def test_popularity_score_candidates_and_recommend_from_items() -> None:
    x = sp.csr_matrix(
        np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    pop = PopularityRecommender().fit(x)
    # Popularities: item 0 -> 2, item 1 -> 3, item 2 -> 2, item 3 -> 0
    scores = pop.score_candidates(0, [3, 1, 0, 2])
    np.testing.assert_allclose(scores, [0.0, 3.0, 2.0, 2.0], atol=1e-5)
    assert len(pop.score_candidates(0, [])) == 0

    ids, rf_scores = pop.recommend_from_items([1], n=3, exclude_seen=True, active_items=[0, 2, 3])
    # Tie between 0 and 2 breaks by ascending item ID
    assert ids.tolist() == [0, 2, 3]
    np.testing.assert_allclose(rf_scores, [2.0, 2.0, 0.0], atol=1e-5)

    e_ids, e_scores = pop.recommend_from_items([1], n=0)
    assert len(e_ids) == 0
    assert len(e_scores) == 0

    with pytest.raises(ValueError, match="non-negative"):
        pop.recommend_from_items([1], n=-1)
    with pytest.raises(ValueError, match="integer"):
        pop.score_candidates(True, [0])
