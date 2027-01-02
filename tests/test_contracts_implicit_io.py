"""Contract tests for ImplicitRecommender ingestion, rusket.Table, exports, and visualization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import rusket

go = pytest.importorskip("plotly.graph_objects")
pl = pytest.importorskip("polars")


def make_interaction_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["alice", "alice", "bob", "bob", "carol", "carol"],
            "item_id": ["book", "pen", "pen", "lamp", "book", "lamp"],
            "weight": [2.0, 1.0, 3.0, 1.0, 1.5, 2.0],
        }
    )


def test_from_transactions_backends_nulls_and_errors() -> None:
    """from_transactions ingests Pandas, Polars, PyArrow, drops nulls, and defers fitting."""
    df = make_interaction_df()

    # Default column inference (first two columns) on Pandas
    m_default = rusket.ALS.from_transactions(
        df[["user_id", "item_id"]], factors=2, iterations=2, seed=42, use_cuda=False
    )
    assert m_default.fitted is False
    m_default.fit()
    assert m_default.fitted is True
    assert m_default.user_factors.shape == (3, 2)
    assert m_default.item_factors.shape == (3, 2)

    # Null rows in Pandas are dropped cleanly from interactions while preserving non-null user/item space
    df_with_null = pd.DataFrame(
        {
            "user_id": ["alice", None, "bob", "carol"],
            "item_id": ["book", "pen", None, "lamp"],
        }
    )
    m_null = rusket.ALS.from_transactions(
        df_with_null, user_col="user_id", item_col="item_id", factors=2, iterations=1, seed=42, use_cuda=False
    ).fit()
    assert m_null.user_factors.shape == (3, 2)
    assert m_null.item_factors.shape == (3, 2)
    # User 1 ("bob") only had a null item row, so all 3 items remain unseen
    bob_ids, _ = m_null.recommend_items(1, n=3, exclude_seen=True)
    assert len(bob_ids) == 3

    # Polars with rating_col
    m_pl = rusket.ALS.from_transactions(
        pl.from_pandas(df),
        user_col="user_id",
        item_col="item_id",
        rating_col="weight",
        factors=2,
        iterations=2,
        seed=42,
        use_cuda=False,
    ).fit()
    assert m_pl.user_factors.shape == (3, 2)

    # PyArrow Table (explicit columns and inferred columns)
    arrow_tbl = pa.Table.from_pandas(df)
    m_pa_explicit = rusket.ALS.from_transactions(
        arrow_tbl,
        user_col="user_id",
        item_col="item_id",
        rating_col="weight",
        factors=2,
        iterations=2,
        seed=42,
        use_cuda=False,
    ).fit()
    assert m_pa_explicit.user_factors.shape == (3, 2)

    m_pa_inferred = rusket.ALS.from_transactions(
        pa.Table.from_pandas(df[["user_id", "item_id"]]),
        factors=2,
        iterations=2,
        seed=42,
        use_cuda=False,
    ).fit()
    assert m_pa_inferred.user_factors.shape == (3, 2)

    # Invalid input type raises TypeError or AttributeError (non-DataFrame)
    with pytest.raises((TypeError, AttributeError)):
        rusket.ALS.from_transactions([["a", "b"]], factors=2, use_cuda=False)


def test_fit_transactions_warns_and_fits() -> None:
    """fit_transactions emits DeprecationWarning and prepares+fits in one step."""
    df = make_interaction_df()
    model = rusket.ALS(factors=2, iterations=2, seed=42, use_cuda=False)
    with pytest.warns(DeprecationWarning, match="fit_transactions is deprecated"):
        fitted = model.fit_transactions(df, user_col="user_id", item_col="item_id", rating_col="weight")
    assert isinstance(fitted, rusket.ALS)
    assert model.fitted is True
    ids, scores = model.recommend_items(0, n=2, exclude_seen=False)
    assert len(ids) == 2 and len(scores) == 2


def test_recommend_table_and_rusket_table_arrow_interop() -> None:
    """recommend_table returns a rusket.Table supporting Arrow PyCapsule interop and user filtering."""
    df = make_interaction_df()
    model = rusket.ALS.from_transactions(
        df, user_col="user_id", item_col="item_id", factors=2, iterations=3, seed=42, use_cuda=False
    ).fit()

    # All users, exclude_seen=True -> each user saw 2 of 3 items, so 1 item left per user
    tbl_unseen = model.recommend_table(n=5, exclude_seen=True)
    assert isinstance(tbl_unseen, rusket.Table)
    assert tbl_unseen.column_names == ["user_id", "item_id", "score"]
    assert tbl_unseen.num_columns == 3
    assert tbl_unseen.num_rows == 3
    assert len(tbl_unseen) == 3

    # Convert to PyArrow and Polars via Arrow PyCapsule stream
    pa_tbl = pa.table(tbl_unseen)
    assert pa_tbl.column_names == ["user_id", "item_id", "score"]
    assert pa_tbl.num_rows == 3
    pl_tbl = pl.DataFrame(tbl_unseen)
    assert isinstance(pl_tbl, pl.DataFrame)
    assert pl_tbl.height == 3
    assert set(pl_tbl["user_id"].to_list()) == {"alice", "bob", "carol"}

    # Seen items are excluded for alice (who interacted with book and pen -> only lamp remains)
    alice_items = pl_tbl.filter(pl.col("user_id") == "alice")["item_id"].to_list()
    assert alice_items == ["lamp"]

    # exclude_seen=False returns all 3 items for specific users (by external label and internal int index)
    tbl_sub = model.recommend_table(users=["alice", 1], n=3, exclude_seen=False)
    assert isinstance(tbl_sub, rusket.Table)
    assert tbl_sub.num_rows == 6
    pl_sub = pl.DataFrame(tbl_sub)
    assert isinstance(pl_sub, pl.DataFrame)
    assert set(pl_sub["user_id"].to_list()) == {"alice", "bob"}

    # Empty users list returns 0-row rusket.Table with valid schema
    tbl_empty = model.recommend_table(users=[], n=3)
    assert isinstance(tbl_empty, rusket.Table)
    assert tbl_empty.num_rows == 0
    assert tbl_empty.column_names == ["user_id", "item_id", "score"]

    # rusket.Table itself can be ingested back via Arrow PyCapsule stream
    roundtrip = rusket.ALS.from_transactions(
        tbl_sub,
        user_col="user_id",
        item_col="item_id",
        rating_col="score",
        factors=2,
        iterations=1,
        seed=1,
        use_cuda=False,
    ).fit()
    assert roundtrip.user_factors.shape == (2, 2)
    assert roundtrip.item_factors.shape == (3, 2)

    # Error cases: unknown user and unfitted model
    with pytest.raises(ValueError, match="Unknown user"):
        model.recommend_table(users=["nonexistent_user"], n=2)

    unfitted = rusket.ALS(factors=2, use_cuda=False)
    with pytest.raises(RuntimeError):
        unfitted.recommend_table(n=2)


def test_export_neighbors_labels_filtering_and_validation() -> None:
    """export_neighbors exports item-neighbor pairs with optional labels and active_items."""
    item_factors = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(user_factors, item_factors, item_labels=["A", "B", "C"])

    df_lbl = model.export_neighbors(n=1, include_labels=True)
    assert isinstance(df_lbl, pd.DataFrame)
    assert list(df_lbl.columns) == ["item_id", "neighbor_id", "score"]
    assert len(df_lbl) == 3
    pairs = dict(zip(df_lbl["item_id"], df_lbl["neighbor_id"], strict=True))
    assert pairs == {"A": "B", "B": "A", "C": "B"}

    df_idx = model.export_neighbors(n=1, include_labels=False)
    assert list(df_idx["item_id"]) == [0, 1, 2]
    assert list(df_idx["neighbor_id"]) == [1, 0, 1]

    # active_items restricts eligible neighbors
    df_act = model.export_neighbors(n=2, active_items=[2], include_labels=True)
    assert set(df_act["neighbor_id"]) == {"C"}
    assert set(df_act["item_id"]) == {"A", "B"}

    # n=0 yields empty DataFrame
    df_zero = model.export_neighbors(n=0)
    assert len(df_zero) == 0
    assert list(df_zero.columns) == ["item_id", "neighbor_id", "score"]

    with pytest.raises(ValueError):
        model.export_neighbors(n=-1)
    with pytest.raises(RuntimeError):
        rusket.ALS(factors=2, use_cuda=False).export_neighbors(n=2)


def test_export_factors_export_user_factors_and_visualize_factors() -> None:
    """export_factors, export_user_factors, and visualize_factors produce expected outputs."""
    item_factors = np.array(
        [
            [3.0, 4.0, 0.0],
            [0.0, 3.0, 4.0],
            [4.0, 0.0, 3.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[3.0, 4.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32)
    model = rusket.ALS.from_factors(
        user_factors,
        item_factors,
        user_labels=["u0", "u1"],
        item_labels=["i0", "i1", "i2", "i3"],
    )

    # Item factors: pandas normalized with labels
    if_pd = model.export_factors(include_labels=True, normalize=True, format="pandas")
    assert isinstance(if_pd, pd.DataFrame)
    assert len(if_pd) == 4
    assert "vector" in if_pd.columns
    for vec in if_pd["vector"]:
        assert float(np.linalg.norm(np.asarray(vec, dtype=np.float64))) == pytest.approx(1.0, abs=1e-5)

    # Item factors: polars without labels
    if_pl = model.export_factors(include_labels=False, normalize=False, format="polars")
    assert isinstance(if_pl, pl.DataFrame)
    assert if_pl.height == 4

    # User factors: pandas normalized and polars unnormalized
    uf_pd = model.export_user_factors(include_labels=True, normalize=True, format="pandas")
    assert isinstance(uf_pd, pd.DataFrame)
    assert len(uf_pd) == 2
    for vec in uf_pd["vector"]:
        assert float(np.linalg.norm(np.asarray(vec, dtype=np.float64))) == pytest.approx(1.0, abs=1e-5)

    uf_pl = model.export_user_factors(include_labels=False, normalize=False, format="polars")
    assert isinstance(uf_pl, pl.DataFrame)
    assert uf_pl.height == 2

    # visualize_factors returns a Plotly Figure
    fig = model.visualize_factors(labels=True, n_items=3)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1

    fig_no_labels = model.visualize_factors(labels=False, n_items=4)
    assert isinstance(fig_no_labels, go.Figure)
