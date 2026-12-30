"""End-to-end integration tests for direct DuckDB <-> rusket Arrow PyCapsule interop."""

from __future__ import annotations

from typing import Any, Literal

import pytest

duckdb = pytest.importorskip("duckdb")

import rusket  # noqa: E402


def _make_db() -> Any:
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE products (
            item_id VARCHAR,
            item_idx INTEGER,
            category VARCHAR
        );
        INSERT INTO products VALUES
            ('bread',   0, 'bakery'),
            ('butter',  1, 'dairy'),
            ('milk',    2, 'dairy'),
            ('cheese',  3, 'dairy'),
            ('coffee',  4, 'beverages'),
            ('filters', 5, 'beverages'),
            ('sugar',   6, 'beverages'),
            ('tea',     7, 'beverages');

        CREATE TABLE orders (
            user_id VARCHAR,
            txn_id  BIGINT,
            item_id VARCHAR,
            item_idx INTEGER,
            weight  DOUBLE
        );
        INSERT INTO orders VALUES
            ('u0', 1,  'bread',   0, 1.0), ('u0', 1,  'butter',  1, 1.0), ('u0', 1,  'milk',    2, 1.0),
            ('u1', 2,  'bread',   0, 1.0), ('u1', 2,  'butter',  1, 1.0), ('u1', 2,  'cheese',  3, 1.0),
            ('u2', 3,  'bread',   0, 1.0), ('u2', 3,  'milk',    2, 1.0), ('u2', 3,  'cheese',  3, 1.0),
            ('u3', 4,  'butter',  1, 1.0), ('u3', 4,  'milk',    2, 1.0), ('u3', 4,  'cheese',  3, 1.0),
            ('u4', 5,  'bread',   0, 1.0), ('u4', 5,  'butter',  1, 1.0), ('u4', 5,  'milk',    2, 1.0),
            ('u5', 6,  'coffee',  4, 1.0), ('u5', 6,  'filters', 5, 1.0), ('u5', 6,  'sugar',   6, 1.0),
            ('u6', 7,  'coffee',  4, 1.0), ('u6', 7,  'filters', 5, 1.0), ('u6', 7,  'tea',     7, 1.0),
            ('u7', 8,  'coffee',  4, 1.0), ('u7', 8,  'sugar',   6, 1.0), ('u7', 8,  'tea',     7, 1.0),
            ('u8', 9,  'filters', 5, 1.0), ('u8', 9,  'sugar',   6, 1.0), ('u8', 9,  'tea',     7, 1.0),
            ('u9', 10, 'coffee',  4, 1.0), ('u9', 10, 'filters', 5, 1.0), ('u9', 10, 'sugar',   6, 1.0);
    """)
    return con


@pytest.mark.parametrize("method", ["fpgrowth", "eclat", "negfin", "lcm"])
def test_mine_duckdb_real(method: Literal["fpgrowth", "eclat", "fin", "negfin", "lcm"]) -> None:
    con = _make_db()
    names = [r[0] for r in con.execute("SELECT item_id FROM products ORDER BY item_idx").fetchall()]
    freq = rusket.mine_duckdb(
        con,
        "SELECT txn_id, item_idx FROM orders",
        n_items=len(names),
        txn_col="txn_id",
        item_col="item_idx",
        min_support=0.3,
        max_len=3,
        chunk_size=10,
        method=method,
        column_names=names,
    )
    assert len(freq) > 0
    assert {"support", "itemsets"} <= set(freq.columns)
    all_items = {it for s in freq["itemsets"] for it in s}
    assert all_items <= set(names)

    if method != "lcm":
        rules = rusket.association_rules(freq, num_itemsets=10, metric="confidence", min_threshold=0.5)
        assert len(rules) > 0


def test_fpminer_add_arrow_stream_duckdb_relation_skips_nulls() -> None:
    con = _make_db()
    con.execute("INSERT INTO orders VALUES ('u_null', NULL, 'bread', 0, 1.0), ('u_null', 99, 'bread', NULL, 1.0)")
    rel = con.sql("SELECT txn_id, item_idx FROM orders")
    miner = rusket.FPMiner(n_items=8)
    miner.add_arrow_stream(rel, "txn_id", "item_idx")
    assert miner.n_rows == 30
    assert miner.n_transactions == 10
    freq = miner.mine(min_support=0.3, method="fpgrowth")
    assert len(freq) > 0


def test_from_transactions_csr_duckdb_relation() -> None:
    con = _make_db()
    # Add duplicate (txn_id, item_id) to verify deduplication in Rust.
    con.execute("INSERT INTO orders VALUES ('u0', 1, 'bread', 0, 1.0)")
    csr_str, cols_str = rusket.from_transactions_csr(
        con.sql("SELECT txn_id, item_id FROM orders"),
        transaction_col="txn_id",
        item_col="item_id",
    )
    assert csr_str.shape == (10, 8)
    assert csr_str.nnz == 30
    assert set(cols_str) == {"bread", "butter", "milk", "cheese", "coffee", "filters", "sugar", "tea"}

    csr_int, cols_int = rusket.from_transactions_csr(
        con.sql("SELECT txn_id, item_idx FROM orders"),
        transaction_col="txn_id",
        item_col="item_idx",
    )
    assert csr_int.shape == (10, 8)
    assert csr_int.nnz == 30
    assert len(cols_int) == 8


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (rusket.ALS, {"factors": 2, "alpha": 40.0, "regularization": 0.05, "iterations": 15, "seed": 42}),
        (rusket.RP3Beta, {"alpha": 0.85, "beta": 0.4, "top_k": 10}),
        (rusket.EASE, {"regularization": 1.0}),
        (rusket.SANSA, {"l2": 1.0, "density": 1.0, "target_nnz_per_row": 8, "refinement_steps": 4}),
    ],
)
def test_recommenders_from_duckdb_and_table_roundtrip(cls: type[Any], kwargs: dict[str, Any]) -> None:
    con = _make_db()
    model = cls.from_transactions(
        con.sql("SELECT user_id, item_id, weight FROM orders"),
        user_col="user_id",
        item_col="item_id",
        rating_col="weight",
        **kwargs,
    ).fit()

    recs = model.recommend_table(n=3, exclude_seen=True)
    assert isinstance(recs, rusket.Table)
    assert recs.column_names == ["user_id", "item_id", "score"]
    assert len(recs) == 30

    # Query rusket.Table directly inside DuckDB SQL without Python conversion.
    joined = con.sql("""
        SELECT r.user_id, r.item_id, p.category, r.score
        FROM recs r
        JOIN products p USING (item_id)
        ORDER BY r.user_id, r.score DESC
    """).fetchall()
    assert len(joined) == 30

    # User u0 saw {bread, butter, milk}; top unseen recommendation must be 'cheese' (same cluster).
    u0_rows = [row for row in joined if row[0] == "u0"]
    assert u0_rows[0][1] == "cheese"
    assert u0_rows[0][2] == "dairy"
    assert {"bread", "butter", "milk"}.isdisjoint({r[1] for r in u0_rows})

    # User u5 saw {coffee, filters, sugar}; top unseen recommendation must be 'tea' (same cluster).
    u5_rows = [row for row in joined if row[0] == "u5"]
    assert u5_rows[0][1] == "tea"
    assert u5_rows[0][2] == "beverages"
    assert {"coffee", "filters", "sugar"}.isdisjoint({r[1] for r in u5_rows})


def test_recommend_table_subset_users() -> None:
    con = _make_db()
    model = rusket.RP3Beta.from_transactions(
        con.sql("SELECT user_id, item_id FROM orders"),
        user_col="user_id",
        item_col="item_id",
    ).fit()
    recs = model.recommend_table(users=["u0", "u5"], n=2, exclude_seen=True)
    rows = con.sql("SELECT DISTINCT user_id FROM recs ORDER BY user_id").fetchall()
    assert [r[0] for r in rows] == ["u0", "u5"]
    assert len(recs) == 4


def test_miners_from_duckdb_relation() -> None:
    con = _make_db()
    rel = con.sql("SELECT txn_id, item_id FROM orders")
    fp = rusket.FPGrowth.from_transactions(
        rel, transaction_col="txn_id", item_col="item_id", min_support=0.3, use_colnames=True
    ).mine()
    ec = rusket.Eclat.from_transactions(
        rel, transaction_col="txn_id", item_col="item_id", min_support=0.3, use_colnames=True
    ).mine()
    assert len(fp) > 0
    assert len(ec) == len(fp)
