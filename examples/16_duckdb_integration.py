"""Direct DuckDB <-> rusket integration via Arrow PyCapsule (__arrow_c_stream__).

Demonstrates 5 zero-copy DuckDB workflows without materializing Pandas DataFrames:
1. Streaming FP-Growth + association rules via ``rusket.mine_duckdb``
2. Direct ``FPMiner.add_arrow_stream(con.sql(...))`` on a DuckDBPyRelation
3. Direct ``rusket.from_transactions_csr(con.sql(...))`` (DuckDB -> Rust CSR)
4. End-to-end recommender round-trip: DuckDB SQL -> ALS/RP3Beta -> ``recommend_table()`` -> DuckDB JOIN
5. Direct ``FPGrowth.from_transactions(con.sql(...)).mine()`` on SQL-filtered baskets
"""

from __future__ import annotations

import duckdb

import rusket


def _setup_demo_db() -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB database with sample products and orders."""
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
            -- Cluster A: breakfast / bakery & dairy
            ('u0', 1,  'bread',   0, 1.0), ('u0', 1,  'butter',  1, 1.0), ('u0', 1,  'milk',    2, 1.0),
            ('u1', 2,  'bread',   0, 1.0), ('u1', 2,  'butter',  1, 1.0), ('u1', 2,  'cheese',  3, 1.0),
            ('u2', 3,  'bread',   0, 1.0), ('u2', 3,  'milk',    2, 1.0), ('u2', 3,  'cheese',  3, 1.0),
            ('u3', 4,  'butter',  1, 1.0), ('u3', 4,  'milk',    2, 1.0), ('u3', 4,  'cheese',  3, 1.0),
            ('u4', 5,  'bread',   0, 1.0), ('u4', 5,  'butter',  1, 1.0), ('u4', 5,  'milk',    2, 1.0),
            -- Cluster B: hot beverages
            ('u5', 6,  'coffee',  4, 1.0), ('u5', 6,  'filters', 5, 1.0), ('u5', 6,  'sugar',   6, 1.0),
            ('u6', 7,  'coffee',  4, 1.0), ('u6', 7,  'filters', 5, 1.0), ('u6', 7,  'tea',     7, 1.0),
            ('u7', 8,  'coffee',  4, 1.0), ('u7', 8,  'sugar',   6, 1.0), ('u7', 8,  'tea',     7, 1.0),
            ('u8', 9,  'filters', 5, 1.0), ('u8', 9,  'sugar',   6, 1.0), ('u8', 9,  'tea',     7, 1.0),
            ('u9', 10, 'coffee',  4, 1.0), ('u9', 10, 'filters', 5, 1.0), ('u9', 10, 'sugar',   6, 1.0);
    """)
    return con


def main() -> None:
    con = _setup_demo_db()
    item_names = [r[0] for r in con.execute("SELECT item_id FROM products ORDER BY item_idx").fetchall()]

    print("=== 1. mine_duckdb() zero-copy streaming + association rules ===")
    freq = rusket.mine_duckdb(
        con,
        "SELECT txn_id, item_idx FROM orders",
        n_items=len(item_names),
        txn_col="txn_id",
        item_col="item_idx",
        min_support=0.3,
        max_len=3,
        method="eclat",
        column_names=item_names,
    )
    rules = rusket.association_rules(freq, num_itemsets=10, metric="confidence", min_threshold=0.6)
    print(f"Found {len(freq)} frequent itemsets and {len(rules)} association rules.")
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(5).to_string(index=False))

    print("\n=== 2. FPMiner.add_arrow_stream() directly on a DuckDBPyRelation ===")
    miner = rusket.FPMiner(n_items=len(item_names))
    miner.add_arrow_stream(con.sql("SELECT txn_id, item_idx FROM orders"), "txn_id", "item_idx")
    freq_stream = miner.mine(min_support=0.3, method="negfin", column_names=item_names)
    print(f"Streamed {miner.n_rows} rows across {miner.n_transactions} baskets -> {len(freq_stream)} itemsets.")

    print("\n=== 3. from_transactions_csr() directly from DuckDB SQL ===")
    csr, csr_items = rusket.from_transactions_csr(
        con.sql("SELECT txn_id, item_id FROM orders"),
        transaction_col="txn_id",
        item_col="item_id",
    )
    print(f"Built CSR matrix {csr.shape} with {csr.nnz} non-zeros directly in Rust. Items: {csr_items}")

    print("\n=== 4. Zero-copy DuckDB -> ALS / RP3Beta -> recommend_table() -> DuckDB JOIN ===")
    als_model = rusket.ALS.from_transactions(
        con.sql("SELECT user_id, item_id, weight FROM orders"),
        user_col="user_id",
        item_col="item_id",
        rating_col="weight",
        factors=2,
        alpha=40.0,
        regularization=0.05,
        iterations=15,
        seed=42,
    ).fit()
    als_recs = als_model.recommend_table(users=["u0", "u5"], n=3, exclude_seen=True)  # noqa: F841
    print("ALS recommendations joined with DuckDB products table:")
    con.sql("""
        SELECT r.user_id, r.item_id, p.category, ROUND(r.score, 4) AS score
        FROM als_recs r
        JOIN products p USING (item_id)
        ORDER BY r.user_id, r.score DESC
    """).show()

    rp3_model = rusket.RP3Beta.from_transactions(
        con.sql("SELECT user_id, item_id, weight FROM orders"),
        user_col="user_id",
        item_col="item_id",
        rating_col="weight",
        alpha=0.85,
        beta=0.4,
    ).fit()
    rp3_recs = rp3_model.recommend_table(users=["u0", "u5"], n=3, exclude_seen=True)  # noqa: F841
    print("RP3Beta recommendations joined with DuckDB products table:")
    con.sql("""
        SELECT r.user_id, r.item_id, p.category, ROUND(r.score, 4) AS score
        FROM rp3_recs r
        JOIN products p USING (item_id)
        ORDER BY r.user_id, r.score DESC
    """).show()

    print("=== 5. FPGrowth.from_transactions() on SQL-filtered baskets ===")
    dairy_baskets = con.sql("""
        SELECT o.txn_id, o.item_id
        FROM orders o
        JOIN products p USING (item_id)
        WHERE p.category IN ('bakery', 'dairy')
    """)
    dairy_freq = rusket.FPGrowth.from_transactions(
        dairy_baskets,
        transaction_col="txn_id",
        item_col="item_id",
        min_support=0.4,
        use_colnames=True,
    ).mine()
    print(f"Found {len(dairy_freq)} frequent bakery/dairy itemsets.")


if __name__ == "__main__":
    main()
