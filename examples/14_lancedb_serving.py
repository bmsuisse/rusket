"""
Example 14: Exporting and Serving Models with LanceDB
=====================================================

This example demonstrates how to:
1. Train a model in rusket
2. Save it to disk, load it using a generic loader
3. Export items as embeddings
4. Ingest them into LanceDB for fast serving
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import rusket


def main() -> None:
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        {
            "user_id": rng.integers(0, 100, 1000),
            "item_id": rng.integers(0, 50, 1000),
        }
    )

    model = rusket.ALS.from_pandas(data, factors=8, iterations=5).fit()

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "als_model.pkl"
        model.save(model_path)
        print(f"✅ Saved model to {model_path}")

        loaded_model = rusket.load_model(model_path)
        print(f"📦 Loaded model type: {type(loaded_model).__name__}")

        items_df = rusket.export_item_factors(
            loaded_model,
            normalize=True,
            format="pandas",
            include_labels=False,
        )
        print(f"🧮 Extracted {len(items_df)} item embeddings")

        print("\n🚀 Indexing into LanceDB...")
        try:
            import lancedb
        except ImportError:
            print("  lancedb not installed — skipping vector search demo (`pip install lancedb`).")
            return

        db = lancedb.connect(Path(temp_dir) / "lancedb")
        table = db.create_table("items", data=items_df)

        print("🔍 Testing Vector Search:")
        user_vector = loaded_model.user_factors[10]
        user_vector = user_vector / max(np.linalg.norm(user_vector), 1e-9)

        results = table.search(user_vector).limit(5).to_pandas()

        print("\nTop 5 Items for User 10 via LanceDB vector search:")
        print(results[["item_id", "_distance"]])


if __name__ == "__main__":
    main()
