"""Zero-dependency pure-Rust ONNX export and onnxruntime serving.

Install optional serving runtime with:
    pip install "rusket[onnx]"

Export itself requires **zero** external dependencies (no onnx, no torch, no onnxruntime).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse as sp

import rusket


def main() -> None:
    rng = np.random.default_rng(42)
    csr = sp.csr_matrix(
        (
            np.ones(12, dtype=np.float32),
            ([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4], [0, 1, 2, 0, 1, 3, 4, 5, 3, 4, 1, 2]),
        ),
        shape=(5, 6),
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        print("=== 1. Export ALS -> ONNX (zero-dep Rust encoder) ===")
        als = rusket.ALS(factors=8, iterations=10, use_biases=True, seed=42).fit(csr)
        als_onnx = out_dir / "als.onnx"
        als.export_onnx(als_onnx)
        print(f"Wrote {als_onnx.name} ({als_onnx.stat().st_size:,} bytes)")

        print("\n=== 2. Export ELSA (low-rank) -> ONNX ===")
        elsa = rusket.ELSA(factors=4, iterations=10, seed=7).fit(csr)
        elsa_onnx = out_dir / "elsa.onnx"
        elsa.export_onnx(elsa_onnx)
        print(f"Wrote {elsa_onnx.name} ({elsa_onnx.stat().st_size:,} bytes)")

        print("\n=== 3. Export GRU4Rec (BOS cold-start) -> ONNX ===")
        gru = rusket.GRU4Rec(
            factors=8, max_seq=6, epochs=15, batch_size=4, unknown_dropout=0.0, context_dropout=0.0, seed=42
        ).fit([["a", "b", "c"], ["x", "y", "z"]] * 4, users=["u1", "u2"] * 4)
        gru_onnx = out_dir / "gru4rec.onnx"
        gru.export_onnx(gru_onnx)
        print(f"Wrote {gru_onnx.name} ({gru_onnx.stat().st_size:,} bytes)")

        print("\n=== 4. Export PCA -> ONNX ===")
        X = rng.normal(size=(50, 8)).astype(np.float32)
        pca = rusket.PCA(n_components=3).fit(X)
        pca_onnx = out_dir / "pca.onnx"
        rusket.export_onnx(pca, pca_onnx)
        print(f"Wrote {pca_onnx.name} ({pca_onnx.stat().st_size:,} bytes)")

        try:
            sess = rusket.OnnxSession(als_onnx)
        except ImportError:
            print("\nonnxruntime not installed — skipping serving checks (`pip install 'rusket[onnx]'`).")
            return

        print("\n=== 5. Verify with onnxruntime ===")
        print("Inputs:", sess.input_names, "| Outputs:", sess.output_names, "| Meta:", sess.metadata)
        ids, scores = sess.recommend(
            {"user_ids": np.array([0, 2], dtype=np.int64)}, k=3, exclude_seen=[{0, 1, 2}, {3, 4, 5}]
        )
        print("Top-3 recommendations for users [0, 2]:", ids.tolist(), np.round(scores, 4).tolist())

        dense_x = csr.toarray().astype(np.float32)
        elsa_out = rusket.OnnxSession(elsa_onnx).run({"user_history": dense_x})[0]
        print(f"ELSA output shape: {elsa_out.shape}")

        gru_sess = rusket.OnnxSession(gru_onnx)
        toks = np.array([[1]], dtype=np.int64)
        lens = np.array([1], dtype=np.int32)
        logits = gru_sess.run(
            {
                "tokens": toks,
                "sequence_lens": lens,
                "user_ids": np.array([gru._user_map["u1"]], dtype=np.int64),
                "context_ids": np.array([0], dtype=np.int64),
            }
        )[0][0]
        top_idx = int(np.argmax(logits))
        print(f"GRU4Rec u1 start item: {gru._rev_item_map[top_idx]}")

        z_onnx = rusket.OnnxSession(pca_onnx).run({"x": X})[0]
        max_diff = float(np.max(np.abs(z_onnx - pca.transform(X))))
        print(f"PCA max_abs_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
