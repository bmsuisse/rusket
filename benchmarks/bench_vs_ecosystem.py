"""Head-to-head ecosystem benchmark suite for rusket v0.3.0.

Compares rusket directly against installed Python packages:
- `implicit` (ALS, BPR, ItemKNN) — if available
- `mlxtend` (FP-Growth + association rules)
- `efficient-apriori` (Apriori + rules)
- `scipy` / `numpy` (closed-form EASE^R)
- `scikit-learn` (PCA)
- `onnxruntime` (native Rust vs exported ONNX inference latency)

Run with:
    uv run python benchmarks/bench_vs_ecosystem.py
    uv run --with implicit python benchmarks/bench_vs_ecosystem.py
"""

from __future__ import annotations

import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse as sp

import rusket


def _bench(fn: Any, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if dt < best:
            best = dt
    return best


def main() -> None:
    print(f"Environment: {platform.platform()} | Python {platform.python_version()}")
    print(f"rusket {getattr(rusket, '__version__', 'dev')}\n")
    rng = np.random.default_rng(42)

    results: list[tuple[str, str, float, float]] = []

    # 1. Synthetic interaction matrix (4,000 users x 2,000 items, ~100k nnz)
    n_users, n_items, nnz = 4_000, 2_000, 100_000
    rows = rng.integers(0, n_users, size=nnz, dtype=np.int32)
    cols = rng.integers(0, n_items, size=nnz, dtype=np.int32)
    vals = np.ones(nnz, dtype=np.float32)
    csr = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
    csr.sum_duplicates()
    csr.sort_indices()

    t_als = _bench(lambda: rusket.ALS(factors=64, iterations=15, seed=42).fit(csr), repeats=2)
    print(f"ALS (4k×2k, 64f, 15it, cg=5)  rusket: {t_als*1e3:7.1f} ms")
    t_als_cg3 = _bench(lambda: rusket.ALS(factors=64, iterations=15, cg_iters=3, seed=42).fit(csr), repeats=2)
    print(f"ALS (4k×2k, 64f, 15it, cg=3)  rusket: {t_als_cg3*1e3:7.1f} ms")
    try:
        import implicit

        def _imp_als() -> None:
            m = implicit.als.AlternatingLeastSquares(factors=64, iterations=15, random_state=42)
            m.fit(csr, show_progress=False)

        t_imp = _bench(_imp_als, repeats=2)
        results.append(("ALS fit (64f, 15it, cg=5)", "implicit", t_als, t_imp))
        results.append(("ALS fit (64f, 15it, cg=3)", "implicit", t_als_cg3, t_imp))
        print(f"                              implicit: {t_imp*1e3:7.1f} ms  (cg=5: {t_imp/t_als:.2f}× | cg=3: {t_imp/t_als_cg3:.2f}×)")
    except ImportError:
        print("                              implicit: not installed")

    t_bpr = _bench(lambda: rusket.BPR(factors=64, iterations=20, seed=42).fit(csr), repeats=2)
    print(f"BPR (4k×2k, 64f, 20it)        rusket: {t_bpr*1e3:7.1f} ms")
    try:
        import implicit

        def _imp_bpr() -> None:
            m = implicit.bpr.BayesianPersonalizedRanking(factors=64, iterations=20, random_state=42)
            m.fit(csr, show_progress=False)

        t_imp_b = _bench(_imp_bpr, repeats=2)
        results.append(("BPR fit (64f, 20it)", "implicit", t_bpr, t_imp_b))
        print(f"                              implicit: {t_imp_b*1e3:7.1f} ms  ({t_imp_b/t_bpr:.2f}×)")
    except ImportError:
        pass

    t_knn = _bench(lambda: rusket.ItemKNN(k=50, method="cosine").fit(csr), repeats=2)
    print(f"ItemKNN (4k×2k, k=50, cos)    rusket: {t_knn*1e3:7.1f} ms")
    try:
        import implicit

        def _imp_knn() -> None:
            m = implicit.nearest_neighbours.CosineRecommender(K=50)
            m.fit(csr, show_progress=False)

        t_imp_k = _bench(_imp_knn, repeats=2)
        results.append(("ItemKNN (k=50, cosine)", "implicit", t_knn, t_imp_k))
        print(f"                              implicit: {t_imp_k*1e3:7.1f} ms  ({t_imp_k/t_knn:.2f}×)")
    except ImportError:
        pass

    # 2. EASE^R closed-form (1,500 users x 1,000 items)
    e_rows = rng.integers(0, 1_500, size=30_000, dtype=np.int32)
    e_cols = rng.integers(0, 1_000, size=30_000, dtype=np.int32)
    e_csr = sp.csr_matrix((np.ones(30_000, dtype=np.float32), (e_rows, e_cols)), shape=(1_500, 1_000))
    e_csr.sum_duplicates()
    t_ease_r = _bench(lambda: rusket.EASE(regularization=500.0).fit(e_csr), repeats=2)

    def _np_ease() -> np.ndarray:
        x = e_csr.toarray().astype(np.float64)
        g = x.T @ x
        g[np.diag_indices_from(g)] += 500.0
        p = np.linalg.inv(g)
        b = -p / np.diag(p)[None, :]
        np.fill_diagonal(b, 0.0)
        return b.astype(np.float32)

    t_ease_np = _bench(_np_ease, repeats=2)
    results.append(("EASE fit (1.5k×1k)", "numpy/LAPACK", t_ease_r, t_ease_np))
    print(
        f"EASE (1.5k×1k)                rusket: {t_ease_r*1e3:7.1f} ms | "
        f"numpy: {t_ease_np*1e3:7.1f} ms  ({t_ease_np/t_ease_r:.2f}×)"
    )

    # 3. FP-Growth (20,000 baskets x 100 items)
    baskets_bool = rng.random((20_000, 100)) < 0.06
    df_b = pd.DataFrame(baskets_bool, columns=[f"sku_{i}" for i in range(100)])
    t_fp_r = _bench(lambda: rusket.fpgrowth(df_b, min_support=0.01, use_colnames=True), repeats=3)
    try:
        from mlxtend.frequent_patterns import fpgrowth as mlx_fpgrowth

        t_fp_m = _bench(lambda: mlx_fpgrowth(df_b, min_support=0.01, use_colnames=True), repeats=2)
        results.append(("FP-Growth (20k×100)", "mlxtend", t_fp_r, t_fp_m))
        print(
            f"FP-Growth (20k×100)           rusket: {t_fp_r*1e3:7.1f} ms | "
            f"mlxtend: {t_fp_m*1e3:7.1f} ms  ({t_fp_m/t_fp_r:.1f}×)"
        )
    except ImportError:
        print(f"FP-Growth (20k×100)           rusket: {t_fp_r*1e3:7.1f} ms")

    # 4. PCA (10,000 x 128 -> 16)
    X_pca = rng.normal(size=(10_000, 128)).astype(np.float32)
    t_pca_r = _bench(lambda: rusket.PCA(n_components=16).fit(X_pca), repeats=3)
    try:
        from sklearn.decomposition import PCA as SkPCA

        t_pca_sk = _bench(lambda: SkPCA(n_components=16, random_state=42).fit(X_pca), repeats=3)
        results.append(("PCA (10k×128→16)", "scikit-learn", t_pca_r, t_pca_sk))
        print(
            f"PCA (10k×128→16)              rusket: {t_pca_r*1e3:7.1f} ms | "
            f"sklearn: {t_pca_sk*1e3:7.1f} ms  ({t_pca_sk/t_pca_r:.2f}×)"
        )
    except ImportError:
        print(f"PCA (10k×128→16)              rusket: {t_pca_r*1e3:7.1f} ms")

    # 5. Exported ONNX inference latency (batch=64 users on ALS 4k×2k)
    als_m = rusket.ALS(factors=64, iterations=10, seed=42).fit(csr)
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "als.onnx"
        als_m.export_onnx(onnx_path)
        try:
            sess = rusket.OnnxSession(onnx_path)
            u_batch = np.arange(64, dtype=np.int64)
            t_ort = _bench(lambda: sess.score_users(u_batch), repeats=10)
            t_native = _bench(
                lambda: [als_m.recommend_items(int(u), n=10, exclude_seen=False) for u in u_batch], repeats=10
            )
            print(
                f"Inference (64 users)          native: {t_native*1e3:7.2f} ms | "
                f"ONNX Runtime: {t_ort*1e3:7.2f} ms"
            )
        except ImportError:
            print("ONNX Runtime not installed — skipping ORT latency")

    print("\n=== Summary ===")
    for task, opp, tr, to in results:
        print(f"| {task} | {opp} | {tr*1e3:.1f} ms | {to*1e3:.1f} ms | **{to/tr:.1f}×** |")


if __name__ == "__main__":
    main()
