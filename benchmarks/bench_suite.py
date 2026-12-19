#!/usr/bin/env python3
"""Unified benchmark suite for rusket.

Measures:
  1. Cold ``import rusket`` latency (5 fresh subprocesses, median ms, lazy-import check).
  2. Arrow PyCapsule CSR ingest (``from_transactions_csr`` on PyArrow, Polars, Pandas).
  3. Mining throughput (``fpgrowth``, ``eclat``, ``fin``, ``negfin``, ``lcm``, ``association_rules``).
  4. Classic + SOTA recommender fit & batch recommend
     (ALS, eALS, BPR, EASE, RP3Beta, ELSA, SANSA, GFCF, ItemKNN, SVD, NMF).
  5. PCA vs scikit-learn (if installed) on (10k, 50), (100k, 100), (500k, 200).
  6. ANN build/query QPS + recall@10 on 2000 x 64 for L2, Cosine, InnerProduct.

Usage:
    python benchmarks/bench_suite.py
    python benchmarks/bench_suite.py --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp


def _detect_rustc_version() -> str:
    try:
        out = subprocess.check_output(["rustc", "--version"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unavailable"


def collect_system_info() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "rustc": _detect_rustc_version(),
        "numpy": np.__version__,
    }


def print_header(info: dict[str, Any]) -> None:
    print("=" * 72)
    print("rusket unified benchmark suite")
    print("=" * 72)
    for k, v in info.items():
        print(f"  {k:<18}: {v}")
    print("=" * 72)


def bench_cold_import(runs: int = 5) -> dict[str, Any]:
    print("\n[1/6] Cold `import rusket` latency")
    heavy = ("numpy", "pandas", "polars", "pyarrow", "scipy", "sklearn", "torch", "cupy")
    probe = (
        "import json, sys, time; "
        "t0 = time.perf_counter(); "
        "import rusket; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
        "print(json.dumps({'ms': dt, 'heavy_loaded': loaded}))"
    )
    times: list[float] = []
    heavy_loaded: set[str] = set()
    for _ in range(runs):
        out = subprocess.check_output([sys.executable, "-c", probe], text=True)
        row = json.loads(out.strip().splitlines()[-1])
        times.append(float(row["ms"]))
        heavy_loaded.update(row["heavy_loaded"])
    median_ms = statistics.median(times)
    print(f"  median: {median_ms:.2f} ms (runs={[round(t, 2) for t in times]})")
    print(f"  heavy eager imports: {sorted(heavy_loaded) if heavy_loaded else 'none (OK)'}")
    return {
        "runs_ms": [round(t, 3) for t in times],
        "median_ms": round(median_ms, 3),
        "heavy_eager_imports": sorted(heavy_loaded),
    }


def bench_csr_ingest(n_rows: int = 100_000, n_txns: int = 10_000, n_items: int = 500) -> dict[str, Any]:
    print(f"\n[2/6] CSR ingest via `from_transactions_csr` ({n_rows:,} rows)")
    import rusket

    rng = np.random.default_rng(42)
    txns = rng.integers(0, n_txns, size=n_rows, dtype=np.int64)
    items = rng.integers(0, n_items, size=n_rows, dtype=np.int64)
    results: dict[str, Any] = {}

    # PyArrow
    try:
        import pyarrow as pa

        table = pa.table({"txn": pa.array(txns), "item": pa.array(items)})
        t0 = time.perf_counter()
        csr, cols = rusket.from_transactions_csr(table, "txn", "item")
        ms = (time.perf_counter() - t0) * 1000.0
        results["pyarrow"] = {"ms": round(ms, 2), "shape": list(csr.shape), "n_cols": len(cols)}
        print(f"  pyarrow : {ms:7.2f} ms  shape={csr.shape}")
    except ImportError:
        results["pyarrow"] = {"skipped": "pyarrow not installed"}
        print("  pyarrow : skipped (not installed)")

    # Polars
    try:
        import polars as pl

        df = pl.DataFrame({"txn": txns, "item": items})
        t0 = time.perf_counter()
        csr, cols = rusket.from_transactions_csr(df, "txn", "item")
        ms = (time.perf_counter() - t0) * 1000.0
        results["polars"] = {"ms": round(ms, 2), "shape": list(csr.shape), "n_cols": len(cols)}
        print(f"  polars  : {ms:7.2f} ms  shape={csr.shape}")
    except ImportError:
        results["polars"] = {"skipped": "polars not installed"}
        print("  polars  : skipped (not installed)")

    # Pandas
    try:
        import pandas as pd

        df = pd.DataFrame({"txn": txns, "item": items})
        t0 = time.perf_counter()
        csr, cols = rusket.from_transactions_csr(df, "txn", "item")
        ms = (time.perf_counter() - t0) * 1000.0
        results["pandas"] = {"ms": round(ms, 2), "shape": list(csr.shape), "n_cols": len(cols)}
        print(f"  pandas  : {ms:7.2f} ms  shape={csr.shape}")
    except ImportError:
        results["pandas"] = {"skipped": "pandas not installed"}
        print("  pandas  : skipped (not installed)")

    return results


def _make_mining_csr(n_txns: int = 10_000, n_items: int = 150, avg_len: int = 10) -> sp.csr_matrix:
    rng = np.random.default_rng(7)
    rows: list[int] = []
    cols: list[int] = []
    head = max(1, n_items // 5)
    for t in range(n_txns):
        length = int(rng.integers(max(1, avg_len // 2), avg_len + max(1, avg_len // 2)))
        is_head = rng.random(length) < 0.65
        items = np.where(
            is_head,
            rng.integers(0, head, size=length),
            rng.integers(0, n_items, size=length),
        )
        uniq = np.unique(items)
        rows.extend([t] * len(uniq))
        cols.extend(uniq.tolist())
    data = np.ones(len(rows), dtype=np.uint8)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_txns, n_items))


def bench_mining() -> dict[str, Any]:
    print("\n[3/6] Mining throughput (10,000 txns x 150 items, min_support=0.05, max_len=4)")
    import rusket

    csr = _make_mining_csr()
    min_support = 0.05
    max_len = 4
    results: dict[str, Any] = {}

    miners: list[tuple[str, Any]] = [
        ("fpgrowth", lambda: rusket.fpgrowth(csr, min_support=min_support, max_len=max_len, use_colnames=False)),
        ("eclat", lambda: rusket.eclat(csr, min_support=min_support, max_len=max_len, use_colnames=False)),
        ("fin", lambda: rusket.FIN(csr, min_support=min_support, max_len=max_len, use_colnames=False).mine()),
        ("negfin", lambda: rusket.NegFIN(csr, min_support=min_support, max_len=max_len, use_colnames=False).mine()),
        ("lcm", lambda: rusket.LCM(csr, min_support=min_support, max_len=max_len, use_colnames=False).mine()),
    ]

    freq_df = None
    for name, fn in miners:
        t0 = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - t0) * 1000.0
        n_sets = len(out)
        if name == "fpgrowth":
            freq_df = out
        results[name] = {"ms": round(ms, 2), "n_itemsets": n_sets}
        print(f"  {name:<18}: {ms:7.2f} ms  ({n_sets} itemsets)")

    if freq_df is not None and len(freq_df) > 0:
        t0 = time.perf_counter()
        rules = rusket.association_rules(freq_df, metric="confidence", min_threshold=0.5)
        ms = (time.perf_counter() - t0) * 1000.0
        results["association_rules"] = {"ms": round(ms, 2), "n_rules": len(rules)}
        print(f"  {'association_rules':<18}: {ms:7.2f} ms  ({len(rules)} rules)")

    return results


def _make_interaction_csr(n_users: int = 800, n_items: int = 500, nnz_per_user: int = 18) -> sp.csr_matrix:
    rng = np.random.default_rng(42)
    n_clusters = 8
    ipc = max(1, n_items // n_clusters)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for u in range(n_users):
        base = (u % n_clusters) * ipc
        mask = rng.random(nnz_per_user) < 0.75
        picked = np.where(
            mask,
            base + rng.integers(0, ipc, size=nnz_per_user),
            rng.integers(0, n_items, size=nnz_per_user),
        )
        picked = np.unique(np.clip(picked, 0, n_items - 1))
        rows.extend([u] * len(picked))
        cols.extend(picked.tolist())
        vals.extend(rng.uniform(1.0, 5.0, size=len(picked)).astype(np.float32).tolist())
    return sp.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n_users, n_items))


def bench_recommenders() -> dict[str, Any]:
    print("\n[4/6] Classic + SOTA recommenders (800 users x 500 items)")
    import rusket

    csr = _make_interaction_csr()
    users = list(range(min(200, csr.shape[0])))
    results: dict[str, Any] = {}

    specs: list[tuple[str, Any]] = [
        ("ALS", rusket.ALS(factors=32, iterations=10, seed=42)),
        ("eALS", rusket.eALS(factors=32, iterations=5, seed=42)),
        ("BPR", rusket.BPR(factors=32, iterations=20, seed=42)),
        ("EASE", rusket.EASE(regularization=100.0)),
        ("RP3Beta", rusket.RP3Beta(alpha=0.85, beta=0.4, top_k=100)),
        ("ELSA", rusket.ELSA(factors=32, iterations=5, batch_size=256, seed=42)),
        ("SANSA", rusket.SANSA(l2=100.0, density=0.1, target_nnz_per_row=64, refinement_steps=2)),
        ("GFCF", rusket.GFCF(factors=32, alpha=0.5, n_iter=2, seed=42)),
        ("ItemKNN", rusket.ItemKNN(k=50)),
        ("SVD", rusket.SVD(factors=32, iterations=15, seed=42)),
        ("NMF", rusket.NMF(factors=32, iterations=20, seed=42)),
    ]

    for name, model in specs:
        t0 = time.perf_counter()
        model.fit(csr)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        rec_ms: float | None = None
        if hasattr(model, "recommend_items"):
            t1 = time.perf_counter()
            for u in users:
                model.recommend_items(u, n=10, exclude_seen=True)
            rec_ms = (time.perf_counter() - t1) * 1000.0

        rec_str = f"{rec_ms:7.2f} ms" if rec_ms is not None else "    n/a   "
        print(f"  {name:<10}: fit={fit_ms:7.2f} ms  rec@{len(users)}={rec_str}")
        results[name] = {
            "fit_ms": round(fit_ms, 2),
            "recommend_200_ms": round(rec_ms, 2) if rec_ms is not None else None,
        }

    return results


def bench_pca() -> dict[str, Any]:
    print("\n[5/6] PCA: rusket vs scikit-learn (n_components=16)")
    import rusket

    try:
        from sklearn.decomposition import PCA as SkPCA
    except ImportError:
        SkPCA = None

    rng = np.random.default_rng(123)
    shapes = [(10_000, 50), (100_000, 100), (500_000, 200)]
    results: dict[str, Any] = {}

    for n, d in shapes:
        key = f"{n}x{d}"
        X = rng.standard_normal((n, d), dtype=np.float32)

        t0 = time.perf_counter()
        r_pca = rusket.PCA(n_components=16)
        r_pca.fit_transform(X)
        rusket_ms = (time.perf_counter() - t0) * 1000.0

        entry: dict[str, Any] = {"rusket_ms": round(rusket_ms, 2)}
        if SkPCA is not None:
            t1 = time.perf_counter()
            s_pca = SkPCA(n_components=16, svd_solver="randomized", random_state=42)
            s_pca.fit_transform(X)
            sk_ms = (time.perf_counter() - t1) * 1000.0
            speedup = sk_ms / rusket_ms if rusket_ms > 0 else float("inf")
            entry["sklearn_ms"] = round(sk_ms, 2)
            entry["speedup"] = round(speedup, 2)
            print(f"  {key:<12}: rusket={rusket_ms:8.2f} ms  sklearn={sk_ms:8.2f} ms  ({speedup:.2f}x)")
        else:
            print(f"  {key:<12}: rusket={rusket_ms:8.2f} ms  sklearn=skipped")
        results[key] = entry

    return results


def _exact_topk(data: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    if metric == "euclidean":
        d2 = (
            np.sum(queries * queries, axis=1, keepdims=True)
            + np.sum(data * data, axis=1, keepdims=True).T
            - 2.0 * (queries @ data.T)
        )
        return np.argsort(d2, axis=1)[:, :k]
    if metric == "cosine":
        qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
        dn = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
        sims = qn @ dn.T
        return np.argsort(-sims, axis=1)[:, :k]
    # inner_product
    dots = queries @ data.T
    return np.argsort(-dots, axis=1)[:, :k]


def bench_ann() -> dict[str, Any]:
    print("\n[6/6] ANN index build/query QPS + recall@10 (2,000 x 64)")
    import rusket

    rng = np.random.default_rng(321)
    n, d, n_q, k = 2_000, 64, 200, 10
    data = rng.standard_normal((n, d), dtype=np.float32)
    queries = data[:n_q].copy()
    results: dict[str, Any] = {}

    for metric in ("euclidean", "cosine", "inner_product"):
        t0 = time.perf_counter()
        idx = rusket.ApproximateNearestNeighbors(n_trees=12, leaf_size=16, seed=42, metric=metric)
        idx.fit(data)
        build_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        pred_ids, _ = idx.kneighbors(queries, n_neighbors=k, search_k=128)
        query_s = time.perf_counter() - t1
        qps = n_q / query_s if query_s > 0 else float("inf")

        gt = _exact_topk(data, queries, k, metric)
        hits = sum(len(set(pred_ids[i]).intersection(gt[i])) for i in range(n_q))
        recall = hits / (n_q * k)

        print(
            f"  {metric:<14}: build={build_ms:7.2f} ms  qps={qps:8.1f}  recall@10={recall:.4f}"
        )
        results[metric] = {
            "build_ms": round(build_ms, 2),
            "query_ms": round(query_s * 1000.0, 2),
            "qps": round(qps, 1),
            "recall_at_10": round(recall, 4),
        }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified rusket benchmark suite")
    parser.add_argument("--json", type=Path, default=None, help="Write JSON results to path")
    args = parser.parse_args()

    info = collect_system_info()
    print_header(info)

    report: dict[str, Any] = {
        "system": info,
        "cold_import": bench_cold_import(),
        "csr_ingest": bench_csr_ingest(),
        "mining": bench_mining(),
        "recommenders": bench_recommenders(),
        "pca": bench_pca(),
        "ann": bench_ann(),
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
