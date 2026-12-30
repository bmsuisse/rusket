"""
Example 13: High-Performance Element-wise ALS (eALS) Benchmarking

Shows how to enable the highly-optimized eALS coordinate descent solver
to achieve up to 4x latency speedups on large factorization spaces (K >= 128)
compared to traditional exact Cholesky solvers.
"""

import time

import numpy as np
import pandas as pd

from rusket import ALS


def main() -> None:
    print(f"{'=' * 60}")
    print("rusket — Element-wise ALS (eALS) Speedup Demonstration")
    print(f"{'=' * 60}\n")

    n_users, n_items = 10_000, 5_000
    nnz = 250_000
    print("Generating synthetic interaction dataset...")
    print(f"Users: {n_users:,} | Items: {n_items:,} | Interactions: {nnz:,}\n")

    rng = np.random.default_rng(42)
    users = rng.integers(0, n_users, size=nnz)
    items = rng.integers(0, n_items, size=nnz)
    scores = np.ones(nnz)

    interactions = pd.DataFrame({"user": users, "item": items, "score": scores})

    for factors in [64, 128, 256]:
        print(f"─── Testing K={factors} Latent Factors ───")

        m_chol = ALS.from_transactions(
            interactions,
            user_col="user",
            item_col="item",
            factors=factors,
            iterations=10,
            use_cholesky=True,
            use_eals=False,
            verbose=0,
        )

        t0 = time.perf_counter()
        m_chol.fit()
        t_chol = time.perf_counter() - t0

        m_eals = ALS.from_transactions(
            interactions,
            user_col="user",
            item_col="item",
            factors=factors,
            iterations=10,
            use_cholesky=False,
            use_eals=True,
            eals_iters=1,
            verbose=0,
        )

        t0 = time.perf_counter()
        m_eals.fit()
        t_eals = time.perf_counter() - t0

        speedup = t_chol / t_eals
        print(f"  Cholesky (Standard):  {t_chol:.2f} s")
        print(f"  eALS (Optimized):     {t_eals:.2f} s")
        print(f"  Speedup:              {speedup:.1f}x faster\n")

    print(f"{'=' * 60}")
    print("Conclusion:")
    print("As matrix dimensions grow (K=128+), standard solvers bottleneck heavily.")
    print("The eALS algorithm resolves this by scaling linearly bounded by density.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
