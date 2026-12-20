"""SOTA v3 showcase: CoVisitation, LightFM (WARP), PRQ-KMeans Semantic IDs, and FEASE/RDLAE.

Demonstrates:
1. Multi-event, time-decayed, popularity-debiased ``CoVisitation`` (Kaggle OTTO style)
2. Hybrid side-feature ``LightFM`` with WARP loss + cold-start unseen user recommendation
3. ``SemanticIDTokenizer`` (PRQ-KMeans) encoding dense item embeddings into unique Semantic IDs
4. ``EASE`` with **RDLAE** (``diag_max``) and **FEASE** (``content_prior`` + ``delta``)
"""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

import rusket


def main() -> None:
    print("=== 1. CoVisitation (multi-event, time-decayed, popularity-debiased) ===")
    sessions = [
        ["drill", "bits", "anchors", "gloves"],
        ["drill", "bits", "battery"],
        ["paint", "primer", "roller", "tape"],
        ["paint", "roller", "brush"],
    ]
    times = [
        [0.0, 20.0, 40.0, 600.0],
        [0.0, 15.0, 90.0],
        [0.0, 30.0, 60.0, 120.0],
        [0.0, 25.0, 45.0],
    ]
    events = [
        ["click", "cart", "buy", "click"],
        ["click", "cart", "buy"],
        ["click", "cart", "buy", "buy"],
        ["click", "cart", "buy"],
    ]
    cov = rusket.CoVisitation(
        time_decay="exponential",
        time_decay_tau=120.0,
        event_weights={("click", "buy"): 4.0, ("click", "cart"): 2.0},
        top_k_neighbors=10,
    ).fit(sessions, session_times=times, session_events=events)
    items, scores = cov.recommend_items(["drill"], n=3, exclude_seen=True)
    print(
        "Next items after ['drill']:",
        list(zip(items.tolist(), [round(float(s), 4) for s in scores], strict=True)),
    )

    print("\n=== 2. LightFM (WARP loss + cold-start user side features) ===")
    inter = sp.csr_matrix(
        (
            np.ones(12, dtype=np.float32),
            (
                [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
                [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5],
            ),
        ),
        shape=(4, 6),
    )
    # 2 user segments: DIY (feature 0) and Painting (feature 1)
    user_feats = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32))
    lfm = rusket.LightFM(factors=8, loss="warp", learning_rate=0.1, epochs=40, seed=42).fit(
        inter, user_features=user_feats
    )
    cold_ids, cold_scores = lfm.recommend_cold_user([0], n=3)
    print("Cold-start DIY user top-3:", cold_ids.tolist(), [round(float(s), 3) for s in cold_scores])

    print("\n=== 3. SemanticIDTokenizer (PRQ-KMeans, zero-collision Semantic IDs) ===")
    tok = rusket.SemanticIDTokenizer(n_levels=2, codebook_size=3, projected=True, deduplicate=True, seed=42).fit(
        lfm.item_factors
    )
    sids = tok.encode(lfm.item_factors)
    print("Item Semantic IDs (shape", sids.shape, "):")
    for idx, row in enumerate(sids.tolist()):
        print(f"  item {idx}: {tuple(row)}")

    print("\n=== 4. EASE extensions: RDLAE (diag_max) and FEASE (content_prior) ===")
    rdlae = rusket.EASE(regularization=1.0, diag_max=0.25).fit(inter)
    prior = np.zeros((6, 6), dtype=np.float32)
    prior[0, 3] = prior[3, 0] = 1.0
    fease = rusket.EASE(regularization=1.0, delta=5.0).fit(inter, content_prior=prior)
    print("RDLAE diag (capped <= 0.25):", np.round(np.diag(rdlae.item_weights), 3).tolist())
    print("FEASE cross-cluster boost B[0,3]:", round(float(fease.item_weights[0, 3]), 4))


if __name__ == "__main__":
    main()
