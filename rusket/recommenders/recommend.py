"""High-level Business Recommender Workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def _minmax_scale(arr: Any) -> Any:
    import numpy as np

    span = np.ptp(arr)
    return (arr - arr.min()) / span if span > 0 else arr


class Recommender:
    """Hybrid recommender combining ALS collaborative filtering, semantic similarities, and association rules."""

    def __init__(
        self,
        model: Any | None = None,
        rules_df: pd.DataFrame | None = None,
        item_embeddings: np.ndarray | None = None,
    ):
        self.model = model
        self.rules_df = rules_df
        self.item_embeddings = item_embeddings

        factors = getattr(self.model, "item_factors", None)
        if self.item_embeddings is not None and factors is not None:
            if self.item_embeddings.shape[0] != factors.shape[0]:
                raise ValueError(
                    f"Dimension mismatch: model has {factors.shape[0]} items, "
                    f"but embeddings matrix has {self.item_embeddings.shape[0]} items."
                )

    def recommend_for_user(
        self,
        user_id: int | Any,
        n: int = 5,
        alpha: float = 0.5,
        target_item_for_semantic: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-N recommendations for a user via Hybrid ALS + Semantic.

        Parameters
        ----------
        user_id : int
            The user ID to generate recommendations for.
        n : int, default=5
            Number of items to return.
        alpha : float, default=0.5
            Weight blending CF vs Semantic.
            ``alpha=1.0`` is pure CF. ``alpha=0.0`` is pure semantic.
        target_item_for_semantic : int | None, default=None
            If provided, semantic similarity is computed against this item.
            If None, and alpha < 1.0, it computes semantic similarity against
            the user's most recently interacted item (if history is available)
            or falls back to pure CF.
        """
        import numpy as np

        from .._internal._validation import top_n_finite

        if self.model is None:
            raise ValueError("Model is not provided to the Recommender.")

        cf_res = self.model.recommend_items(user_id=user_id, n=n, exclude_seen=True)
        if self.item_embeddings is None or alpha == 1.0:
            return cf_res
        if not hasattr(self.model, "user_factors") or not hasattr(self.model, "item_factors"):
            return cf_res

        ext_mode = bool(getattr(self.model, "_external_id_recommend", False))
        u_map = getattr(self.model, "_user_map", None)
        if ext_mode and isinstance(u_map, dict):
            if user_id in u_map:
                uid = int(u_map[user_id])
            elif str(user_id) in u_map:
                uid = int(u_map[str(user_id)])
            else:
                return cf_res
        else:
            uid = int(user_id)
        if uid < 0 or uid >= len(self.model.user_factors):
            return cf_res

        fit_ip = getattr(self.model, "_fit_indptr", None)
        fit_ix = getattr(self.model, "_fit_indices", None)
        seen: Any = None
        if fit_ip is not None and fit_ix is not None:
            try:
                lo, hi = int(fit_ip[uid]), int(fit_ip[uid + 1])
                seen = fit_ix[lo:hi]
            except (AttributeError, IndexError):
                seen = None

        anchor = target_item_for_semantic
        if anchor is None and seen is not None and len(seen) > 0:
            anchor = int(seen[-1])
        if anchor is None:
            return cf_res

        cf_scores = np.dot(self.model.item_factors, self.model.user_factors[uid])
        anchor_vec = self.item_embeddings[anchor]
        denom = np.linalg.norm(self.item_embeddings, axis=1) * np.linalg.norm(anchor_vec)
        denom[denom == 0] = 1e-9
        sem_scores = np.dot(self.item_embeddings, anchor_vec) / denom

        blended = (alpha * _minmax_scale(cf_scores)) + ((1.0 - alpha) * _minmax_scale(sem_scores))
        if seen is not None and len(seen) > 0:
            blended[seen] = -np.inf

        ids, scores = top_n_finite(blended, n, index_dtype=np.intp)
        if ext_mode:
            labels = getattr(self.model, "_item_labels", None)
            if labels is not None and len(ids) > 0:
                ids = np.array([labels[int(i)] for i in ids])
        return ids, scores

    def predict_next_chunk(self, user_history_df: pd.DataFrame, user_col: str = "user_id", k: int = 5) -> pd.DataFrame:
        """Batch-rank the next best products for every user in *user_history_df*."""
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
        rows = [
            {user_col: u, "recommended_items": self.recommend_for_user(int(u), n=k)[0].tolist()}
            for u in user_history_df[user_col].unique()
        ]
        return pd.DataFrame(rows)

    def recommend_for_cart(self, cart_items: list[int], n: int = 5) -> list[int]:
        """Suggest items to add to an active cart using association rules."""
        if self.rules_df is None:
            raise ValueError("Association rules are not provided to the Recommender.")
        if self.rules_df.empty:
            return []

        cart = set(cart_items)
        matched = self.rules_df[self.rules_df["antecedents"].apply(lambda ant: set(ant).issubset(cart))].sort_values(
            by=["lift", "confidence"], ascending=False
        )
        if matched.empty:
            return []

        picked: list[int] = []
        picked_set: set[Any] = set()
        for cons in matched["consequents"]:
            for item in cons:
                if item not in cart and item not in picked_set:
                    picked.append(item)
                    picked_set.add(item)
                    if len(picked) >= n:
                        return picked
        return picked


NextBestAction = Recommender


def score_potential(
    user_history: list[list[int]],
    model: Any,
    target_categories: list[int] | None = None,
) -> np.ndarray:
    """Cross-selling potential scores — shape ``(n_users, n_items)`` or ``(n_users, len(target_categories))``.

    Items the user has already interacted with are masked to ``-inf``.
    """
    import numpy as np

    if not hasattr(model, "user_factors") or not hasattr(model, "item_factors"):
        raise ValueError("Model must expose `user_factors` and `item_factors` for score_potential.")

    u_mat = model.user_factors
    i_mat = model.item_factors[target_categories] if target_categories is not None else model.item_factors
    scores = np.dot(u_mat, i_mat.T)

    cat_pos = {cat: idx for idx, cat in enumerate(target_categories)} if target_categories is not None else None
    n_users, n_cols = scores.shape
    for uid, hist in enumerate(user_history):
        if uid >= n_users:
            break
        for item in hist:
            if cat_pos is not None:
                col = cat_pos.get(item)
                if col is not None:
                    scores[uid, col] = -np.inf
            elif 0 <= item < n_cols:
                scores[uid, item] = -np.inf
    return scores
