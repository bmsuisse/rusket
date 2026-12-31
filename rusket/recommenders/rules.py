from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from .. import _rusket as _rust
from ..model import ImplicitRecommender


class RuleBasedRecommender(ImplicitRecommender):
    """
    A recommender that injects explicit business rules or curated lists.

    Rules can be defined as a mapping from item to a list of associated items,
    or as a pandas DataFrame containing antecedent, consequent, and optionally score.

    This class integrates perfectly with ``HybridRecommender``, allowing you to
    blend business logic with algorithmic models like ALS or BPR.
    """

    def __init__(
        self,
        rules: dict[Any, list[Any]] | pd.DataFrame,
        antecedent_col: str = "antecedent",
        consequent_col: str = "consequent",
        score_col: str | None = "score",
        default_score: float = 1.0,
        verbose: int = 0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.rules_input = rules
        self.antecedent_col = antecedent_col
        self.consequent_col = consequent_col
        self.score_col = score_col
        self.default_score = default_score
        self.verbose = verbose

        self.w_indptr: np.ndarray | None = None
        self.w_indices: np.ndarray | None = None
        self.w_data: np.ndarray | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        rules_input = getattr(self, "rules_input", None)
        count = len(rules_input) if rules_input is not None else 0
        return f"RuleBasedRecommender(rules_count={count})"

    def fit(self, interactions: Any = None) -> RuleBasedRecommender:
        """
        Builds the item-to-item recommendation matrix based on the provided explicit rules.

        Parameters
        ----------
        interactions : scipy.sparse.csr_matrix, optional
            A sparse matrix of shape (n_users, n_items). If None, uses the
            matrix prepared by ``from_transactions()``.

        Returns
        -------
        RuleBasedRecommender
            The fitted model.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        import scipy.sparse as sp

        if not sp.isspmatrix_csr(interactions):
            interactions = sp.csr_matrix(interactions) if not hasattr(interactions, "tocsr") else interactions.tocsr()

        n_users, n_items = interactions.shape
        self._n_users = n_users
        self._n_items = n_items

        # Store fit interactions to omit seen items in recommend_items.
        # Cast ONCE here (not per-call in recommend_items) to the exact dtypes Rust
        # wants, so PyReadonlyArray1 is zero-copy on every recommend_items() call.
        import numpy as np

        self._fit_indptr = interactions.indptr.astype(np.int64)
        self._fit_indices = interactions.indices.astype(np.int32)
        self._fit_data = interactions.data.astype(np.float32)

        # We must map the external item labels to the internal integer IDs (0 to n_items-1)
        item_labels = getattr(self, "_item_labels", None)
        if item_labels is None:
            # If no labels, assume rules use internal integer IDs directly
            item_map: dict[Any, int] | None = None
        else:
            item_map = {label: idx for idx, label in enumerate(item_labels)}

        # Extract rules into (source_id, target_id, score)
        sources: list[int] = []
        targets: list[int] = []
        scores: list[float] = []

        from rusket._internal._dependencies import import_optional_dependency

        _pd = import_optional_dependency("pandas")

        if isinstance(self.rules_input, dict):
            # Format: {item_A: [item_B, item_C], ...}
            for src, tgt_list in self.rules_input.items():
                src_id = (
                    item_map[src] if item_map is not None and src in item_map else (src if item_map is None else None)
                )
                if src_id is None or (isinstance(src_id, int) and (src_id < 0 or src_id >= n_items)):
                    continue

                for tgt in tgt_list:
                    tgt_id = (
                        item_map[tgt]
                        if item_map is not None and tgt in item_map
                        else (tgt if item_map is None else None)
                    )
                    if tgt_id is None or (isinstance(tgt_id, int) and (tgt_id < 0 or tgt_id >= n_items)):
                        continue

                    sources.append(int(src_id))
                    targets.append(int(tgt_id))
                    scores.append(self.default_score)

        elif isinstance(self.rules_input, _pd.DataFrame):
            # Format: DataFrame with antecedent, consequent, and optional score
            for row in self.rules_input.itertuples(index=False):
                row_dict = row._asdict()  # type: ignore[attr-defined]
                src = row_dict[self.antecedent_col]
                tgt = row_dict[self.consequent_col]
                score = (
                    row_dict[self.score_col]
                    if self.score_col is not None and self.score_col in row_dict
                    else self.default_score
                )

                src_id = (
                    item_map[src] if item_map is not None and src in item_map else (src if item_map is None else None)
                )
                if src_id is None or (isinstance(src_id, int) and (src_id < 0 or src_id >= n_items)):
                    continue

                tgt_id = (
                    item_map[tgt] if item_map is not None and tgt in item_map else (tgt if item_map is None else None)
                )
                if tgt_id is None or (isinstance(tgt_id, int) and (tgt_id < 0 or tgt_id >= n_items)):
                    continue

                sources.append(int(src_id))
                targets.append(int(tgt_id))
                scores.append(float(score))
        else:
            raise TypeError("rules must be a dict or a pandas DataFrame.")

        # If duplicate rules exist, we sum their scores or take max? We'll construct a CSR matrix which sums duplicates.
        import numpy as np

        if len(sources) > 0:
            W = sp.csr_matrix((scores, (sources, targets)), shape=(n_items, n_items))
            W.eliminate_zeros()
        else:
            # Empty rules matrix
            W = sp.csr_matrix((n_items, n_items))

        # We don't prune to top-K here because rules are usually explicit and sparse enough.
        # But we could optionally. For now, just store W.
        self.w_indptr = W.indptr.astype(np.int64)
        self.w_indices = W.indices.astype(np.int32)
        self.w_data = W.data.astype(np.float32)

        self.fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

    def _fit_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import numpy as np

        fit_indptr = getattr(self, "_fit_indptr", None)
        fit_indices = getattr(self, "_fit_indices", None)
        if fit_indptr is None:
            fit_indptr = np.zeros(self._n_users + 1, dtype=np.int64)
        if fit_indices is None:
            fit_indices = np.array([], dtype=np.int32)
        fit_data = getattr(self, "_fit_data", None)
        if fit_data is None:
            fit_data = np.ones_like(fit_indices, dtype=np.float32)
        return fit_indptr, fit_indices, fit_data

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user based on explicit rules.

        Parameters
        ----------
        user_id : int
            The user ID to generate recommendations for.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score with ascending
            item-ID tie breaking (strictly positive scores only).
        """
        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None

        import numpy as np

        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        fit_indptr, fit_indices, user_data = self._fit_csr_arrays()
        exc_indptr = fit_indptr if exclude_seen else None
        exc_indices = fit_indices if exclude_seen else None

        ids, scores = _rust.itemknn_recommend_items(  # type: ignore[call-arg]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_indptr,
            fit_indices,
            user_data,
            user_id,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
            active_mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Score an explicit list of candidate item IDs under the rule matrix.

        Parameters
        ----------
        user_id : int
            Zero-based user index.
        candidate_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.

        Returns
        -------
        np.ndarray of float32
            Predicted scores aligned 1:1 with ``candidate_ids``.
        """
        import numpy as np

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= self._n_users:
            raise ValueError(f"user_id {uid} is out of bounds for model with {self._n_users} users.")
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        fit_indptr, fit_indices, user_data = self._fit_csr_arrays()
        scores = _rust.itemknn_score_candidates(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_indptr,
            fit_indices,
            user_data,
            uid,
            cids,
            self._n_items,
        )
        return np.asarray(scores, dtype=np.float32)

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items from an ad-hoc item basket under the rule graph.

        Parameters
        ----------
        items : Sequence[int] or np.ndarray
            Internal item indices representing the seed basket or history.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude seed ``items`` from results.
        weights : Sequence[float] or np.ndarray, optional
            Optional finite per-item weights aligned with ``items``.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted by descending score with
            ascending item-ID tie breaking (strictly positive scores only).
        """
        import numpy as np

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        item_ids, item_weights = self._canonicalize_item_weights(items, weights)
        if n == 0 or item_ids.size == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
        row_indptr = np.array([0, item_ids.size], dtype=np.int64)
        exc_indptr = row_indptr if exclude_seen else None
        exc_indices = item_ids if exclude_seen else None
        ids, scores = _rust.itemknn_recommend_items(  # type: ignore[call-arg]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            row_indptr,
            item_ids,
            item_weights,
            0,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
            active_mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)
