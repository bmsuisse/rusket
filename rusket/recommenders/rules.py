from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id, read_fit_csr


def _resolve_rule_id(val: Any, item_map: dict[Any, int] | None, n_items: int) -> int | None:
    if item_map is not None:
        mapped = item_map.get(val)
        return mapped if mapped is not None and 0 <= mapped < n_items else None
    if val is None or (isinstance(val, int) and (val < 0 or val >= n_items)):
        return None
    return int(val)


class RuleBasedRecommender(ImplicitRecommender):
    """A recommender that injects explicit business rules or curated lists.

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
        self._n_users: int = 0
        self._n_items: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        raw = getattr(self, "rules_input", None)
        return f"RuleBasedRecommender(rules_count={len(raw) if raw is not None else 0})"

    def fit(self, interactions: Any = None) -> RuleBasedRecommender:
        """Builds the item-to-item recommendation matrix based on the provided explicit rules.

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
        import numpy as np
        import scipy.sparse as sp

        from .._internal._dependencies import import_optional_dependency

        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        if not sp.isspmatrix_csr(interactions):
            interactions = interactions.tocsr() if hasattr(interactions, "tocsr") else sp.csr_matrix(interactions)

        n_users, n_items = interactions.shape
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = interactions.indptr.astype(np.int64)
        self._fit_indices = interactions.indices.astype(np.int32)
        self._fit_data = interactions.data.astype(np.float32)

        labels = getattr(self, "_item_labels", None)
        item_map = {lbl: idx for idx, lbl in enumerate(labels)} if labels is not None else None

        src_ids: list[int] = []
        dst_ids: list[int] = []
        weights: list[float] = []
        pd = import_optional_dependency("pandas")

        if isinstance(self.rules_input, dict):
            for ant, cons_list in self.rules_input.items():
                s_id = _resolve_rule_id(ant, item_map, n_items)
                if s_id is None:
                    continue
                for cons in cons_list:
                    d_id = _resolve_rule_id(cons, item_map, n_items)
                    if d_id is not None:
                        src_ids.append(s_id)
                        dst_ids.append(d_id)
                        weights.append(self.default_score)
        elif isinstance(self.rules_input, pd.DataFrame):
            has_score = self.score_col is not None and self.score_col in self.rules_input.columns
            ants = self.rules_input[self.antecedent_col].tolist()
            conss = self.rules_input[self.consequent_col].tolist()
            vals = self.rules_input[self.score_col].tolist() if has_score else [self.default_score] * len(ants)
            for ant, cons, sc in zip(ants, conss, vals, strict=False):
                s_id = _resolve_rule_id(ant, item_map, n_items)
                d_id = _resolve_rule_id(cons, item_map, n_items)
                if s_id is not None and d_id is not None:
                    src_ids.append(s_id)
                    dst_ids.append(d_id)
                    weights.append(float(sc))
        else:
            raise TypeError("rules must be a dict or a pandas DataFrame.")

        if src_ids:
            w_mat = sp.csr_matrix((weights, (src_ids, dst_ids)), shape=(n_items, n_items))
            w_mat.eliminate_zeros()
        else:
            w_mat = sp.csr_matrix((n_items, n_items))

        self.w_indptr = w_mat.indptr.astype(np.int64)
        self.w_indices = w_mat.indices.astype(np.int32)
        self.w_data = w_mat.data.astype(np.float32)
        self.fitted = True
        return self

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
        import numpy as np

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        f_ip, f_ix, f_dt = read_fit_csr(self)
        ids, scores = _rust.itemknn_recommend_items(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            f_ip,
            f_ix,
            f_dt,
            uid,
            limit,
            f_ip if exclude_seen else None,
            f_ix if exclude_seen else None,
            self._n_items,
            mask,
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

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        f_ip, f_ix, f_dt = read_fit_csr(self)
        scores = _rust.itemknn_score_candidates(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            f_ip,
            f_ix,
            f_dt,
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

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        ids_in, ws_in = self._canonicalize_item_weights(items, weights)
        if limit == 0 or ids_in.size == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        row_ip = np.array([0, ids_in.size], dtype=np.int64)
        ids, scores = _rust.itemknn_recommend_items(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            row_ip,
            ids_in,
            ws_in,
            0,
            limit,
            row_ip if exclude_seen else None,
            ids_in if exclude_seen else None,
            self._n_items,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)
