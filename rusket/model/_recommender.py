"""Base classes for recommender models (implicit and sequential)."""

from __future__ import annotations

import warnings
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from typing_extensions import Self

from .._internal._embedding_mixin import EmbeddingMixin
from .._internal._type_utils import to_python_scalar, try_import_polars
from ._base import BaseModel, _reject_unknown_kwargs


def _check_int(value: Any, name: str, np: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return int(value)


def _infer_arrow_columns(obj: Any, user_col: str | None, item_col: str | None) -> tuple[str, str]:
    if user_col is not None and item_col is not None:
        return user_col, item_col
    if hasattr(obj, "column_names"):
        cols = list(obj.column_names)
    elif hasattr(obj, "columns"):
        cols = list(obj.columns)
    elif hasattr(obj, "schema") and hasattr(obj.schema, "names"):
        cols = list(obj.schema.names)
    else:
        raise ValueError("Cannot infer column names from Arrow stream; pass user_col and item_col.")
    return user_col or str(cols[0]), item_col or str(cols[1])


class ImplicitRecommender(BaseModel, EmbeddingMixin):
    """Base class for implicit feedback recommender models.

    Inherited by ALS and BPR.
    """

    def __init__(self, **kwargs: Any):
        _reject_unknown_kwargs(f"{type(self).__name__}.__init__", kwargs)
        self._user_labels: list[Any] | None = None
        self._item_labels: list[Any] | None = None
        self.item_names: list[Any] | None = None
        self._n_items: int = 0

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> Self:
        """Initialize the model from a long-format DataFrame.

        Prepares the interaction matrix but does **not** fit the model.
        Call ``.fit()`` explicitly to train.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing users, items, and ratings.
        transaction_col : str, optional
            Column name identifying the user ID (aliases user_col).
        item_col : str, optional
            Column name identifying the item ID.
        verbose : int, optional
            Verbosity level.
        **kwargs
            Model hyperparameters (e.g., factors, learning_rate) passed to __init__.
            Can also include `user_col` and `rating_col`.
        """
        user_col = kwargs.pop("user_col", transaction_col)
        rating_col = kwargs.pop("rating_col", None)
        model = cls(verbose=verbose, **kwargs)
        return model._prepare_transactions(data, user_col, item_col, rating_col)

    def fit_transactions(
        self,
        data: Any,
        user_col: str | None = None,
        item_col: str | None = None,
        rating_col: str | None = None,
    ) -> ImplicitRecommender:
        warnings.warn(
            "fit_transactions is deprecated. Use from_transactions() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._fit_transactions(data, user_col, item_col, rating_col)

    def _prepare_transactions(
        self,
        data: Any,
        user_col: str | None = None,
        item_col: str | None = None,
        rating_col: str | None = None,
    ) -> Self:
        """Prepare interaction matrix from a long-format DataFrame without fitting."""
        import numpy as np
        from scipy import sparse as sp

        from .. import _rusket as _rust
        from .._internal._compat import to_dataframe

        mod = getattr(type(data), "__module__", "") or ""
        if hasattr(data, "__arrow_c_stream__") and not mod.startswith(("pandas", "polars")):
            u_col, i_col = _infer_arrow_columns(data, user_col, item_col)
            indptr, indices, vals, row_labels, col_labels = _rust.arrow_to_csr(data, u_col, i_col, rating_col)
            csr = sp.csr_matrix(
                (
                    np.asarray(vals, dtype=np.float32),
                    np.asarray(indices, dtype=np.int32),
                    np.asarray(indptr, dtype=np.int64),
                ),
                shape=(max(0, len(indptr) - 1), len(col_labels)),
            )
            self._user_labels = [to_python_scalar(v) for v in row_labels]
            self._item_labels = [to_python_scalar(v) for v in col_labels]
            self.item_names = self._item_labels
            self._user_map: dict[Any, int] = {lbl: idx for idx, lbl in enumerate(self._user_labels)}
            self._item_map: dict[Any, int] = {lbl: idx for idx, lbl in enumerate(self._item_labels)}
            self._prepared_interactions = csr
            return self

        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
        pl, has_polars = try_import_polars()
        frame = to_dataframe(data)
        is_pl = has_polars and pl is not None and isinstance(frame, pl.DataFrame)
        if not (isinstance(frame, pd.DataFrame) or is_pl):
            raise TypeError(f"Expected Pandas/Polars/Spark/Arrow/DuckDB DataFrame, got {type(frame)}")

        cols = list(frame.columns)
        u_col = user_col or str(cols[0])
        i_col = item_col or str(cols[1])

        u_raw = frame[u_col].to_numpy() if is_pl else frame[u_col]
        i_raw = frame[i_col].to_numpy() if is_pl else frame[i_col]
        u_codes, u_uniques = pd.factorize(u_raw, sort=False)
        i_codes, i_uniques = pd.factorize(i_raw, sort=True)

        vals = (
            np.asarray(frame[rating_col], dtype=np.float32)
            if rating_col is not None
            else np.ones(len(u_codes), dtype=np.float32)
        )
        valid = (u_codes >= 0) & (i_codes >= 0)
        if not np.all(valid):
            u_codes, i_codes, vals = u_codes[valid], i_codes[valid], vals[valid]

        self._user_labels = [to_python_scalar(v) for v in u_uniques]
        self._item_labels = [to_python_scalar(v) for v in i_uniques]
        self.item_names = self._item_labels
        self._prepared_interactions = sp.csr_matrix(
            (vals, (u_codes.astype(np.int64), i_codes.astype(np.int64))),
            shape=(len(u_uniques), len(i_uniques)),
        )
        return self

    def _fit_transactions(
        self,
        data: Any,
        user_col: str | None = None,
        item_col: str | None = None,
        rating_col: str | None = None,
    ) -> ImplicitRecommender:
        """Prepare and fit from a long-format DataFrame (backward compat)."""
        self._prepare_transactions(data, user_col, item_col, rating_col)
        return self.fit(self._prepared_interactions)

    @abstractmethod
    def fit(self, interactions: Any = None) -> ImplicitRecommender:
        """Fit the model to a user-item interaction matrix.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    @abstractmethod
    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[Any, Any]:
        """Top-N items for a user.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the score for a user-item pair.

        Parameters
        ----------
        user_id : int
            User index.
        item_id : int
            Item index.

        Returns
        -------
        float
            Predicted score.
        """
        import numpy as np

        ids, scores = self.recommend_items(user_id, n=self._n_items, exclude_seen=False)
        hits = np.where(ids == item_id)[0]
        return 0.0 if len(hits) == 0 else float(scores[hits[0]])

    def recommend_users(self, item_id: int, n: int = 10) -> tuple[Any, Any]:
        """Top-N users for an item.

        Override in subclasses that support this operation.

        Raises
        ------
        NotImplementedError
            If the subclass does not support this operation.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support recommend_users.")

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors)."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement item_factors.")

    @property
    def user_factors(self) -> Any:
        """User factor matrix (n_users, factors)."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement user_factors.")

    @property
    def item_embeddings(self) -> Any:
        """Alias for item_factors, commonly used in GenAI/LLM contexts."""
        return self.item_factors

    def _resolve_active_mask(self, active_items: Any | None) -> Any | None:
        """Validate ``active_items`` and return a contiguous bool mask of length ``n_items``.

        Raises ``ValueError`` if any element is non-integer, boolean, or outside ``[0, n_items)``.
        """
        if active_items is None:
            return None
        import numpy as np

        n_items = int(self._n_items)
        mask = np.zeros(n_items, dtype=np.bool_)
        if isinstance(active_items, (str, bytes)):
            raise ValueError("active_items must be a 1-D iterable of integer item indices, not a string/bytes.")
        if isinstance(active_items, np.ndarray):
            if active_items.ndim != 1:
                raise ValueError(f"active_items must be 1-D, got shape {active_items.shape}.")
            if active_items.size == 0:
                return mask
            if active_items.dtype != object:
                if active_items.dtype == np.bool_ or not np.issubdtype(active_items.dtype, np.integer):
                    raise ValueError(f"active_items must contain integer item indices, got dtype {active_items.dtype}.")
                if int(active_items.min()) < 0 or int(active_items.max()) >= n_items:
                    raise ValueError(f"active_items indices must lie in [0, {n_items}).")
                mask[active_items] = True
                return np.ascontiguousarray(mask, dtype=np.bool_)

        for elem in active_items:
            idx = _check_int(elem, "active_items element", np)
            if idx < 0 or idx >= n_items:
                raise ValueError(f"active_items index {idx} is out of bounds for model with {n_items} items.")
            mask[idx] = True
        return np.ascontiguousarray(mask, dtype=np.bool_)

    def _validate_candidate_ids(self, candidate_ids: Any) -> Any:
        """Validate a 1-D sequence of integer candidate item IDs preserving order and duplicates."""
        import numpy as np

        n_items = int(self._n_items)
        if candidate_ids is None or isinstance(candidate_ids, (str, bytes, set, frozenset, dict)):
            raise ValueError("candidate_ids must be a 1-D ordered sequence of integer item indices.")
        arr = candidate_ids if isinstance(candidate_ids, np.ndarray) else np.asarray(candidate_ids)
        if arr.ndim != 1:
            raise ValueError(f"candidate_ids must be 1-D, got shape {arr.shape}.")
        if arr.size == 0:
            return np.empty(0, dtype=np.int32)
        if arr.dtype != object:
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"candidate_ids must contain integer indices, got dtype {arr.dtype}.")
            if int(arr.min()) < 0 or int(arr.max()) >= n_items:
                raise ValueError(f"candidate_ids must lie in [0, {n_items}).")
            return np.ascontiguousarray(arr, dtype=np.int32)

        out = np.empty(arr.size, dtype=np.int32)
        for pos, elem in enumerate(arr):
            idx = _check_int(elem, "candidate_ids element", np)
            if idx < 0 or idx >= n_items:
                raise ValueError(f"candidate_ids index {idx} is out of bounds for model with {n_items} items.")
            out[pos] = idx
        return out

    def _canonicalize_item_weights(self, items: Any, weights: Any | None = None) -> tuple[Any, Any]:
        """Validate and canonicalize ``(items, weights)`` into unique ascending ``(ids_i32, weights_f32)``.

        When ``weights`` is ``None``, duplicate item IDs are deduplicated with weight ``1.0``.
        When ``weights`` is provided, duplicate item IDs sum their finite weights.
        """
        import numpy as np

        ids = self._validate_candidate_ids(items)
        if weights is None:
            if ids.size == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
            uniq = np.ascontiguousarray(np.unique(ids), dtype=np.int32)
            return uniq, np.ones(uniq.size, dtype=np.float32)

        if isinstance(weights, (str, bytes, set, frozenset, dict)):
            raise ValueError("weights must be a 1-D numeric sequence matching items length.")
        w_arr = np.asarray(weights)
        if w_arr.ndim != 1 or w_arr.size != ids.size:
            raise ValueError(f"weights must be 1-D with length {ids.size}, got shape {w_arr.shape}.")
        if w_arr.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        if w_arr.dtype == np.bool_:
            raise ValueError("weights must contain finite numeric values, not bool.")
        if w_arr.dtype == object:
            for elem in w_arr:
                if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, float, np.number)):
                    raise ValueError(f"weights elements must be numeric (not bool), got {type(elem).__name__}.")
        elif not (np.issubdtype(w_arr.dtype, np.integer) or np.issubdtype(w_arr.dtype, np.floating)):
            raise ValueError(f"weights must contain finite numeric values, got dtype {w_arr.dtype}.")

        w_f64 = w_arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(w_f64)):
            raise ValueError("weights must contain only finite values.")

        uniq, inv = np.unique(ids, return_inverse=True)
        acc = np.zeros(uniq.size, dtype=np.float64)
        np.add.at(acc, inv, w_f64)
        if not np.all(np.isfinite(acc)):
            raise ValueError("Aggregated item weights must be finite.")
        acc_f32 = acc.astype(np.float32)
        if not np.all(np.isfinite(acc_f32)):
            raise ValueError("Aggregated item weights overflow float32.")
        return np.ascontiguousarray(uniq, dtype=np.int32), np.ascontiguousarray(acc_f32, dtype=np.float32)

    def _get_factor_biases(self) -> tuple[float, Any | None, Any | None]:
        """Return ``(global_bias, user_biases, item_biases)`` for factor-based models."""
        gb = getattr(self, "_global_bias", None)
        if gb is None:
            gb = getattr(self, "_global_mean", 0.0)
        return (
            0.0 if gb is None else float(gb),
            getattr(self, "_user_biases", None),
            getattr(self, "_item_biases", None),
        )

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Score an explicit 1-D sequence of candidate item IDs, preserving order and duplicates.

        Parameters
        ----------
        user_id : int
            Internal zero-based user index.
        candidate_ids : Sequence[int] or np.ndarray
            Internal item indices in ``[0, n_items)``.

        Returns
        -------
        np.ndarray of float32
            Predicted scores aligned 1:1 with ``candidate_ids``.
        """
        import numpy as np

        from .. import _rusket as _rust

        self._require_fitted()
        try:
            uf, itf = self.user_factors, self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support score_candidates.") from exc

        uid = _check_int(user_id, "user_id", np)
        if uid < 0 or uid >= uf.shape[0]:
            raise ValueError(f"user_id {uid} out of bounds for {uf.shape[0]} users.")

        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)

        g_bias, u_biases, i_biases = self._get_factor_biases()
        u_bias = float(u_biases[uid]) if u_biases is not None else 0.0
        ib = None if i_biases is None else np.ascontiguousarray(i_biases, dtype=np.float32)
        return np.asarray(
            _rust.factor_score_candidates(
                np.ascontiguousarray(uf[uid], dtype=np.float32),
                np.ascontiguousarray(itf, dtype=np.float32),
                cids,
                global_bias=g_bias,
                user_bias=u_bias,
                item_biases=ib,
            ),
            dtype=np.float32,
        )

    def rank_candidates(
        self,
        user_id: int,
        candidate_ids: Any,
        n: int | None = None,
    ) -> tuple[Any, Any]:
        """Score and rank an explicit list of candidate item IDs for a user.

        Filters out non-finite scores and breaks ties deterministically by
        ascending candidate item ID.

        Parameters
        ----------
        user_id : int
            Internal zero-based user index.
        candidate_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.
        n : int or None, default=None
            Maximum number of ranked candidates to return. ``None`` returns all
            finite candidates.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted by descending score with
            ascending item-ID tie breaking.
        """
        import numpy as np

        self._require_fitted()
        cids = self._validate_candidate_ids(candidate_ids)
        limit: int | None = None
        if n is not None:
            limit = _check_int(n, "n", np)
            if limit < 0:
                raise ValueError(f"n must be non-negative, got {n}.")
            if limit == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        if cids.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        scores = np.asarray(self.score_candidates(user_id, cids), dtype=np.float32)
        finite = np.flatnonzero(np.isfinite(scores))
        if finite.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        f_ids, f_scores = cids[finite], scores[finite]
        order = np.lexsort((f_ids, -f_scores))
        if limit is not None:
            order = order[:limit]
        return f_ids[order].astype(np.int32), f_scores[order].astype(np.float32)

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items from an ad-hoc item basket or weighted history.

        For factor models, computes a weighted average of ``item_factors[items]``
        and scores all eligible catalog items. Duplicate ``items`` are deduplicated
        when ``weights`` is ``None`` and summed when ``weights`` is provided.

        Parameters
        ----------
        items : Sequence[int] or np.ndarray
            Internal item indices representing the seed basket or history.
        n : int, default=10
            Number of recommendations to return.
        exclude_seen : bool, default=True
            Whether to exclude the seed ``items`` from results.
        weights : Sequence[float] or np.ndarray, optional
            Optional finite per-item weights aligned with ``items``.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted by descending score with
            ascending item-ID tie breaking.
        """
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        try:
            itf = self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support recommend_from_items.") from exc

        mask = self._resolve_active_mask(active_items)
        ids, ws = self._canonicalize_item_weights(items, weights)
        if n == 0 or ids.size == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        denom = float(np.sum(np.abs(ws)))
        if denom == 0.0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        itf_f32 = np.asarray(itf, dtype=np.float32)
        query = ((ws / denom) @ itf_f32[ids]).astype(np.float32, copy=False)
        scores = np.asarray(itf_f32 @ query, dtype=np.float32).copy()
        g_bias, _, i_biases = self._get_factor_biases()
        if g_bias != 0.0:
            scores += np.float32(g_bias)
        if i_biases is not None:
            scores += np.asarray(i_biases, dtype=np.float32)
        if exclude_seen:
            scores[ids] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, n, index_dtype=np.int32)

    def similar_items(
        self,
        item_id: int,
        n: int = 5,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Find the most similar items to a given item ID.

        Computes cosine similarity between the specified item's latent vector
        and all other item vectors in the ``item_factors`` matrix. Ties break
        deterministically by ascending item index.

        Parameters
        ----------
        item_id : int
            The internal integer index of the target item.
        n : int, default=5
            Number of most similar items to return.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, cosine_similarities)`` sorted in descending order with
            ascending item-ID tie breaking.
        """
        from .._internal.similarity import similar_items as _similar_items

        _ = self.item_factors
        return _similar_items(self, item_id, n, active_mask=self._resolve_active_mask(active_items))

    def similar_items_batch(
        self,
        item_ids: Any,
        n: int = 10,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Find the top-N most similar items for a batch of query item IDs.

        Parameters
        ----------
        item_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.
        n : int, default=10
            Number of neighbors returned per query item.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(neighbor_ids, neighbor_scores)`` of shape ``(len(item_ids), n)``
            with dtypes ``(int32, float32)``, padded with ``-1`` and ``-inf``.
        """
        import numpy as np

        self._require_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        q_ids = self._validate_candidate_ids(item_ids)
        mask = self._resolve_active_mask(active_items)
        out_ids = np.full((q_ids.size, n), -1, dtype=np.int32)
        out_scores = np.full((q_ids.size, n), -np.inf, dtype=np.float32)
        if q_ids.size == 0 or n == 0 or (mask is not None and not np.any(mask)):
            return out_ids, out_scores
        for r, q in enumerate(q_ids):
            nbrs, sc = self.similar_items(int(q), n=n, active_items=active_items)
            cnt = min(int(n), len(nbrs))
            if cnt > 0:
                out_ids[r, :cnt] = nbrs[:cnt]
                out_scores[r, :cnt] = sc[:cnt]
        return out_ids, out_scores

    def export_neighbors(
        self,
        n: int = 10,
        *,
        active_items: Any | None = None,
        include_labels: bool = True,
    ) -> Any:
        """Export the top-N nearest neighbors for every item as a pandas DataFrame.

        Parameters
        ----------
        n : int, default=10
            Maximum number of neighbors to export per item.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal neighbor item indices.
        include_labels : bool, default=True
            Map integer indices through ``_item_labels`` when available.

        Returns
        -------
        pandas.DataFrame
            DataFrame with columns ``["item_id", "neighbor_id", "score"]``.
        """
        import numpy as np

        from .._internal._dependencies import import_optional_dependency

        self._require_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        pd = import_optional_dependency("pandas")
        n_items = int(self._n_items)
        all_ids = np.arange(n_items, dtype=np.int32)
        nbr_ids, nbr_scores = self.similar_items_batch(all_ids, n=n, active_items=active_items)
        keep = nbr_ids >= 0
        src = np.repeat(all_ids, n)[keep.ravel()]
        dst = nbr_ids[keep]
        scores = nbr_scores[keep].astype(np.float32, copy=False)
        if include_labels and self._item_labels is not None and len(self._item_labels) == n_items:
            lbls = np.asarray(self._item_labels, dtype=object)
            item_col: Any = lbls[src]
            nbr_col: Any = lbls[dst]
        else:
            item_col = src.astype(np.int32, copy=False)
            nbr_col = dst.astype(np.int32, copy=False)
        return pd.DataFrame({"item_id": item_col, "neighbor_id": nbr_col, "score": scores})

    def explain(
        self,
        user_or_items: Any,
        item_id: int,
        *,
        top_k: int = 5,
    ) -> Any:
        """Explain a predicted score by attributing it to latent factors.

        Parameters
        ----------
        user_or_items : int or Sequence[int]
            Internal zero-based user index (item-item models also accept a basket of items).
        item_id : int
            Internal zero-based item index.
        top_k : int, default=5
            Maximum number of contributing latent factors to return.

        Returns
        -------
        FactorExplanation
            Exact additive latent-factor attribution with bias and residual.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        NotImplementedError
            If the model does not expose latent factors and does not override this method.
        """
        import numpy as np

        from .. import _rusket as _rust
        from ..recommenders.graph_prior import _factor_explanation_from_rust

        self._require_fitted()
        try:
            uf, itf = self.user_factors, self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support explain.") from exc

        uid = _check_int(user_or_items, "user_or_items", np)
        iid = _check_int(item_id, "item_id", np)
        k = _check_int(top_k, "top_k", np)
        if k < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")
        if uid < 0 or uid >= uf.shape[0]:
            raise ValueError(f"user_id {uid} is out of bounds for model with {uf.shape[0]} users.")
        if iid < 0 or iid >= itf.shape[0]:
            raise ValueError(f"item_id {iid} is out of bounds for model with {itf.shape[0]} items.")

        g_bias, u_biases, i_biases = self._get_factor_biases()
        bias = (
            g_bias
            + (float(u_biases[uid]) if u_biases is not None else 0.0)
            + (float(i_biases[iid]) if i_biases is not None else 0.0)
        )
        raw = _rust.explain_factor_score(
            np.ascontiguousarray(uf[uid], dtype=np.float32),
            np.ascontiguousarray(itf[iid], dtype=np.float32),
            top_k=k,
            bias=bias,
            item_id=iid,
            sort_by_abs=True,
        )
        return _factor_explanation_from_rust(raw, iid, item_labels=self._item_labels)

    def export_factors(
        self,
        include_labels: bool = True,
        normalize: bool = False,
        format: Literal["pandas", "polars", "spark"] = "pandas",
    ) -> Any:
        """Exports latent item factors as a DataFrame for Vector DBs.

        Parameters
        ----------
        include_labels : bool, default=True
            Whether to include the string item labels (if available).
        normalize : bool, default=False
            Whether to L2-normalize the factors before export.
        format : str, default="pandas"
            The DataFrame format to return. One of "pandas", "polars", or "spark".

        Returns
        -------
        Any
            A DataFrame with columns ``item_id``, optionally ``item_label``,
            and ``vector``.
        """
        from ..export.factors import export_item_factors

        return export_item_factors(self, include_labels=include_labels, normalize=normalize, format=format)

    def export_user_factors(
        self,
        include_labels: bool = True,
        normalize: bool = False,
        format: Literal["pandas", "polars", "spark"] = "pandas",
    ) -> Any:
        """Exports latent user factors as a DataFrame.

        Parameters
        ----------
        include_labels : bool, default=True
            Whether to include the string user labels (if available).
        normalize : bool, default=False
            Whether to L2-normalize the factors before export.
        format : str, default="pandas"
            The DataFrame format to return. One of "pandas", "polars", or "spark".

        Returns
        -------
        Any
            A DataFrame with columns ``user_id``, optionally ``user_label``,
            and ``vector``.
        """
        from ..export.factors import export_user_factors as _export_user_factors

        return _export_user_factors(self, include_labels=include_labels, normalize=normalize, format=format)

    def recommend_table(
        self,
        users: Any = None,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> Any:
        """Return top-N recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

        The returned table implements ``__arrow_c_stream__`` and ``__arrow_c_schema__``,
        so DuckDB, Polars, PyArrow, and Pandas 3+ can query or join it directly
        without copying through Python dicts or Pandas:

        >>> recs = model.recommend_table(n=5)
        >>> con.sql("SELECT * FROM recs JOIN products USING (item_id)").show()

        Parameters
        ----------
        users : Sequence[Any], optional
            Target user IDs (external labels if fitted via ``from_transactions()``,
            or 0-based internal indices). If ``None``, scores all fitted users.
        n : int, default=10
            Number of recommendations per user.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.

        Returns
        -------
        rusket.Table
            Arrow PyCapsule table with columns ``user_id`` (utf8), ``item_id`` (utf8),
            and ``score`` (float32).
        """
        import numpy as np

        from .. import _rusket as _rust

        self._require_fitted()
        n_users = int(getattr(self, "_n_users", 0))
        u_labels = self._user_labels
        i_labels = self._item_labels if self._item_labels is not None else self.item_names
        u_map = getattr(self, "_user_map", None)
        if u_map is None and u_labels is not None:
            u_map = {lbl: idx for idx, lbl in enumerate(u_labels)}
        ext_mode = bool(getattr(self, "_external_id_recommend", False))

        def _label_at(labels: list[Any] | None, idx: int) -> str:
            return str(labels[idx]) if labels is not None and idx < len(labels) else str(idx)

        def _resolve_user(raw_u: Any) -> tuple[Any, str]:
            u_py = to_python_scalar(raw_u)
            is_valid_idx = (
                isinstance(u_py, (int, np.integer)) and not isinstance(u_py, bool) and 0 <= int(u_py) < n_users
            )
            if ext_mode and u_map is not None:
                if u_py in u_map:
                    return u_py, str(u_py)
                if str(u_py) in u_map:
                    return str(u_py), str(u_py)
                if is_valid_idx:
                    idx = int(u_py)
                    ext = u_labels[idx] if u_labels is not None and idx < len(u_labels) else idx
                    return ext, str(ext)
                raise ValueError(f"Unknown user {raw_u!r} for model with {n_users} users.")
            if u_map is not None and u_py in u_map:
                idx = int(u_map[u_py])
                return idx, _label_at(u_labels, idx)
            if u_map is not None and str(u_py) in u_map:
                idx = int(u_map[str(u_py)])
                return idx, _label_at(u_labels, idx)
            if is_valid_idx:
                idx = int(u_py)
                return idx, _label_at(u_labels, idx)
            raise ValueError(f"Unknown user {raw_u!r} for model with {n_users} users.")

        if users is None:
            if ext_mode and u_map is not None:
                targets = [(ext_u, str(ext_u)) for ext_u in u_map]
            else:
                targets = [(idx, _label_at(u_labels, idx)) for idx in range(n_users)]
        else:
            targets = [_resolve_user(u) for u in users]

        out_u: list[str] = []
        out_i: list[str] = []
        out_s: list[float] = []
        for u_arg, u_str in targets:
            ids, scores = self.recommend_items(u_arg, n=n, exclude_seen=exclude_seen)
            for raw_i, raw_s in zip(ids, scores, strict=False):
                i_str = str(to_python_scalar(raw_i)) if ext_mode else _label_at(i_labels, int(raw_i))
                out_u.append(u_str)
                out_i.append(i_str)
                out_s.append(float(raw_s))
        return _rust.make_recommendations_table(out_u, out_i, out_s)

    def visualize_factors(self, labels: bool = True, n_items: int | None = None) -> Any:
        """Visualizes the item latent space in 3D using PCA.

        Requires ``plotly``.

        Parameters
        ----------
        labels : bool, default=True
            Whether to show item labels on hover.
        n_items : int, optional
            Limit visualization to the first N items.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        from ..viz.plots import visualize_latent_space

        return visualize_latent_space(self, labels=labels, n_items=n_items)


class SequentialRecommender(BaseModel, EmbeddingMixin):
    """Base class for sequential recommendation models.

    Inherited by FPMC.
    """

    def __init__(self, **kwargs: Any):
        _reject_unknown_kwargs(f"{type(self).__name__}.__init__", kwargs)
        self._user_labels: list[Any] | None = None
        self._item_labels: list[Any] | None = None
        self.item_names: list[Any] | None = None
        self._n_items: int = 0

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> Self:
        raise NotImplementedError("from_transactions not yet implemented for SequentialRecommender")

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors)."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement item_factors.")
