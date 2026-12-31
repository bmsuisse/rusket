"""Base classes for recommender models (implicit and sequential)."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from typing_extensions import Self

from .._internal._embedding_mixin import EmbeddingMixin
from .._internal._type_utils import to_python_scalar, try_import_polars
from ._base import BaseModel, _reject_unknown_kwargs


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
        import warnings

        warnings.warn(
            "fit_transactions is deprecated. Use from_transactions() instead.", DeprecationWarning, stacklevel=2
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

        from .. import _rusket as _rust  # type: ignore[attr-defined]
        from .._internal._compat import to_dataframe

        data_mod = getattr(type(data), "__module__", "")
        is_pandas_mod = data_mod.startswith("pandas")
        is_polars_mod = data_mod.startswith("polars")

        # Direct zero-copy Arrow PyCapsule fast path (DuckDB relations, PyArrow Tables, rusket.Table, etc.)
        if hasattr(data, "__arrow_c_stream__") and not is_pandas_mod and not is_polars_mod:
            d_any: Any = data
            if user_col is not None and item_col is not None:
                u_col = user_col
                i_col = item_col
            else:
                if hasattr(d_any, "column_names"):
                    cols = list(d_any.column_names)
                elif hasattr(d_any, "columns"):
                    cols = list(d_any.columns)
                elif hasattr(d_any, "schema") and hasattr(d_any.schema, "names"):
                    cols = list(d_any.schema.names)
                else:
                    raise ValueError("Cannot infer column names from Arrow stream; pass user_col and item_col.")
                u_col = user_col or str(cols[0])
                i_col = item_col or str(cols[1])
            indptr, indices, vals, row_labels, col_labels = _rust.arrow_to_csr(data, u_col, i_col, rating_col)
            n_users = max(0, len(indptr) - 1)
            n_items = len(col_labels)
            csr = sp.csr_matrix(
                (
                    np.asarray(vals, dtype=np.float32),
                    np.asarray(indices, dtype=np.int32),
                    np.asarray(indptr, dtype=np.int64),
                ),
                shape=(n_users, n_items),
            )
            self._user_labels = [to_python_scalar(lbl) for lbl in row_labels]
            self._item_labels = [to_python_scalar(lbl) for lbl in col_labels]
            self.item_names = self._item_labels
            self._user_map: dict[Any, int] = {lbl: idx for idx, lbl in enumerate(self._user_labels)}
            self._item_map: dict[Any, int] = {lbl: idx for idx, lbl in enumerate(self._item_labels)}
            self._prepared_interactions = csr
            return self

        from .._internal._dependencies import import_optional_dependency

        _pd = import_optional_dependency("pandas")
        pl, is_polars_available = try_import_polars()

        data = to_dataframe(data)

        cols = list(data.columns)
        u_col = user_col or str(cols[0])
        i_col = item_col or str(cols[1])

        is_polars = is_polars_available and isinstance(data, pl.DataFrame)

        if not (isinstance(data, _pd.DataFrame) or is_polars):
            raise TypeError(f"Expected Pandas/Polars/Spark/Arrow/DuckDB DataFrame, got {type(data)}")

        u_data = data[u_col].to_numpy() if is_polars else data[u_col]
        i_data = data[i_col].to_numpy() if is_polars else data[i_col]

        user_codes, user_uniques = _pd.factorize(u_data, sort=False)
        item_codes, item_uniques = _pd.factorize(i_data, sort=True)
        n_users = len(user_uniques)
        n_items = len(item_uniques)

        values = (
            np.asarray(data[rating_col], dtype=np.float32)
            if rating_col is not None
            else np.ones(len(user_codes), dtype=np.float32)
        )
        valid_mask = (user_codes >= 0) & (item_codes >= 0)
        if not np.all(valid_mask):
            user_codes = user_codes[valid_mask]
            item_codes = item_codes[valid_mask]
            values = values[valid_mask]

        csr = sp.csr_matrix(
            (values, (user_codes.astype(np.int64), item_codes.astype(np.int64))),
            shape=(n_users, n_items),
        )
        self._user_labels = [to_python_scalar(lbl) for lbl in user_uniques]
        self._item_labels = [to_python_scalar(lbl) for lbl in item_uniques]
        self.item_names = self._item_labels
        self._prepared_interactions = csr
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
        pass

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
        pass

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

        ids, scores = self.recommend_items(user_id, n=self._n_items, exclude_seen=False)  # type: ignore[attr-defined]
        idx = np.where(ids == item_id)[0]
        if len(idx) == 0:
            return 0.0
        return float(scores[idx[0]])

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

        for raw in active_items:
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
                raise ValueError(f"active_items elements must be integers (not bool), got {type(raw).__name__}.")
            idx = int(raw)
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
        for pos, raw in enumerate(arr):
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
                raise ValueError(f"candidate_ids elements must be integers (not bool), got {type(raw).__name__}.")
            idx = int(raw)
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

        item_ids = self._validate_candidate_ids(items)
        if weights is None:
            if item_ids.size == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
            uniq = np.unique(item_ids).astype(np.int32, copy=False)
            return np.ascontiguousarray(uniq, dtype=np.int32), np.ones(uniq.size, dtype=np.float32)

        if isinstance(weights, (str, bytes, set, frozenset, dict)):
            raise ValueError("weights must be a 1-D numeric sequence matching items length.")
        w_arr = np.asarray(weights)
        if w_arr.ndim != 1 or w_arr.size != item_ids.size:
            raise ValueError(f"weights must be 1-D with length {item_ids.size}, got shape {w_arr.shape}.")
        if w_arr.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        if w_arr.dtype == np.bool_:
            raise ValueError("weights must contain finite numeric values, not bool.")
        if w_arr.dtype == object:
            for raw in w_arr:
                if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.number)):
                    raise ValueError(f"weights elements must be numeric (not bool), got {type(raw).__name__}.")
        elif not (np.issubdtype(w_arr.dtype, np.integer) or np.issubdtype(w_arr.dtype, np.floating)):
            raise ValueError(f"weights must contain finite numeric values, got dtype {w_arr.dtype}.")

        w_f64 = w_arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(w_f64)):
            raise ValueError("weights must contain only finite values.")

        uniq, inv = np.unique(item_ids, return_inverse=True)
        summed = np.zeros(uniq.size, dtype=np.float64)
        np.add.at(summed, inv, w_f64)
        if not np.all(np.isfinite(summed)):
            raise ValueError("Aggregated item weights must be finite.")
        summed_f32 = summed.astype(np.float32)
        if not np.all(np.isfinite(summed_f32)):
            raise ValueError("Aggregated item weights overflow float32.")
        return np.ascontiguousarray(uniq, dtype=np.int32), np.ascontiguousarray(summed_f32, dtype=np.float32)

    def _get_factor_biases(self) -> tuple[float, Any | None, Any | None]:
        """Return ``(global_bias, user_biases, item_biases)`` for factor-based models."""
        gb_raw = getattr(self, "_global_bias", None)
        if gb_raw is None:
            gb_raw = getattr(self, "_global_mean", 0.0)
        global_bias = float(gb_raw) if gb_raw is not None else 0.0
        user_biases = getattr(self, "_user_biases", None)
        item_biases = getattr(self, "_item_biases", None)
        return global_bias, user_biases, item_biases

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

        from .. import _rusket as _rust  # type: ignore[attr-defined]

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        try:
            uf = self.user_factors
            itf = self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support score_candidates.") from exc

        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= uf.shape[0]:
            raise ValueError(f"user_id {uid} is out of bounds for model with {uf.shape[0]} users.")

        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)

        global_bias, user_biases, item_biases = self._get_factor_biases()
        u_bias = float(user_biases[uid]) if user_biases is not None else 0.0
        ib_arr = None if item_biases is None else np.ascontiguousarray(item_biases, dtype=np.float32)
        u_vec = np.ascontiguousarray(uf[uid], dtype=np.float32)
        itf_arr = np.ascontiguousarray(itf, dtype=np.float32)
        return np.asarray(
            _rust.factor_score_candidates(
                u_vec, itf_arr, cids, global_bias=global_bias, user_bias=u_bias, item_biases=ib_arr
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

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        cids = self._validate_candidate_ids(candidate_ids)
        if n is not None:
            if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
                raise ValueError(f"n must be an integer or None, got {type(n).__name__}.")
            if int(n) < 0:
                raise ValueError(f"n must be non-negative, got {n}.")
            if int(n) == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        if cids.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        scores = np.asarray(self.score_candidates(user_id, cids), dtype=np.float32)
        valid = np.flatnonzero(np.isfinite(scores))
        if valid.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        v_ids = cids[valid]
        v_scores = scores[valid]
        order = np.lexsort((v_ids, -v_scores))
        if n is not None:
            order = order[: int(n)]
        return v_ids[order].astype(np.int32), v_scores[order].astype(np.float32)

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

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        try:
            itf = self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support recommend_from_items.") from exc

        active_mask = self._resolve_active_mask(active_items)
        item_ids, item_weights = self._canonicalize_item_weights(items, weights)
        if n == 0 or item_ids.size == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        denom = float(np.sum(np.abs(item_weights)))
        if denom == 0.0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        itf_f32 = np.asarray(itf, dtype=np.float32)
        q_vec = ((item_weights / denom) @ itf_f32[item_ids]).astype(np.float32, copy=False)
        scores = np.asarray(itf_f32 @ q_vec, dtype=np.float32).copy()
        global_bias, _, item_biases = self._get_factor_biases()
        if global_bias != 0.0:
            scores += np.float32(global_bias)
        if item_biases is not None:
            scores += np.asarray(item_biases, dtype=np.float32)
        if exclude_seen:
            scores[item_ids] = -np.inf
        if active_mask is not None:
            scores[~active_mask] = -np.inf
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
        from .._internal.similarity import similar_items

        _ = self.item_factors  # ensures fitted error precedes active_items validation
        active_mask = self._resolve_active_mask(active_items)
        return similar_items(self, item_id, n, active_mask=active_mask)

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

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        q_ids = self._validate_candidate_ids(item_ids)
        active_mask = self._resolve_active_mask(active_items)
        out_ids = np.full((q_ids.size, n), -1, dtype=np.int32)
        out_scores = np.full((q_ids.size, n), -np.inf, dtype=np.float32)
        if q_ids.size == 0 or n == 0 or (active_mask is not None and not np.any(active_mask)):
            return out_ids, out_scores
        for row_idx, q in enumerate(q_ids):
            nbr_ids, nbr_scores = self.similar_items(int(q), n=n, active_items=active_items)
            k = min(int(n), len(nbr_ids))
            if k > 0:
                out_ids[row_idx, :k] = nbr_ids[:k]
                out_scores[row_idx, :k] = nbr_scores[:k]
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

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        pd = import_optional_dependency("pandas")
        n_items = int(self._n_items)
        all_items = np.arange(n_items, dtype=np.int32)
        nbr_ids, nbr_scores = self.similar_items_batch(all_items, n=n, active_items=active_items)
        valid_mask = nbr_ids >= 0
        src_col = np.repeat(all_items, n)[valid_mask.ravel()]
        dst_col = nbr_ids[valid_mask]
        score_col = nbr_scores[valid_mask].astype(np.float32, copy=False)
        if include_labels and self._item_labels is not None and len(self._item_labels) == n_items:
            labels_arr = np.asarray(self._item_labels, dtype=object)
            item_out: Any = labels_arr[src_col]
            nbr_out: Any = labels_arr[dst_col]
        else:
            item_out = src_col.astype(np.int32, copy=False)
            nbr_out = dst_col.astype(np.int32, copy=False)
        return pd.DataFrame({"item_id": item_out, "neighbor_id": nbr_out, "score": score_col})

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

        from .. import _rusket as _rust  # type: ignore[attr-defined]
        from ..recommenders.graph_prior import _factor_explanation_from_rust

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
        try:
            uf = self.user_factors
            itf = self.item_factors
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(f"{self.__class__.__name__} does not support explain.") from exc

        if isinstance(user_or_items, (bool, np.bool_)) or not isinstance(user_or_items, (int, np.integer)):
            raise ValueError(f"user_or_items must be an integer user_id, got {type(user_or_items).__name__}.")
        if isinstance(item_id, (bool, np.bool_)) or not isinstance(item_id, (int, np.integer)):
            raise ValueError(f"item_id must be an integer, got {type(item_id).__name__}.")
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")
        uid, iid = int(user_or_items), int(item_id)
        if uid < 0 or uid >= uf.shape[0]:
            raise ValueError(f"user_id {uid} is out of bounds for model with {uf.shape[0]} users.")
        if iid < 0 or iid >= itf.shape[0]:
            raise ValueError(f"item_id {iid} is out of bounds for model with {itf.shape[0]} items.")

        global_bias, user_biases, item_biases = self._get_factor_biases()
        bias = (
            global_bias
            + (float(user_biases[uid]) if user_biases is not None else 0.0)
            + (float(item_biases[iid]) if item_biases is not None else 0.0)
        )
        raw = _rust.explain_factor_score(
            np.ascontiguousarray(uf[uid], dtype=np.float32),
            np.ascontiguousarray(itf[iid], dtype=np.float32),
            top_k=int(top_k),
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

        return export_item_factors(
            self,
            include_labels=include_labels,
            normalize=normalize,
            format=format,
        )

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
        from ..export.factors import export_user_factors

        return export_user_factors(
            self,
            include_labels=include_labels,
            normalize=normalize,
            format=format,
        )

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

        from .. import _rusket as _rust  # type: ignore[attr-defined]

        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

        n_users = int(getattr(self, "_n_users", 0))
        user_labels = self._user_labels
        item_labels = self._item_labels if self._item_labels is not None else self.item_names
        user_map = getattr(self, "_user_map", None)
        if user_map is None and user_labels is not None:
            user_map = {lbl: idx for idx, lbl in enumerate(user_labels)}

        external_id_rec = bool(getattr(self, "_external_id_recommend", False))

        target_keys: list[tuple[Any, str]] = []
        if users is None:
            if external_id_rec and user_map is not None:
                target_keys = [(ext_u, str(ext_u)) for ext_u in user_map]
            else:
                target_keys = [
                    (
                        u_idx,
                        str(user_labels[u_idx]) if user_labels is not None and u_idx < len(user_labels) else str(u_idx),
                    )
                    for u_idx in range(n_users)
                ]
        else:
            for u in users:
                u_py = to_python_scalar(u)
                if external_id_rec and user_map is not None:
                    if u_py in user_map:
                        target_keys.append((u_py, str(u_py)))
                    elif str(u_py) in user_map:
                        target_keys.append((str(u_py), str(u_py)))
                    elif (
                        isinstance(u_py, (int, np.integer)) and not isinstance(u_py, bool) and 0 <= int(u_py) < n_users
                    ):
                        u_idx = int(u_py)
                        ext_u = user_labels[u_idx] if user_labels is not None and u_idx < len(user_labels) else u_idx
                        target_keys.append((ext_u, str(ext_u)))
                    else:
                        raise ValueError(f"Unknown user {u!r} for model with {n_users} users.")
                elif user_map is not None and u_py in user_map:
                    u_idx = int(user_map[u_py])
                    u_str = (
                        str(user_labels[u_idx]) if user_labels is not None and u_idx < len(user_labels) else str(u_idx)
                    )
                    target_keys.append((u_idx, u_str))
                elif user_map is not None and str(u_py) in user_map:
                    u_idx = int(user_map[str(u_py)])
                    u_str = (
                        str(user_labels[u_idx]) if user_labels is not None and u_idx < len(user_labels) else str(u_idx)
                    )
                    target_keys.append((u_idx, u_str))
                elif isinstance(u_py, (int, np.integer)) and not isinstance(u_py, bool) and 0 <= int(u_py) < n_users:
                    u_idx = int(u_py)
                    u_str = (
                        str(user_labels[u_idx]) if user_labels is not None and u_idx < len(user_labels) else str(u_idx)
                    )
                    target_keys.append((u_idx, u_str))
                else:
                    raise ValueError(f"Unknown user {u!r} for model with {n_users} users.")

        out_users: list[str] = []
        out_items: list[str] = []
        out_scores: list[float] = []

        for u_arg, u_str in target_keys:
            ids, scores = self.recommend_items(u_arg, n=n, exclude_seen=exclude_seen)
            for i_raw, s_raw in zip(ids, scores, strict=False):
                if external_id_rec:
                    i_str = str(to_python_scalar(i_raw))
                else:
                    i_idx = int(i_raw)
                    i_str = (
                        str(item_labels[i_idx]) if item_labels is not None and i_idx < len(item_labels) else str(i_idx)
                    )
                out_users.append(u_str)
                out_items.append(i_str)
                out_scores.append(float(s_raw))

        return _rust.make_recommendations_table(out_users, out_items, out_scores)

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
