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

    def similar_items(self, item_id: int, n: int = 5) -> tuple[Any, Any]:
        """Find the most similar items to a given item ID.

        Computes cosine similarity between the specified item's latent vector
        and all other item vectors in the ``item_factors`` matrix.

        Parameters
        ----------
        item_id : int
            The internal integer index of the target item.
        n : int, default=5
            Number of most similar items to return.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, cosine_similarities)`` sorted in descending order.
        """
        from .._internal.similarity import similar_items

        return similar_items(self, item_id, n)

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
