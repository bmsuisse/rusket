"""SVD (Funk SVD / Biased SGD Matrix Factorization) recommender."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender


class SVD(ImplicitRecommender):
    """Funk SVD collaborative filtering model.

    Biased matrix factorization trained with SGD:
        r̂_ui = μ + b_u + b_i + p_u · q_i

    Parameters
    ----------
    factors : int
        Number of latent factors.
    learning_rate : float
        SGD learning rate.
    regularization : float
        L2 regularisation weight.
    iterations : int
        Number of SGD epochs.
    seed : int
        Random seed for reproducibility.
    verbose : int
        Verbosity level (0 = silent, 1+ = progress).
    use_cuda : bool
        If True, use CUDA acceleration (CuPy or PyTorch) for recommendation
        scoring. Falls back to CPU if no CUDA backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.005,
        regularization: float = 0.02,
        iterations: int = 20,
        seed: int = 42,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)
        self._fitted = False
        self._user_factors = None
        self._item_factors = None
        self._user_biases = None
        self._item_biases = None
        self._user_factors_flat = None
        self._item_factors_flat = None
        self._user_biases_f32 = None
        self._item_biases_f32 = None
        self._n_users = 0
        self._n_items = 0
        self._global_mean: float = 0.0
        self._interactions = None

    def __repr__(self) -> str:
        return (
            f"SVD(factors={self.factors}, lr={self.learning_rate}, "
            f"reg={self.regularization}, iterations={self.iterations})"
        )

    def fit(self, interactions: Any = None) -> SVD:
        """Fit the model to the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix, np.ndarray, pd.DataFrame, or polars DataFrame, optional
            User-item interaction matrix with explicit ratings.
            If None, uses the matrix prepared by ``from_transactions()``.

        Returns
        -------
        self
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        if self._fitted:
            raise RuntimeError("SVD model is already fitted. Create a new instance to refit.")

        import numpy as np

        try:
            import scipy.sparse as sp
        except ImportError:
            sp = None

        csr = None

        if sp is not None and sp.issparse(interactions):
            csr = sp.csr_matrix(interactions)
        elif isinstance(interactions, np.ndarray):
            if sp is None:
                raise ImportError("scipy is required to convert dense arrays.")
            csr = sp.csr_matrix(interactions)
        else:
            # Try pandas or polars DataFrame
            try:
                from rusket._internal._dependencies import import_optional_dependency

                pd = import_optional_dependency("pandas")
            except ImportError:
                pd = None
            try:
                from rusket._internal._dependencies import import_optional_dependency

                pl = import_optional_dependency("polars")
            except ImportError:
                pl = None

            if pd is not None and isinstance(interactions, pd.DataFrame):
                if sp is None:
                    raise ImportError("scipy is required to convert DataFrames.")
                csr = sp.csr_matrix(
                    (
                        interactions.iloc[:, 2].values.astype(np.float32),
                        (
                            interactions.iloc[:, 0].values.astype(np.int32),
                            interactions.iloc[:, 1].values.astype(np.int32),
                        ),
                    )
                )
            elif pl is not None and isinstance(interactions, pl.DataFrame):
                if sp is None:
                    raise ImportError("scipy is required to convert DataFrames.")
                cols = interactions.columns
                csr = sp.csr_matrix(
                    (
                        interactions[cols[2]].to_numpy().astype(np.float32),
                        (
                            interactions[cols[0]].to_numpy().astype(np.int32),
                            interactions[cols[1]].to_numpy().astype(np.int32),
                        ),
                    )
                )

            if csr is None:
                raise TypeError(f"Cannot convert {type(interactions).__name__} to CSR matrix.")

        csr = csr.astype(np.float32)
        assert csr.shape is not None
        n_users, n_items = csr.shape

        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        uf, itf, ub, ib, gm = _rust.svd_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.learning_rate,
            self.regularization,
            self.iterations,
            self.seed,
            self.verbose > 0,
        )

        self._user_factors = np.asarray(uf, dtype=np.float32)
        self._item_factors = np.asarray(itf, dtype=np.float32)
        self._user_biases = np.asarray(ub, dtype=np.float32)
        self._item_biases = np.asarray(ib, dtype=np.float32)
        self._user_factors_flat = np.ascontiguousarray(self._user_factors.ravel(), dtype=np.float32)
        self._item_factors_flat = np.ascontiguousarray(self._item_factors.ravel(), dtype=np.float32)
        self._user_biases_f32 = np.ascontiguousarray(self._user_biases, dtype=np.float32)
        self._item_biases_f32 = np.ascontiguousarray(self._item_biases, dtype=np.float32)
        self._n_users = n_users
        self._n_items = n_items
        self._global_mean = gm
        self._interactions = csr
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fitted = True
        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user.

        Parameters
        ----------
        user_id : int
            User index.
        n : int
            Number of items to recommend.
        exclude_seen : bool
            Whether to filter already-seen items.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (item_ids, scores)
        """
        self._check_fitted()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        import numpy as np

        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                scores = gpu_score_user(
                    self._user_factors[user_id],  # type: ignore
                    self._item_factors,  # type: ignore
                    backend,
                    lib,
                )
                scores = scores + self._global_mean + self._user_biases[user_id] + self._item_biases  # type: ignore
                if exclude_seen:
                    interactions = getattr(self, "_interactions", None)
                    fit_indptr = getattr(self, "_fit_indptr", None)
                    fit_indices = getattr(self, "_fit_indices", None)
                    if interactions is not None:
                        indptr = interactions.indptr
                        seen = interactions.indices[indptr[user_id] : indptr[user_id + 1]]
                        scores[seen] = -np.inf
                    elif fit_indptr is not None and fit_indices is not None:
                        seen = fit_indices[fit_indptr[user_id] : fit_indptr[user_id + 1]]
                        scores[seen] = -np.inf
                if active_mask is not None:
                    scores[~active_mask] = -np.inf
                from .._internal._validation import top_n_finite

                return top_n_finite(scores, n, index_dtype=np.int32)

        interactions = getattr(self, "_interactions", None)
        fit_indptr = getattr(self, "_fit_indptr", None)
        fit_indices = getattr(self, "_fit_indices", None)
        if exclude_seen and interactions is not None:
            indptr = np.asarray(interactions.indptr, dtype=np.int64)
            indices = np.asarray(interactions.indices, dtype=np.int32)
        elif exclude_seen and fit_indptr is not None and fit_indices is not None:
            indptr = np.asarray(fit_indptr, dtype=np.int64)
            indices = np.asarray(fit_indices, dtype=np.int32)
        else:
            indptr = None
            indices = None

        ids, scores = _rust.svd_recommend_items(  # type: ignore[call-arg]
            self._user_factors_flat,  # type: ignore
            self._item_factors_flat,  # type: ignore
            self._user_biases_f32,  # type: ignore
            self._item_biases_f32,  # type: ignore
            self._global_mean,
            user_id,
            n,
            indptr,
            indices,
            active_mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the rating for a user-item pair.

        Parameters
        ----------
        user_id : int
            User index.
        item_id : int
            Item index.

        Returns
        -------
        float
            Predicted rating.
        """
        self._check_fitted()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if item_id < 0 or item_id >= self._n_items:
            raise ValueError(f"item_id {item_id} is out of bounds for model with {self._n_items} items.")
        import numpy as np

        pu = self._user_factors[user_id]  # type: ignore
        qi = self._item_factors[item_id]  # type: ignore
        bu = self._user_biases[user_id]  # type: ignore
        bi = self._item_biases[item_id]  # type: ignore
        return float(self._global_mean + bu + bi + np.dot(pu, qi))

    def batch_recommend(
        self,
        n: int = 10,
        exclude_seen: bool = True,
        format: str = "polars",
        *,
        active_items: Any | None = None,
    ) -> Any:
        """Top-N items for all users efficiently computed in parallel.

        Parameters
        ----------
        n : int
            Number of items per user.
        exclude_seen : bool
            Whether to filter already-seen items.
        format : str
            Output format: "polars" or "pandas".
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        DataFrame
            A DataFrame with columns ``user_id``, ``item_id``, and ``score``.
        """
        self._check_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        import numpy as np

        active_mask = self._resolve_active_mask(active_items)
        interactions = getattr(self, "_interactions", None)
        fit_indptr = getattr(self, "_fit_indptr", None)
        fit_indices = getattr(self, "_fit_indices", None)
        if exclude_seen and interactions is not None:
            indptr = np.asarray(interactions.indptr, dtype=np.int64)
            indices = np.asarray(interactions.indices, dtype=np.int32)
        elif exclude_seen and fit_indptr is not None and fit_indices is not None:
            indptr = np.asarray(fit_indptr, dtype=np.int64)
            indices = np.asarray(fit_indices, dtype=np.int32)
        else:
            n_users = self._user_factors.shape[0]  # type: ignore
            indptr = np.zeros(n_users + 1, dtype=np.int64)
            indices = np.array([], dtype=np.int32)

        if active_mask is None:
            u_ids, i_ids, scores = _rust.svd_recommend_all(
                self._user_factors_flat,  # type: ignore
                self._item_factors_flat,  # type: ignore
                self._user_biases_f32,  # type: ignore
                self._item_biases_f32,  # type: ignore
                self._global_mean,
                n,
                indptr,
                indices,
            )
            u_arr = np.asarray(u_ids)
            i_arr = np.asarray(i_ids)
            s_arr = np.asarray(scores)
        elif n == 0 or not np.any(active_mask):
            u_arr = np.empty(0, dtype=np.int32)
            i_arr = np.empty(0, dtype=np.int32)
            s_arr = np.empty(0, dtype=np.float32)
        else:
            u_parts: list[np.ndarray] = []
            i_parts: list[np.ndarray] = []
            s_parts: list[np.ndarray] = []
            for uid in range(self._n_users):
                ids_u, scores_u = _rust.svd_recommend_items(  # type: ignore[call-arg]
                    self._user_factors_flat,  # type: ignore
                    self._item_factors_flat,  # type: ignore
                    self._user_biases_f32,  # type: ignore
                    self._item_biases_f32,  # type: ignore
                    self._global_mean,
                    uid,
                    n,
                    indptr,
                    indices,
                    active_mask,
                )
                if len(ids_u) > 0:
                    u_parts.append(np.full(len(ids_u), uid, dtype=np.int32))
                    i_parts.append(np.asarray(ids_u, dtype=np.int32))
                    s_parts.append(np.asarray(scores_u, dtype=np.float32))
            if u_parts:
                u_arr = np.concatenate(u_parts)
                i_arr = np.concatenate(i_parts)
                s_arr = np.concatenate(s_parts)
            else:
                u_arr = np.empty(0, dtype=np.int32)
                i_arr = np.empty(0, dtype=np.int32)
                s_arr = np.empty(0, dtype=np.float32)
        user_labels = getattr(self, "_user_labels", None)
        item_labels = getattr(self, "_item_labels", None)
        has_u_labels = user_labels is not None and len(user_labels) == self._n_users
        has_i_labels = item_labels is not None and len(item_labels) == self._n_items

        if format == "polars":
            try:
                from rusket._internal._dependencies import import_optional_dependency

                pl = import_optional_dependency("polars")

                df_pl = pl.DataFrame({"user_id": u_arr, "item_id": i_arr, "score": s_arr})
                if has_u_labels and user_labels is not None:
                    df_pl = df_pl.with_columns(pl.col("user_id").replace_strict(dict(enumerate(user_labels))))
                if has_i_labels and item_labels is not None:
                    df_pl = df_pl.with_columns(pl.col("item_id").replace_strict(dict(enumerate(item_labels))))
                return df_pl
            except ImportError:
                pass

        from rusket._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")

        user_out: Any = (
            np.asarray(user_labels, dtype=object)[u_arr] if has_u_labels and user_labels is not None else u_arr
        )
        item_out: Any = (
            np.asarray(item_labels, dtype=object)[i_arr] if has_i_labels and item_labels is not None else i_arr
        )
        return pd.DataFrame({"user_id": user_out, "item_id": item_out, "score": s_arr})

    def recommend_users(self, item_id: int, n: int = 10) -> tuple[Any, Any]:
        """Top-N users for an item."""
        self._check_fitted()
        if item_id < 0 or item_id >= self._n_items:
            raise ValueError(f"item_id {item_id} is out of bounds for model with {self._n_items} items.")

        return _rust.svd_recommend_users(
            self._user_factors_flat,  # type: ignore
            self._item_factors_flat,  # type: ignore
            self._user_biases_f32,  # type: ignore
            self._item_biases_f32,  # type: ignore
            self._global_mean,
            item_id,
            n,
        )

    @property
    def user_factors(self):
        """User factor matrix (n_users, factors)."""
        self._check_fitted()
        return self._user_factors

    @property
    def item_factors(self):
        """Item factor matrix (n_items, factors)."""
        self._check_fitted()
        return self._item_factors

    @property
    def user_biases(self):
        """User bias vector (n_users,)."""
        self._check_fitted()
        return self._user_biases

    @property
    def item_biases(self):
        """Item bias vector (n_items,)."""
        self._check_fitted()
        return self._item_biases

    @property
    def global_mean(self) -> float:
        """Global mean rating from training data."""
        self._check_fitted()
        return self._global_mean

    @property
    def fitted(self) -> bool:
        """Whether the model has been fitted."""
        return self._fitted

    @fitted.setter
    def fitted(self, value: bool) -> None:
        self._fitted = bool(value)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
