"""ALS (Alternating Least Squares) collaborative filtering recommender."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from .. import _rusket as _rust
from ..model import ImplicitRecommender


def _to_csr_f32(matrix: Any, label: str = "interactions") -> Any:
    import numpy as np
    from scipy import sparse as sp

    from .._internal._validation import canonicalize_csr

    if sp.issparse(matrix):
        return canonicalize_csr(matrix, dtype=np.float32)
    if isinstance(matrix, np.ndarray):
        return sp.csr_matrix(matrix.astype(np.float32))
    raise TypeError(f"Expected scipy sparse matrix or numpy array for {label}, got {type(matrix)}")


def _compute_popularity_weights(indices: np.ndarray, n_items: int, scheme: str) -> np.ndarray:
    import numpy as np

    freq = np.bincount(indices, minlength=n_items).astype(np.float64)
    freq /= max(float(freq.sum()), 1.0)
    if scheme == "sqrt":
        weights = np.sqrt(freq).astype(np.float32)
    elif scheme == "log":
        weights = np.log1p(freq * n_items).astype(np.float32)
        weights /= max(float(np.max(weights)), 1e-9)
    elif scheme == "linear":
        weights = freq.astype(np.float32)
    else:
        raise ValueError(f"Unknown popularity_weighting: '{scheme}'. Must be one of: 'none', 'sqrt', 'log', 'linear'.")
    return np.maximum(weights, 1e-6)


class ALS(ImplicitRecommender):
    """Implicit ALS collaborative filtering model.

    Parameters
    ----------
    factors : int
        Number of latent factors.
    regularization : float
        L2 regularisation weight.
    alpha : float
        Confidence scaling: ``confidence = 1 + alpha * r``.
    iterations : int
        Number of ALS outer iterations.
    seed : int
        Random seed.
    cg_iters : int, optional
        Conjugate Gradient iterations per user/item solve (ignored when
        ``use_cholesky=True``). Defaults to ``5``.

        Each outer iteration warm-starts CG from the previous iteration's
        factors, so only a few inner steps are needed to track the moving
        solution. Measured on 3.8M real interactions (38k users x 47k items,
        factors=256, 15 outer iterations), NDCG@10 by ``cg_iters``: 3 -> .0696,
        5 -> .0721, 8 -> .0717, 15 -> .0716, i.e. converged by 5 and flat after
        it; the same holds at factors 32/64/128. Raising it only costs time.

    use_cholesky : bool
        Use a direct Cholesky solve instead of iterative CG. Exact solution;
        faster when users have many interactions relative to ``factors``.
    use_eals : bool
        Use element-wise ALS (eALS). Usually faster than Cholesky/CG and less memory intensive.
    eals_iters : int
        Number of inner iterations for eALS (default 1).
    anderson_m : int
        History window for **Anderson Acceleration** of the outer ALS loop
        (default 0 = disabled).  Recommended value: **5**.

        ALS is a fixed-point iteration ``(U,V) → F(U,V)``.  Anderson mixing
        extrapolates over the last ``m`` residuals to reach the fixed point
        faster, typically reducing the number of outer iterations by 30–50 %
        at identical recommendation quality::

            # Baseline: 15 iterations
            model = ALS(iterations=15, cg_iters=3)

            # Anderson-accelerated: 10 iterations, ~2.5× faster, same quality
            model = ALS(iterations=10, cg_iters=3, anderson_m=5)

        Memory overhead: ``m`` copies of the full ``(U ∥ V)`` matrix
        (~57 MB per copy at 25M ratings, k=64).
    popularity_weighting : str
        Weighting scheme for missing data in **eALS**. Items that are frequently
        interacted-with provide stronger negative signals when *not* chosen.
        Options: ``"none"`` (uniform, default), ``"sqrt"``, ``"log"``, ``"linear"``.
        Only used when ``use_eals=True``.
    use_biases : bool
        If True, learn global bias (μ), user biases (b_u), and item biases (b_i)
        so that prediction becomes ``μ + b_u + b_i + w_u · h_i``.
    alpha_view : float
        Confidence scaling for **view** interactions in VALS mode.
        Pass ``view_matrix`` to ``fit()`` to enable. Default 10.0.
    view_target : float
        Target value for view interactions (between 0.0 and 1.0).
        Purchases always target 1.0. Default 0.5.
    use_cuda : bool
        If True, use CUDA acceleration (CuPy or PyTorch) for batch
        recommendation. Falls back to CPU if no CUDA backend found.
        Default False.

    Examples
    --------
    Fold in a new user without retraining the entire model matrix:

    >>> import rusket
    >>> import numpy as np
    >>> from scipy.sparse import csr_matrix
    >>> # Fit model on some data
    >>> model = rusket.ALS(factors=8).fit(csr_matrix(np.random.randint(0, 2, size=(10, 20))))
    >>> # New user interacts with items 3, 5, and 12
    >>> latent_factors = model.recalculate_user([3, 5, 12])
    >>> # `latent_factors` is a 1D array of length `factors=8`
    """

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.01,
        alpha: float = 40.0,
        iterations: int = 15,
        seed: int = 42,
        verbose: int = 0,
        cg_iters: int | None = None,
        use_cholesky: bool = False,
        use_eals: bool = False,
        eals_iters: int = 1,
        anderson_m: int = 0,
        popularity_weighting: str = "none",
        use_biases: bool = False,
        alpha_view: float = 10.0,
        view_target: float = 0.5,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_cuda = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.factors = factors
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        self.cg_iters = 5 if cg_iters is None else cg_iters
        self.use_cholesky = use_cholesky
        self.use_eals = use_eals
        self.eals_iters = eals_iters
        self.anderson_m = anderson_m
        self.popularity_weighting = popularity_weighting
        self.use_biases = use_biases
        self.alpha_view = float(alpha_view)
        self.view_target = float(view_target)
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved_cuda)
        self._user_factors: Any = None
        self._item_factors: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._item_pop_weights: Any = None
        self._global_bias: float = 0.0
        self._user_biases: Any = None
        self._item_biases: Any = None
        self._user_labels: list[Any] | None = None
        self._item_labels: list[Any] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"ALS(factors={self.factors}, regularization={self.regularization}, "
            f"alpha={self.alpha}, iterations={self.iterations})"
        )

    def _require_ready(self) -> None:
        if self._user_factors is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")

    def fit(self, interactions: Any = None, *, view_matrix: Any = None) -> ALS:
        """Fit the model to the user-item interaction matrix.

        Parameters
        ----------
        interactions : sparse matrix or numpy array, optional
            If None, uses the matrix prepared by ``from_transactions()``.
        view_matrix : sparse matrix or numpy array, optional
            Optional view/browse interaction matrix (same shape as ``interactions``).
            When provided, enables **VALS** mode: views are treated as weaker
            positive signals with confidence ``alpha_view`` targeting ``view_target``.

        Raises
        ------
        RuntimeError
            If the model is already fitted. Create a new instance to refit.
        TypeError
            If the input matrix is not a recognizable sparse matrix or numpy array.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        import numpy as np
        from scipy import sparse as sp

        from .._internal._validation import canonicalize_csr

        csr = _to_csr_f32(interactions, "interactions")

        if view_matrix is not None:
            if sp.issparse(view_matrix):
                views = sp.csr_matrix(view_matrix, dtype=np.float32)
            elif isinstance(view_matrix, np.ndarray):
                views = sp.csr_matrix(view_matrix.astype(np.float32))
            else:
                raise TypeError(f"Expected sparse matrix or ndarray for view_matrix, got {type(view_matrix)}")
            if views.shape != csr.shape:
                raise ValueError(f"view_matrix shape {views.shape} != interactions shape {csr.shape}")
            # Encode non-purchased views with scaled confidence between 1 and 1 + alpha.
            view_only = views - views.multiply(csr.astype(bool))
            view_only.eliminate_zeros()
            if view_only.nnz > 0:
                view_only.data[:] = (self.alpha_view * self.view_target) / max(self.alpha, 1e-9)
                csr = csr + view_only
                csr.sum_duplicates()

        csr = canonicalize_csr(csr, dtype=np.float32)
        n_users, n_items = int(csr.shape[0]), int(csr.shape[1])
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        pop_weights = (
            _compute_popularity_weights(indices, n_items, self.popularity_weighting)
            if self.use_eals and self.popularity_weighting != "none"
            else None
        )

        uf, itf, gb, ub, ib = _rust.als_fit_implicit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.regularization,
            self.alpha,
            self.iterations,
            self.seed,
            bool(self.verbose),
            self.cg_iters,
            self.use_cholesky,
            self.anderson_m,
            self.use_eals,
            self.eals_iters,
            pop_weights,
            self.use_biases,
        )
        self._user_factors = uf
        self._item_factors = itf
        self._global_bias = gb
        self._user_biases = ub
        self._item_biases = ib
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._item_pop_weights = pop_weights
        self.fitted = True
        return self

    def recalculate_user(self, user_items: Any) -> np.ndarray:
        """Calculate the latent factors for a new or existing user given their interacted items.

        Parameters
        ----------
        user_items : list of int or 1D array-like
            The item indices the user has interacted with. If the model was fitted
            using a DataFrame with item names, these should be the mapped item indices
            from 0 to n_items - 1.

            Note: Confidence values for interactions are currently treated as 1.

        Returns
        -------
        ndarray
            A 1D numpy array of shape (factors,) containing the user's latent factors.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If any item index is out of bounds.
        """
        import numpy as np

        self._require_ready()
        indices = np.asarray(user_items, dtype=np.int32)
        if indices.size > 0 and (int(indices.min()) < 0 or int(indices.max()) >= self._n_items):
            raise ValueError(f"Item indices must be between 0 and {self._n_items - 1}")
        data = np.ones_like(indices, dtype=np.float32)
        return _rust.als_recalculate_user(
            self._item_factors,
            indices,
            data,
            self.regularization,
            self.alpha,
            self.cg_iters,
            self.use_cholesky,
            self.use_eals,
            self.eals_iters,
            self._item_pop_weights,
        )

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user. Set exclude_seen=False to include already-seen items."""
        import numpy as np

        self._require_ready()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        mask = self._resolve_active_mask(active_items)
        if n == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                scores = gpu_score_user(self._user_factors[user_id], self._item_factors, backend, lib)
                if self._user_biases is not None and self._item_biases is not None:
                    scores = scores + self._global_bias + self._user_biases[user_id] + self._item_biases
                if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
                    lo, hi = int(self._fit_indptr[user_id]), int(self._fit_indptr[user_id + 1])
                    scores[self._fit_indices[lo:hi]] = -np.inf
                if mask is not None:
                    scores[~mask] = -np.inf
                from .._internal._validation import top_n_finite

                return top_n_finite(scores, n, index_dtype=np.int32)

        use_exc = exclude_seen and self._fit_indptr is not None and self._fit_indices is not None
        ids, scores = _rust.als_recommend_items(
            self._user_factors,
            self._item_factors,
            user_id,
            n,
            self._fit_indptr if use_exc else None,
            self._fit_indices if use_exc else None,
            self._global_bias,
            self._user_biases,
            self._item_biases,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    @classmethod
    def from_factors(
        cls,
        user_factors: Any,
        item_factors: Any,
        *,
        user_labels: Any = None,
        item_labels: Any = None,
        global_bias: float = 0.0,
        user_biases: Any = None,
        item_biases: Any = None,
    ) -> ALS:
        """Build a scoring-only ALS from factor matrices computed elsewhere.

        Training and scoring are often separate jobs: one fits the model and
        persists the factors (a Delta table, a feature store, a parquet file),
        another loads them later to score. Without this, that second job has
        no way to reach :meth:`batch_recommend` and ends up re-implementing
        the blocked top-N in Python.

        The returned model supports scoring (``batch_recommend``,
        ``recommend_items``, ``similar_items``) but not ``fit`` -- there is no
        interaction matrix behind it, so pass ``exclude=`` to
        ``batch_recommend`` if items need suppressing.

        Parameters
        ----------
        user_factors, item_factors : array-like
            ``(n_users, factors)`` and ``(n_items, factors)``, row-major.
        user_labels, item_labels : array-like, optional
            External ids, so results come back in the caller's id space
            instead of internal indices.
        global_bias, user_biases, item_biases : optional
            Bias terms, if the original model was fitted with them.

        Examples
        --------
        >>> model = ALS.from_factors(u, i, user_labels=customer_sks, item_labels=article_sks)
        >>> model.batch_recommend(n=20, exclude=already_bought, format="pandas")
        """
        import numpy as np

        uf = np.ascontiguousarray(user_factors, dtype=np.float32)
        itf = np.ascontiguousarray(item_factors, dtype=np.float32)
        if uf.ndim != 2 or itf.ndim != 2:
            raise ValueError("user_factors and item_factors must both be 2-D")
        if uf.shape[1] != itf.shape[1]:
            raise ValueError(
                f"factor dimension mismatch: user_factors has {uf.shape[1]}, item_factors has {itf.shape[1]}"
            )

        n_users, n_items = int(uf.shape[0]), int(itf.shape[0])
        ub = None if user_biases is None else np.ascontiguousarray(user_biases, dtype=np.float32)
        ib = None if item_biases is None else np.ascontiguousarray(item_biases, dtype=np.float32)
        if ub is not None and ub.shape != (n_users,):
            raise ValueError(f"user_biases shape {ub.shape} != expected ({n_users},)")
        if ib is not None and ib.shape != (n_items,):
            raise ValueError(f"item_biases shape {ib.shape} != expected ({n_items},)")

        model = cls(factors=int(uf.shape[1]))
        model._user_factors = uf
        model._item_factors = itf
        model._n_users = n_users
        model._n_items = n_items
        model._global_bias = float(global_bias)
        model._user_biases = ub
        model._item_biases = ib
        for attr, labels, expected in (
            ("_user_labels", user_labels, n_users),
            ("_item_labels", item_labels, n_items),
        ):
            if labels is None:
                continue
            seq = list(labels)
            if len(seq) != expected:
                raise ValueError(f"{attr[1:]} has {len(seq)} entries but there are {expected} rows")
            setattr(model, attr, seq)
        model.fitted = True
        return model

    def _resolve_batch_exclude(self, exclude: Any, exclude_seen: bool) -> tuple[np.ndarray, np.ndarray]:
        import numpy as np

        if exclude is not None:
            from scipy import sparse as sp

            exc = exclude if sp.isspmatrix_csr(exclude) else sp.csr_matrix(exclude)
            if exc.shape != (self._n_users, self._n_items):
                raise ValueError(f"exclude must have shape ({self._n_users}, {self._n_items}), got {exc.shape}")
            return np.asarray(exc.indptr, dtype=np.int64), np.asarray(exc.indices, dtype=np.int32)
        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            return self._fit_indptr, self._fit_indices
        return np.zeros(self._n_users + 1, dtype=np.int64), np.empty(0, dtype=np.int32)

    def batch_recommend(
        self,
        n: int = 10,
        exclude_seen: bool = True,
        format: Literal["pandas", "polars", "spark"] = "polars",
        exclude: Any = None,
        *,
        active_items: Any | None = None,
    ) -> Any:
        """Top-N items for all users efficiently computed in parallel.

        Parameters
        ----------
        n : int, default=10
            The number of items to recommend per user.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with
            during training.
        format : str, default="polars"
            The DataFrame format to return. One of "pandas", "polars", or "spark".
        exclude : sparse matrix, optional
            Explicit ``(n_users, n_items)`` mask of items to exclude per user,
            in internal index space. Use this when the set to suppress is not
            the training matrix -- e.g. scoring cross-sell potential against
            "everything this customer has ever bought or been quoted", which is
            a wider set than what the model was fitted on. Takes precedence
            over ``exclude_seen``.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        DataFrame
            A DataFrame with columns `user_id`, `item_id`, and `score`.
        """
        import numpy as np

        from .._internal._dependencies import import_optional_dependency

        self._require_ready()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        if format not in ("pandas", "polars", "spark"):
            raise ValueError(f"Unknown format: {format}")

        mask = self._resolve_active_mask(active_items)
        exc_ip, exc_ix = self._resolve_batch_exclude(exclude, exclude_seen)

        if mask is None:
            raw_u, raw_i, raw_s = _rust.als_recommend_all(
                self._user_factors,
                self._item_factors,
                n,
                exc_ip,
                exc_ix,
                self._global_bias,
                self._user_biases,
                self._item_biases,
            )
            u_arr, i_arr, s_arr = np.asarray(raw_u), np.asarray(raw_i), np.asarray(raw_s)
        elif n == 0 or not np.any(mask):
            u_arr = np.empty(0, dtype=np.int32)
            i_arr = np.empty(0, dtype=np.int32)
            s_arr = np.empty(0, dtype=np.float32)
        else:
            u_chunks: list[np.ndarray] = []
            i_chunks: list[np.ndarray] = []
            s_chunks: list[np.ndarray] = []
            for uid in range(self._n_users):
                ids_u, sc_u = _rust.als_recommend_items(
                    self._user_factors,
                    self._item_factors,
                    uid,
                    n,
                    exc_ip,
                    exc_ix,
                    self._global_bias,
                    self._user_biases,
                    self._item_biases,
                    mask,
                )
                if len(ids_u) > 0:
                    u_chunks.append(np.full(len(ids_u), uid, dtype=np.int32))
                    i_chunks.append(np.asarray(ids_u, dtype=np.int32))
                    s_chunks.append(np.asarray(sc_u, dtype=np.float32))
            if u_chunks:
                u_arr = np.concatenate(u_chunks)
                i_arr = np.concatenate(i_chunks)
                s_arr = np.concatenate(s_chunks)
            else:
                u_arr = np.empty(0, dtype=np.int32)
                i_arr = np.empty(0, dtype=np.int32)
                s_arr = np.empty(0, dtype=np.float32)

        if format == "pandas":
            pd = import_optional_dependency("pandas")
            u_out: np.ndarray = (
                np.asarray(self._user_labels, dtype=object)[u_arr]
                if self._user_labels is not None and len(self._user_labels) == self._n_users
                else u_arr
            )
            i_out: np.ndarray = (
                np.asarray(self._item_labels, dtype=object)[i_arr]
                if self._item_labels is not None and len(self._item_labels) == self._n_items
                else i_arr
            )
            return pd.DataFrame({"user_id": u_out, "item_id": i_out, "score": s_arr})

        pl = import_optional_dependency("polars")
        df = pl.DataFrame({"user_id": u_arr, "item_id": i_arr, "score": s_arr})
        if self._user_labels is not None and len(self._user_labels) == self._n_users:
            u_map = dict(enumerate(self._user_labels))
            df = df.with_columns(pl.col("user_id").replace_strict(u_map, default=pl.col("user_id")).alias("user_id"))
        if self._item_labels is not None and len(self._item_labels) == self._n_items:
            i_map = dict(enumerate(self._item_labels))
            df = df.with_columns(pl.col("item_id").replace_strict(i_map, default=pl.col("item_id")).alias("item_id"))
        if format == "polars":
            return df

        pyspark_sql = import_optional_dependency("pyspark.sql", "pyspark")
        spark = pyspark_sql.SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("No active SparkSession found. Initialize Spark first.")
        return spark.createDataFrame(df.to_pandas())

    def recommend_users(self, item_id: int, n: int = 10) -> tuple[Any, Any]:
        """Top-N users for an item."""
        import numpy as np

        self._require_ready()
        if item_id < 0 or item_id >= self._n_items:
            raise ValueError(f"item_id {item_id} is out of bounds for model with {self._n_items} items.")
        ids, scores = _rust.als_recommend_users(
            self._user_factors,
            self._item_factors,
            item_id,
            n,
            self._global_bias,
            self._user_biases,
            self._item_biases,
        )
        return np.asarray(ids), np.asarray(scores)

    @property
    def user_factors(self) -> Any:
        """User factor matrix (n_users, factors)."""
        self._require_ready()
        return self._user_factors

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors)."""
        self._require_ready()
        return self._item_factors

    @property
    def global_bias(self) -> float:
        """Global bias μ (scalar). Zero when use_biases=False."""
        self._require_ready()
        return self._global_bias

    @property
    def user_biases(self) -> Any:
        """User bias vector b_u (n_users,). Zeros when use_biases=False."""
        self._require_ready()
        return self._user_biases

    @property
    def item_biases(self) -> Any:
        """Item bias vector b_i (n_items,). Zeros when use_biases=False."""
        self._require_ready()
        return self._item_biases

    def build_ann_index(
        self,
        backend: str = "native",
        index_type: str = "hnsw",
        **kwargs: Any,
    ) -> Any:
        """Build an Approximate Nearest Neighbor index from item factors.

        Parameters
        ----------
        backend : str
            ``"native"`` uses the built-in Rust random-projection forest
            (:class:`~rusket.ApproximateNearestNeighbors`).
            ``"faiss"`` uses FAISS (requires ``pip install faiss-cpu``).
        index_type : str
            For ``"faiss"`` backend: ``"flat"``, ``"hnsw"``, ``"ivfflat"``, ``"ivfpq"``.
            Ignored for ``"native"`` backend.
        **kwargs
            Additional arguments passed to the index builder.

        Returns
        -------
        index
            A fitted ANN index with a ``query()`` / ``kneighbors()`` method.
        """
        self._require_ready()
        if backend == "native":
            from ..export.ann import ApproximateNearestNeighbors

            idx = ApproximateNearestNeighbors(
                n_trees=kwargs.pop("n_trees", 10),
                leaf_size=kwargs.pop("leaf_size", 30),
                seed=kwargs.pop("seed", 42),
            )
            return idx.fit(self._item_factors)
        if backend == "faiss":
            from ..export.faiss_ann import FAISSIndex

            return FAISSIndex(index_type=index_type, **kwargs).build(self._item_factors)
        raise ValueError(f"Unknown backend: '{backend}'. Must be 'native' or 'faiss'.")


class eALS(ALS):
    """Element-wise ALS (eALS) collaborative filtering model.

    A convenience wrapper around :class:`ALS` that sets ``use_eals=True`` by default.
    eALS updates latent factors element-by-element rather than block-wise, which
    is often faster and less memory-intensive for implicit datasets while yielding
    comparable or better recommendation quality.

    Parameters
    ----------
    factors : int
        Number of latent factors.
    regularization : float
        L2 regularisation weight.
    alpha : float
        Confidence scaling: ``confidence = 1 + alpha * r``.
    iterations : int
        Number of ALS outer iterations.
    seed : int
        Random seed.
    eals_iters : int
        Number of inner iterations for eALS (default 1).
    **kwargs
        Additional arguments passed to :class:`ALS`.
    """

    def __init__(self, *args: Any, use_eals: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, use_eals=use_eals, **kwargs)

    def __repr__(self) -> str:
        return (
            f"eALS(factors={self.factors}, regularization={self.regularization}, "
            f"alpha={self.alpha}, iterations={self.iterations}, eals_iters={self.eals_iters})"
        )
