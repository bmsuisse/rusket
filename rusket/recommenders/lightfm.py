"""LightFM — Pure-Rust hybrid user+item side-feature CF (WARP / BPR / Logistic)."""

from __future__ import annotations

import typing
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int


def _pack_feature_csr(mat: Any) -> tuple[Any, Any, Any, int]:
    import numpy as np
    from scipy import sparse as sp

    if mat is None:
        return None, None, None, 0
    csr = sp.csr_matrix(mat, dtype=np.float32)
    assert csr.shape is not None
    return (
        np.ascontiguousarray(csr.indptr, dtype=np.int64),
        np.ascontiguousarray(csr.indices, dtype=np.int32),
        np.ascontiguousarray(csr.data, dtype=np.float32),
        int(csr.shape[1]),
    )


class LightFM(ImplicitRecommender):
    """Hybrid collaborative filtering with user and item side features in pure Rust.

    Supports **WARP**, **BPR**, and **Logistic** losses with AdaGrad optimization.
    Computes folded ``(user_factors, item_factors, user_biases, item_biases)`` so
    serving, DuckDB ``recommend_table()``, and ONNX export are instant.

    Unlike legacy Cython ``lightfm``, requires zero C compiler and runs cleanly
    on Python 3.10–3.14 and NumPy 2.x.

    Parameters
    ----------
    factors : int, default=32
        Latent embedding dimension.
    loss : {"warp", "bpr", "logistic"}, default="warp"
        Training objective.
    learning_rate : float, default=0.05
        AdaGrad learning rate.
    user_alpha : float, default=0.0
        L2 regularization on user feature embeddings.
    item_alpha : float, default=0.0
        L2 regularization on item feature embeddings.
    max_sampled : int, default=10
        Maximum negative samples per positive for WARP loss.
    epochs : int, default=20
        Number of training epochs.
    seed : int, default=42
        Deterministic PRNG seed.
    """

    def __init__(
        self,
        factors: int = 32,
        loss: Literal["warp", "bpr", "logistic"] = "warp",
        learning_rate: float = 0.05,
        user_alpha: float = 0.0,
        item_alpha: float = 0.0,
        max_sampled: int = 10,
        epochs: int = 20,
        seed: int = 42,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.factors = int(factors)
        self.loss = loss
        self.learning_rate = float(learning_rate)
        self.user_alpha = float(user_alpha)
        self.item_alpha = float(item_alpha)
        self.max_sampled = int(max_sampled)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.verbose = verbose

        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._user_biases: np.ndarray | None = None
        self._item_biases: np.ndarray | None = None
        self._user_feature_embeddings: np.ndarray | None = None
        self._item_feature_embeddings: np.ndarray | None = None
        self._user_feature_biases: np.ndarray | None = None
        self._item_feature_biases: np.ndarray | None = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"LightFM(factors={self.factors}, loss={self.loss!r}, "
            f"learning_rate={self.learning_rate}, epochs={self.epochs})"
        )

    def fit(
        self,
        interactions: Any = None,
        *,
        user_features: Any = None,
        item_features: Any = None,
    ) -> LightFM:
        """Fit LightFM on a user-item interaction CSR matrix and optional sparse side features."""
        import numpy as np

        from .._internal._validation import canonicalize_csr

        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        csr = canonicalize_csr(interactions, dtype=np.float32)
        n_users, n_items = typing.cast(tuple[int, int], csr.shape)
        uf_ip, uf_ix, uf_dt, n_uf = _pack_feature_csr(user_features)
        if_ip, if_ix, if_dt, n_if = _pack_feature_csr(item_features)

        indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
        indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        data = np.ascontiguousarray(csr.data, dtype=np.float32)

        uf_m, if_m, ub, ib, ufe, ife, ufb, ifb = _rust.lightfm_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            factors=self.factors,
            loss=self.loss,
            learning_rate=self.learning_rate,
            user_alpha=self.user_alpha,
            item_alpha=self.item_alpha,
            max_sampled=self.max_sampled,
            epochs=self.epochs,
            seed=self.seed,
            uf_indptr=uf_ip,
            uf_indices=uf_ix,
            uf_data=uf_dt,
            n_user_features=n_uf,
            if_indptr=if_ip,
            if_indices=if_ix,
            if_data=if_dt,
            n_item_features=n_if,
        )
        self._user_factors = np.asarray(uf_m, dtype=np.float32)
        self._item_factors = np.asarray(if_m, dtype=np.float32)
        self._user_biases = np.asarray(ub, dtype=np.float32)
        self._item_biases = np.asarray(ib, dtype=np.float32)
        self._user_feature_embeddings = np.asarray(ufe, dtype=np.float32)
        self._item_feature_embeddings = np.asarray(ife, dtype=np.float32)
        self._user_feature_biases = np.asarray(ufb, dtype=np.float32)
        self._item_feature_biases = np.asarray(ifb, dtype=np.float32)
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True
        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-N items and scores for a known user index."""
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._user_factors is not None and self._item_factors is not None
        assert self._user_biases is not None and self._item_biases is not None
        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= self._n_users:
            raise ValueError(f"user_id {uid} out of range [0, {self._n_users}).")
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        scores = (
            self._item_factors @ self._user_factors[uid] + self._item_biases + float(self._user_biases[uid])
        ).astype(np.float32, copy=True)
        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            scores[self._fit_indices[lo:hi]] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, limit, index_dtype=np.int32)

    def recommend_cold_user(
        self,
        feature_indices: np.ndarray | list[int],
        feature_values: np.ndarray | list[float] | None = None,
        n: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score all items for an unseen cold-start user from raw side features."""
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._user_feature_embeddings is not None and self._user_feature_biases is not None
        assert self._item_factors is not None and self._item_biases is not None

        limit = ensure_nonneg_int(n, "n", negative_msg=f"n must be >= 0, got {n}")
        f_idx = np.asarray(feature_indices)
        if f_idx.ndim != 1:
            raise ValueError(f"feature_indices must be 1-D, got shape {f_idx.shape}")
        if f_idx.size > 0 and (f_idx.dtype == np.bool_ or not np.issubdtype(f_idx.dtype, np.integer)):
            raise ValueError("feature_indices must contain integer indices")
        f_idx = f_idx.astype(np.int64, copy=False)
        n_uf = self._user_feature_embeddings.shape[0]
        if f_idx.size > 0 and (int(np.min(f_idx)) < 0 or int(np.max(f_idx)) >= n_uf):
            raise ValueError(f"feature_indices out of bounds for n_user_features={n_uf}")

        if feature_values is None:
            f_val = np.ones(f_idx.size, dtype=np.float32)
        else:
            f_val = np.asarray(feature_values, dtype=np.float32)
        if f_val.ndim != 1 or f_val.size != f_idx.size:
            raise ValueError(f"feature_values shape {f_val.shape} must match feature_indices length {f_idx.size}")
        if f_val.size > 0 and not np.all(np.isfinite(f_val)):
            raise ValueError("feature_values must contain only finite values")
        if limit == 0 or self._n_items == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        u_vec = (f_val[:, None] * self._user_feature_embeddings[f_idx]).sum(axis=0)
        u_bias = float((f_val * self._user_feature_biases[f_idx]).sum())
        scores = self._item_factors @ u_vec + self._item_biases + u_bias
        return top_n_finite(scores, limit, index_dtype=np.int32)

    @property
    def user_factors(self) -> np.ndarray:
        self._require_fitted()
        assert self._user_factors is not None
        return self._user_factors

    @property
    def item_factors(self) -> np.ndarray:
        self._require_fitted()
        assert self._item_factors is not None
        return self._item_factors
