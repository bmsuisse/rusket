"""Factorizing Personalized Markov Chains (FPMC) for Sequential Recommendation."""

from __future__ import annotations

from typing import Any

from ..model import SequentialRecommender
from ._common import ensure_fitted, resolve_seed, to_pandas_frame


def _topk_finite(scores: Any, n: int) -> tuple[Any, Any]:
    import numpy as np

    k = min(n, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    ranked = top_idx[np.argsort(scores[top_idx])[::-1]]
    ranked = ranked[np.isfinite(scores[ranked])]
    return ranked, scores[ranked]


class FPMC(SequentialRecommender):
    """Factorizing Personalized Markov Chains (FPMC) model for sequential recommendation.

    FPMC combines Matrix Factorization (modeling user preferences) and Markov Chains
    (modeling sequential transitions between items). It is highly effective for tasks
    where both personal taste and sequential behavior matter (e.g., next-basket delivery).

    Parameters
    ----------
    factors : int
        Number of latent factors (default: 64).
    learning_rate : float
        SGD learning rate (default: 0.05).
    regularization : float
        L2 regularization weight (default: 0.01).
    iterations : int
        Number of passes over the transitions (default: 150).
    seed : int
        Random seed for sampling (default: 42).
    verbose : bool
        Whether to print training progress (default: False).
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.05,
        regularization: float = 0.01,
        iterations: int = 150,
        seed: int = 42,
        time_aware: bool = False,
        max_time_steps: int = 256,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        cuda_opt = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        from .._internal._config import _resolve_cuda

        self.factors = factors
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.iterations = iterations
        self.seed = seed
        self.time_aware = time_aware
        self.max_time_steps = max_time_steps
        self.verbose = verbose
        self.use_cuda = _resolve_cuda(cuda_opt)

        self._vu: Any = None
        self._viu: Any = None
        self._vil: Any = None
        self._vli: Any = None
        self._vtime: Any = None

        self._user_last_items: dict[int, int] = {}
        self._user_seen_items: dict[int, Any] = {}
        self._user_last_timestamps: dict[int, int] | None = {} if time_aware else None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: dict[int, Any] = {}
        self._pending_sequences: list[list[int]] | None = None
        self._pending_timestamps: list[list[int]] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"FPMC(factors={self.factors}, learning_rate={self.learning_rate}, "
            f"regularization={self.regularization}, iterations={self.iterations})"
        )

    def fit(
        self,
        sequences: list[list[int]] | None = None,
        timestamps: list[list[int]] | None = None,
        n_items: int | None = None,
    ) -> FPMC:
        """Fit the FPMC model to a list of sequential interactions.

        Parameters
        ----------
        sequences : list of list of int, optional
            List of item sequences, where each sequence belongs to a unique user.
            Users are assigned IDs from 0 to len(sequences)-1.
            If None, uses data prepared by ``from_transactions()``.
        timestamps : list of list of int, optional
            Corresponding unix timestamps for sequences if time_aware is True.
        n_items : int | None
            Maximum number of items. If None, it is inferred from data.
        """
        if sequences is None:
            sequences = getattr(self, "_pending_sequences", None)
            timestamps = getattr(self, "_pending_timestamps", None)
            if sequences is None:
                raise ValueError("No sequences provided. Pass sequences or use from_transactions() first.")
        if self.fitted:
            raise RuntimeError("Model is already fitted.")
        if not isinstance(sequences, list) or not all(isinstance(row, list) for row in sequences):
            raise TypeError("Expected a list of lists of integers representing sequences.")

        import numpy as np

        self._n_users = len(sequences)
        min_item = min((min(row) for row in sequences if row), default=0)
        if min_item < 0:
            raise ValueError(f"Item IDs must be non-negative, got {min_item}.")
        max_item = max((max(row) for row in sequences if row), default=-1)
        self._n_items = max_item + 1 if n_items is None else n_items
        if max_item >= self._n_items:
            raise ValueError(f"Observed item ID {max_item} but n_items is {self._n_items}.")

        last_items: dict[int, int] = {}
        seen_items: dict[int, np.ndarray] = {}
        last_ts: dict[int, int] | None = {} if self.time_aware else None

        indptr = np.zeros(self._n_users + 1, dtype=np.int64)
        flat_items: list[int] = []
        use_ts = self.time_aware and timestamps is not None
        flat_ts: list[int] | None = [] if use_ts else None

        if use_ts and timestamps is not None and flat_ts is not None:
            for u, (row, ts_row) in enumerate(zip(sequences, timestamps, strict=True)):
                if len(row) != len(ts_row):
                    raise ValueError(
                        f"Sequence {u} has length {len(row)} but timestamps sequence has length {len(ts_row)}."
                    )
                if row:
                    last_items[u] = int(row[-1])
                    if last_ts is not None:
                        last_ts[u] = int(ts_row[-1])
                    seen_items[u] = np.unique(row)
                    flat_items.extend(row)
                    flat_ts.extend(ts_row)
                indptr[u + 1] = len(flat_items)
        else:
            for u, row in enumerate(sequences):
                if row:
                    last_items[u] = int(row[-1])
                    seen_items[u] = np.unique(row)
                    flat_items.extend(row)
                indptr[u + 1] = len(flat_items)

        indices_arr = np.asarray(flat_items, dtype=np.int32)
        ts_arr = np.asarray(flat_ts, dtype=np.int64) if flat_ts is not None else None

        from .. import _rusket

        self._vu, self._viu, self._vil, self._vli, self._vtime = _rusket.fpmc_fit(
            indptr,
            indices_arr,
            ts_arr,
            self._n_users,
            self._n_items,
            self.factors,
            self.max_time_steps if self.time_aware else 0,
            self.learning_rate,
            self.regularization,
            self.iterations,
            resolve_seed(self.seed),
            bool(self.verbose),
        )

        self._user_last_items = last_items
        self._user_seen_items = seen_items
        self._user_last_timestamps = last_ts
        self._pending_sequences = None
        self._pending_timestamps = None
        self.fitted = True
        return self

    def _time_bucket(self, timestamp: int | None, prev_ts: int | None) -> int | None:
        if not (self.time_aware and self._vtime is not None):
            return None
        if timestamp is None or prev_ts is None:
            return None
        delta_days = int(max(0, timestamp - prev_ts) // 86_400)
        return min(delta_days, self.max_time_steps - 1)

    def recommend_items(
        self,
        user_id: int,
        timestamp: int | None = None,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[Any, Any]:
        """Top-N sequential items for a user."""
        import numpy as np

        ensure_fitted(self.fitted)
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        if n == 0 or self._n_items == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        last_map = getattr(self, "_user_last_items", None)
        seen_map = getattr(self, "_user_seen_items", None)
        if last_map is None or seen_map is None:
            raise RuntimeError(
                "This FPMC model was saved with an older .rusket format that omitted per-user sequence state; "
                "please re-fit the model."
            )

        prev_item = last_map.get(user_id, -1)
        last_ts_map = getattr(self, "_user_last_timestamps", None)
        prev_ts = last_ts_map.get(user_id) if last_ts_map else None
        bucket = self._time_bucket(timestamp, prev_ts)
        user_vec = self._vu[user_id]

        gpu_ctx = None
        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu_ctx = get_cuda_backend_safe()

        if gpu_ctx is not None:
            backend, lib = gpu_ctx
            scores = gpu_score_user(user_vec, self._viu, backend, lib)
            if prev_item >= 0:
                prev_vec = self._vli[prev_item]
                if bucket is not None:
                    prev_vec = prev_vec + self._vtime[bucket]
                scores = scores + gpu_score_user(prev_vec, self._vil, backend, lib)
        else:
            scores = np.dot(self._viu, user_vec)
            if prev_item >= 0:
                prev_vec = self._vli[prev_item]
                if bucket is not None:
                    prev_vec = prev_vec + self._vtime[bucket]
                scores = scores + np.dot(self._vil, prev_vec)

        if exclude_seen:
            seen = seen_map.get(user_id)
            if seen is not None:
                scores = scores.copy()
                scores[seen] = -np.inf

        return _topk_finite(scores, n)

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors). Returns V_iu (MF item embeddings)."""
        ensure_fitted(self.fitted)
        return self._viu

    @classmethod
    def from_transactions(  # ty: ignore[incompatible-method-override]
        cls,
        data: Any,
        user_col: str | None = None,
        item_col: str | None = None,
        timestamp_col: str | None = None,
        transaction_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> FPMC:
        """Instantiate from transaction DataFrame."""
        import numpy as np

        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        frame = to_pandas_frame(data)
        u_col = user_col or transaction_col or str(frame.columns[0])
        i_col = item_col or str(frame.columns[1])

        model = cls(verbose=verbose, **kwargs)
        epoch_ts = None
        if model.time_aware:
            if not timestamp_col:
                raise ValueError("timestamp_col is required when time_aware=True")
            epoch_ts = series_to_epoch_seconds(frame[timestamp_col])
        elif timestamp_col is not None:
            epoch_ts = series_to_epoch_seconds(frame[timestamp_col])

        if epoch_ts is not None:
            order = np.argsort(epoch_ts, kind="stable")
            frame = frame.iloc[order]
            epoch_ts = epoch_ts[order]

        users = [to_python_scalar(v) for v in frame[u_col].tolist()]
        items = [to_python_scalar(v) for v in frame[i_col].tolist()]

        unique_items = [to_python_scalar(v) for v in np.unique(frame[i_col].to_numpy())]
        item_map = {lbl: idx for idx, lbl in enumerate(unique_items)}
        rev_item_map = {idx: lbl for lbl, idx in item_map.items()}

        unique_users = list(dict.fromkeys(users))
        user_map = {lbl: idx for idx, lbl in enumerate(unique_users)}

        sequences: list[list[int]] = [[] for _ in range(len(unique_users))]
        ts_lists: list[list[int]] | None = (
            [[] for _ in range(len(unique_users))] if (model.time_aware and epoch_ts is not None) else None
        )

        if ts_lists is not None and epoch_ts is not None:
            for u, it, ts in zip(users, items, epoch_ts, strict=True):
                uid = user_map[u]
                sequences[uid].append(item_map[it])
                ts_lists[uid].append(int(ts))
        else:
            for u, it in zip(users, items, strict=True):
                sequences[user_map[u]].append(item_map[it])

        model._user_labels = unique_users
        model._item_labels = unique_items
        model.item_names = unique_items
        model._item_map = item_map
        model._rev_item_map = rev_item_map
        model._pending_sequences = sequences
        model._pending_timestamps = ts_lists
        return model

    def _restore_lookup_maps(self) -> None:
        import numpy as np

        if not getattr(self, "fitted", False):
            if getattr(self, "_user_last_items", None) is None:
                self._user_last_items = {}
            if getattr(self, "_user_seen_items", None) is None:
                self._user_seen_items = {}
            if not hasattr(self, "_user_last_timestamps"):
                self._user_last_timestamps = {} if getattr(self, "time_aware", False) else None
            return

        pending = getattr(self, "_pending_sequences", None)
        if getattr(self, "_user_last_items", None) is None and pending is not None:
            pending_ts = getattr(self, "_pending_timestamps", None)
            self._user_last_items = {u: int(row[-1]) for u, row in enumerate(pending) if row}
            self._user_seen_items = {u: np.unique(row) for u, row in enumerate(pending) if row}
            if getattr(self, "time_aware", False) and pending_ts is not None:
                self._user_last_timestamps = {u: int(ts[-1]) for u, ts in enumerate(pending_ts) if ts}
            else:
                self._user_last_timestamps = {} if getattr(self, "time_aware", False) else None
