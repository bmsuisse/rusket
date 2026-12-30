"""Factorizing Personalized Markov Chains (FPMC) for Sequential Recommendation."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust  # type: ignore
from ..model import SequentialRecommender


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
        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        self.factors = factors
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.iterations = iterations
        self.seed = seed
        self.time_aware = time_aware
        self.max_time_steps = max_time_steps
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)

        # Vu, Viu, Vil, Vli, Vtime
        self._vu: Any = None
        self._viu: Any = None
        self._vil: Any = None
        self._vli: Any = None
        self._vtime: Any = None

        import numpy as np

        # Last items for users to make predictions
        self._user_last_items: dict[int, int] = {}
        self._user_seen_items: dict[int, np.ndarray] = {}
        self._user_last_timestamps: dict[int, int] | None = {} if time_aware else None

        self.fitted: bool = False
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: dict[int, Any] = {}
        self._pending_sequences: list[list[int]] | None = None
        self._pending_timestamps: list[list[int]] | None = None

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
        import numpy as np

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if not isinstance(sequences, list) or not all(isinstance(seq, list) for seq in sequences):
            raise TypeError("Expected a list of lists of integers representing sequences.")

        self._n_users = len(sequences)
        min_item_in_data = min((min(seq) for seq in sequences if seq), default=0)
        if min_item_in_data < 0:
            raise ValueError(f"Item IDs must be non-negative, got {min_item_in_data}.")
        max_item_in_data = max((max(seq) for seq in sequences if seq), default=-1)
        self._n_items = max_item_in_data + 1 if n_items is None else n_items

        if max_item_in_data >= self._n_items:
            raise ValueError(f"Observed item ID {max_item_in_data} but n_items is {self._n_items}.")

        # Always initialize per-user tracking dicts (handles unfitted models loaded from older .rusket saves).
        user_last_items: dict[int, int] = {}
        user_seen_items: dict[int, np.ndarray] = {}
        user_last_timestamps: dict[int, int] | None = {} if self.time_aware else None

        # Flatten sequences into CSR-like structure for Rust
        indptr = np.zeros(self._n_users + 1, dtype=np.int64)
        indices = []
        flat_timestamps = [] if self.time_aware and timestamps is not None else None

        if self.time_aware and timestamps is not None:
            for u, (seq, ts_seq) in enumerate(zip(sequences, timestamps, strict=True)):
                if len(seq) != len(ts_seq):
                    raise ValueError(
                        f"Sequence {u} has length {len(seq)} but timestamps sequence has length {len(ts_seq)}."
                    )
                if seq:
                    user_last_items[u] = int(seq[-1])
                    if user_last_timestamps is not None:
                        user_last_timestamps[u] = int(ts_seq[-1])
                    user_seen_items[u] = np.unique(seq)
                    indices.extend(seq)
                    flat_timestamps.extend(ts_seq)  # type: ignore
                indptr[u + 1] = len(indices)
        else:
            for u, seq in enumerate(sequences):
                if seq:
                    user_last_items[u] = int(seq[-1])
                    user_seen_items[u] = np.unique(seq)
                    indices.extend(seq)
                indptr[u + 1] = len(indices)

        indices_arr = np.array(indices, dtype=np.int32)
        timestamps_arr = np.array(flat_timestamps, dtype=np.int64) if flat_timestamps is not None else None
        seed = self.seed if self.seed is not None else int(np.random.randint(1 << 31))

        self._vu, self._viu, self._vil, self._vli, self._vtime = _rust.fpmc_fit(  # type: ignore[attr-defined]
            indptr,
            indices_arr,
            timestamps_arr,
            self._n_users,
            self._n_items,
            self.factors,
            self.max_time_steps if self.time_aware else 0,
            self.learning_rate,
            self.regularization,
            self.iterations,
            int(seed),
            bool(self.verbose),
        )

        self._user_last_items = user_last_items
        self._user_seen_items = user_seen_items
        self._user_last_timestamps = user_last_timestamps
        self._pending_sequences = None
        self._pending_timestamps = None
        self.fitted = True
        return self

    def recommend_items(
        self,
        user_id: int,
        timestamp: int | None = None,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[Any, Any]:
        """Top-N sequential items for a user."""
        import numpy as np

        self._check_fitted()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        if n == 0 or self._n_items == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        user_last_items = getattr(self, "_user_last_items", None)
        user_seen_items = getattr(self, "_user_seen_items", None)
        if user_last_items is None or user_seen_items is None:
            raise RuntimeError(
                "This FPMC model was saved with an older .rusket format that omitted per-user sequence state; "
                "please re-fit the model."
            )

        prev_item = user_last_items.get(user_id, -1)
        user_last_ts = getattr(self, "_user_last_timestamps", None)
        prev_ts = user_last_ts.get(user_id) if user_last_ts else None

        v_u = self._vu[user_id]

        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                # MF term: V_iu @ v_u
                scores = gpu_score_user(v_u, self._viu, backend, lib)
                # Markov Chain term
                if prev_item >= 0:
                    v_l = self._vli[prev_item].copy()
                    if self.time_aware and self._vtime is not None:
                        if timestamp is not None and prev_ts is not None:
                            time_diff = max(0, timestamp - prev_ts)
                            days_diff = int(time_diff // 86400)
                            t_diff_adjusted = min(days_diff, self.max_time_steps - 1)
                            v_l = v_l + self._vtime[t_diff_adjusted]
                    scores += gpu_score_user(v_l, self._vil, backend, lib)
                # Top-N selection
                if exclude_seen:
                    seen_items = user_seen_items.get(user_id)
                    if seen_items is not None:
                        scores[seen_items] = -np.inf
                k = min(n, len(scores))
                idx = np.argpartition(scores, -k)[-k:]
                sorted_idx = idx[np.argsort(scores[idx])[::-1]]
                sorted_idx = sorted_idx[np.isfinite(scores[sorted_idx])]
                return sorted_idx, scores[sorted_idx]

        # CPU fallback
        # MF term
        scores = np.dot(self._viu, v_u)

        # Markov Chain term
        if prev_item >= 0:
            v_l = self._vli[prev_item]

            if self.time_aware and self._vtime is not None:
                eff_v_l = v_l.copy()
                if timestamp is not None and prev_ts is not None:
                    time_diff = max(0, timestamp - prev_ts)
                    days_diff = int(time_diff // 86400)
                    t_diff_adjusted = min(days_diff, self.max_time_steps - 1)
                    eff_v_l += self._vtime[t_diff_adjusted]
                scores += np.dot(self._vil, eff_v_l)
            else:
                scores += np.dot(self._vil, v_l)

        # Top-N selection
        if exclude_seen:
            seen_items = user_seen_items.get(user_id)
            if seen_items is not None:
                scores[seen_items] = -np.inf

        k = min(n, len(scores))
        idx = np.argpartition(scores, -k)[-k:]
        sorted_idx = idx[np.argsort(scores[idx])[::-1]]
        sorted_idx = sorted_idx[np.isfinite(scores[sorted_idx])]

        return sorted_idx, scores[sorted_idx]

    def _restore_lookup_maps(self) -> None:
        import numpy as np

        if not getattr(self, "fitted", False):
            if not hasattr(self, "_user_last_items") or self._user_last_items is None:
                self._user_last_items = {}
            if not hasattr(self, "_user_seen_items") or self._user_seen_items is None:
                self._user_seen_items = {}
            if not hasattr(self, "_user_last_timestamps"):
                self._user_last_timestamps = {} if getattr(self, "time_aware", False) else None
            return

        # Best-effort recovery for fitted 0.3.2 .rusket models that retained _pending_sequences.
        pending_seqs = getattr(self, "_pending_sequences", None)
        if getattr(self, "_user_last_items", None) is None and pending_seqs is not None:
            pending_ts = getattr(self, "_pending_timestamps", None)
            self._user_last_items = {u: int(seq[-1]) for u, seq in enumerate(pending_seqs) if seq}
            self._user_seen_items = {u: np.unique(seq) for u, seq in enumerate(pending_seqs) if seq}
            if getattr(self, "time_aware", False) and pending_ts is not None:
                self._user_last_timestamps = {u: int(ts[-1]) for u, ts in enumerate(pending_ts) if ts}
            else:
                self._user_last_timestamps = {} if getattr(self, "time_aware", False) else None

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors). Returns V_iu (MF item embeddings)."""
        self._check_fitted()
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

        from .._internal._compat import to_dataframe
        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        df = to_dataframe(data)
        if hasattr(df, "to_pandas") and not hasattr(df, "iloc"):
            df = df.to_pandas()

        u_col = user_col or transaction_col or str(df.columns[0])
        i_col = item_col or str(df.columns[1])

        model = cls(verbose=verbose, **kwargs)

        timestamps = None
        if model.time_aware:
            if not timestamp_col:
                raise ValueError("timestamp_col is required when time_aware=True")
            timestamps = series_to_epoch_seconds(df[timestamp_col])
        elif timestamp_col is not None:
            timestamps = series_to_epoch_seconds(df[timestamp_col])

        # Stable sort preserves original event order within each user (and by timestamp when provided).
        if timestamps is not None:
            sort_idx = np.lexsort((timestamps, np.arange(len(df))))
            df = df.iloc[sort_idx]
            timestamps = timestamps[sort_idx]

        users = [to_python_scalar(u) for u in df[u_col].tolist()]
        items = [to_python_scalar(it) for it in df[i_col].tolist()]

        unique_items = [to_python_scalar(it) for it in np.unique(df[i_col].to_numpy())]
        item_map = {it: i for i, it in enumerate(unique_items)}
        rev_item_map = {i: it for it, i in item_map.items()}

        unique_users = list(dict.fromkeys(users))
        user_map = {u: i for i, u in enumerate(unique_users)}

        sequences: list[list[int]] = [[] for _ in range(len(unique_users))]
        ts_lists: list[list[int]] = [[] for _ in range(len(unique_users))]

        if model.time_aware and timestamps is not None:
            for u, it, ts in zip(users, items, timestamps, strict=True):
                u_idx = user_map[u]
                sequences[u_idx].append(item_map[it])
                ts_lists[u_idx].append(int(ts))
            model._pending_timestamps = ts_lists
        else:
            for u, it in zip(users, items, strict=True):
                sequences[user_map[u]].append(item_map[it])
            model._pending_timestamps = None

        model._user_labels = unique_users
        model._item_labels = unique_items
        model.item_names = unique_items
        model._item_map = item_map
        model._rev_item_map = rev_item_map
        model._pending_sequences = sequences
        return model
