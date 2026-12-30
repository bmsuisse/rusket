"""SASRec – Self-Attentive Sequential Recommendation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..model import SequentialRecommender


class SASRec(SequentialRecommender):
    """SASRec – Self-Attentive Sequential Recommendation.

    Applies a causal Transformer to user interaction sequences to predict
    the next item. Significantly outperforms Markov-chain methods like FPMC
    on long sequences.

    Parameters
    ----------
    factors : int
        Embedding dimensionality.
    n_layers : int
        Number of Transformer blocks.
    n_heads : int, default=1
        Number of attention heads (must divide ``factors``).
    max_seq : int
        Maximum input sequence length (older items are dropped).
    dropout : float, default=0.0
        Dropout probability applied inside Transformer blocks.
    learning_rate : float
        AdamW learning rate (decays during training).
    lambda\\_ : float
        Legacy L2 regularization coefficient.
    weight_decay : float, default=1e-4
        Decoupled AdamW weight decay coefficient.
    n_negatives : int, default=16
        Number of negative samples per positive position for gBCE loss.
    gbce_t : float, default=0.75
        gBCE calibration parameter in ``[0.0, 1.0]``.
    iterations : int
        Number of training epochs.
    seed : int or None
        Seed for reproducibility.
    time_aware : bool
        If true, incorporates timestamp deltas into sequential modeling.
    max_time_steps : int
        Maximum number of time bins (e.g. days) to consider for time-awareness.
    verbose : int
        Print epoch progress.
    use_cuda : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        n_layers: int = 2,
        max_seq: int = 50,
        learning_rate: float = 5e-4,
        lambda_: float | None = None,
        iterations: int = 20,
        seed: int | None = None,
        time_aware: bool = False,
        max_time_steps: int = 256,
        verbose: int = 0,
        use_cuda: bool | None = None,
        n_heads: int = 1,
        dropout: float = 0.0,
        n_negatives: int = 16,
        gbce_t: float = 0.75,
        weight_decay: float | None = None,
        **kwargs: Any,
    ) -> None:
        import math

        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        if lambda_ is not None and (not math.isfinite(float(lambda_)) or float(lambda_) < 0.0):
            raise ValueError(f"lambda_ must be finite and >= 0, got {lambda_}.")
        if weight_decay is not None:
            resolved_wd = float(weight_decay)
        elif lambda_ is not None:
            resolved_wd = float(lambda_)
        else:
            resolved_wd = 1e-4
        if not math.isfinite(resolved_wd) or resolved_wd < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {resolved_wd}.")
        self.factors = factors
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq = max_seq
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.lambda_ = float(lambda_) if lambda_ is not None else resolved_wd
        self.weight_decay = resolved_wd
        self.n_negatives = n_negatives
        self.gbce_t = gbce_t
        self.iterations = iterations
        self.seed = seed
        self.time_aware = time_aware
        self.max_time_steps = max_time_steps
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)

        self._item_emb: np.ndarray | None = None
        self._time_emb: np.ndarray | None = None
        self._item_map: dict[int, int] = {}
        self._rev_item_map: dict[int, int] = {}

        self._user_sequences: dict[int, list[int]] = {}
        self._user_timestamps: dict[int, list[int]] | None = None if not time_aware else {}
        self._n_items: int = 0
        self.fitted: bool = False
        self._pending_sequences: list[list[int]] | None = None
        self._pending_timestamps: list[list[int]] | None = None

    def __repr__(self) -> str:
        return (
            f"SASRec(factors={self.factors}, n_layers={self.n_layers}, "
            f"n_heads={self.n_heads}, max_seq={self.max_seq}, "
            f"n_negatives={self.n_negatives}, gbce_t={self.gbce_t}, "
            f"iterations={self.iterations})"
        )

    def fit(self, sequences: list[list[int]] | None = None, timestamps: list[list[int]] | None = None) -> SASRec:
        if sequences is None:
            sequences = getattr(self, "_pending_sequences", None)
            timestamps = getattr(self, "_pending_timestamps", None)
            if sequences is None:
                raise ValueError("No sequences provided. Pass sequences or use from_transactions() first.")

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        n_items = max(max(s) for s in sequences if s) if any(sequences) else 0
        seed = self.seed if self.seed is not None else int(np.random.randint(1 << 31))

        from rusket._rusket import sasrec_fit_model  # type: ignore[attr-defined]

        self._rust_model: Any = sasrec_fit_model(
            sequences,
            timestamps if self.time_aware else None,
            n_items,
            self.factors,
            self.n_layers,
            self.n_heads,
            self.max_seq,
            float(self.dropout),
            self.max_time_steps if self.time_aware else 0,
            float(self.learning_rate),
            float(self.weight_decay),
            self.n_negatives,
            float(self.gbce_t),
            self.iterations,
            int(seed),
            bool(self.verbose),
        )
        self._item_emb = np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)
        self._n_items = n_items
        t_emb = self._rust_model.time_embeddings()
        self._time_emb = np.asarray(t_emb, dtype=np.float32) if t_emb is not None else None

        self._user_sequences = dict(enumerate(sequences))
        if timestamps is not None:
            self._user_timestamps = dict(enumerate(timestamps))

        self._pending_sequences = None
        self._pending_timestamps = None
        self.fitted = True

        return self

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> SASRec:
        """Prepare SASRec from a transactions DataFrame.

        Prepares sequences but does **not** fit the model.
        Call ``.fit()`` explicitly to train.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing user IDs, item IDs, and optionally timestamps.
        transaction_col : str, optional
            Column name identifying the user ID (aliases ``user_col``).
        item_col : str, optional
            Column name identifying the item ID.
        timestamp_col : str, optional
            Column name identifying the timestamp (required if time_aware is True).
        verbose : int, default=0
            Verbosity level.
        **kwargs
            Model hyperparameters (e.g., ``factors``, ``n_layers``).
            Can also include ``user_col`` and ``timestamp_col``.

        Returns
        -------
        SASRec
            The configured (unfitted) model.
        """
        from .._internal._compat import to_dataframe
        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        user_col = kwargs.pop("user_col", transaction_col)
        timestamp_col = kwargs.pop("timestamp_col", None)

        data = to_dataframe(data)
        if hasattr(data, "to_pandas") and not hasattr(data, "iloc"):
            data = data.to_pandas()

        user_col = user_col or str(data.columns[0])
        item_col = item_col or str(data.columns[1])

        if timestamp_col:
            data = data.sort_values([user_col, timestamp_col], kind="stable")

        users = data[user_col].values
        items = data[item_col].values

        model = cls(verbose=verbose, **kwargs)

        timestamps = None
        # Convert timestamp to unix seconds if time_aware is enabled
        if model.time_aware:
            if not timestamp_col:
                raise ValueError("timestamp_col is required when time_aware=True")
            timestamps = series_to_epoch_seconds(data[timestamp_col])

        unique_items = [to_python_scalar(it) for it in np.unique(items)]
        item_map = {it: i + 1 for i, it in enumerate(unique_items)}  # 1-indexed; 0 = pad
        rev_item_map = {i: it for it, i in item_map.items()}

        model._item_map = item_map
        model._rev_item_map = rev_item_map
        model._item_labels = list(unique_items)
        model.item_names = list(unique_items)

        sequences: dict[Any, list[int]] = {}
        ts_dict: dict[Any, list[int]] = {}

        if model.time_aware and timestamps is not None:
            for u, it, ts in zip(users, items, timestamps, strict=False):
                u_key = to_python_scalar(u)
                it_key = to_python_scalar(it)
                sequences.setdefault(u_key, []).append(model._item_map[it_key])
                ts_dict.setdefault(u_key, []).append(int(ts))
            model._pending_timestamps = list(ts_dict.values())
        else:
            for u, it in zip(users, items, strict=False):
                u_key = to_python_scalar(u)
                it_key = to_python_scalar(it)
                sequences.setdefault(u_key, []).append(model._item_map[it_key])
            model._pending_timestamps = None

        model._user_labels = list(sequences.keys())
        model._pending_sequences = list(sequences.values())
        return model

    def recommend_items(
        self,
        user_id: int | list[Any],
        timestamps: list[int] | None = None,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-N items for a user or an ad-hoc sequence.

        Parameters
        ----------
        user_id : int or list[int]
            The ID of the user (implicitly 0 to len(sequences)-1 from fit),
            or a list of items representing an ad-hoc sequence.
        timestamps : list[int], optional
            Corresponding unix timestamps if user_id is a list of items and time_aware=True.
        n : int, default=10
            Number of recommendations.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score.
        """
        self._check_fitted()
        assert self._item_emb is not None

        if isinstance(user_id, (int, np.integer)) and not isinstance(user_id, bool):
            uid = int(user_id)
            user_sequence = self._user_sequences.get(uid, [])
            user_ts = self._user_timestamps.get(uid, []) if self._user_timestamps else []
            # _user_sequences already stores 1-based internal ids when built by from_transactions.
            valid_indices = [idx for idx, i in enumerate(user_sequence) if i > 0]
            seq = [int(user_sequence[idx]) for idx in valid_indices]
            ts_seq = [int(user_ts[idx]) for idx in valid_indices] if user_ts else []
        elif isinstance(user_id, bool):
            raise TypeError("user_id must be an integer user ID or a sequence of item IDs, not bool.")
        else:
            raw_seq = list(user_id)
            raw_ts = list(timestamps) if timestamps else []
            item_map = getattr(self, "_item_map", None) or {}
            if item_map:
                valid_pairs = [
                    (item_map[it], raw_ts[idx] if idx < len(raw_ts) else None)
                    for idx, it in enumerate(raw_seq)
                    if it in item_map
                ]
                seq = [int(code) for code, _ in valid_pairs]
                ts_seq = [int(ts) for _, ts in valid_pairs if ts is not None] if raw_ts else []
            else:
                valid_indices = [idx for idx, i in enumerate(raw_seq) if i > 0]
                seq = [int(raw_seq[idx]) for idx in valid_indices]
                ts_seq = [int(raw_ts[idx]) for idx in valid_indices] if raw_ts else []

        if not seq:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        sequences_param = [seq]
        timestamps_param = [ts_seq] if ts_seq else None

        rust_model = getattr(self, "_rust_model", None)
        if rust_model is not None:
            out_ids, out_scores = rust_model.recommend_batch(
                sequences_param,
                n,
                exclude_seen,
                timestamps_param,
            )
        else:
            from rusket._rusket import sasrec_predict  # type: ignore[attr-defined]

            out_ids, out_scores = sasrec_predict(
                self._item_emb,
                self._time_emb,
                sequences_param,
                timestamps_param,
                self.max_seq,
                self.max_time_steps if self.time_aware else 0,
                exclude_seen,
                self._n_items,
                n,
            )

        top_ids = out_ids[0]
        top_scores = out_scores[0]

        # Rust pads short result rows with (id=0, score=-inf); 0 is not a real
        # item (item map is 1-indexed), so mask it out like bert4rec does.
        valid_mask = top_ids > 0
        valid_ids = top_ids[valid_mask]
        valid_scores = top_scores[valid_mask]

        original_ids = np.array([self._rev_item_map.get(int(i), int(i)) for i in valid_ids])
        return original_ids, valid_scores

    @property
    def item_factors(self) -> Any:
        """Item embedding matrix (n_items + 1, factors). Row 0 is padding."""
        self._check_fitted()
        return self._item_emb

    def _restore_lookup_maps(self) -> None:
        if not hasattr(self, "_item_map") or self._item_map is None:
            self._item_map = {}
        if not hasattr(self, "_rev_item_map") or self._rev_item_map is None:
            self._rev_item_map = {v: k for k, v in self._item_map.items()}
        if not hasattr(self, "_user_sequences") or self._user_sequences is None:
            self._user_sequences = {}
        if not hasattr(self, "_user_timestamps"):
            self._user_timestamps = {} if getattr(self, "time_aware", False) else None

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
