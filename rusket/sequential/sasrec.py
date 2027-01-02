"""SASRec – Self-Attentive Sequential Recommendation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..model import SequentialRecommender
from ._common import ensure_fitted, resolve_seed, resolve_weight_decay, to_pandas_frame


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
        learning_rate: float = 0.0005,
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
        cuda_opt = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        from .._internal._config import _resolve_cuda

        resolved_lam, resolved_wd = resolve_weight_decay(lambda_, weight_decay)
        self.factors = factors
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq = max_seq
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.lambda_ = resolved_lam
        self.weight_decay = resolved_wd
        self.n_negatives = n_negatives
        self.gbce_t = gbce_t
        self.iterations = iterations
        self.seed = seed
        self.time_aware = time_aware
        self.max_time_steps = max_time_steps
        self.verbose = verbose
        self.use_cuda = _resolve_cuda(cuda_opt)

        self._rust_model: Any = None
        self._item_emb: np.ndarray | None = None
        self._time_emb: np.ndarray | None = None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: dict[int, Any] = {}
        self._user_sequences: dict[int, list[int]] = {}
        self._user_timestamps: dict[int, list[int]] | None = {} if time_aware else None
        self._pending_sequences: list[list[int]] | None = None
        self._pending_timestamps: list[list[int]] | None = None
        self._n_items: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"SASRec(factors={self.factors}, n_layers={self.n_layers}, "
            f"n_heads={self.n_heads}, max_seq={self.max_seq}, "
            f"n_negatives={self.n_negatives}, gbce_t={self.gbce_t}, "
            f"iterations={self.iterations})"
        )

    def fit(
        self,
        sequences: list[list[int]] | None = None,
        timestamps: list[list[int]] | None = None,
    ) -> SASRec:
        if sequences is None:
            sequences = getattr(self, "_pending_sequences", None)
            timestamps = getattr(self, "_pending_timestamps", None)
            if sequences is None:
                raise ValueError("No sequences provided. Pass sequences or use from_transactions() first.")
        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        from .._rusket import sasrec_fit_model

        n_items = max((max(row) for row in sequences if row), default=0)
        self._rust_model = sasrec_fit_model(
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
            resolve_seed(self.seed),
            bool(self.verbose),
        )
        self._item_emb = np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)
        t_emb = self._rust_model.time_embeddings()
        self._time_emb = np.asarray(t_emb, dtype=np.float32) if t_emb is not None else None
        self._n_items = n_items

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
        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        u_col_opt = kwargs.pop("user_col", transaction_col)
        ts_col = kwargs.pop("timestamp_col", None)

        frame = to_pandas_frame(data)
        u_col = u_col_opt or str(frame.columns[0])
        i_col = item_col or str(frame.columns[1])
        if ts_col:
            frame = frame.sort_values([u_col, ts_col], kind="stable")

        model = cls(verbose=verbose, **kwargs)
        epoch_ts = None
        if model.time_aware:
            if not ts_col:
                raise ValueError("timestamp_col is required when time_aware=True")
            epoch_ts = series_to_epoch_seconds(frame[ts_col])

        raw_users = frame[u_col].values
        raw_items = frame[i_col].values
        unique_items = [to_python_scalar(v) for v in np.unique(raw_items)]
        # 1-based item codes; 0 is reserved for padding.
        item_map = {lbl: idx + 1 for idx, lbl in enumerate(unique_items)}
        rev_item_map = {idx: lbl for lbl, idx in item_map.items()}

        seq_by_user: dict[Any, list[int]] = {}
        ts_by_user: dict[Any, list[int]] = {}
        if model.time_aware and epoch_ts is not None:
            for u, it, ts in zip(raw_users, raw_items, epoch_ts, strict=False):
                uk = to_python_scalar(u)
                seq_by_user.setdefault(uk, []).append(item_map[to_python_scalar(it)])
                ts_by_user.setdefault(uk, []).append(int(ts))
            model._pending_timestamps = list(ts_by_user.values())
        else:
            for u, it in zip(raw_users, raw_items, strict=False):
                uk = to_python_scalar(u)
                seq_by_user.setdefault(uk, []).append(item_map[to_python_scalar(it)])
            model._pending_timestamps = None

        model._item_map = item_map
        model._rev_item_map = rev_item_map
        model._item_labels = list(unique_items)
        model.item_names = list(unique_items)
        model._user_labels = list(seq_by_user.keys())
        model._pending_sequences = list(seq_by_user.values())
        return model

    def _encode_query(
        self,
        user_id: int | list[Any],
        timestamps: list[int] | None,
    ) -> tuple[list[int], list[int]]:
        if isinstance(user_id, bool):
            raise TypeError("user_id must be an integer user ID or a sequence of item IDs, not bool.")
        if isinstance(user_id, (int, np.integer)):
            uid = int(user_id)
            raw_seq = self._user_sequences.get(uid, [])
            raw_ts = self._user_timestamps.get(uid, []) if self._user_timestamps else []
            keep = [idx for idx, code in enumerate(raw_seq) if code > 0]
            return (
                [int(raw_seq[idx]) for idx in keep],
                [int(raw_ts[idx]) for idx in keep] if raw_ts else [],
            )

        raw_seq = list(user_id)
        raw_ts = list(timestamps) if timestamps else []
        item_map = getattr(self, "_item_map", None) or {}
        if item_map:
            pairs = [
                (int(item_map[it]), int(raw_ts[idx]) if idx < len(raw_ts) else None)
                for idx, it in enumerate(raw_seq)
                if it in item_map
            ]
            return (
                [code for code, _ in pairs],
                [ts for _, ts in pairs if ts is not None] if raw_ts else [],
            )
        keep = [idx for idx, code in enumerate(raw_seq) if code > 0]
        return (
            [int(raw_seq[idx]) for idx in keep],
            [int(raw_ts[idx]) for idx in keep] if raw_ts else [],
        )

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
        ensure_fitted(self.fitted)
        assert self._item_emb is not None

        seq, ts_seq = self._encode_query(user_id, timestamps)
        if not seq:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        ts_param = [ts_seq] if ts_seq else None
        rust_model = getattr(self, "_rust_model", None)
        if rust_model is not None:
            out_ids, out_scores = rust_model.recommend_batch([seq], n, exclude_seen, ts_param)
        else:
            from .._rusket import sasrec_predict

            out_ids, out_scores = sasrec_predict(
                self._item_emb,
                self._time_emb,
                [seq],
                ts_param,
                self.max_seq,
                self.max_time_steps if self.time_aware else 0,
                exclude_seen,
                self._n_items,
                n,
            )

        row_ids, row_scores = out_ids[0], out_scores[0]
        keep = row_ids > 0
        valid_ids = row_ids[keep]
        valid_scores = row_scores[keep]
        mapped = np.array([self._rev_item_map.get(int(code), int(code)) for code in valid_ids])
        return mapped, valid_scores

    @property
    def item_factors(self) -> Any:
        # Shape (n_items + 1, factors); row 0 is padding.
        """Item embedding matrix (n_items + 1, factors). Row 0 is padding."""
        ensure_fitted(self.fitted)
        return self._item_emb

    def _restore_lookup_maps(self) -> None:
        if getattr(self, "_item_map", None) is None:
            self._item_map = {}
        if getattr(self, "_rev_item_map", None) is None:
            self._rev_item_map = {code: lbl for lbl, code in self._item_map.items()}
        if getattr(self, "_user_sequences", None) is None:
            self._user_sequences = {}
        if not hasattr(self, "_user_timestamps"):
            self._user_timestamps = {} if getattr(self, "time_aware", False) else None
