"""BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from rusket._rusket import bert4rec_fit_model, bert4rec_predict  # type: ignore[attr-defined]

from ..model import SequentialRecommender

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl


class BERT4Rec(SequentialRecommender):
    """BERT4Rec: Sequential Recommendation with Bidirectional Attention.

    Unlike SASRec, which uses causal (left-to-right) attention, BERT4Rec uses
    bidirectional attention to learn sequence representations, trained via a Cloze
    (Masked Item Prediction) objective.

    Parameters
    ----------
    factors : int
        Embedding dimensionality (latent factors).
    n_layers : int
        Number of transformer blocks.
    n_heads : int, default=1
        Number of attention heads (must divide ``factors``).
    max_seq : int
        Maximum sequence length to consider.
    dropout : float, default=0.0
        Dropout probability applied inside Transformer blocks.
    mask_prob : float, default=0.2
        Probability of masking an item during the Cloze task training.
    learning_rate : float
        AdamW learning rate.
    lambda\\_ : float
        Legacy L2 regularization coefficient.
    weight_decay : float, default=1e-4
        Decoupled AdamW weight decay coefficient.
    n_negatives : int, default=16
        Number of negative samples per masked position for gBCE loss.
    gbce_t : float, default=0.75
        gBCE calibration parameter in ``[0.0, 1.0]``.
    iterations : int
        Number of training epochs.
    seed : int or None
        Seed for reproducible training.
    verbose : int
        Print training progress.
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        n_layers: int = 2,
        max_seq: int = 50,
        mask_prob: float = 0.2,
        learning_rate: float = 1e-3,
        lambda_: float | None = None,
        iterations: int = 20,
        seed: int | None = None,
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
        self.mask_prob = mask_prob
        self.learning_rate = learning_rate
        self.lambda_ = float(lambda_) if lambda_ is not None else resolved_wd
        self.weight_decay = resolved_wd
        self.n_negatives = n_negatives
        self.gbce_t = gbce_t
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)

        self._item_factors: np.ndarray | None = None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: dict[int, Any] = {}
        self._user_sequences: dict[int, list[Any]] = {}
        self._n_items: int = 0
        self.fitted: bool = False

        self._pending_df: Any = None
        self._pending_sequences: list[list[Any]] | None = None
        self._pending_user_col: str | None = None
        self._pending_item_col: str | None = None

    def __repr__(self) -> str:
        return (
            f"BERT4Rec(factors={self.factors}, n_layers={self.n_layers}, "
            f"n_heads={self.n_heads}, max_seq={self.max_seq}, "
            f"mask_prob={self.mask_prob}, n_negatives={self.n_negatives}, "
            f"gbce_t={self.gbce_t}, iterations={self.iterations})"
        )

    @classmethod
    def from_transactions(
        cls,
        data: pd.DataFrame | pl.DataFrame | Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> BERT4Rec:
        """Initialize the BERT4Rec model from a long-format DataFrame.

        Prepares the data but does **not** fit the model.
        Call ``.fit()`` explicitly to train.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing user IDs and item IDs. Should be sorted by time
            if sequential order matters (which it does for BERT4Rec).
        transaction_col : str, optional
            Column name identifying the user ID (aliases ``user_col``).
        item_col : str, optional
            Column name identifying the item ID.
        verbose : int, default=0
            Verbosity level.
        **kwargs
            Model hyperparameters (e.g., ``factors``, ``n_layers``).

        Returns
        -------
        BERT4Rec
            The configured (unfitted) model.
        """
        from .._internal._compat import to_dataframe
        from .._internal._type_utils import to_python_scalar

        user_col = kwargs.pop("user_col", transaction_col)
        timestamp_col = kwargs.pop("timestamp_col", None)
        df = to_dataframe(data)
        if hasattr(df, "to_pandas") and not hasattr(df, "iloc"):
            df = df.to_pandas()

        u_col = user_col or str(df.columns[0])
        i_col = item_col or str(df.columns[1])
        if timestamp_col is not None:
            df = df.sort_values([u_col, timestamp_col], kind="stable")

        model = cls(verbose=verbose, **kwargs)
        grouped_series = df.groupby(u_col, sort=False)[i_col].apply(list)
        model._user_labels = [to_python_scalar(u) for u in grouped_series.index.tolist()]
        model._pending_sequences = [[to_python_scalar(it) for it in seq] for seq in grouped_series.tolist()]
        model._pending_df = None
        model._pending_user_col = u_col
        model._pending_item_col = i_col
        return model

    def fit(self, sequences: Sequence[Sequence[Any]] | None = None) -> BERT4Rec:
        """Fit the model to a list of item sequences.

        Parameters
        ----------
        sequences : list of list of items, optional
            Each inner list represents a user's chronological interaction history.
            If None, uses data prepared by ``from_transactions()``.

        Returns
        -------
        BERT4Rec
            The fitted model.
        """
        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        pending_seqs = getattr(self, "_pending_sequences", None)
        pending_df = getattr(self, "_pending_df", None)
        if sequences is None and pending_seqs is not None:
            sequences = pending_seqs
        elif sequences is None and pending_df is not None:
            self._fit_from_df(
                pending_df, getattr(self, "_pending_user_col", None), getattr(self, "_pending_item_col", None)
            )
            self._pending_df = None
            return self

        if sequences is None:
            raise ValueError("No sequences provided. Pass a list of lists or use from_transactions() first.")

        # Build vocabulary dynamically
        unique_items = set()
        for seq in sequences:
            unique_items.update(seq)

        sorted_items = sorted(unique_items)
        # 1-based indexing! 0 is padding, len(sorted_items) + 1 is [MASK]
        self._item_map = {it: i + 1 for i, it in enumerate(sorted_items)}
        self._rev_item_map = {i + 1: it for i, it in enumerate(sorted_items)}
        self._n_items = len(sorted_items)

        encoded_seqs = [[self._item_map[it] for it in seq] for seq in sequences]

        seed = self.seed if self.seed is not None else int(np.random.randint(1 << 31))

        encoded_seqs_rust = [list(map(int, seq)) for seq in encoded_seqs]

        self._rust_model: Any = bert4rec_fit_model(
            encoded_seqs_rust,
            self._n_items,
            self.factors,
            self.n_layers,
            self.n_heads,
            self.max_seq,
            float(self.dropout),
            float(self.mask_prob),
            float(self.learning_rate),
            float(self.weight_decay),
            self.n_negatives,
            float(self.gbce_t),
            self.iterations,
            int(seed),
            bool(self.verbose),
        )

        self._item_factors = np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)
        self._user_sequences = {u: list(seq) for u, seq in enumerate(sequences)}
        self.item_names = [str(it) for it in sorted_items]
        self._pending_sequences = None
        self.fitted = True

        return self

    def _fit_from_df(
        self,
        data: pd.DataFrame | pl.DataFrame | Any,
        user_col: str | None,
        item_col: str | None,
    ) -> None:
        """Internal: fit from a DataFrame with user/item columns."""
        if hasattr(data, "to_pandas"):
            data = data.to_pandas()

        user_col = user_col or str(data.columns[0])
        item_col = item_col or str(data.columns[1])

        grouped = data.groupby(user_col, sort=False)[item_col].apply(list).tolist()  # type: ignore[union-attr]
        self.fit(grouped)

    def recommend_items(
        self, sequence_or_user: Sequence[Any] | int, n: int = 10, exclude_seen: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-N next-item recommendations for a user ID or interaction sequence.

        Parameters
        ----------
        sequence_or_user : Sequence[Any] | int
            Either a user ID (0 to ``len(sequences) - 1`` from :meth:`fit`) or
            a sequence representing the user's recent interaction history.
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
        assert self._item_factors is not None

        if isinstance(sequence_or_user, (int, np.integer)):
            sequence: Sequence[Any] = self._user_sequences.get(int(sequence_or_user), [])
        else:
            sequence = sequence_or_user

        encoded_seq = [self._item_map[it] for it in sequence if it in self._item_map]
        encoded_seq_rust = [int(i) for i in encoded_seq]

        rust_model = getattr(self, "_rust_model", None)
        if rust_model is not None:
            ids, scores = rust_model.recommend_batch(
                [encoded_seq_rust],
                int(n),
                bool(exclude_seen),
            )
        else:
            ids, scores = bert4rec_predict(
                self._item_factors,
                [encoded_seq_rust],
                self.max_seq,
                bool(exclude_seen),
                self._n_items,
                int(n),
            )

        top_ids = ids[0]
        top_scores = scores[0]

        # Filter out 0s (padding)
        valid_mask = top_ids > 0
        valid_ids = top_ids[valid_mask]
        valid_scores = top_scores[valid_mask]

        original_ids = np.array([self._rev_item_map[i] for i in valid_ids], dtype=object)
        return original_ids, valid_scores

    def _restore_lookup_maps(self) -> None:
        if not hasattr(self, "_item_map") or self._item_map is None:
            self._item_map = {}
        if not hasattr(self, "_rev_item_map") or self._rev_item_map is None:
            self._rev_item_map = {v: k for k, v in self._item_map.items()}
        if not hasattr(self, "_user_sequences") or self._user_sequences is None:
            self._user_sequences = {}
        if not hasattr(self, "_pending_df"):
            self._pending_df = None
        if not hasattr(self, "_pending_sequences"):
            self._pending_sequences = None

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items + 2, factors). Row 0 is padding, row n_items+1 is [MASK]."""
        self._check_fitted()
        return self._item_factors

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
