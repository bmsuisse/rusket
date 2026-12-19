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
        lambda_: float = 1e-4,
        iterations: int = 20,
        seed: int | None = None,
        verbose: int = 0,
        use_cuda: bool | None = None,
        n_heads: int = 1,
        dropout: float = 0.0,
        n_negatives: int = 16,
        gbce_t: float = 0.75,
        weight_decay: float = 1e-4,
        **kwargs: Any,
    ) -> None:
        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        self.factors = factors
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq = max_seq
        self.dropout = dropout
        self.mask_prob = mask_prob
        self.learning_rate = learning_rate
        self.lambda_ = lambda_
        self.weight_decay = weight_decay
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
        user_col = kwargs.pop("user_col", transaction_col)
        model = cls(verbose=verbose, **kwargs)
        model._pending_df = data
        model._pending_user_col = user_col
        model._pending_item_col = item_col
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
        pending_df = self._pending_df
        if sequences is None and pending_df is not None:
            self._fit_from_df(pending_df, self._pending_user_col, self._pending_item_col)
            self._pending_df = None
            return self

        if sequences is None:
            raise ValueError("No sequences provided. Pass a list of lists or use from_transactions() first.")

        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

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
            float(self.weight_decay if self.weight_decay > 0 else self.lambda_),
            self.n_negatives,
            float(self.gbce_t),
            self.iterations,
            int(seed),
            bool(self.verbose),
        )

        self._item_factors = np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)
        self._user_sequences = {u: list(seq) for u, seq in enumerate(sequences)}
        self.item_names = [str(it) for it in sorted_items]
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

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items + 2, factors). Row 0 is padding, row n_items+1 is [MASK]."""
        self._check_fitted()
        return self._item_factors

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
