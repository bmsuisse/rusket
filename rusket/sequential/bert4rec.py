"""BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..model import SequentialRecommender
from ._common import ensure_fitted, resolve_seed, resolve_weight_decay, to_pandas_frame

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
        learning_rate: float = 0.001,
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
        cuda_opt = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        from .._internal._config import _resolve_cuda

        resolved_lam, resolved_wd = resolve_weight_decay(lambda_, weight_decay)
        self.factors = factors
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq = max_seq
        self.dropout = dropout
        self.mask_prob = mask_prob
        self.learning_rate = learning_rate
        self.lambda_ = resolved_lam
        self.weight_decay = resolved_wd
        self.n_negatives = n_negatives
        self.gbce_t = gbce_t
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        self.use_cuda = _resolve_cuda(cuda_opt)

        self._rust_model: Any = None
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
        from .._internal._type_utils import to_python_scalar

        u_col_opt = kwargs.pop("user_col", transaction_col)
        ts_col = kwargs.pop("timestamp_col", None)

        frame = to_pandas_frame(data)
        u_col = u_col_opt or str(frame.columns[0])
        i_col = item_col or str(frame.columns[1])
        if ts_col is not None:
            frame = frame.sort_values([u_col, ts_col], kind="stable")

        model = cls(verbose=verbose, **kwargs)
        grouped = frame.groupby(u_col, sort=False)[i_col].apply(list)
        model._user_labels = [to_python_scalar(u) for u in grouped.index.tolist()]
        model._pending_sequences = [[to_python_scalar(it) for it in row] for row in grouped.tolist()]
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

        if sequences is None:
            pending_seqs = getattr(self, "_pending_sequences", None)
            pending_df = getattr(self, "_pending_df", None)
            if pending_seqs is not None:
                sequences = pending_seqs
            elif pending_df is not None:
                frame = to_pandas_frame(pending_df)
                u_col = getattr(self, "_pending_user_col", None) or str(frame.columns[0])
                i_col = getattr(self, "_pending_item_col", None) or str(frame.columns[1])
                self._pending_df = None
                sequences = frame.groupby(u_col, sort=False)[i_col].apply(list).tolist()
            else:
                raise ValueError("No sequences provided. Pass a list of lists or use from_transactions() first.")

        from .._rusket import bert4rec_fit_model

        vocab = sorted({item for row in sequences for item in row})
        # 1-based item codes; 0 is PAD and n_items + 1 is MASK.
        self._item_map = {item: idx + 1 for idx, item in enumerate(vocab)}
        self._rev_item_map = {idx + 1: item for idx, item in enumerate(vocab)}
        self._n_items = len(vocab)

        encoded = [[int(self._item_map[item]) for item in row] for row in sequences]
        self._rust_model = bert4rec_fit_model(
            encoded,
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
            resolve_seed(self.seed),
            bool(self.verbose),
        )
        self._item_factors = np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)
        self._user_sequences = {u: list(row) for u, row in enumerate(sequences)}
        self._item_labels = list(vocab)
        self.item_names = [str(item) for item in vocab]
        self._pending_sequences = None
        self.fitted = True
        return self

    def recommend_items(
        self,
        sequence_or_user: Sequence[Any] | int,
        n: int = 10,
        exclude_seen: bool = True,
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
        ensure_fitted(self.fitted)
        assert self._item_factors is not None

        if isinstance(sequence_or_user, (int, np.integer)):
            history: Sequence[Any] = self._user_sequences.get(int(sequence_or_user), [])
        else:
            history = sequence_or_user

        encoded = [int(self._item_map[item]) for item in history if item in self._item_map]
        rust_model = getattr(self, "_rust_model", None)
        if rust_model is not None:
            out_ids, out_scores = rust_model.recommend_batch([encoded], int(n), bool(exclude_seen))
        else:
            from .._rusket import bert4rec_predict

            out_ids, out_scores = bert4rec_predict(
                self._item_factors,
                [encoded],
                self.max_seq,
                bool(exclude_seen),
                self._n_items,
                int(n),
            )

        row_ids, row_scores = out_ids[0], out_scores[0]
        keep = row_ids > 0
        valid_ids = row_ids[keep]
        valid_scores = row_scores[keep]
        mapped = np.array([self._rev_item_map[int(code)] for code in valid_ids], dtype=object)
        return mapped, valid_scores

    @property
    def item_factors(self) -> Any:
        # Shape (n_items + 2, factors); row 0 is PAD and row n_items + 1 is MASK.
        """Item factor matrix (n_items + 2, factors). Row 0 is padding, row n_items+1 is [MASK]."""
        ensure_fitted(self.fitted)
        return self._item_factors

    def _restore_lookup_maps(self) -> None:
        if getattr(self, "_item_map", None) is None:
            self._item_map = {}
        if getattr(self, "_rev_item_map", None) is None:
            self._rev_item_map = {code: lbl for lbl, code in self._item_map.items()}
        if getattr(self, "_user_sequences", None) is None:
            self._user_sequences = {}
        if not hasattr(self, "_pending_df"):
            self._pending_df = None
        if not hasattr(self, "_pending_sequences"):
            self._pending_sequences = None
