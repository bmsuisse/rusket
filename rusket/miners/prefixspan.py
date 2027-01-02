"""Sequential Pattern Mining (PrefixSpan)."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

from .. import _rusket as _rust
from .._internal._compat import to_dataframe
from .._internal._dependencies import import_optional_dependency
from .._internal._type_utils import try_import_polars
from ..model import Miner
from ..model._base import _reject_unknown_kwargs
from ..model._miner import _validate_max_len, _validate_min_support

if TYPE_CHECKING:
    import pandas as pd


def _lists_to_csr(sequences: list[list[int]]) -> tuple[Any, Any]:
    import numpy as np

    indptr = [0]
    flat: list[int] = []
    for seq in sequences:
        flat.extend(seq)
        indptr.append(len(flat))
    return np.array(indptr, dtype=np.uintp), np.array(flat, dtype=np.uint32)


def _format_seq_result(supports: Any, patterns: list[Any], pd: Any) -> pd.DataFrame:
    return (
        pd.DataFrame({"support": supports, "sequence": patterns})
        .sort_values(by="support", ascending=False)
        .reset_index(drop=True)
    )


class PrefixSpan(Miner):
    """Sequential Pattern Mining (PrefixSpan) model.

    This class discovers frequent sequences of items across multiple users/sessions.
    """

    def __init__(
        self,
        data: list[list[int]],
        min_support: int | float,
        max_len: int | None = None,
        item_mapping: dict[int, Any] | None = None,
    ):
        """Initialize PrefixSpan with an already-formatted sequence list.

        Parameters
        ----------
        data : list of list of int
            A list of sequences, where each sequence is a list of integers representing items.
        min_support : int
            The minimum absolute support (number of sequences a pattern must appear in).
        max_len : int, optional
            The maximum length of the sequential patterns to mine.
        item_mapping : dict, optional
            A mapping from integer IDs back to original item names.
        """
        super().__init__(data, item_names=None)
        self.min_support = min_support
        self.max_len = max_len
        self.item_mapping = item_mapping

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> PrefixSpan:
        """Initialize the PrefixSpan model from an event log DataFrame.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing users, timestamps, and items.
        user_col : str
            Column name identifying the sequence (e.g., user_id or session_id).
        time_col : str
            Column name for ordering events.
        item_col : str
            Column name for the items.
        min_support : int
            The minimum absolute support required.
        max_len : int | None, default=None
            The maximum length of the sequential patterns to mine.
        """
        del verbose
        user_col = kwargs.pop("user_col", transaction_col)
        time_col = kwargs.pop("time_col", None)
        timestamp_col = kwargs.pop("timestamp_col", None)
        if time_col is None:
            time_col = timestamp_col
        min_support = kwargs.pop("min_support", 1)
        max_len = kwargs.pop("max_len", None)
        _reject_unknown_kwargs("PrefixSpan.from_transactions", kwargs)

        if user_col is None:
            raise ValueError("user_col (or transaction_col) is required for PrefixSpan")
        if time_col is None:
            raise ValueError("time_col is required for PrefixSpan")
        if item_col is None:
            raise ValueError("item_col is required for PrefixSpan")

        seqs, mapping = sequences_from_event_log(data, user_col, time_col, item_col)
        return cls(seqs, min_support, max_len, mapping)

    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Mine sequential patterns using PrefixSpan.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing 'support' and 'sequence' columns.
            Sequences are mapped back to original item names if `from_transactions` was used.
        """
        min_supp = kwargs.pop("min_support", self.min_support)
        max_len = _validate_max_len(kwargs.pop("max_len", self.max_len))
        _reject_unknown_kwargs("PrefixSpan.mine", kwargs)

        pd = import_optional_dependency("pandas")
        is_csr = isinstance(self.data, tuple) and len(self.data) == 2 and hasattr(self.data[0], "dtype")

        if isinstance(min_supp, float):
            _validate_min_support(min_supp)
            n_seqs = len(self.data[0]) - 1 if is_csr else len(self.data)
            cand = max(1, math.ceil(min_supp * n_seqs))
            while cand > 1 and (cand - 1) / n_seqs >= min_supp:
                cand -= 1
            min_count = cand
        elif isinstance(min_supp, bool) or not isinstance(min_supp, int) or min_supp < 1:
            raise ValueError(f"`min_support` must be a positive int or a float in (0, 1]. Got {min_supp!r}.")
        else:
            min_count = min_supp

        from typing import cast

        indptr, indices = self.data if is_csr else _lists_to_csr(cast("list[list[int]]", self.data))
        supports, patterns = _rust.prefixspan_mine_py(indptr, indices, int(min_count), max_len)
        if self.item_mapping is not None:
            mapping = self.item_mapping
            patterns = [[mapping.get(i, i) for i in seq] for seq in patterns]

        res = _format_seq_result(supports, patterns, pd)
        self._result = res
        self.fitted = True
        return res

    @classmethod
    def mine_grouped(  # ty: ignore[incompatible-method-override]
        cls,
        df: Any,
        group_col: str,
        user_col: str,
        time_col: str,
        item_col: str,
        min_support: int = 1,
        max_len: int | None = None,
    ) -> Any:
        """Distribute Sequential Pattern Mining (PrefixSpan) across PySpark partitions.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            The input PySpark DataFrame (event log).
        group_col : str
            The column to group by (e.g. `store_id`).
        user_col : str
            The column identifying the sequence within each group.
        time_col : str
            The column used for ordering events within a sequence.
        item_col : str
            The column containing the items.
        min_support : int | float, default=1
            The minimum absolute support (number of sequences), or a float percent.
        max_len : int | None, default=None
            Maximum length of the sequential patterns to mine.

        Returns
        -------
        pyspark.sql.DataFrame
            A PySpark DataFrame containing group_col, support, and sequence.
        """
        from ..integrations.grouped import prefixspan_grouped

        return prefixspan_grouped(
            df=df,
            group_col=group_col,
            user_col=user_col,
            time_col=time_col,
            item_col=item_col,
            min_support=min_support,
            max_len=max_len,
        )


def prefixspan(
    sequences: list[list[int]],
    min_support: int | float,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Mine sequential patterns using the PrefixSpan algorithm.

    This function discovers frequent sequences of items across multiple users/sessions.
    Currently, this assumes sequences where each event consists of a single item
    (e.g., a sequence of page views or a sequence of individual products bought over time).

    Parameters
    ----------
    sequences : list of list of int
        A list of sequences, where each sequence is a list of integers representing items.
        Example: `[[1, 2, 3], [1, 3], [2, 3]]`.
    min_support : int | float
        The minimum absolute support (number of sequences a pattern must appear in), or float percent.
    max_len : int, optional
        The maximum length of the sequential patterns to mine.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing 'support' and 'sequence' columns.
    """
    warnings.warn(
        "rusket.prefixspan() is deprecated. Use PrefixSpan.from_transactions() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    pd = import_optional_dependency("pandas")
    indptr, indices = _lists_to_csr(sequences)
    min_count = max(1, int(min_support * len(sequences))) if isinstance(min_support, float) else int(min_support)
    supports, patterns = _rust.prefixspan_mine_py(indptr, indices, min_count, max_len)
    return _format_seq_result(supports, patterns, pd)


def sequences_from_event_log(
    df: Any,
    user_col: str,
    time_col: str,
    item_col: str,
) -> tuple[list[list[int]], dict[int, Any]]:
    """Convert an event log DataFrame into the sequence format required by PrefixSpan.

    Accepts Pandas, Polars, or PySpark DataFrames. Data is grouped by `user_col`,
    ordered by `time_col`, and `item_col` values are collected into sequences.

    Parameters
    ----------
    df : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
        Event log containing users, timestamps, and items.
    user_col : str
        Column name identifying the sequence (e.g., user_id or session_id).
    time_col : str
        Column name for ordering events.
    item_col : str
        Column name for the items.

    Returns
    -------
    tuple of (indptr, indices, item_mapping)
        - indptr: CSR-style index pointer list.
        - indices: Flattened item index list.
        - item_mapping: A dictionary mapping the integer IDs back to the original item labels.
    """
    import numpy as np

    pd = import_optional_dependency("pandas")
    data = to_dataframe(df)
    pl, has_polars = try_import_polars()

    if has_polars and pl is not None and isinstance(data, pl.DataFrame):
        ordered = data.sort([user_col, time_col])
        uniques = ordered[item_col].unique(maintain_order=True).to_list()
        to_id = {v: i for i, v in enumerate(uniques)}
        idx_to_item = dict(enumerate(uniques))
        mapped = ordered.with_columns(pl.col(item_col).replace(to_id).cast(pl.UInt32).alias("_mapped_items"))
        indices = mapped["_mapped_items"].to_numpy()
        sizes = mapped.group_by(user_col, maintain_order=True).len()["len"].to_numpy()
    elif isinstance(data, pd.DataFrame):
        ordered = data.sort_values(by=[user_col, time_col])
        uniques = ordered[item_col].unique()
        to_id = {v: i for i, v in enumerate(uniques)}
        idx_to_item = dict(enumerate(uniques))
        indices = ordered[item_col].map(to_id).to_numpy(dtype=np.uint32)
        sizes = ordered.groupby(user_col, sort=False).size().to_numpy()
    else:
        raise TypeError(f"Expected Pandas, Polars, or PySpark DataFrame, got {type(data)}")

    indptr = np.zeros(len(sizes) + 1, dtype=np.uintp)
    np.cumsum(sizes, out=indptr[1:])
    return (indptr, indices), idx_to_item  # type: ignore
