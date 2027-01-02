"""Sparse typed item-item prior graphs and exact score attribution dataclasses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from .._internal._compat import to_dataframe
from .._internal._type_utils import detect_dataframe_type, to_python_scalar

__all__ = [
    "FactorContribution",
    "FactorExplanation",
    "ItemContribution",
    "ScoreExplanation",
    "SparsePrior",
]


@dataclass(frozen=True)
class ItemContribution:
    """Single history item's additive contribution to an item-item score.

    Attributes
    ----------
    item_id : int
        Internal contiguous integer index of the contributing history item.
    item_label : Any
        External item label (falls back to ``item_id`` when no label map is present).
    history_weight : float
        Effective weight applied to the history item.
    edge_weight : float
        Model edge weight ``W[item_id, target_item]``.
    contribution : float
        Additive contribution ``history_weight * edge_weight``.
    relations : tuple[str, ...]
        Typed prior relation names associated with the edge ``(item_id, target_item)``.
    """

    item_id: int
    item_label: Any
    history_weight: float
    edge_weight: float
    contribution: float
    relations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this contribution to a JSON-safe dictionary."""
        return {
            "item_id": int(self.item_id),
            "item_label": to_python_scalar(self.item_label),
            "history_weight": float(self.history_weight),
            "edge_weight": float(self.edge_weight),
            "contribution": float(self.contribution),
            "relations": list(self.relations),
        }


@dataclass(frozen=True)
class ScoreExplanation:
    """Additive explanation of a predicted item score over history items.

    Attributes
    ----------
    item_id : int
        Internal contiguous integer index of the explained target item.
    item_label : Any
        External item label (falls back to ``item_id`` when no label map is present).
    total_score : float
        Full predicted score before top-``k`` truncation of ``contributions``.
    bias : float
        Additive bias term.
    residual : float
        Remainder so ``total_score ≈ bias + sum(c.contribution for c in contributions) + residual``.
    contributions : tuple[ItemContribution, ...]
        Top-``k`` contributing history items in ranked order.
    """

    item_id: int
    item_label: Any
    total_score: float
    bias: float
    residual: float
    contributions: tuple[ItemContribution, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this explanation to a JSON-safe dictionary."""
        return {
            "item_id": int(self.item_id),
            "item_label": to_python_scalar(self.item_label),
            "total_score": float(self.total_score),
            "bias": float(self.bias),
            "residual": float(self.residual),
            "contributions": [c.to_dict() for c in self.contributions],
        }


@dataclass(frozen=True)
class FactorContribution:
    """Single latent factor's additive contribution to a dot-product score.

    Attributes
    ----------
    factor_index : int
        Latent factor coordinate index.
    user_value : float
        User latent coordinate value.
    item_value : float
        Item latent coordinate value.
    contribution : float
        Additive contribution ``user_value * item_value``.
    """

    factor_index: int
    user_value: float
    item_value: float
    contribution: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this factor contribution to a JSON-safe dictionary."""
        return {
            "factor_index": int(self.factor_index),
            "user_value": float(self.user_value),
            "item_value": float(self.item_value),
            "contribution": float(self.contribution),
        }


@dataclass(frozen=True)
class FactorExplanation:
    """Additive explanation of a latent-factor dot-product score.

    Attributes
    ----------
    item_id : int
        Internal contiguous integer index of the explained target item.
    item_label : Any
        External item label (falls back to ``item_id`` when no label map is present).
    total_score : float
        Full predicted score including ``bias``.
    bias : float
        Additive bias term.
    residual : float
        Remainder so ``total_score ≈ bias + sum(c.contribution for c in contributions) + residual``.
    contributions : tuple[FactorContribution, ...]
        Top-``k`` contributing latent factors in ranked order.
    """

    item_id: int
    item_label: Any
    total_score: float
    bias: float
    residual: float
    contributions: tuple[FactorContribution, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this factor explanation to a JSON-safe dictionary."""
        return {
            "item_id": int(self.item_id),
            "item_label": to_python_scalar(self.item_label),
            "total_score": float(self.total_score),
            "bias": float(self.bias),
            "residual": float(self.residual),
            "contributions": [c.to_dict() for c in self.contributions],
        }


def _label_for(idx: int, labels: Sequence[Any] | None) -> Any:
    return labels[idx] if labels is not None and 0 <= idx < len(labels) else int(idx)


def _score_explanation_from_rust(
    raw: tuple[float, float, float, Sequence[tuple[int, float, float, float, Sequence[str]]]],
    item_id: int,
    *,
    item_labels: Sequence[Any] | None = None,
) -> ScoreExplanation:
    """Convert the tuple returned by Rust ``explain_*_score`` into :class:`ScoreExplanation`."""
    total, bias, residual, rows = raw
    contribs = tuple(
        ItemContribution(
            item_id=int(hid),
            item_label=_label_for(int(hid), item_labels),
            history_weight=float(hw),
            edge_weight=float(ew),
            contribution=float(c),
            relations=tuple(str(r) for r in rels),
        )
        for hid, hw, ew, c, rels in rows
    )
    return ScoreExplanation(
        item_id=int(item_id),
        item_label=_label_for(int(item_id), item_labels),
        total_score=float(total),
        bias=float(bias),
        residual=float(residual),
        contributions=contribs,
    )


def _factor_explanation_from_rust(
    raw: tuple[float, float, float, Sequence[tuple[int, float, float, float]]],
    item_id: int,
    *,
    item_labels: Sequence[Any] | None = None,
) -> FactorExplanation:
    """Convert the tuple returned by Rust ``explain_factor_score`` into :class:`FactorExplanation`."""
    total, bias, residual, rows = raw
    contribs = tuple(
        FactorContribution(
            factor_index=int(f_idx),
            user_value=float(u_v),
            item_value=float(i_v),
            contribution=float(c),
        )
        for f_idx, u_v, i_v, c in rows
    )
    return FactorExplanation(
        item_id=int(item_id),
        item_label=_label_for(int(item_id), item_labels),
        total_score=float(total),
        bias=float(bias),
        residual=float(residual),
        contributions=contribs,
    )


def _build_active_mask(
    active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None,
    item_map: Mapping[Any, int],
    n_items: int,
) -> np.ndarray | None:
    """Convert an item allowlist or boolean mask array into a contiguous ``bool`` mask."""
    import numpy as np

    if active_items is None:
        return None
    if isinstance(active_items, (str, bytes)):
        raise ValueError("active_items must be an iterable of item labels or a boolean mask, not str/bytes.")
    if isinstance(active_items, np.ndarray) and active_items.dtype == np.bool_:
        if active_items.ndim != 1 or active_items.shape[0] != n_items:
            raise ValueError(f"active_items boolean mask must have shape ({n_items},), got {active_items.shape}.")
        return np.ascontiguousarray(active_items, dtype=np.bool_)
    mask = np.zeros(n_items, dtype=np.bool_)
    for elem in active_items:
        pos = item_map.get(elem)
        if pos is not None and 0 <= pos < n_items:
            mask[pos] = True
    return mask


def _is_nonbool_int(val: Any) -> bool:
    import numpy as np

    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _coerce_i32_1d(values: Sequence[Any] | np.ndarray, field: str) -> np.ndarray:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{field} must be 1-D, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty(0, dtype=np.int32)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{field} must contain integers, got dtype {arr.dtype}.")
    hi = np.iinfo(np.int32).max
    if int(arr.min()) < 0 or int(arr.max()) > hi:
        raise ValueError(f"{field} entries must be in [0, {hi}].")
    return np.ascontiguousarray(arr, dtype=np.int32)


class SparsePrior:
    """Directed sparse typed item-item prior graph backed by pure Rust.

    Supports multi-relation edge provenance, deterministic duplicate aggregation,
    and per-row normalization (``"none"``, ``"l1"``, or ``"l2"``).

    Parameters
    ----------
    inner : rusket._rusket.SparsePrior
        Underlying Rust prior object.
    item_labels : Sequence[Any] | None, optional
        Optional external item labels indexed by contiguous item ID ``0..n_items``.
    """

    def __init__(self, inner: Any, item_labels: Sequence[Any] | None = None) -> None:
        self._rust_prior = inner
        self._item_labels: list[Any] | None = list(item_labels) if item_labels is not None else None
        self._item_map: dict[Any, int] = (
            {lbl: i for i, lbl in enumerate(self._item_labels)} if self._item_labels is not None else {}
        )

    def __repr__(self) -> str:
        return (
            f"SparsePrior(n_items={self.n_items}, nnz={self.nnz}, "
            f"row_norm={self.row_norm!r}, relations={len(self.relation_names)})"
        )

    @property
    def _inner(self) -> Any:
        """Underlying Rust ``SparsePrior`` extension instance."""
        return self._rust_prior

    @property
    def n_items(self) -> int:
        """Number of items (rows and columns) in this prior graph."""
        return int(self._rust_prior.n_items)

    @property
    def nnz(self) -> int:
        """Number of stored non-zero directed edges."""
        return int(self._rust_prior.nnz)

    @property
    def row_norm(self) -> str:
        """Row normalization mode (``"none"``, ``"l1"``, or ``"l2"``)."""
        return str(self._rust_prior.row_norm)

    @property
    def relation_names(self) -> list[str]:
        """Sorted unique relation names stored in this prior graph."""
        return list(self._rust_prior.relation_names)

    @property
    def item_labels(self) -> list[Any] | None:
        """Optional external item labels aligned to contiguous item indices."""
        return list(self._item_labels) if self._item_labels is not None else None

    @classmethod
    def from_edges(
        cls,
        src: Sequence[int] | np.ndarray,
        dst: Sequence[int] | np.ndarray,
        weights: Sequence[float] | np.ndarray,
        n_items: int,
        *,
        relations: Sequence[str] | None = None,
        row_norm: str = "l1",
        relation_weights: Sequence[float] | Mapping[str, float] | None = None,
        drop_self_edges: bool = True,
        item_labels: Sequence[Any] | None = None,
    ) -> SparsePrior:
        """Build a :class:`SparsePrior` from directed COO edge arrays.

        Parameters
        ----------
        src : Sequence[int] | numpy.ndarray
            Source item indices (non-negative integers).
        dst : Sequence[int] | numpy.ndarray
            Destination item indices (non-negative integers).
        weights : Sequence[float] | numpy.ndarray
            Non-negative finite edge weights.
        n_items : int
            Total number of items in the graph.
        relations : Sequence[str] | None, default=None
            Optional per-edge relation labels (e.g. ``"used_for"``, ``"compatible_with"``).
        row_norm : {"none", "l1", "l2"}, default="l1"
            Per-row normalization mode applied after aggregating duplicate edges.
        relation_weights : Sequence[float] | Mapping[str, float] | None, default=None
            Optional relation multipliers. Pass a mapping ``{relation_name: weight}``
            when using ``relations`` or a sequence aligned to sorted unique relation names.
        drop_self_edges : bool, default=True
            Drop edges where ``src == dst``.
        item_labels : Sequence[Any] | None, default=None
            Optional external item labels aligned with ``0..n_items``.

        Returns
        -------
        SparsePrior
            Constructed Rust-backed sparse prior graph.
        """
        import numpy as np

        from .._rusket import SparsePrior as _RustPrior

        s_arr = _coerce_i32_1d(src, "src")
        d_arr = _coerce_i32_1d(dst, "dst")
        w_raw = np.asarray(weights)
        if w_raw.ndim != 1:
            raise ValueError(f"weights must be 1-D, got shape {w_raw.shape}.")
        w_arr = np.ascontiguousarray(w_raw, dtype=np.float32)

        n_edges = s_arr.shape[0]
        if d_arr.shape[0] != n_edges or w_arr.shape[0] != n_edges:
            raise ValueError(
                f"edge array lengths must match: src={n_edges}, dst={d_arr.shape[0]}, weights={w_arr.shape[0]}."
            )
        if item_labels is not None and len(item_labels) != int(n_items):
            raise ValueError(f"item_labels length ({len(item_labels)}) must match n_items ({n_items}).")

        rel_strs = [str(r) for r in relations] if relations is not None else None
        if rel_strs is not None and len(rel_strs) != n_edges:
            raise ValueError(f"relations length ({len(rel_strs)}) must match src length ({n_edges}).")

        rw_vec: list[float] | None = None
        if relation_weights is not None:
            if isinstance(relation_weights, Mapping):
                if rel_strs is None:
                    raise ValueError("relation_weights mapping requires relations to be provided.")
                rw_vec = [float(relation_weights.get(name, 1.0)) for name in sorted(set(rel_strs))]
            else:
                rw_vec = [float(v) for v in relation_weights]

        inner = _RustPrior.from_edges(
            s_arr,
            d_arr,
            w_arr,
            int(n_items),
            relations=rel_strs,
            row_norm=row_norm,
            relation_weights=rw_vec,
            drop_self_edges=bool(drop_self_edges),
        )
        return cls(inner, item_labels=item_labels)

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        src_col: str,
        dst_col: str,
        weight_col: str,
        *,
        relation_col: str | None = None,
        item_labels: Sequence[Any] | None = None,
        n_items: int | None = None,
        row_norm: str = "l1",
        relation_weights: Sequence[float] | Mapping[str, float] | None = None,
        drop_self_edges: bool = True,
    ) -> SparsePrior:
        """Build a :class:`SparsePrior` from a Pandas, Polars, PyArrow, Spark, or DuckDB frame.

        Parameters
        ----------
        df : DataFrame-like
            Edge table containing source, destination, weight, and optional relation columns.
        src_col : str
            Source item column name.
        dst_col : str
            Destination item column name.
        weight_col : str
            Edge weight column name.
        relation_col : str | None, default=None
            Optional relation label column name.
        item_labels : Sequence[Any] | None, default=None
            Optional item universe defining integer index mapping (e.g. ``model.item_names``).
            Edges referencing items outside ``item_labels`` are skipped.
        n_items : int | None, default=None
            Total item count (inferred automatically when omitted).
        row_norm : {"none", "l1", "l2"}, default="l1"
            Per-row normalization mode.
        relation_weights : Sequence[float] | Mapping[str, float] | None, default=None
            Optional per-relation multipliers.
        drop_self_edges : bool, default=True
            Drop self-edges where ``src == dst``.

        Returns
        -------
        SparsePrior
            Constructed Rust-backed sparse prior graph.
        """
        frame = to_dataframe(df)
        if detect_dataframe_type(frame) == "polars":

            def col_list(c: str) -> list[Any]:
                return frame[c].to_list()
        else:
            if hasattr(frame, "to_pandas") and not hasattr(frame, "iloc"):
                frame = frame.to_pandas()

            def col_list(c: str) -> list[Any]:
                return frame[c].tolist()

        src_raw = [to_python_scalar(v) for v in col_list(src_col)]
        dst_raw = [to_python_scalar(v) for v in col_list(dst_col)]
        w_raw = col_list(weight_col)
        rel_raw = [str(to_python_scalar(v)) for v in col_list(relation_col)] if relation_col else None

        if item_labels is not None:
            labels = list(item_labels)
            if n_items is not None and int(n_items) != len(labels):
                raise ValueError(f"n_items ({n_items}) must match len(item_labels) ({len(labels)}).")
            lookup = {lbl: i for i, lbl in enumerate(labels)}
            s_idx: list[int] = []
            d_idx: list[int] = []
            ws: list[float] = []
            rels: list[str] | None = [] if rel_raw is not None else None
            for idx, (s, d, w) in enumerate(zip(src_raw, dst_raw, w_raw, strict=False)):
                si, di = lookup.get(s), lookup.get(d)
                if si is None or di is None:
                    continue
                s_idx.append(si)
                d_idx.append(di)
                ws.append(float(w))
                if rels is not None and rel_raw is not None:
                    rels.append(rel_raw[idx])
            return cls.from_edges(
                s_idx,
                d_idx,
                ws,
                len(labels),
                relations=rels,
                row_norm=row_norm,
                relation_weights=relation_weights,
                drop_self_edges=drop_self_edges,
                item_labels=labels,
            )

        if all(_is_nonbool_int(v) for v in src_raw) and all(_is_nonbool_int(v) for v in dst_raw):
            s_ints = [int(v) for v in src_raw]
            d_ints = [int(v) for v in dst_raw]
            count = int(n_items) if n_items is not None else (max([*s_ints, *d_ints], default=-1) + 1)
            return cls.from_edges(
                s_ints,
                d_ints,
                [float(w) for w in w_raw],
                count,
                relations=rel_raw,
                row_norm=row_norm,
                relation_weights=relation_weights,
                drop_self_edges=drop_self_edges,
            )

        labels = sorted(set(src_raw) | set(dst_raw), key=str)
        count = len(labels) if n_items is None else int(n_items)
        if count < len(labels):
            raise ValueError(f"n_items ({count}) is smaller than unique items in DataFrame ({len(labels)}).")
        lookup = {lbl: i for i, lbl in enumerate(labels)}
        return cls.from_edges(
            [lookup[s] for s in src_raw],
            [lookup[d] for d in dst_raw],
            [float(w) for w in w_raw],
            count,
            relations=rel_raw,
            row_norm=row_norm,
            relation_weights=relation_weights,
            drop_self_edges=drop_self_edges,
            item_labels=labels if len(labels) == count else None,
        )

    def _lookup_node(self, node: Any) -> int | None:
        if not self._item_map:
            return int(node)
        if node in self._item_map:
            return self._item_map[node]
        return int(node) if _is_nonbool_int(node) else None

    def relations_for_edge(self, src: Any, dst: Any) -> list[str]:
        """Return typed relation names attached to directed edge ``src -> dst``."""
        s_idx = self._lookup_node(src)
        d_idx = self._lookup_node(dst)
        if s_idx is None or d_idx is None:
            return []
        return list(self._rust_prior.relations_for_edge(s_idx, d_idx))

    def to_csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return underlying CSR arrays ``(indptr_i64, indices_i32, data_f32)``."""
        import numpy as np

        ip, ix, dt = self._rust_prior.csr()
        return (
            np.asarray(ip, dtype=np.int64),
            np.asarray(ix, dtype=np.int32),
            np.asarray(dt, dtype=np.float32),
        )

    def to_json_str(self) -> str:
        """Serialize the underlying Rust prior graph and relation names to JSON."""
        return str(self._rust_prior.to_json_str())

    @classmethod
    def from_json_str(cls, s: str, *, item_labels: Sequence[Any] | None = None) -> SparsePrior:
        """Deserialize a :class:`SparsePrior` from JSON produced by :meth:`to_json_str`."""
        from .._rusket import SparsePrior as _RustPrior

        return cls(_RustPrior.from_json_str(s), item_labels=item_labels)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "rust_state": self._rust_prior.__getstate__(),
            "item_labels": self._item_labels,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        from .._rusket import SparsePrior as _RustPrior

        self._rust_prior = _RustPrior._from_bytes(state["rust_state"])
        raw_labels = state.get("item_labels")
        self._item_labels = list(raw_labels) if raw_labels is not None else None
        self._item_map = {lbl: i for i, lbl in enumerate(self._item_labels)} if self._item_labels is not None else {}
