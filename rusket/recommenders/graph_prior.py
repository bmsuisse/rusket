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


def _resolve_item_label(item_id: int, item_labels: Sequence[Any] | None) -> Any:
    if item_labels is not None and 0 <= item_id < len(item_labels):
        return item_labels[item_id]
    return int(item_id)


def _score_explanation_from_rust(
    raw: tuple[float, float, float, Sequence[tuple[int, float, float, float, Sequence[str]]]],
    item_id: int,
    *,
    item_labels: Sequence[Any] | None = None,
) -> ScoreExplanation:
    """Convert the tuple returned by Rust ``explain_*_score`` into :class:`ScoreExplanation`."""
    total_score, bias, residual, raw_contribs = raw
    contributions = tuple(
        ItemContribution(
            item_id=int(h_id),
            item_label=_resolve_item_label(int(h_id), item_labels),
            history_weight=float(h_w),
            edge_weight=float(e_w),
            contribution=float(contrib),
            relations=tuple(str(r) for r in rels),
        )
        for h_id, h_w, e_w, contrib, rels in raw_contribs
    )
    return ScoreExplanation(
        item_id=int(item_id),
        item_label=_resolve_item_label(int(item_id), item_labels),
        total_score=float(total_score),
        bias=float(bias),
        residual=float(residual),
        contributions=contributions,
    )


def _factor_explanation_from_rust(
    raw: tuple[float, float, float, Sequence[tuple[int, float, float, float]]],
    item_id: int,
    *,
    item_labels: Sequence[Any] | None = None,
) -> FactorExplanation:
    """Convert the tuple returned by Rust ``explain_factor_score`` into :class:`FactorExplanation`."""
    total_score, bias, residual, raw_contribs = raw
    contributions = tuple(
        FactorContribution(
            factor_index=int(f_idx),
            user_value=float(u_val),
            item_value=float(i_val),
            contribution=float(contrib),
        )
        for f_idx, u_val, i_val, contrib in raw_contribs
    )
    return FactorExplanation(
        item_id=int(item_id),
        item_label=_resolve_item_label(int(item_id), item_labels),
        total_score=float(total_score),
        bias=float(bias),
        residual=float(residual),
        contributions=contributions,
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
    for it in active_items:
        idx = item_map.get(it)
        if idx is not None and 0 <= idx < n_items:
            mask[idx] = True
    return mask


def _is_int_like(val: Any) -> bool:
    import numpy as np

    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _to_i32_edge_array(values: Sequence[Any] | np.ndarray, name: str) -> np.ndarray:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty(0, dtype=np.int32)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integers, got dtype {arr.dtype}.")
    if int(arr.min()) < 0 or int(arr.max()) > np.iinfo(np.int32).max:
        raise ValueError(f"{name} entries must be in [0, {np.iinfo(np.int32).max}].")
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
            {label: idx for idx, label in enumerate(self._item_labels)} if self._item_labels is not None else {}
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

        from .._rusket import SparsePrior as _PySparsePrior  # type: ignore[attr-defined]

        src_arr = _to_i32_edge_array(src, "src")
        dst_arr = _to_i32_edge_array(dst, "dst")
        w_arr = np.asarray(weights)
        if w_arr.ndim != 1:
            raise ValueError(f"weights must be 1-D, got shape {w_arr.shape}.")
        w_arr = np.ascontiguousarray(w_arr, dtype=np.float32)

        if src_arr.shape[0] != dst_arr.shape[0] or src_arr.shape[0] != w_arr.shape[0]:
            raise ValueError(
                f"edge array lengths must match: src={src_arr.shape[0]}, dst={dst_arr.shape[0]}, weights={w_arr.shape[0]}."
            )

        if item_labels is not None and len(item_labels) != int(n_items):
            raise ValueError(f"item_labels length ({len(item_labels)}) must match n_items ({n_items}).")

        rel_list = [str(r) for r in relations] if relations is not None else None
        if rel_list is not None and len(rel_list) != src_arr.shape[0]:
            raise ValueError(f"relations length ({len(rel_list)}) must match src length ({src_arr.shape[0]}).")

        rel_weights_list: list[float] | None = None
        if relation_weights is not None:
            if isinstance(relation_weights, Mapping):
                if rel_list is None:
                    raise ValueError("relation_weights mapping requires relations to be provided.")
                sorted_names = sorted(set(rel_list))
                rel_weights_list = [float(relation_weights.get(name, 1.0)) for name in sorted_names]
            else:
                rel_weights_list = [float(w) for w in relation_weights]

        inner = _PySparsePrior.from_edges(
            src_arr,
            dst_arr,
            w_arr,
            int(n_items),
            relations=rel_list,
            row_norm=row_norm,
            relation_weights=rel_weights_list,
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
        kind = detect_dataframe_type(frame)

        if kind == "polars":
            src_raw = [to_python_scalar(v) for v in frame[src_col].to_list()]
            dst_raw = [to_python_scalar(v) for v in frame[dst_col].to_list()]
            w_raw = frame[weight_col].to_list()
            rel_raw = [str(to_python_scalar(v)) for v in frame[relation_col].to_list()] if relation_col else None
        else:
            if hasattr(frame, "to_pandas") and not hasattr(frame, "iloc"):
                frame = frame.to_pandas()
            src_raw = [to_python_scalar(v) for v in frame[src_col].tolist()]
            dst_raw = [to_python_scalar(v) for v in frame[dst_col].tolist()]
            w_raw = frame[weight_col].tolist()
            rel_raw = [str(to_python_scalar(v)) for v in frame[relation_col].tolist()] if relation_col else None

        labels: list[Any] | None
        if item_labels is not None:
            labels = list(item_labels)
            if n_items is not None and int(n_items) != len(labels):
                raise ValueError(f"n_items ({n_items}) must match len(item_labels) ({len(labels)}).")
            resolved_n_items = len(labels)
            item_map = {lbl: idx for idx, lbl in enumerate(labels)}
            src_idx: list[int] = []
            dst_idx: list[int] = []
            kept_w: list[float] = []
            kept_rel: list[str] | None = [] if rel_raw is not None else None
            for i, (s, d, w) in enumerate(zip(src_raw, dst_raw, w_raw, strict=False)):
                si = item_map.get(s)
                di = item_map.get(d)
                if si is None or di is None:
                    continue
                src_idx.append(si)
                dst_idx.append(di)
                kept_w.append(float(w))
                if kept_rel is not None and rel_raw is not None:
                    kept_rel.append(rel_raw[i])
            return cls.from_edges(
                src_idx,
                dst_idx,
                kept_w,
                resolved_n_items,
                relations=kept_rel,
                row_norm=row_norm,
                relation_weights=relation_weights,
                drop_self_edges=drop_self_edges,
                item_labels=labels,
            )

        all_int = all(_is_int_like(v) for v in src_raw) and all(_is_int_like(v) for v in dst_raw)
        if all_int:
            src_ints = [int(v) for v in src_raw]
            dst_ints = [int(v) for v in dst_raw]
            if n_items is None:
                resolved_n_items = max([*src_ints, *dst_ints], default=-1) + 1
            else:
                resolved_n_items = int(n_items)
            return cls.from_edges(
                src_ints,
                dst_ints,
                [float(w) for w in w_raw],
                resolved_n_items,
                relations=rel_raw,
                row_norm=row_norm,
                relation_weights=relation_weights,
                drop_self_edges=drop_self_edges,
            )

        labels = sorted(set(src_raw) | set(dst_raw), key=str)
        if n_items is not None:
            resolved_n_items = int(n_items)
            if resolved_n_items < len(labels):
                raise ValueError(
                    f"n_items ({resolved_n_items}) is smaller than unique items in DataFrame ({len(labels)})."
                )
        else:
            resolved_n_items = len(labels)
        item_map = {lbl: idx for idx, lbl in enumerate(labels)}
        return cls.from_edges(
            [item_map[s] for s in src_raw],
            [item_map[d] for d in dst_raw],
            [float(w) for w in w_raw],
            resolved_n_items,
            relations=rel_raw,
            row_norm=row_norm,
            relation_weights=relation_weights,
            drop_self_edges=drop_self_edges,
            item_labels=labels if len(labels) == resolved_n_items else None,
        )

    def relations_for_edge(self, src: Any, dst: Any) -> list[str]:
        """Return typed relation names attached to directed edge ``src -> dst``."""
        if self._item_map:
            if src in self._item_map:
                s_idx = self._item_map[src]
            elif _is_int_like(src):
                s_idx = int(src)
            else:
                return []
            if dst in self._item_map:
                d_idx = self._item_map[dst]
            elif _is_int_like(dst):
                d_idx = int(dst)
            else:
                return []
        else:
            s_idx = int(src)
            d_idx = int(dst)
        return list(self._rust_prior.relations_for_edge(s_idx, d_idx))

    def to_csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return underlying CSR arrays ``(indptr_i64, indices_i32, data_f32)``."""
        import numpy as np

        indptr, indices, data = self._rust_prior.csr()
        return (
            np.asarray(indptr, dtype=np.int64),
            np.asarray(indices, dtype=np.int32),
            np.asarray(data, dtype=np.float32),
        )

    def to_json_str(self) -> str:
        """Serialize the underlying Rust prior graph and relation names to JSON."""
        return str(self._rust_prior.to_json_str())

    @classmethod
    def from_json_str(cls, s: str, *, item_labels: Sequence[Any] | None = None) -> SparsePrior:
        """Deserialize a :class:`SparsePrior` from JSON produced by :meth:`to_json_str`."""
        from .._rusket import SparsePrior as _PySparsePrior  # type: ignore[attr-defined]

        inner = _PySparsePrior.from_json_str(s)
        return cls(inner, item_labels=item_labels)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "rust_state": self._rust_prior.__getstate__(),
            "item_labels": self._item_labels,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        from .._rusket import SparsePrior as _PySparsePrior  # type: ignore[attr-defined]

        self._rust_prior = _PySparsePrior._from_bytes(state["rust_state"])
        self._item_labels = list(state["item_labels"]) if state.get("item_labels") is not None else None
        self._item_map = (
            {label: idx for idx, label in enumerate(self._item_labels)} if self._item_labels is not None else {}
        )
