"""Zero-dependency ONNX opset-17 export and lazy ``onnxruntime`` serving wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = ["OnnxSession", "export_onnx"]


def _as_f32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _csr_to_dense(
    indptr: Any,
    indices: Any,
    data: Any,
    n_rows: int,
    n_cols: int,
    limit: int,
) -> np.ndarray:
    n_elem = int(n_rows) * int(n_cols)
    if n_elem > limit:
        raise MemoryError(
            f"Refusing to materialize dense ({n_rows}, {n_cols}) matrix ({n_elem:,} elements > "
            f"max_dense_elements={limit:,}) for ONNX export. Pass a higher max_dense_elements "
            "or export a low-rank model (ALS, ELSA, LightFM, GRU4Rec, SASRec)."
        )
    dense = np.zeros((n_rows, n_cols), dtype=np.float32)
    if n_rows == 0:
        return dense
    ip = np.asarray(indptr, dtype=np.int64)
    if ip[0] != 0:
        ix = np.asarray(indices, dtype=np.int32)
        dt = np.asarray(data, dtype=np.float32)
        for r in range(n_rows):
            s = int(ip[r])
            e = int(ip[r + 1])
            if s < e:
                np.add.at(dense[r], ix[s:e], dt[s:e])
        return dense
    nnz = int(ip[n_rows])
    if nnz == 0:
        return dense
    counts = np.diff(ip[: n_rows + 1])
    rows = np.repeat(np.arange(n_rows, dtype=np.intp), counts)
    cols = np.asarray(indices, dtype=np.intp)[:nnz]
    vals = np.asarray(data, dtype=np.float32)[:nnz]
    np.add.at(dense, (rows, cols), vals)
    return dense


def _first_attr(obj: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def export_onnx(
    model: Any,
    path: str | Path,
    *,
    max_dense_elements: int = 250_000_000,
    quantize: Literal["int8", "fp32"] | None = None,
) -> Path:
    """Export a fitted ``rusket`` model to a standard ONNX opset-17 file.

    Encoding happens in **pure Rust with zero external dependencies** (no
    ``onnx``, no ``torch``, no ``onnxruntime`` required to export).

    Supported models:
    - Matrix factorization: ``ALS``, ``eALS``, ``BPR``, ``SVD``, ``NMF``, ``LightGCN``, ``LightFM``
    - Linear / graph: ``EASE``, ``ELSA``, ``SANSA``, ``RP3Beta``, ``ItemKNN``, ``GFCF``, ``CoVisitation``
    - Sequential neural: ``GRU4Rec``, ``SASRec``, ``BERT4Rec``, ``FPMC``
    - Factorization machines: ``FM``
    - Dimensionality reduction: ``PCA``, ``IncrementalPCA``
    """
    from .. import _rusket as _rust

    dst = Path(path)
    dst_str = str(dst)
    kind = type(model).__name__

    if not getattr(model, "fitted", True):
        raise RuntimeError(f"{kind} has not been fitted. Call .fit() first.")

    if quantize not in (None, "fp32", "int8"):
        raise ValueError(f"Unsupported quantize mode {quantize!r}; expected None, 'fp32', or 'int8'.")

    if kind in {"GRU4Rec", "SASRec", "BERT4Rec"}:
        backend = getattr(model, "_rust_model", None)
        if backend is None:
            raise RuntimeError(f"{kind} is missing its Rust backend model.")
        if kind == "GRU4Rec":
            backend.export_onnx(dst_str, quantize=quantize)
        elif quantize is not None:
            raise ValueError(f"quantize={quantize!r} is currently supported only for GRU4Rec.")
        else:
            backend.export_onnx(dst_str)
        return dst

    if quantize is not None:
        raise ValueError(f"quantize={quantize!r} is currently supported only for GRU4Rec.")

    if kind == "ELSA":
        _rust.onnx_export_elsa(dst_str, _as_f32(model.item_factors))
        return dst

    if kind == "EASE":
        _rust.onnx_export_linear(dst_str, "ease", _as_f32(model.item_weights))
        return dst

    if kind == "SANSA":
        n_items = int(model._n_items)
        w1 = _csr_to_dense(model.w1_indptr, model.w1_indices, model.w1_data, n_items, n_items, max_dense_elements)
        w2 = _csr_to_dense(model.w2_indptr, model.w2_indices, model.w2_data, n_items, n_items, max_dense_elements)
        _rust.onnx_export_sansa(dst_str, w1, w2, _as_f32(model.diag_inv))
        return dst

    if kind in {"RP3Beta", "RP3beta", "ItemKNN"}:
        n_items = int(model._n_items)
        w = _csr_to_dense(model.w_indptr, model.w_indices, model.w_data, n_items, n_items, max_dense_elements)
        _rust.onnx_export_linear(dst_str, kind.lower(), w)
        return dst

    if kind == "CoVisitation":
        ip, ix, dt, n_items = model._rust_model.csr()
        n_items_i = int(n_items)
        w = _csr_to_dense(ip, ix, dt, n_items_i, n_items_i, max_dense_elements)
        _rust.onnx_export_linear(dst_str, "covisitation", w)
        return dst

    if kind == "GFCF":
        n_items = int(model._n_items)
        n_users = int(model._n_users)
        alpha = float(model.alpha)
        a_mat = None
        if alpha > 0.0:
            a_mat = _csr_to_dense(
                model.a_norm_indptr,
                model.a_norm_indices,
                model.a_norm_data,
                n_users,
                n_items,
                max_dense_elements,
            )
        vk_raw = getattr(model, "v_k", None)
        vk = _as_f32(vk_raw) if (alpha < 1.0 and vk_raw is not None and vk_raw.size > 0) else None
        _rust.onnx_export_gfcf(dst_str, _as_f32(model.item_norm), alpha, a_mat, vk)
        return dst

    if kind == "FM":
        _rust.onnx_export_fm(dst_str, float(model.w0_), _as_f32(model.w_), _as_f32(model.v_))
        return dst

    if kind == "FPMC":
        if getattr(model, "time_aware", False) and getattr(model, "_vtime", None) is not None:
            raise ValueError("ONNX export does not yet support time_aware=True FPMC models.")
        _rust.onnx_export_fpmc(
            dst_str,
            _as_f32(model._vu),
            _as_f32(model._viu),
            _as_f32(model._vil),
            _as_f32(model._vli),
        )
        return dst

    if kind in {"PCA", "IncrementalPCA"}:
        _rust.onnx_export_pca(dst_str, _as_f32(model.mean_), _as_f32(model.components_))
        return dst

    uf = _first_attr(model, ("_user_factors", "user_factors_", "user_factors"))
    itf = _first_attr(model, ("_item_factors", "item_factors_", "item_factors"))
    if uf is not None and itf is not None:
        ub = getattr(model, "_user_biases", None)
        ib = getattr(model, "_item_biases", None)
        gb = _first_attr(model, ("_global_bias", "_global_mean"))
        _rust.onnx_export_mf(
            dst_str,
            kind.lower(),
            _as_f32(uf),
            _as_f32(itf),
            float(gb) if gb is not None else None,
            _as_f32(ub) if ub is not None else None,
            _as_f32(ib) if ib is not None else None,
        )
        return dst

    raise TypeError(f"ONNX export is not yet supported for {kind}.")


class OnnxSession:
    """Thin serving wrapper around ``onnxruntime.InferenceSession`` (lazy optional import)."""

    def __init__(
        self,
        path: str | Path,
        *,
        providers: list[str] | None = None,
        sess_options: Any = None,
    ) -> None:
        from .._internal._dependencies import import_optional_dependency

        ort = import_optional_dependency("onnxruntime", extra="Install with: pip install 'rusket[onnx]'")
        self.path = Path(path)
        self._session: Any = ort.InferenceSession(
            str(self.path),
            sess_options=sess_options,
            providers=providers or ["CPUExecutionProvider"],
        )

    @property
    def input_names(self) -> list[str]:
        """Names of graph inputs."""
        return [item.name for item in self._session.get_inputs()]

    @property
    def output_names(self) -> list[str]:
        """Names of graph outputs."""
        return [item.name for item in self._session.get_outputs()]

    @property
    def metadata(self) -> dict[str, str]:
        """Custom model metadata properties embedded by ``rusket``."""
        return dict(self._session.get_modelmeta().custom_metadata_map)

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Execute the ONNX graph with the supplied input dictionary."""
        return [np.asarray(arr) for arr in self._session.run(None, feeds)]

    def score_users(self, user_ids: np.ndarray | list[int]) -> np.ndarray:
        """Score all items for a batch of 0-based ``user_ids`` (MF models)."""
        return self.run({"user_ids": np.asarray(user_ids, dtype=np.int64)})[0]

    def recommend(
        self,
        feeds: dict[str, np.ndarray],
        k: int = 10,
        exclude_seen: list[set[int]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the ONNX model and return top-``k`` ``(item_ids, scores)`` per row."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        scores = np.asarray(self.run(feeds)[0], dtype=np.float32)
        n_rows, n_items = scores.shape
        if k == 0 or n_items == 0:
            return np.empty((n_rows, 0), dtype=np.int64), np.empty((n_rows, 0), dtype=np.float32)

        all_items = np.arange(n_items, dtype=np.int64)
        picks_id: list[np.ndarray] = []
        picks_sc: list[np.ndarray] = []
        width = 0

        for r in range(n_rows):
            row = scores[r]
            valid = np.isfinite(row)
            if exclude_seen is not None and r < len(exclude_seen) and exclude_seen[r]:
                seen = [i for i in exclude_seen[r] if 0 <= i < n_items]
                if seen:
                    valid[seen] = False
            cand = all_items[valid]
            take = min(k, cand.size)
            if take == 0:
                picks_id.append(np.empty(0, dtype=np.int64))
                picks_sc.append(np.empty(0, dtype=np.float32))
                continue
            cand_scores = row[cand]
            order = np.lexsort((cand, -cand_scores))[:take]
            picks_id.append(cand[order])
            picks_sc.append(cand_scores[order])
            if take > width:
                width = take

        out_ids = np.full((n_rows, width), -1, dtype=np.int64)
        out_scores = np.full((n_rows, width), -np.inf, dtype=np.float32)
        for r, (ids, scs) in enumerate(zip(picks_id, picks_sc, strict=True)):
            if ids.size:
                out_ids[r, : ids.size] = ids
                out_scores[r, : scs.size] = scs
        return out_ids, out_scores
