"""Zero-dependency ONNX opset-17 export and lazy ``onnxruntime`` serving wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np


def _csr_to_dense_checked(
    indptr: Any,
    indices: Any,
    data: Any,
    n_rows: int,
    n_cols: int,
    max_dense_elements: int,
) -> np.ndarray:
    total = int(n_rows) * int(n_cols)
    if total > max_dense_elements:
        raise MemoryError(
            f"Refusing to materialize dense ({n_rows}, {n_cols}) matrix ({total:,} elements > "
            f"max_dense_elements={max_dense_elements:,}) for ONNX export. Pass a higher max_dense_elements "
            "or export a low-rank model (ALS, ELSA, LightFM, GRU4Rec, SASRec)."
        )
    out = np.zeros((n_rows, n_cols), dtype=np.float32)
    ip = np.asarray(indptr, dtype=np.int64)
    ix = np.asarray(indices, dtype=np.int32)
    dt = np.asarray(data, dtype=np.float32)
    for r in range(n_rows):
        s = int(ip[r])
        e = int(ip[r + 1])
        if s < e:
            np.add.at(out[r], ix[s:e], dt[s:e])
    return out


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
    from .. import _rusket as _rust  # type: ignore[attr-defined]

    out_path = Path(path)
    out_str = str(out_path)
    cls_name = type(model).__name__

    if not getattr(model, "fitted", True):
        raise RuntimeError(f"{cls_name} has not been fitted. Call .fit() first.")

    if quantize not in (None, "fp32", "int8"):
        raise ValueError(f"Unsupported quantize mode {quantize!r}; expected None, 'fp32', or 'int8'.")

    # 1. Rust-resident neural sequential models
    if cls_name in {"GRU4Rec", "SASRec", "BERT4Rec"}:
        rust_model = getattr(model, "_rust_model", None)
        if rust_model is None:
            raise RuntimeError(f"{cls_name} is missing its Rust backend model.")
        if cls_name == "GRU4Rec":
            rust_model.export_onnx(out_str, quantize=quantize)
        elif quantize is not None:
            raise ValueError(f"quantize={quantize!r} is currently supported only for GRU4Rec.")
        else:
            rust_model.export_onnx(out_str)
        return out_path

    if quantize is not None:
        raise ValueError(f"quantize={quantize!r} is currently supported only for GRU4Rec.")

    # 2. ELSA (exact low-rank zero-diagonal: (x @ A) @ A^T - x)
    if cls_name == "ELSA":
        factors = np.ascontiguousarray(model.item_factors, dtype=np.float32)
        _rust.onnx_export_elsa(out_str, factors)
        return out_path

    # 3. EASE (dense square item-item matrix)
    if cls_name == "EASE":
        weights = np.ascontiguousarray(model.item_weights, dtype=np.float32)
        _rust.onnx_export_linear(out_str, "ease", weights)
        return out_path

    # 4. SANSA (dense materialized W1, W2, diag_inv)
    if cls_name == "SANSA":
        n_items = int(model._n_items)
        w1 = _csr_to_dense_checked(
            model.w1_indptr, model.w1_indices, model.w1_data, n_items, n_items, max_dense_elements
        )
        w2 = _csr_to_dense_checked(
            model.w2_indptr, model.w2_indices, model.w2_data, n_items, n_items, max_dense_elements
        )
        diag_inv = np.ascontiguousarray(model.diag_inv, dtype=np.float32)
        _rust.onnx_export_sansa(out_str, w1, w2, diag_inv)
        return out_path

    # 5. RP3Beta / ItemKNN (sparse CSR similarity matrix -> dense linear graph)
    if cls_name in {"RP3Beta", "RP3beta", "ItemKNN"}:
        n_items = int(model._n_items)
        w = _csr_to_dense_checked(model.w_indptr, model.w_indices, model.w_data, n_items, n_items, max_dense_elements)
        _rust.onnx_export_linear(out_str, cls_name.lower(), w)
        return out_path

    # 6. CoVisitation (sparse CSR top-K matrix -> dense linear graph)
    if cls_name == "CoVisitation":
        ip, ix, dt, n_items = model._rust_model.csr()
        w = _csr_to_dense_checked(ip, ix, dt, int(n_items), int(n_items), max_dense_elements)
        _rust.onnx_export_linear(out_str, "covisitation", w)
        return out_path

    # 7. GFCF (exact normalized 2-hop + low-pass SVD filter)
    if cls_name == "GFCF":
        n_items = int(model._n_items)
        n_users = int(model._n_users)
        alpha = float(model.alpha)
        item_norm = np.ascontiguousarray(model.item_norm, dtype=np.float32)
        a_dense = None
        if alpha > 0.0:
            a_dense = _csr_to_dense_checked(
                model.a_norm_indptr,
                model.a_norm_indices,
                model.a_norm_data,
                n_users,
                n_items,
                max_dense_elements,
            )
        v_k = None
        if alpha < 1.0 and getattr(model, "v_k", None) is not None and model.v_k.size > 0:
            v_k = np.ascontiguousarray(model.v_k, dtype=np.float32)
        _rust.onnx_export_gfcf(out_str, item_norm, alpha, a_dense, v_k)
        return out_path

    # 8. FM (exact O(nk) CTR model -> sigmoid probability)
    if cls_name == "FM":
        w0 = float(model.w0_)
        w = np.ascontiguousarray(model.w_, dtype=np.float32)
        v = np.ascontiguousarray(model.v_, dtype=np.float32)
        _rust.onnx_export_fm(out_str, w0, w, v)
        return out_path

    # 9. FPMC (MF + 1-step Markov chain)
    if cls_name == "FPMC":
        _rust.onnx_export_fpmc(
            out_str,
            np.ascontiguousarray(model._vu, dtype=np.float32),
            np.ascontiguousarray(model._viu, dtype=np.float32),
            np.ascontiguousarray(model._vil, dtype=np.float32),
            np.ascontiguousarray(model._vli, dtype=np.float32),
        )
        return out_path

    # 10. PCA / IncrementalPCA
    if cls_name in {"PCA", "IncrementalPCA"}:
        mean = np.ascontiguousarray(model.mean_, dtype=np.float32)
        components = np.ascontiguousarray(model.components_, dtype=np.float32)
        _rust.onnx_export_pca(out_str, mean, components)
        return out_path

    # 11. Matrix factorization family: ALS, eALS, BPR, SVD, NMF, LightGCN, LightFM
    uf = getattr(model, "_user_factors", None)
    itf = getattr(model, "_item_factors", None)
    if uf is None:
        uf = getattr(model, "user_factors_", None)
    if itf is None:
        itf = getattr(model, "item_factors_", None)
    if uf is None or itf is None:
        uf = getattr(model, "user_factors", None)
        itf = getattr(model, "item_factors", None)

    if uf is not None and itf is not None:
        ub = getattr(model, "_user_biases", None)
        ib = getattr(model, "_item_biases", None)
        gb = getattr(model, "_global_bias", None)
        if gb is None:
            gb = getattr(model, "_global_mean", None)
        if ub is not None:
            ub = np.ascontiguousarray(ub, dtype=np.float32)
        if ib is not None:
            ib = np.ascontiguousarray(ib, dtype=np.float32)
        gb_f = float(gb) if gb is not None else None
        _rust.onnx_export_mf(
            out_str,
            cls_name.lower(),
            np.ascontiguousarray(uf, dtype=np.float32),
            np.ascontiguousarray(itf, dtype=np.float32),
            gb_f,
            ub,
            ib,
        )
        return out_path

    raise TypeError(f"ONNX export is not yet supported for {cls_name}.")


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

        ort = import_optional_dependency(
            "onnxruntime",
            extra="Install with: pip install 'rusket[onnx]'",
        )
        self.path = Path(path)
        self._session: Any = ort.InferenceSession(
            str(self.path),
            sess_options=sess_options,
            providers=providers or ["CPUExecutionProvider"],
        )

    @property
    def input_names(self) -> list[str]:
        """Names of graph inputs."""
        return [inp.name for inp in self._session.get_inputs()]

    @property
    def output_names(self) -> list[str]:
        """Names of graph outputs."""
        return [out.name for out in self._session.get_outputs()]

    @property
    def metadata(self) -> dict[str, str]:
        """Custom model metadata properties embedded by ``rusket``."""
        return dict(self._session.get_modelmeta().custom_metadata_map)

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Execute the ONNX graph with the supplied input dictionary."""
        return [np.asarray(o) for o in self._session.run(None, feeds)]

    def score_users(self, user_ids: np.ndarray | list[int]) -> np.ndarray:
        """Score all items for a batch of 0-based ``user_ids`` (MF models)."""
        ids = np.asarray(user_ids, dtype=np.int64)
        return self.run({"user_ids": ids})[0]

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
            return (
                np.empty((n_rows, 0), dtype=np.int64),
                np.empty((n_rows, 0), dtype=np.float32),
            )

        row_ids_list: list[np.ndarray] = []
        row_scores_list: list[np.ndarray] = []
        for r in range(n_rows):
            row = scores[r]
            if exclude_seen is not None and r < len(exclude_seen) and exclude_seen[r]:
                excluded = np.zeros(n_items, dtype=bool)
                valid_seen = [idx for idx in exclude_seen[r] if 0 <= idx < n_items]
                if valid_seen:
                    excluded[valid_seen] = True
                elig = np.flatnonzero(~excluded)
            else:
                elig = np.arange(n_items, dtype=np.int64)

            take = min(k, len(elig))
            if take == 0:
                row_ids_list.append(np.empty(0, dtype=np.int64))
                row_scores_list.append(np.empty(0, dtype=np.float32))
                continue

            elig_scores = row[elig]
            if take < len(elig):
                part = np.argpartition(elig_scores, -take)[-take:]
                cand_ids = np.sort(elig[part])
                cand_scores = row[cand_ids]
            else:
                cand_ids = elig
                cand_scores = elig_scores
            order = np.argsort(-cand_scores, kind="stable")
            row_ids_list.append(cand_ids[order])
            row_scores_list.append(cand_scores[order])

        max_take = max((len(ids) for ids in row_ids_list), default=0)
        out_ids = np.full((n_rows, max_take), -1, dtype=np.int64)
        out_scores = np.full((n_rows, max_take), -np.inf, dtype=np.float32)
        for r, (ids, scs) in enumerate(zip(row_ids_list, row_scores_list, strict=True)):
            m = len(ids)
            if m > 0:
                out_ids[r, :m] = ids
                out_scores[r, :m] = scs
        return out_ids, out_scores
