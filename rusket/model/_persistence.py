"""Model persistence (save/load) for rusket models.

Supports two formats:

1. **Portable ``.rusket`` directory format** (recommended): triggered when
   ``path`` ends with ``.rusket`` (or is an existing directory on load).
   Writes ``manifest.json`` (class metadata and JSON-serializable scalars/lists)
   and ``tensors.safetensors`` (via ``safetensors.numpy`` when installed) or
   ``tensors.npz`` (via ``numpy.savez`` fallback). Does **not** use ``pickle``.
2. **Legacy pickle format** (``.pkl`` etc.): preserved for backward
   compatibility. Assumes model files come from a trusted source — loading an
   untrusted pickle file can execute arbitrary code.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import stat
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

_I64_ATTRS = (
    "w_indptr",
    "_fit_indptr",
    "w1_indptr",
    "w2_indptr",
    "a_norm_indptr",
    "a_norm_t_indptr",
)
_I32_ATTRS = (
    "w_indices",
    "_fit_indices",
    "w1_indices",
    "w2_indices",
    "a_norm_indices",
    "a_norm_t_indices",
)
_F32_ATTRS = (
    "w_data",
    "_fit_data",
    "_user_factors",
    "_item_factors",
    "_user_biases",
    "_item_biases",
    "_user_factors_flat",
    "_item_factors_flat",
    "_user_biases_f32",
    "_item_biases_f32",
    "_y_factors",
    "_item_weights",
    "item_weights",
    "_item_pop_weights",
    "user_factors_",
    "item_factors_",
    "w_",
    "v_",
    "w1_data",
    "w2_data",
    "diag_inv",
    "user_norm",
    "item_norm",
    "v_k",
    "a_norm_data",
    "a_norm_t_data",
    "_user_feature_embeddings",
    "_item_feature_embeddings",
    "_user_feature_biases",
    "_item_feature_biases",
    "_vu",
    "_viu",
    "_vil",
    "_vli",
    "_vtime",
    "_item_emb",
    "_time_emb",
)

_RUST_DTYPE_ATTRS: dict[str, str] = {
    **dict.fromkeys(_I64_ATTRS, "int64"),
    **dict.fromkeys(_I32_ATTRS, "int32"),
    **dict.fromkeys(_F32_ATTRS, "float32"),
}

_UNENCODABLE = object()
_TYPE_TAG = "__rusket_type__"
_ALLOWED_RUST_MODELS = frozenset(
    {
        "SasRecModel",
        "Bert4RecModel",
        "Gru4RecModel",
        "NextItemTransitionModel",
        "CoVisitationModel",
        "RqKMeansModel",
        "EmbeddingAlignerModel",
        "SparsePrior",
    }
)


def _normalize_rust_dtypes(instance: Any) -> Any:
    """Coerce known array attributes to contiguous dtypes the Rust extension expects."""
    import numpy as np

    for attr, dt_name in _RUST_DTYPE_ATTRS.items():
        val = getattr(instance, attr, None)
        if val is None or getattr(val, "dtype", None) is None:
            continue
        target = np.dtype(dt_name)
        try:
            arr = np.asarray(val)
            if arr.dtype != target or not arr.flags["C_CONTIGUOUS"]:
                setattr(instance, attr, np.ascontiguousarray(arr, dtype=target))
        except (TypeError, ValueError):
            pass
    restore = getattr(instance, "_restore_lookup_maps", None)
    if callable(restore):
        restore()
    return instance


def _safe_artifact_path(base: Path, filename: str, label: str) -> Path:
    if not filename or Path(filename).is_absolute():
        raise ValueError(f"Invalid {label} path in portable model manifest: {filename!r}")
    root = base.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe {label} path escaping portable model directory: {filename!r}")
    return target


def _is_numeric_array(arr: Any) -> bool:
    return arr.dtype.kind in ("b", "i", "u", "f")


def _encode_value(val: Any, tensors: dict[str, Any], seq: list[int], np: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        if _is_numeric_array(val):
            key = f"__nested_{seq[0]}__"
            seq[0] += 1
            tensors[key] = np.ascontiguousarray(val)
            return {_TYPE_TAG: "tensor_ref", "key": key}
        staged: dict[str, Any] = {}
        raw = _encode_value(val.tolist(), staged, seq, np)
        if raw is _UNENCODABLE:
            return _UNENCODABLE
        tensors.update(staged)
        return {_TYPE_TAG: "ndarray_json", "dtype": str(val.dtype), "shape": list(val.shape), "data": raw}

    if getattr(type(val), "__module__", "").startswith("scipy.sparse") and hasattr(val, "tocsr"):
        csr = val.tocsr()
        prefix = f"__csr_{seq[0]}__"
        seq[0] += 1
        d_k, i_k, p_k = f"{prefix}data", f"{prefix}indices", f"{prefix}indptr"
        tensors[d_k] = np.ascontiguousarray(csr.data)
        tensors[i_k] = np.ascontiguousarray(csr.indices)
        tensors[p_k] = np.ascontiguousarray(csr.indptr)
        return {
            _TYPE_TAG: "csr_matrix",
            "shape": [int(csr.shape[0]), int(csr.shape[1])],
            "data_key": d_k,
            "indices_key": i_k,
            "indptr_key": p_k,
        }

    if isinstance(val, (list, tuple)):
        staged = {}
        items = []
        for elem in val:
            enc = _encode_value(elem, staged, seq, np)
            if enc is _UNENCODABLE:
                return _UNENCODABLE
            items.append(enc)
        tensors.update(staged)
        return {_TYPE_TAG: "tuple", "items": items} if isinstance(val, tuple) else items

    if isinstance(val, dict):
        staged = {}
        if all(isinstance(k, str) for k in val) and _TYPE_TAG not in val:
            out: dict[str, Any] = {}
            for k, v in val.items():
                enc = _encode_value(v, staged, seq, np)
                if enc is _UNENCODABLE:
                    return _UNENCODABLE
                out[k] = enc
            tensors.update(staged)
            return out
        pairs = []
        for k, v in val.items():
            ek = _encode_value(k, staged, seq, np)
            ev = _encode_value(v, staged, seq, np)
            if ek is _UNENCODABLE or ev is _UNENCODABLE:
                return _UNENCODABLE
            pairs.append([ek, ev])
        tensors.update(staged)
        return {_TYPE_TAG: "dict", "items": pairs}

    return _UNENCODABLE


def _decode_value(val: Any, tensors: dict[str, Any], np: Any) -> Any:
    if isinstance(val, list):
        return [_decode_value(v, tensors, np) for v in val]
    if not isinstance(val, dict):
        return val

    tag = val.get(_TYPE_TAG)
    if tag == "tuple":
        return tuple(_decode_value(v, tensors, np) for v in val["items"])
    if tag == "dict":
        return {_decode_value(k, tensors, np): _decode_value(v, tensors, np) for k, v in val["items"]}
    if tag == "tensor_ref":
        return tensors[val["key"]]
    if tag == "ndarray_json":
        raw = _decode_value(val["data"], tensors, np)
        dtype = object if val.get("dtype") == "object" else np.dtype(val["dtype"])
        arr = np.array(raw, dtype=dtype)
        return arr.reshape(tuple(val["shape"])) if "shape" in val else arr
    if tag == "csr_matrix":
        from scipy import sparse as sp

        return sp.csr_matrix(
            (tensors[val["data_key"]], tensors[val["indices_key"]], tensors[val["indptr_key"]]),
            shape=tuple(val["shape"]),
        )
    return {k: _decode_value(v, tensors, np) for k, v in val.items()}


def _save_portable(instance: Any, path: Path) -> None:
    """Save a model in the portable ``.rusket`` directory format."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o755
    stage = Path(tempfile.mkdtemp(prefix=f".{path.name}.tmp-", dir=str(path.parent)))
    backup: Path | None = None

    try:
        tensors: dict[str, np.ndarray] = {}
        attrs: dict[str, Any] = {}
        rust_models: dict[str, dict[str, str]] = {}
        skipped: list[str] = []
        seq = [0]

        for key, val in instance.__dict__.items():
            if isinstance(val, np.ndarray) and _is_numeric_array(val):
                tensors[key] = np.ascontiguousarray(val)
            elif hasattr(val, "to_json_str") and callable(val.to_json_str):
                fname = f"rust_model_{key}.json"
                (stage / fname).write_text(str(val.to_json_str()), encoding="utf-8")
                rust_models[key] = {"class": type(val).__name__, "file": fname}
            else:
                enc = _encode_value(val, tensors, seq, np)
                if enc is _UNENCODABLE:
                    skipped.append(key)
                else:
                    attrs[key] = enc

        try:
            st_np = importlib.import_module("safetensors.numpy")
            tensor_file, tensor_fmt = "tensors.safetensors", "safetensors"
            st_np.save_file(tensors, str(stage / tensor_file))
        except ImportError:
            tensor_file, tensor_fmt = "tensors.npz", "npz"
            savez_kwargs: dict[str, Any] = dict(tensors)
            np.savez(stage / tensor_file, **savez_kwargs)

        manifest = {
            "__rusket_version__": 2,
            "class": type(instance).__name__,
            "module": type(instance).__module__,
            "tensor_format": tensor_fmt,
            "tensor_file": tensor_file,
            "attrs": attrs,
            "rust_models": rust_models,
            "skipped_attrs": skipped,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if path.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{path.name}.bak-", dir=str(path.parent)))
            backup.rmdir()
            path.rename(backup)
        os.chmod(stage, mode)
        stage.rename(path)
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        if backup is not None and backup.exists() and not path.exists():
            backup.rename(path)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _load_portable(path: Path) -> tuple[str, str, dict[str, Any]]:
    """Load metadata and state dict from a ``.rusket`` directory."""
    import numpy as np

    manifest_file = path / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Missing manifest.json in portable model directory: {path}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    cls_name = str(manifest.get("class", ""))
    mod_name = str(manifest.get("module", ""))
    raw_attrs: dict[str, Any] = dict(manifest.get("attrs", {}))

    tensor_file = str(manifest.get("tensor_file", "tensors.safetensors"))
    tensor_fmt = manifest.get("tensor_format", "safetensors")
    tensor_path = _safe_artifact_path(path, tensor_file, "tensor_file")

    tensors: dict[str, Any] = {}
    if tensor_path.is_file():
        if tensor_fmt == "safetensors":
            tensors.update(importlib.import_module("safetensors.numpy").load_file(str(tensor_path)))
        else:
            with np.load(tensor_path, allow_pickle=False) as npz:
                for k in npz.files:
                    tensors[k] = npz[k]

    state: dict[str, Any] = {k: _decode_value(v, tensors, np) for k, v in raw_attrs.items()}
    for k, arr in tensors.items():
        if not (k.startswith("__nested_") or k.startswith("__csr_")):
            state[k] = arr

    rust_models = manifest.get("rust_models", {})
    if rust_models:
        from .. import _rusket as _rust

        for key, meta in rust_models.items():
            r_cls_name = str(meta.get("class", ""))
            if r_cls_name not in _ALLOWED_RUST_MODELS:
                raise ValueError(f"Refusing to load disallowed Rust model class '{r_cls_name}'")
            fname = str(meta.get("file", ""))
            fpath = _safe_artifact_path(path, fname, "rust_model")
            if not fpath.is_file():
                raise FileNotFoundError(
                    f"Missing declared Rust model artifact '{fname}' in portable model directory: {path}"
                )
            rust_obj = getattr(_rust, r_cls_name).from_json_str(fpath.read_text(encoding="utf-8"))
            if r_cls_name == "SparsePrior":
                from ..recommenders.graph_prior import SparsePrior as _PySparsePrior

                labels = state.get("_item_labels") or state.get("_rev_item_map")
                if labels is not None and len(labels) != rust_obj.n_items:
                    labels = None
                state[key] = _PySparsePrior(rust_obj, item_labels=labels)
            else:
                state[key] = rust_obj

    return cls_name, mod_name, state


def _resolve_rusket_class(module_name: str, saved_cls_name: str) -> type:
    """Safely resolve a class belonging to the ``rusket`` package."""
    if not isinstance(module_name, str) or not (module_name == "rusket" or module_name.startswith("rusket.")):
        raise ValueError(f"Refusing to import untrusted module '{module_name}' when loading model '{saved_cls_name}'.")
    try:
        return getattr(importlib.import_module(module_name), saved_cls_name)
    except (ImportError, AttributeError) as err:
        import rusket

        cls = getattr(rusket, saved_cls_name, None)
        if cls is None:
            raise TypeError(f"Could not resolve class {saved_cls_name} from {module_name}") from err
        return cls


def _instantiate_from_state(cls: type, state: dict[str, Any]) -> Any:
    inst = object.__new__(cls)
    inst.__dict__.update(state)
    return _normalize_rust_dtypes(inst)


class PersistenceMixin:
    """Mixin providing ``save``/``load`` for rusket models (portable ``.rusket`` or pickle)."""

    def export_onnx(self, path: str | Path, **kwargs: Any) -> Path:
        """Export this fitted model to a standard ONNX opset-17 file (zero dependencies)."""
        from ..export.onnx import export_onnx as _export_onnx

        return _export_onnx(self, path, **kwargs)

    def save(self, path: str | Path) -> None:
        """Save the model to disk.

        When ``path`` ends with ``.rusket``, saves in the portable directory
        format (``manifest.json`` + ``tensors.safetensors`` or ``tensors.npz``).
        Otherwise uses legacy pickle format.

        Parameters
        ----------
        path : str or Path
            File or ``.rusket`` directory path to write the model to.
        """
        target = Path(path)
        if target.suffix == ".rusket":
            _save_portable(self, target)
            return

        import pickle

        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "__rusket_version__": 1,
            "class": type(self).__name__,
            "module": type(self).__module__,
            "state": self.__dict__,
        }
        with open(target, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a previously saved model from disk.

        Parameters
        ----------
        path : str or Path
            File or ``.rusket`` directory path to load from.

        Returns
        -------
        Self
            The restored model.

        Raises
        ------
        TypeError
            If the file contains a different legacy model class.
        """
        target = Path(path)
        if target.is_dir():
            saved_cls, _mod, state = _load_portable(target)
        else:
            import pickle

            with open(target, "rb") as fh:
                payload = pickle.load(fh)
            if isinstance(payload, dict) and "__rusket_version__" in payload:
                saved_cls = payload.get("class", "")
                state = payload["state"]
            elif isinstance(payload, cls):
                return _normalize_rust_dtypes(payload)  # type: ignore[return-value]
            else:
                raise TypeError(f"Expected {cls.__name__}, got {type(payload).__name__}")

        inst = _instantiate_from_state(cls, state)
        if saved_cls != cls.__name__:
            warnings.warn(
                f"Model was saved as {saved_cls} but loaded as {cls.__name__}. This may cause unexpected behaviour.",
                stacklevel=2,
            )
        return inst  # type: ignore[return-value]


def load_model(path: str | Path) -> Any:
    """Load a previously saved model from disk.

    Automatically determines the correct model class and instantiates it.
    Supports both portable ``.rusket`` directories and legacy pickle files.

    Parameters
    ----------
    path : str or Path
        File or ``.rusket`` directory path to load from.

    Returns
    -------
    BaseModel
        The restored model.
    """
    target = Path(path)
    if target.is_dir():
        saved_cls, mod_name, state = _load_portable(target)
        return _instantiate_from_state(_resolve_rusket_class(mod_name, saved_cls), state)

    import pickle

    with open(target, "rb") as fh:
        payload = pickle.load(fh)

    if isinstance(payload, dict) and "__rusket_version__" in payload:
        cls = _resolve_rusket_class(payload.get("module", ""), payload.get("class", ""))
        return _instantiate_from_state(cls, payload["state"])
    if hasattr(payload, "__dict__"):
        return _normalize_rust_dtypes(payload)
    raise TypeError(f"Expected a rusket model, got {type(payload).__name__}")
