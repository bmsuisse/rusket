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
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

# Array attributes that Rust extensions expect with exact dtypes and contiguity.
_RUST_DTYPE_ATTRS: dict[str, str] = {
    "w_indptr": "int64",
    "_fit_indptr": "int64",
    "w_indices": "int32",
    "_fit_indices": "int32",
    "w_data": "float32",
    "_fit_data": "float32",
    "_user_factors": "float32",
    "_item_factors": "float32",
    "_user_biases": "float32",
    "_item_biases": "float32",
    "_user_factors_flat": "float32",
    "_item_factors_flat": "float32",
    "_user_biases_f32": "float32",
    "_item_biases_f32": "float32",
    "_y_factors": "float32",
    "_item_weights": "float32",
    "item_weights": "float32",
    "_item_pop_weights": "float32",
    "user_factors_": "float32",
    "item_factors_": "float32",
    "w_": "float32",
    "v_": "float32",
    "w1_indptr": "int64",
    "w1_indices": "int32",
    "w1_data": "float32",
    "w2_indptr": "int64",
    "w2_indices": "int32",
    "w2_data": "float32",
    "diag_inv": "float32",
    "user_norm": "float32",
    "item_norm": "float32",
    "v_k": "float32",
    "a_norm_indptr": "int64",
    "a_norm_indices": "int32",
    "a_norm_data": "float32",
    "a_norm_t_indptr": "int64",
    "a_norm_t_indices": "int32",
    "a_norm_t_data": "float32",
    "_user_feature_embeddings": "float32",
    "_item_feature_embeddings": "float32",
    "_user_feature_biases": "float32",
    "_item_feature_biases": "float32",
    "_vu": "float32",
    "_viu": "float32",
    "_vil": "float32",
    "_vli": "float32",
    "_vtime": "float32",
    "_item_emb": "float32",
    "_time_emb": "float32",
}


def _normalize_rust_dtypes(instance: Any) -> Any:
    """Coerce known array attributes to contiguous dtypes the Rust extension expects."""
    import numpy as np

    for attr, dtype in _RUST_DTYPE_ATTRS.items():
        value = getattr(instance, attr, None)
        if value is None:
            continue
        arr_dtype = getattr(value, "dtype", None)
        if arr_dtype is None:
            continue
        target = np.dtype(dtype)
        try:
            arr = np.asarray(value)
            if arr.dtype != target or not arr.flags["C_CONTIGUOUS"]:
                setattr(instance, attr, np.ascontiguousarray(arr, dtype=target))
        except (TypeError, ValueError):
            pass
    restore = getattr(instance, "_restore_lookup_maps", None)
    if callable(restore):
        restore()
    return instance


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


def _safe_artifact_path(base: Path, filename: str, label: str) -> Path:
    if not filename or Path(filename).is_absolute():
        raise ValueError(f"Invalid {label} path in portable model manifest: {filename!r}")
    base_resolved = base.resolve()
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"Unsafe {label} path escaping portable model directory: {filename!r}")
    return target


def _is_numeric_ndarray(arr: Any, np: Any) -> bool:
    return arr.dtype.kind in ("b", "i", "u", "f")


def _encode_portable_value(value: Any, tensors: dict[str, Any], counter: list[int], np: Any) -> Any:
    """Recursively convert Python/NumPy/SciPy-sparse state into JSON-safe structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if _is_numeric_ndarray(value, np):
            key = f"__nested_{counter[0]}__"
            counter[0] += 1
            tensors[key] = np.ascontiguousarray(value)
            return {_TYPE_TAG: "tensor_ref", "key": key}
        stage: dict[str, Any] = {}
        data = _encode_portable_value(value.tolist(), stage, counter, np)
        if data is _UNENCODABLE:
            return _UNENCODABLE
        tensors.update(stage)
        return {
            _TYPE_TAG: "ndarray_json",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": data,
        }
    # Handle SciPy sparse matrices/arrays (e.g. _prepared_interactions, SVD._interactions)
    val_mod = getattr(type(value), "__module__", "")
    if val_mod.startswith("scipy.sparse") and hasattr(value, "tocsr"):
        csr = value.tocsr()
        idx_base = f"__csr_{counter[0]}__"
        counter[0] += 1
        data_key = f"{idx_base}data"
        indices_key = f"{idx_base}indices"
        indptr_key = f"{idx_base}indptr"
        tensors[data_key] = np.ascontiguousarray(csr.data)
        tensors[indices_key] = np.ascontiguousarray(csr.indices)
        tensors[indptr_key] = np.ascontiguousarray(csr.indptr)
        return {
            _TYPE_TAG: "csr_matrix",
            "shape": [int(csr.shape[0]), int(csr.shape[1])],
            "data_key": data_key,
            "indices_key": indices_key,
            "indptr_key": indptr_key,
        }
    if isinstance(value, tuple):
        stage = {}
        encoded_items = []
        for v in value:
            ev = _encode_portable_value(v, stage, counter, np)
            if ev is _UNENCODABLE:
                return _UNENCODABLE
            encoded_items.append(ev)
        tensors.update(stage)
        return {_TYPE_TAG: "tuple", "items": encoded_items}
    if isinstance(value, list):
        stage = {}
        encoded_items = []
        for v in value:
            ev = _encode_portable_value(v, stage, counter, np)
            if ev is _UNENCODABLE:
                return _UNENCODABLE
            encoded_items.append(ev)
        tensors.update(stage)
        return encoded_items
    if isinstance(value, dict):
        stage = {}
        all_str = all(isinstance(k, str) for k in value)
        if all_str and _TYPE_TAG not in value:
            out_dict: dict[str, Any] = {}
            for k, v in value.items():
                ev = _encode_portable_value(v, stage, counter, np)
                if ev is _UNENCODABLE:
                    return _UNENCODABLE
                out_dict[k] = ev
            tensors.update(stage)
            return out_dict
        pairs: list[list[Any]] = []
        for k, v in value.items():
            ek = _encode_portable_value(k, stage, counter, np)
            ev = _encode_portable_value(v, stage, counter, np)
            if ek is _UNENCODABLE or ev is _UNENCODABLE:
                return _UNENCODABLE
            pairs.append([ek, ev])
        tensors.update(stage)
        return {_TYPE_TAG: "dict", "items": pairs}
    return _UNENCODABLE


def _decode_portable_value(value: Any, loaded_tensors: dict[str, Any], np: Any) -> Any:
    """Inverse of :func:`_encode_portable_value`."""
    if isinstance(value, list):
        return [_decode_portable_value(v, loaded_tensors, np) for v in value]
    if isinstance(value, dict):
        tag = value.get(_TYPE_TAG)
        if tag == "tuple":
            return tuple(_decode_portable_value(v, loaded_tensors, np) for v in value["items"])
        if tag == "dict":
            return {
                _decode_portable_value(k, loaded_tensors, np): _decode_portable_value(v, loaded_tensors, np)
                for k, v in value["items"]
            }
        if tag == "tensor_ref":
            return loaded_tensors[value["key"]]
        if tag == "ndarray_json":
            raw = _decode_portable_value(value["data"], loaded_tensors, np)
            dtype = object if value.get("dtype") == "object" else np.dtype(value["dtype"])
            arr = np.array(raw, dtype=dtype)
            return arr.reshape(tuple(value["shape"])) if "shape" in value else arr
        if tag == "csr_matrix":
            from scipy import sparse as sp

            return sp.csr_matrix(
                (
                    loaded_tensors[value["data_key"]],
                    loaded_tensors[value["indices_key"]],
                    loaded_tensors[value["indptr_key"]],
                ),
                shape=tuple(value["shape"]),
            )
        return {k: _decode_portable_value(v, loaded_tensors, np) for k, v in value.items()}
    return value


def _save_portable(instance: Any, path: Path) -> None:
    """Save a model in the portable ``.rusket`` directory format."""
    import os
    import shutil
    import stat
    import tempfile

    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target_mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o755
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{path.name}.tmp-", dir=str(path.parent)))
    backup_dir: Path | None = None
    try:
        tensors: dict[str, np.ndarray] = {}
        attrs: dict[str, Any] = {}
        rust_models: dict[str, dict[str, str]] = {}
        skipped: list[str] = []
        counter = [0]

        for key, val in instance.__dict__.items():
            if isinstance(val, np.ndarray):
                if _is_numeric_ndarray(val, np):
                    tensors[key] = np.ascontiguousarray(val)
                else:
                    encoded = _encode_portable_value(val, tensors, counter, np)
                    if encoded is not _UNENCODABLE:
                        attrs[key] = encoded
                    else:
                        skipped.append(key)
            elif hasattr(val, "to_json_str") and callable(val.to_json_str):
                filename = f"rust_model_{key}.json"
                (stage_dir / filename).write_text(str(val.to_json_str()), encoding="utf-8")
                rust_models[key] = {"class": type(val).__name__, "file": filename}
            else:
                encoded = _encode_portable_value(val, tensors, counter, np)
                if encoded is not _UNENCODABLE:
                    attrs[key] = encoded
                else:
                    skipped.append(key)

        tensor_file = "tensors.safetensors"
        try:
            import importlib

            st_np = importlib.import_module("safetensors.numpy")
            st_np.save_file(tensors, str(stage_dir / tensor_file))
            tensor_format = "safetensors"
        except ImportError:
            tensor_file = "tensors.npz"
            savez_kwargs: dict[str, Any] = dict(tensors)
            np.savez(stage_dir / tensor_file, **savez_kwargs)
            tensor_format = "npz"

        manifest = {
            "__rusket_version__": 2,
            "class": type(instance).__name__,
            "module": type(instance).__module__,
            "tensor_format": tensor_format,
            "tensor_file": tensor_file,
            "attrs": attrs,
            "rust_models": rust_models,
            "skipped_attrs": skipped,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if path.exists():
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{path.name}.bak-", dir=str(path.parent)))
            backup_dir.rmdir()
            path.rename(backup_dir)
        os.chmod(stage_dir, target_mode)
        stage_dir.rename(path)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not path.exists():
            backup_dir.rename(path)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _load_portable(path: Path) -> tuple[str, str, dict[str, Any]]:
    """Load metadata and state dict from a ``.rusket`` directory."""
    import numpy as np

    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in portable model directory: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_cls_name = str(manifest.get("class", ""))
    module_name = str(manifest.get("module", ""))
    raw_attrs: dict[str, Any] = dict(manifest.get("attrs", {}))

    tensor_file = str(manifest.get("tensor_file", "tensors.safetensors"))
    tensor_format = manifest.get("tensor_format", "safetensors")
    tensor_path = _safe_artifact_path(path, tensor_file, "tensor_file")

    loaded_tensors: dict[str, Any] = {}
    if tensor_path.is_file():
        if tensor_format == "safetensors":
            import importlib

            st_np = importlib.import_module("safetensors.numpy")
            loaded_tensors.update(st_np.load_file(str(tensor_path)))
        else:
            with np.load(tensor_path, allow_pickle=False) as npz:
                for k in npz.files:
                    loaded_tensors[k] = npz[k]

    state: dict[str, Any] = {k: _decode_portable_value(v, loaded_tensors, np) for k, v in raw_attrs.items()}
    # Top-level tensors (skip internal __nested_* / __csr_* keys referenced by attrs).
    for k, arr in loaded_tensors.items():
        if not (k.startswith("__nested_") or k.startswith("__csr_")):
            state[k] = arr

    rust_models = manifest.get("rust_models", {})
    if rust_models:
        from .. import _rusket as _rust_mod

        for key, meta in rust_models.items():
            cls_name = str(meta.get("class", ""))
            if cls_name not in _ALLOWED_RUST_MODELS:
                raise ValueError(f"Refusing to load disallowed Rust model class '{cls_name}'")
            filename = str(meta.get("file", ""))
            file_path = _safe_artifact_path(path, filename, "rust_model")
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Missing declared Rust model artifact '{filename}' in portable model directory: {path}"
                )
            rust_cls = getattr(_rust_mod, cls_name)
            rust_obj = rust_cls.from_json_str(file_path.read_text(encoding="utf-8"))
            if cls_name == "SparsePrior":
                from ..recommenders.graph_prior import SparsePrior as _PySparsePriorWrapper

                labels = state.get("_item_labels") or state.get("_rev_item_map")
                if labels is not None and len(labels) != rust_obj.n_items:
                    labels = None
                state[key] = _PySparsePriorWrapper(rust_obj, item_labels=labels)
            else:
                state[key] = rust_obj

    return saved_cls_name, module_name, state


def _resolve_rusket_class(module_name: str, saved_cls_name: str) -> type:
    """Safely resolve a class belonging to the ``rusket`` package."""
    if not isinstance(module_name, str) or not (module_name == "rusket" or module_name.startswith("rusket.")):
        raise ValueError(f"Refusing to import untrusted module '{module_name}' when loading model '{saved_cls_name}'.")
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, saved_cls_name)
    except (ImportError, AttributeError) as err:
        import rusket

        cls = getattr(rusket, saved_cls_name, None)
        if cls is None:
            raise TypeError(f"Could not resolve class {saved_cls_name} from {module_name}") from err
        return cls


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
        path = Path(path)
        if path.suffix == ".rusket":
            _save_portable(self, path)
            return

        import pickle

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "__rusket_version__": 1,
            "class": type(self).__name__,
            "module": type(self).__module__,
            "state": self.__dict__,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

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
        path = Path(path)
        if path.is_dir():
            saved_cls_name, _module_name, state = _load_portable(path)
        else:
            import pickle

            with open(path, "rb") as f:
                payload = pickle.load(f)  # noqa: S301

            if isinstance(payload, dict) and "__rusket_version__" in payload:
                saved_cls_name = payload.get("class", "")
                state = payload["state"]
            else:
                # Legacy: plain pickled object
                if isinstance(payload, cls):
                    return _normalize_rust_dtypes(payload)  # type: ignore[return-value]
                raise TypeError(f"Expected {cls.__name__}, got {type(payload).__name__}")

        instance = object.__new__(cls)  # type: ignore[arg-type]
        instance.__dict__.update(state)
        _normalize_rust_dtypes(instance)

        if saved_cls_name != cls.__name__:
            warnings.warn(
                f"Model was saved as {saved_cls_name} but loaded as {cls.__name__}. "
                "This may cause unexpected behaviour.",
                stacklevel=2,
            )

        return instance  # type: ignore[return-value]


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
    path = Path(path)
    if path.is_dir():
        saved_cls_name, module_name, state = _load_portable(path)
        cls = _resolve_rusket_class(module_name, saved_cls_name)
        instance = object.__new__(cls)
        instance.__dict__.update(state)
        return _normalize_rust_dtypes(instance)

    import pickle

    with open(path, "rb") as f:
        payload = pickle.load(f)  # noqa: S301

    if isinstance(payload, dict) and "__rusket_version__" in payload:
        saved_cls_name = payload.get("class", "")
        module_name = payload.get("module", "")
        state = payload["state"]

        cls = _resolve_rusket_class(module_name, saved_cls_name)
        instance = object.__new__(cls)
        instance.__dict__.update(state)
        return _normalize_rust_dtypes(instance)
    else:
        # Legacy: plain pickled object
        if hasattr(payload, "__dict__"):
            return _normalize_rust_dtypes(payload)
        raise TypeError(f"Expected a rusket model, got {type(payload).__name__}")
