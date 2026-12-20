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
    "_y_factors": "float32",
    "_item_weights": "float32",
    "user_factors_": "float32",
    "item_factors_": "float32",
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


def _is_json_primitive(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_primitive(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_primitive(v) for k, v in value.items())
    return False


def _save_portable(instance: Any, path: Path) -> None:
    """Save a model in the portable ``.rusket`` directory format."""
    import numpy as np

    path.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    attrs: dict[str, Any] = {}
    rust_models: dict[str, dict[str, str]] = {}
    skipped: list[str] = []

    for key, val in instance.__dict__.items():
        if isinstance(val, np.ndarray):
            tensors[key] = np.ascontiguousarray(val)
        elif isinstance(val, np.generic):
            attrs[key] = val.item()
        elif _is_json_primitive(val):
            attrs[key] = val
        elif hasattr(val, "to_json_str") and callable(val.to_json_str):
            filename = f"rust_model_{key}.json"
            (path / filename).write_text(str(val.to_json_str()), encoding="utf-8")
            rust_models[key] = {"class": type(val).__name__, "file": filename}
        else:
            skipped.append(key)

    tensor_file = "tensors.safetensors"
    try:
        from safetensors.numpy import save_file as _st_save  # type: ignore[import-not-found]

        _st_save(tensors, str(path / tensor_file))
        tensor_format = "safetensors"
    except ImportError:
        tensor_file = "tensors.npz"
        np.savez(path / tensor_file, **tensors)  # type: ignore[arg-type]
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
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _load_portable(path: Path) -> tuple[str, str, dict[str, Any]]:
    """Load metadata and state dict from a ``.rusket`` directory."""
    import numpy as np

    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in portable model directory: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_cls_name = str(manifest.get("class", ""))
    module_name = str(manifest.get("module", ""))
    state: dict[str, Any] = dict(manifest.get("attrs", {}))

    tensor_file = manifest.get("tensor_file", "tensors.safetensors")
    tensor_format = manifest.get("tensor_format", "safetensors")
    tensor_path = path / tensor_file

    if tensor_path.is_file():
        if tensor_format == "safetensors":
            from safetensors.numpy import load_file as _st_load  # type: ignore[import-not-found]

            state.update(_st_load(str(tensor_path)))
        else:
            with np.load(tensor_path, allow_pickle=False) as npz:
                for k in npz.files:
                    state[k] = npz[k]

    rust_models = manifest.get("rust_models", {})
    if rust_models:
        from .. import _rusket as _rust_mod

        for key, meta in rust_models.items():
            cls_name = str(meta.get("class", ""))
            filename = str(meta.get("file", ""))
            file_path = path / filename
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Missing declared Rust model artifact '{filename}' in portable model directory: {path}"
                )
            rust_cls = getattr(_rust_mod, cls_name)
            state[key] = rust_cls.from_json_str(file_path.read_text(encoding="utf-8"))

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
