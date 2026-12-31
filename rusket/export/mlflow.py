"""MLflow integration for rusket."""

from __future__ import annotations

import functools
import importlib.util
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from rusket._internal._dependencies import import_optional_dependency

logger = logging.getLogger(__name__)

_AUTOLOG_ENABLED = False
_ORIG_FIT_METHODS: dict[type, Callable[..., Any]] = {}

_rusket_wrapper_cls: type | None = None


def _has_mlflow() -> bool:
    """Dynamically check whether ``mlflow`` is importable without importing it."""
    return importlib.util.find_spec("mlflow") is not None


def __getattr__(name: str) -> Any:
    if name == "HAS_MLFLOW":
        return _has_mlflow()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _build_user_to_idx(model: Any) -> dict[Any, int] | None:
    """Build a mapping from external user labels to 0-based internal indices."""
    user_labels = getattr(model, "_user_labels", None)
    if user_labels is None:
        return None
    mapping: dict[Any, int] = {}
    for idx, lbl in enumerate(user_labels):
        mapping[lbl] = idx
    for idx, lbl in enumerate(user_labels):
        str_lbl = str(lbl)
        if str_lbl not in mapping:
            mapping[str_lbl] = idx
        try:
            int_lbl = int(lbl)
            if int_lbl not in mapping and str(int_lbl) == str_lbl:
                mapping[int_lbl] = idx
        except (ValueError, TypeError):
            pass
    return mapping


def _build_external_user_lookup(model: Any) -> dict[Any, Any] | None:
    """Build a lookup from input user keys to the exact key stored in ``model._user_map``."""
    user_map = getattr(model, "_user_map", None)
    if not isinstance(user_map, dict):
        return None
    lookup: dict[Any, Any] = {}
    for key in user_map:
        lookup[key] = key
    for key in user_map:
        str_key = str(key)
        if str_key not in lookup:
            lookup[str_key] = key
        try:
            int_key = int(key)
            if int_key not in lookup and str(int_key) == str_key:
                lookup[int_key] = key
        except (ValueError, TypeError):
            pass
    return lookup


def _uses_external_user_id(model: Any) -> bool:
    return bool(getattr(model, "_external_id_recommend", False))


def _returns_external_item_ids(model: Any) -> bool:
    return _uses_external_user_id(model) or type(model).__name__ in {
        "SASRec",
        "BERT4Rec",
        "GRU4Rec",
        "CoVisitation",
        "NextItemTransition",
    }


def _is_missing_value(val: Any) -> bool:
    if val is None:
        return True
    if type(val).__name__ == "NAType":
        return True
    if isinstance(val, (Mapping, list, tuple, set, dict)):
        return False
    if hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
        return False
    try:
        res = val != val  # NaN check without pandas overhead
        return bool(res) if isinstance(res, bool) else False
    except Exception:
        return False


def _get_rusket_wrapper_cls() -> type:
    """Lazily build and memoize the ``_RusketWrapper`` PyFunc class.

    Deferred because its base class (``mlflow.pyfunc.PythonModel``) requires
    actually importing mlflow, which we avoid at module import time.
    """
    global _rusket_wrapper_cls
    if _rusket_wrapper_cls is not None:
        return _rusket_wrapper_cls

    mlflow = import_optional_dependency("mlflow")
    import_optional_dependency("mlflow.pyfunc", "mlflow")

    class _RusketWrapper(mlflow.pyfunc.PythonModel):
        """PyFunc wrapper for rusket models."""

        def load_context(self, context: Any) -> None:
            from ..model import load_model

            model_path = context.artifacts["model_path"]
            self.model = load_model(model_path)
            self._user_to_idx = _build_user_to_idx(self.model)
            self._ext_user_lookup = (
                _build_external_user_lookup(self.model) if _uses_external_user_id(self.model) else None
            )

        def predict(self, context: Any, model_input: Any) -> Any:
            """Predict recommendations for a dataframe of users or sequential prefixes."""
            pd = import_optional_dependency("pandas")
            from .._internal._type_utils import to_python_scalar

            cls_name = type(self.model).__name__
            is_gru = cls_name == "GRU4Rec"
            has_seq_cols = isinstance(model_input, pd.DataFrame) and (
                "sequence" in model_input.columns or "prefix" in model_input.columns
            )
            if is_gru or (has_seq_cols and cls_name in {"SASRec", "BERT4Rec"}):
                if isinstance(model_input, pd.DataFrame):
                    if "sequence" in model_input.columns:
                        seqs = model_input["sequence"].tolist()
                    elif "prefix" in model_input.columns:
                        seqs = model_input["prefix"].tolist()
                    else:
                        seqs = model_input.iloc[:, 0].tolist()
                    users_col = model_input["user"].tolist() if "user" in model_input.columns else None
                    ctx_col = model_input["contexts"].tolist() if "contexts" in model_input.columns else None
                    single_ctx_col = model_input["context"].tolist() if "context" in model_input.columns else None
                    n_col = model_input["n"].tolist() if "n" in model_input.columns else None
                else:
                    seqs = list(model_input)
                    users_col = None
                    ctx_col = None
                    single_ctx_col = None
                    n_col = None

                results = []
                for idx, seq in enumerate(seqs):
                    raw_u = users_col[idx] if users_col is not None else None
                    u_val = None if _is_missing_value(raw_u) else to_python_scalar(raw_u)
                    row_n = 10
                    if n_col is not None and not _is_missing_value(n_col[idx]):
                        row_n = int(n_col[idx])
                        if row_n < 0:
                            raise ValueError(f"n must be >= 0, got {row_n}")
                    kw: dict[str, Any] = {"n": row_n, "exclude_seen": True}
                    if is_gru:
                        if u_val is not None:
                            kw["user"] = u_val
                        if ctx_col is not None and not _is_missing_value(ctx_col[idx]):
                            kw["contexts"] = ctx_col[idx]
                        elif single_ctx_col is not None and not _is_missing_value(single_ctx_col[idx]):
                            kw["context"] = to_python_scalar(single_ctx_col[idx])
                    try:
                        items, scores = self.model.recommend_items(seq, **kw)
                    except (ValueError, TypeError):
                        results.append({"user": u_val, "items": [], "scores": []})
                        continue
                    results.append(
                        {
                            "user": u_val,
                            "items": [to_python_scalar(x) for x in items.tolist()],
                            "scores": scores.tolist(),
                        }
                    )
                return pd.DataFrame(results)

            if isinstance(model_input, pd.DataFrame):
                if "user" in model_input.columns:
                    users = model_input["user"].tolist()
                elif "user_id" in model_input.columns:
                    users = model_input["user_id"].tolist()
                else:
                    users = model_input.iloc[:, 0].tolist()
            else:
                users = list(model_input)

            item_labels = getattr(self.model, "_item_labels", None)
            external_user_rec = _uses_external_user_id(self.model)
            external_item_rec = _returns_external_item_ids(self.model)
            ext_user_lookup = getattr(self, "_ext_user_lookup", None)
            if ext_user_lookup is None and not hasattr(self, "_ext_user_lookup") and external_user_rec:
                ext_user_lookup = _build_external_user_lookup(self.model)
            user_to_idx = getattr(self, "_user_to_idx", None)
            if user_to_idx is None and not hasattr(self, "_user_to_idx"):
                user_to_idx = _build_user_to_idx(self.model)

            results = []
            for u in users:
                u_key = to_python_scalar(u)
                try:
                    if external_user_rec and ext_user_lookup is not None:
                        ext_u = ext_user_lookup.get(u_key)
                        if ext_u is None:
                            ext_u = ext_user_lookup.get(str(u_key))
                        if ext_u is None:
                            results.append({"user": u, "items": [], "scores": []})
                            continue
                        rec_arg = ext_u
                    elif user_to_idx is not None:
                        user_idx = user_to_idx.get(u_key)
                        if user_idx is None:
                            user_idx = user_to_idx.get(str(u_key))
                        if user_idx is None:
                            results.append({"user": u, "items": [], "scores": []})
                            continue
                        rec_arg = user_idx
                    else:
                        rec_arg = u_key
                except TypeError:
                    results.append({"user": u, "items": [], "scores": []})
                    continue

                try:
                    items, scores = self.model.recommend_items(rec_arg, n=10, exclude_seen=True)
                except (ValueError, TypeError):
                    results.append({"user": u, "items": [], "scores": []})
                    continue

                item_list: list[Any] = [to_python_scalar(x) for x in items.tolist()]
                if (
                    not external_item_rec
                    and item_labels is not None
                    and len(item_labels) == getattr(self.model, "_n_items", -1)
                ):
                    item_list = [to_python_scalar(item_labels[int(i)]) for i in item_list]

                results.append({"user": u, "items": item_list, "scores": scores.tolist()})

            return pd.DataFrame(results)

    _rusket_wrapper_cls = _RusketWrapper
    return _RusketWrapper


def save_model(model: Any, path: str, **kwargs: Any) -> None:
    """Save a rusket model as an MLflow pyfunc model."""
    if not _has_mlflow():
        raise ImportError("MLflow is not installed. Install it with: pip install mlflow")

    import os
    import tempfile

    mlflow = import_optional_dependency("mlflow")
    wrapper_cls = _get_rusket_wrapper_cls()

    with tempfile.TemporaryDirectory() as tmpdir:
        local_model_path = os.path.join(tmpdir, "model.rusket")
        model.save(local_model_path)

        artifacts = {"model_path": local_model_path}
        mlflow.pyfunc.save_model(path=path, python_model=wrapper_cls(), artifacts=artifacts, **kwargs)


def log_model(model: Any, artifact_path: str, **kwargs: Any) -> Any:
    """Log a rusket model as an MLflow pyfunc artifact."""
    if not _has_mlflow():
        raise ImportError("MLflow is not installed. Install it with: pip install mlflow")

    import os
    import tempfile

    mlflow = import_optional_dependency("mlflow")
    wrapper_cls = _get_rusket_wrapper_cls()

    with tempfile.TemporaryDirectory() as tmpdir:
        local_model_path = os.path.join(tmpdir, "model.rusket")
        model.save(local_model_path)

        artifacts = {"model_path": local_model_path}
        return mlflow.pyfunc.log_model(
            artifact_path=artifact_path, python_model=wrapper_cls(), artifacts=artifacts, **kwargs
        )


def _get_hyperparameters(model: Any) -> dict[str, Any]:
    """Extract hyperparameters from a model instance."""
    params = {}
    for key in (
        "factors",
        "regularization",
        "learning_rate",
        "iterations",
        "alpha",
        "use_eals",
        "k",
        "min_support",
        "max_len",
    ):
        if hasattr(model, key):
            params[key] = getattr(model, key)
    return params


def _patch_fit(cls: type) -> None:
    """Monkey-patch the ``fit`` method of a class to add MLflow tracking."""
    import threading

    if cls in _ORIG_FIT_METHODS:
        return

    orig_fit = getattr(cls, "fit", None)
    if orig_fit is None:
        return
    # Record whether `fit` was defined directly on cls or inherited so _unpatch_fit restores cleanly.
    _ORIG_FIT_METHODS[cls] = orig_fit
    _had_own_fit = "fit" in cls.__dict__
    _local = threading.local()

    @functools.wraps(orig_fit)
    def patched_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _AUTOLOG_ENABLED or getattr(_local, "active", False):
            return orig_fit(self, *args, **kwargs)

        mlflow = import_optional_dependency("mlflow")
        params = _get_hyperparameters(self)

        active_run = mlflow.active_run()
        end_run = False
        _local.active = True
        start_time = time.time()
        try:
            if not active_run:
                mlflow.start_run()
                end_run = True
            mlflow.log_params(params)
            result = orig_fit(self, *args, **kwargs)
        finally:
            _local.active = False
            if mlflow.active_run() is not None:
                duration = time.time() - start_time
                mlflow.log_metric("training_duration_seconds", duration)
            if end_run and mlflow.active_run() is not None:
                mlflow.end_run()

        return result

    patched_any: Any = patched_fit
    patched_any._rusket_had_own_fit = _had_own_fit
    cls_any: Any = cls
    cls_any.fit = patched_fit


def _unpatch_fit(cls: type[Any]) -> None:
    """Restore the original ``fit`` method of a class."""
    if cls in _ORIG_FIT_METHODS:
        orig_fit = _ORIG_FIT_METHODS.pop(cls)
        cur_fit = cls.__dict__.get("fit")
        if getattr(cur_fit, "_rusket_had_own_fit", True):
            cls_any: Any = cls
            cls_any.fit = orig_fit
        else:
            delattr(cls, "fit")


def autolog(disable: bool = False) -> None:
    """Enable or disable native MLflow autologging for rusket models.

    When enabled, calling ``.fit()`` on a rusket model will automatically log:
    - Model hyperparameters (e.g. factors, learning rate, iterations)
    - Training duration
    to the currently active MLflow run.
    """
    if not _has_mlflow():
        if not disable:
            logger.warning("MLflow is not installed. Autologging cannot be enabled.")
        return

    global _AUTOLOG_ENABLED
    _AUTOLOG_ENABLED = not disable

    from ..miners.eclat import Eclat
    from ..miners.fpgrowth import FPGrowth
    from ..miners.prefixspan import PrefixSpan
    from ..recommenders.als import ALS, eALS
    from ..recommenders.bpr import BPR
    from ..recommenders.ease import EASE
    from ..recommenders.item_knn import ItemKNN
    from ..recommenders.lightgcn import LightGCN
    from ..recommenders.svd import SVD
    from ..sequential.sasrec import SASRec

    models = [ALS, eALS, BPR, EASE, ItemKNN, LightGCN, SVD, SASRec, FPGrowth, Eclat, PrefixSpan]

    if not disable:
        for m in models:
            _patch_fit(m)
    else:
        for m in models:
            _unpatch_fit(m)
