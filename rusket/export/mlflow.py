"""MLflow integration for rusket."""

from __future__ import annotations

import functools
import importlib.util
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from rusket._internal._dependencies import import_optional_dependency

__all__ = ["autolog", "log_model", "save_model"]

logger = logging.getLogger(__name__)

_AUTOLOG_ENABLED = False
_SAVED_FITS: dict[type, tuple[Callable[..., Any], bool]] = {}
_WRAPPER_CLS: type | None = None

_TRACKED_PARAMS = (
    "factors",
    "regularization",
    "learning_rate",
    "iterations",
    "alpha",
    "use_eals",
    "k",
    "min_support",
    "max_len",
)
_EXTERNAL_ITEM_MODELS = frozenset({"SASRec", "BERT4Rec", "GRU4Rec", "CoVisitation", "NextItemTransition"})


def _mlflow_available() -> bool:
    return importlib.util.find_spec("mlflow") is not None


def __getattr__(name: str) -> Any:
    if name == "HAS_MLFLOW":
        return _mlflow_available()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _build_key_lookup(pairs: Iterable[tuple[Any, Any]]) -> dict[Any, Any]:
    entries = list(pairs)
    table: dict[Any, Any] = dict(entries)
    for k, v in entries:
        text = str(k)
        table.setdefault(text, v)
        try:
            as_int = int(k)
        except (ValueError, TypeError):
            continue
        if str(as_int) == text:
            table.setdefault(as_int, v)
    return table


def _lookup_tables(model: Any) -> tuple[dict[Any, int] | None, dict[Any, Any] | None]:
    labels = getattr(model, "_user_labels", None)
    idx_map = _build_key_lookup((lbl, i) for i, lbl in enumerate(labels)) if labels is not None else None
    ext_map = None
    if bool(getattr(model, "_external_id_recommend", False)):
        raw_map = getattr(model, "_user_map", None)
        if isinstance(raw_map, dict):
            ext_map = _build_key_lookup((k, k) for k in raw_map)
    return idx_map, ext_map


def _is_missing(val: Any) -> bool:
    if val is None or type(val).__name__ == "NAType":
        return True
    if isinstance(val, (Mapping, list, tuple, set, dict)):
        return False
    if hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
        return False
    try:
        neq = val != val
        return bool(neq) if isinstance(neq, bool) else False
    except Exception:
        return False


def _first_col(df: Any, names: tuple[str, ...]) -> list[Any]:
    for col in names:
        if col in df.columns:
            return df[col].tolist()
    return df.iloc[:, 0].tolist()


def _get_rusket_wrapper_cls() -> type:
    """Lazily build and memoize the ``_RusketWrapper`` PyFunc class.

    Deferred because its base class (``mlflow.pyfunc.PythonModel``) requires
    actually importing mlflow, which we avoid at module import time.
    """
    global _WRAPPER_CLS
    if _WRAPPER_CLS is not None:
        return _WRAPPER_CLS

    mlflow = import_optional_dependency("mlflow")
    import_optional_dependency("mlflow.pyfunc", "mlflow")

    class _RusketPyFunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context: Any) -> None:
            from ..model import load_model

            self.model = load_model(context.artifacts["model_path"])
            self._user_to_idx, self._ext_user_lookup = _lookup_tables(self.model)

        def _predict_sequential(self, pd: Any, model_input: Any, is_gru: bool) -> Any:
            from .._internal._type_utils import to_python_scalar

            is_df = isinstance(model_input, pd.DataFrame)
            seqs = _first_col(model_input, ("sequence", "prefix")) if is_df else list(model_input)

            def col(c: str) -> list[Any] | None:
                return model_input[c].tolist() if (is_df and c in model_input.columns) else None

            users_col, ctx_col, single_ctx, n_col = col("user"), col("contexts"), col("context"), col("n")

            rows = []
            for idx, seq in enumerate(seqs):
                raw_u = users_col[idx] if users_col is not None else None
                user_val = None if _is_missing(raw_u) else to_python_scalar(raw_u)
                top_n = 10
                if n_col is not None and not _is_missing(n_col[idx]):
                    top_n = int(n_col[idx])
                    if top_n < 0:
                        raise ValueError(f"n must be >= 0, got {top_n}")

                kw: dict[str, Any] = {"n": top_n, "exclude_seen": True}
                if is_gru:
                    if user_val is not None:
                        kw["user"] = user_val
                    if ctx_col is not None and not _is_missing(ctx_col[idx]):
                        kw["contexts"] = ctx_col[idx]
                    elif single_ctx is not None and not _is_missing(single_ctx[idx]):
                        kw["context"] = to_python_scalar(single_ctx[idx])

                try:
                    items, scores = self.model.recommend_items(seq, **kw)
                except (ValueError, TypeError):
                    rows.append({"user": user_val, "items": [], "scores": []})
                    continue
                rows.append(
                    {
                        "user": user_val,
                        "items": [to_python_scalar(x) for x in items.tolist()],
                        "scores": scores.tolist(),
                    }
                )
            return pd.DataFrame(rows)

        def predict(self, context: Any, model_input: Any) -> Any:
            pd = import_optional_dependency("pandas")
            from .._internal._type_utils import to_python_scalar

            cls_name = type(self.model).__name__
            is_gru = cls_name == "GRU4Rec"
            has_seq = isinstance(model_input, pd.DataFrame) and (
                "sequence" in model_input.columns or "prefix" in model_input.columns
            )
            if is_gru or (has_seq and cls_name in {"SASRec", "BERT4Rec"}):
                return self._predict_sequential(pd, model_input, is_gru)

            users = (
                _first_col(model_input, ("user", "user_id"))
                if isinstance(model_input, pd.DataFrame)
                else list(model_input)
            )
            use_ext_user = bool(getattr(self.model, "_external_id_recommend", False))
            ext_items = use_ext_user or cls_name in _EXTERNAL_ITEM_MODELS
            item_labels = getattr(self.model, "_item_labels", None)
            map_items = (
                not ext_items and item_labels is not None and len(item_labels) == getattr(self.model, "_n_items", -1)
            )

            if not hasattr(self, "_user_to_idx") or not hasattr(self, "_ext_user_lookup"):
                idx_map, ext_map = _lookup_tables(self.model)
            else:
                idx_map, ext_map = self._user_to_idx, self._ext_user_lookup

            active_lookup = ext_map if (use_ext_user and ext_map is not None) else idx_map
            rows = []
            for raw_u in users:
                u_key = to_python_scalar(raw_u)
                if active_lookup is not None:
                    try:
                        rec_arg = active_lookup.get(u_key)
                        if rec_arg is None:
                            rec_arg = active_lookup.get(str(u_key))
                    except TypeError:
                        rec_arg = None
                    if rec_arg is None:
                        rows.append({"user": raw_u, "items": [], "scores": []})
                        continue
                else:
                    rec_arg = u_key

                try:
                    items, scores = self.model.recommend_items(rec_arg, n=10, exclude_seen=True)
                except (ValueError, TypeError):
                    rows.append({"user": raw_u, "items": [], "scores": []})
                    continue

                item_out = [to_python_scalar(x) for x in items.tolist()]
                if map_items and item_labels is not None:
                    item_out = [to_python_scalar(item_labels[int(i)]) for i in item_out]
                rows.append({"user": raw_u, "items": item_out, "scores": scores.tolist()})

            return pd.DataFrame(rows)

    _WRAPPER_CLS = _RusketPyFunc
    return _WRAPPER_CLS


def _export_pyfunc(model: Any, method: str, target_key: str, target_val: str, **kwargs: Any) -> Any:
    if not _mlflow_available():
        raise ImportError("MLflow is not installed. Install it with: pip install mlflow")
    mlflow = import_optional_dependency("mlflow")
    wrapper = _get_rusket_wrapper_cls()()
    with tempfile.TemporaryDirectory() as tmpdir:
        artifact = os.path.join(tmpdir, "model.rusket")
        model.save(artifact)
        fn = getattr(mlflow.pyfunc, method)
        return fn(**{target_key: target_val}, python_model=wrapper, artifacts={"model_path": artifact}, **kwargs)


def save_model(model: Any, path: str, **kwargs: Any) -> None:
    """Save a rusket model as an MLflow pyfunc model."""
    _export_pyfunc(model, "save_model", "path", path, **kwargs)


def log_model(model: Any, artifact_path: str, **kwargs: Any) -> Any:
    """Log a rusket model as an MLflow pyfunc artifact."""
    return _export_pyfunc(model, "log_model", "artifact_path", artifact_path, **kwargs)


def _patch_class_fit(cls: type) -> None:
    if cls in _SAVED_FITS:
        return
    orig = getattr(cls, "fit", None)
    if orig is None:
        return
    had_own = "fit" in cls.__dict__
    _SAVED_FITS[cls] = (orig, had_own)
    guard = threading.local()

    @functools.wraps(orig)
    def tracked_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _AUTOLOG_ENABLED or getattr(guard, "active", False):
            return orig(self, *args, **kwargs)

        mlflow = import_optional_dependency("mlflow")
        params = {k: getattr(self, k) for k in _TRACKED_PARAMS if hasattr(self, k)}
        started_here = False
        guard.active = True
        t0 = time.time()
        try:
            if mlflow.active_run() is None:
                mlflow.start_run()
                started_here = True
            mlflow.log_params(params)
            return orig(self, *args, **kwargs)
        finally:
            guard.active = False
            if mlflow.active_run() is not None:
                mlflow.log_metric("training_duration_seconds", time.time() - t0)
            if started_here and mlflow.active_run() is not None:
                mlflow.end_run()

    cls.fit = tracked_fit  # ty: ignore[missing-attribute]


def _restore_class_fit(cls: type) -> None:
    saved = _SAVED_FITS.pop(cls, None)
    if saved is None:
        return
    orig, had_own = saved
    if had_own:
        cls.fit = orig  # ty: ignore[missing-attribute]
    elif "fit" in cls.__dict__:
        delattr(cls, "fit")


def autolog(disable: bool = False) -> None:
    """Enable or disable native MLflow autologging for rusket models.

    When enabled, calling ``.fit()`` on a rusket model will automatically log:
    - Model hyperparameters (e.g. factors, learning rate, iterations)
    - Training duration
    to the currently active MLflow run.
    """
    if not _mlflow_available():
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

    targets = (ALS, eALS, BPR, EASE, ItemKNN, LightGCN, SVD, SASRec, FPGrowth, Eclat, PrefixSpan)
    action = _restore_class_fit if disable else _patch_class_fit
    for cls in targets:
        action(cls)
