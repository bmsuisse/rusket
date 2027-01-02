"""Data preparation and model selection utilities."""

from __future__ import annotations

import inspect
import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    import optuna
    import pandas as pd

from .. import _rusket
from .optuna import OptunaSearchSpace, optuna_optimize
from .splitting import (
    chronological_split,
    group_temporal_split,
    leave_one_out_split,
    train_test_split,
    user_stratified_split,
)

logger = logging.getLogger(__name__)

_RUST_METRIC_ORDER = ("precision", "recall", "ndcg", "hr")
_GENERIC_DEFAULTS: dict[str, dict[str, Any]] = {
    "bpr": {
        "factors": 64,
        "regularization": 0.01,
        "iterations": 150,
        "learning_rate": 0.05,
        "alpha": 1.0,
        "k_layers": 3,
    },
    "svd": {
        "factors": 64,
        "regularization": 0.01,
        "iterations": 50,
        "learning_rate": 0.005,
        "alpha": 1.0,
        "k_layers": 3,
    },
    "lightgcn": {
        "factors": 64,
        "regularization": 1e-4,
        "iterations": 100,
        "learning_rate": 0.001,
        "alpha": 1.0,
        "k_layers": 3,
    },
}


class PruningCallback(Protocol):
    """Protocol for early stopping mechanisms during training iterations."""

    def __call__(self, epoch: int, metric_score: float) -> bool: ...


class OptunaPruningCallback:
    """Optuna callback to prune unpromising trials during training.

    This callback reports the validation score to Optuna and raises
    `optuna.TrialPruned` if the trial is deemed unpromising.

    Parameters
    ----------
    trial : optuna.trial.Trial
        A :class:`~optuna.trial.Trial` corresponding to the current evaluation.
    report_interval : int, default=50
        How often (in epochs) the Rust backend should run a validation pass.
        Since validation is expensive, computing it every epoch is slow.
    """

    def __init__(self, trial: optuna.Trial, report_interval: int = 50) -> None:
        from .._internal._dependencies import import_optional_dependency

        optuna_mod = import_optional_dependency("optuna")
        self._trial = trial
        self._optuna_pruned_exc_class = optuna_mod.TrialPruned
        self.report_interval = report_interval

    def __call__(self, epoch: int, metric_score: float) -> bool:
        """Report intermediate score to Optuna. Returns `True` if trial should be pruned."""
        self._trial.report(metric_score, step=epoch)
        return bool(self._trial.should_prune())


def _check_pruning(callbacks: list[Any] | None, step: int, score: float) -> None:
    if not callbacks:
        return
    for cb in callbacks:
        if not cb(step, score):
            continue
        exc_cls = getattr(cb, "_optuna_pruned_exc_class", None)
        if exc_cls is not None:
            raise exc_cls()
        try:
            from .._internal._dependencies import import_optional_dependency

            raise import_optional_dependency("optuna").TrialPruned()
        except ImportError as err:
            raise RuntimeError(f"Trial pruned at step {step} with score {score:.4f}.") from err


@dataclass
class CrossValidationResult:
    """Result of a cross-validation hyperparameter search.

    Attributes
    ----------
    best_params : dict[str, Any]
        Hyperparameter configuration that maximised the target metric.
    best_score : float
        Mean score of the best configuration across folds.
    results : list[dict[str, Any]]
        Full results for every parameter configuration. Each dict contains
        ``"params"``, ``"mean_<metric>"``, ``"std_<metric>"`` for all
        computed metrics, and ``"fold_scores"`` with per-fold detail.
    best_model : Any | None
        If ``refit_best=True`` was passed to :func:`cross_validate`, this
        holds the model retrained on the **full** dataset with the best
        parameters.  Otherwise ``None``.
    """

    best_params: dict[str, Any] = field(default_factory=dict)
    best_score: float = 0.0
    results: list[dict[str, Any]] = field(default_factory=list)
    best_model: Any | None = None


def _rust_model_kind(model_class: type) -> str | None:
    from ..recommenders.als import ALS
    from ..recommenders.bpr import BPR
    from ..recommenders.lightgcn import LightGCN
    from ..recommenders.svd import SVD

    for cls, tag in ((ALS, "als"), (BPR, "bpr"), (SVD, "svd"), (LightGCN, "lightgcn")):
        if issubclass(model_class, cls):
            return tag
    return None


def _refit_model(
    model_class: type[Any],
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str | None,
    params: dict[str, Any],
    seed: int,
) -> Any:
    init_params = inspect.signature(model_class.__init__).parameters
    kw: dict[str, Any] = {"user_col": user_col, "item_col": item_col, **params}
    if "seed" in init_params and "seed" not in kw:
        kw["seed"] = seed
    if rating_col is not None:
        kw["rating_col"] = rating_col
    return model_class.from_transactions(df, **kw).fit()


def _format_rust_cv_results(
    combos: list[dict[str, Any]],
    means_list: list[list[float]],
    stds_list: list[list[float]],
    folds_list: list[list[list[float]]],
    metrics: list[str],
) -> list[dict[str, Any]]:
    wanted = set(metrics)
    out: list[dict[str, Any]] = []
    for params, means, stds, fold_raw in zip(combos, means_list, stds_list, folds_list, strict=True):
        fold_scores = [
            {name: vals[idx] for idx, name in enumerate(_RUST_METRIC_ORDER) if name in wanted} for vals in fold_raw
        ]
        entry: dict[str, Any] = {"params": params, "fold_scores": fold_scores}
        for idx, name in enumerate(_RUST_METRIC_ORDER):
            if name in wanted:
                entry[f"mean_{name}"] = float(means[idx])
                entry[f"std_{name}"] = float(stds[idx])
        out.append(entry)
    return out


def _cross_validate_rust(
    *,
    model_class: type[Any],
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str | None,
    param_combinations: list[dict[str, Any]],
    n_folds: int,
    k: int,
    metric: str,
    metrics: list[str],
    refit_best: bool,
    verbose: bool,
    seed: int,
    kind: str | None = None,
    callbacks: list[Any] | None = None,
) -> CrossValidationResult:
    import numpy as np

    if kind is None:
        kind = _rust_model_kind(model_class)
        if kind is None:
            raise TypeError(f"Model class {model_class.__name__} is not supported by Rust cross-validation")
    combos = param_combinations

    from .._internal._dependencies import import_optional_dependency

    pd_mod = import_optional_dependency("pandas")
    u_codes, u_uniques = pd_mod.factorize(df[user_col], sort=False)
    i_codes, i_uniques = pd_mod.factorize(df[item_col], sort=True)
    n_users, n_items = len(u_uniques), len(i_uniques)
    users = u_codes.astype(np.int32).tolist()
    items = i_codes.astype(np.int32).tolist()
    values = np.asarray(df[rating_col], dtype=np.float32).tolist() if rating_col is not None else [1.0] * len(users)

    if kind == "als":
        from ..recommenders.als import ALS

        base = ALS()
        eals_default = True if model_class is not ALS else base.use_eals
        factors = [int(p.get("factors", base.factors)) for p in combos]
        regs = [float(p.get("regularization", base.regularization)) for p in combos]
        alphas = [float(p.get("alpha", base.alpha)) for p in combos]
        iters = [int(p.get("iterations", base.iterations)) for p in combos]
        use_eals = [bool(p.get("use_eals", eals_default)) for p in combos]
        eals_iters = [int(p.get("eals_iters", base.eals_iters)) for p in combos]
        cg_iters = [int(p.get("cg_iters", base.cg_iters)) for p in combos]
        use_chol = [bool(p.get("use_cholesky", base.use_cholesky)) for p in combos]
        seeds = [int(p.get("seed", seed)) for p in combos]
        and_m = [int(p.get("anderson_m", base.anderson_m)) for p in combos]
        pop_w = [str(p.get("popularity_weighting", base.popularity_weighting)) for p in combos]
        biases = [bool(p.get("use_biases", base.use_biases)) for p in combos]

        best_idx, best_mean, means_l, stds_l, folds_l = _rusket.cross_validate_als(
            users,
            items,
            values,
            n_users,
            n_items,
            factors,
            regs,
            alphas,
            iters,
            use_eals,
            eals_iters,
            cg_iters,
            use_chol,
            seeds,
            and_m,
            pop_w,
            biases,
            n_folds,
            k,
            metric,
            seed,
            verbose,
        )
    else:
        d = _GENERIC_DEFAULTS.get(kind, _GENERIC_DEFAULTS["bpr"])
        n_cfg = len(combos)
        factors = [int(p.get("factors", d["factors"])) for p in combos]
        regs = [float(p.get("lambda_", p.get("regularization", d["regularization"]))) for p in combos]
        iters = [int(p.get("iterations", d["iterations"])) for p in combos]
        seeds = [int(p.get("seed", seed)) for p in combos]
        alphas = [float(p.get("alpha", d["alpha"])) for p in combos]
        lrs = [float(p.get("learning_rate", d["learning_rate"])) for p in combos]
        layers = [int(p.get("k_layers", d["k_layers"])) for p in combos]

        best_idx, best_mean, means_l, stds_l, folds_l = _rusket.cross_validate_generic(
            kind,
            users,
            items,
            values,
            n_users,
            n_items,
            factors,
            regs,
            iters,
            seeds,
            alphas,
            [False] * n_cfg,
            [0] * n_cfg,
            [0] * n_cfg,
            [False] * n_cfg,
            [0] * n_cfg,
            ["none"] * n_cfg,
            [False] * n_cfg,
            lrs,
            layers,
            n_folds,
            k,
            metric,
            seed,
            verbose,
        )

    results = _format_rust_cv_results(combos, means_l, stds_l, folds_l, metrics)
    best_params = combos[best_idx]
    if callbacks:
        _check_pruning(callbacks, max(iters, default=1), float(best_mean))
    if verbose:
        logger.info(f"Best: {metric}@{k}={best_mean:.4f}  params={best_params}")

    best_model = (
        _refit_model(model_class, df, user_col, item_col, rating_col, best_params, seed) if refit_best else None
    )
    return CrossValidationResult(
        best_params=best_params,
        best_score=float(best_mean),
        results=results,
        best_model=best_model,
    )


def _cross_validate_python(
    *,
    model_class: type[Any],
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str | None,
    param_combinations: list[dict[str, Any]],
    n_folds: int,
    k: int,
    metric: str,
    metrics: list[str],
    refit_best: bool,
    verbose: bool,
    seed: int,
    callbacks: list[Any] | None = None,
) -> CrossValidationResult:
    import numpy as np

    combos = param_combinations

    from .metrics import MetricName, evaluate

    rng = np.random.default_rng(seed)
    idx_perm = np.arange(len(df))
    rng.shuffle(idx_perm)
    split_chunks = np.array_split(idx_perm, n_folds)

    folds: list[tuple[Any, Any]] = []
    for fi in range(n_folds):
        tr_idx = np.concatenate([split_chunks[j] for j in range(n_folds) if j != fi])
        folds.append((df.iloc[tr_idx].reset_index(drop=True), df.iloc[split_chunks[fi]].reset_index(drop=True)))

    n_cfg = len(combos)
    init_params = inspect.signature(model_class.__init__).parameters

    def run_one(ci: int, params: dict[str, Any]) -> dict[str, Any]:
        fold_scores: list[dict[str, float]] = []
        for fi, (tr_df, te_df) in enumerate(folds):
            kw: dict[str, Any] = {"user_col": user_col, "item_col": item_col, **params}
            if "seed" in init_params and "seed" not in kw:
                kw["seed"] = seed
            if rating_col is not None:
                kw["rating_col"] = rating_col

            model = model_class.from_transactions(tr_df, **kw).fit()
            eval_df = te_df.rename(columns={user_col: "user", item_col: "item"})
            scores = evaluate(model, eval_df, k=k, metrics=cast(list["MetricName"], metrics))
            fold_scores.append(scores)

            primary = scores.get(metric, 0.0)
            if callbacks:
                _check_pruning(callbacks, params.get("iterations", 1) * (fi + 1), primary)
            if verbose:
                desc = " ".join(f"{key}={val}" for key, val in params.items()) if params else "(defaults)"
                logger.info(f"[{ci + 1}/{n_cfg}] {desc}  fold {fi + 1}/{n_folds}  {metric}@{k}={primary:.4f}")
            del model

        entry: dict[str, Any] = {"params": params, "fold_scores": fold_scores}
        for m in metrics:
            vals = [fs.get(m, 0.0) for fs in fold_scores]
            entry[f"mean_{m}"] = float(np.mean(vals))
            entry[f"std_{m}"] = float(np.std(vals))
        return entry

    all_results: list[dict[str, Any]] = [{}] * n_cfg
    workers = min(n_cfg, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_ci = {pool.submit(run_one, ci, p): ci for ci, p in enumerate(combos)}
        completed: Any = as_completed(future_to_ci)
        if verbose:
            try:
                from tqdm.auto import tqdm

                completed = tqdm(completed, total=n_cfg, desc="Cross-validation", unit="config")
            except ImportError:
                pass
        for fut in completed:
            all_results[future_to_ci[fut]] = fut.result()

    best_mean = -1.0
    best_params: dict[str, Any] = {}
    for entry in all_results:
        score = entry[f"mean_{metric}"]
        if score > best_mean:
            best_mean = score
            best_params = entry["params"]

    if verbose:
        logger.info(f"Best: {metric}@{k}={best_mean:.4f}  params={best_params}")

    best_model = (
        _refit_model(model_class, df, user_col, item_col, rating_col, best_params, seed) if refit_best else None
    )
    return CrossValidationResult(
        best_params=best_params,
        best_score=best_mean,
        results=all_results,
        best_model=best_model,
    )


def cross_validate(
    model_class: type,
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str | None = None,
    param_grid: dict[str, list[Any]] | None = None,
    n_folds: int = 3,
    k: int = 10,
    metric: str = "precision",
    metrics: list[str] | None = None,
    callbacks: list[Any] | None = None,
    refit_best: bool = False,
    verbose: bool = True,
    seed: int = 42,
) -> CrossValidationResult:
    """K-fold grid-search cross-validation for implicit recommenders.

    Searches over every combination in *param_grid*, evaluating each one
    with *n_folds*-fold cross-validation.  The configuration that
    maximises the *metric* (averaged over folds) is returned as the best.

    For **ALS** and **eALS** models the entire train→recommend→evaluate
    loop runs natively in Rust with rayon parallelism across parameter
    configurations — typically an order-of-magnitude faster than the
    Python path used for other model classes.

    Parameters
    ----------
    model_class : type
        The recommender class (e.g. ``ALS``, ``eALS``, ``BPR``).
    df : pd.DataFrame
        The full interaction dataframe.
    user_col : str
        Name of the user column.
    item_col : str
        Name of the item column.
    rating_col : str or None, default=None
        Name of the rating/confidence column (pass ``None`` for binary).
    param_grid : dict[str, list[Any]] or None
        Hyperparameter grid.  Keys are constructor kwargs, values are
        lists of values to try.  Example::

            {"factors": [32, 64], "alpha": [10, 40], "regularization": [0.01, 0.1]}

        If ``None`` or empty, a single run with the class defaults is
        performed (useful for getting baseline metrics).
    n_folds : int, default=3
        Number of cross-validation folds.
    k : int, default=10
        Cutoff for ranking metrics (precision@k, ndcg@k, …).
    metric : str, default="precision"
        Primary metric to maximise.  One of ``"precision"``, ``"recall"``,
        ``"ndcg"``, ``"hr"``.
    metrics : list[str] or None
        All metrics to compute per fold.  Defaults to
        ``["precision", "recall", "ndcg", "hr"]``.
    callbacks : list[PruningCallback] or None
        List of callbacks to run during training. Useful for early stopping
        (e.g., pruning trials in Optuna).
    refit_best : bool, default=False
        If ``True``, retrain the best configuration on the entire dataset
        and store it in :attr:`CrossValidationResult.best_model`.
    verbose : bool, default=True
        Print progress to stdout.
    seed : int, default=42
        Random seed for shuffling the folds.

    Returns
    -------
    CrossValidationResult
        Object containing best params, best score, full per-config results,
        and optionally a refitted model.

    Examples
    --------
    >>> import rusket
    >>> result = rusket.cross_validate(
    ...     rusket.ALS,
    ...     df,
    ...     user_col="user_id",
    ...     item_col="item_id",
    ...     param_grid={"factors": [32, 64], "alpha": [10, 40]},
    ...     n_folds=3,
    ...     metric="precision",
    ... )
    >>> print(result.best_params)
    >>> print(result.best_score)
    """
    active_metrics = ["precision", "recall", "ndcg", "hr"] if metrics is None else list(metrics)
    if metric not in active_metrics:
        active_metrics.insert(0, metric)

    if not param_grid:
        combos: list[dict[str, Any]] = [{}]
    else:
        keys = list(param_grid.keys())
        combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*param_grid.values())]

    kind = _rust_model_kind(model_class)
    if kind is not None:
        return _cross_validate_rust(
            kind=kind,
            model_class=model_class,
            df=df,
            user_col=user_col,
            item_col=item_col,
            rating_col=rating_col,
            param_combinations=combos,
            n_folds=n_folds,
            k=k,
            metric=metric,
            metrics=active_metrics,
            callbacks=callbacks,
            refit_best=refit_best,
            verbose=verbose,
            seed=seed,
        )
    return _cross_validate_python(
        model_class=model_class,
        df=df,
        user_col=user_col,
        item_col=item_col,
        rating_col=rating_col,
        param_combinations=combos,
        n_folds=n_folds,
        k=k,
        metric=metric,
        metrics=active_metrics,
        callbacks=callbacks,
        refit_best=refit_best,
        verbose=verbose,
        seed=seed,
    )


__all__ = [
    "PruningCallback",
    "OptunaPruningCallback",
    "train_test_split",
    "leave_one_out_split",
    "chronological_split",
    "group_temporal_split",
    "user_stratified_split",
    "CrossValidationResult",
    "cross_validate",
    "OptunaSearchSpace",
    "optuna_optimize",
]
