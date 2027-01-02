"""Optuna Bayesian hyperparameter optimisation for rusket models."""

from __future__ import annotations

import builtins
import inspect
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class OptunaSearchSpace:
    """Defines the search space for a single hyperparameter.

    Use the class methods to create search space entries::

        OptunaSearchSpace.int("factors", 16, 256, log=True)
        OptunaSearchSpace.float("regularization", 1e-4, 1.0, log=True)
        OptunaSearchSpace.categorical("use_eals", [True, False])

    Attributes
    ----------
    name : str
        The hyperparameter name (must match the model constructor kwarg).
    kind : str
        One of ``"int"``, ``"float"``, or ``"categorical"``.
    low : Any
        Lower bound (for int/float).
    high : Any
        Upper bound (for int/float).
    choices : list[Any] | None
        The list of choices (for categorical).
    log : bool
        Whether to sample in log-space (for int/float).
    step : int | float | None
        Step size (for int/float).
    """

    name: str
    kind: str = "float"
    low: Any = None
    high: Any = None
    choices: list[Any] | None = None
    log: bool = False
    step: builtins.int | builtins.float | None = None

    @classmethod
    def int(
        cls,
        name: str,
        low: builtins.int,
        high: builtins.int,
        *,
        log: bool = False,
        step: builtins.int | None = None,
    ) -> OptunaSearchSpace:
        """Integer parameter."""
        return cls(name=name, kind="int", low=low, high=high, log=log, step=step)

    @classmethod
    def float(
        cls,
        name: str,
        low: builtins.float,
        high: builtins.float,
        *,
        log: bool = False,
        step: builtins.float | None = None,
    ) -> OptunaSearchSpace:
        """Float parameter."""
        return cls(name=name, kind="float", low=low, high=high, log=log, step=step)

    @classmethod
    def categorical(cls, name: str, choices: list[Any]) -> OptunaSearchSpace:
        """Categorical parameter."""
        return cls(name=name, kind="categorical", choices=choices)


def _default_als_space() -> list[OptunaSearchSpace]:
    return [
        OptunaSearchSpace.int("factors", 16, 256, log=True),
        OptunaSearchSpace.float("alpha", 1.0, 100.0, log=True),
        OptunaSearchSpace.float("regularization", 1e-4, 1.0, log=True),
        OptunaSearchSpace.int("iterations", 5, 50),
        OptunaSearchSpace.categorical("use_eals", [True, False]),
        OptunaSearchSpace.categorical("popularity_weighting", ["none", "sqrt", "log", "linear"]),
        OptunaSearchSpace.categorical("use_biases", [True, False]),
        OptunaSearchSpace.int("anderson_m", 0, 5),
    ]


def _sample_params(trial: Any, space: list[OptunaSearchSpace]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for entry in space:
        if entry.kind == "categorical":
            params[entry.name] = trial.suggest_categorical(entry.name, entry.choices)
            continue
        kw: dict[str, Any] = {"log": entry.log}
        if entry.step is not None:
            kw["step"] = entry.step
        if entry.kind == "int":
            params[entry.name] = trial.suggest_int(entry.name, entry.low, entry.high, **kw)
        elif entry.kind == "float":
            params[entry.name] = trial.suggest_float(entry.name, entry.low, entry.high, **kw)
    return params


def optuna_optimize(
    model_class: type[Any],
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str | None = None,
    search_space: list[OptunaSearchSpace] | None = None,
    n_trials: int = 50,
    n_folds: int = 3,
    k: int = 10,
    metric: str = "precision",
    refit_best: bool = False,
    verbose: bool = True,
    seed: int = 42,
    study: Any = None,
    mlflow_tracking: bool = False,
    enable_pruning: bool = False,
    callbacks: list[Any] | None = None,
    **study_kwargs: Any,
) -> Any:
    """Bayesian hyperparameter optimisation using `Optuna <https://optuna.org>`_.

    Uses Optuna's TPE (Tree-structured Parzen Estimator) sampler to
    intelligently explore the hyperparameter space.  For **ALS** / **eALS**
    models, each trial runs the Rust-native cross-validation backend,
    making each evaluation extremely fast.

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
    search_space : list[OptunaSearchSpace] or None
        The search space.  If ``None``, a sensible default for ALS is used::

            [
                OptunaSearchSpace.int("factors", 16, 256, log=True),
                OptunaSearchSpace.float("alpha", 1.0, 100.0, log=True),
                OptunaSearchSpace.float("regularization", 1e-4, 1.0, log=True),
                OptunaSearchSpace.int("iterations", 5, 50),
                OptunaSearchSpace.categorical("use_eals", [True, False]),
                OptunaSearchSpace.categorical("popularity_weighting", ["none", "sqrt", "log", "linear"]),
                OptunaSearchSpace.categorical("use_biases", [True, False]),
                OptunaSearchSpace.int("anderson_m", 0, 5),
            ]

    n_trials : int, default=50
        Number of Optuna trials.
    n_folds : int, default=3
        Number of cross-validation folds.
    k : int, default=10
        Cutoff for ranking metrics.
    metric : str, default="precision"
        Primary metric to maximise.
    refit_best : bool, default=False
        If ``True``, retrain the best configuration on the full dataset.
    verbose : bool, default=True
        Print progress.
    seed : int, default=42
        Random seed.
    study : optuna.Study or None
        An existing Optuna study to resume.  If ``None``, a new one is created.
    mlflow_tracking : bool, default=False
        If ``True``, log every trial's parameters and metrics to MLflow
        using ``optuna_integration.MLflowCallback``.  Requires the
        ``mlflow`` and ``optuna-integration`` packages.
    enable_pruning : bool, default=False
        If ``True``, raises `optuna.TrialPruned` if intermediate evaluation score
        is deemed unpromising, saving evaluation time.
    callbacks : list[Any] or None
        Extra Optuna callbacks passed to ``study.optimize()``.
    **study_kwargs
        Extra kwargs passed to ``optuna.create_study()`` (e.g. ``sampler``).

    Returns
    -------
    CrossValidationResult
        Same result type as :func:`cross_validate`.

    Examples
    --------
    >>> import rusket
    >>> result = rusket.optuna_optimize(
    ...     rusket.ALS,
    ...     df,
    ...     user_col="user_id",
    ...     item_col="item_id",
    ...     n_trials=30,
    ...     metric="ndcg",
    ... )
    >>> print(result.best_params)
    >>> print(result.best_score)

    With MLflow tracking::

        result = rusket.optuna_optimize(
            rusket.ALS, df,
            user_col="user_id", item_col="item_id",
            n_trials=50, mlflow_tracking=True,
        )
    """
    from .._internal._dependencies import import_optional_dependency
    from .model_selection import CrossValidationResult, OptunaPruningCallback, cross_validate

    try:
        optuna = import_optional_dependency("optuna")
    except ImportError as err:
        raise ImportError("Optuna is required for optuna_optimize(). Install it with: pip install optuna") from err

    space = _default_als_space() if search_space is None else search_space
    trial_records: list[dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = _sample_params(trial, space)
        cv_cbs = [OptunaPruningCallback(trial)] if enable_pruning else None
        cv_res = cross_validate(
            model_class=model_class,
            df=df,
            user_col=user_col,
            item_col=item_col,
            rating_col=rating_col,
            param_grid={key: [val] for key, val in params.items()},
            n_folds=n_folds,
            k=k,
            metric=metric,
            refit_best=False,
            verbose=False,
            seed=seed,
            callbacks=cv_cbs,
        )
        trial_records.append(cv_res.results[0])
        if verbose:
            summary = " ".join(f"{key}={val}" for key, val in params.items())
            logger.info(f"Trial {trial.number}: {metric}@{k}={cv_res.best_score:.4f}  {summary}")
        return cv_res.best_score

    active_cbs: list[Any] = list(callbacks) if callbacks else []
    if mlflow_tracking:
        try:
            from optuna_integration import MLflowCallback
        except ImportError as err:
            raise ImportError(
                "MLflow tracking requires 'mlflow' and 'optuna-integration'. "
                "Install them with: pip install mlflow optuna-integration"
            ) from err
        active_cbs.insert(
            0,
            MLflowCallback(metric_name=metric, create_experiment=False, mlflow_kwargs={"nested": True}),
        )

    prev_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pbar = None
    if verbose:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=n_trials, desc="Optuna hyperparameter search", unit="trial")
        except ImportError:
            pass

    if pbar is not None:

        def _on_trial(st: Any, _trial: Any) -> None:
            try:
                best = st.best_trial
                pbar.set_postfix_str(f"best trial: {best.number}, best value: {best.value:.6f}")
            except ValueError:
                pbar.set_postfix_str("no completed trials yet")
            pbar.update(1)

        active_cbs.append(_on_trial)

    try:
        active_study = optuna.create_study(direction="maximize", **study_kwargs) if study is None else study
        active_study.optimize(objective, n_trials=n_trials, callbacks=active_cbs or None, show_progress_bar=False)
    finally:
        if pbar is not None:
            pbar.close()
        optuna.logging.set_verbosity(prev_verbosity)

    try:
        best_params = active_study.best_trial.params
        best_score = active_study.best_trial.value or 0.0
    except ValueError:
        logger.warning("Optuna study finished with no completed trials (all trials were pruned or failed).")
        return CrossValidationResult(best_params={}, best_score=0.0, results=trial_records, best_model=None)

    if verbose:
        logger.info(f"Best: {metric}@{k}={best_score:.4f}  params={best_params}")

    best_model = None
    if refit_best:
        init_sig = inspect.signature(model_class.__init__).parameters
        kw: dict[str, Any] = {"user_col": user_col, "item_col": item_col, **best_params}
        if "seed" in init_sig and "seed" not in kw:
            kw["seed"] = seed
        if rating_col is not None:
            kw["rating_col"] = rating_col
        best_model = model_class.from_transactions(df, **kw).fit()

    return CrossValidationResult(
        best_params=best_params,
        best_score=best_score,
        results=trial_records,
        best_model=best_model,
    )
