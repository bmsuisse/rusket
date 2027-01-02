"""Contract tests for cross_validate, CrossValidationResult, OptunaSearchSpace, and optuna_optimize."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rusket import (
    ALS,
    BPR,
    NMF,
    SVD,
    CrossValidationResult,
    ItemKNN,
    LightGCN,
    OptunaSearchSpace,
    cross_validate,
    eALS,
    optuna_optimize,
)
from rusket.evaluation.model_selection import (
    CrossValidationResult as MS_CrossValidationResult,
)
from rusket.evaluation.model_selection import (
    OptunaPruningCallback,
    PruningCallback,
)
from rusket.evaluation.model_selection import (
    OptunaSearchSpace as MS_OptunaSearchSpace,
)
from rusket.evaluation.model_selection import (
    cross_validate as ms_cross_validate,
)
from rusket.evaluation.model_selection import (
    optuna_optimize as ms_optuna_optimize,
)

optuna = pytest.importorskip("optuna")


def make_cv_dataset(n_users: int = 16, n_items: int = 12, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    for u in range(n_users):
        base = (u * 2) % n_items
        for offset in range(5):
            item = (base + offset) % n_items
            rows.append(
                {
                    "user_id": 100 + u,
                    "item_id": 500 + item,
                    "rating": float(rng.integers(1, 6)),
                }
            )
    return pd.DataFrame(rows).drop_duplicates(subset=["user_id", "item_id"]).reset_index(drop=True)


class RecordingPrunerCallback:
    """Public PruningCallback implementation that records calls and optionally prunes."""

    def __init__(self, should_prune: bool) -> None:
        self.should_prune = should_prune
        self.calls: list[tuple[int, float]] = []

    def __call__(self, epoch: int, metric_score: float) -> bool:
        self.calls.append((epoch, metric_score))
        return self.should_prune


class AlwaysPrunePruner(optuna.pruners.BasePruner):
    """Optuna pruner that prunes every trial once reported."""

    def prune(self, study: optuna.study.Study, trial: optuna.trial.FrozenTrial) -> bool:
        del study, trial
        return True


def test_cross_validation_result_defaults_and_fields() -> None:
    default_res = CrossValidationResult()
    assert default_res.best_params == {}
    assert default_res.best_score == 0.0
    assert default_res.results == []
    assert default_res.best_model is None

    explicit = MS_CrossValidationResult(
        best_params={"factors": 8},
        best_score=0.42,
        results=[{"params": {"factors": 8}, "mean_ndcg": 0.42}],
        best_model=None,
    )
    assert explicit.best_params == {"factors": 8}
    assert explicit.best_score == pytest.approx(0.42)
    assert len(explicit.results) == 1


def test_cross_validate_als_grid_metric_addition_determinism_and_refit() -> None:
    df = make_cv_dataset()

    # Primary metric='ndcg' is not in metrics=['precision'] -> must be auto-included
    res1 = cross_validate(
        ALS,
        df,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating",
        param_grid={"factors": [4, 8], "iterations": [3]},
        n_folds=2,
        k=4,
        metric="ndcg",
        metrics=["precision"],
        refit_best=True,
        verbose=False,
        seed=42,
    )
    res2 = ms_cross_validate(
        ALS,
        df,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating",
        param_grid={"factors": [4, 8], "iterations": [3]},
        n_folds=2,
        k=4,
        metric="ndcg",
        metrics=["precision"],
        refit_best=False,
        verbose=False,
        seed=42,
    )

    assert isinstance(res1, CrossValidationResult)
    assert len(res1.results) == 2
    assert res1.best_params == res2.best_params
    assert res1.best_score == pytest.approx(res2.best_score, abs=1e-6)
    assert res2.best_model is None
    assert isinstance(res1.best_model, ALS)

    rec_ids, rec_scores = res1.best_model.recommend_items(0, n=3, exclude_seen=True)
    assert len(rec_ids) == 3 and len(rec_scores) == 3

    best_seen = -1.0
    for entry in res1.results:
        assert "mean_ndcg" in entry and "std_ndcg" in entry
        assert "mean_precision" in entry and "std_precision" in entry
        assert "mean_recall" not in entry
        assert len(entry["fold_scores"]) == 2
        ndcg_folds = [fs["ndcg"] for fs in entry["fold_scores"]]
        assert entry["mean_ndcg"] == pytest.approx(float(np.mean(ndcg_folds)), abs=1e-5)
        assert entry["std_ndcg"] == pytest.approx(float(np.std(ndcg_folds)), abs=1e-5)
        best_seen = max(best_seen, entry["mean_ndcg"])
    assert res1.best_score == pytest.approx(best_seen, abs=1e-5)

    # Empty param_grid and None param_grid run a single default configuration
    res_empty = cross_validate(
        eALS,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={},
        n_folds=2,
        k=4,
        verbose=False,
        seed=42,
    )
    assert len(res_empty.results) == 1
    assert res_empty.best_params == {}
    assert 0.0 <= res_empty.best_score <= 1.0


def test_cross_validate_generic_rust_and_python_fallback_paths() -> None:
    df = make_cv_dataset()

    # Rust generic paths: BPR, SVD, LightGCN
    bpr_res = cross_validate(
        BPR,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={"factors": [4], "iterations": [5]},
        n_folds=2,
        k=4,
        metric="hr",
        verbose=False,
        seed=7,
    )
    assert len(bpr_res.results) == 1
    assert 0.0 <= bpr_res.best_score <= 1.0

    svd_res = cross_validate(
        SVD,
        df,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating",
        param_grid={"factors": [4], "iterations": [5]},
        n_folds=2,
        k=4,
        metric="recall",
        refit_best=True,
        verbose=False,
        seed=7,
    )
    assert isinstance(svd_res.best_model, SVD)
    assert 0.0 <= svd_res.best_score <= 1.0

    lgcn_res = cross_validate(
        LightGCN,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={"factors": [4], "iterations": [3], "k_layers": [2]},
        n_folds=2,
        k=4,
        verbose=False,
        seed=7,
    )
    assert len(lgcn_res.results) == 1
    assert lgcn_res.best_params == {"factors": 4, "iterations": 3, "k_layers": 2}
    lgcn_entry = lgcn_res.results[0]
    assert len(lgcn_entry["fold_scores"]) == 2
    lgcn_folds = [fs["precision"] for fs in lgcn_entry["fold_scores"]]
    assert lgcn_entry["mean_precision"] == pytest.approx(float(np.mean(lgcn_folds)), abs=1e-5)
    assert lgcn_entry["std_precision"] == pytest.approx(float(np.std(lgcn_folds)), abs=1e-5)
    assert lgcn_res.best_score == pytest.approx(lgcn_entry["mean_precision"], abs=1e-5)
    assert 0.0 <= lgcn_res.best_score <= 1.0

    # Pure-Python ThreadPoolExecutor fallback path: ItemKNN and NMF (with refit_best=True)
    knn_res = cross_validate(
        ItemKNN,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={"k": [3, 6]},
        n_folds=2,
        k=4,
        metric="ndcg",
        metrics=["ndcg", "hr"],
        refit_best=False,
        verbose=False,
        seed=7,
    )
    assert len(knn_res.results) == 2
    assert knn_res.best_params["k"] in (3, 6)
    assert knn_res.best_model is None
    for entry in knn_res.results:
        assert len(entry["fold_scores"]) == 2
        vals = [fs["ndcg"] for fs in entry["fold_scores"]]
        assert entry["mean_ndcg"] == pytest.approx(float(np.mean(vals)), abs=1e-6)
        assert entry["std_ndcg"] == pytest.approx(float(np.std(vals)), abs=1e-6)

    nmf_res = cross_validate(
        NMF,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={"factors": [4], "iterations": [5]},
        n_folds=2,
        k=4,
        metric="precision",
        refit_best=True,
        verbose=False,
        seed=7,
    )
    assert isinstance(nmf_res.best_model, NMF)
    assert 0.0 <= nmf_res.best_score <= 1.0


def test_pruning_callbacks_in_cross_validate_and_optuna() -> None:
    df = make_cv_dataset()

    # Non-pruning callback records step and score without raising (Rust ALS path)
    cb_keep: PruningCallback = RecordingPrunerCallback(should_prune=False)
    res_keep = cross_validate(
        ALS,
        df,
        user_col="user_id",
        item_col="item_id",
        param_grid={"factors": [4], "iterations": [3]},
        n_folds=2,
        k=4,
        callbacks=[cb_keep],
        verbose=False,
        seed=42,
    )
    assert isinstance(res_keep, CrossValidationResult)
    assert isinstance(cb_keep, RecordingPrunerCallback)
    assert len(cb_keep.calls) >= 1
    for step, score in cb_keep.calls:
        assert step > 0
        assert 0.0 <= score <= 1.0

    # Pruning callback returning True raises optuna.TrialPruned (ALS path)
    cb_prune = RecordingPrunerCallback(should_prune=True)
    with pytest.raises(optuna.TrialPruned):
        cross_validate(
            ALS,
            df,
            user_col="user_id",
            item_col="item_id",
            param_grid={"factors": [4], "iterations": [3]},
            n_folds=2,
            k=4,
            callbacks=[cb_prune],
            verbose=False,
            seed=42,
        )
    assert len(cb_prune.calls) == 1

    # Pruning callback on Python CV path (NMF) aborts on fold 1
    cb_py = RecordingPrunerCallback(should_prune=True)
    with pytest.raises(optuna.TrialPruned):
        cross_validate(
            NMF,
            df,
            user_col="user_id",
            item_col="item_id",
            param_grid={"factors": [4], "iterations": [3]},
            n_folds=3,
            k=4,
            callbacks=[cb_py],
            verbose=False,
            seed=42,
        )
    assert len(cb_py.calls) == 1

    # Direct OptunaPruningCallback lifecycle across two trials in a study
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0),
    )
    outcomes: list[bool] = []

    def objective(trial: optuna.Trial) -> float:
        cb = OptunaPruningCallback(trial, report_interval=5)
        assert cb.report_interval == 5
        score = 0.9 if trial.number == 0 else 0.01
        pruned = cb(epoch=1, metric_score=score)
        outcomes.append(pruned)
        if pruned:
            raise optuna.TrialPruned()
        return score

    study.optimize(objective, n_trials=2)
    assert outcomes == [False, True]
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert study.trials[1].state == optuna.trial.TrialState.PRUNED


def test_optuna_search_space_factories() -> None:
    sp_int = OptunaSearchSpace.int("factors", 4, 16, log=True)
    sp_int_step = MS_OptunaSearchSpace.int("iterations", 2, 10, step=2)
    sp_flt = OptunaSearchSpace.float("regularization", 1e-3, 1.0, log=True)
    sp_flt_step = MS_OptunaSearchSpace.float("alpha", 1.0, 5.0, step=0.5)
    sp_cat = OptunaSearchSpace.categorical("use_biases", [True, False])
    sp_cat_ms = MS_OptunaSearchSpace.categorical("use_biases", [True, False])

    assert sp_int.name == "factors" and sp_int.kind == "int"
    assert sp_int.low == 4 and sp_int.high == 16 and sp_int.log is True and sp_int.step is None
    assert sp_int_step.step == 2 and sp_int_step.log is False
    assert sp_flt.kind == "float" and sp_flt.log is True
    assert sp_flt_step.step == 0.5 and sp_flt_step.log is False
    assert sp_cat.kind == "categorical" and sp_cat.choices == [True, False]
    assert sp_cat == sp_cat_ms


def test_optuna_optimize_resume_study_callbacks_and_all_pruned() -> None:
    df = make_cv_dataset()
    space = [
        OptunaSearchSpace.int("factors", 4, 8, step=2),
        OptunaSearchSpace.float("regularization", 0.01, 0.2, log=True),
        OptunaSearchSpace.categorical("use_biases", [True, False]),
        OptunaSearchSpace.int("iterations", 2, 4),
    ]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    seen_trials: list[int] = []

    def track_trial(st: object, tr: optuna.trial.FrozenTrial) -> None:
        del st
        seen_trials.append(tr.number)

    # First run: 2 trials on fresh study
    res1 = optuna_optimize(
        ALS,
        df,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating",
        search_space=space,
        n_trials=2,
        n_folds=2,
        k=4,
        metric="ndcg",
        refit_best=False,
        verbose=False,
        seed=42,
        study=study,
        callbacks=[track_trial],
    )
    assert len(res1.results) == 2
    assert len(study.trials) == 2
    assert seen_trials == [0, 1]
    assert res1.best_params["factors"] in (4, 6, 8)
    assert 0.01 <= res1.best_params["regularization"] <= 0.2
    assert res1.best_params["use_biases"] in (True, False)
    assert res1.best_model is None

    # Second run: resume same study for 2 more trials with refit_best=True
    res2 = ms_optuna_optimize(
        ALS,
        df,
        user_col="user_id",
        item_col="item_id",
        rating_col="rating",
        search_space=space,
        n_trials=2,
        n_folds=2,
        k=4,
        metric="ndcg",
        refit_best=True,
        verbose=False,
        seed=42,
        study=study,
        callbacks=[track_trial],
    )
    assert len(study.trials) == 4
    assert seen_trials == [0, 1, 2, 3]
    assert res2.best_score >= res1.best_score - 1e-9
    assert isinstance(res2.best_model, ALS)

    # All-pruned study returns empty CrossValidationResult gracefully
    pruned_res = optuna_optimize(
        NMF,
        df,
        user_col="user_id",
        item_col="item_id",
        search_space=[OptunaSearchSpace.int("factors", 2, 4), OptunaSearchSpace.int("iterations", 2, 3)],
        n_trials=2,
        n_folds=2,
        k=4,
        enable_pruning=True,
        pruner=AlwaysPrunePruner(),
        verbose=False,
        seed=42,
    )
    assert pruned_res.best_params == {}
    assert pruned_res.best_score == 0.0
    assert pruned_res.best_model is None
    assert pruned_res.results == []
