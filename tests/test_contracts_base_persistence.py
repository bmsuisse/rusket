"""Contract tests for BaseModel, SequentialRecommender, and model persistence."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import rusket
from rusket.model import BaseModel, SequentialRecommender, load_model

pl = pytest.importorskip("polars")


class DummyBaseModel(BaseModel):
    """Minimal concrete BaseModel subclass for testing classmethod forwarding."""

    def __init__(self, captured: dict[str, Any]) -> None:
        self.captured = captured

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> DummyBaseModel:
        return cls(
            {
                "data": data,
                "transaction_col": transaction_col,
                "item_col": item_col,
                "verbose": verbose,
                "kwargs": kwargs,
            }
        )


class DummySequential(SequentialRecommender):
    """Minimal concrete SequentialRecommender subclass."""


def test_base_model_abstract_and_dir_filters_underscores() -> None:
    """BaseModel cannot be instantiated directly, and __dir__ hides underscore names."""
    assert issubclass(rusket.BaseModel, BaseModel)
    with pytest.raises(TypeError):
        BaseModel()  # type: ignore[abstract]  # ty: ignore[abstract-class-instantiation]

    model = rusket.ALS.from_factors(
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    entries = dir(model)
    assert len(entries) > 0
    assert all(not name.startswith("_") for name in entries)
    for expected in ("from_transactions", "from_ratings", "from_pandas", "from_polars", "from_arrow", "save", "load"):
        assert expected in entries


def test_base_model_factory_shorthands_forward_arguments() -> None:
    """from_pandas, from_polars, from_arrow, from_spark, and from_ratings forward to from_transactions."""
    pdf = pd.DataFrame({"u": ["u1", "u2"], "i": ["a", "b"], "r": [1.0, 2.0]})
    pldf = pl.from_pandas(pdf)
    arrow_tbl = pa.Table.from_pandas(pdf)

    m_pd = DummyBaseModel.from_pandas(pdf, transaction_col="u", item_col="i", verbose=1, extra=10)
    assert m_pd.captured["transaction_col"] == "u"
    assert m_pd.captured["item_col"] == "i"
    assert m_pd.captured["verbose"] == 1
    assert m_pd.captured["kwargs"] == {"extra": 10}

    m_pl = DummyBaseModel.from_polars(pldf, transaction_col="u", item_col="i", verbose=2)
    assert m_pl.captured["transaction_col"] == "u"
    assert m_pl.captured["item_col"] == "i"
    assert m_pl.captured["verbose"] == 2

    m_ar = DummyBaseModel.from_arrow(arrow_tbl, transaction_col="u", item_col="i")
    assert m_ar.captured["transaction_col"] == "u"
    assert m_ar.captured["item_col"] == "i"

    m_sp = DummyBaseModel.from_spark(pdf, transaction_col="u", item_col="i", tag="spark")
    assert m_sp.captured["transaction_col"] == "u"
    assert m_sp.captured["kwargs"] == {"tag": "spark"}

    # from_ratings maps user_col -> transaction_col and forwards rating_col when given
    m_rat = DummyBaseModel.from_ratings(pdf, user_col="u", item_col="i", rating_col="r", verbose=1)
    assert m_rat.captured["transaction_col"] == "u"
    assert m_rat.captured["item_col"] == "i"
    assert m_rat.captured["verbose"] == 1
    assert m_rat.captured["kwargs"] == {"rating_col": "r"}

    # from_ratings omits rating_col when None and preserves explicit transaction_col
    m_rat_explicit = DummyBaseModel.from_ratings(
        pdf,
        user_col="ignored_user",
        transaction_col="explicit_txn",
        item_col="i",
    )
    assert m_rat_explicit.captured["transaction_col"] == "explicit_txn"
    assert "rating_col" not in m_rat_explicit.captured["kwargs"]


def test_base_model_shorthands_on_als_with_pandas_polars_arrow_ratings() -> None:
    """ALS inherits BaseModel shorthands that prepare and fit across dataframe backends."""
    pdf = pd.DataFrame(
        {
            "user": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "item": ["a", "b", "b", "c", "a", "c"],
            "rating": [2.0, 1.0, 3.0, 1.0, 1.5, 2.5],
        }
    )
    for model in (
        rusket.ALS.from_pandas(
            pdf, transaction_col="user", item_col="item", factors=2, iterations=2, seed=7, use_cuda=False
        ),
        rusket.ALS.from_polars(
            pl.from_pandas(pdf),
            transaction_col="user",
            item_col="item",
            factors=2,
            iterations=2,
            seed=7,
            use_cuda=False,
        ),
        rusket.ALS.from_arrow(
            pa.Table.from_pandas(pdf),
            transaction_col="user",
            item_col="item",
            factors=2,
            iterations=2,
            seed=7,
            use_cuda=False,
        ),
        rusket.ALS.from_ratings(
            pdf, user_col="user", item_col="item", rating_col="rating", factors=2, iterations=2, seed=7, use_cuda=False
        ),
    ):
        assert model.fitted is False
        model.fit()
        assert model.fitted is True
        assert model.user_factors.shape == (3, 2)
        assert model.item_factors.shape == (3, 2)


def test_persistence_pickle_and_portable_round_trip(tmp_path: Path) -> None:
    """save/load and load_model preserve factors, biases, and recommendations in both formats."""
    user_factors = np.array([[1.0, 0.5], [-0.5, 1.5]], dtype=np.float32)
    item_factors = np.array([[0.8, 0.2], [0.1, 0.9], [-0.3, 0.7]], dtype=np.float32)
    user_biases = np.array([0.1, -0.2], dtype=np.float32)
    item_biases = np.array([0.05, 0.15, -0.1], dtype=np.float32)
    model = rusket.ALS.from_factors(
        user_factors,
        item_factors,
        user_labels=["alice", "bob"],
        item_labels=["x", "y", "z"],
        global_bias=0.25,
        user_biases=user_biases,
        item_biases=item_biases,
    )
    orig_ids, orig_scores = model.recommend_items(0, n=3, exclude_seen=False)

    # Pickle format with automatic nested parent directory creation
    pkl_path = tmp_path / "nested" / "dir" / "model.pkl"
    model.save(pkl_path)
    assert pkl_path.is_file()

    for loaded in (rusket.ALS.load(pkl_path), rusket.load_model(pkl_path), load_model(pkl_path)):
        assert isinstance(loaded, rusket.ALS)
        assert loaded.fitted is True
        np.testing.assert_allclose(loaded.user_factors, user_factors)
        np.testing.assert_allclose(loaded.item_factors, item_factors)
        assert loaded.global_bias == pytest.approx(0.25)
        np.testing.assert_allclose(loaded.user_biases, user_biases)
        np.testing.assert_allclose(loaded.item_biases, item_biases)
        l_ids, l_scores = loaded.recommend_items(0, n=3, exclude_seen=False)
        np.testing.assert_array_equal(l_ids, orig_ids)
        np.testing.assert_allclose(l_scores, orig_scores)

    # Portable .rusket directory format
    portable_path = tmp_path / "portable_model.rusket"
    model.save(portable_path)
    assert portable_path.is_dir()

    for loaded in (rusket.ALS.load(portable_path), rusket.load_model(portable_path), load_model(portable_path)):
        assert isinstance(loaded, rusket.ALS)
        assert loaded.fitted is True
        np.testing.assert_allclose(loaded.user_factors, user_factors)
        np.testing.assert_allclose(loaded.item_factors, item_factors)
        assert loaded.global_bias == pytest.approx(0.25)
        l_ids, l_scores = loaded.recommend_items(0, n=3, exclude_seen=False)
        np.testing.assert_array_equal(l_ids, orig_ids)
        np.testing.assert_allclose(l_scores, orig_scores)


def test_persistence_miner_round_trip(tmp_path: Path) -> None:
    """Miner save/load and load_model preserve fitted state and item names."""
    df = pd.DataFrame(
        {
            "bread": [True, True, False, True],
            "milk": [True, True, True, False],
            "butter": [False, True, True, True],
        }
    )
    miner = rusket.FPGrowth(df, min_support=0.5, use_colnames=True)
    miner.fit()

    pkl_path = tmp_path / "miner.pkl"
    miner.save(pkl_path)
    loaded = load_model(pkl_path)
    assert isinstance(loaded, rusket.FPGrowth)
    assert loaded.fitted is True
    assert loaded.item_names == ["bread", "milk", "butter"]


def test_persistence_portable_overwrite_sequence_and_class_mismatch_warning(tmp_path: Path) -> None:
    """Overwriting a .rusket directory replaces prior model state; wrong class load warns."""
    portable_path = tmp_path / "replaceable.rusket"

    m1 = rusket.ALS.from_factors(
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    m1.save(portable_path)
    loaded1 = load_model(portable_path)
    assert loaded1.item_factors.shape == (2, 2)

    m2 = rusket.ALS.from_factors(
        np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        np.array([[0.5, 0.5, 0.5], [1.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )
    m2.save(portable_path)
    loaded2 = load_model(portable_path)
    assert loaded2.item_factors.shape == (3, 3)
    np.testing.assert_allclose(loaded2.user_factors, np.array([[1.0, 2.0, 3.0]], dtype=np.float32))

    # Loading an ALS artifact via SVD.load emits a UserWarning
    with pytest.warns(UserWarning, match="saved as ALS but loaded as SVD"):
        rusket.SVD.load(portable_path)

    pkl_path = tmp_path / "als_for_warn.pkl"
    m1.save(pkl_path)
    with pytest.warns(UserWarning, match="saved as ALS but loaded as SVD"):
        rusket.SVD.load(pkl_path)


def test_persistence_error_cases(tmp_path: Path) -> None:
    """Persistence raises clear errors for missing files, empty dirs, and invalid pickled objects."""
    missing = tmp_path / "does_not_exist.pkl"
    with pytest.raises(FileNotFoundError):
        rusket.ALS.load(missing)
    with pytest.raises(FileNotFoundError):
        load_model(missing)

    empty_dir = tmp_path / "empty_model.rusket"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_model(empty_dir)

    scalar_pkl = tmp_path / "scalar.pkl"
    scalar_pkl.write_bytes(pickle.dumps(42))
    with pytest.raises(TypeError):
        rusket.ALS.load(scalar_pkl)
    with pytest.raises(TypeError):
        load_model(scalar_pkl)


def test_sequential_recommender_base_defaults() -> None:
    """SequentialRecommender rejects unknown kwargs and raises NotImplementedError for base methods."""
    seq = DummySequential()
    assert isinstance(seq, SequentialRecommender)
    assert isinstance(seq, BaseModel)
    assert seq.fitted is False

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        DummySequential(unknown_param=123)

    df = pd.DataFrame({"u": [1, 1], "i": ["a", "b"]})
    with pytest.raises(NotImplementedError):
        DummySequential.from_transactions(df, transaction_col="u", item_col="i")

    with pytest.raises(NotImplementedError):
        _ = seq.item_factors
