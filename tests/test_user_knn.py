from typing import Literal

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from rusket.recommenders.user_knn import UserKNN


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tx_id": [1, 1, 2, 2, 3, 3, 3, 4],
            "item_id": ["A", "B", "A", "C", "A", "B", "C", "B"],
        }
    )


def test_user_knn_fit_sparse() -> None:
    data = np.ones(8)
    row = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    col = np.array([0, 1, 0, 2, 0, 1, 2, 1])
    X = sp.csr_matrix((data, (row, col)), shape=(4, 3))

    model = UserKNN(method="cosine", k=2)
    model.fit(X)

    assert model.w_indptr is not None
    assert model.w_indices is not None
    assert model.w_data is not None


def test_user_knn_from_transactions(sample_transactions: pd.DataFrame) -> None:
    model = UserKNN.from_transactions(
        sample_transactions, user_col="tx_id", item_col="item_id", method="cosine", k=2
    ).fit()
    assert hasattr(model, "w_indptr")

    ids, scores = model.recommend_items(0, 2)
    assert len(ids) > 0
    assert len(scores) == len(ids)

    # recommend_users is not supported
    with pytest.raises(NotImplementedError):
        model.recommend_users(0, 2)  # type: ignore


def test_user_knn_methods(sample_transactions: pd.DataFrame) -> None:
    for method in ["bm25", "tfidf", "cosine", "count"]:
        model = UserKNN.from_transactions(
            sample_transactions,
            user_col="tx_id",
            item_col="item_id",
            method=method,
            k=2,  # type: ignore
        ).fit()
        assert model.w_indptr is not None  # type: ignore


def test_user_knn_unfitted() -> None:
    model = UserKNN()
    with pytest.raises(RuntimeError):
        model.recommend_items(0, 10)


def test_user_knn_out_of_bounds(sample_transactions: pd.DataFrame) -> None:
    model = UserKNN.from_transactions(sample_transactions, user_col="tx_id", item_col="item_id").fit()
    with pytest.raises(ValueError, match="out of bounds"):
        model.recommend_items(99, 10)


def test_user_knn_different_k(sample_transactions: pd.DataFrame) -> None:
    for k in [1, 2, 3]:
        model = UserKNN.from_transactions(sample_transactions, user_col="tx_id", item_col="item_id", k=k).fit()
        ids, scores = model.recommend_items(0, 3)
        assert len(ids) == len(scores)


def test_user_knn_exclude_seen(sample_transactions: pd.DataFrame) -> None:
    model = UserKNN.from_transactions(sample_transactions, user_col="tx_id", item_col="item_id", k=3).fit()

    ids_excl, _ = model.recommend_items(0, 10, exclude_seen=True)
    ids_all, _ = model.recommend_items(0, 10, exclude_seen=False)

    # With exclude_seen=False we should get at least as many results
    assert len(ids_all) >= len(ids_excl)


@pytest.mark.parametrize("method", ["bm25", "tfidf", "cosine", "count"])
def test_user_knn_duplicate_csr_matches_canonical_without_mutation(
    method: Literal["bm25", "tfidf", "cosine", "count"],
) -> None:
    rows = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int32)
    cols = np.array([0, 0, 1, 0, 2, 1, 2, 0, 1, 2], dtype=np.int32)
    data = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    csr_clean = sp.csr_matrix((data, (rows, cols)), shape=(5, 3))
    csr_clean.sum_duplicates()
    csr_clean.sort_indices()

    csr_dup = sp.csr_matrix(
        (data.copy(), cols.copy(), np.array([0, 3, 5, 7, 9, 10], dtype=np.int64)),
        shape=(5, 3),
    )
    csr_dup._has_canonical_format = False
    orig_data = csr_dup.data.copy()
    orig_indices = csr_dup.indices.copy()
    orig_indptr = csr_dup.indptr.copy()

    m_clean = UserKNN(method=method, k=3).fit(csr_clean)
    m_dup = UserKNN(method=method, k=3).fit(csr_dup)

    np.testing.assert_array_equal(csr_dup.data, orig_data)
    np.testing.assert_array_equal(csr_dup.indices, orig_indices)
    np.testing.assert_array_equal(csr_dup.indptr, orig_indptr)
    assert csr_dup.has_canonical_format is False

    ids_clean, scores_clean = m_clean.recommend_items(0, n=3, exclude_seen=False)
    ids_dup, scores_dup = m_dup.recommend_items(0, n=3, exclude_seen=False)
    assert list(ids_clean) == list(ids_dup)
    np.testing.assert_allclose(scores_clean, scores_dup, rtol=1e-5, atol=1e-6)
