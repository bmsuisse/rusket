"""Subprocess crash-regression tests.

Every case runs in a fresh Python interpreter via ``subprocess.run`` so that a
native panic / ``SIGABRT`` / ``SIGSEGV`` in Rust cannot kill the pytest runner.
Malformed inputs must either succeed safely or raise a Python exception
(``ValueError``, ``RuntimeError``, ``TypeError``) — never terminate with a
negative return code.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest


def _run_case(code: str) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(code).lstrip()
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )


def _assert_no_crash(code: str, *, expect_error: bool = False) -> None:
    proc = _run_case(code)
    assert proc.returncode >= 0, (
        f"Process killed by signal {-proc.returncode}!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    if expect_error:
        assert proc.returncode != 0, (
            f"Expected Python exception, got exit 0.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


CASES: dict[str, tuple[str, bool]] = {
    "negative_csr_indices": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        mat = sparse.csr_matrix(
            (np.array([1.0], dtype=np.float32), np.array([-1], dtype=np.int32), np.array([0, 1], dtype=np.int32)),
            shape=(1, 4),
        )
        for cls in (rusket.ALS, rusket.BPR, rusket.EASE, rusket.ItemKNN, rusket.SVD, rusket.LightGCN):
            try:
                cls(factors=2) if cls not in (rusket.EASE, rusket.ItemKNN) else cls()
                m = cls(factors=2) if cls not in (rusket.EASE, rusket.ItemKNN) else cls()
                m.fit(mat)
            except (ValueError, RuntimeError, TypeError):
                pass
        """,
        False,
    ),
    "oob_csr_column_indices": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        mat = sparse.csr_matrix(
            (np.array([1.0], dtype=np.float32), np.array([99], dtype=np.int32), np.array([0, 1], dtype=np.int32)),
            shape=(1, 4),
        )
        for cls in (rusket.ALS, rusket.BPR, rusket.EASE, rusket.ItemKNN, rusket.SVD, rusket.LightGCN):
            try:
                m = cls(factors=2) if cls not in (rusket.EASE, rusket.ItemKNN) else cls()
                m.fit(mat)
            except (ValueError, RuntimeError, TypeError):
                pass
        """,
        False,
    ),
    "non_monotonic_csr_indptr": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        mat = sparse.csr_matrix(
            (np.array([1.0, 1.0], dtype=np.float32), np.array([0, 1], dtype=np.int32), np.array([0, 2, 1], dtype=np.int32)),
            shape=(2, 4),
        )
        for cls in (rusket.ALS, rusket.BPR, rusket.EASE, rusket.ItemKNN, rusket.SVD, rusket.LightGCN):
            try:
                m = cls(factors=2) if cls not in (rusket.EASE, rusket.ItemKNN) else cls()
                m.fit(mat)
            except (ValueError, RuntimeError, TypeError):
                pass
        """,
        False,
    ),
    "empty_matrices": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        for shape in ((0, 0), (5, 0), (0, 5)):
            mat = sparse.csr_matrix(shape, dtype=np.float32)
            for cls in (rusket.ALS, rusket.BPR, rusket.EASE, rusket.ItemKNN, rusket.SVD, rusket.LightGCN):
                try:
                    m = cls(factors=2) if cls not in (rusket.EASE, rusket.ItemKNN) else cls()
                    m.fit(mat)
                except (ValueError, RuntimeError, TypeError):
                    pass
        """,
        False,
    ),
    "nan_inf_inputs": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        for bad in (np.nan, np.inf, -np.inf):
            mat = sparse.csr_matrix(
                (np.array([bad, 1.0], dtype=np.float32), np.array([0, 1], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)),
                shape=(2, 2),
            )
            for cls in (rusket.ALS, rusket.BPR, rusket.EASE, rusket.SVD, rusket.LightGCN):
                try:
                    m = cls(factors=2) if cls is not rusket.EASE else cls()
                    m.fit(mat)
                except (ValueError, RuntimeError, TypeError):
                    pass
        """,
        False,
    ),
    "factors_zero": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        mat = sparse.csr_matrix(np.array([[1, 0, 1], [0, 1, 1]], dtype=np.float32))
        for cls in (rusket.ALS, rusket.BPR, rusket.SVD, rusket.LightGCN, rusket.FM):
            try:
                m = cls(factors=0)
                if cls is rusket.FM:
                    m.fit(mat, np.array([1.0, 0.0], dtype=np.float32))
                else:
                    m.fit(mat)
            except (ValueError, RuntimeError, TypeError):
                pass
        """,
        False,
    ),
    "negative_k_recommend": (
        """
        import numpy as np
        from scipy import sparse
        import rusket

        mat = sparse.csr_matrix(np.array([[1, 0, 1, 0], [0, 1, 1, 1], [1, 1, 0, 0]], dtype=np.float32))
        model = rusket.ALS(factors=2, iterations=2, seed=1).fit(mat)
        model.recommend_items(0, n=-5)
        """,
        True,
    ),
    "non_contiguous_arrays": (
        """
        import numpy as np
        import rusket

        arr = np.arange(40, dtype=np.float32).reshape(8, 5)[::2, ::2]
        assert not arr.flags.c_contiguous
        if hasattr(rusket, "AnnIndex"):
            try:
                rusket.AnnIndex(arr, metric="euclidean")
            except (ValueError, RuntimeError, TypeError):
                pass
        if hasattr(rusket, "IncrementalPCA"):
            try:
                rusket.IncrementalPCA(n_components=2).fit(arr)
            except (ValueError, RuntimeError, TypeError):
                pass
        """,
        False,
    ),
    "sequential_empty_and_negative_ids": (
        """
        import rusket

        for name in ("FPMC", "SASRec", "BERT4Rec"):
            cls = getattr(rusket, name, None)
            if cls is None:
                continue
            for seqs in ([], [[]], [[0, -1, 2]], [[-5]]):
                try:
                    m = cls(factors=4, iterations=1, seed=1)
                    m.fit(seqs)
                except (ValueError, RuntimeError, TypeError, OverflowError):
                    pass
        """,
        False,
    ),
}


@pytest.mark.parametrize("name", list(CASES.keys()))
def test_crash_regression(name: str) -> None:
    code, expect_error = CASES[name]
    _assert_no_crash(code, expect_error=expect_error)
