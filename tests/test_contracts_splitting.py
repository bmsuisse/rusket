"""Contract tests for train/test and temporal splitting utilities."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from rusket import (
    chronological_split,
    group_temporal_split,
    leave_one_out_split,
    train_test_split,
    user_stratified_split,
)
from rusket.evaluation.model_selection import (
    chronological_split as ms_chronological_split,
)
from rusket.evaluation.model_selection import (
    group_temporal_split as ms_group_temporal_split,
)
from rusket.evaluation.model_selection import (
    leave_one_out_split as ms_leave_one_out_split,
)
from rusket.evaluation.model_selection import (
    train_test_split as ms_train_test_split,
)
from rusket.evaluation.model_selection import (
    user_stratified_split as ms_user_stratified_split,
)

duckdb = pytest.importorskip("duckdb")
pl = pytest.importorskip("polars")


def make_interaction_df(n_rows: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [i % 5 for i in range(n_rows)],
            "item_id": [100 + i for i in range(n_rows)],
            "ts": [1000 - i * 5 for i in range(n_rows)],
        }
    )


def test_train_test_split_determinism_deprecation_and_validation() -> None:
    df = make_interaction_df(40)
    original_copy = df.copy()

    tr1, te1 = train_test_split(df, "user_id", "item_id", test_size=0.25, seed=7)
    tr2, te2 = ms_train_test_split(df, "user_id", "item_id", test_size=0.25, seed=7)
    tr3, te3 = train_test_split(df, "user_id", "item_id", test_size=0.25, seed=99)

    # Exact reproducibility and submodule parity
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)
    # Input DataFrame is not mutated
    pd.testing.assert_frame_equal(df, original_copy)

    # Partition invariant & reset index
    assert len(tr1) + len(te1) == len(df)
    assert len(te1) == 10
    assert list(tr1.index) == list(range(len(tr1)))
    assert list(te1.index) == list(range(len(te1)))
    combined = pd.concat([tr1, te1], ignore_index=True).sort_values("item_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, df.sort_values("item_id").reset_index(drop=True))

    # Different seed produces a different split
    assert not te1["item_id"].equals(te3["item_id"])

    # Deprecated random_state warns and overrides seed
    with pytest.warns(DeprecationWarning, match="random_state"):
        tr_rs, te_rs = train_test_split(df, "user_id", "item_id", test_size=0.25, seed=1, random_state=7)
    pd.testing.assert_frame_equal(tr_rs, tr1)
    pd.testing.assert_frame_equal(te_rs, te1)

    # Empty DataFrame
    empty = pd.DataFrame({"user_id": pd.Series([], dtype="int64"), "item_id": pd.Series([], dtype="int64")})
    tr_e, te_e = train_test_split(empty, "user_id", "item_id", test_size=0.2)
    assert len(tr_e) == 0 and len(te_e) == 0

    # Validation errors
    with pytest.raises(TypeError, match="pandas DataFrame"):
        train_test_split(cast(Any, [(0, 1), (1, 2)]), "user_id", "item_id")
    for bad_size in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="test_size"):
            train_test_split(df, "user_id", "item_id", test_size=bad_size)


def test_leave_one_out_split_timestamps_random_and_validation() -> None:
    df = pd.DataFrame(
        {
            "u": [0, 0, 0, 1, 2, 2],
            "i": [10, 20, 30, 40, 50, 60],
            "ts_int": [100, 300, 200, 50, 20, 10],
            "ts_flt": [1.0, 3.5, 2.0, 0.5, 0.2, 0.1],
            "ts_dt": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-03",
                    "2026-01-02",
                    "2026-01-01",
                    "2026-01-05",
                    "2026-01-04",
                ]
            ),
        }
    )

    # With int, float, and datetime64 timestamps, latest row per multi-item user goes to test;
    # single-interaction user (u=1) remains in train.
    for ts_col in ("ts_int", "ts_flt", "ts_dt"):
        tr, te = leave_one_out_split(df, "u", "i", timestamp_col=ts_col)
        assert list(tr.index) == list(range(len(tr)))
        assert list(te.index) == list(range(len(te)))
        assert len(tr) == 4 and len(te) == 2
        assert dict(zip(te["u"].tolist(), te["i"].tolist(), strict=True)) == {0: 20, 2: 50}
        assert 1 in set(tr["u"].tolist()) and 1 not in set(te["u"].tolist())

    # Submodule parity and random mode (timestamp_col=None)
    tr_r1, te_r1 = leave_one_out_split(df, "u", "i", timestamp_col=None, seed=11)
    tr_r2, te_r2 = ms_leave_one_out_split(df, "u", "i", timestamp_col=None, seed=11)
    pd.testing.assert_frame_equal(tr_r1, tr_r2)
    pd.testing.assert_frame_equal(te_r1, te_r2)
    assert len(tr_r1) == 4 and len(te_r1) == 2
    assert set(te_r1["u"].tolist()) == {0, 2}

    # Float integer-valued and object-int columns are accepted
    df_flt_int = pd.DataFrame({"u": [0.0, 0.0, 1.0, 1.0], "i": [1.0, 2.0, 3.0, 4.0]})
    tr_fi, te_fi = leave_one_out_split(df_flt_int, "u", "i", seed=42)
    assert len(tr_fi) == 2 and len(te_fi) == 2

    df_obj_int = pd.DataFrame({"u": pd.Series([0, 0, 1, 1], dtype=object), "i": pd.Series([1, 2, 3, 4], dtype=object)})
    tr_oi, te_oi = leave_one_out_split(df_obj_int, "u", "i", seed=42)
    assert len(tr_oi) == 2 and len(te_oi) == 2

    # Empty DataFrame
    empty = pd.DataFrame({"u": pd.Series([], dtype="int32"), "i": pd.Series([], dtype="int32")})
    tr_e, te_e = leave_one_out_split(empty, "u", "i")
    assert len(tr_e) == 0 and len(te_e) == 0

    # Validation errors
    with pytest.raises(TypeError, match="pandas DataFrame"):
        leave_one_out_split(cast(Any, {"u": [0, 0], "i": [1, 2]}), "u", "i")

    bad_dfs = [
        pd.DataFrame({"u": ["a", "a"], "i": [1, 2]}),
        pd.DataFrame({"u": [0.5, 0.5], "i": [1, 2]}),
        pd.DataFrame({"u": [0.0, float("nan")], "i": [1, 2]}),
        pd.DataFrame({"u": pd.Series([True, False], dtype=object), "i": [1, 2]}),
        pd.DataFrame({"u": [0, 2**31], "i": [1, 2]}),
    ]
    for bad_df in bad_dfs:
        with pytest.raises(ValueError, match="numeric/integer"):
            leave_one_out_split(bad_df, "u", "i")

    with pytest.raises(ValueError, match="numeric float"):
        leave_one_out_split(pd.DataFrame({"u": [0, 0], "i": [1, 2], "ts": ["bad", "ts"]}), "u", "i", timestamp_col="ts")

    with pytest.raises(ValueError, match="numeric float"):
        leave_one_out_split(
            pd.DataFrame({"u": [0, 0], "i": [1, 2], "ts": np.array([1, 2**63], dtype=np.uint64)}),
            "u",
            "i",
            timestamp_col="ts",
        )


def test_chronological_split_ordering_and_edges() -> None:
    df = pd.DataFrame(
        {
            "user": [1, 2, 3, 4, 5],
            "item": [10, 20, 30, 40, 50],
            "ts": [50, 10, 40, 20, 30],
        }
    )
    tr, te = chronological_split(df, timestamp_col="ts", test_size=0.4)
    tr_ms, te_ms = ms_chronological_split(df, timestamp_col="ts", test_size=0.4)
    pd.testing.assert_frame_equal(tr, tr_ms)
    pd.testing.assert_frame_equal(te, te_ms)

    # int(5 * 0.6) == 3 train rows, 2 test rows, strictly ordered by ts
    assert tr["ts"].tolist() == [10, 20, 30]
    assert te["ts"].tolist() == [40, 50]
    assert list(tr.index) == [0, 1, 2]
    assert list(te.index) == [0, 1]

    # Datetime timestamps
    df_dt = pd.DataFrame(
        {
            "user": [0, 1, 2, 3],
            "ts": pd.to_datetime(["2026-04-01", "2026-01-01", "2026-03-01", "2026-02-01"]),
        }
    )
    tr_dt, te_dt = chronological_split(df_dt, "ts", test_size=0.25)
    assert len(tr_dt) == 3 and len(te_dt) == 1
    assert tr_dt["ts"].max() < te_dt["ts"].min()

    # Empty DataFrame
    empty = pd.DataFrame({"ts": pd.Series([], dtype="int64")})
    tr_e, te_e = chronological_split(empty, "ts", test_size=0.2)
    assert len(tr_e) == 0 and len(te_e) == 0

    for bad_size in (0.0, -0.5, 1.0, 2.0):
        with pytest.raises(ValueError, match="test_size"):
            chronological_split(df, "ts", test_size=bad_size)


def test_user_stratified_split_quotas_min_train_and_edges() -> None:
    # u0: 5 rows -> int(5*0.4)=2 test, 3 train
    # u1: 2 rows -> int(2*0.4)=0 test, 2 train
    # u2: 3 rows -> with min_train_items=2, int(3*0.4)=1 test, 2 train
    # u3: 1 row -> 0 test, 1 train
    df = pd.DataFrame(
        {
            "u": ["u0"] * 5 + ["u1"] * 2 + ["u2"] * 3 + ["u3"],
            "item": list(range(11)),
        }
    )
    tr1, te1 = user_stratified_split(df, "u", test_size=0.4, min_train_items=2, random_state=123)
    tr2, te2 = ms_user_stratified_split(df, "u", test_size=0.4, min_train_items=2, random_state=123)
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)

    assert len(tr1) + len(te1) == len(df)
    assert tr1.groupby("u").size().to_dict() == {"u0": 3, "u1": 2, "u2": 2, "u3": 1}
    assert te1.groupby("u").size().to_dict() == {"u0": 2, "u2": 1}

    # min_train_items clamp: test_size=0.9 on u0 (5 items) would want 4 test,
    # but min_train_items=4 clamps test to 1
    tr_clamp, te_clamp = user_stratified_split(df, "u", test_size=0.9, min_train_items=4, random_state=123)
    assert tr_clamp.groupby("u").size().to_dict()["u0"] == 4
    assert te_clamp.groupby("u").size().to_dict() == {"u0": 1}

    # min_train_items larger than any user's interactions -> all in train, empty test
    tr_all, te_all = user_stratified_split(df, "u", test_size=0.5, min_train_items=10, random_state=123)
    assert len(tr_all) == len(df) and len(te_all) == 0

    # Empty DataFrame
    empty = pd.DataFrame({"u": pd.Series([], dtype="object"), "item": pd.Series([], dtype="int64")})
    tr_e, te_e = user_stratified_split(empty, "u", test_size=0.2, random_state=1)
    assert len(tr_e) == 0 and len(te_e) == 0

    for bad_size in (0.0, -0.1, 1.0, 1.1):
        with pytest.raises(ValueError, match="test_size"):
            user_stratified_split(df, "u", test_size=bad_size)


def test_group_temporal_split_boundaries_quarantine_and_backends() -> None:
    df = pd.DataFrame(
        {
            "grp": [
                "g_train",
                "g_train",
                "g_val_edge",
                "g_val_edge",
                "g_test_edge",
                "g_span_tv",
                "g_span_tv",
                "g_span_vt",
                "g_span_vt",
                "g_span_tt",
                "g_span_tt",
                "g_null_ts",
                "g_null_ts",
            ],
            "ts": [
                10.0,
                19.9,  # strictly < 20.0 -> train
                20.0,  # == val_from -> val
                29.9,  # strictly < 30.0 -> val
                30.0,  # == test_from -> test
                15.0,
                25.0,  # spans train/val -> excluded
                25.0,
                35.0,  # spans val/test -> excluded
                5.0,
                40.0,  # spans train/test -> excluded
                12.0,
                float("nan"),  # missing timestamp -> quarantined
            ],
            "val": list(range(13)),
        }
    )

    tr, va, te, excluded = group_temporal_split(df, "grp", "ts", val_from=20.0, test_from=30.0)
    tr_ms, va_ms, te_ms, exc_ms = ms_group_temporal_split(df, "grp", "ts", val_from=20.0, test_from=30.0)
    pd.testing.assert_frame_equal(tr, tr_ms)
    pd.testing.assert_frame_equal(va, va_ms)
    pd.testing.assert_frame_equal(te, te_ms)
    assert excluded == exc_ms == 4

    assert set(tr["grp"].tolist()) == {"g_train"}
    assert set(va["grp"].tolist()) == {"g_val_edge"}
    assert set(te["grp"].tolist()) == {"g_test_edge"}
    assert len(tr) == 2 and len(va) == 2 and len(te) == 1

    # Polars and DuckDB inputs produce matching splits
    clean_df = df[df["grp"] != "g_null_ts"].reset_index(drop=True)
    tr_p, va_p, te_p, exc_p = group_temporal_split(pl.from_pandas(clean_df), "grp", "ts", val_from=20.0, test_from=30.0)
    assert exc_p == 3
    assert set(tr_p["grp"].tolist()) == {"g_train"}
    assert set(va_p["grp"].tolist()) == {"g_val_edge"}
    assert set(te_p["grp"].tolist()) == {"g_test_edge"}

    con = duckdb.connect(":memory:")
    con.register("events_tbl", clean_df)
    tr_d, va_d, te_d, exc_d = group_temporal_split(
        con.sql("SELECT grp, ts, val FROM events_tbl"),
        "grp",
        "ts",
        val_from=20.0,
        test_from=30.0,
    )
    assert exc_d == 3
    assert set(tr_d["grp"].tolist()) == {"g_train"}
    assert set(va_d["grp"].tolist()) == {"g_val_edge"}
    assert set(te_d["grp"].tolist()) == {"g_test_edge"}

    # Empty DataFrame
    empty = pd.DataFrame({"grp": pd.Series([], dtype="object"), "ts": pd.Series([], dtype="float64")})
    tr_e, va_e, te_e, exc_e = group_temporal_split(empty, "grp", "ts", val_from=10.0, test_from=20.0)
    assert len(tr_e) == 0 and len(va_e) == 0 and len(te_e) == 0 and exc_e == 0

    # Validation errors
    with pytest.raises(ValueError, match="precede"):
        group_temporal_split(clean_df, "grp", "ts", val_from=30.0, test_from=30.0)
    with pytest.raises(ValueError, match="precede"):
        group_temporal_split(clean_df, "grp", "ts", val_from=40.0, test_from=30.0)

    null_grp = pd.DataFrame({"grp": ["g1", None], "ts": [1.0, 2.0]})
    with pytest.raises(ValueError, match="null"):
        group_temporal_split(null_grp, "grp", "ts", val_from=5.0, test_from=10.0)
