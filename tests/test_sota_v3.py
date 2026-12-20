"""Tests for SOTA v3 algorithms: CoVisitation, LightFM, SemanticIDTokenizer/RQKMeans, and FEASE/RDLAE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse as sp

import rusket


def test_covisitation_time_event_and_duckdb(tmp_path: Path) -> None:
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE products (item_id VARCHAR, category VARCHAR);
        INSERT INTO products VALUES
            ('a', 'c1'), ('b', 'c1'), ('c', 'c1'), ('d', 'c2');

        CREATE TABLE events (session_id INT, ts DOUBLE, event_type VARCHAR, item_id VARCHAR);
        INSERT INTO events VALUES
            (1, 0.0,   'click', 'a'),
            (1, 10.0,  'buy',   'b'),
            (1, 500.0, 'click', 'c'),
            (2, 0.0,   'click', 'a'),
            (2, 10.0,  'buy',   'b'),
            (2, 20.0,  'buy',   'c'),
            (3, 0.0,   'click', 'd'),
            (3, 15.0,  'buy',   'c');
    """)

    model = rusket.CoVisitation.from_transactions(
        con.sql("SELECT session_id, ts, event_type, item_id FROM events"),
        transaction_col="session_id",
        item_col="item_id",
        timestamp_col="ts",
        event_col="event_type",
        time_decay="exponential",
        time_decay_tau=100.0,
        event_weights={("click", "buy"): 5.0, ("click", "click"): 0.5},
        top_k_neighbors=10,
    ).fit()

    items, scores = model.recommend_items(["a"], n=2, exclude_seen=True)
    assert items[0] == "b"
    assert scores[0] > 0.0

    # Zero-copy Arrow PyCapsule DuckDB JOIN round-trip
    recs = model.recommend_table([["a"], ["d"]], n=2, users=["s1", "s3"])  # noqa: F841
    rows = con.sql("""
        SELECT r.user_id, r.item_id, p.category, r.score
        FROM recs r
        JOIN products p USING (item_id)
        ORDER BY r.user_id, r.score DESC
    """).fetchall()
    assert len(rows) > 0
    assert [r[1] for r in rows if r[0] == "s1"][0] == "b"

    # Portable .rusket round-trip
    save_path = tmp_path / "covisit.rusket"
    model.save(save_path)
    loaded = rusket.load_model(save_path)
    got_items, got_scores = loaded.recommend_items(["a"], n=2, exclude_seen=True)
    assert list(got_items) == list(items)
    assert list(got_scores) == pytest.approx(list(scores))


def test_lightfm_warp_bpr_logistic_and_cold_start(tmp_path: Path) -> None:
    # Two clear clusters: users 0,1 like items 0,1,2; users 2,3 like items 3,4,5.
    inter = sp.csr_matrix(
        (
            np.ones(12, dtype=np.float32),
            (
                [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
                [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5],
            ),
        ),
        shape=(4, 6),
    )
    user_features = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )

    for loss in ("warp", "bpr", "logistic"):
        m = rusket.LightFM(factors=8, loss=loss, learning_rate=0.1, epochs=40, seed=42).fit(  # type: ignore[arg-type]
            inter, user_features=user_features
        )
        assert m.user_factors.shape == (4, 8)
        assert m.item_factors.shape == (6, 8)
        recs, scores = m.recommend_items(0, n=3, exclude_seen=False)
        assert len(recs) == 3
        assert np.all(np.isfinite(scores))

    warp_model = rusket.LightFM(factors=8, loss="warp", learning_rate=0.1, epochs=50, seed=42).fit(
        inter, user_features=user_features
    )
    # Cold-start user with feature 0 should prefer cluster {0, 1, 2}.
    cold_ids, _ = warp_model.recommend_cold_user([0], n=3)
    assert {int(i) for i in cold_ids} == {0, 1, 2}

    # Portable .rusket round-trip
    save_path = tmp_path / "lightfm.rusket"
    warp_model.save(save_path)
    loaded = rusket.load_model(save_path)
    exp_i, exp_s = warp_model.recommend_items(0, n=3, exclude_seen=False)
    got_i, got_s = loaded.recommend_items(0, n=3, exclude_seen=False)
    assert list(got_i) == list(exp_i)
    assert list(got_s) == pytest.approx(list(exp_s))


def test_semantic_id_tokenizer_rq_and_prq(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    c0 = rng.normal(loc=[5.0, 0.0, 0.0, 0.0], scale=0.05, size=(12, 4)).astype(np.float32)
    c1 = rng.normal(loc=[0.0, 5.0, 0.0, 0.0], scale=0.05, size=(12, 4)).astype(np.float32)
    emb = np.vstack([c0, c1])

    for projected in (True, False):
        tok = rusket.SemanticIDTokenizer(n_levels=3, codebook_size=2, max_iter=20, projected=projected, seed=42).fit(
            emb
        )
        codes = tok.encode(emb)
        assert codes.shape == (24, 3)
        # Level-0 prefix separates the two clusters cleanly.
        assert len(set(codes[:12, 0].tolist())) == 1
        assert len(set(codes[12:, 0].tolist())) == 1
        assert codes[0, 0] != codes[12, 0]

        recon = tok.decode(codes)
        assert recon.shape == (24, 4)
        err = tok.reconstruction_error(emb)
        assert np.isfinite(err)

    # Zero-collision unique Semantic IDs even on identical duplicates
    dups = np.vstack([emb[:1], emb[:1], emb[:1]])
    tok_u = rusket.RQKMeans(n_levels=2, codebook_size=2, deduplicate=True, seed=1).fit(emb)
    unique_codes = tok_u.encode(dups)
    assert unique_codes.shape == (3, 3)
    assert len({tuple(row) for row in unique_codes.tolist()}) == 3

    # Portable .rusket round-trip
    save_path = tmp_path / "sid.rusket"
    tok_u.save(save_path)
    loaded = rusket.load_model(save_path)
    assert np.array_equal(loaded.encode(emb), tok_u.encode(emb))


def test_ease_fease_and_rdlae() -> None:
    inter = sp.csr_matrix(
        (
            np.ones(8, dtype=np.float32),
            ([0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 2, 3, 2, 3]),
        ),
        shape=(4, 4),
    )

    # RDLAE relaxes zero diagonal up to diag_max (upper bound, not equality).
    rdlae = rusket.EASE(regularization=1.0, diag_max=0.3).fit(inter)
    diag = np.diag(rdlae.item_weights)
    assert np.all(diag >= 0.0)
    assert np.all(diag <= 0.3001)

    # Identity matrix with lambda=500, diag_max=0.5: unconstrained diag is 1/501 < 0.5.
    eye = sp.csr_matrix(np.eye(3, dtype=np.float32))
    rdlae_eye = rusket.EASE(regularization=500.0, diag_max=0.5).fit(eye)
    np.testing.assert_allclose(np.diag(rdlae_eye.item_weights), 1.0 / 501.0, rtol=1e-4, atol=1e-5)

    # Backward-compatible positional args: EASE(regularization, verbose).
    ease_pos = rusket.EASE(500.0, 1)
    assert ease_pos.regularization == 500.0
    assert ease_pos.verbose == 1
    assert ease_pos.diag_max is None

    # FEASE pulls item-item weights toward content prior R
    prior = np.zeros((4, 4), dtype=np.float32)
    prior[0, 2] = prior[2, 0] = 1.0
    base = rusket.EASE(regularization=1.0).fit(inter)
    fease = rusket.EASE(regularization=1.0, delta=10.0).fit(inter, content_prior=prior)
    assert fease.item_weights[0, 2] > base.item_weights[0, 2]
    assert np.allclose(np.diag(fease.item_weights), 0.0)


def test_covisitation_metadata_alignment_and_corrupt_json_rejected() -> None:
    import pytest

    from rusket import _rusket as _rust  # type: ignore[attr-defined]

    sessions = [["a", "b"], ["a", "c"]]
    events = [["view", "buy"], ["view", "buy"]]
    times = [[0.0, 10.0], [0.0, 10.0]]
    cov = rusket.CoVisitation(
        recency_half_life=10.0,
        event_weights={("view", "buy"): 3.0},
    ).fit(sessions, session_times=times, session_events=events)
    assert isinstance(cov, rusket.model.SequentialRecommender)

    # Unknown item in history must not discard aligned times/events.
    ids_with_unk, scores_with_unk = cov.recommend_items(
        ["__unknown__", "a"],
        n=2,
        history_times=[0.0, 100.0],
        history_events=["view", "buy"],
    )
    ids_clean, scores_clean = cov.recommend_items(
        ["a"],
        n=2,
        history_times=[100.0],
        history_events=["buy"],
    )
    assert list(ids_with_unk) == list(ids_clean)
    np.testing.assert_allclose(scores_with_unk, scores_clean, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="history_times"):
        cov.recommend_items(["a"], n=2, history_times=[1.0, 2.0])
    with pytest.raises(ValueError, match="history_events"):
        cov.recommend_items(["a"], n=2, history_events=["view", "buy"])

    # Corrupted CSR state must be rejected at deserialization.
    bad_json = '{"n_items":1,"indptr":[],"indices":[],"data":[]}'
    with pytest.raises(ValueError, match="invalid CoVisitationModel state"):
        _rust.CoVisitationModel.from_json_str(bad_json)  # type: ignore[attr-defined]


def test_zero_dep_onnx_export_without_onnxruntime(tmp_path: Path) -> None:
    inter = sp.csr_matrix(np.eye(4, dtype=np.float32))
    model = rusket.ALS(factors=4, iterations=3, seed=42).fit(inter)
    out = tmp_path / "als.onnx"
    model.export_onnx(out)
    assert out.is_file()
    assert out.stat().st_size > 100
