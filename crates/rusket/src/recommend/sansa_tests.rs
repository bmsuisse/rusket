use super::*;

fn clustered_csr() -> CsrMatrix {
    let rows = [
        0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, // cluster A
        4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, // cluster B
    ];
    let cols = [
        0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3, // cluster A
        4, 5, 6, 4, 5, 7, 4, 6, 7, 5, 6, 7, // cluster B
    ];
    let vals = [1.0f32; 24];
    CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
}

#[test]
fn sansa_recovers_clusters_and_excludes_seen() {
    let csr = clustered_csr();
    let model = Sansa::new()
        .l2(1.0)
        .density(1.0)
        .target_nnz_per_row(8)
        .refinement_steps(4)
        .fit(&csr.as_view())
        .unwrap();

    let (excl, data) = csr.as_view().row(0).unwrap();
    let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
    assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
    assert!(scores[0] > 0.0);
    for &id in &ids {
        assert!(excl.binary_search(&id).is_err());
    }

    let (sim_ids, _) = model.similar_items(0, 3).unwrap();
    assert_eq!(sim_ids.len(), 3);
    assert!(sim_ids.iter().all(|&id| (1..=3).contains(&id)));
}

#[test]
fn sansa_is_deterministic_and_validates_inputs() {
    let csr = clustered_csr();
    let b = Sansa::new()
        .l2(5.0)
        .density(0.8)
        .target_nnz_per_row(6)
        .refinement_steps(2);
    let m1 = b.fit(&csr.as_view()).unwrap();
    let m2 = b.fit(&csr.as_view()).unwrap();
    assert_eq!(m1.diag_inv, m2.diag_inv);
    assert_eq!(m1.w2.indices(), m2.w2.indices());
    assert_eq!(m1.w2.data(), m2.w2.data());

    assert!(Sansa::new().l2(0.0).fit(&csr.as_view()).is_err());
    assert!(Sansa::new().density(0.0).fit(&csr.as_view()).is_err());
    assert!(Sansa::new().density(1.5).fit(&csr.as_view()).is_err());
    assert!(Sansa::new().target_nnz_per_row(0).fit(&csr.as_view()).is_err());
    assert!(m1.similar_items(99, 2).is_err());
}

#[test]
fn sansa_borrowed_slice_kernels_match_owned_model() {
    let csr = clustered_csr();
    let model = Sansa::new()
        .l2(1.0)
        .density(1.0)
        .target_nnz_per_row(8)
        .refinement_steps(4)
        .fit(&csr.as_view())
        .unwrap();
    let (w1, w2, fit_v) = (model.w1.as_view(), model.w2.as_view(), csr.as_view());
    let (u_ix, u_dt) = fit_v.row(0).unwrap();

    let expected = model.recommend_items(u_ix, u_dt, 5, Some(u_ix)).unwrap();
    let actual = sansa_recommend_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        u_ix,
        u_dt,
        5,
        Some(u_ix),
        None,
    )
    .unwrap();
    assert_eq!(actual, expected);

    let mut mask = vec![true; model.n_items];
    mask[3] = false;
    let masked = sansa_recommend_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        u_ix,
        u_dt,
        5,
        Some(u_ix),
        Some(&mask),
    )
    .unwrap();
    assert!(!masked.0.contains(&3));

    let batch_exp = model.recommend_batch(&fit_v, &[0, 4], 4, true).unwrap();
    let batch_act = sansa_recommend_batch_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        fit_v.indptr(),
        fit_v.indices(),
        fit_v.data(),
        &[0, 4],
        4,
        true,
        None,
    )
    .unwrap();
    assert_eq!(batch_act, batch_exp);

    let sim_exp = model.similar_items(0, 4).unwrap();
    let sim_act = sansa_similar_items_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        0,
        4,
        None,
    )
    .unwrap();
    assert_eq!(sim_act, sim_exp);
    let sim_batch = sansa_similar_items_batch_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        &[0, 4],
        3,
        Some(&mask),
    )
    .unwrap();
    assert!(!sim_batch[0].0.contains(&3));

    let (full_ids, full_scores) = model.recommend_items(u_ix, u_dt, model.n_items, None).unwrap();
    let cands = [3, 0, 7, 3, 2];
    let cand_scores = sansa_score_candidates_from_slices(
        w1.indptr(),
        w1.indices(),
        w1.data(),
        w2.indptr(),
        w2.indices(),
        w2.data(),
        &model.diag_inv,
        model.n_items,
        u_ix,
        u_dt,
        &cands,
    )
    .unwrap();
    assert_eq!(cand_scores.len(), cands.len());
    assert_eq!(cand_scores[0], cand_scores[3]);
    for (&cid, &sc) in cands.iter().zip(cand_scores.iter()) {
        let pos = full_ids.iter().position(|&id| id == cid).unwrap();
        assert_eq!(sc, full_scores[pos]);
    }
}

#[test]
fn sansa_borrowed_slice_validation_and_zero_len() {
    let csr = clustered_csr();
    let model = Sansa::new().l2(5.0).fit(&csr.as_view()).unwrap();
    let (w1, w2) = (model.w1.as_view(), model.w2.as_view());
    let bad_mask = [true; 2];

    assert!(
        sansa_recommend_from_slices(
            &w1.indptr()[..2],
            w1.indices(),
            w1.data(),
            w2.indptr(),
            w2.indices(),
            w2.data(),
            &model.diag_inv,
            model.n_items,
            &[],
            &[],
            3,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        sansa_recommend_from_slices(
            w1.indptr(),
            w1.indices(),
            w1.data(),
            w2.indptr(),
            w2.indices(),
            w2.data(),
            &model.diag_inv,
            model.n_items,
            &[],
            &[],
            3,
            None,
            Some(&bad_mask),
        )
        .is_err()
    );
    assert!(
        sansa_score_candidates_from_slices(
            w1.indptr(),
            w1.indices(),
            w1.data(),
            w2.indptr(),
            w2.indices(),
            w2.data(),
            &model.diag_inv,
            model.n_items,
            &[99],
            &[1.0],
            &[1],
        )
        .is_err()
    );
    assert!(
        sansa_score_candidates_from_slices(
            w1.indptr(),
            w1.indices(),
            w1.data(),
            w2.indptr(),
            w2.indices(),
            w2.data(),
            &model.diag_inv,
            model.n_items,
            &[0],
            &[1.0],
            &[99],
        )
        .is_err()
    );
    assert!(
        sansa_score_candidates_from_slices(
            w1.indptr(),
            w1.indices(),
            w1.data(),
            w2.indptr(),
            w2.indices(),
            w2.data(),
            &model.diag_inv,
            model.n_items,
            &[0],
            &[1.0],
            &[],
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        sansa_recommend_from_slices(&[0], &[], &[], &[0], &[], &[], &[], 0, &[], &[], 5, None, Some(&[]),)
            .unwrap()
            .0
            .is_empty()
    );
}
