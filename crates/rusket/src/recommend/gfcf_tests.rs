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
fn gfcf_recovers_clusters_and_excludes_seen() {
    let csr = clustered_csr();
    let model = Gfcf::new()
        .factors(2)
        .alpha(0.5)
        .n_iter(2)
        .seed(42)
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
fn gfcf_is_deterministic_and_validates_inputs() {
    let csr = clustered_csr();
    let b = Gfcf::new().factors(4).alpha(0.3).n_iter(2).seed(99);
    let m1 = b.fit(&csr.as_view()).unwrap();
    let m2 = b.fit(&csr.as_view()).unwrap();
    assert_eq!(m1.v_k, m2.v_k);

    assert!(Gfcf::new().factors(0).fit(&csr.as_view()).is_err());
    assert!(Gfcf::new().alpha(-0.1).fit(&csr.as_view()).is_err());
    assert!(Gfcf::new().alpha(1.1).fit(&csr.as_view()).is_err());
    assert!(m1.similar_items(99, 2).is_err());
    assert!(m1.recommend_items(&[0, 1], &[1.0], 2, None).is_err());
}

#[test]
fn gfcf_borrowed_slice_kernels_match_owned_model() {
    let csr = clustered_csr();
    let fit_v = csr.as_view();
    let model = Gfcf::new()
        .factors(2)
        .alpha(0.5)
        .n_iter(2)
        .seed(42)
        .fit(&fit_v)
        .unwrap();
    let (a_v, at_v) = (model.a_norm.as_view(), model.a_norm_t.as_view());
    let (u_ix, u_dt) = fit_v.row(0).unwrap();

    let expected = model.recommend_items(u_ix, u_dt, 5, Some(u_ix)).unwrap();
    let actual = gfcf_recommend_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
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
    let masked = gfcf_recommend_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
        u_ix,
        u_dt,
        5,
        Some(u_ix),
        Some(&mask),
    )
    .unwrap();
    assert!(!masked.0.contains(&3));

    let batch_exp = model.recommend_batch(&fit_v, &[0, 4], 4, true).unwrap();
    let batch_act = gfcf_recommend_batch_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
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
    let sim_act = gfcf_similar_items_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
        0,
        4,
        None,
    )
    .unwrap();
    assert_eq!(sim_act, sim_exp);
    let sim_batch = gfcf_similar_items_batch_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
        &[0, 4],
        3,
        Some(&mask),
    )
    .unwrap();
    assert!(!sim_batch[0].0.contains(&3));

    let (full_ids, full_scores) = model.recommend_items(u_ix, u_dt, model.n_items, None).unwrap();
    let cands = [3, 0, 7, 3, 2];
    let cand_scores = gfcf_score_candidates_from_slices(
        &model.user_norm,
        &model.item_norm,
        &model.v_k,
        a_v.indptr(),
        a_v.indices(),
        a_v.data(),
        at_v.indptr(),
        at_v.indices(),
        at_v.data(),
        model.alpha,
        model.n_users,
        model.n_items,
        model.n_factors,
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

    // Verify alpha=1.0 works cleanly even though v_k may be non-empty when n_factors=0.
    let m_lin = Gfcf::new().factors(2).alpha(1.0).fit(&fit_v).unwrap();
    let (al_v, alt_v) = (m_lin.a_norm.as_view(), m_lin.a_norm_t.as_view());
    assert_eq!(
        gfcf_recommend_from_slices(
            &m_lin.user_norm,
            &m_lin.item_norm,
            &m_lin.v_k,
            al_v.indptr(),
            al_v.indices(),
            al_v.data(),
            alt_v.indptr(),
            alt_v.indices(),
            alt_v.data(),
            m_lin.alpha,
            m_lin.n_users,
            m_lin.n_items,
            m_lin.n_factors,
            u_ix,
            u_dt,
            4,
            Some(u_ix),
            None,
        )
        .unwrap(),
        m_lin.recommend_items(u_ix, u_dt, 4, Some(u_ix)).unwrap()
    );
}

#[test]
fn gfcf_borrowed_slice_validation_and_zero_len() {
    let csr = clustered_csr();
    let model = Gfcf::new().factors(2).alpha(0.5).fit(&csr.as_view()).unwrap();
    let (a_v, at_v) = (model.a_norm.as_view(), model.a_norm_t.as_view());
    let bad_mask = [true; 2];

    assert!(
        gfcf_recommend_from_slices(
            &model.user_norm,
            &model.item_norm,
            &model.v_k,
            a_v.indptr(),
            a_v.indices(),
            a_v.data(),
            at_v.indptr(),
            at_v.indices(),
            at_v.data(),
            model.alpha,
            model.n_users,
            model.n_items,
            model.n_factors,
            &[],
            &[],
            3,
            None,
            Some(&bad_mask),
        )
        .is_err()
    );
    assert!(
        gfcf_score_candidates_from_slices(
            &model.user_norm,
            &model.item_norm,
            &model.v_k,
            a_v.indptr(),
            a_v.indices(),
            a_v.data(),
            at_v.indptr(),
            at_v.indices(),
            at_v.data(),
            model.alpha,
            model.n_users,
            model.n_items,
            model.n_factors,
            &[99],
            &[1.0],
            &[1],
        )
        .is_err()
    );
    assert!(
        gfcf_score_candidates_from_slices(
            &model.user_norm,
            &model.item_norm,
            &model.v_k,
            a_v.indptr(),
            a_v.indices(),
            a_v.data(),
            at_v.indptr(),
            at_v.indices(),
            at_v.data(),
            model.alpha,
            model.n_users,
            model.n_items,
            model.n_factors,
            &[0],
            &[1.0],
            &[99],
        )
        .is_err()
    );
    assert!(
        gfcf_score_candidates_from_slices(
            &model.user_norm,
            &model.item_norm,
            &model.v_k,
            a_v.indptr(),
            a_v.indices(),
            a_v.data(),
            at_v.indptr(),
            at_v.indices(),
            at_v.data(),
            model.alpha,
            model.n_users,
            model.n_items,
            model.n_factors,
            &[0],
            &[1.0],
            &[],
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        gfcf_recommend_from_slices(
            &[],
            &[],
            &[],
            &[0],
            &[],
            &[],
            &[0],
            &[],
            &[],
            0.5,
            0,
            0,
            0,
            &[],
            &[],
            5,
            None,
            Some(&[]),
        )
        .unwrap()
        .0
        .is_empty()
    );
}
