use super::*;

#[test]
fn time_decay_and_max_gap_filtering() {
    let model = CoVisitation::new()
        .max_time_gap(5_000.0)
        .time_decay(TimeDecay::Inverse)
        .time_decay_tau(100.0)
        .alpha(0.0)
        .beta(0.0)
        .fit(&[vec![0, 1, 2]], Some(&[vec![0.0, 100.0, 10_000.0]]), None, 3)
        .unwrap();
    let (ids, scores) = model.similar_items(0, 5).unwrap();
    assert_eq!(ids, vec![1]);
    assert!((scores[0] - 0.5).abs() < 1e-6);

    let model2 = CoVisitation::new()
        .max_time_gap(0.0)
        .time_decay(TimeDecay::Exponential)
        .time_decay_tau(500.0)
        .alpha(0.0)
        .beta(0.0)
        .fit(&[vec![0, 1, 2]], Some(&[vec![0.0, 100.0, 1_000.0]]), None, 3)
        .unwrap();
    let (ids2, scores2) = model2.similar_items(0, 2).unwrap();
    assert_eq!(ids2, vec![1, 2]);
    assert!(scores2[0] > scores2[1]);
}

#[test]
fn event_type_weighting_boosts_click_to_buy() {
    let model = CoVisitation::new()
        .alpha(0.0)
        .beta(0.0)
        .event_weights(vec![(0, 0, 1.0), (0, 1, 5.0)])
        .fit(&[vec![0, 1, 2]], None, Some(&[vec![0_u8, 0_u8, 1_u8]]), 3)
        .unwrap();
    let (ids, scores) = model.similar_items(0, 2).unwrap();
    assert_eq!(ids, vec![2, 1]);
    assert!((scores[0] / scores[1] - 5.0).abs() < 1e-5);
}

#[test]
fn popularity_debiasing_and_exclude_seen() {
    let sessions = vec![vec![0, 1], vec![0, 2], vec![3, 1], vec![4, 1], vec![5, 1]];
    let raw = CoVisitation::new()
        .alpha(0.0)
        .beta(0.0)
        .fit(&sessions, None, None, 6)
        .unwrap();
    let debiased = CoVisitation::new()
        .alpha(0.5)
        .beta(1.0)
        .fit(&sessions, None, None, 6)
        .unwrap();

    let (raw_ids, raw_scores) = raw.similar_items(0, 2).unwrap();
    assert_eq!(raw_ids, vec![1, 2]);
    assert!((raw_scores[0] - raw_scores[1]).abs() < 1e-6);

    let (deb_ids, deb_scores) = debiased.similar_items(0, 2).unwrap();
    assert_eq!(deb_ids, vec![2, 1]);
    assert!(deb_scores[0] > deb_scores[1]);

    let (rec_excl, _) = debiased.recommend_items(&[0, 2], None, None, 5, true);
    assert!(!rec_excl.contains(&0) && !rec_excl.contains(&2) && rec_excl.contains(&1));
    let (rec_incl, _) = debiased.recommend_items(&[0, 2], None, None, 5, false);
    assert!(rec_incl.contains(&2));
}

#[test]
fn similar_items_batch_and_serde_round_trip() {
    let sessions = vec![vec![0, 1, 2], vec![1, 2, 3]];
    let model = CoVisitation::new()
        .symmetric(true)
        .event_weights(vec![(0, 1, 2.0)])
        .fit(&sessions, None, None, 4)
        .unwrap();
    assert_eq!(model.n_items(), 4);
    assert!(model.nnz() > 0);
    let (indptr, indices, data) = model.csr();
    let rebuilt = CoVisitationModel::from_csr(indptr.to_vec(), indices.to_vec(), data.to_vec(), 4).unwrap();
    assert_eq!(rebuilt.nnz(), model.nnz());

    let batch = model.recommend_batch(&[vec![0], vec![3]], 2, true);
    assert_eq!(batch.len(), 2);
    assert!(!batch[0].0.is_empty() && !batch[1].0.is_empty());
    assert!(model.similar_items(99, 2).is_err());

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&model).unwrap();
        let decoded: CoVisitationModel = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.n_items(), model.n_items());
        assert_eq!(decoded.csr(), model.csr());
    }
}

#[test]
fn blend_prior_preserves_metadata_and_row_ordering() {
    use crate::recommend::graph_prior::RowNorm;

    let model = CoVisitation::new()
        .time_decay(TimeDecay::Exponential)
        .time_decay_tau(120.0)
        .recency_half_life(600.0)
        .event_weights(vec![(0, 1, 3.0), (1, 1, 5.0)])
        .alpha(0.0)
        .beta(0.0)
        .fit(&[vec![0, 1]], Some(&[vec![0.0, 10.0]]), Some(&[vec![0, 1]]), 3)
        .unwrap();
    let prior = SparsePrior::from_edges(3, &[0], &[2], &[1.0], None, None, true, RowNorm::L1).unwrap();
    let blended = model.blend_prior(&prior, 0.5, None, true).unwrap();

    assert_eq!(blended.time_decay(), TimeDecay::Exponential);
    assert_eq!(blended.time_decay_tau(), 120.0);
    assert_eq!(blended.recency_half_life, 600.0);
    assert_eq!(blended.event_weights, vec![(0, 1, 3.0), (1, 1, 5.0)]);

    let (ids, scores) = blended.similar_items(0, 2).unwrap();
    assert_eq!(ids.len(), 2);
    assert!(scores[0] >= scores[1]);
    assert!(ids.contains(&1) && ids.contains(&2));
}

#[test]
fn masked_similar_batch_recommend_and_score_candidates() {
    let model = CoVisitation::new()
        .time_decay(TimeDecay::Inverse)
        .time_decay_tau(100.0)
        .recency_half_life(100.0)
        .event_weights(vec![(0, 0, 1.0), (1, 0, 3.0)])
        .alpha(0.0)
        .beta(0.0)
        .fit(
            &[vec![0, 1, 2], vec![0, 3]],
            Some(&[vec![0.0, 10.0, 20.0], vec![0.0, 5.0]]),
            Some(&[vec![0, 0, 0], vec![0, 0]]),
            4,
        )
        .unwrap();

    let mask = [true, false, true, true];
    let (sim_ids, _) = model.similar_items_masked(0, 2, Some(&mask)).unwrap();
    assert!(!sim_ids.contains(&1));
    assert_eq!(sim_ids.len(), 2);

    let batch = model.similar_items_batch(&[0, 1], 2, Some(&mask)).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].0, sim_ids);
    assert!(model.similar_items_masked(0, 1, Some(&[true])).is_err());

    let (rec_ids, rec_scores) = model.recommend_items_masked(&[0], Some(&[100.0]), Some(&[1]), 3, true, Some(&mask));
    assert!(!rec_ids.contains(&1));
    let cand_scores = model
        .score_candidates(&[0], Some(&[100.0]), Some(&[1]), &[rec_ids[0], 0, rec_ids[0]])
        .unwrap();
    assert_eq!(cand_scores.len(), 3);
    assert!((cand_scores[0] - rec_scores[0]).abs() < 1e-6);
    assert_eq!(cand_scores[1], 0.0);
    assert_eq!(cand_scores[0], cand_scores[2]);
    assert!(model.score_candidates(&[0], None, None, &[-1]).is_err());
    assert!(model.score_candidates(&[0], None, None, &[99]).is_err());
}
