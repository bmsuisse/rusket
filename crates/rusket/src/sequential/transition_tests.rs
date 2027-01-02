use super::*;

#[test]
fn distance_decayed_transitions_and_tie_breaking() {
    let seqs = vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 3, 2], vec![0, 1, 4]];
    let model = NextItemTransition::new()
        .with_window(4)
        .with_distance_decay(1.0)
        .fit(&seqs, 5, None, None, None, None, None, None, None)
        .unwrap();

    let recs = model.recommend(&[0, 1], 0, 0, &[], &[], 3, false, None);
    assert_eq!(recs[0].0, 2);
    // Active filter removes item 2.
    let active: AHashSet<usize> = [0, 1, 3, 4].into_iter().collect();
    let filtered = model.recommend(&[0, 1], 0, 0, &[], &[], 2, true, Some(&active));
    assert!(filtered.iter().all(|&(id, _)| id == 3 || id == 4));
}

#[test]
fn first_item_anchor_and_min_item_groups() {
    let seqs = vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 5], vec![3, 1, 4], vec![3, 1, 4]];
    let groups = vec![0, 1, 2, 3, 4];
    let model = NextItemTransition::new()
        .with_first_item_weight(2.0)
        .with_min_item_groups(2)
        .fit(&seqs, 6, None, None, Some(&groups), None, None, None, None)
        .unwrap();

    // Item 5 appears in only 1 group and must be filtered out.
    assert!(!model.eligible_items().contains(&5));
    assert_eq!(model.recommend(&[0, 1], 0, 0, &[], &[], 1, false, None)[0].0, 2);
    assert_eq!(model.recommend(&[3, 1], 0, 0, &[], &[], 1, false, None)[0].0, 4);
}

#[test]
fn cold_start_recency_backoff_and_rrf_boost() {
    let seqs = vec![vec![0], vec![1], vec![1], vec![2]];
    let timestamps = vec![0.0, 100.0, 100.0, 100.0];
    let tier_specific = vec![
        Some("u1|north".to_string()),
        Some("u1|north".to_string()),
        Some("u1|north".to_string()),
        None,
    ];
    let tier_fallback = vec![
        Some("north".to_string()),
        Some("north".to_string()),
        Some("north".to_string()),
        Some("north".to_string()),
    ];
    let boost = vec![Some("projA".to_string()), None, None, Some("projA".to_string())];
    let model = NextItemTransition::new()
        .with_recency_half_life(10.0)
        .fit(
            &seqs,
            3,
            None,
            None,
            None,
            Some(&timestamps),
            Some(&[(2, tier_specific), (1, tier_fallback)]),
            Some(&[(5.0, 1, boost)]),
            None,
        )
        .unwrap();

    // With matching specific tier and no boost, item 1 leads over stale item 0.
    let r1 = model.recommend(&[], 0, 0, &[Some("u1|north"), Some("north")], &[], 3, false, None);
    assert_eq!(r1[0].0, 1);

    // With strong project boost pointing to projA ({0, 2}), item 2 rises above unboosted item 1.
    let r2 = model.recommend(
        &[],
        0,
        0,
        &[Some("u1|north"), Some("north")],
        &[Some("projA")],
        3,
        false,
        None,
    );
    assert!(r2[0].0 == 0 || r2[0].0 == 2);
}

#[test]
fn predict_end_probability_ranks_terminal_items_higher() {
    let seqs = vec![vec![0, 1, 2]; 20];
    let model = NextItemTransition::new()
        .fit(&seqs, 3, None, None, None, None, None, None, None)
        .unwrap();
    let p_mid = model.predict_end_probability(&[0], 0);
    let p_end = model.predict_end_probability(&[0, 1, 2], 0);
    assert!(p_end > p_mid, "expected p_end={p_end} > p_mid={p_mid}");
    assert!((0.0..=1.0).contains(&p_end));
}

fn purchase_lift_fixture(weight: f32) -> NextItemTransitionModel {
    // User 1 counts: 0->2, 1->1, 2->2, 3->4 (total 9); starts: 0->2, 3->2, 2->1 (total 5).
    // Transitions from 0 (window=1): 1->0.5, 2->0.5 (item 3 is unreached).
    // Item 4 belongs only to user 2 and has no outgoing transitions.
    let seqs = vec![vec![0, 1], vec![0, 2], vec![3, 3], vec![3, 3], vec![2], vec![4]];
    let users = vec![1, 1, 1, 1, 1, 2];
    NextItemTransition::new()
        .with_window(1)
        .with_user_weight(10.0)
        .with_user_purchase_weight(weight)
        .with_context_weight(0.0)
        .with_start_weight(0.0)
        .with_popularity_weight(0.0)
        .fit(&seqs, 5, Some(&users), None, None, None, None, None, None)
        .unwrap()
}

#[test]
fn user_purchase_lift_scores_and_skips_prior_without_injecting() {
    let model = purchase_lift_fixture(0.5);
    let recs = model.recommend(&[0], 1, 0, &[], &[], 4, true, None);
    assert_eq!(recs.iter().map(|&(i, _)| i).take(2).collect::<Vec<_>>(), vec![2, 1]);
    assert!((recs[0].1 - (0.5 + 0.5 * 2.0 / 9.0)).abs() < 1e-6);
    assert!((recs[1].1 - (0.5 + 0.5 * 1.0 / 9.0)).abs() < 1e-6);
    // Unreached item 3 gets only 0.0 prior backfill, not purchase lift or user_prior_dist.
    let s3 = recs.iter().find(|&&(i, _)| i == 3).map(|&(_, s)| s).unwrap();
    assert!(s3.abs() < 1e-6, "expected item 3 score 0.0, got {s3}");
    // Empty transition candidate set falls back to user_prior_dist.
    let fallback = model.recommend(&[4], 1, 0, &[], &[], 4, true, None);
    assert_eq!(fallback[0], (0, 4.0));
    assert_eq!(fallback[1], (3, 4.0));
    assert!((fallback[2].1 - 2.0).abs() < 1e-6 && fallback[2].0 == 2);

    // Zero weight skips user_purchase_dist and matches original user_prior_dist behavior.
    let base = purchase_lift_fixture(0.0);
    assert!(base.user_purchase_dist.is_empty());
    let base_recs = base.recommend(&[0], 1, 0, &[], &[], 3, true, None);
    assert_eq!(base_recs[0], (3, 4.0));
    assert!((base_recs[1].1 - 2.5).abs() < 1e-6 && base_recs[1].0 == 2);
    assert!((base_recs[2].1 - 0.5).abs() < 1e-6 && base_recs[2].0 == 1);
}

#[test]
fn user_purchase_weight_cold_start_and_validation() {
    let base = purchase_lift_fixture(0.0);
    let lifted = purchase_lift_fixture(5.0);
    assert_eq!(
        base.recommend(&[], 1, 0, &[], &[], 4, false, None),
        lifted.recommend(&[], 1, 0, &[], &[], 4, false, None)
    );
    let seqs = vec![vec![0, 1], vec![0, 2]];
    let users = vec![1, 1];
    let tier = vec![Some("u1".to_string()), Some("u1".to_string())];
    let m0 = NextItemTransition::new()
        .fit(
            &seqs,
            3,
            Some(&users),
            None,
            None,
            None,
            Some(&[(1, tier.clone())]),
            None,
            None,
        )
        .unwrap();
    let m1 = NextItemTransition::new()
        .with_user_purchase_weight(5.0)
        .fit(&seqs, 3, Some(&users), None, None, None, Some(&[(1, tier)]), None, None)
        .unwrap();
    assert_eq!(
        m0.recommend(&[], 1, 0, &[Some("u1")], &[], 3, false, None),
        m1.recommend(&[], 1, 0, &[Some("u1")], &[], 3, false, None)
    );
    for bad in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = NextItemTransition::new()
            .with_user_purchase_weight(bad)
            .fit(&seqs, 3, None, None, None, None, None, None, None)
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter(_)),
            "unexpected err for {bad}: {err:?}"
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn user_purchase_serde_roundtrip_legacy_and_validation() {
    let model = purchase_lift_fixture(0.5);
    let mut json = serde_json::to_value(&model).unwrap();
    let rt: NextItemTransitionModel = serde_json::from_value(json.clone()).unwrap();
    rt.validate().unwrap();
    assert_eq!(
        model.recommend(&[0], 1, 0, &[], &[], 4, true, None),
        rt.recommend(&[0], 1, 0, &[], &[], 4, true, None)
    );

    let obj = json.as_object_mut().unwrap();
    obj.remove("user_purchase_weight");
    obj.remove("user_purchase_dist");
    let legacy: NextItemTransitionModel = serde_json::from_value(json).unwrap();
    legacy.validate().unwrap();
    assert_eq!(legacy.user_purchase_weight, 0.0);
    assert!(legacy.user_purchase_dist.is_empty());
    assert_eq!(legacy.recommend(&[0], 1, 0, &[], &[], 1, true, None)[0], (3, 4.0));

    let mut bad_w = model.clone();
    bad_w.user_purchase_weight = f32::NAN;
    assert!(bad_w.validate().is_err());
    bad_w.user_purchase_weight = -0.1;
    assert!(bad_w.validate().is_err());
    for bad_entry in [(5, 0.5), (0, -0.1), (0, f32::INFINITY)] {
        let mut bad = model.clone();
        bad.user_purchase_dist.insert(1, vec![bad_entry]);
        assert!(bad.validate().is_err(), "expected error for {bad_entry:?}");
    }
}

#[test]
fn first_links_validation_checks_pos_against_anchor_positions_and_item_bounds() {
    let seqs = vec![vec![0, 1, 2], vec![0, 1, 2]];
    let base = NextItemTransition::new()
        .with_first_item_weight(1.0)
        .with_anchor_positions(5) // > n_items (3)
        .fit(&seqs, 3, None, None, None, None, None, None, None)
        .unwrap();

    // Valid pos <= anchor_positions even when pos > n_items (4 > 3, 4 <= 5).
    let mut valid = base.clone();
    valid.first_links.insert((4, 0), vec![(1, 1.0)]);
    assert!(valid.validate().is_ok());

    // Invalid pos == 0.
    let mut bad_zero = base.clone();
    bad_zero.first_links.insert((0, 0), vec![(1, 1.0)]);
    assert!(bad_zero.validate().is_err());

    // Invalid pos > anchor_positions.
    let mut bad_pos = base.clone();
    bad_pos.first_links.insert((6, 0), vec![(1, 1.0)]);
    assert!(bad_pos.validate().is_err());

    // Invalid first >= n_items.
    let mut bad_item = base;
    bad_item.first_links.insert((1, 3), vec![(1, 1.0)]);
    assert!(bad_item.validate().is_err());
}
