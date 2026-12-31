//! Unit tests for pure-Rust `GRU4Rec` (typed events, EOS head, multi-context, INT8, serde).

use ahash::AHashSet;

use crate::math::activations::{sigmoid, softmax_in_place};
use crate::math::simd::{axpy, dot};

use super::optim::GruGrads;
use super::{BOS_TOKEN, Gru4Rec, Gru4RecModel, SPECIAL_TOKENS};

fn single_example_loss_ext(
    m: &Gru4RecModel,
    tokens: &[usize],
    user_id: usize,
    ctx_ids: &[usize],
    target: Option<usize>,
    y_end: Option<f32>,
) -> f32 {
    let cache = m.forward_cache(tokens, user_id, ctx_ids);
    let d = m.factors;
    let h_last = &cache.h_states[tokens.len() * d..(tokens.len() + 1) * d];
    let mut loss = 0.0f32;
    if let Some(tgt) = target {
        let mut logits: Vec<f32> = (0..m.n_items)
            .map(|it| {
                dot(
                    h_last,
                    &m.item_emb[(it + SPECIAL_TOKENS) * d..(it + SPECIAL_TOKENS + 1) * d],
                )
            })
            .collect();
        softmax_in_place(&mut logits);
        loss += -(logits[tgt].max(1e-12)).ln();
    }
    if let Some(ye) = y_end {
        let p = sigmoid(dot(&m.w_eos, h_last) + m.b_eos);
        loss += -(ye * p.max(1e-12).ln() + (1.0 - ye) * (1.0 - p).max(1e-12).ln());
    }
    loss
}

#[test]
fn finite_difference_gradient_check_extended() {
    let d = 4;
    let n_items = 5;
    let n_aux = 2;
    let mut m = Gru4RecModel::init_random(n_items, n_aux, 2, 2, &[2, 3], d, 8, true, 7).unwrap();
    let aux0_tok = SPECIAL_TOKENS + n_items;
    let tokens = [BOS_TOKEN, aux0_tok, SPECIAL_TOKENS, SPECIAL_TOKENS + 2];
    let user_id = 1;
    let ctx_ids = [1usize, 1, 2];

    for (target, y_end) in [(Some(3usize), 0.0f32), (None, 1.0f32)] {
        let cache = m.forward_cache(&tokens, user_id, &ctx_ids);
        let h_last = &cache.h_states[tokens.len() * d..(tokens.len() + 1) * d];
        let mut grads = GruGrads::new(&m);
        let mut d_h = vec![0.0f32; d];

        if let Some(tgt) = target {
            let mut logits: Vec<f32> = (0..n_items)
                .map(|it| {
                    dot(
                        h_last,
                        &m.item_emb[(it + SPECIAL_TOKENS) * d..(it + SPECIAL_TOKENS + 1) * d],
                    )
                })
                .collect();
            softmax_in_place(&mut logits);
            logits[tgt] -= 1.0;
            for (it, &p) in logits.iter().enumerate() {
                let tok = it + SPECIAL_TOKENS;
                axpy(p, &m.item_emb[tok * d..(tok + 1) * d], &mut d_h);
                axpy(p, h_last, &mut grads.item_emb[tok * d..(tok + 1) * d]);
            }
        }
        let p_end = sigmoid(dot(&m.w_eos, h_last) + m.b_eos);
        let dz = p_end - y_end;
        grads.b_eos += dz;
        axpy(dz, h_last, &mut grads.w_eos);
        axpy(dz, &m.w_eos, &mut d_h);

        let mut ti = AHashSet::new();
        let mut tu = AHashSet::new();
        let mut tc = AHashSet::new();
        let mut te = vec![AHashSet::new(), AHashSet::new()];
        let mut d_h_prev = vec![0.0f32; d];
        let mut d_x = vec![0.0f32; d];
        m.backward_cache_with_scratch(
            &tokens,
            user_id,
            &ctx_ids,
            &cache,
            &mut d_h,
            &mut d_h_prev,
            &mut d_x,
            &mut grads,
            &mut ti,
            &mut tu,
            &mut tc,
            &mut te,
        );

        let eps = 1e-3f32;
        let mut check_param = |name: &str, analytic: &[f32], get_mut: fn(&mut Gru4RecModel) -> &mut [f32]| {
            for (i, &ag) in analytic.iter().enumerate() {
                let orig = get_mut(&mut m)[i];
                get_mut(&mut m)[i] = orig + eps;
                let lp = single_example_loss_ext(&m, &tokens, user_id, &ctx_ids, target, Some(y_end));
                get_mut(&mut m)[i] = orig - eps;
                let lm = single_example_loss_ext(&m, &tokens, user_id, &ctx_ids, target, Some(y_end));
                get_mut(&mut m)[i] = orig;
                let numeric = (lp - lm) / (2.0 * eps);
                let diff = (ag - numeric).abs();
                assert!(
                    diff < 3e-3,
                    "grad mismatch in {name}[{i}] (target={target:?}, y_end={y_end}): analytic={ag}, numeric={numeric}, diff={diff}",
                );
            }
        };

        let g = grads;
        check_param("w_ir", &g.w_ir, |x| &mut x.w_ir);
        check_param("w_iz", &g.w_iz, |x| &mut x.w_iz);
        check_param("w_in", &g.w_in, |x| &mut x.w_in);
        check_param("w_hr", &g.w_hr, |x| &mut x.w_hr);
        check_param("w_hz", &g.w_hz, |x| &mut x.w_hz);
        check_param("w_hn", &g.w_hn, |x| &mut x.w_hn);
        check_param("b_ir", &g.b_ir, |x| &mut x.b_ir);
        check_param("b_iz", &g.b_iz, |x| &mut x.b_iz);
        check_param("b_in", &g.b_in, |x| &mut x.b_in);
        check_param("b_hr", &g.b_hr, |x| &mut x.b_hr);
        check_param("b_hz", &g.b_hz, |x| &mut x.b_hz);
        check_param("b_hn", &g.b_hn, |x| &mut x.b_hn);
        check_param("item_emb_and_aux", &g.item_emb[d..], |x| {
            let f = x.factors;
            &mut x.item_emb[f..]
        });
        check_param("user_emb", &g.user_emb[d..], |x| {
            let f = x.factors;
            &mut x.user_emb[f..]
        });
        check_param("context_emb", &g.context_emb, |x| &mut x.context_emb);
        check_param("extra_ctx_0", &g.extra_context_embs[0][d..], |x| {
            let f = x.factors;
            &mut x.extra_context_embs[0][f..]
        });
        check_param("extra_ctx_1", &g.extra_context_embs[1][d..], |x| {
            let f = x.factors;
            &mut x.extra_context_embs[1][f..]
        });
        check_param("w_eos", &g.w_eos, |x| &mut x.w_eos);
        check_param("b_eos", &[g.b_eos], |x| std::slice::from_mut(&mut x.b_eos));
    }
}

#[test]
fn converges_on_position_zero_and_next_item() {
    let mut seqs = Vec::new();
    let mut users = Vec::new();
    for _ in 0..8 {
        seqs.push(vec![0, 1, 2]);
        users.push(1usize);
        seqs.push(vec![3, 4, 5]);
        users.push(2usize);
    }
    let model = Gru4Rec::new(16)
        .with_epochs(40)
        .with_batch_size(8)
        .with_learning_rate(0.02)
        .with_unknown_dropout(0.0)
        .with_context_dropout(0.0)
        .with_seed(11)
        .fit(&seqs, 6, Some(&users), 2, None, 0, None)
        .unwrap();

    assert_eq!(model.recommend(&[], 1, 0, 1, false, None)[0].0, 0);
    assert_eq!(model.recommend(&[], 2, 0, 1, false, None)[0].0, 3);
    assert_eq!(model.recommend(&[0], 1, 0, 1, false, None)[0].0, 1);

    let active: AHashSet<usize> = [0, 2, 3, 4, 5].into_iter().collect();
    let filtered = model.recommend(&[0], 1, 0, 2, false, Some(&active));
    assert!(filtered.iter().all(|&(id, _)| active.contains(&id)));
}

#[test]
fn aux_tokens_condition_predictions_and_never_leak() {
    let n_items = 4;
    let n_aux = 2;
    let aux0 = n_items;
    let aux1 = n_items + 1;
    let seqs: Vec<Vec<usize>> = (0..10).flat_map(|_| [vec![aux0, 0, 1], vec![aux1, 2, 3]]).collect();

    let init = Gru4RecModel::init_random(n_items, n_aux, 0, 0, &[], 12, 8, true, 13).unwrap();
    let model = Gru4Rec::new(12)
        .with_max_seq(8)
        .with_epochs(40)
        .with_batch_size(8)
        .with_learning_rate(0.02)
        .with_unknown_dropout(0.0)
        .with_context_dropout(0.0)
        .with_seed(13)
        .fit_extended(
            &seqs,
            n_items,
            n_aux,
            None,
            0,
            None,
            &[0],
            None,
            &crate::progress::NoopProgress,
        )
        .unwrap();

    let aux_start = (SPECIAL_TOKENS + n_items) * 12;
    assert_ne!(&model.item_emb[aux_start..], &init.item_emb[aux_start..]);

    let r0 = model.recommend(&[aux0], 0, 0, n_items, false, None);
    let r1 = model.recommend(&[aux1], 0, 0, n_items, false, None);
    assert_eq!(r0[0].0, 0);
    assert_eq!(r1[0].0, 2);
    assert_eq!(model.score_prefix(&[aux0], 0, 0).len(), n_items);
    assert!(r0.iter().all(|&(id, _)| id < n_items));
    assert!(r1.iter().all(|&(id, _)| id < n_items));
}

#[test]
fn eos_stop_probability_calibrated() {
    let mut seqs = Vec::new();
    for _ in 0..16 {
        seqs.push(vec![0, 1]);
        seqs.push(vec![2]);
        seqs.push(vec![2, 3]);
    }
    let model = Gru4Rec::new(16)
        .with_max_seq(8)
        .with_epochs(60)
        .with_batch_size(12)
        .with_learning_rate(0.02)
        .with_unknown_dropout(0.0)
        .with_context_dropout(0.0)
        .with_predict_end(true)
        .with_seed(19)
        .fit(&seqs, 4, None, 0, None, 0, None)
        .unwrap();

    let p_empty = model.predict_end_probability(&[], 0, &[0]);
    let p_0 = model.predict_end_probability(&[0], 0, &[0]);
    let p_01 = model.predict_end_probability(&[0, 1], 0, &[0]);
    let p_2 = model.predict_end_probability(&[2], 0, &[0]);
    assert!(p_empty < 0.2, "p_empty={p_empty}");
    assert!(p_0 < p_01, "p_0={p_0}, p_01={p_01}");
    assert!(p_01 > 0.8, "p_01={p_01}");
    assert!(p_2 > 0.25 && p_2 < 0.75, "p_2={p_2}");
    assert_eq!(model.score_prefix(&[0, 1], 0, 0).len(), 4);
}

#[test]
fn multi_slot_contexts_converge_and_warm_start() {
    let n_items = 4;
    let n_aux = 1;
    let slot_sizes = [2usize, 2, 2];
    let mut seqs = Vec::new();
    let mut ctxs = Vec::new();
    for _ in 0..10 {
        seqs.push(vec![n_items, 0]);
        ctxs.push(vec![1, 1, 1]);
        seqs.push(vec![n_items, 1]);
        ctxs.push(vec![1, 2, 1]);
        seqs.push(vec![n_items, 2]);
        ctxs.push(vec![2, 1, 2]);
        seqs.push(vec![n_items, 3]);
        ctxs.push(vec![2, 2, 2]);
    }
    let prev = Gru4Rec::new(12)
        .with_epochs(50)
        .with_batch_size(8)
        .with_learning_rate(0.02)
        .with_unknown_dropout(0.0)
        .with_context_dropout(0.0)
        .with_seed(23)
        .fit_extended(
            &seqs,
            n_items,
            n_aux,
            None,
            0,
            Some(&ctxs),
            &slot_sizes,
            None,
            &crate::progress::NoopProgress,
        )
        .unwrap();

    for (ctx, expected) in [([1, 1, 1], 0), ([1, 2, 1], 1), ([2, 1, 2], 2), ([2, 2, 2], 3)] {
        let recs = prev.recommend_multi(&[n_items], 0, &ctx, 1, false, None);
        assert_eq!(recs[0].0, expected);
    }

    // Reorder slots: new slot 0 <- prev slot 2, new slot 1 <- prev slot 0.
    let mut next = Gru4RecModel::init_random(5, 2, 0, 2, &[3, 2], 12, 8, true, 99).unwrap();
    let slot_matches = vec![(0, 2, vec![(1, 2), (2, 1)]), (1, 0, vec![(3, 1)])];
    next.warm_start_from_full(&prev, &[(4, 0)], &[(1, 0)], &[], &slot_matches)
        .unwrap();
    let d = 12;
    assert_eq!(&next.context_emb[d..2 * d], &prev.extra_context_embs[1][2 * d..3 * d]);
    assert_eq!(&next.extra_context_embs[0][3 * d..4 * d], &prev.context_emb[d..2 * d]);
    assert_eq!(
        &next.item_emb[(SPECIAL_TOKENS + 5 + 1) * d..(SPECIAL_TOKENS + 5 + 2) * d],
        &prev.item_emb[(SPECIAL_TOKENS + n_items) * d..(SPECIAL_TOKENS + n_items + 1) * d]
    );
    assert_eq!(next.w_eos, prev.w_eos);
    assert_eq!(next.b_eos, prev.b_eos);
}

#[test]
fn int8_quantization_preserves_topk_and_eos() {
    let seqs: Vec<Vec<usize>> = (0..12).flat_map(|_| [vec![0, 1, 2], vec![3, 4, 5]]).collect();
    let fp32 = Gru4Rec::new(16)
        .with_epochs(40)
        .with_batch_size(8)
        .with_learning_rate(0.02)
        .with_unknown_dropout(0.0)
        .with_context_dropout(0.0)
        .with_seed(31)
        .fit(&seqs, 6, None, 0, None, 0, None)
        .unwrap();
    let q = fp32.with_quantized_int8();
    assert!(q.is_quantized_int8());

    for prefix in [&[][..], &[0], &[0, 1], &[3], &[3, 4]] {
        let fp_recs = fp32.recommend_multi(prefix, 0, &[0], 3, false, None);
        let q_recs = q.recommend_multi(prefix, 0, &[0], 3, false, None);
        assert_eq!(fp_recs[0].0, q_recs[0].0, "top-1 mismatch for prefix {prefix:?}");
        let fp_set: AHashSet<usize> = fp_recs.iter().map(|&(i, _)| i).collect();
        let q_set: AHashSet<usize> = q_recs.iter().map(|&(i, _)| i).collect();
        assert!(fp_set.intersection(&q_set).count() >= 2);
        let p_fp = fp32.predict_end_probability(prefix, 0, &[0]);
        let p_q = q.predict_end_probability(prefix, 0, &[0]);
        assert!(
            (p_fp - p_q).abs() < 0.05,
            "EOS mismatch for {prefix:?}: {p_fp} vs {p_q}"
        );
    }
}

#[test]
fn warm_start_transfers_matched_embeddings() {
    let seqs = vec![vec![0, 1, 2], vec![0, 1, 2]];
    let prev = Gru4Rec::new(8)
        .with_epochs(5)
        .with_seed(5)
        .fit(&seqs, 3, None, 0, None, 0, None)
        .unwrap();

    let mut next = Gru4RecModel::init_random(5, 0, 1, 0, &[], 8, 32, true, 99).unwrap();
    next.warm_start_from(&prev, &[(2, 0), (4, 1)], &[], &[]).unwrap();
    let d = 8;
    assert_eq!(
        &next.item_emb[(2 + SPECIAL_TOKENS) * d..(3 + SPECIAL_TOKENS) * d],
        &prev.item_emb[SPECIAL_TOKENS * d..(1 + SPECIAL_TOKENS) * d]
    );
    assert_eq!(
        &next.item_emb[(4 + SPECIAL_TOKENS) * d..(5 + SPECIAL_TOKENS) * d],
        &prev.item_emb[(1 + SPECIAL_TOKENS) * d..(2 + SPECIAL_TOKENS) * d]
    );
    assert_eq!(next.w_ir, prev.w_ir);
}

#[cfg(feature = "serde")]
#[test]
fn serde_backward_compat_v050_json() {
    let seqs = vec![vec![0, 1, 2], vec![2, 1, 0]];
    let model = Gru4Rec::new(8)
        .with_epochs(4)
        .with_predict_end(false)
        .with_seed(3)
        .fit(&seqs, 3, None, 0, None, 0, None)
        .unwrap();
    let mut val = serde_json::to_value(&model).unwrap();
    let obj = val.as_object_mut().unwrap();
    for key in [
        "n_aux_tokens",
        "extra_n_contexts",
        "extra_context_embs",
        "predict_end",
        "w_eos",
        "b_eos",
        "int8_weights",
    ] {
        obj.remove(key);
    }
    let loaded: Gru4RecModel = serde_json::from_value(val).unwrap();
    assert!(loaded.validate().is_ok());
    assert!(!loaded.has_eos_head());
    assert_eq!(
        model.recommend(&[0, 1], 0, 0, 3, false, None),
        loaded.recommend(&[0, 1], 0, 0, 3, false, None)
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_matches_predictions_and_int8() {
    let seqs = vec![vec![0, 1, 2], vec![2, 1, 0]];
    let mut model = Gru4Rec::new(8)
        .with_epochs(4)
        .with_seed(3)
        .fit(&seqs, 3, None, 0, None, 0, None)
        .unwrap();
    model.quantize_int8();
    let json = serde_json::to_string(&model).unwrap();
    let loaded: Gru4RecModel = serde_json::from_str(&json).unwrap();
    assert!(loaded.validate().is_ok());
    assert!(loaded.is_quantized_int8());
    assert_eq!(
        model.recommend(&[0, 1], 0, 0, 3, false, None),
        loaded.recommend(&[0, 1], 0, 0, 3, false, None)
    );
    assert_eq!(
        model.predict_end_probability(&[0, 1], 0, &[0]),
        loaded.predict_end_probability(&[0, 1], 0, &[0])
    );
}
