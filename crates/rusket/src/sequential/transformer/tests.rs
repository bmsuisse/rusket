use super::*;

fn rand_vec(len: usize, seed: u64) -> Vec<f32> {
    randn_vec(len, 0.5, seed)
}

#[test]
fn finite_diff_gradient_check() {
    let eps = 1e-3_f32;
    let max_abs_tol = 1e-3_f32;
    let max_rel_tol = 5e-3_f32;

    let check = |name: &str, ana: f32, num: f32| {
        let diff = (ana - num).abs();
        let scale = ana.abs().max(num.abs()).max(1.0);
        assert!(
            diff <= max_abs_tol || diff / scale <= max_rel_tol,
            "{name}: analytical={ana:.6}, numerical={num:.6}, diff={diff:.6}"
        );
    };

    // 1. LayerNorm gradient check
    {
        let seq_len = 3;
        let d = 4;
        let ln = LayerNorm {
            gamma: vec![1.1, 0.8, 1.3, 0.9],
            beta: vec![0.1, -0.2, 0.05, 0.3],
        };
        let x = rand_vec(seq_len * d, 101);
        let w_loss = rand_vec(seq_len * d, 102);

        let (_, cache) = ln.forward(&x, seq_len);
        let mut grads = ln.zero_grads();
        let d_x = ln.backward(&w_loss, &cache, seq_len, &mut grads);

        let loss_fn = |ln_in: &LayerNorm, x_in: &[f32]| -> f32 {
            let (y, _) = ln_in.forward(x_in, seq_len);
            y.iter().zip(&w_loss).map(|(a, b)| a * b).sum()
        };

        for i in 0..x.len() {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let num = (loss_fn(&ln, &xp) - loss_fn(&ln, &xm)) / (2.0 * eps);
            check(&format!("LN.x[{i}]"), d_x[i], num);
        }
        for i in 0..ln.gamma.len() {
            let mut lp = ln.clone();
            lp.gamma[i] += eps;
            let mut lm = ln.clone();
            lm.gamma[i] -= eps;
            check(
                &format!("LN.gamma[{i}]"),
                grads.d_gamma[i],
                (loss_fn(&lp, &x) - loss_fn(&lm, &x)) / (2.0 * eps),
            );
            let mut lp = ln.clone();
            lp.beta[i] += eps;
            let mut lm = ln.clone();
            lm.beta[i] -= eps;
            check(
                &format!("LN.beta[{i}]"),
                grads.d_beta[i],
                (loss_fn(&lp, &x) - loss_fn(&lm, &x)) / (2.0 * eps),
            );
        }
    }

    // 2. Full TransformerBlock check for all 4 combinations:
    //    (causal vs bidirectional) x (ReLU vs GELU)
    for &causal in &[true, false] {
        for &act in &[Activation::Relu, Activation::Gelu] {
            let seq_len = 4;
            let d_model = 4;
            let n_heads = 2;
            let d_ff = 6;
            let block = TransformerBlock::new(d_model, n_heads, d_ff, act, causal, 0.0, 777);
            let x = rand_vec(seq_len * d_model, 201);
            let w_loss = rand_vec(seq_len * d_model, 202);
            let valid = if causal {
                None
            } else {
                Some(vec![true, true, true, false])
            };

            let (_, cache) = block.forward_train(&x, seq_len, valid.as_deref(), None);
            let mut grads = block.zero_grads();
            let d_x = block.backward(&w_loss, &cache, &mut grads);

            let tag = format!("Block(causal={causal}, act={act:?})");
            let loss_fn = |b: &TransformerBlock, x_in: &[f32]| -> f32 {
                let y = b.forward_eval(x_in, seq_len, valid.as_deref());
                y.iter().zip(&w_loss).map(|(a, b)| a * b).sum()
            };

            for i in 0..x.len() {
                let mut xp = x.clone();
                xp[i] += eps;
                let mut xm = x.clone();
                xm[i] -= eps;
                let num = (loss_fn(&block, &xp) - loss_fn(&block, &xm)) / (2.0 * eps);
                check(&format!("{tag}.x[{i}]"), d_x[i], num);
            }

            let check_idx = [0usize, 3, 7, 11];
            macro_rules! check_param {
                ($field:ident, $gfield:ident) => {
                    for &idx in &check_idx {
                        if idx >= block.$field.len() {
                            continue;
                        }
                        let mut bp = block.clone();
                        bp.$field[idx] += eps;
                        let mut bm = block.clone();
                        bm.$field[idx] -= eps;
                        let num = (loss_fn(&bp, &x) - loss_fn(&bm, &x)) / (2.0 * eps);
                        check(
                            &format!("{tag}.{}[{idx}]", stringify!($field)),
                            grads.$gfield[idx],
                            num,
                        );
                    }
                };
            }
            check_param!(w_q, d_wq);
            check_param!(w_k, d_wk);
            check_param!(w_v, d_wv);
            check_param!(w_o, d_wo);
            check_param!(w1, d_w1);
            check_param!(b1, d_b1);
            check_param!(w2, d_w2);
            check_param!(b2, d_b2);
        }
    }
}

#[test]
fn adamw_updates_decrease_quadratic_loss() {
    let opt = AdamW::new(0.01);
    let mut p = vec![3.0_f32, -2.0_f32];
    let mut s = AdamWState::zeros(2);
    let init_loss: f32 = p.iter().map(|x| x * x).sum();
    for step in 1..=50 {
        let g: Vec<f32> = p.iter().map(|x| 2.0 * x).collect();
        opt.step_slice(&mut p, &g, &mut s.m, &mut s.v, 0.1, step, true);
    }
    let final_loss: f32 = p.iter().map(|x| x * x).sum();
    assert!(
        final_loss < init_loss * 0.01,
        "loss did not shrink: {final_loss} vs {init_loss}"
    );
}

#[test]
fn forward_eval_matches_forward_train_without_dropout() {
    let seq_len = 5;
    let d = 8;
    let x = randn_vec(seq_len * d, 0.4, 7);
    for causal in [false, true] {
        for act in [Activation::Relu, Activation::Gelu] {
            for valid in [None, Some(vec![true, true, false, true, true])] {
                let block = TransformerBlock::new(d, 2, 16, act, causal, 0.25, 19);
                let (train_out, _) = block.forward_train(&x, seq_len, valid.as_deref(), None);
                let eval_out = block.forward_eval(&x, seq_len, valid.as_deref());
                for (i, (a, b)) in train_out.iter().zip(&eval_out).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "causal={causal} act={act:?} valid={valid:?} idx={i}: train={a} eval={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn sparse_emb_adam_flushes_untouched_rows() {
    let opt = AdamW::new(0.5);
    let mut emb = vec![1.0_f32, 2.0, 3.0, 4.0];
    let mut grads = vec![0.0_f32; 4];
    let mut state = SparseEmbAdam::new(2, 2);
    grads[0] = 0.25;
    state.mark_touched(0);
    state.step_touched(&mut emb, &mut grads, &opt, 0.1);
    assert_eq!(grads, vec![0.0; 4]);
    assert_eq!(&emb[2..4], &[3.0, 4.0]);
    state.flush_decay(&mut emb);
    assert!((emb[2] - 3.0 * 0.95).abs() < 1e-6);
    assert!((emb[3] - 4.0 * 0.95).abs() < 1e-6);
}
