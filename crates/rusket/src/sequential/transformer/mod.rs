mod layers;
#[cfg(test)]
mod tests;

use ahash::AHashSet;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::{log_sigmoid, sigmoid, softmax_in_place};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd::{axpy, dot};

pub(crate) use layers::LN_EPS;
pub use layers::{
    Activation, AdamW, AdamWState, LayerNorm, LayerNormAdamState, LayerNormCache, LayerNormGrads, SparseEmbAdam,
};
use layers::{gemm_a_bt_add, gemm_at_b_add, gemm_replace, inverted_dropout};

const MAX_NEG_SAMPLE_ATTEMPTS: usize = 8;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransformerBlock {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub activation: Activation,
    pub causal: bool,
    pub dropout: f32,
    pub ln1: LayerNorm,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub ln2: LayerNorm,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TransformerBlockGrads {
    pub ln1: LayerNormGrads,
    pub d_wq: Vec<f32>,
    pub d_wk: Vec<f32>,
    pub d_wv: Vec<f32>,
    pub d_wo: Vec<f32>,
    pub ln2: LayerNormGrads,
    pub d_w1: Vec<f32>,
    pub d_b1: Vec<f32>,
    pub d_w2: Vec<f32>,
    pub d_b2: Vec<f32>,
}

impl TransformerBlockGrads {
    pub fn zero(&mut self) {
        self.ln1.d_gamma.fill(0.0);
        self.ln1.d_beta.fill(0.0);
        self.d_wq.fill(0.0);
        self.d_wk.fill(0.0);
        self.d_wv.fill(0.0);
        self.d_wo.fill(0.0);
        self.ln2.d_gamma.fill(0.0);
        self.ln2.d_beta.fill(0.0);
        self.d_w1.fill(0.0);
        self.d_b1.fill(0.0);
        self.d_w2.fill(0.0);
        self.d_b2.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct TransformerBlockAdamState {
    ln1: LayerNormAdamState,
    w_q: AdamWState,
    w_k: AdamWState,
    w_v: AdamWState,
    w_o: AdamWState,
    ln2: LayerNormAdamState,
    w1: AdamWState,
    b1: AdamWState,
    w2: AdamWState,
    b2: AdamWState,
}

#[derive(Debug, Clone)]
pub struct TransformerBlockCache {
    seq_len: usize,
    valid_mask: Option<Vec<bool>>,
    ln1_cache: LayerNormCache,
    n1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ctx: Vec<f32>,
    drop1_mask: Option<Vec<f32>>,
    ln2_cache: LayerNormCache,
    n2: Vec<f32>,
    z: Vec<f32>,
    h: Vec<f32>,
    drop2_mask: Option<Vec<f32>>,
}

impl TransformerBlock {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        activation: Activation,
        causal: bool,
        dropout: f32,
        seed: u64,
    ) -> Self {
        assert!(d_model > 0 && n_heads > 0 && d_model.is_multiple_of(n_heads));
        let attn_std = (2.0 / (d_model + d_model) as f32).sqrt();
        let ffn_std = (2.0 / (d_model + d_ff) as f32).sqrt();
        Self {
            d_model,
            n_heads,
            d_ff,
            activation,
            causal,
            dropout,
            ln1: LayerNorm::new(d_model),
            w_q: randn_vec(d_model * d_model, attn_std, seed.wrapping_add(1)),
            w_k: randn_vec(d_model * d_model, attn_std, seed.wrapping_add(2)),
            w_v: randn_vec(d_model * d_model, attn_std, seed.wrapping_add(3)),
            w_o: randn_vec(d_model * d_model, attn_std, seed.wrapping_add(4)),
            ln2: LayerNorm::new(d_model),
            w1: randn_vec(d_model * d_ff, ffn_std, seed.wrapping_add(5)),
            b1: vec![0.0; d_ff],
            w2: randn_vec(d_ff * d_model, ffn_std, seed.wrapping_add(6)),
            b2: vec![0.0; d_model],
        }
    }

    pub fn validate(&self, d_model: usize, n_heads: usize) -> std::result::Result<(), String> {
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(format!(
                "invalid TransformerBlock dims: d_model={d_model}, n_heads={n_heads}"
            ));
        }
        if self.d_model != d_model || self.n_heads != n_heads {
            return Err(format!(
                "TransformerBlock mismatch: got ({}, {}), expected ({d_model}, {n_heads})",
                self.d_model, self.n_heads
            ));
        }
        if self.d_ff == 0 {
            return Err("TransformerBlock d_ff must be > 0".into());
        }
        self.ln1.validate(d_model, "ln1")?;
        self.ln2.validate(d_model, "ln2")?;
        let d2 = d_model.checked_mul(d_model).ok_or("d_model^2 overflow")?;
        let dff = d_model.checked_mul(self.d_ff).ok_or("d_model*d_ff overflow")?;
        if self.w_q.len() != d2 || self.w_k.len() != d2 || self.w_v.len() != d2 || self.w_o.len() != d2 {
            return Err("TransformerBlock attention projection length mismatch".into());
        }
        if self.w1.len() != dff || self.b1.len() != self.d_ff || self.w2.len() != dff || self.b2.len() != d_model {
            return Err("TransformerBlock FFN weight/bias length mismatch".into());
        }
        Ok(())
    }

    pub fn zero_grads(&self) -> TransformerBlockGrads {
        let d = self.d_model;
        TransformerBlockGrads {
            ln1: self.ln1.zero_grads(),
            d_wq: vec![0.0; d * d],
            d_wk: vec![0.0; d * d],
            d_wv: vec![0.0; d * d],
            d_wo: vec![0.0; d * d],
            ln2: self.ln2.zero_grads(),
            d_w1: vec![0.0; d * self.d_ff],
            d_b1: vec![0.0; self.d_ff],
            d_w2: vec![0.0; self.d_ff * d],
            d_b2: vec![0.0; d],
        }
    }

    pub fn init_adam_state(&self) -> TransformerBlockAdamState {
        let d = self.d_model;
        TransformerBlockAdamState {
            ln1: self.ln1.init_adam_state(),
            w_q: AdamWState::zeros(d * d),
            w_k: AdamWState::zeros(d * d),
            w_v: AdamWState::zeros(d * d),
            w_o: AdamWState::zeros(d * d),
            ln2: self.ln2.init_adam_state(),
            w1: AdamWState::zeros(d * self.d_ff),
            b1: AdamWState::zeros(self.d_ff),
            w2: AdamWState::zeros(self.d_ff * d),
            b2: AdamWState::zeros(d),
        }
    }

    fn compute_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
        valid_mask: Option<&[bool]>,
        mut attn_out: Option<&mut [f32]>,
    ) -> Vec<f32> {
        let d = self.d_model;
        let head_dim = d / self.n_heads;
        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut row_scratch = if attn_out.is_none() {
            vec![0.0f32; seq_len]
        } else {
            Vec::new()
        };

        for head in 0..self.n_heads {
            let h_off = head * head_dim;
            let attn_base = head * seq_len * seq_len;
            for i in 0..seq_len {
                if valid_mask.is_some_and(|m| !m[i]) {
                    continue;
                }
                let limit = if self.causal { i + 1 } else { seq_len };
                let row: &mut [f32] = match attn_out.as_mut() {
                    Some(buf) => &mut buf[attn_base + i * seq_len..attn_base + (i + 1) * seq_len],
                    None => &mut row_scratch,
                };
                row[..limit].fill(f32::NEG_INFINITY);
                if limit < seq_len {
                    row[limit..].fill(0.0);
                }

                let qi = &q[i * d + h_off..i * d + h_off + head_dim];
                let mut has_key = false;
                for (j, slot) in row[..limit].iter_mut().enumerate() {
                    if valid_mask.is_some_and(|m| !m[j]) {
                        continue;
                    }
                    has_key = true;
                    let kj = &k[j * d + h_off..j * d + h_off + head_dim];
                    *slot = dot(qi, kj) * inv_sqrt_dk;
                }
                if !has_key {
                    row[..limit].fill(0.0);
                    continue;
                }
                softmax_in_place(&mut row[..limit]);

                let dst = &mut ctx[i * d + h_off..i * d + h_off + head_dim];
                for (j, &w) in row[..limit].iter().enumerate() {
                    if w != 0.0 {
                        let vj = &v[j * d + h_off..j * d + h_off + head_dim];
                        axpy(w, vj, dst);
                    }
                }
            }
        }
        ctx
    }

    pub fn forward_train(
        &self,
        x: &[f32],
        seq_len: usize,
        valid_mask: Option<&[bool]>,
        mut rng: Option<&mut XorShift64>,
    ) -> (Vec<f32>, TransformerBlockCache) {
        let d = self.d_model;
        let (n1, ln1_cache) = self.ln1.forward(x, seq_len);

        let mut q = vec![0.0; seq_len * d];
        let mut k = vec![0.0; seq_len * d];
        let mut v = vec![0.0; seq_len * d];
        gemm_replace(&n1, &self.w_q, &mut q, seq_len, d, d);
        gemm_replace(&n1, &self.w_k, &mut k, seq_len, d, d);
        gemm_replace(&n1, &self.w_v, &mut v, seq_len, d, d);

        let mut attn = vec![0.0; self.n_heads * seq_len * seq_len];
        let ctx = self.compute_attention(&q, &k, &v, seq_len, valid_mask, Some(&mut attn));

        let mut attn_proj = vec![0.0; seq_len * d];
        gemm_replace(&ctx, &self.w_o, &mut attn_proj, seq_len, d, d);
        let drop1_mask = inverted_dropout(&mut attn_proj, self.dropout, rng.as_deref_mut());
        let u: Vec<f32> = x.iter().zip(&attn_proj).map(|(&a, &b)| a + b).collect();

        let (n2, ln2_cache) = self.ln2.forward(&u, seq_len);
        let mut z = vec![0.0; seq_len * self.d_ff];
        gemm_replace(&n2, &self.w1, &mut z, seq_len, d, self.d_ff);
        let mut h = vec![0.0; seq_len * self.d_ff];
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                let pre = z[off + j] + self.b1[j];
                z[off + j] = pre;
                h[off + j] = self.activation.eval(pre);
            }
        }
        let mut ffn_proj = vec![0.0; seq_len * d];
        gemm_replace(&h, &self.w2, &mut ffn_proj, seq_len, self.d_ff, d);
        for i in 0..seq_len {
            let off = i * d;
            for j in 0..d {
                ffn_proj[off + j] += self.b2[j];
            }
        }
        let drop2_mask = inverted_dropout(&mut ffn_proj, self.dropout, rng);
        let out: Vec<f32> = u.iter().zip(&ffn_proj).map(|(&a, &b)| a + b).collect();

        let cache = TransformerBlockCache {
            seq_len,
            valid_mask: valid_mask.map(<[bool]>::to_vec),
            ln1_cache,
            n1,
            q,
            k,
            v,
            attn,
            ctx,
            drop1_mask,
            ln2_cache,
            n2,
            z,
            h,
            drop2_mask,
        };
        (out, cache)
    }

    pub fn forward_eval(&self, x: &[f32], seq_len: usize, valid_mask: Option<&[bool]>) -> Vec<f32> {
        let d = self.d_model;
        let mut n1 = x.to_vec();
        for i in 0..seq_len {
            self.ln1.forward_row_in_place(&mut n1[i * d..(i + 1) * d]);
        }

        let mut q = vec![0.0; seq_len * d];
        let mut k = vec![0.0; seq_len * d];
        let mut v = vec![0.0; seq_len * d];
        gemm_replace(&n1, &self.w_q, &mut q, seq_len, d, d);
        gemm_replace(&n1, &self.w_k, &mut k, seq_len, d, d);
        gemm_replace(&n1, &self.w_v, &mut v, seq_len, d, d);

        let ctx = self.compute_attention(&q, &k, &v, seq_len, valid_mask, None);

        let mut u = vec![0.0; seq_len * d];
        gemm_replace(&ctx, &self.w_o, &mut u, seq_len, d, d);
        axpy(1.0, x, &mut u);

        let mut n2 = u.clone();
        for i in 0..seq_len {
            self.ln2.forward_row_in_place(&mut n2[i * d..(i + 1) * d]);
        }
        let mut h = vec![0.0; seq_len * self.d_ff];
        gemm_replace(&n2, &self.w1, &mut h, seq_len, d, self.d_ff);
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                h[off + j] = self.activation.eval(h[off + j] + self.b1[j]);
            }
        }
        let mut ffn_proj = vec![0.0; seq_len * d];
        gemm_replace(&h, &self.w2, &mut ffn_proj, seq_len, self.d_ff, d);
        for i in 0..seq_len {
            let off = i * d;
            for j in 0..d {
                u[off + j] += ffn_proj[off + j] + self.b2[j];
            }
        }
        u
    }

    pub fn backward(
        &self,
        d_out: &[f32],
        cache: &TransformerBlockCache,
        grads: &mut TransformerBlockGrads,
    ) -> Vec<f32> {
        let seq_len = cache.seq_len;
        let d = self.d_model;
        let head_dim = d / self.n_heads;
        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();

        let mut d_ffn = d_out.to_vec();
        if let Some(mask) = &cache.drop2_mask {
            for (g, &m) in d_ffn.iter_mut().zip(mask) {
                *g *= m;
            }
        }
        for i in 0..seq_len {
            axpy(1.0, &d_ffn[i * d..(i + 1) * d], &mut grads.d_b2);
        }
        gemm_at_b_add(&cache.h, &d_ffn, &mut grads.d_w2, seq_len, self.d_ff, d);
        let mut d_h = vec![0.0; seq_len * self.d_ff];
        gemm_a_bt_add(&d_ffn, &self.w2, &mut d_h, seq_len, self.d_ff, d);

        let mut d_z = vec![0.0; seq_len * self.d_ff];
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                let dz = d_h[off + j] * self.activation.deriv(cache.z[off + j]);
                d_z[off + j] = dz;
                grads.d_b1[j] += dz;
            }
        }
        gemm_at_b_add(&cache.n2, &d_z, &mut grads.d_w1, seq_len, d, self.d_ff);
        let mut d_n2 = vec![0.0; seq_len * d];
        gemm_a_bt_add(&d_z, &self.w1, &mut d_n2, seq_len, d, self.d_ff);

        let mut d_u = self.ln2.backward(&d_n2, &cache.ln2_cache, seq_len, &mut grads.ln2);
        axpy(1.0, d_out, &mut d_u);

        let mut d_attn_proj = d_u.clone();
        if let Some(mask) = &cache.drop1_mask {
            for (g, &m) in d_attn_proj.iter_mut().zip(mask) {
                *g *= m;
            }
        }
        gemm_at_b_add(&cache.ctx, &d_attn_proj, &mut grads.d_wo, seq_len, d, d);
        let mut d_ctx = vec![0.0; seq_len * d];
        gemm_a_bt_add(&d_attn_proj, &self.w_o, &mut d_ctx, seq_len, d, d);

        let mut d_q = vec![0.0; seq_len * d];
        let mut d_k = vec![0.0; seq_len * d];
        let mut d_v = vec![0.0; seq_len * d];
        let mut d_row = vec![0.0; seq_len];
        let valid = cache.valid_mask.as_deref();

        for head in 0..self.n_heads {
            let h_off = head * head_dim;
            let attn_base = head * seq_len * seq_len;
            for i in 0..seq_len {
                if valid.is_some_and(|m| !m[i]) {
                    continue;
                }
                let limit = if self.causal { i + 1 } else { seq_len };
                let probs = &cache.attn[attn_base + i * seq_len..attn_base + (i + 1) * seq_len];
                let d_ctx_i = &d_ctx[i * d + h_off..i * d + h_off + head_dim];

                let mut weighted_sum = 0.0f32;
                for (j, (&p, dr)) in probs[..limit].iter().zip(&mut d_row[..limit]).enumerate() {
                    if p == 0.0 {
                        *dr = 0.0;
                        continue;
                    }
                    let vj = &cache.v[j * d + h_off..j * d + h_off + head_dim];
                    let dvj = &mut d_v[j * d + h_off..j * d + h_off + head_dim];
                    let da = dot(d_ctx_i, vj);
                    axpy(p, d_ctx_i, dvj);
                    *dr = da;
                    weighted_sum += p * da;
                }

                let qi = &cache.q[i * d + h_off..i * d + h_off + head_dim];
                let dqi = &mut d_q[i * d + h_off..i * d + h_off + head_dim];
                for (j, (&p, &dr)) in probs[..limit].iter().zip(&d_row[..limit]).enumerate() {
                    if p == 0.0 {
                        continue;
                    }
                    let ds = p * (dr - weighted_sum) * inv_sqrt_dk;
                    let kj = &cache.k[j * d + h_off..j * d + h_off + head_dim];
                    axpy(ds, kj, dqi);
                    axpy(ds, qi, &mut d_k[j * d + h_off..j * d + h_off + head_dim]);
                }
            }
        }

        gemm_at_b_add(&cache.n1, &d_q, &mut grads.d_wq, seq_len, d, d);
        gemm_at_b_add(&cache.n1, &d_k, &mut grads.d_wk, seq_len, d, d);
        gemm_at_b_add(&cache.n1, &d_v, &mut grads.d_wv, seq_len, d, d);

        let mut d_n1 = vec![0.0; seq_len * d];
        gemm_a_bt_add(&d_q, &self.w_q, &mut d_n1, seq_len, d, d);
        gemm_a_bt_add(&d_k, &self.w_k, &mut d_n1, seq_len, d, d);
        gemm_a_bt_add(&d_v, &self.w_v, &mut d_n1, seq_len, d, d);

        let mut d_x = self.ln1.backward(&d_n1, &cache.ln1_cache, seq_len, &mut grads.ln1);
        axpy(1.0, &d_u, &mut d_x);
        d_x
    }

    pub fn apply_adamw(
        &mut self,
        grads: &mut TransformerBlockGrads,
        state: &mut TransformerBlockAdamState,
        opt: &AdamW,
        lr: f32,
        step: u64,
    ) {
        self.ln1.apply_adamw(&mut grads.ln1, &mut state.ln1, opt, lr, step);
        self.ln2.apply_adamw(&mut grads.ln2, &mut state.ln2, opt, lr, step);
        for (p, g, st, decay) in [
            (&mut self.w_q, &grads.d_wq, &mut state.w_q, true),
            (&mut self.w_k, &grads.d_wk, &mut state.w_k, true),
            (&mut self.w_v, &grads.d_wv, &mut state.w_v, true),
            (&mut self.w_o, &grads.d_wo, &mut state.w_o, true),
            (&mut self.w1, &grads.d_w1, &mut state.w1, true),
            (&mut self.b1, &grads.d_b1, &mut state.b1, false),
            (&mut self.w2, &grads.d_w2, &mut state.w2, true),
            (&mut self.b2, &grads.d_b2, &mut state.b2, false),
        ] {
            opt.step_slice(p, g, &mut st.m, &mut st.v, lr, step, decay);
        }
        grads.zero();
    }
}

pub fn gbce_loss_and_grad(
    s_pos: f32,
    s_negs: &[f32],
    n_items: usize,
    gbce_t: f32,
    d_negs_out: &mut [f32],
) -> (f32, f32) {
    let k = s_negs.len();
    let alpha = (k as f32 / n_items.saturating_sub(1).max(1) as f32).min(1.0);
    let beta = (1.0 - gbce_t.clamp(0.0, 1.0) * (1.0 - alpha)).clamp(1e-6, 1.0);

    let pos_loss = -beta * log_sigmoid(s_pos);
    let d_pos = -beta * sigmoid(-s_pos);
    if k == 0 {
        return (pos_loss, d_pos);
    }

    let inv_k = 1.0 / k as f32;
    let mut neg_loss = 0.0f32;
    for (slot, &sn) in d_negs_out.iter_mut().zip(s_negs) {
        neg_loss -= log_sigmoid(-sn);
        *slot = inv_k * sigmoid(sn);
    }
    (pos_loss + inv_k * neg_loss, d_pos)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_seq_transformer_hparams(
    factors: usize,
    n_heads: usize,
    dropout: f32,
    learning_rate: f32,
    lambda: f32,
    weight_decay: f32,
    gbce_t: f32,
    sequences: &Sequences,
) -> Result<()> {
    if factors == 0 {
        return Err(Error::InvalidParameter("factors must be >= 1".into()));
    }
    if n_heads == 0 || !factors.is_multiple_of(n_heads) {
        return Err(Error::InvalidParameter(
            "n_heads must be >= 1 and divide factors evenly".into(),
        ));
    }
    if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
        return Err(Error::InvalidParameter(
            "dropout must be finite and in [0.0, 1.0)".into(),
        ));
    }
    if !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(Error::InvalidParameter("learning_rate must be finite and >= 0".into()));
    }
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(Error::InvalidParameter("lambda must be finite and >= 0".into()));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(Error::InvalidParameter("weight_decay must be finite and >= 0".into()));
    }
    if !gbce_t.is_finite() || !(0.0..=1.0).contains(&gbce_t) {
        return Err(Error::InvalidParameter(
            "gbce_t must be finite and in [0.0, 1.0]".into(),
        ));
    }
    let n_items = sequences.n_items();
    if let Some(&bad) = sequences.items().iter().find(|&&id| id < 0 || id as usize >= n_items) {
        return Err(Error::InvalidIndex(format!(
            "sequence item ID {bad} out of bounds for n_items={n_items}"
        )));
    }
    Ok(())
}

pub(super) struct GbceScratch {
    neg_ids: Vec<usize>,
    neg_logits: Vec<f32>,
    d_neg_logits: Vec<f32>,
}

impl GbceScratch {
    pub(super) fn new(n_neg_cap: usize) -> Self {
        Self {
            neg_ids: Vec::with_capacity(n_neg_cap),
            neg_logits: Vec::with_capacity(n_neg_cap),
            d_neg_logits: vec![0.0; n_neg_cap],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate_target(
        &mut self,
        target: usize,
        repr: &[f32],
        d_repr: &mut [f32],
        seen: &AHashSet<usize>,
        n_items: usize,
        n_neg_cap: usize,
        gbce_t: f32,
        grad_scale: f32,
        item_emb: &mut [f32],
        item_grads: &mut [f32],
        item_state: &mut SparseEmbAdam,
        rng: &mut XorShift64,
    ) -> Option<f32> {
        let d = repr.len();
        self.neg_ids.clear();
        self.neg_logits.clear();

        for _ in 0..n_neg_cap {
            for _ in 0..MAX_NEG_SAMPLE_ATTEMPTS {
                let cand = rng.next_usize(n_items);
                if cand != target && !seen.contains(&cand) && !self.neg_ids.contains(&cand) {
                    self.neg_ids.push(cand);
                    break;
                }
            }
        }
        if self.neg_ids.is_empty() {
            return None;
        }

        item_state.materialize_row(item_emb, target);
        let pos_off = target * d;
        let s_pos = dot(repr, &item_emb[pos_off..pos_off + d]);
        for &neg in &self.neg_ids {
            item_state.materialize_row(item_emb, neg);
            let neg_off = neg * d;
            self.neg_logits.push(dot(repr, &item_emb[neg_off..neg_off + d]));
        }

        let k = self.neg_logits.len();
        let (loss, d_pos_raw) =
            gbce_loss_and_grad(s_pos, &self.neg_logits, n_items, gbce_t, &mut self.d_neg_logits[..k]);

        let d_pos = d_pos_raw * grad_scale;
        item_state.mark_touched(target);
        axpy(d_pos, repr, &mut item_grads[pos_off..pos_off + d]);
        axpy(d_pos, &item_emb[pos_off..pos_off + d], d_repr);

        for (idx, &neg) in self.neg_ids.iter().enumerate() {
            let d_neg = self.d_neg_logits[idx] * grad_scale;
            let neg_off = neg * d;
            item_state.mark_touched(neg);
            axpy(d_neg, repr, &mut item_grads[neg_off..neg_off + d]);
            axpy(d_neg, &item_emb[neg_off..neg_off + d], d_repr);
        }
        Some(loss)
    }
}

pub(super) fn score_catalog_dot(item_emb: &[f32], n_items: usize, d: usize, query: &[f32]) -> Vec<f32> {
    (0..n_items)
        .map(|i| dot(&item_emb[i * d..(i + 1) * d], query))
        .collect()
}

pub(super) fn recommend_seq_batch<F>(
    sequences: &Sequences,
    model_n_items: usize,
    k: usize,
    exclude_seen: bool,
    score_user: F,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>>
where
    F: Fn(usize) -> Vec<f32> + Sync,
{
    if sequences.n_items() > model_n_items {
        return Err(Error::InvalidShape(format!(
            "sequences n_items ({}) exceeds model n_items ({model_n_items})",
            sequences.n_items()
        )));
    }
    let n_users = sequences.n_users();
    if k == 0 || model_n_items == 0 || n_users == 0 {
        return Ok(vec![(Vec::new(), Vec::new()); n_users]);
    }

    let eval_one = |u: usize| -> (Vec<i32>, Vec<f32>) {
        let scores = score_user(u);
        let mut excl_buf;
        let excl = if exclude_seen {
            excl_buf = sequences.user_items(u).to_vec();
            excl_buf.sort_unstable();
            excl_buf.dedup();
            Some(excl_buf.as_slice())
        } else {
            None
        };
        top_k_from_scores(&scores, k, excl)
    };

    #[cfg(feature = "parallel")]
    let out = (0..n_users).into_par_iter().map(eval_one).collect();
    #[cfg(not(feature = "parallel"))]
    let out = (0..n_users).map(eval_one).collect();
    Ok(out)
}
