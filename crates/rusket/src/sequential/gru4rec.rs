//! Pure-Rust weight-tied GRU4Rec next-item predictor with BOS/UNK tokens and AdamW.
//!
//! Models sequential item prediction (including position-0 cold start from an empty
//! prefix via a learned `BOS` token) using a single-layer GRU whose hidden state is
//! initialized from optional user and context embeddings:
//!
//! ```text
//! h_0 = user_emb[user] + context_emb[context]
//! ```
//!
//! Training uses exact analytical Backpropagation Through Time (BPTT), full or
//! negative-sampled softmax cross-entropy loss, L2 gradient clipping, sparse
//! per-row `AdamW` updates for embeddings, dense `AdamW` for GRU weights/biases,
//! input `UNK` dropout, and user/context dropout. Warm-starting transfers GRU
//! parameters and matched embedding rows into refreshed vocabularies.
//!
//! Zero `unsafe` code; deterministic seeded training; optional Rayon parallelism.

use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::{sigmoid, softmax_in_place};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::cmp_score_desc;
use crate::math::simd::dot;
use crate::progress::ProgressObserver;

/// Padding token index (embedding row kept identically zero).
pub const PAD_TOKEN: usize = 0;
/// Beginning-of-sequence token index (enables position-0 prediction from empty prefixes).
pub const BOS_TOKEN: usize = 1;
/// Unknown / out-of-vocabulary token index.
pub const UNK_TOKEN: usize = 2;
/// Number of reserved special token rows preceding 0-based item embeddings.
pub const SPECIAL_TOKENS: usize = 3;

/// Configuration and trainer for [`Gru4RecModel`].
#[derive(Debug, Clone)]
pub struct Gru4Rec {
    /// Latent embedding and GRU hidden dimension `d`.
    pub factors: usize,
    /// Maximum history prefix length (older items are dropped).
    pub max_seq: usize,
    /// Number of training epochs.
    pub epochs: usize,
    /// Mini-batch size (number of prefix examples per optimizer step).
    pub batch_size: usize,
    /// AdamW learning rate.
    pub learning_rate: f32,
    /// Decoupled AdamW weight decay coefficient.
    pub weight_decay: f32,
    /// Number of negative samples when sampled softmax is active.
    pub n_negatives: usize,
    /// Switch from full softmax to sampled softmax when `n_items > threshold`.
    pub sampled_softmax_threshold: usize,
    /// Probability of masking an input item token to [`UNK_TOKEN`] during training.
    pub unknown_dropout: f32,
    /// Probability of dropping user/context conditioning to index `0` during training.
    pub context_dropout: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for Gru4Rec {
    fn default() -> Self {
        Self {
            factors: 64,
            max_seq: 32,
            epochs: 10,
            batch_size: 64,
            learning_rate: 0.003,
            weight_decay: 1e-4,
            n_negatives: 256,
            sampled_softmax_threshold: 1024,
            unknown_dropout: 0.05,
            context_dropout: 0.15,
            max_grad_norm: 5.0,
            seed: 42,
        }
    }
}

impl Gru4Rec {
    /// Create a new [`Gru4Rec`] trainer with the given embedding dimension.
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    /// Set the maximum input prefix length.
    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(1);
        self
    }

    /// Set the number of training epochs.
    pub fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Set the mini-batch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Set the AdamW learning rate.
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the decoupled AdamW weight decay coefficient.
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set the number of random negatives used for sampled softmax.
    pub fn with_n_negatives(mut self, n_negatives: usize) -> Self {
        self.n_negatives = n_negatives;
        self
    }

    /// Set the catalog size threshold above which sampled softmax is used.
    pub fn with_sampled_softmax_threshold(mut self, threshold: usize) -> Self {
        self.sampled_softmax_threshold = threshold;
        self
    }

    /// Set the probability of masking non-special input tokens to [`UNK_TOKEN`].
    pub fn with_unknown_dropout(mut self, dropout: f32) -> Self {
        self.unknown_dropout = dropout;
        self
    }

    /// Set the probability of dropping user/context conditioning during training.
    pub fn with_context_dropout(mut self, dropout: f32) -> Self {
        self.context_dropout = dropout;
        self
    }

    /// Set the global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub fn with_max_grad_norm(mut self, max_grad_norm: f32) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, n_items: usize) -> Result<()> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if n_items == 0 {
            return Err(Error::InvalidParameter("n_items must be > 0".into()));
        }
        if self.max_seq == 0 {
            return Err(Error::InvalidParameter("max_seq must be > 0".into()));
        }
        if self.batch_size == 0 {
            return Err(Error::InvalidParameter("batch_size must be > 0".into()));
        }
        if self.learning_rate <= 0.0 || !self.learning_rate.is_finite() {
            return Err(Error::InvalidParameter(
                "learning_rate must be positive and finite".into(),
            ));
        }
        if self.weight_decay < 0.0 || !self.weight_decay.is_finite() {
            return Err(Error::InvalidParameter(
                "weight_decay must be non-negative and finite".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.unknown_dropout) {
            return Err(Error::InvalidParameter("unknown_dropout must be in [0, 1)".into()));
        }
        if !(0.0..1.0).contains(&self.context_dropout) {
            return Err(Error::InvalidParameter("context_dropout must be in [0, 1)".into()));
        }
        Ok(())
    }

    /// Convenience wrapper that fits directly on validated [`Sequences`].
    pub fn fit_sequences(&self, sequences: &Sequences) -> Result<Gru4RecModel> {
        let mut nested = Vec::with_capacity(sequences.n_users());
        for u in 0..sequences.n_users() {
            nested.push(sequences.user_items(u).iter().map(|&i| i as usize).collect());
        }
        self.fit(&nested, sequences.n_items(), None, 0, None, 0, None)
    }

    /// Fit a [`Gru4RecModel`] on 0-based item sequences with optional user/context IDs and warm start.
    ///
    /// - `users`: optional per-sequence user IDs (1-based; `0` means unknown/missing).
    /// - `contexts`: optional per-sequence context IDs (0-based; mapped to `context + 1`, `0` means missing).
    /// - `warm_start`: optional `(prev_model, item_matches, user_matches, context_matches)` where
    ///   each match pair is `(new_idx, old_idx)` in the same index space as `item_emb` (0-based item IDs),
    ///   `user_emb` (1-based user IDs), and `context_emb` (0-based context IDs).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn fit(
        &self,
        sequences: &[Vec<usize>],
        n_items: usize,
        users: Option<&[usize]>,
        n_users: usize,
        contexts: Option<&[usize]>,
        n_contexts: usize,
        warm_start: Option<(&Gru4RecModel, &[(usize, usize)], &[(usize, usize)], &[(usize, usize)])>,
    ) -> Result<Gru4RecModel> {
        self.fit_with_observer(
            sequences,
            n_items,
            users,
            n_users,
            contexts,
            n_contexts,
            warm_start,
            &crate::progress::NoopProgress,
        )
    }

    /// Fit a [`Gru4RecModel`] while reporting epoch completion through a [`ProgressObserver`].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn fit_with_observer(
        &self,
        sequences: &[Vec<usize>],
        n_items: usize,
        users: Option<&[usize]>,
        n_users: usize,
        contexts: Option<&[usize]>,
        n_contexts: usize,
        warm_start: Option<(&Gru4RecModel, &[(usize, usize)], &[(usize, usize)], &[(usize, usize)])>,
        observer: &dyn ProgressObserver,
    ) -> Result<Gru4RecModel> {
        self.validate(n_items)?;
        if let Some(u) = users
            && u.len() != sequences.len()
        {
            return Err(Error::InvalidShape("users length must match sequences length".into()));
        }
        if let Some(c) = contexts
            && c.len() != sequences.len()
        {
            return Err(Error::InvalidShape(
                "contexts length must match sequences length".into(),
            ));
        }

        let mut model = Gru4RecModel::init_random(n_items, n_users, n_contexts, self.factors, self.max_seq, self.seed);
        if let Some((prev, item_matches, user_matches, context_matches)) = warm_start {
            model.warm_start_from(prev, item_matches, user_matches, context_matches)?;
        }

        // Collect all valid (seq_idx, target_pos) training examples including position 0.
        let mut examples: Vec<(usize, usize)> = Vec::new();
        for (s_idx, seq) in sequences.iter().enumerate() {
            for (pos, &target) in seq.iter().enumerate() {
                if target < n_items {
                    examples.push((s_idx, pos));
                }
            }
        }
        if examples.is_empty() || self.epochs == 0 {
            return Ok(model);
        }

        let mut opt = GruOptState::new(&model);
        let mut grads = GruGrads::new(&model);
        let mut rng = XorShift64::new(self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let use_sampled = self.n_negatives > 0 && n_items > self.sampled_softmax_threshold;
        let d = self.factors;

        let mut prev_items: Vec<usize> = Vec::new();
        let mut prev_users: Vec<usize> = Vec::new();
        let mut prev_contexts: Vec<usize> = Vec::new();

        for epoch in 0..self.epochs {
            rng.shuffle(&mut examples);
            let mut epoch_loss = 0.0f64;

            for chunk in examples.chunks(self.batch_size) {
                grads.clear_touched(d, &prev_items, &prev_users, &prev_contexts);
                prev_items.clear();
                prev_users.clear();
                prev_contexts.clear();
                let mut touched_items: AHashSet<usize> = AHashSet::new();
                let mut all_items_touched = false;
                let mut touched_users: AHashSet<usize> = AHashSet::new();
                let mut touched_contexts: AHashSet<usize> = AHashSet::new();
                let mut batch_loss = 0.0f64;

                // Optional shared negative set per batch for fast sampled softmax.
                let batch_candidates: Option<Vec<usize>> = if use_sampled {
                    let mut set: AHashSet<usize> = AHashSet::with_capacity(chunk.len() + self.n_negatives);
                    for &(s_idx, pos) in chunk {
                        set.insert(sequences[s_idx][pos]);
                    }
                    let target_cands = (chunk.len() + self.n_negatives).min(n_items);
                    let mut tries = 0usize;
                    while set.len() < target_cands && tries < self.n_negatives * 4 {
                        set.insert(rng.next_usize(n_items));
                        tries += 1;
                    }
                    let mut cands: Vec<usize> = set.into_iter().collect();
                    cands.sort_unstable();
                    Some(cands)
                } else {
                    None
                };

                for &(s_idx, pos) in chunk {
                    let seq = &sequences[s_idx];
                    let target_item = seq[pos];
                    let start = pos.saturating_sub(self.max_seq);

                    // Build [BOS, item_{start}, ..., item_{pos-1}] with UNK dropout.
                    let mut tokens: Vec<usize> = Vec::with_capacity(pos - start + 1);
                    tokens.push(BOS_TOKEN);
                    for &it in &seq[start..pos] {
                        let tok =
                            if it >= n_items || (self.unknown_dropout > 0.0 && rng.next_f32() < self.unknown_dropout) {
                                UNK_TOKEN
                            } else {
                                it + SPECIAL_TOKENS
                            };
                        tokens.push(tok);
                    }

                    let raw_user = users.and_then(|u| u.get(s_idx).copied()).unwrap_or(0);
                    let user_id = if raw_user > 0
                        && raw_user <= n_users
                        && !(self.context_dropout > 0.0 && rng.next_f32() < self.context_dropout)
                    {
                        raw_user
                    } else {
                        0
                    };
                    let raw_ctx = contexts.and_then(|c| c.get(s_idx).copied()).unwrap_or(0);
                    let ctx_id = if raw_ctx > 0
                        && raw_ctx <= n_contexts
                        && !(self.context_dropout > 0.0 && rng.next_f32() < self.context_dropout)
                    {
                        raw_ctx
                    } else {
                        0
                    };

                    let cache = model.forward_cache(&tokens, user_id, ctx_id);
                    let h_last = &cache.h_states[tokens.len()];

                    // Output logits & softmax cross-entropy gradient w.r.t. h_last and target item rows.
                    let mut d_h = vec![0.0f32; d];
                    if let Some(cands) = batch_candidates.as_ref() {
                        let mut logits = Vec::with_capacity(cands.len());
                        let mut label_pos = 0usize;
                        for (ci, &item) in cands.iter().enumerate() {
                            if item == target_item {
                                label_pos = ci;
                            }
                            let row = &model.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
                            logits.push(dot(h_last, row));
                        }
                        softmax_in_place(&mut logits);
                        batch_loss += -(logits[label_pos].max(1e-12) as f64).ln();
                        logits[label_pos] -= 1.0;
                        for (ci, &item) in cands.iter().enumerate() {
                            let p = logits[ci];
                            if p == 0.0 {
                                continue;
                            }
                            let tok = item + SPECIAL_TOKENS;
                            touched_items.insert(tok);
                            let w_row = &model.item_emb[tok * d..(tok + 1) * d];
                            let g_row = &mut grads.item_emb[tok * d..(tok + 1) * d];
                            for j in 0..d {
                                d_h[j] += p * w_row[j];
                                g_row[j] += p * h_last[j];
                            }
                        }
                    } else {
                        let mut logits = Vec::with_capacity(n_items);
                        for item in 0..n_items {
                            let row = &model.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
                            logits.push(dot(h_last, row));
                        }
                        softmax_in_place(&mut logits);
                        batch_loss += -(logits[target_item].max(1e-12) as f64).ln();
                        logits[target_item] -= 1.0;
                        all_items_touched = true;
                        for (item, &p) in logits.iter().enumerate() {
                            if p == 0.0 {
                                continue;
                            }
                            let tok = item + SPECIAL_TOKENS;
                            let w_row = &model.item_emb[tok * d..(tok + 1) * d];
                            let g_row = &mut grads.item_emb[tok * d..(tok + 1) * d];
                            crate::math::simd::axpy(p, w_row, &mut d_h);
                            crate::math::simd::axpy(p, h_last, g_row);
                        }
                    }

                    // Exact BPTT through GRU stack and into input/user/context embeddings.
                    model.backward_cache(
                        &tokens,
                        user_id,
                        ctx_id,
                        &cache,
                        &d_h,
                        &mut grads,
                        &mut touched_items,
                        &mut touched_users,
                        &mut touched_contexts,
                    );
                }

                if all_items_touched {
                    for item in 0..n_items {
                        touched_items.insert(item + SPECIAL_TOKENS);
                    }
                }
                let inv_batch = 1.0 / (chunk.len() as f32);
                grads.scale_touched(inv_batch, d, &touched_items, &touched_users, &touched_contexts);
                if self.max_grad_norm > 0.0 {
                    grads.clip_l2(self.max_grad_norm, d, &touched_items, &touched_users, &touched_contexts);
                }
                opt.step_adamw(
                    &mut model,
                    &grads,
                    self.learning_rate,
                    self.weight_decay,
                    &touched_items,
                    &touched_users,
                    &touched_contexts,
                );
                // Keep PAD token row and unknown user row strictly zero.
                model.item_emb[0..d].fill(0.0);
                model.user_emb[0..d].fill(0.0);

                prev_items.extend(touched_items);
                prev_users.extend(touched_users);
                prev_contexts.extend(touched_contexts);
                epoch_loss += batch_loss;
            }

            let avg_loss = epoch_loss / (examples.len() as f64);
            observer.on_step(epoch + 1, self.epochs, &format!("loss={avg_loss:.4}"));
        }

        Ok(model)
    }
}

/// Fitted pure-Rust weight-tied GRU4Rec model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gru4RecModel {
    n_items: usize,
    n_users: usize,
    n_contexts: usize,
    factors: usize,
    max_seq: usize,
    /// Item embeddings of shape `(n_items + SPECIAL_TOKENS, factors)`. Row 0 is PAD.
    item_emb: Vec<f32>,
    /// User embeddings of shape `(n_users + 1, factors)`. Row 0 is unknown/missing.
    user_emb: Vec<f32>,
    /// Context embeddings of shape `(n_contexts + 1, factors)`. Row 0 is missing.
    context_emb: Vec<f32>,
    w_ir: Vec<f32>,
    w_iz: Vec<f32>,
    w_in: Vec<f32>,
    w_hr: Vec<f32>,
    w_hz: Vec<f32>,
    w_hn: Vec<f32>,
    b_ir: Vec<f32>,
    b_iz: Vec<f32>,
    b_in: Vec<f32>,
    b_hr: Vec<f32>,
    b_hz: Vec<f32>,
    b_hn: Vec<f32>,
}

struct GruCache {
    h_states: Vec<Vec<f32>>,
    r_gates: Vec<Vec<f32>>,
    z_gates: Vec<Vec<f32>>,
    n_gates: Vec<Vec<f32>>,
    pre_n_h: Vec<Vec<f32>>,
}

struct GruGrads {
    item_emb: Vec<f32>,
    user_emb: Vec<f32>,
    context_emb: Vec<f32>,
    w_ir: Vec<f32>,
    w_iz: Vec<f32>,
    w_in: Vec<f32>,
    w_hr: Vec<f32>,
    w_hz: Vec<f32>,
    w_hn: Vec<f32>,
    b_ir: Vec<f32>,
    b_iz: Vec<f32>,
    b_in: Vec<f32>,
    b_hr: Vec<f32>,
    b_hz: Vec<f32>,
    b_hn: Vec<f32>,
}

impl GruGrads {
    fn new(m: &Gru4RecModel) -> Self {
        Self {
            item_emb: vec![0.0; m.item_emb.len()],
            user_emb: vec![0.0; m.user_emb.len()],
            context_emb: vec![0.0; m.context_emb.len()],
            w_ir: vec![0.0; m.w_ir.len()],
            w_iz: vec![0.0; m.w_iz.len()],
            w_in: vec![0.0; m.w_in.len()],
            w_hr: vec![0.0; m.w_hr.len()],
            w_hz: vec![0.0; m.w_hz.len()],
            w_hn: vec![0.0; m.w_hn.len()],
            b_ir: vec![0.0; m.b_ir.len()],
            b_iz: vec![0.0; m.b_iz.len()],
            b_in: vec![0.0; m.b_in.len()],
            b_hr: vec![0.0; m.b_hr.len()],
            b_hz: vec![0.0; m.b_hz.len()],
            b_hn: vec![0.0; m.b_hn.len()],
        }
    }

    fn clear_touched(&mut self, d: usize, items: &[usize], users: &[usize], contexts: &[usize]) {
        for &r in items {
            self.item_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in users {
            self.user_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in contexts {
            self.context_emb[r * d..(r + 1) * d].fill(0.0);
        }
        self.w_ir.fill(0.0);
        self.w_iz.fill(0.0);
        self.w_in.fill(0.0);
        self.w_hr.fill(0.0);
        self.w_hz.fill(0.0);
        self.w_hn.fill(0.0);
        self.b_ir.fill(0.0);
        self.b_iz.fill(0.0);
        self.b_in.fill(0.0);
        self.b_hr.fill(0.0);
        self.b_hz.fill(0.0);
        self.b_hn.fill(0.0);
    }

    fn scale_touched(
        &mut self,
        scale: f32,
        d: usize,
        items: &AHashSet<usize>,
        users: &AHashSet<usize>,
        contexts: &AHashSet<usize>,
    ) {
        for &r in items {
            for v in &mut self.item_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for &r in users {
            for v in &mut self.user_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for &r in contexts {
            for v in &mut self.context_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for buf in [
            &mut self.w_ir,
            &mut self.w_iz,
            &mut self.w_in,
            &mut self.w_hr,
            &mut self.w_hz,
            &mut self.w_hn,
            &mut self.b_ir,
            &mut self.b_iz,
            &mut self.b_in,
            &mut self.b_hr,
            &mut self.b_hz,
            &mut self.b_hn,
        ] {
            for v in buf.iter_mut() {
                *v *= scale;
            }
        }
    }

    fn clip_l2(
        &mut self,
        max_norm: f32,
        d: usize,
        items: &AHashSet<usize>,
        users: &AHashSet<usize>,
        contexts: &AHashSet<usize>,
    ) {
        let mut sq = 0.0f64;
        for &r in items {
            for &v in &self.item_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for &r in users {
            for &v in &self.user_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for &r in contexts {
            for &v in &self.context_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for buf in [
            &self.w_ir, &self.w_iz, &self.w_in, &self.w_hr, &self.w_hz, &self.w_hn, &self.b_ir, &self.b_iz, &self.b_in,
            &self.b_hr, &self.b_hz, &self.b_hn,
        ] {
            for &v in buf {
                sq += (v as f64) * (v as f64);
            }
        }
        let norm = sq.sqrt() as f32;
        if norm > max_norm && norm > 0.0 {
            self.scale_touched(max_norm / norm, d, items, users, contexts);
        }
    }
}

struct DenseAdam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl DenseAdam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn update(&mut self, param: &mut [f32], grad: &[f32], lr: f32, wd: f32, step: u64) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..param.len() {
            let g = grad[i];
            let m = beta1 * self.m[i] + (1.0 - beta1) * g;
            let v = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            param[i] *= 1.0 - lr * wd;
            param[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

struct SparseAdam {
    m: Vec<f32>,
    v: Vec<f32>,
    row_steps: Vec<u64>,
    d: usize,
}

impl SparseAdam {
    fn new(n_rows: usize, d: usize) -> Self {
        Self {
            m: vec![0.0; n_rows * d],
            v: vec![0.0; n_rows * d],
            row_steps: vec![0; n_rows],
            d,
        }
    }

    fn update_rows(&mut self, param: &mut [f32], grad: &[f32], rows: &AHashSet<usize>, lr: f32, wd: f32) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let d = self.d;
        for &r in rows {
            self.row_steps[r] += 1;
            let t = self.row_steps[r] as i32;
            let bc1 = 1.0 - beta1.powi(t);
            let bc2 = 1.0 - beta2.powi(t);
            let off = r * d;
            for j in 0..d {
                let idx = off + j;
                let g = grad[idx];
                let m = beta1 * self.m[idx] + (1.0 - beta1) * g;
                let v = beta2 * self.v[idx] + (1.0 - beta2) * g * g;
                self.m[idx] = m;
                self.v[idx] = v;
                let m_hat = m / bc1;
                let v_hat = v / bc2;
                param[idx] *= 1.0 - lr * wd;
                param[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }
}

struct GruOptState {
    step: u64,
    item_emb: SparseAdam,
    user_emb: SparseAdam,
    context_emb: SparseAdam,
    w_ir: DenseAdam,
    w_iz: DenseAdam,
    w_in: DenseAdam,
    w_hr: DenseAdam,
    w_hz: DenseAdam,
    w_hn: DenseAdam,
    b_ir: DenseAdam,
    b_iz: DenseAdam,
    b_in: DenseAdam,
    b_hr: DenseAdam,
    b_hz: DenseAdam,
    b_hn: DenseAdam,
}

impl GruOptState {
    fn new(m: &Gru4RecModel) -> Self {
        let d = m.factors;
        Self {
            step: 0,
            item_emb: SparseAdam::new(m.n_items + SPECIAL_TOKENS, d),
            user_emb: SparseAdam::new(m.n_users + 1, d),
            context_emb: SparseAdam::new(m.n_contexts + 1, d),
            w_ir: DenseAdam::new(d * d),
            w_iz: DenseAdam::new(d * d),
            w_in: DenseAdam::new(d * d),
            w_hr: DenseAdam::new(d * d),
            w_hz: DenseAdam::new(d * d),
            w_hn: DenseAdam::new(d * d),
            b_ir: DenseAdam::new(d),
            b_iz: DenseAdam::new(d),
            b_in: DenseAdam::new(d),
            b_hr: DenseAdam::new(d),
            b_hz: DenseAdam::new(d),
            b_hn: DenseAdam::new(d),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_adamw(
        &mut self,
        m: &mut Gru4RecModel,
        g: &GruGrads,
        lr: f32,
        wd: f32,
        touched_items: &AHashSet<usize>,
        touched_users: &AHashSet<usize>,
        touched_contexts: &AHashSet<usize>,
    ) {
        self.step += 1;
        let s = self.step;
        self.item_emb
            .update_rows(&mut m.item_emb, &g.item_emb, touched_items, lr, wd);
        self.user_emb
            .update_rows(&mut m.user_emb, &g.user_emb, touched_users, lr, wd);
        self.context_emb
            .update_rows(&mut m.context_emb, &g.context_emb, touched_contexts, lr, wd);
        self.w_ir.update(&mut m.w_ir, &g.w_ir, lr, wd, s);
        self.w_iz.update(&mut m.w_iz, &g.w_iz, lr, wd, s);
        self.w_in.update(&mut m.w_in, &g.w_in, lr, wd, s);
        self.w_hr.update(&mut m.w_hr, &g.w_hr, lr, wd, s);
        self.w_hz.update(&mut m.w_hz, &g.w_hz, lr, wd, s);
        self.w_hn.update(&mut m.w_hn, &g.w_hn, lr, wd, s);
        self.b_ir.update(&mut m.b_ir, &g.b_ir, lr, 0.0, s);
        self.b_iz.update(&mut m.b_iz, &g.b_iz, lr, 0.0, s);
        self.b_in.update(&mut m.b_in, &g.b_in, lr, 0.0, s);
        self.b_hr.update(&mut m.b_hr, &g.b_hr, lr, 0.0, s);
        self.b_hz.update(&mut m.b_hz, &g.b_hz, lr, 0.0, s);
        self.b_hn.update(&mut m.b_hn, &g.b_hn, lr, 0.0, s);
    }
}

impl Gru4RecModel {
    fn init_random(
        n_items: usize,
        n_users: usize,
        n_contexts: usize,
        factors: usize,
        max_seq: usize,
        seed: u64,
    ) -> Self {
        let mut rng = XorShift64::new(seed);
        let d = factors;
        let emb_scale = 0.05f32;
        let gru_scale = (1.0 / (d as f32)).sqrt() * 0.5;

        let mut item_emb = randn_vec((n_items + SPECIAL_TOKENS) * d, emb_scale, rng.next_u64());
        item_emb[0..d].fill(0.0); // PAD = 0
        let mut user_emb = randn_vec((n_users + 1) * d, emb_scale, rng.next_u64());
        user_emb[0..d].fill(0.0); // unknown user = 0
        let context_emb = randn_vec((n_contexts + 1) * d, emb_scale, rng.next_u64());

        Self {
            n_items,
            n_users,
            n_contexts,
            factors: d,
            max_seq,
            item_emb,
            user_emb,
            context_emb,
            w_ir: randn_vec(d * d, gru_scale, rng.next_u64()),
            w_iz: randn_vec(d * d, gru_scale, rng.next_u64()),
            w_in: randn_vec(d * d, gru_scale, rng.next_u64()),
            w_hr: randn_vec(d * d, gru_scale, rng.next_u64()),
            w_hz: randn_vec(d * d, gru_scale, rng.next_u64()),
            w_hn: randn_vec(d * d, gru_scale, rng.next_u64()),
            b_ir: vec![0.0; d],
            b_iz: vec![0.0; d],
            b_in: vec![0.0; d],
            b_hr: vec![0.0; d],
            b_hz: vec![0.0; d],
            b_hn: vec![0.0; d],
        }
    }

    /// Validate deserialized model dimensions and buffer lengths before inference.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let d = self.factors;
        if d == 0 || self.max_seq == 0 {
            return Err(format!(
                "invalid Gru4RecModel dims: factors={d}, max_seq={}",
                self.max_seq
            ));
        }
        let item_len = self
            .n_items
            .checked_add(SPECIAL_TOKENS)
            .and_then(|r| r.checked_mul(d))
            .ok_or("item_emb size overflow")?;
        let user_len = self
            .n_users
            .checked_add(1)
            .and_then(|r| r.checked_mul(d))
            .ok_or("user_emb size overflow")?;
        let ctx_len = self
            .n_contexts
            .checked_add(1)
            .and_then(|r| r.checked_mul(d))
            .ok_or("context_emb size overflow")?;
        let d2 = d.checked_mul(d).ok_or("factors^2 overflow")?;
        if self.item_emb.len() != item_len {
            return Err(format!(
                "Gru4RecModel item_emb len {} != expected {item_len}",
                self.item_emb.len()
            ));
        }
        if self.user_emb.len() != user_len || self.context_emb.len() != ctx_len {
            return Err("Gru4RecModel user/context embedding length mismatch".into());
        }
        for (name, buf) in [
            ("w_ir", &self.w_ir),
            ("w_iz", &self.w_iz),
            ("w_in", &self.w_in),
            ("w_hr", &self.w_hr),
            ("w_hz", &self.w_hz),
            ("w_hn", &self.w_hn),
        ] {
            if buf.len() != d2 {
                return Err(format!("Gru4RecModel {name} len {} != expected {d2}", buf.len()));
            }
        }
        for (name, buf) in [
            ("b_ir", &self.b_ir),
            ("b_iz", &self.b_iz),
            ("b_in", &self.b_in),
            ("b_hr", &self.b_hr),
            ("b_hz", &self.b_hz),
            ("b_hn", &self.b_hn),
        ] {
            if buf.len() != d {
                return Err(format!("Gru4RecModel {name} len {} != expected {d}", buf.len()));
            }
        }
        Ok(())
    }

    /// Transfer GRU weights and matched embedding rows from a prior model into `self`.
    pub fn warm_start_from(
        &mut self,
        prev: &Gru4RecModel,
        item_matches: &[(usize, usize)],
        user_matches: &[(usize, usize)],
        context_matches: &[(usize, usize)],
    ) -> Result<()> {
        if self.factors != prev.factors {
            return Err(Error::InvalidParameter(format!(
                "warm-start factors mismatch: new={}, prev={}",
                self.factors, prev.factors
            )));
        }
        let d = self.factors;
        self.w_ir.copy_from_slice(&prev.w_ir);
        self.w_iz.copy_from_slice(&prev.w_iz);
        self.w_in.copy_from_slice(&prev.w_in);
        self.w_hr.copy_from_slice(&prev.w_hr);
        self.w_hz.copy_from_slice(&prev.w_hz);
        self.w_hn.copy_from_slice(&prev.w_hn);
        self.b_ir.copy_from_slice(&prev.b_ir);
        self.b_iz.copy_from_slice(&prev.b_iz);
        self.b_in.copy_from_slice(&prev.b_in);
        self.b_hr.copy_from_slice(&prev.b_hr);
        self.b_hz.copy_from_slice(&prev.b_hz);
        self.b_hn.copy_from_slice(&prev.b_hn);

        // Always copy special token rows (PAD, BOS, UNK) and row 0 of user/context embeddings.
        self.item_emb[0..SPECIAL_TOKENS * d].copy_from_slice(&prev.item_emb[0..SPECIAL_TOKENS * d]);
        self.user_emb[0..d].copy_from_slice(&prev.user_emb[0..d]);
        self.context_emb[0..d].copy_from_slice(&prev.context_emb[0..d]);

        for &(new_i, old_i) in item_matches {
            if new_i < self.n_items && old_i < prev.n_items {
                let dst = (new_i + SPECIAL_TOKENS) * d;
                let src = (old_i + SPECIAL_TOKENS) * d;
                self.item_emb[dst..dst + d].copy_from_slice(&prev.item_emb[src..src + d]);
            }
        }
        for &(new_u, old_u) in user_matches {
            if new_u > 0 && new_u <= self.n_users && old_u > 0 && old_u <= prev.n_users {
                let dst = new_u * d;
                let src = old_u * d;
                self.user_emb[dst..dst + d].copy_from_slice(&prev.user_emb[src..src + d]);
            }
        }
        for &(new_c, old_c) in context_matches {
            if new_c > 0 && new_c <= self.n_contexts && old_c > 0 && old_c <= prev.n_contexts {
                let dst = new_c * d;
                let src = old_c * d;
                self.context_emb[dst..dst + d].copy_from_slice(&prev.context_emb[src..src + d]);
            }
        }
        Ok(())
    }

    fn forward_cache(&self, tokens: &[usize], user_id: usize, ctx_id: usize) -> GruCache {
        let d = self.factors;
        let t_len = tokens.len();
        let mut h_states = Vec::with_capacity(t_len + 1);
        let mut r_gates = Vec::with_capacity(t_len);
        let mut z_gates = Vec::with_capacity(t_len);
        let mut n_gates = Vec::with_capacity(t_len);
        let mut pre_n_h = Vec::with_capacity(t_len);

        let mut h0 = vec![0.0f32; d];
        let u_row = &self.user_emb[user_id * d..(user_id + 1) * d];
        let c_row = &self.context_emb[ctx_id * d..(ctx_id + 1) * d];
        for j in 0..d {
            h0[j] = u_row[j] + c_row[j];
        }
        h_states.push(h0);

        for &tok in tokens {
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let h_prev = &h_states[h_states.len() - 1];
            let mut r = vec![0.0f32; d];
            let mut z = vec![0.0f32; d];
            let mut n = vec![0.0f32; d];
            let mut nh = vec![0.0f32; d];
            let mut h_next = vec![0.0f32; d];

            for j in 0..d {
                let off = j * d;
                let ar = dot(&self.w_ir[off..off + d], x)
                    + self.b_ir[j]
                    + dot(&self.w_hr[off..off + d], h_prev)
                    + self.b_hr[j];
                let az = dot(&self.w_iz[off..off + d], x)
                    + self.b_iz[j]
                    + dot(&self.w_hz[off..off + d], h_prev)
                    + self.b_hz[j];
                r[j] = sigmoid(ar);
                z[j] = sigmoid(az);
                let pre_h = dot(&self.w_hn[off..off + d], h_prev) + self.b_hn[j];
                nh[j] = pre_h;
                let an = dot(&self.w_in[off..off + d], x) + self.b_in[j] + r[j] * pre_h;
                n[j] = an.tanh();
                h_next[j] = (1.0 - z[j]) * n[j] + z[j] * h_prev[j];
            }

            r_gates.push(r);
            z_gates.push(z);
            n_gates.push(n);
            pre_n_h.push(nh);
            h_states.push(h_next);
        }

        GruCache {
            h_states,
            r_gates,
            z_gates,
            n_gates,
            pre_n_h,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_cache(
        &self,
        tokens: &[usize],
        user_id: usize,
        ctx_id: usize,
        cache: &GruCache,
        d_h_last: &[f32],
        grads: &mut GruGrads,
        touched_items: &mut AHashSet<usize>,
        touched_users: &mut AHashSet<usize>,
        touched_contexts: &mut AHashSet<usize>,
    ) {
        let d = self.factors;
        let mut d_h = d_h_last.to_vec();

        for t in (0..tokens.len()).rev() {
            let tok = tokens[t];
            touched_items.insert(tok);
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let h_prev = &cache.h_states[t];
            let r = &cache.r_gates[t];
            let z = &cache.z_gates[t];
            let n = &cache.n_gates[t];
            let nh = &cache.pre_n_h[t];

            let mut d_h_prev = vec![0.0f32; d];
            let mut d_x = vec![0.0f32; d];

            for j in 0..d {
                let dh = d_h[j];
                d_h_prev[j] += dh * z[j];
                let d_n = dh * (1.0 - z[j]);
                let d_z = dh * (h_prev[j] - n[j]);
                let d_az = d_z * z[j] * (1.0 - z[j]);
                let d_an = d_n * (1.0 - n[j] * n[j]);
                let d_r = d_an * nh[j];
                let d_nh = d_an * r[j];
                let d_ar = d_r * r[j] * (1.0 - r[j]);

                grads.b_ir[j] += d_ar;
                grads.b_hr[j] += d_ar;
                grads.b_iz[j] += d_az;
                grads.b_hz[j] += d_az;
                grads.b_in[j] += d_an;
                grads.b_hn[j] += d_nh;

                let off = j * d;
                for i in 0..d {
                    let xi = x[i];
                    let hi = h_prev[i];
                    let idx = off + i;

                    grads.w_ir[idx] += d_ar * xi;
                    grads.w_iz[idx] += d_az * xi;
                    grads.w_in[idx] += d_an * xi;
                    grads.w_hr[idx] += d_ar * hi;
                    grads.w_hz[idx] += d_az * hi;
                    grads.w_hn[idx] += d_nh * hi;

                    d_x[i] += d_ar * self.w_ir[idx] + d_az * self.w_iz[idx] + d_an * self.w_in[idx];
                    d_h_prev[i] += d_ar * self.w_hr[idx] + d_az * self.w_hz[idx] + d_nh * self.w_hn[idx];
                }
            }

            let g_row = &mut grads.item_emb[tok * d..(tok + 1) * d];
            for i in 0..d {
                g_row[i] += d_x[i];
            }
            d_h = d_h_prev;
        }

        if user_id > 0 && user_id <= self.n_users {
            touched_users.insert(user_id);
            let gu = &mut grads.user_emb[user_id * d..(user_id + 1) * d];
            for j in 0..d {
                gu[j] += d_h[j];
            }
        }
        touched_contexts.insert(ctx_id);
        let gc = &mut grads.context_emb[ctx_id * d..(ctx_id + 1) * d];
        for j in 0..d {
            gc[j] += d_h[j];
        }
    }

    fn forward_last(&self, prefix: &[usize], user: usize, context: usize) -> Vec<f32> {
        let d = self.factors;
        let user_id = if user > 0 && user <= self.n_users { user } else { 0 };
        let ctx_id = if context > 0 && context <= self.n_contexts {
            context
        } else {
            0
        };
        let mut h = vec![0.0f32; d];
        let u_row = &self.user_emb[user_id * d..(user_id + 1) * d];
        let c_row = &self.context_emb[ctx_id * d..(ctx_id + 1) * d];
        for j in 0..d {
            h[j] = u_row[j] + c_row[j];
        }

        let start = prefix.len().saturating_sub(self.max_seq);
        let mut h_next = vec![0.0f32; d];
        for step_idx in 0..=(prefix.len() - start) {
            let tok = if step_idx == 0 {
                BOS_TOKEN
            } else {
                let it = prefix[start + step_idx - 1];
                if it < self.n_items {
                    it + SPECIAL_TOKENS
                } else {
                    UNK_TOKEN
                }
            };
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            for j in 0..d {
                let off = j * d;
                let r = sigmoid(
                    dot(&self.w_ir[off..off + d], x) + self.b_ir[j] + dot(&self.w_hr[off..off + d], &h) + self.b_hr[j],
                );
                let z = sigmoid(
                    dot(&self.w_iz[off..off + d], x) + self.b_iz[j] + dot(&self.w_hz[off..off + d], &h) + self.b_hz[j],
                );
                let pre_h = dot(&self.w_hn[off..off + d], &h) + self.b_hn[j];
                let n = (dot(&self.w_in[off..off + d], x) + self.b_in[j] + r * pre_h).tanh();
                h_next[j] = (1.0 - z) * n + z * h[j];
            }
            std::mem::swap(&mut h, &mut h_next);
        }
        h
    }

    /// Compute raw dot-product logits for all `0..n_items` given a 0-based prefix, user, and context.
    ///
    /// Pass an empty slice `&[]` to score position 0 (cold start using `BOS` + user/context).
    pub fn score_prefix(&self, prefix: &[usize], user: usize, context: usize) -> Vec<f32> {
        let h = self.forward_last(prefix, user, context);
        let d = self.factors;
        let mut scores = Vec::with_capacity(self.n_items);
        for item in 0..self.n_items {
            let row = &self.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
            scores.push(dot(&h, row));
        }
        scores
    }

    /// Recommend top-`k` `(item_id, score)` pairs for a single prefix.
    pub fn recommend(
        &self,
        prefix: &[usize],
        user: usize,
        context: usize,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || self.n_items == 0 {
            return Vec::new();
        }
        let scores = self.score_prefix(prefix, user, context);
        let seen: Option<AHashSet<usize>> = if exclude_seen {
            Some(prefix.iter().copied().collect())
        } else {
            None
        };
        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(self.n_items);
        for (item, &s) in scores.iter().enumerate() {
            if !s.is_finite() {
                continue;
            }
            if let Some(active) = active_items
                && !active.contains(&item)
            {
                continue;
            }
            if let Some(seen_set) = seen.as_ref()
                && seen_set.contains(&item)
            {
                continue;
            }
            cands.push((item as i32, s));
        }
        if cands.len() > k {
            cands.select_nth_unstable_by(k - 1, cmp_score_desc);
            cands.truncate(k);
        }
        cands.sort_unstable_by(cmp_score_desc);
        cands.into_iter().map(|(i, s)| (i as usize, s)).collect()
    }

    /// Recommend top-`k` items for a batch of prefixes (Rayon-parallelized when `parallel` is enabled).
    pub fn recommend_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[usize]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let score_one = |idx: usize| {
            let u = users.and_then(|us| us.get(idx).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(idx).copied()).unwrap_or(0);
            self.recommend(&prefixes[idx], u, c, k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        {
            (0..prefixes.len()).into_par_iter().map(score_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..prefixes.len()).map(score_one).collect()
        }
    }

    /// Number of catalog items (0-based IDs `0..n_items`).
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Number of known users (1-based IDs `1..=n_users`; `0` is unknown).
    pub fn n_users(&self) -> usize {
        self.n_users
    }

    /// Number of context buckets (0-based IDs `0..n_contexts`).
    pub fn n_contexts(&self) -> usize {
        self.n_contexts
    }

    /// Latent embedding and hidden dimension.
    pub fn factors(&self) -> usize {
        self.factors
    }

    /// Maximum input prefix length.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Item embedding table of shape `(n_items + SPECIAL_TOKENS, factors)`.
    pub fn item_embeddings(&self) -> &[f32] {
        &self.item_emb
    }

    /// User embedding table of shape `(n_users + 1, factors)`.
    pub fn user_embeddings(&self) -> &[f32] {
        &self.user_emb
    }

    /// Context embedding table of shape `(n_contexts + 1, factors)`.
    pub fn context_embeddings(&self) -> &[f32] {
        &self.context_emb
    }

    /// Borrow all GRU weight matrices and bias vectors:
    /// `(w_ir, w_iz, w_in, w_hr, w_hz, w_hn, b_ir, b_iz, b_in, b_hr, b_hz, b_hn)`.
    #[allow(clippy::type_complexity)]
    pub fn gru_weights(
        &self,
    ) -> (
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
    ) {
        (
            &self.w_ir, &self.w_iz, &self.w_in, &self.w_hr, &self.w_hz, &self.w_hn, &self.b_ir, &self.b_iz, &self.b_in,
            &self.b_hr, &self.b_hz, &self.b_hn,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_example_loss(m: &Gru4RecModel, tokens: &[usize], user_id: usize, ctx_id: usize, target: usize) -> f32 {
        let cache = m.forward_cache(tokens, user_id, ctx_id);
        let h_last = &cache.h_states[tokens.len()];
        let d = m.factors;
        let mut logits: Vec<f32> = (0..m.n_items)
            .map(|it| {
                dot(
                    h_last,
                    &m.item_emb[(it + SPECIAL_TOKENS) * d..(it + SPECIAL_TOKENS + 1) * d],
                )
            })
            .collect();
        softmax_in_place(&mut logits);
        -(logits[target].max(1e-12)).ln()
    }

    #[test]
    fn finite_difference_gradient_check() {
        let d = 4;
        let n_items = 5;
        let mut m = Gru4RecModel::init_random(n_items, 2, 2, d, 8, 7);
        let tokens = [BOS_TOKEN, SPECIAL_TOKENS, SPECIAL_TOKENS + 2];
        let user_id = 1;
        let ctx_id = 1;
        let target = 3;

        let cache = m.forward_cache(&tokens, user_id, ctx_id);
        let h_last = &cache.h_states[tokens.len()];
        let mut logits: Vec<f32> = (0..n_items)
            .map(|it| {
                dot(
                    h_last,
                    &m.item_emb[(it + SPECIAL_TOKENS) * d..(it + SPECIAL_TOKENS + 1) * d],
                )
            })
            .collect();
        softmax_in_place(&mut logits);
        logits[target] -= 1.0;

        let mut grads = GruGrads::new(&m);
        let mut d_h = vec![0.0f32; d];
        for (it, &p) in logits.iter().enumerate() {
            let tok = it + SPECIAL_TOKENS;
            for j in 0..d {
                d_h[j] += p * m.item_emb[tok * d + j];
                grads.item_emb[tok * d + j] += p * h_last[j];
            }
        }
        let mut ti = AHashSet::new();
        let mut tu = AHashSet::new();
        let mut tc = AHashSet::new();
        m.backward_cache(
            &tokens, user_id, ctx_id, &cache, &d_h, &mut grads, &mut ti, &mut tu, &mut tc,
        );

        let eps = 1e-3f32;
        let mut check_param = |name: &str, analytic: &[f32], get_mut: fn(&mut Gru4RecModel) -> &mut [f32]| {
            for (i, &ag) in analytic.iter().enumerate() {
                let orig = get_mut(&mut m)[i];
                get_mut(&mut m)[i] = orig + eps;
                let lp = single_example_loss(&m, &tokens, user_id, ctx_id, target);
                get_mut(&mut m)[i] = orig - eps;
                let lm = single_example_loss(&m, &tokens, user_id, ctx_id, target);
                get_mut(&mut m)[i] = orig;
                let numeric = (lp - lm) / (2.0 * eps);
                let diff = (ag - numeric).abs();
                assert!(
                    diff < 3e-3,
                    "grad mismatch in {name}[{i}]: analytic={ag}, numeric={numeric}, diff={diff}",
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
        check_param("item_emb", &g.item_emb[d..], |x| {
            let f = x.factors;
            &mut x.item_emb[f..]
        });
        check_param("user_emb", &g.user_emb[d..], |x| {
            let f = x.factors;
            &mut x.user_emb[f..]
        });
        check_param("context_emb", &g.context_emb, |x| &mut x.context_emb);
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

        let u1_start = model.recommend(&[], 1, 0, 1, false, None);
        let u2_start = model.recommend(&[], 2, 0, 1, false, None);
        assert_eq!(u1_start[0].0, 0);
        assert_eq!(u2_start[0].0, 3);

        let after_0 = model.recommend(&[0], 1, 0, 1, false, None);
        assert_eq!(after_0[0].0, 1);

        // Active-catalog filter excludes item 1 and returns next best.
        let active: AHashSet<usize> = [0, 2, 3, 4, 5].into_iter().collect();
        let filtered = model.recommend(&[0], 1, 0, 2, false, Some(&active));
        assert!(filtered.iter().all(|&(id, _)| active.contains(&id)));
    }

    #[test]
    fn warm_start_transfers_matched_embeddings() {
        let seqs = vec![vec![0, 1, 2], vec![0, 1, 2]];
        let prev = Gru4Rec::new(8)
            .with_epochs(5)
            .with_seed(5)
            .fit(&seqs, 3, None, 0, None, 0, None)
            .unwrap();

        let mut next = Gru4RecModel::init_random(5, 1, 0, 8, 32, 99);
        // Map old item 0 -> new item 2, old item 1 -> new item 4.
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
    fn serde_round_trip_matches_predictions() {
        let seqs = vec![vec![0, 1, 2], vec![2, 1, 0]];
        let model = Gru4Rec::new(8)
            .with_epochs(4)
            .with_seed(3)
            .fit(&seqs, 3, None, 0, None, 0, None)
            .unwrap();
        let json = serde_json::to_string(&model).unwrap();
        let loaded: Gru4RecModel = serde_json::from_str(&json).unwrap();
        assert_eq!(
            model.recommend(&[0, 1], 0, 0, 3, false, None),
            loaded.recommend(&[0, 1], 0, 0, 3, false, None)
        );
    }
}
