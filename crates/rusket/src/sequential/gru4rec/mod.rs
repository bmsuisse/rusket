//! Pure-Rust weight-tied GRU4Rec next-item predictor with BOS/UNK, typed events, EOS head, and multi-context.
//!
//! Models sequential item prediction (including position-0 cold start from an empty
//! prefix via a learned `BOS` token) using a single-layer GRU whose hidden state is
//! initialized from optional user and multi-slot context embeddings:
//!
//! ```text
//! h_0 = user_emb[u] + sum_k context_emb_k[c_k]
//! ```
//!
//! Auxiliary non-target tokens (`n_items..n_items + n_aux_tokens`) condition the GRU
//! hidden state and receive BPTT gradients without entering the target output head.
//! An optional binary EOS stop-probability head estimates `sigmoid(w_eos · h_t + b_eos)`.
//!
//! Zero `unsafe` code; deterministic seeded training; optional Rayon parallelism.

mod model;
mod optim;
mod quantize;
#[cfg(test)]
mod tests;

use ahash::AHashSet;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::{sigmoid, softmax_in_place};
use crate::math::rng::XorShift64;
use crate::math::simd::{axpy, dot};
use crate::progress::{NoopProgress, ProgressObserver};

pub use model::Gru4RecModel;
use optim::{GruCache, GruGrads, GruOptState};
pub use quantize::{Gru4RecInt8Weights, QuantizedMatrixI8};

/// Padding token index (embedding row kept identically zero).
pub const PAD_TOKEN: usize = 0;
/// Beginning-of-sequence token index (enables position-0 prediction from empty prefixes).
pub const BOS_TOKEN: usize = 1;
/// Unknown / out-of-vocabulary token index.
pub const UNK_TOKEN: usize = 2;
/// Number of reserved special token rows preceding 0-based item embeddings.
pub const SPECIAL_TOKENS: usize = 3;

/// Mapping `(new_slot, old_slot, [(new_ctx_idx, old_ctx_idx)])` for context warm start.
pub type ContextSlotMatch = (usize, usize, Vec<(usize, usize)>);

/// Warm-start state mapping matched target items, aux tokens, users, and context slots.
pub struct Gru4RecWarmStart<'a> {
    /// Previously fitted model whose GRU weights and matched rows are transferred.
    pub prev: &'a Gru4RecModel,
    /// `(new_item_idx, old_item_idx)` pairs in target item space (`0..n_items`).
    pub item_matches: &'a [(usize, usize)],
    /// `(new_aux_idx, old_aux_idx)` pairs in auxiliary token space (`0..n_aux_tokens`).
    pub aux_matches: &'a [(usize, usize)],
    /// `(new_user_idx, old_user_idx)` pairs in 1-based user space (`1..=n_users`).
    pub user_matches: &'a [(usize, usize)],
    /// `(new_slot, old_slot, [(new_ctx_idx, old_ctx_idx)])` mappings per context slot.
    pub context_slot_matches: &'a [ContextSlotMatch],
}

#[derive(Clone, Copy)]
enum TrainExampleKind {
    Target(usize),
    EosOnly { is_end: bool },
}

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
    /// Probability of masking an input token to [`UNK_TOKEN`] during training.
    pub unknown_dropout: f32,
    /// Probability of independently dropping user/context slots to index `0` during training.
    pub context_dropout: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Whether to train a binary EOS stop-probability head alongside next-item prediction.
    pub predict_end: bool,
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
            predict_end: true,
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

    /// Set the probability of independently dropping user and context slots during training.
    pub fn with_context_dropout(mut self, dropout: f32) -> Self {
        self.context_dropout = dropout;
        self
    }

    /// Set the global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub fn with_max_grad_norm(mut self, max_grad_norm: f32) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    /// Enable or disable training the binary EOS stop-probability head.
    pub fn with_predict_end(mut self, predict_end: bool) -> Self {
        self.predict_end = predict_end;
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

    /// Fit a [`Gru4RecModel`] on 0-based item sequences with optional single-slot user/context IDs.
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
            &NoopProgress,
        )
    }

    /// Fit a [`Gru4RecModel`] with single-slot contexts while reporting epoch completion.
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
        if let Some(c) = contexts
            && c.len() != sequences.len()
        {
            return Err(Error::InvalidShape(
                "contexts length must match sequences length".into(),
            ));
        }
        let multi_ctx: Option<Vec<Vec<usize>>> = contexts.map(|cs| cs.iter().map(|&c| vec![c]).collect());
        let slot_sizes = [n_contexts];
        let slot_matches: Vec<(usize, usize, Vec<(usize, usize)>)> = warm_start
            .map(|(_, _, _, cm)| {
                if cm.is_empty() {
                    Vec::new()
                } else {
                    vec![(0, 0, cm.to_vec())]
                }
            })
            .unwrap_or_default();
        let ws = warm_start.map(|(prev, im, um, _)| Gru4RecWarmStart {
            prev,
            item_matches: im,
            aux_matches: &[],
            user_matches: um,
            context_slot_matches: &slot_matches,
        });
        self.fit_extended(
            sequences,
            n_items,
            0,
            users,
            n_users,
            multi_ctx.as_deref(),
            &slot_sizes,
            ws.as_ref(),
            observer,
        )
    }

    /// Fit a [`Gru4RecModel`] with auxiliary input tokens, EOS head, and multi-slot contexts.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_extended(
        &self,
        sequences: &[Vec<usize>],
        n_items: usize,
        n_aux_tokens: usize,
        users: Option<&[usize]>,
        n_users: usize,
        contexts: Option<&[Vec<usize>]>,
        context_slot_sizes: &[usize],
        warm_start: Option<&Gru4RecWarmStart<'_>>,
        observer: &dyn ProgressObserver,
    ) -> Result<Gru4RecModel> {
        self.validate(n_items)?;
        if let Some(u) = users
            && u.len() != sequences.len()
        {
            return Err(Error::InvalidShape("users length must match sequences length".into()));
        }
        let slot0_size = context_slot_sizes.first().copied().unwrap_or(0);
        let extra_slot_sizes = if context_slot_sizes.len() > 1 {
            &context_slot_sizes[1..]
        } else {
            &[]
        };
        let n_slots = 1 + extra_slot_sizes.len();
        if let Some(ctxs) = contexts {
            if ctxs.len() != sequences.len() {
                return Err(Error::InvalidShape(
                    "contexts length must match sequences length".into(),
                ));
            }
            for row in ctxs {
                if row.len() != context_slot_sizes.len() {
                    return Err(Error::InvalidShape(
                        "each context row length must match context_slot_sizes length".into(),
                    ));
                }
            }
        }

        let mut model = Gru4RecModel::init_random(
            n_items,
            n_aux_tokens,
            n_users,
            slot0_size,
            extra_slot_sizes,
            self.factors,
            self.max_seq,
            self.predict_end,
            self.seed,
        )?;
        if let Some(ws) = warm_start {
            model.warm_start_from_full(
                ws.prev,
                ws.item_matches,
                ws.aux_matches,
                ws.user_matches,
                ws.context_slot_matches,
            )?;
        }

        let n_vocab = n_items + n_aux_tokens;
        let mut examples: Vec<(usize, usize, TrainExampleKind)> = Vec::new();
        for (s_idx, seq) in sequences.iter().enumerate() {
            for (pos, &tok) in seq.iter().enumerate() {
                if tok < n_items {
                    examples.push((s_idx, pos, TrainExampleKind::Target(tok)));
                } else if self.predict_end {
                    examples.push((s_idx, pos, TrainExampleKind::EosOnly { is_end: false }));
                }
            }
            if self.predict_end && !seq.is_empty() {
                examples.push((s_idx, seq.len(), TrainExampleKind::EosOnly { is_end: true }));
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
        let mut prev_extra: Vec<Vec<usize>> = (0..extra_slot_sizes.len()).map(|_| Vec::new()).collect();
        let mut touched_items: AHashSet<usize> = AHashSet::new();
        let mut touched_users: AHashSet<usize> = AHashSet::new();
        let mut touched_contexts: AHashSet<usize> = AHashSet::new();
        let mut touched_extra: Vec<AHashSet<usize>> = (0..extra_slot_sizes.len()).map(|_| AHashSet::new()).collect();
        let mut ctx_ids = vec![0usize; n_slots];
        let mut cache = GruCache::new();
        let mut tokens: Vec<usize> = Vec::with_capacity(self.max_seq + 1);
        let mut d_h = vec![0.0f32; d];
        let mut d_h_prev = vec![0.0f32; d];
        let mut d_x = vec![0.0f32; d];
        let mut logits: Vec<f32> = Vec::new();

        for epoch in 0..self.epochs {
            rng.shuffle(&mut examples);
            let mut epoch_loss = 0.0f64;

            for chunk in examples.chunks(self.batch_size) {
                grads.clear_touched(d, &prev_items, &prev_users, &prev_contexts, &prev_extra);
                prev_items.clear();
                prev_users.clear();
                prev_contexts.clear();
                for pe in &mut prev_extra {
                    pe.clear();
                }
                touched_items.clear();
                let mut all_items_touched = false;
                touched_users.clear();
                touched_contexts.clear();
                for te in &mut touched_extra {
                    te.clear();
                }
                let mut batch_loss = 0.0f64;

                let batch_candidates: Option<Vec<usize>> = if use_sampled {
                    let mut set: AHashSet<usize> = AHashSet::with_capacity(chunk.len() + self.n_negatives);
                    for &(_, _, kind) in chunk {
                        if let TrainExampleKind::Target(target_item) = kind {
                            set.insert(target_item);
                        }
                    }
                    if set.is_empty() {
                        None
                    } else {
                        let target_cands = (set.len() + self.n_negatives).min(n_items);
                        let mut tries = 0usize;
                        while set.len() < target_cands && tries < self.n_negatives * 4 {
                            set.insert(rng.next_usize(n_items));
                            tries += 1;
                        }
                        let mut cands: Vec<usize> = set.into_iter().collect();
                        cands.sort_unstable();
                        Some(cands)
                    }
                } else {
                    None
                };

                for &(s_idx, pos, kind) in chunk {
                    let seq = &sequences[s_idx];
                    let start = pos.saturating_sub(self.max_seq);

                    // Build [BOS, tok_{start}, ..., tok_{pos-1}] with UNK dropout (covers target + aux tokens).
                    tokens.clear();
                    tokens.push(BOS_TOKEN);
                    for &it in &seq[start..pos] {
                        let tok =
                            if it >= n_vocab || (self.unknown_dropout > 0.0 && rng.next_f32() < self.unknown_dropout) {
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
                    let row_ctx = contexts.and_then(|cs| cs.get(s_idx)).map(Vec::as_slice).unwrap_or(&[]);
                    for (slot, cid_out) in ctx_ids.iter_mut().enumerate() {
                        let slot_max = if slot == 0 {
                            slot0_size
                        } else {
                            extra_slot_sizes[slot - 1]
                        };
                        let raw_c = row_ctx.get(slot).copied().unwrap_or(0);
                        *cid_out = if raw_c > 0
                            && raw_c <= slot_max
                            && !(self.context_dropout > 0.0 && rng.next_f32() < self.context_dropout)
                        {
                            raw_c
                        } else {
                            0
                        };
                    }

                    model.forward_cache_into(&tokens, user_id, &ctx_ids, &mut cache);
                    let h_last_off = tokens.len() * d;
                    let h_last = &cache.h_states[h_last_off..h_last_off + d];

                    d_h.fill(0.0);
                    if let TrainExampleKind::Target(target_item) = kind {
                        if let Some(cands) = batch_candidates.as_ref() {
                            logits.clear();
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
                                axpy(p, w_row, &mut d_h);
                                axpy(p, h_last, g_row);
                            }
                        } else {
                            logits.clear();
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
                                axpy(p, w_row, &mut d_h);
                                axpy(p, h_last, g_row);
                            }
                        }
                    }

                    if self.predict_end {
                        let y_end = match kind {
                            TrainExampleKind::Target(_) => 0.0f32,
                            TrainExampleKind::EosOnly { is_end } => {
                                if is_end {
                                    1.0f32
                                } else {
                                    0.0f32
                                }
                            }
                        };
                        let z = dot(&model.w_eos, h_last) + model.b_eos;
                        let p = sigmoid(z);
                        batch_loss += -((y_end * p.max(1e-12).ln()) + (1.0 - y_end) * (1.0 - p).max(1e-12).ln()) as f64;
                        let dz = p - y_end;
                        grads.b_eos += dz;
                        axpy(dz, h_last, &mut grads.w_eos);
                        axpy(dz, &model.w_eos, &mut d_h);
                    }

                    model.backward_cache_with_scratch(
                        &tokens,
                        user_id,
                        &ctx_ids,
                        &cache,
                        &mut d_h,
                        &mut d_h_prev,
                        &mut d_x,
                        &mut grads,
                        &mut touched_items,
                        &mut touched_users,
                        &mut touched_contexts,
                        &mut touched_extra,
                    );
                }

                if all_items_touched {
                    for item in 0..n_items {
                        touched_items.insert(item + SPECIAL_TOKENS);
                    }
                }
                let inv_batch = 1.0 / (chunk.len() as f32);
                grads.scale_touched(
                    inv_batch,
                    d,
                    &touched_items,
                    &touched_users,
                    &touched_contexts,
                    &touched_extra,
                );
                if self.max_grad_norm > 0.0 {
                    grads.clip_l2(
                        self.max_grad_norm,
                        d,
                        &touched_items,
                        &touched_users,
                        &touched_contexts,
                        &touched_extra,
                    );
                }
                opt.step_adamw(
                    &mut model,
                    &grads,
                    self.learning_rate,
                    self.weight_decay,
                    &touched_items,
                    &touched_users,
                    &touched_contexts,
                    &touched_extra,
                );
                // Keep PAD token row, unknown user row, and extra-slot row 0 strictly zero.
                model.item_emb[0..d].fill(0.0);
                model.user_emb[0..d].fill(0.0);
                for tbl in &mut model.extra_context_embs {
                    tbl[0..d].fill(0.0);
                }

                prev_items.extend(touched_items.iter().copied());
                prev_users.extend(touched_users.iter().copied());
                prev_contexts.extend(touched_contexts.iter().copied());
                for (pe, te) in prev_extra.iter_mut().zip(touched_extra.iter()) {
                    pe.extend(te.iter().copied());
                }
                epoch_loss += batch_loss;
            }

            let avg_loss = epoch_loss / (examples.len() as f64);
            observer.on_step(epoch + 1, self.epochs, &format!("loss={avg_loss:.4}"));
        }

        Ok(model)
    }
}
