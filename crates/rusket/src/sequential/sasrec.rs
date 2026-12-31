//! gSASRec — Generalized Self-Attentive Sequential Recommendation.
//!
//! Upgrades SASRec to **gSASRec** (Petrov & Macdonald, RecSys 2023) using:
//! - Shared pure-Rust Pre-LN multi-head causal [`TransformerBlock`] stack with
//!   exact analytical backpropagation and [`AdamW`] optimization.
//! - Training over **all** causal prefix positions (`t = 0..len-2`) simultaneously.
//! - Calibrated **gBCE** (Generalized Binary Cross-Entropy) multi-negative loss.
//! - Full Transformer forward pass at inference using persisted layer weights and
//!   final [`LayerNorm`].
//!
//! Zero `unsafe` code; truncates consistently to the **newest** `max_seq` items.

use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd::dot;
use crate::progress::ProgressObserver;

use super::transformer::{Activation, AdamW, LayerNorm, SparseEmbAdam, TransformerBlock, gbce_loss_and_grad};

/// Maximum negative-sampling retries per negative slot before giving up.
const MAX_NEG_TRIES: usize = 8;

/// Configuration and trainer for [`SasRecModel`] (gSASRec).
#[derive(Debug, Clone)]
pub struct SasRec {
    /// Latent embedding dimension `d`.
    pub factors: usize,
    /// Number of causal Transformer blocks.
    pub n_layers: usize,
    /// Number of attention heads (must divide `factors`).
    pub n_heads: usize,
    /// Maximum context sequence length (clamped to `>= 1`).
    pub max_seq: usize,
    /// Dropout probability in `[0.0, 1.0)`.
    pub dropout: f32,
    /// Number of daily elapsed-time buckets (`0` disables time embeddings).
    pub max_time_steps: usize,
    /// Initial AdamW learning rate.
    pub learning_rate: f32,
    /// Legacy L2 regularization coefficient (used when `weight_decay` is not explicitly set).
    pub lambda: f32,
    /// Decoupled AdamW weight decay coefficient.
    pub weight_decay: f32,
    lambda_explicit: bool,
    weight_decay_explicit: bool,
    /// Number of negative samples per positive position for gBCE loss.
    pub n_negatives: usize,
    /// gBCE calibration parameter `t` in `[0.0, 1.0]`.
    pub gbce_t: f32,
    /// Number of training epochs.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SasRec {
    fn default() -> Self {
        Self {
            factors: 32,
            n_layers: 1,
            n_heads: 1,
            max_seq: 50,
            dropout: 0.0,
            max_time_steps: 0,
            learning_rate: 0.005,
            lambda: 0.001,
            weight_decay: 0.0001,
            lambda_explicit: false,
            weight_decay_explicit: false,
            n_negatives: 16,
            gbce_t: 0.75,
            iterations: 20,
            seed: 42,
        }
    }
}

impl SasRec {
    /// Create a new [`SasRec`] configuration with the given embedding dimension.
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    /// Set the number of Transformer blocks.
    pub fn with_n_layers(mut self, n_layers: usize) -> Self {
        self.n_layers = n_layers;
        self
    }

    /// Set the number of attention heads (must divide `factors`).
    pub fn with_n_heads(mut self, n_heads: usize) -> Self {
        self.n_heads = n_heads;
        self
    }

    /// Set the maximum context sequence length (clamped to `>= 1`).
    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(1);
        self
    }

    /// Set the dropout probability in `[0.0, 1.0)`.
    pub fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    /// Set the number of daily elapsed-time buckets (`0` disables time embeddings).
    pub fn with_max_time_steps(mut self, max_time_steps: usize) -> Self {
        self.max_time_steps = max_time_steps;
        self
    }

    /// Set the initial AdamW learning rate.
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the L2 regularization coefficient.
    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.lambda = lambda;
        self.lambda_explicit = true;
        self
    }

    /// Set the decoupled AdamW weight decay coefficient.
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self.weight_decay_explicit = true;
        self
    }

    /// Set the number of negative samples per positive target position.
    pub fn with_n_negatives(mut self, n_negatives: usize) -> Self {
        self.n_negatives = n_negatives.max(1);
        self
    }

    /// Set the gBCE calibration parameter `t` in `[0.0, 1.0]`.
    pub fn with_gbce_t(mut self, gbce_t: f32) -> Self {
        self.gbce_t = gbce_t;
        self
    }

    /// Set the number of training epochs.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit a [`SasRecModel`] on validated user interaction sequences.
    pub fn fit(&self, sequences: &Sequences) -> Result<SasRecModel> {
        self.fit_with_progress(sequences, None)
    }

    /// Fit a [`SasRecModel`] with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        sequences: &Sequences,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<SasRecModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be >= 1".into()));
        }
        if self.n_heads == 0 || !self.factors.is_multiple_of(self.n_heads) {
            return Err(Error::InvalidParameter(
                "n_heads must be >= 1 and divide factors evenly".into(),
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::InvalidParameter(
                "dropout must be finite and in [0.0, 1.0)".into(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and >= 0".into()));
        }
        if !self.lambda.is_finite() || self.lambda < 0.0 {
            return Err(Error::InvalidParameter("lambda must be finite and >= 0".into()));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::InvalidParameter("weight_decay must be finite and >= 0".into()));
        }
        if !self.gbce_t.is_finite() || !(0.0..=1.0).contains(&self.gbce_t) {
            return Err(Error::InvalidParameter(
                "gbce_t must be finite and in [0.0, 1.0]".into(),
            ));
        }

        let n_items = sequences.n_items();
        let n_users = sequences.n_users();
        let d = self.factors;
        let max_seq = self.max_seq.max(1);
        let use_time = self.max_time_steps > 0 && sequences.timestamps().is_some();
        let max_time_steps = if use_time { self.max_time_steps } else { 0 };
        let eff_wd = if self.weight_decay_explicit {
            self.weight_decay
        } else if self.lambda_explicit {
            self.lambda
        } else {
            self.weight_decay
        };

        for &item in sequences.items() {
            if item < 0 || (item as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "sequence item ID {item} out of bounds for n_items={n_items}"
                )));
            }
        }

        let mut model = SasRecModel::init(
            n_items,
            d,
            self.n_layers,
            self.n_heads,
            max_seq,
            self.dropout,
            max_time_steps,
            self.seed,
        )?;

        if n_items < 2 || n_users == 0 || self.iterations == 0 {
            return Ok(model);
        }

        let user_seen: Vec<AHashSet<usize>> = (0..n_users)
            .map(|u| sequences.user_items(u).iter().map(|&id| id as usize).collect())
            .collect();

        let opt = AdamW::new(eff_wd);
        let mut item_state = SparseEmbAdam::new(n_items, d);
        let mut pos_state = SparseEmbAdam::new(max_seq, d);
        let mut time_state = SparseEmbAdam::new(max_time_steps, d);
        let mut layer_states: Vec<_> = model.layers.iter().map(|l| l.init_adam_state()).collect();
        let mut final_ln_state = model.final_ln.init_adam_state();

        let mut item_grads = vec![0.0_f32; model.item_emb.len()];
        let mut pos_grads = vec![0.0_f32; model.pos_emb.len()];
        let mut time_grads = vec![0.0_f32; model.time_emb.len()];
        let mut layer_grads: Vec<_> = model.layers.iter().map(|l| l.zero_grads()).collect();
        let mut final_ln_grads = model.final_ln.zero_grads();

        let n_neg_cap = self.n_negatives.max(1).min(n_items - 1);
        let mut neg_ids = Vec::with_capacity(n_neg_cap);
        let mut neg_logits = Vec::with_capacity(n_neg_cap);
        let mut d_neg_logits = vec![0.0_f32; n_neg_cap];
        let mut step = 0_u64;

        for iter in 0..self.iterations {
            let lr = self.learning_rate / (1.0 + 0.01 * iter as f32);
            let mut total_loss = 0.0_f64;
            let mut n_samples = 0_usize;

            for (u, seen) in user_seen.iter().enumerate().take(n_users) {
                let seq = sequences.user_items(u);
                if seq.len() < 2 || seen.len() >= n_items {
                    continue;
                }

                // Truncate consistently to the NEWEST max_seq + 1 items (context + target).
                let start = seq.len().saturating_sub(max_seq + 1);
                let window = &seq[start..];
                let ctx = &window[..window.len() - 1];
                let targets = &window[1..];
                let seq_len = ctx.len();
                let time_window = sequences.user_timestamps(u);

                let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64 * 997).wrapping_add(u as u64 * 131));

                // Build input embeddings for all causal positions t = 0..seq_len.
                let mut h = vec![0.0_f32; seq_len * d];
                let mut time_buckets = if max_time_steps > 0 {
                    vec![None; seq_len]
                } else {
                    Vec::new()
                };
                for (pos, &raw_item) in ctx.iter().enumerate() {
                    let item = raw_item as usize;
                    item_state.materialize_row(&mut model.item_emb, item);
                    let rev_pos = seq_len - 1 - pos;
                    let tb = if max_time_steps > 0 {
                        let bucket = time_window.and_then(|tw| {
                            if tw.is_empty() {
                                return None;
                            }
                            let abs_pos = start + pos;
                            let ts_idx = abs_pos.min(tw.len() - 1);
                            let time_diff = if abs_pos == 0 {
                                0
                            } else {
                                tw[ts_idx].saturating_sub(tw[(abs_pos - 1).min(tw.len() - 1)]).max(0)
                            };
                            let days_diff = (time_diff as f64 / 86_400.0).floor() as usize;
                            Some(days_diff.min(max_time_steps - 1))
                        });
                        time_buckets[pos] = bucket;
                        bucket
                    } else {
                        None
                    };
                    for f in 0..d {
                        let mut val = model.item_emb[item * d + f] + model.pos_emb[rev_pos * d + f];
                        if let Some(b) = tb {
                            val += model.time_emb[b * d + f];
                        }
                        h[pos * d + f] = val;
                    }
                }

                // Forward through all causal Transformer blocks + final LayerNorm.
                let mut caches = Vec::with_capacity(model.layers.len());
                for layer in &model.layers {
                    let (next_h, cache) = layer.forward_train(&h, seq_len, None, Some(&mut rng));
                    caches.push(cache);
                    h = next_h;
                }
                let (out_h, final_ln_cache) = model.final_ln.forward(&h, seq_len);

                // Compute gBCE multi-negative loss at ALL causal prefix positions t = 0..seq_len.
                let mut d_out_h = vec![0.0_f32; seq_len * d];
                let inv_seq = 1.0 / seq_len as f32;

                for t in 0..seq_len {
                    let target_pos = targets[t] as usize;
                    neg_ids.clear();
                    neg_logits.clear();

                    for _ in 0..n_neg_cap {
                        let mut picked = None;
                        for _ in 0..MAX_NEG_TRIES {
                            let cand = rng.next_usize(n_items);
                            if cand != target_pos && !seen.contains(&cand) && !neg_ids.contains(&cand) {
                                picked = Some(cand);
                                break;
                            }
                        }
                        if let Some(neg) = picked {
                            neg_ids.push(neg);
                        }
                    }
                    if neg_ids.is_empty() {
                        continue;
                    }

                    let repr = &out_h[t * d..(t + 1) * d];
                    let pos_off = target_pos * d;
                    item_state.materialize_row(&mut model.item_emb, target_pos);
                    let s_pos = dot(repr, &model.item_emb[pos_off..pos_off + d]);
                    for &neg in &neg_ids {
                        let neg_off = neg * d;
                        item_state.materialize_row(&mut model.item_emb, neg);
                        neg_logits.push(dot(repr, &model.item_emb[neg_off..neg_off + d]));
                    }

                    let (loss, d_pos_raw) = gbce_loss_and_grad(
                        s_pos,
                        &neg_logits,
                        n_items,
                        self.gbce_t,
                        &mut d_neg_logits[..neg_logits.len()],
                    );
                    total_loss += loss as f64;
                    n_samples += 1;

                    let d_pos = d_pos_raw * inv_seq;
                    let d_repr = &mut d_out_h[t * d..(t + 1) * d];
                    item_state.mark_touched(target_pos);
                    for f in 0..d {
                        let ip = model.item_emb[pos_off + f];
                        item_grads[pos_off + f] += d_pos * repr[f];
                        d_repr[f] += d_pos * ip;
                    }
                    for (j, &neg) in neg_ids.iter().enumerate() {
                        let d_neg = d_neg_logits[j] * inv_seq;
                        let neg_off = neg * d;
                        item_state.mark_touched(neg);
                        for f in 0..d {
                            let ine = model.item_emb[neg_off + f];
                            item_grads[neg_off + f] += d_neg * repr[f];
                            d_repr[f] += d_neg * ine;
                        }
                    }
                }

                // Exact backward pass through final LayerNorm and all Transformer blocks.
                let mut d_h = model
                    .final_ln
                    .backward(&d_out_h, &final_ln_cache, seq_len, &mut final_ln_grads);
                for l in (0..model.layers.len()).rev() {
                    d_h = model.layers[l].backward(&d_h, &caches[l], &mut layer_grads[l]);
                }

                // Scatter gradients back into item_emb, pos_emb, and optional time_emb.
                for (pos, &raw_item) in ctx.iter().enumerate() {
                    let item = raw_item as usize;
                    let rev_pos = seq_len - 1 - pos;
                    let dh_row = &d_h[pos * d..(pos + 1) * d];
                    let tb = if max_time_steps > 0 { time_buckets[pos] } else { None };
                    item_state.mark_touched(item);
                    pos_state.mark_touched(rev_pos);
                    if let Some(b) = tb {
                        time_state.mark_touched(b);
                    }
                    for f in 0..d {
                        let g = dh_row[f];
                        item_grads[item * d + f] += g;
                        pos_grads[rev_pos * d + f] += g;
                        if let Some(b) = tb {
                            time_grads[b * d + f] += g;
                        }
                    }
                }

                // One AdamW step per sequence (sparse lazy-decay updates for embedding tables).
                step += 1;
                item_state.step_touched(&mut model.item_emb, &mut item_grads, &opt, lr);
                pos_state.step_touched(&mut model.pos_emb, &mut pos_grads, &opt, lr);
                if max_time_steps > 0 {
                    time_state.step_touched(&mut model.time_emb, &mut time_grads, &opt, lr);
                }

                model
                    .final_ln
                    .apply_adamw(&mut final_ln_grads, &mut final_ln_state, &opt, lr, step);
                for l in 0..model.layers.len() {
                    model.layers[l].apply_adamw(&mut layer_grads[l], &mut layer_states[l], &opt, lr, step);
                }
            }

            if let Some(obs) = progress {
                let avg_loss = total_loss / n_samples.max(1) as f64;
                obs.on_step(
                    iter + 1,
                    self.iterations,
                    &format!("gSASRec epoch {}/{} loss={avg_loss:.4}", iter + 1, self.iterations),
                );
            }
        }

        item_state.flush_decay(&mut model.item_emb);
        pos_state.flush_decay(&mut model.pos_emb);
        if max_time_steps > 0 {
            time_state.flush_decay(&mut model.time_emb);
        }

        Ok(model)
    }
}

/// Fitted gSASRec sequential recommendation model with persisted Transformer weights.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SasRecModel {
    n_items: usize,
    d: usize,
    n_heads: usize,
    max_seq: usize,
    max_time_steps: usize,
    item_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    time_emb: Vec<f32>,
    layers: Vec<TransformerBlock>,
    final_ln: LayerNorm,
}

impl SasRecModel {
    #[allow(clippy::too_many_arguments)]
    fn init(
        n_items: usize,
        d: usize,
        n_layers: usize,
        n_heads: usize,
        max_seq: usize,
        dropout: f32,
        max_time_steps: usize,
        seed: u64,
    ) -> Result<Self> {
        let scale = (1.0 / d as f32).sqrt();
        let d_ff = d
            .checked_mul(4)
            .ok_or_else(|| Error::CapacityExceeded("ffn hidden dim overflow".into()))?;
        let item_len = n_items
            .checked_mul(d)
            .ok_or_else(|| Error::CapacityExceeded("item_emb size overflow".into()))?;
        let pos_len = max_seq
            .checked_mul(d)
            .ok_or_else(|| Error::CapacityExceeded("pos_emb size overflow".into()))?;
        let time_len = max_time_steps
            .checked_mul(d)
            .ok_or_else(|| Error::CapacityExceeded("time_emb size overflow".into()))?;

        let item_emb = randn_vec(item_len, scale, seed.wrapping_add(1));
        let pos_emb = randn_vec(pos_len, scale, seed.wrapping_add(2));
        let time_emb = if max_time_steps > 0 {
            randn_vec(time_len, scale, seed.wrapping_add(3))
        } else {
            Vec::new()
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(TransformerBlock::new(
                d,
                n_heads,
                d_ff,
                Activation::Relu,
                true,
                dropout,
                seed.wrapping_add((l as u64 + 1) * 100),
            ));
        }

        Ok(Self {
            n_items,
            d,
            n_heads,
            max_seq,
            max_time_steps,
            item_emb,
            pos_emb,
            time_emb,
            layers,
            final_ln: LayerNorm::new(d),
        })
    }

    /// Validate deserialized model dimensions and buffer lengths before inference.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.d == 0 || self.n_heads == 0 || !self.d.is_multiple_of(self.n_heads) {
            return Err(format!(
                "invalid SasRecModel dims: d={}, n_heads={}",
                self.d, self.n_heads
            ));
        }
        if self.max_seq == 0 {
            return Err("SasRecModel max_seq must be > 0".into());
        }
        let item_len = self.n_items.checked_mul(self.d).ok_or("item_emb size overflow")?;
        if self.item_emb.len() != item_len {
            return Err(format!(
                "SasRecModel item_emb len {} != expected {item_len}",
                self.item_emb.len()
            ));
        }
        let pos_len = self.max_seq.checked_mul(self.d).ok_or("pos_emb size overflow")?;
        if self.pos_emb.len() != pos_len {
            return Err(format!(
                "SasRecModel pos_emb len {} != expected {pos_len}",
                self.pos_emb.len()
            ));
        }
        let time_len = self
            .max_time_steps
            .checked_mul(self.d)
            .ok_or("time_emb size overflow")?;
        if self.time_emb.len() != time_len {
            return Err(format!(
                "SasRecModel time_emb len {} != expected {time_len}",
                self.time_emb.len()
            ));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer
                .validate(self.d, self.n_heads)
                .map_err(|e| format!("SasRecModel layer {i}: {e}"))?;
        }
        self.final_ln.validate(self.d, "SasRecModel final_ln")?;
        Ok(())
    }

    /// Number of catalog items.
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Embedding dimensionality.
    #[inline]
    pub fn factors(&self) -> usize {
        self.d
    }

    /// Number of attention heads per Transformer block.
    #[inline]
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Maximum sequence length used during training and inference.
    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of daily elapsed-time buckets (`0` when disabled).
    #[inline]
    pub fn max_time_steps(&self) -> usize {
        self.max_time_steps
    }

    /// Flat item embedding table of shape `(n_items, factors)`.
    #[inline]
    pub fn item_embeddings(&self) -> &[f32] {
        &self.item_emb
    }

    /// Flat recency-indexed positional embeddings of shape `(max_seq, factors)`.
    #[inline]
    pub fn position_embeddings(&self) -> &[f32] {
        &self.pos_emb
    }

    /// Flat elapsed-time embeddings of shape `(max_time_steps, factors)` if enabled.
    #[inline]
    pub fn time_embeddings(&self) -> Option<&[f32]> {
        if self.time_emb.is_empty() {
            None
        } else {
            Some(&self.time_emb)
        }
    }

    /// Persisted causal Transformer encoder blocks.
    #[inline]
    pub fn layers(&self) -> &[TransformerBlock] {
        &self.layers
    }

    /// Final output [`LayerNorm`] applied after the Transformer stack.
    #[inline]
    pub fn final_ln(&self) -> &LayerNorm {
        &self.final_ln
    }

    /// Run exact causal Transformer forward pass on `ctx` (truncated to newest `max_seq`
    /// items) and return the final position hidden state.
    pub fn forward_last(&self, ctx: &[i32], time_window: Option<&[i64]>) -> Vec<f32> {
        let d = self.d;
        let start = ctx.len().saturating_sub(self.max_seq);
        let cut = &ctx[start..];
        let seq_len = cut.len();
        if seq_len == 0 {
            return vec![0.0_f32; d];
        }

        let mut h = vec![0.0_f32; seq_len * d];
        for (pos, &raw_item) in cut.iter().enumerate() {
            let item = raw_item as usize;
            if item >= self.n_items || raw_item < 0 {
                continue;
            }
            let rev_pos = seq_len - 1 - pos;

            let time_bucket = if self.max_time_steps > 0 {
                time_window.and_then(|tw| {
                    if tw.is_empty() {
                        return None;
                    }
                    let abs_pos = start + pos;
                    let ts_idx = abs_pos.min(tw.len() - 1);
                    let time_diff = if abs_pos == 0 {
                        0
                    } else {
                        tw[ts_idx].saturating_sub(tw[(abs_pos - 1).min(tw.len() - 1)]).max(0)
                    };
                    let days_diff = (time_diff as f64 / 86_400.0).floor() as usize;
                    Some(days_diff.min(self.max_time_steps - 1))
                })
            } else {
                None
            };

            for f in 0..d {
                let mut val = self.item_emb[item * d + f] + self.pos_emb[rev_pos * d + f];
                if let Some(tb) = time_bucket {
                    val += self.time_emb[tb * d + f];
                }
                h[pos * d + f] = val;
            }
        }

        for layer in &self.layers {
            h = layer.forward_eval(&h, seq_len, None);
        }

        let mut last = h[(seq_len - 1) * d..seq_len * d].to_vec();
        self.final_ln.forward_row_in_place(&mut last);
        last
    }

    /// Predict next-item scores for a single sequence using the full causal Transformer.
    pub fn predict_next_sequence(&self, seq: &[i32], timestamps: Option<&[i64]>) -> Vec<f32> {
        let repr = self.forward_last(seq, timestamps);
        let d = self.d;
        let mut scores = Vec::with_capacity(self.n_items);
        for item in 0..self.n_items {
            scores.push(dot(&self.item_emb[item * d..(item + 1) * d], &repr));
        }
        scores
    }

    /// Generate top-`k` item recommendations for a batch of validated sequences.
    ///
    /// Returns one `(item_ids, scores)` tuple per user sequence in `sequences`.
    /// When `exclude_seen` is `true`, items already present in a user's sequence
    /// are excluded from that user's recommendations.
    pub fn recommend_batch(
        &self,
        sequences: &Sequences,
        k: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        if sequences.n_items() > self.n_items {
            return Err(Error::InvalidShape(format!(
                "sequences n_items ({}) exceeds model n_items ({})",
                sequences.n_items(),
                self.n_items
            )));
        }
        let n_users = sequences.n_users();
        if k == 0 || self.n_items == 0 || n_users == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); n_users]);
        }

        let recommend_one = |u: usize| -> (Vec<i32>, Vec<f32>) {
            let seq = sequences.user_items(u);
            let ts = sequences.user_timestamps(u);
            let scores = self.predict_next_sequence(seq, ts);

            let mut excl_buf;
            let excl = if exclude_seen {
                excl_buf = seq.to_vec();
                excl_buf.sort_unstable();
                excl_buf.dedup();
                Some(excl_buf.as_slice())
            } else {
                None
            };
            top_k_from_scores(&scores, k, excl)
        };

        #[cfg(feature = "parallel")]
        let out: Vec<(Vec<i32>, Vec<f32>)> = (0..n_users).into_par_iter().map(recommend_one).collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<(Vec<i32>, Vec<f32>)> = (0..n_users).map(recommend_one).collect();

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn sample_sequences() -> Sequences {
        let indptr = vec![0, 4, 8, 13];
        let items = vec![0, 1, 2, 3, 1, 2, 3, 4, 0, 2, 4, 5, 1];
        Sequences::new(indptr, items, None, 3, 6).expect("valid sequences")
    }

    struct LossCollector(Mutex<Vec<f64>>);

    impl ProgressObserver for LossCollector {
        fn on_step(&self, _step: usize, _total: usize, message: &str) {
            if let Some(pos) = message.find("loss=")
                && let Ok(val) = message[pos + 5..].trim().parse::<f64>()
            {
                self.0.lock().unwrap().push(val);
            }
        }
    }

    #[test]
    fn rejects_negative_item_ids() {
        let err = Sequences::new(vec![0, 2], vec![-3, 1], None, 1, 5).unwrap_err();
        assert!(matches!(err, Error::InvalidIndex(_)));
    }

    #[test]
    fn deterministic_seeded_training() {
        let seqs = sample_sequences();
        let cfg = SasRec::new(8)
            .with_n_layers(1)
            .with_n_heads(2)
            .with_max_seq(3)
            .with_iterations(4)
            .with_seed(99);
        let m1 = cfg.fit(&seqs).expect("fit 1");
        let m2 = cfg.fit(&seqs).expect("fit 2");
        assert_eq!(m1.item_embeddings(), m2.item_embeddings());
        assert_eq!(m1.position_embeddings(), m2.position_embeddings());
    }

    #[test]
    fn recommends_non_empty_finite_and_excludes_seen() {
        let seqs = sample_sequences();
        let model = SasRec::new(8)
            .with_max_seq(3)
            .with_iterations(5)
            .with_seed(11)
            .fit(&seqs)
            .expect("fit");
        let recs = model.recommend_batch(&seqs, 2, true).expect("recommend");
        assert_eq!(recs.len(), seqs.n_users());
        for (u, (ids, scores)) in recs.iter().enumerate() {
            let seen = seqs.user_items(u);
            assert!(!ids.is_empty());
            assert_eq!(ids.len(), scores.len());
            assert!(scores.iter().all(|s| s.is_finite()));
            for &id in ids {
                assert!(!seen.contains(&id), "user {u} got seen item {id}");
            }
        }
    }

    #[test]
    fn handles_zero_items_and_clamps_max_seq() {
        let empty = Sequences::new(vec![0, 0], vec![], None, 1, 0).expect("valid empty");
        let model = SasRec::new(4)
            .with_max_seq(0)
            .with_iterations(2)
            .fit(&empty)
            .expect("fit");
        assert_eq!(model.max_seq(), 1);
        let recs = model.recommend_batch(&empty, 5, true).expect("recommend");
        assert_eq!(recs, vec![(vec![], vec![])]);
    }

    #[test]
    fn sequential_order_sensitivity_and_loss_decreases() {
        let seqs = sample_sequences();
        let obs = LossCollector(Mutex::new(Vec::new()));
        let model = SasRec::new(8)
            .with_n_layers(2)
            .with_n_heads(2)
            .with_max_seq(5)
            .with_n_negatives(4)
            .with_learning_rate(0.01)
            .with_iterations(15)
            .with_seed(7)
            .fit_with_progress(&seqs, Some(&obs))
            .expect("fit");

        let s_ab = model.predict_next_sequence(&[0, 1], None);
        let s_ba = model.predict_next_sequence(&[1, 0], None);
        let max_diff = s_ab
            .iter()
            .zip(&s_ba)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected [0,1] vs [1,0] to yield different scores, max_diff={max_diff}"
        );

        let losses = obs.0.lock().unwrap();
        assert!(losses.len() == 15);
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "expected gSASRec loss to decrease: first={}, last={}",
            losses.first().unwrap(),
            losses.last().unwrap()
        );
    }

    #[test]
    fn weight_decay_and_lambda_take_effect_and_reject_invalid() {
        let seqs = sample_sequences();
        let m_zero = SasRec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_weight_decay(0.0)
            .with_iterations(5)
            .with_seed(7)
            .fit(&seqs)
            .expect("fit wd=0");
        let m_high = SasRec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_weight_decay(0.5)
            .with_iterations(5)
            .with_seed(7)
            .fit(&seqs)
            .expect("fit wd=0.5");
        let norm_zero: f32 = m_zero.item_embeddings().iter().map(|v| v * v).sum();
        let norm_high: f32 = m_high.item_embeddings().iter().map(|v| v * v).sum();
        assert!(
            norm_zero > norm_high,
            "expected weight_decay=0.0 ({norm_zero}) > weight_decay=0.5 ({norm_high})"
        );

        let m_lam_zero = SasRec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_lambda(0.0)
            .with_iterations(5)
            .with_seed(7)
            .fit(&seqs)
            .expect("fit lambda=0");
        let m_lam_high = SasRec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_lambda(0.5)
            .with_iterations(5)
            .with_seed(7)
            .fit(&seqs)
            .expect("fit lambda=0.5");
        assert_eq!(m_zero.item_embeddings(), m_lam_zero.item_embeddings());
        assert_eq!(m_high.item_embeddings(), m_lam_high.item_embeddings());

        for bad in [-0.1_f32, f32::NAN, f32::INFINITY] {
            assert!(SasRec::new(4).with_weight_decay(bad).fit(&seqs).is_err());
            assert!(SasRec::new(4).with_lambda(bad).fit(&seqs).is_err());
        }
    }
}
