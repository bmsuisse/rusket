//! SASRec — Self-Attentive Sequential Recommendation (pure-Rust safe baseline).
//!
//! Uses causal single-head self-attention, recency-indexed positional encodings
//! (index `0` is the newest context item), optional daily elapsed-time buckets,
//! and numerically stable BPR loss (`log_sigmoid`).
//!
//! All training and inference use zero `unsafe` code and truncate consistently
//! to the **newest** `max_seq` items.

use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::{log_sigmoid, sigmoid, softmax_in_place};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd::dot;
use crate::progress::ProgressObserver;

/// Maximum negative-sampling retries before skipping a sample.
const MAX_NEG_TRIES: usize = 16;

// ─── Layer Norm ─────────────────────────────────────────────────────────────

fn layer_norm(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + 1e-8).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = gamma[i] * ((*v - mean) * inv_std) + beta[i];
    }
}

// ─── Single-head causal dot-product attention ───────────────────────────────

fn causal_attention(
    x: &[f32],
    d: usize,
    seq_len: usize,
    w_q: &[f32],
    w_k: &[f32],
    w_v: &[f32],
) -> Vec<f32> {
    let scale = (d as f32).powf(-0.5);

    let project = |w: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0_f32; seq_len * d];
        for i in 0..seq_len {
            let out_row = &mut out[i * d..(i + 1) * d];
            for k in 0..d {
                let x_ik = x[i * d + k];
                let w_row = &w[k * d..(k + 1) * d];
                for j in 0..d {
                    out_row[j] += x_ik * w_row[j];
                }
            }
        }
        out
    };

    let q = project(w_q);
    let k = project(w_k);
    let v = project(w_v);

    let mut attn = vec![f32::NEG_INFINITY; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..=i {
            attn[i * seq_len + j] =
                dot(&q[i * d..(i + 1) * d], &k[j * d..(j + 1) * d]) * scale;
        }
        softmax_in_place(&mut attn[i * seq_len..i * seq_len + i + 1]);
    }

    let mut out = vec![0.0_f32; seq_len * d];
    for i in 0..seq_len {
        for j in 0..=i {
            let w = attn[i * seq_len + j];
            if w == 0.0 {
                continue;
            }
            for f in 0..d {
                out[i * d + f] += w * v[j * d + f];
            }
        }
    }
    out
}

// ─── 2-layer ReLU FFN ───────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn ffn(
    x: &[f32],
    d: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    h: &mut [f32],
    out: &mut [f32],
) {
    let d_ff = w1.len() / d;
    h[..d_ff].copy_from_slice(&b1[..d_ff]);
    for k in 0..d {
        let x_k = x[k];
        let w1_row = &w1[k * d_ff..(k + 1) * d_ff];
        for j in 0..d_ff {
            h[j] += x_k * w1_row[j];
        }
    }
    for v in &mut h[..d_ff] {
        *v = v.max(0.0);
    }
    out[..d].copy_from_slice(&b2[..d]);
    for k in 0..d_ff {
        let h_k = h[k];
        let w2_row = &w2[k * d..(k + 1) * d];
        for j in 0..d {
            out[j] += h_k * w2_row[j];
        }
    }
}

/// Configuration and trainer for [`SasRecModel`].
#[derive(Debug, Clone)]
pub struct SasRec {
    /// Latent embedding dimension `d`.
    pub factors: usize,
    /// Number of causal Transformer blocks.
    pub n_layers: usize,
    /// Maximum context sequence length (clamped to `>= 1`).
    pub max_seq: usize,
    /// Number of daily elapsed-time buckets (`0` disables time embeddings).
    pub max_time_steps: usize,
    /// Initial learning rate.
    pub learning_rate: f32,
    /// L2 regularization coefficient.
    pub lambda: f32,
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
            max_seq: 50,
            max_time_steps: 0,
            learning_rate: 0.01,
            lambda: 0.001,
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

    /// Set the maximum context sequence length (clamped to `>= 1`).
    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(1);
        self
    }

    /// Set the number of daily elapsed-time buckets (`0` disables time embeddings).
    pub fn with_max_time_steps(mut self, max_time_steps: usize) -> Self {
        self.max_time_steps = max_time_steps;
        self
    }

    /// Set the initial learning rate.
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the L2 regularization coefficient.
    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.lambda = lambda;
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
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(Error::InvalidParameter(
                "learning_rate must be finite and >= 0".into(),
            ));
        }
        if !self.lambda.is_finite() || self.lambda < 0.0 {
            return Err(Error::InvalidParameter(
                "lambda must be finite and >= 0".into(),
            ));
        }

        let n_items = sequences.n_items();
        let n_users = sequences.n_users();
        let d = self.factors;
        let max_seq = self.max_seq.max(1);
        let use_time = self.max_time_steps > 0 && sequences.timestamps().is_some();
        let max_time_steps = if use_time { self.max_time_steps } else { 0 };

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
            max_seq,
            max_time_steps,
            self.seed,
        )?;

        if n_items < 2 || n_users == 0 || self.iterations == 0 {
            return Ok(model);
        }

        let user_seen: Vec<AHashSet<usize>> = (0..n_users)
            .map(|u| {
                sequences
                    .user_items(u)
                    .iter()
                    .map(|&id| id as usize)
                    .collect()
            })
            .collect();

        let mut sr_grad = vec![0.0_f32; d];
        let mut ipos_buf = vec![0.0_f32; d];
        let mut ineg_buf = vec![0.0_f32; d];

        for iter in 0..self.iterations {
            let lr = self.learning_rate / (1.0 + 0.01 * iter as f32);
            let mut total_loss = 0.0_f64;
            let mut n_samples = 0_usize;

            for (u, seen) in user_seen.iter().enumerate().take(n_users) {
                let seq = sequences.user_items(u);
                if seq.len() < 2 {
                    continue;
                }

                // Truncate consistently to the NEWEST max_seq + 1 items (context + target).
                let start = seq.len().saturating_sub(max_seq + 1);
                let window = &seq[start..];
                let ctx = &window[..window.len() - 1];
                let target_pos = window[window.len() - 1] as usize;
                let time_window = sequences.user_timestamps(u).map(|ts| &ts[start..]);

                if seen.len() >= n_items {
                    continue;
                }

                let mut rng = XorShift64::new(
                    self.seed
                        .wrapping_add(iter as u64 * 997)
                        .wrapping_add(u as u64 * 131),
                );
                let mut target_neg = None;
                for _ in 0..MAX_NEG_TRIES {
                    let cand = rng.next_usize(n_items);
                    if cand != target_pos && !seen.contains(&cand) {
                        target_neg = Some(cand);
                        break;
                    }
                }
                let Some(target_neg) = target_neg else {
                    continue;
                };

                let seq_repr = model.forward_last(ctx, time_window);

                let pos_off = target_pos * d;
                let neg_off = target_neg * d;
                ipos_buf.copy_from_slice(&model.item_emb[pos_off..pos_off + d]);
                ineg_buf.copy_from_slice(&model.item_emb[neg_off..neg_off + d]);

                let s_pos = dot(&seq_repr, &ipos_buf);
                let s_neg = dot(&seq_repr, &ineg_buf);
                let diff = s_pos - s_neg;

                // Overflow-safe BPR loss and gradient.
                let loss = (-log_sigmoid(diff)) as f64;
                let sigmoid_neg = sigmoid(-diff);
                total_loss += loss;
                n_samples += 1;

                // Compute last context item's elapsed time bucket (matches forward_last).
                let last_time_bucket = if max_time_steps > 0 {
                    time_window.map(|tw| {
                        let t_current = tw[tw.len() - 1];
                        let t_past = tw[ctx.len() - 1];
                        let time_diff = (t_current - t_past).max(0);
                        let days_diff = (time_diff as f64 / 86_400.0).floor() as usize;
                        days_diff.min(max_time_steps - 1)
                    })
                } else {
                    None
                };

                for f in 0..d {
                    let gr_pos = -sigmoid_neg * seq_repr[f];
                    let gr_neg = sigmoid_neg * seq_repr[f];
                    let ip = ipos_buf[f];
                    let ine = ineg_buf[f];
                    sr_grad[f] = -sigmoid_neg * (ip - ine);

                    model.item_emb[pos_off + f] = ip - lr * (gr_pos + self.lambda * ip);
                    model.item_emb[neg_off + f] = ine - lr * (gr_neg + self.lambda * ine);
                }

                // Recency-indexed pos_emb: index 0 is the newest context item.
                for f in 0..d {
                    model.pos_emb[f] -= lr * sr_grad[f];
                    if let Some(tb) = last_time_bucket {
                        model.time_emb[tb * d + f] -= lr * sr_grad[f];
                    }
                }
            }

            if let Some(obs) = progress {
                let avg_loss = total_loss / n_samples.max(1) as f64;
                obs.on_step(
                    iter + 1,
                    self.iterations,
                    &format!("SASRec epoch {}/{} loss={avg_loss:.4}", iter + 1, self.iterations),
                );
            }
        }

        Ok(model)
    }
}

/// Fitted SASRec sequential recommendation model.
#[derive(Debug, Clone)]
pub struct SasRecModel {
    n_items: usize,
    d: usize,
    n_layers: usize,
    max_seq: usize,
    max_time_steps: usize,
    item_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    time_emb: Vec<f32>,
    wq: Vec<Vec<f32>>,
    wk: Vec<Vec<f32>>,
    wv: Vec<Vec<f32>>,
    ffn_w1: Vec<Vec<f32>>,
    ffn_b1: Vec<Vec<f32>>,
    ffn_w2: Vec<Vec<f32>>,
    ffn_b2: Vec<Vec<f32>>,
    ln1_g: Vec<Vec<f32>>,
    ln1_b: Vec<Vec<f32>>,
    ln2_g: Vec<Vec<f32>>,
    ln2_b: Vec<Vec<f32>>,
}

impl SasRecModel {
    fn init(
        n_items: usize,
        d: usize,
        n_layers: usize,
        max_seq: usize,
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

        let mut rng_seed = seed;
        let mut mk = |n: usize, bump: u64| {
            rng_seed = rng_seed.wrapping_add(bump);
            randn_vec(n, scale, rng_seed)
        };

        let item_emb = mk(item_len, 1);
        let pos_emb = mk(pos_len, 2);
        let time_emb = if max_time_steps > 0 {
            mk(time_len, 3)
        } else {
            Vec::new()
        };

        let mut wq = Vec::with_capacity(n_layers);
        let mut wk = Vec::with_capacity(n_layers);
        let mut wv = Vec::with_capacity(n_layers);
        let mut ffn_w1 = Vec::with_capacity(n_layers);
        let mut ffn_b1 = Vec::with_capacity(n_layers);
        let mut ffn_w2 = Vec::with_capacity(n_layers);
        let mut ffn_b2 = Vec::with_capacity(n_layers);
        let mut ln1_g = Vec::with_capacity(n_layers);
        let mut ln1_b = Vec::with_capacity(n_layers);
        let mut ln2_g = Vec::with_capacity(n_layers);
        let mut ln2_b = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let b = (l as u64 + 1) * 10;
            wq.push(mk(d * d, b + 3));
            wk.push(mk(d * d, b + 4));
            wv.push(mk(d * d, b + 5));
            ffn_w1.push(mk(d * d_ff, b + 6));
            ffn_b1.push(vec![0.0_f32; d_ff]);
            ffn_w2.push(mk(d_ff * d, b + 7));
            ffn_b2.push(vec![0.0_f32; d]);
            ln1_g.push(vec![1.0_f32; d]);
            ln1_b.push(vec![0.0_f32; d]);
            ln2_g.push(vec![1.0_f32; d]);
            ln2_b.push(vec![0.0_f32; d]);
        }

        Ok(Self {
            n_items,
            d,
            n_layers,
            max_seq,
            max_time_steps,
            item_emb,
            pos_emb,
            time_emb,
            wq,
            wk,
            wv,
            ffn_w1,
            ffn_b1,
            ffn_w2,
            ffn_b2,
            ln1_g,
            ln1_b,
            ln2_g,
            ln2_b,
        })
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

    /// Run causal forward pass on `ctx` (truncated to the newest `max_seq` items)
    /// and return the final hidden state.
    ///
    /// `time_window`, when provided, has length `ctx.len() + 1` during training
    /// (last element is the target timestamp) or `ctx.len()` during inference
    /// (last element is the latest observed timestamp).
    fn forward_last(&self, ctx: &[i32], time_window: Option<&[i64]>) -> Vec<f32> {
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
            let rev_pos = seq_len - 1 - pos; // 0 = newest, seq_len - 1 = oldest

            let time_bucket = if self.max_time_steps > 0 {
                time_window.and_then(|tw| {
                    if tw.is_empty() {
                        return None;
                    }
                    let t_current = tw[tw.len() - 1];
                    let ts_idx = (start + pos).min(tw.len() - 1);
                    let t_past = tw[ts_idx];
                    let time_diff = (t_current - t_past).max(0);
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

        for l in 0..self.n_layers {
            let attn_out = causal_attention(&h, d, seq_len, &self.wq[l], &self.wk[l], &self.wv[l]);
            let mut h2 = vec![0.0_f32; seq_len * d];
            for i in 0..seq_len {
                let row = &mut h2[i * d..(i + 1) * d];
                for f in 0..d {
                    row[f] = h[i * d + f] + attn_out[i * d + f];
                }
                layer_norm(row, &self.ln1_g[l], &self.ln1_b[l]);
            }

            let d_ff = self.ffn_w1[l].len() / d;
            let mut h_scratch = vec![0.0_f32; d_ff];
            let mut ffn_scratch = vec![0.0_f32; d];
            let mut h3 = vec![0.0_f32; seq_len * d];
            for i in 0..seq_len {
                ffn(
                    &h2[i * d..(i + 1) * d],
                    d,
                    &self.ffn_w1[l],
                    &self.ffn_b1[l],
                    &self.ffn_w2[l],
                    &self.ffn_b2[l],
                    &mut h_scratch,
                    &mut ffn_scratch,
                );
                let row = &mut h3[i * d..(i + 1) * d];
                for f in 0..d {
                    row[f] = h2[i * d + f] + ffn_scratch[f];
                }
                layer_norm(row, &self.ln2_g[l], &self.ln2_b[l]);
            }
            h = h3;
        }

        h[(seq_len - 1) * d..seq_len * d].to_vec()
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
            let repr = self.forward_last(seq, ts);
            let d = self.d;

            let mut scores = Vec::with_capacity(self.n_items);
            for item in 0..self.n_items {
                scores.push(dot(&self.item_emb[item * d..(item + 1) * d], &repr));
            }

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

    fn sample_sequences() -> Sequences {
        let indptr = vec![0, 4, 8, 13];
        let items = vec![0, 1, 2, 3, 1, 2, 3, 4, 0, 2, 4, 5, 1];
        Sequences::new(indptr, items, None, 3, 6).expect("valid sequences")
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
}
