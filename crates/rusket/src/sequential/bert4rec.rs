use ahash::AHashSet;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::simd::axpy;
use crate::progress::ProgressObserver;

use super::transformer::{
    Activation, AdamW, GbceScratch, LayerNorm, SparseEmbAdam, TransformerBlock, recommend_seq_batch, score_catalog_dot,
    validate_seq_transformer_hparams,
};

#[derive(Debug, Clone)]
pub struct Bert4Rec {
    pub factors: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub max_seq: usize,
    pub dropout: f32,
    pub mask_prob: f32,
    pub learning_rate: f32,
    pub lambda: f32,
    pub weight_decay: f32,
    lambda_set: bool,
    weight_decay_set: bool,
    pub n_negatives: usize,
    pub gbce_t: f32,
    pub iterations: usize,
    pub seed: u64,
}

impl Default for Bert4Rec {
    fn default() -> Self {
        Self {
            factors: 32,
            n_layers: 1,
            n_heads: 1,
            max_seq: 50,
            dropout: 0.0,
            mask_prob: 0.2,
            learning_rate: 0.005,
            lambda: 0.001,
            weight_decay: 0.0001,
            lambda_set: false,
            weight_decay_set: false,
            n_negatives: 16,
            gbce_t: 0.75,
            iterations: 20,
            seed: 42,
        }
    }
}

impl Bert4Rec {
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    pub fn with_n_layers(mut self, n_layers: usize) -> Self {
        self.n_layers = n_layers;
        self
    }

    pub fn with_n_heads(mut self, n_heads: usize) -> Self {
        self.n_heads = n_heads;
        self
    }

    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(1);
        self
    }

    pub fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    pub fn with_mask_prob(mut self, mask_prob: f32) -> Self {
        self.mask_prob = mask_prob;
        self
    }

    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.lambda = lambda;
        self.lambda_set = true;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self.weight_decay_set = true;
        self
    }

    pub fn with_n_negatives(mut self, n_negatives: usize) -> Self {
        self.n_negatives = n_negatives.max(1);
        self
    }

    pub fn with_gbce_t(mut self, gbce_t: f32) -> Self {
        self.gbce_t = gbce_t;
        self
    }

    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, sequences: &Sequences) -> Result<Bert4RecModel> {
        self.fit_with_progress(sequences, None)
    }

    pub fn fit_with_progress(
        &self,
        sequences: &Sequences,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<Bert4RecModel> {
        validate_seq_transformer_hparams(
            self.factors,
            self.n_heads,
            self.dropout,
            self.learning_rate,
            self.lambda,
            self.weight_decay,
            self.gbce_t,
            sequences,
        )?;
        if !self.mask_prob.is_finite() || !(0.0..=1.0).contains(&self.mask_prob) {
            return Err(Error::InvalidParameter(
                "mask_prob must be finite and in [0.0, 1.0]".into(),
            ));
        }

        let n_items = sequences.n_items();
        let n_users = sequences.n_users();
        let d = self.factors;
        let max_seq = self.max_seq.max(1);
        let mask_tok = n_items;
        let eff_wd = if self.weight_decay_set {
            self.weight_decay
        } else if self.lambda_set {
            self.lambda
        } else {
            self.weight_decay
        };

        let mut model = Bert4RecModel::init(
            n_items,
            d,
            self.n_layers,
            self.n_heads,
            max_seq,
            self.dropout,
            self.seed,
        )?;

        if n_items < 2 || n_users == 0 || self.iterations == 0 {
            return Ok(model);
        }

        let user_seen: Vec<AHashSet<usize>> = (0..n_users)
            .map(|u| sequences.user_items(u).iter().map(|&id| id as usize).collect())
            .collect();

        let opt = AdamW::new(eff_wd);
        let mut item_opt = SparseEmbAdam::new(n_items + 1, d);
        let mut pos_opt = SparseEmbAdam::new(max_seq, d);
        let mut layer_opts: Vec<_> = model.layers.iter().map(TransformerBlock::init_adam_state).collect();
        let mut ln_opt = model.final_ln.init_adam_state();

        let mut item_grads = vec![0.0f32; model.item_emb.len()];
        let mut pos_grads = vec![0.0f32; model.pos_emb.len()];
        let mut layer_grads: Vec<_> = model.layers.iter().map(TransformerBlock::zero_grads).collect();
        let mut ln_grads = model.final_ln.zero_grads();

        let n_neg_cap = self.n_negatives.max(1).min(n_items - 1);
        let mut gbce = GbceScratch::new(n_neg_cap);
        let mut step = 0u64;

        for epoch in 0..self.iterations {
            let lr = self.learning_rate / (1.0 + 0.01 * epoch as f32);
            let mut loss_sum = 0.0f64;
            let mut sample_count = 0usize;

            for (u, seen) in user_seen.iter().enumerate() {
                let seq = sequences.user_items(u);
                if seq.len() < 2 || seen.len() >= n_items {
                    continue;
                }

                let start = seq.len().saturating_sub(max_seq);
                let ctx = &seq[start..];
                let seq_len = ctx.len();
                let mut rng = XorShift64::new(self.seed.wrapping_add(epoch as u64 * 997).wrapping_add(u as u64 * 131));

                let mut masked_tokens = Vec::with_capacity(seq_len);
                let mut masked_targets: Vec<(usize, usize)> = Vec::new();
                for (pos, &raw_item) in ctx.iter().enumerate() {
                    let item = raw_item as usize;
                    if pos + 1 == seq_len || rng.next_f32() < self.mask_prob {
                        masked_tokens.push(mask_tok);
                        masked_targets.push((pos, item));
                    } else {
                        masked_tokens.push(item);
                    }
                }
                if masked_targets.is_empty() {
                    continue;
                }

                let mut h = vec![0.0f32; seq_len * d];
                for (pos, &tok) in masked_tokens.iter().enumerate() {
                    let rev_pos = seq_len - 1 - pos;
                    item_opt.materialize_row(&mut model.item_emb, tok);
                    pos_opt.materialize_row(&mut model.pos_emb, rev_pos);
                    let dst = &mut h[pos * d..(pos + 1) * d];
                    dst.copy_from_slice(&model.item_emb[tok * d..(tok + 1) * d]);
                    axpy(1.0, &model.pos_emb[rev_pos * d..(rev_pos + 1) * d], dst);
                }

                let mut caches = Vec::with_capacity(model.layers.len());
                for layer in &model.layers {
                    let (next_h, cache) = layer.forward_train(&h, seq_len, None, Some(&mut rng));
                    caches.push(cache);
                    h = next_h;
                }
                let (out_h, ln_cache) = model.final_ln.forward(&h, seq_len);

                let mut d_out_h = vec![0.0f32; seq_len * d];
                let inv_targets = 1.0 / masked_targets.len() as f32;
                for &(pos, target) in &masked_targets {
                    if let Some(loss) = gbce.accumulate_target(
                        target,
                        &out_h[pos * d..(pos + 1) * d],
                        &mut d_out_h[pos * d..(pos + 1) * d],
                        seen,
                        n_items,
                        n_neg_cap,
                        self.gbce_t,
                        inv_targets,
                        &mut model.item_emb,
                        &mut item_grads,
                        &mut item_opt,
                        &mut rng,
                    ) {
                        loss_sum += loss as f64;
                        sample_count += 1;
                    }
                }

                let mut d_h = model.final_ln.backward(&d_out_h, &ln_cache, seq_len, &mut ln_grads);
                for l in (0..model.layers.len()).rev() {
                    d_h = model.layers[l].backward(&d_h, &caches[l], &mut layer_grads[l]);
                }

                for (pos, &tok) in masked_tokens.iter().enumerate() {
                    let rev_pos = seq_len - 1 - pos;
                    let dh_row = &d_h[pos * d..(pos + 1) * d];
                    item_opt.mark_touched(tok);
                    pos_opt.mark_touched(rev_pos);
                    axpy(1.0, dh_row, &mut item_grads[tok * d..(tok + 1) * d]);
                    axpy(1.0, dh_row, &mut pos_grads[rev_pos * d..(rev_pos + 1) * d]);
                }

                step += 1;
                item_opt.step_touched(&mut model.item_emb, &mut item_grads, &opt, lr);
                pos_opt.step_touched(&mut model.pos_emb, &mut pos_grads, &opt, lr);
                model.final_ln.apply_adamw(&mut ln_grads, &mut ln_opt, &opt, lr, step);
                for l in 0..model.layers.len() {
                    model.layers[l].apply_adamw(&mut layer_grads[l], &mut layer_opts[l], &opt, lr, step);
                }
            }

            if let Some(obs) = progress {
                let avg = loss_sum / sample_count.max(1) as f64;
                obs.on_step(
                    epoch + 1,
                    self.iterations,
                    &format!("BERT4Rec epoch {}/{} loss={avg:.4}", epoch + 1, self.iterations),
                );
            }
        }

        item_opt.flush_decay(&mut model.item_emb);
        pos_opt.flush_decay(&mut model.pos_emb);
        Ok(model)
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bert4RecModel {
    n_items: usize,
    d: usize,
    n_heads: usize,
    max_seq: usize,
    // Row n_items holds the learned [MASK] embedding.
    item_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    layers: Vec<TransformerBlock>,
    final_ln: LayerNorm,
}

impl Bert4RecModel {
    fn init(
        n_items: usize,
        d: usize,
        n_layers: usize,
        n_heads: usize,
        max_seq: usize,
        dropout: f32,
        seed: u64,
    ) -> Result<Self> {
        let std = (1.0 / d as f32).sqrt();
        let d_ff = d
            .checked_mul(4)
            .ok_or_else(|| Error::CapacityExceeded("ffn hidden dim overflow".into()))?;
        let item_len = n_items
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(d))
            .ok_or_else(|| Error::CapacityExceeded("item_emb size overflow".into()))?;
        let pos_len = max_seq
            .checked_mul(d)
            .ok_or_else(|| Error::CapacityExceeded("pos_emb size overflow".into()))?;

        let layers = (0..n_layers)
            .map(|l| {
                TransformerBlock::new(
                    d,
                    n_heads,
                    d_ff,
                    Activation::Gelu,
                    false,
                    dropout,
                    seed.wrapping_add((l as u64 + 1) * 100),
                )
            })
            .collect();

        Ok(Self {
            n_items,
            d,
            n_heads,
            max_seq,
            item_emb: randn_vec(item_len, std, seed.wrapping_add(1)),
            pos_emb: randn_vec(pos_len, std, seed.wrapping_add(2)),
            layers,
            final_ln: LayerNorm::new(d),
        })
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.d == 0 || self.n_heads == 0 || !self.d.is_multiple_of(self.n_heads) {
            return Err(format!(
                "invalid Bert4RecModel dims: d={}, n_heads={}",
                self.d, self.n_heads
            ));
        }
        if self.max_seq == 0 {
            return Err("Bert4RecModel max_seq must be > 0".into());
        }
        let item_len = self
            .n_items
            .checked_add(1)
            .and_then(|r| r.checked_mul(self.d))
            .ok_or("item_emb size overflow")?;
        if self.item_emb.len() != item_len {
            return Err(format!(
                "Bert4RecModel item_emb len {} != expected {item_len}",
                self.item_emb.len()
            ));
        }
        let pos_len = self.max_seq.checked_mul(self.d).ok_or("pos_emb size overflow")?;
        if self.pos_emb.len() != pos_len {
            return Err(format!(
                "Bert4RecModel pos_emb len {} != expected {pos_len}",
                self.pos_emb.len()
            ));
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            layer
                .validate(self.d, self.n_heads)
                .map_err(|e| format!("Bert4RecModel layer {idx}: {e}"))?;
        }
        self.final_ln.validate(self.d, "Bert4RecModel final_ln")
    }

    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    #[inline]
    pub fn factors(&self) -> usize {
        self.d
    }

    #[inline]
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn mask_token_id(&self) -> usize {
        self.n_items
    }

    #[inline]
    pub fn item_embeddings(&self) -> &[f32] {
        &self.item_emb
    }

    #[inline]
    pub fn position_embeddings(&self) -> &[f32] {
        &self.pos_emb
    }

    #[inline]
    pub fn layers(&self) -> &[TransformerBlock] {
        &self.layers
    }

    #[inline]
    pub fn final_ln(&self) -> &LayerNorm {
        &self.final_ln
    }

    pub fn forward_all(&self, tokens: &[usize]) -> Vec<f32> {
        let d = self.d;
        let start = tokens.len().saturating_sub(self.max_seq);
        let cut = &tokens[start..];
        let seq_len = cut.len();
        if seq_len == 0 {
            return vec![0.0; d];
        }

        let mut h = vec![0.0f32; seq_len * d];
        for (pos, &tok) in cut.iter().enumerate() {
            if tok > self.n_items {
                continue;
            }
            let rev_pos = seq_len - 1 - pos;
            let dst = &mut h[pos * d..(pos + 1) * d];
            dst.copy_from_slice(&self.item_emb[tok * d..(tok + 1) * d]);
            axpy(1.0, &self.pos_emb[rev_pos * d..(rev_pos + 1) * d], dst);
        }

        for layer in &self.layers {
            h = layer.forward_eval(&h, seq_len, None);
        }
        let (out, _) = self.final_ln.forward(&h, seq_len);
        out
    }

    pub fn predict_next_sequence(&self, seq: &[i32]) -> Vec<f32> {
        let keep = self.max_seq.saturating_sub(1);
        let start = seq.len().saturating_sub(keep);
        let mut tokens: Vec<usize> = seq[start..]
            .iter()
            .filter_map(|&id| (id >= 0 && (id as usize) < self.n_items).then_some(id as usize))
            .collect();
        tokens.push(self.mask_token_id());

        let hidden = self.forward_all(&tokens);
        let last_off = (tokens.len() - 1) * self.d;
        score_catalog_dot(
            &self.item_emb,
            self.n_items,
            self.d,
            &hidden[last_off..last_off + self.d],
        )
    }

    pub fn recommend_batch(
        &self,
        sequences: &Sequences,
        k: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        recommend_seq_batch(sequences, self.n_items, k, exclude_seen, |u| {
            self.predict_next_sequence(sequences.user_items(u))
        })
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
        let err = Sequences::new(vec![0, 2], vec![0, -5], None, 1, 5).unwrap_err();
        assert!(matches!(err, Error::InvalidIndex(_)));
    }

    #[test]
    fn deterministic_seeded_training() {
        let seqs = sample_sequences();
        let cfg = Bert4Rec::new(8)
            .with_n_layers(1)
            .with_n_heads(2)
            .with_max_seq(3)
            .with_mask_prob(0.3)
            .with_iterations(4)
            .with_seed(55);
        let m1 = cfg.fit(&seqs).expect("fit 1");
        let m2 = cfg.fit(&seqs).expect("fit 2");
        assert_eq!(m1.item_embeddings(), m2.item_embeddings());
        assert_eq!(m1.position_embeddings(), m2.position_embeddings());
    }

    #[test]
    fn recommends_non_empty_finite_and_excludes_seen() {
        let seqs = sample_sequences();
        let model = Bert4Rec::new(8)
            .with_max_seq(3)
            .with_iterations(5)
            .with_seed(17)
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
        let model = Bert4Rec::new(4)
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
        let model = Bert4Rec::new(8)
            .with_n_layers(2)
            .with_n_heads(2)
            .with_max_seq(5)
            .with_mask_prob(0.25)
            .with_n_negatives(4)
            .with_learning_rate(0.01)
            .with_iterations(15)
            .with_seed(13)
            .fit_with_progress(&seqs, Some(&obs))
            .expect("fit");

        let s_ab = model.predict_next_sequence(&[0, 1]);
        let s_ba = model.predict_next_sequence(&[1, 0]);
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
        assert_eq!(losses.len(), 15);
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "expected BERT4Rec loss to decrease: first={}, last={}",
            losses.first().unwrap(),
            losses.last().unwrap()
        );
    }

    #[test]
    fn weight_decay_and_lambda_take_effect_and_reject_invalid() {
        let seqs = sample_sequences();
        let m_zero = Bert4Rec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_weight_decay(0.0)
            .with_iterations(5)
            .with_seed(13)
            .fit(&seqs)
            .expect("fit wd=0");
        let m_high = Bert4Rec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_weight_decay(0.5)
            .with_iterations(5)
            .with_seed(13)
            .fit(&seqs)
            .expect("fit wd=0.5");
        let norm_zero: f32 = m_zero.item_embeddings().iter().map(|v| v * v).sum();
        let norm_high: f32 = m_high.item_embeddings().iter().map(|v| v * v).sum();
        assert!(
            norm_zero > norm_high,
            "expected weight_decay=0.0 ({norm_zero}) > weight_decay=0.5 ({norm_high})"
        );

        let m_lam_zero = Bert4Rec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_lambda(0.0)
            .with_iterations(5)
            .with_seed(13)
            .fit(&seqs)
            .expect("fit lambda=0");
        let m_lam_high = Bert4Rec::new(8)
            .with_max_seq(4)
            .with_learning_rate(0.05)
            .with_lambda(0.5)
            .with_iterations(5)
            .with_seed(13)
            .fit(&seqs)
            .expect("fit lambda=0.5");
        assert_eq!(m_zero.item_embeddings(), m_lam_zero.item_embeddings());
        assert_eq!(m_high.item_embeddings(), m_lam_high.item_embeddings());

        for bad in [-0.1_f32, f32::NAN, f32::INFINITY] {
            assert!(Bert4Rec::new(4).with_weight_decay(bad).fit(&seqs).is_err());
            assert!(Bert4Rec::new(4).with_lambda(bad).fit(&seqs).is_err());
        }
    }
}
