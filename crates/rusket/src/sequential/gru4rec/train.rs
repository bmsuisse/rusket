use ahash::AHashSet;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::{sigmoid, softmax_in_place};
use crate::math::rng::XorShift64;
use crate::math::simd::{axpy, dot};
use crate::progress::{NoopProgress, ProgressObserver};
use crate::sequential::gru4rec::model::{BOS_TOKEN, ContextSlotMatch, Gru4RecModel, SPECIAL_TOKENS, UNK_TOKEN};

#[derive(Clone, Copy)]
enum StepLabel {
    TargetItem(usize),
    EosOnly(bool),
}

pub struct Gru4RecWarmStart<'a> {
    pub prev: &'a Gru4RecModel,
    pub item_matches: &'a [(usize, usize)],
    pub aux_matches: &'a [(usize, usize)],
    pub user_matches: &'a [(usize, usize)],
    pub context_slot_matches: &'a [ContextSlotMatch],
}

#[derive(Debug, Clone)]
pub struct Gru4Rec {
    pub factors: usize,
    pub max_seq: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub n_negatives: usize,
    pub sampled_softmax_threshold: usize,
    pub unknown_dropout: f32,
    pub context_dropout: f32,
    pub max_grad_norm: f32,
    pub predict_end: bool,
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
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(1);
        self
    }

    pub fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_n_negatives(mut self, n_negatives: usize) -> Self {
        self.n_negatives = n_negatives;
        self
    }

    pub fn with_sampled_softmax_threshold(mut self, threshold: usize) -> Self {
        self.sampled_softmax_threshold = threshold;
        self
    }

    pub fn with_unknown_dropout(mut self, dropout: f32) -> Self {
        self.unknown_dropout = dropout;
        self
    }

    pub fn with_context_dropout(mut self, dropout: f32) -> Self {
        self.context_dropout = dropout;
        self
    }

    pub fn with_max_grad_norm(mut self, max_grad_norm: f32) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    pub fn with_predict_end(mut self, predict_end: bool) -> Self {
        self.predict_end = predict_end;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn check_hparams(&self, n_items: usize) -> Result<()> {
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
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter(
                "learning_rate must be positive and finite".into(),
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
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

    pub fn fit_sequences(&self, sequences: &Sequences) -> Result<Gru4RecModel> {
        let nested: Vec<Vec<usize>> = (0..sequences.n_users())
            .map(|u| sequences.user_items(u).iter().map(|&id| id as usize).collect())
            .collect();
        self.fit(&nested, sequences.n_items(), None, 0, None, 0, None)
    }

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
        if let Some(cs) = contexts
            && cs.len() != sequences.len()
        {
            return Err(Error::InvalidShape(
                "contexts length must match sequences length".into(),
            ));
        }
        let wrapped: Option<Vec<Vec<usize>>> = contexts.map(|cs| cs.iter().map(|&c| vec![c]).collect());
        let slot_sizes = [n_contexts];
        let slot_matches: Vec<ContextSlotMatch> = warm_start
            .filter(|(_, _, _, cm)| !cm.is_empty())
            .map(|(_, _, _, cm)| vec![(0, 0, cm.to_vec())])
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
            wrapped.as_deref(),
            &slot_sizes,
            ws.as_ref(),
            observer,
        )
    }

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
        self.check_hparams(n_items)?;
        if let Some(us) = users
            && us.len() != sequences.len()
        {
            return Err(Error::InvalidShape("users length must match sequences length".into()));
        }
        let slot0_size = context_slot_sizes.first().copied().unwrap_or(0);
        let extra_sizes = context_slot_sizes.get(1..).unwrap_or(&[]);
        let n_slots = 1 + extra_sizes.len();
        if let Some(ctxs) = contexts {
            if ctxs.len() != sequences.len() {
                return Err(Error::InvalidShape(
                    "contexts length must match sequences length".into(),
                ));
            }
            if ctxs.iter().any(|row| row.len() != context_slot_sizes.len()) {
                return Err(Error::InvalidShape(
                    "each context row length must match context_slot_sizes length".into(),
                ));
            }
        }

        let mut model = Gru4RecModel::init_random(
            n_items,
            n_aux_tokens,
            n_users,
            slot0_size,
            extra_sizes,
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
        let mut examples: Vec<(usize, usize, StepLabel)> = Vec::new();
        for (sid, seq) in sequences.iter().enumerate() {
            for (pos, &tok) in seq.iter().enumerate() {
                if tok < n_items {
                    examples.push((sid, pos, StepLabel::TargetItem(tok)));
                } else if self.predict_end {
                    examples.push((sid, pos, StepLabel::EosOnly(false)));
                }
            }
            if self.predict_end && !seq.is_empty() {
                examples.push((sid, seq.len(), StepLabel::EosOnly(true)));
            }
        }
        if examples.is_empty() || self.epochs == 0 {
            return Ok(model);
        }

        let d = self.factors;
        let mut opt = GruOptimizer::new(&model);
        let mut grads = GruGradients::new(&model);
        let mut rng = XorShift64::new(self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let sampled = self.n_negatives > 0 && n_items > self.sampled_softmax_threshold;

        let mut prev_touched = TouchedSets::new(extra_sizes.len());
        let mut touched = TouchedSets::new(extra_sizes.len());
        let mut ctx_buf = vec![0usize; n_slots];
        let mut cache = GruForwardCache::default();
        let mut tokens = Vec::with_capacity(self.max_seq + 1);
        let mut d_h = vec![0.0f32; d];
        let mut d_h_prev = vec![0.0f32; d];
        let mut d_x = vec![0.0f32; d];
        let mut logits = Vec::new();

        for epoch in 0..self.epochs {
            rng.shuffle(&mut examples);
            let mut epoch_loss = 0.0f64;

            for chunk in examples.chunks(self.batch_size) {
                grads.zero_touched(d, &prev_touched);
                prev_touched.clear();
                touched.clear();
                let mut all_targets_touched = false;
                let mut batch_loss = 0.0f64;

                let sampled_cands: Option<Vec<usize>> = if sampled {
                    build_sampled_candidates(chunk, n_items, self.n_negatives, &mut rng)
                } else {
                    None
                };

                for &(sid, pos, label) in chunk {
                    let seq = &sequences[sid];
                    let start = pos.saturating_sub(self.max_seq);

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

                    let raw_u = users.and_then(|us| us.get(sid).copied()).unwrap_or(0);
                    let user_id = if raw_u > 0
                        && raw_u <= n_users
                        && !(self.context_dropout > 0.0 && rng.next_f32() < self.context_dropout)
                    {
                        raw_u
                    } else {
                        0
                    };
                    let row_ctx = contexts.and_then(|cs| cs.get(sid)).map(Vec::as_slice).unwrap_or(&[]);
                    for (slot, dst) in ctx_buf.iter_mut().enumerate() {
                        let max_c = if slot == 0 { slot0_size } else { extra_sizes[slot - 1] };
                        let raw_c = row_ctx.get(slot).copied().unwrap_or(0);
                        *dst = if raw_c > 0
                            && raw_c <= max_c
                            && !(self.context_dropout > 0.0 && rng.next_f32() < self.context_dropout)
                        {
                            raw_c
                        } else {
                            0
                        };
                    }

                    model.forward_cached(&tokens, user_id, &ctx_buf, &mut cache);
                    let h_last = &cache.h_states[tokens.len() * d..(tokens.len() + 1) * d];
                    d_h.fill(0.0);

                    if let StepLabel::TargetItem(target) = label {
                        if let Some(cands) = sampled_cands.as_deref() {
                            logits.clear();
                            let mut pos_idx = 0usize;
                            for (ci, &item) in cands.iter().enumerate() {
                                if item == target {
                                    pos_idx = ci;
                                }
                                let row = &model.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
                                logits.push(dot(h_last, row));
                            }
                            softmax_in_place(&mut logits);
                            batch_loss -= (logits[pos_idx].max(1e-12) as f64).ln();
                            logits[pos_idx] -= 1.0;
                            for (&item, &p) in cands.iter().zip(&logits) {
                                if p != 0.0 {
                                    let tok = item + SPECIAL_TOKENS;
                                    touched.items.insert(tok);
                                    axpy(p, &model.item_emb[tok * d..(tok + 1) * d], &mut d_h);
                                    axpy(p, h_last, &mut grads.item_emb[tok * d..(tok + 1) * d]);
                                }
                            }
                        } else {
                            logits.clear();
                            for item in 0..n_items {
                                let row = &model.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
                                logits.push(dot(h_last, row));
                            }
                            softmax_in_place(&mut logits);
                            batch_loss -= (logits[target].max(1e-12) as f64).ln();
                            logits[target] -= 1.0;
                            all_targets_touched = true;
                            for (item, &p) in logits.iter().enumerate() {
                                if p != 0.0 {
                                    let tok = item + SPECIAL_TOKENS;
                                    axpy(p, &model.item_emb[tok * d..(tok + 1) * d], &mut d_h);
                                    axpy(p, h_last, &mut grads.item_emb[tok * d..(tok + 1) * d]);
                                }
                            }
                        }
                    }

                    if self.predict_end {
                        let y = match label {
                            StepLabel::EosOnly(true) => 1.0f32,
                            _ => 0.0f32,
                        };
                        let p = sigmoid(dot(&model.w_eos, h_last) + model.b_eos);
                        batch_loss -= (y * p.max(1e-12).ln() + (1.0 - y) * (1.0 - p).max(1e-12).ln()) as f64;
                        let dz = p - y;
                        grads.b_eos += dz;
                        axpy(dz, h_last, &mut grads.w_eos);
                        axpy(dz, &model.w_eos, &mut d_h);
                    }

                    model.bptt(
                        &tokens,
                        user_id,
                        &ctx_buf,
                        &cache,
                        &mut d_h,
                        &mut d_h_prev,
                        &mut d_x,
                        &mut grads,
                        &mut touched,
                    );
                }

                if all_targets_touched {
                    for item in 0..n_items {
                        touched.items.insert(item + SPECIAL_TOKENS);
                    }
                }
                grads.scale(1.0 / chunk.len() as f32, d, &touched);
                if self.max_grad_norm > 0.0 {
                    grads.clip_l2(self.max_grad_norm, d, &touched);
                }
                opt.step(&mut model, &grads, self.learning_rate, self.weight_decay, &touched);

                // Keep PAD, unknown user, and extra-slot row 0 pinned at zero; slot-0 row 0 is a learned bias.
                model.item_emb[0..d].fill(0.0);
                model.user_emb[0..d].fill(0.0);
                for tbl in &mut model.extra_context_embs {
                    tbl[0..d].fill(0.0);
                }

                prev_touched.copy_from(&touched);
                epoch_loss += batch_loss;
            }

            let avg_loss = epoch_loss / examples.len() as f64;
            observer.on_step(epoch + 1, self.epochs, &format!("loss={avg_loss:.4}"));
        }

        Ok(model)
    }
}

fn build_sampled_candidates(
    chunk: &[(usize, usize, StepLabel)],
    n_items: usize,
    n_negatives: usize,
    rng: &mut XorShift64,
) -> Option<Vec<usize>> {
    let mut set = AHashSet::with_capacity(chunk.len() + n_negatives);
    for &(_, _, label) in chunk {
        if let StepLabel::TargetItem(it) = label {
            set.insert(it);
        }
    }
    if set.is_empty() {
        return None;
    }
    let goal = (set.len() + n_negatives).min(n_items);
    let mut tries = 0usize;
    while set.len() < goal && tries < n_negatives * 4 {
        set.insert(rng.next_usize(n_items));
        tries += 1;
    }
    let mut cands: Vec<usize> = set.into_iter().collect();
    cands.sort_unstable();
    Some(cands)
}

#[derive(Default)]
pub(super) struct GruForwardCache {
    pub(super) h_states: Vec<f32>,
    pub(super) r_gates: Vec<f32>,
    pub(super) z_gates: Vec<f32>,
    pub(super) n_gates: Vec<f32>,
    pub(super) pre_n_h: Vec<f32>,
}

impl GruForwardCache {
    pub(super) fn resize(&mut self, t_len: usize, d: usize) {
        self.h_states.resize((t_len + 1) * d, 0.0);
        self.r_gates.resize(t_len * d, 0.0);
        self.z_gates.resize(t_len * d, 0.0);
        self.n_gates.resize(t_len * d, 0.0);
        self.pre_n_h.resize(t_len * d, 0.0);
    }
}

pub(super) struct TouchedSets {
    pub(super) items: AHashSet<usize>,
    pub(super) users: AHashSet<usize>,
    pub(super) contexts: AHashSet<usize>,
    pub(super) extra: Vec<AHashSet<usize>>,
}

impl TouchedSets {
    pub(super) fn new(n_extra: usize) -> Self {
        Self {
            items: AHashSet::new(),
            users: AHashSet::new(),
            contexts: AHashSet::new(),
            extra: (0..n_extra).map(|_| AHashSet::new()).collect(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
        self.users.clear();
        self.contexts.clear();
        for s in &mut self.extra {
            s.clear();
        }
    }

    pub(super) fn copy_from(&mut self, other: &Self) {
        self.clear();
        self.items.extend(other.items.iter().copied());
        self.users.extend(other.users.iter().copied());
        self.contexts.extend(other.contexts.iter().copied());
        for (dst, src) in self.extra.iter_mut().zip(&other.extra) {
            dst.extend(src.iter().copied());
        }
    }
}

pub(super) struct GruGradients {
    pub(super) item_emb: Vec<f32>,
    pub(super) user_emb: Vec<f32>,
    pub(super) context_emb: Vec<f32>,
    pub(super) extra_context_embs: Vec<Vec<f32>>,
    pub(super) w_ir: Vec<f32>,
    pub(super) w_iz: Vec<f32>,
    pub(super) w_in: Vec<f32>,
    pub(super) w_hr: Vec<f32>,
    pub(super) w_hz: Vec<f32>,
    pub(super) w_hn: Vec<f32>,
    pub(super) b_ir: Vec<f32>,
    pub(super) b_iz: Vec<f32>,
    pub(super) b_in: Vec<f32>,
    pub(super) b_hr: Vec<f32>,
    pub(super) b_hz: Vec<f32>,
    pub(super) b_hn: Vec<f32>,
    pub(super) w_eos: Vec<f32>,
    pub(super) b_eos: f32,
}

impl GruGradients {
    pub(super) fn new(m: &Gru4RecModel) -> Self {
        Self {
            item_emb: vec![0.0; m.item_emb.len()],
            user_emb: vec![0.0; m.user_emb.len()],
            context_emb: vec![0.0; m.context_emb.len()],
            extra_context_embs: m.extra_context_embs.iter().map(|e| vec![0.0; e.len()]).collect(),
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
            w_eos: vec![0.0; m.w_eos.len()],
            b_eos: 0.0,
        }
    }

    fn dense_slices_mut(&mut self) -> [&mut [f32]; 13] {
        [
            self.w_ir.as_mut_slice(),
            self.w_iz.as_mut_slice(),
            self.w_in.as_mut_slice(),
            self.w_hr.as_mut_slice(),
            self.w_hz.as_mut_slice(),
            self.w_hn.as_mut_slice(),
            self.b_ir.as_mut_slice(),
            self.b_iz.as_mut_slice(),
            self.b_in.as_mut_slice(),
            self.b_hr.as_mut_slice(),
            self.b_hz.as_mut_slice(),
            self.b_hn.as_mut_slice(),
            self.w_eos.as_mut_slice(),
        ]
    }

    fn dense_slices(&self) -> [&[f32]; 13] {
        [
            self.w_ir.as_slice(),
            self.w_iz.as_slice(),
            self.w_in.as_slice(),
            self.w_hr.as_slice(),
            self.w_hz.as_slice(),
            self.w_hn.as_slice(),
            self.b_ir.as_slice(),
            self.b_iz.as_slice(),
            self.b_in.as_slice(),
            self.b_hr.as_slice(),
            self.b_hz.as_slice(),
            self.b_hn.as_slice(),
            self.w_eos.as_slice(),
        ]
    }

    fn zero_touched(&mut self, d: usize, touched: &TouchedSets) {
        for &r in &touched.items {
            self.item_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in &touched.users {
            self.user_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in &touched.contexts {
            self.context_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for (tbl, rows) in self.extra_context_embs.iter_mut().zip(&touched.extra) {
            for &r in rows {
                tbl[r * d..(r + 1) * d].fill(0.0);
            }
        }
        for buf in self.dense_slices_mut() {
            buf.fill(0.0);
        }
        self.b_eos = 0.0;
    }

    fn scale(&mut self, factor: f32, d: usize, touched: &TouchedSets) {
        let scale_rows = |buf: &mut [f32], rows: &AHashSet<usize>| {
            for &r in rows {
                for v in &mut buf[r * d..(r + 1) * d] {
                    *v *= factor;
                }
            }
        };
        scale_rows(&mut self.item_emb, &touched.items);
        scale_rows(&mut self.user_emb, &touched.users);
        scale_rows(&mut self.context_emb, &touched.contexts);
        for (tbl, rows) in self.extra_context_embs.iter_mut().zip(&touched.extra) {
            scale_rows(tbl, rows);
        }
        for buf in self.dense_slices_mut() {
            for v in buf.iter_mut() {
                *v *= factor;
            }
        }
        self.b_eos *= factor;
    }

    fn clip_l2(&mut self, max_norm: f32, d: usize, touched: &TouchedSets) {
        let mut norm_sq = 0.0f64;
        let acc_rows = |buf: &[f32], rows: &AHashSet<usize>, acc: &mut f64| {
            for &r in rows {
                for &v in &buf[r * d..(r + 1) * d] {
                    *acc += (v as f64) * (v as f64);
                }
            }
        };
        acc_rows(&self.item_emb, &touched.items, &mut norm_sq);
        acc_rows(&self.user_emb, &touched.users, &mut norm_sq);
        acc_rows(&self.context_emb, &touched.contexts, &mut norm_sq);
        for (tbl, rows) in self.extra_context_embs.iter().zip(&touched.extra) {
            acc_rows(tbl, rows, &mut norm_sq);
        }
        for buf in self.dense_slices() {
            for &v in buf {
                norm_sq += (v as f64) * (v as f64);
            }
        }
        norm_sq += (self.b_eos as f64) * (self.b_eos as f64);
        let norm = norm_sq.sqrt() as f32;
        if norm > max_norm && norm > 0.0 {
            self.scale(max_norm / norm, d, touched);
        }
    }
}

struct DenseMoments {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl DenseMoments {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, param: &mut [f32], grad: &[f32], lr: f32, wd: f32, step: u64) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let inv_bc1 = 1.0 / (1.0 - (B1 as f64).powf(step as f64)) as f32;
        let inv_bc2 = 1.0 / (1.0 - (B2 as f64).powf(step as f64)) as f32;
        let decay = 1.0 - lr * wd;
        for i in 0..param.len() {
            let g = grad[i];
            let m = B1 * self.m[i] + (1.0 - B1) * g;
            let v = B2 * self.v[i] + (1.0 - B2) * g * g;
            self.m[i] = m;
            self.v[i] = v;
            param[i] = param[i] * decay - lr * (m * inv_bc1) / ((v * inv_bc2).sqrt() + EPS);
        }
    }
}

struct SparseMoments {
    m: Vec<f32>,
    v: Vec<f32>,
    steps: Vec<u64>,
    d: usize,
}

impl SparseMoments {
    fn new(n_rows: usize, d: usize) -> Self {
        Self {
            m: vec![0.0; n_rows * d],
            v: vec![0.0; n_rows * d],
            steps: vec![0; n_rows],
            d,
        }
    }

    fn step_rows(&mut self, param: &mut [f32], grad: &[f32], rows: &AHashSet<usize>, lr: f32, wd: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let decay = 1.0 - lr * wd;
        let d = self.d;
        for &r in rows {
            self.steps[r] += 1;
            let t = self.steps[r] as f64;
            let inv_bc1 = 1.0 / (1.0 - (B1 as f64).powf(t)) as f32;
            let inv_bc2 = 1.0 / (1.0 - (B2 as f64).powf(t)) as f32;
            let lo = r * d;
            for idx in lo..lo + d {
                let g = grad[idx];
                let m = B1 * self.m[idx] + (1.0 - B1) * g;
                let v = B2 * self.v[idx] + (1.0 - B2) * g * g;
                self.m[idx] = m;
                self.v[idx] = v;
                param[idx] = param[idx] * decay - lr * (m * inv_bc1) / ((v * inv_bc2).sqrt() + EPS);
            }
        }
    }
}

struct GruOptimizer {
    step_count: u64,
    item_emb: SparseMoments,
    user_emb: SparseMoments,
    context_emb: SparseMoments,
    extra_context_embs: Vec<SparseMoments>,
    w_ir: DenseMoments,
    w_iz: DenseMoments,
    w_in: DenseMoments,
    w_hr: DenseMoments,
    w_hz: DenseMoments,
    w_hn: DenseMoments,
    b_ir: DenseMoments,
    b_iz: DenseMoments,
    b_in: DenseMoments,
    b_hr: DenseMoments,
    b_hz: DenseMoments,
    b_hn: DenseMoments,
    w_eos: DenseMoments,
    b_eos: DenseMoments,
}

impl GruOptimizer {
    fn new(m: &Gru4RecModel) -> Self {
        let d = m.factors;
        let vocab_rows = m.n_items + m.n_aux_tokens + SPECIAL_TOKENS;
        Self {
            step_count: 0,
            item_emb: SparseMoments::new(vocab_rows, d),
            user_emb: SparseMoments::new(m.n_users + 1, d),
            context_emb: SparseMoments::new(m.n_contexts + 1, d),
            extra_context_embs: m
                .extra_n_contexts
                .iter()
                .map(|&nk| SparseMoments::new(nk + 1, d))
                .collect(),
            w_ir: DenseMoments::new(d * d),
            w_iz: DenseMoments::new(d * d),
            w_in: DenseMoments::new(d * d),
            w_hr: DenseMoments::new(d * d),
            w_hz: DenseMoments::new(d * d),
            w_hn: DenseMoments::new(d * d),
            b_ir: DenseMoments::new(d),
            b_iz: DenseMoments::new(d),
            b_in: DenseMoments::new(d),
            b_hr: DenseMoments::new(d),
            b_hz: DenseMoments::new(d),
            b_hn: DenseMoments::new(d),
            w_eos: DenseMoments::new(if m.predict_end { d } else { 0 }),
            b_eos: DenseMoments::new(if m.predict_end { 1 } else { 0 }),
        }
    }

    fn step(&mut self, m: &mut Gru4RecModel, g: &GruGradients, lr: f32, wd: f32, touched: &TouchedSets) {
        self.step_count += 1;
        let s = self.step_count;
        self.item_emb
            .step_rows(&mut m.item_emb, &g.item_emb, &touched.items, lr, wd);
        self.user_emb
            .step_rows(&mut m.user_emb, &g.user_emb, &touched.users, lr, wd);
        self.context_emb
            .step_rows(&mut m.context_emb, &g.context_emb, &touched.contexts, lr, wd);
        for (((st, p), gr), rows) in self
            .extra_context_embs
            .iter_mut()
            .zip(&mut m.extra_context_embs)
            .zip(&g.extra_context_embs)
            .zip(&touched.extra)
        {
            st.step_rows(p, gr, rows, lr, wd);
        }
        self.w_ir.step(&mut m.w_ir, &g.w_ir, lr, wd, s);
        self.w_iz.step(&mut m.w_iz, &g.w_iz, lr, wd, s);
        self.w_in.step(&mut m.w_in, &g.w_in, lr, wd, s);
        self.w_hr.step(&mut m.w_hr, &g.w_hr, lr, wd, s);
        self.w_hz.step(&mut m.w_hz, &g.w_hz, lr, wd, s);
        self.w_hn.step(&mut m.w_hn, &g.w_hn, lr, wd, s);
        self.b_ir.step(&mut m.b_ir, &g.b_ir, lr, 0.0, s);
        self.b_iz.step(&mut m.b_iz, &g.b_iz, lr, 0.0, s);
        self.b_in.step(&mut m.b_in, &g.b_in, lr, 0.0, s);
        self.b_hr.step(&mut m.b_hr, &g.b_hr, lr, 0.0, s);
        self.b_hz.step(&mut m.b_hz, &g.b_hz, lr, 0.0, s);
        self.b_hn.step(&mut m.b_hn, &g.b_hn, lr, 0.0, s);
        if m.predict_end {
            self.w_eos.step(&mut m.w_eos, &g.w_eos, lr, wd, s);
            let mut b = [m.b_eos];
            self.b_eos.step(&mut b, &[g.b_eos], lr, 0.0, s);
            m.b_eos = b[0];
        }
    }
}
