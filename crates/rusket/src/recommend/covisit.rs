//! Multi-event, time-decayed, recency-decayed, popularity-debiased sparse top-`K`
//! Co-Visitation Matrix recommender.
//!
//! ```text
//! W[i, j] = sum_{(a, b) in session} decay(t_b - t_a) * recency(t_ref - t_b) * w(e_a, e_b)
//!           / (d_i^alpha * d_j^beta),   i != j
//! ```
//!
//! Rows are pruned deterministically to at most `top_k_neighbors` entries ordered
//! descending by score with ascending item-id tie breaking.

use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::scoring::cmp_score_desc;
use crate::recommend::graph_prior::{SparsePrior, blend_csr_graphs};

/// Pairwise time-decay kernel applied to the elapsed gap `dt = |t_b - t_a|`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TimeDecay {
    /// Hyperbolic inverse decay: `1.0 / (1.0 + dt / tau)`.
    #[default]
    Inverse,
    /// Exponential decay: `exp(-dt / tau)`.
    Exponential,
}

impl TimeDecay {
    #[inline]
    fn weight(self, dt: f64, tau: f64) -> f64 {
        let ratio = dt.max(0.0) / tau;
        match self {
            Self::Inverse => 1.0 / (1.0 + ratio),
            Self::Exponential => (-ratio).exp(),
        }
    }
}

/// Configuration builder for fitting a [`CoVisitationModel`].
#[derive(Debug, Clone)]
pub struct CoVisitation {
    /// Maximum allowed time gap between paired events (`<= 0.0` disables the limit).
    pub max_time_gap: f64,
    /// Time-decay kernel applied to pairwise event gaps.
    pub time_decay: TimeDecay,
    /// Characteristic time scale `tau > 0` for [`TimeDecay`].
    pub time_decay_tau: f64,
    /// Half-life for recency decay `2^(-(t_ref - t_j) / half_life)` (`0.0` disables).
    pub recency_half_life: f64,
    /// Source-item degree debiasing exponent `alpha >= 0` (`d_i^alpha`).
    pub alpha: f32,
    /// Target-item degree debiasing exponent `beta >= 0` (`d_j^beta`).
    pub beta: f32,
    /// Maximum number of neighbor entries retained per source item row.
    pub top_k_neighbors: usize,
    /// Maximum number of newest events used per session for pair generation.
    pub max_session_len: usize,
    /// If `true`, also accumulate `(j, i)` for undirected co-occurrence.
    pub symmetric: bool,
    /// Optional `(src_event, dst_event, weight)` overrides (default pair weight `1.0`).
    pub event_weights: Vec<(u8, u8, f32)>,
}

impl Default for CoVisitation {
    fn default() -> Self {
        Self {
            max_time_gap: 86_400.0,
            time_decay: TimeDecay::Inverse,
            time_decay_tau: 3_600.0,
            recency_half_life: 0.0,
            alpha: 0.5,
            beta: 0.5,
            top_k_neighbors: 50,
            max_session_len: 50,
            symmetric: false,
            event_weights: Vec::new(),
        }
    }
}

impl CoVisitation {
    /// Create a new [`CoVisitation`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum allowed time gap (`<= 0.0` disables gap filtering).
    pub fn max_time_gap(mut self, v: f64) -> Self {
        self.max_time_gap = v;
        self
    }

    /// Set the pairwise [`TimeDecay`] kernel.
    pub fn time_decay(mut self, v: TimeDecay) -> Self {
        self.time_decay = v;
        self
    }

    /// Set the characteristic time scale `tau` for time decay.
    pub fn time_decay_tau(mut self, v: f64) -> Self {
        self.time_decay_tau = v;
        self
    }

    /// Set the recency decay half-life (`0.0` disables recency decay).
    pub fn recency_half_life(mut self, v: f64) -> Self {
        self.recency_half_life = v;
        self
    }

    /// Set the source-item degree debiasing exponent `alpha`.
    pub fn alpha(mut self, v: f32) -> Self {
        self.alpha = v;
        self
    }

    /// Set the target-item degree debiasing exponent `beta`.
    pub fn beta(mut self, v: f32) -> Self {
        self.beta = v;
        self
    }

    /// Set the maximum number of neighbors retained per item row.
    pub fn top_k_neighbors(mut self, v: usize) -> Self {
        self.top_k_neighbors = v;
        self
    }

    /// Set the maximum number of newest events considered per session.
    pub fn max_session_len(mut self, v: usize) -> Self {
        self.max_session_len = v;
        self
    }

    /// Enable or disable symmetric (undirected) pair accumulation.
    pub fn symmetric(mut self, v: bool) -> Self {
        self.symmetric = v;
        self
    }

    /// Set optional `(src_event, dst_event, weight)` pair weight overrides.
    pub fn event_weights(mut self, v: Vec<(u8, u8, f32)>) -> Self {
        self.event_weights = v;
        self
    }

    fn validate(&self, n_items: usize) -> Result<()> {
        if !self.max_time_gap.is_finite() {
            return Err(Error::InvalidParameter("max_time_gap must be finite".into()));
        }
        if !self.time_decay_tau.is_finite() || self.time_decay_tau <= 0.0 {
            return Err(Error::InvalidParameter("time_decay_tau must be finite and > 0".into()));
        }
        if !self.recency_half_life.is_finite() || self.recency_half_life < 0.0 {
            return Err(Error::InvalidParameter(
                "recency_half_life must be finite and >= 0".into(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidParameter("alpha must be finite and >= 0".into()));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(Error::InvalidParameter("beta must be finite and >= 0".into()));
        }
        for &(src, dst, w) in &self.event_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "event weight for ({src}, {dst}) must be finite and >= 0"
                )));
            }
        }
        if i32::try_from(n_items).is_err() {
            return Err(Error::CapacityExceeded(format!("n_items ({n_items}) exceeds i32::MAX")));
        }
        Ok(())
    }

    /// Fit a sparse top-`K` [`CoVisitationModel`] from session interaction logs.
    pub fn fit(
        &self,
        session_items: &[Vec<usize>],
        session_times: Option<&[Vec<f64>]>,
        session_events: Option<&[Vec<u8>]>,
        n_items: usize,
    ) -> Result<CoVisitationModel> {
        self.validate(n_items)?;

        let n_sessions = session_items.len();
        if let Some(times) = session_times
            && times.len() != n_sessions
        {
            return Err(Error::InvalidShape(format!(
                "session_times len {} != session_items len {n_sessions}",
                times.len()
            )));
        }
        if let Some(events) = session_events
            && events.len() != n_sessions
        {
            return Err(Error::InvalidShape(format!(
                "session_events len {} != session_items len {n_sessions}",
                events.len()
            )));
        }

        let mut t_ref = f64::NEG_INFINITY;
        let mut has_times = false;
        let mut degrees = vec![0.0_f64; n_items];

        for (s_idx, items) in session_items.iter().enumerate() {
            if let Some(times) = session_times {
                if times[s_idx].len() != items.len() {
                    return Err(Error::InvalidShape(format!(
                        "session {s_idx}: times len {} != items len {}",
                        times[s_idx].len(),
                        items.len()
                    )));
                }
                for &t in &times[s_idx] {
                    if !t.is_finite() {
                        return Err(Error::InvalidParameter(format!(
                            "session {s_idx}: timestamp must be finite"
                        )));
                    }
                    t_ref = t_ref.max(t);
                    has_times = true;
                }
            }
            if let Some(events) = session_events
                && events[s_idx].len() != items.len()
            {
                return Err(Error::InvalidShape(format!(
                    "session {s_idx}: events len {} != items len {}",
                    events[s_idx].len(),
                    items.len()
                )));
            }
            for &item in items {
                if item >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "session {s_idx}: item index {item} >= n_items ({n_items})"
                    )));
                }
                degrees[item] += 1.0;
            }
        }

        if n_items == 0 || n_sessions == 0 || self.top_k_neighbors == 0 || self.max_session_len < 2 {
            return Ok(CoVisitationModel {
                n_items,
                indptr: vec![0_i64; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                time_decay: self.time_decay,
                time_decay_tau: self.time_decay_tau,
                recency_half_life: self.recency_half_life,
                event_weights: self.event_weights.clone(),
            });
        }

        let mut weight_map: AHashMap<(u8, u8), f64> = AHashMap::with_capacity(self.event_weights.len());
        for &(src, dst, w) in &self.event_weights {
            weight_map.insert((src, dst), w as f64);
        }

        let use_recency = has_times && self.recency_half_life > 0.0;
        let use_gap_limit = self.max_time_gap > 0.0;
        let mut adj: Vec<AHashMap<usize, f64>> = vec![AHashMap::new(); n_items];
        let mut order: Vec<usize> = Vec::new();

        for (s_idx, items) in session_items.iter().enumerate() {
            let len = items.len();
            if len < 2 {
                continue;
            }
            let times_opt = session_times.map(|ts| ts[s_idx].as_slice());
            let events_opt = session_events.map(|es| es[s_idx].as_slice());
            let start = len.saturating_sub(self.max_session_len);

            order.clear();
            order.extend(0..len);
            if let Some(t) = times_opt
                && !t.windows(2).all(|w| w[0] <= w[1])
            {
                order.sort_by(|&a, &b| t[a].total_cmp(&t[b]).then_with(|| a.cmp(&b)));
            }
            let slice = &order[start..];

            for (pos, &a) in slice.iter().enumerate() {
                let i = items[a];
                for &b in &slice[(pos + 1)..] {
                    let j = items[b];
                    if i == j {
                        continue;
                    }
                    let (dt, t_b) = match times_opt {
                        Some(t) => ((t[b] - t[a]).max(0.0), t[b]),
                        None => (0.0, 0.0),
                    };
                    if times_opt.is_some() && use_gap_limit && dt > self.max_time_gap {
                        break;
                    }
                    let time_w = if times_opt.is_some() {
                        self.time_decay.weight(dt, self.time_decay_tau)
                    } else {
                        1.0
                    };
                    let recency_w = if use_recency {
                        2.0_f64.powf(-(t_ref - t_b).max(0.0) / self.recency_half_life)
                    } else {
                        1.0
                    };
                    let event_w = events_opt
                        .and_then(|ev| weight_map.get(&(ev[a], ev[b])).copied())
                        .unwrap_or(1.0);
                    let w = time_w * recency_w * event_w;
                    if w > 0.0 && w.is_finite() {
                        *adj[i].entry(j).or_insert(0.0) += w;
                        if self.symmetric {
                            *adj[j].entry(i).or_insert(0.0) += w;
                        }
                    }
                }
            }
        }

        let alpha = self.alpha as f64;
        let beta = self.beta as f64;
        let top_k = self.top_k_neighbors;

        let build_row = |(i, row_map): (usize, &AHashMap<usize, f64>)| -> Vec<(i32, f32)> {
            if row_map.is_empty() {
                return Vec::new();
            }
            let src_denom = if alpha > 0.0 { degrees[i].powf(alpha) } else { 1.0 };
            if src_denom <= 0.0 || !src_denom.is_finite() {
                return Vec::new();
            }
            let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(row_map.len());
            for (&j, &raw_w) in row_map {
                if j == i {
                    continue;
                }
                let dst_denom = if beta > 0.0 { degrees[j].powf(beta) } else { 1.0 };
                if dst_denom <= 0.0 || !dst_denom.is_finite() {
                    continue;
                }
                let score = (raw_w / (src_denom * dst_denom)) as f32;
                if score > 0.0 && score.is_finite() {
                    candidates.push((j as i32, score));
                }
            }
            if candidates.len() > top_k {
                candidates.select_nth_unstable_by(top_k - 1, cmp_score_desc);
                candidates.truncate(top_k);
            }
            candidates.sort_unstable_by(cmp_score_desc);
            candidates
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<Vec<(i32, f32)>> = adj.par_iter().enumerate().map(build_row).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Vec<(i32, f32)>> = adj.iter().enumerate().map(build_row).collect();

        let total_nnz: usize = rows.iter().map(Vec::len).sum();
        let mut indptr = Vec::with_capacity(n_items + 1);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        indptr.push(0_i64);
        for row in rows {
            for (id, score) in row {
                indices.push(id);
                data.push(score);
            }
            indptr.push(indices.len() as i64);
        }

        Ok(CoVisitationModel {
            n_items,
            indptr,
            indices,
            data,
            time_decay: self.time_decay,
            time_decay_tau: self.time_decay_tau,
            recency_half_life: self.recency_half_life,
            event_weights: self.event_weights.clone(),
        })
    }
}

/// Fitted sparse top-`K` Co-Visitation Matrix recommender.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "CoVisitationModelRaw"))]
pub struct CoVisitationModel {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    time_decay: TimeDecay,
    #[cfg_attr(feature = "serde", serde(default = "default_tau"))]
    time_decay_tau: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    recency_half_life: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    event_weights: Vec<(u8, u8, f32)>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct CoVisitationModelRaw {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    #[serde(default)]
    time_decay: TimeDecay,
    #[serde(default = "default_tau")]
    time_decay_tau: f64,
    #[serde(default)]
    recency_half_life: f64,
    #[serde(default)]
    event_weights: Vec<(u8, u8, f32)>,
}

#[cfg(feature = "serde")]
impl TryFrom<CoVisitationModelRaw> for CoVisitationModel {
    type Error = String;

    fn try_from(raw: CoVisitationModelRaw) -> std::result::Result<Self, Self::Error> {
        let model = Self {
            n_items: raw.n_items,
            indptr: raw.indptr,
            indices: raw.indices,
            data: raw.data,
            time_decay: raw.time_decay,
            time_decay_tau: raw.time_decay_tau,
            recency_half_life: raw.recency_half_life,
            event_weights: raw.event_weights,
        };
        model
            .validate()
            .map_err(|e| format!("invalid CoVisitationModel state: {e}"))?;
        Ok(model)
    }
}

#[cfg(feature = "serde")]
fn default_tau() -> f64 {
    3_600.0
}

impl CoVisitationModel {
    /// Number of items represented by the matrix.
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Number of stored non-zero similarity entries.
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Borrow the underlying CSR arrays `(indptr, indices, data)`.
    pub fn csr(&self) -> (&[i64], &[i32], &[f32]) {
        (&self.indptr, &self.indices, &self.data)
    }

    /// Configured pairwise time-decay kernel.
    pub fn time_decay(&self) -> TimeDecay {
        self.time_decay
    }

    /// Configured pairwise time-decay scale parameter `tau`.
    pub fn time_decay_tau(&self) -> f64 {
        self.time_decay_tau
    }

    /// Validate all CSR and metadata invariants on this model (e.g. after deserialization).
    pub fn validate(&self) -> Result<()> {
        if self.indptr.len() != self.n_items.saturating_add(1) {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr len {} != n_items + 1 ({})",
                self.indptr.len(),
                self.n_items.saturating_add(1)
            )));
        }
        if self.indptr.first().copied() != Some(0) {
            return Err(Error::InvalidSparseMatrix("indptr[0] must be 0".into()));
        }
        if self.indptr.windows(2).any(|w| w[1] < w[0]) {
            return Err(Error::InvalidSparseMatrix(
                "indptr must be monotonically non-decreasing".into(),
            ));
        }
        let expected_nnz = usize::try_from(*self.indptr.last().unwrap_or(&0))
            .map_err(|_| Error::InvalidSparseMatrix("indptr last entry exceeds usize".into()))?;
        if self.indices.len() != expected_nnz || self.data.len() != expected_nnz {
            return Err(Error::InvalidSparseMatrix(format!(
                "indices len ({}) and data len ({}) must equal indptr last ({expected_nnz})",
                self.indices.len(),
                self.data.len()
            )));
        }
        if let Some(&col) = self.indices.iter().find(|&&c| c < 0 || (c as usize) >= self.n_items) {
            return Err(Error::InvalidSparseMatrix(format!(
                "column index {col} out of bounds for n_items ({})",
                self.n_items
            )));
        }
        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidSparseMatrix(
                "similarity data values must be finite".into(),
            ));
        }
        if !self.recency_half_life.is_finite() || self.recency_half_life < 0.0 {
            return Err(Error::InvalidParameter(
                "recency_half_life must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    /// Reconstruct a [`CoVisitationModel`] from validated CSR arrays.
    pub fn from_csr(indptr: Vec<i64>, indices: Vec<i32>, data: Vec<f32>, n_items: usize) -> Result<Self> {
        let model = Self {
            n_items,
            indptr,
            indices,
            data,
            time_decay: TimeDecay::Inverse,
            time_decay_tau: 3_600.0,
            recency_half_life: 0.0,
            event_weights: Vec::new(),
        };
        model.validate()?;
        Ok(model)
    }

    /// Blend this co-visitation matrix with a directed [`SparsePrior`], preserving all metadata.
    pub fn blend_prior(
        &self,
        prior: &SparsePrior,
        alpha: f32,
        top_k: Option<usize>,
        preserve_empty_prior_rows: bool,
    ) -> Result<CoVisitationModel> {
        let (indptr, indices, data) = blend_csr_graphs(
            &self.indptr,
            &self.indices,
            &self.data,
            prior,
            alpha,
            top_k,
            preserve_empty_prior_rows,
            true,
        )?;
        Ok(CoVisitationModel {
            n_items: self.n_items,
            indptr,
            indices,
            data,
            time_decay: self.time_decay,
            time_decay_tau: self.time_decay_tau,
            recency_half_life: self.recency_half_life,
            event_weights: self.event_weights.clone(),
        })
    }

    /// Return the top-`k` most similar neighbors for `item_id`.
    pub fn similar_items(&self, item_id: usize, k: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        self.similar_items_masked(item_id, k, None)
    }

    /// Return the top-`k` most similar active neighbors for `item_id`.
    pub fn similar_items_masked(
        &self,
        item_id: usize,
        k: usize,
        active_mask: Option<&[bool]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} >= n_items ({})",
                self.n_items
            )));
        }
        if let Some(mask) = active_mask
            && mask.len() != self.n_items
        {
            return Err(Error::InvalidShape(format!(
                "active_mask len {} != n_items ({})",
                mask.len(),
                self.n_items
            )));
        }
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let start = self.indptr[item_id] as usize;
        let end = self.indptr[item_id + 1] as usize;
        let mut ids = Vec::with_capacity(k.min(end - start));
        let mut vals = Vec::with_capacity(k.min(end - start));
        for p in start..end {
            let nbr = self.indices[p];
            if active_mask.is_some_and(|m| !m[nbr as usize]) {
                continue;
            }
            ids.push(nbr);
            vals.push(self.data[p]);
            if ids.len() == k {
                break;
            }
        }
        Ok((ids, vals))
    }

    /// Return the top-`k` most similar active neighbors for a batch of items.
    pub fn similar_items_batch(
        &self,
        item_ids: &[usize],
        k: usize,
        active_mask: Option<&[bool]>,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        if let Some(mask) = active_mask
            && mask.len() != self.n_items
        {
            return Err(Error::InvalidShape(format!(
                "active_mask len {} != n_items ({})",
                mask.len(),
                self.n_items
            )));
        }
        #[cfg(feature = "parallel")]
        let out: Result<Vec<_>> = item_ids
            .par_iter()
            .map(|&id| self.similar_items_masked(id, k, active_mask))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out: Result<Vec<_>> = item_ids
            .iter()
            .map(|&id| self.similar_items_masked(id, k, active_mask))
            .collect();
        out
    }

    fn history_weights(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
    ) -> Vec<(usize, f64)> {
        let times_opt = history_times.filter(|t| t.len() == history_items.len());
        let events_opt = history_events.filter(|e| e.len() == history_items.len());
        let t_ref = times_opt.map(|ts| {
            ts.iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });

        let mut event_scale: AHashMap<u8, f64> = AHashMap::new();
        if events_opt.is_some() && !self.event_weights.is_empty() {
            for &(src, _dst, w) in &self.event_weights {
                let entry = event_scale.entry(src).or_insert(0.0);
                *entry = (*entry).max(w as f64);
            }
        }

        let mut weighted = Vec::with_capacity(history_items.len());
        for (idx, &item) in history_items.iter().enumerate() {
            if item >= self.n_items {
                continue;
            }
            let recency_w = match (times_opt, t_ref) {
                (Some(ts), Some(tref)) if self.recency_half_life > 0.0 && tref.is_finite() && ts[idx].is_finite() => {
                    2.0_f64.powf(-(tref - ts[idx]).max(0.0) / self.recency_half_life)
                }
                _ => 1.0,
            };
            let ev_w = events_opt
                .filter(|_| !event_scale.is_empty())
                .and_then(|es| event_scale.get(&es[idx]).copied())
                .unwrap_or(1.0);
            let h_w = recency_w * ev_w;
            if h_w > 0.0 && h_w.is_finite() {
                weighted.push((item, h_w));
            }
        }
        weighted
    }

    /// Score an explicit list of candidate item IDs using the exact same history weighting as [`Self::recommend_items`].
    ///
    /// Preserves candidate order and duplicates; rejects negative or out-of-bounds candidate IDs.
    pub fn score_candidates(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
        candidate_ids: &[i32],
    ) -> Result<Vec<f32>> {
        let mut cand_scores: AHashMap<i32, f64> = AHashMap::with_capacity(candidate_ids.len());
        for &cid in candidate_ids {
            if cid < 0 || (cid as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "candidate item_id {cid} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            cand_scores.entry(cid).or_insert(0.0);
        }
        if candidate_ids.is_empty() || history_items.is_empty() || self.n_items == 0 {
            return Ok(vec![0.0; candidate_ids.len()]);
        }

        let weighted = self.history_weights(history_items, history_times, history_events);
        for (item, h_w) in weighted {
            let start = self.indptr[item] as usize;
            let end = self.indptr[item + 1] as usize;
            for p in start..end {
                if let Some(acc) = cand_scores.get_mut(&self.indices[p]) {
                    *acc += h_w * (self.data[p] as f64);
                }
            }
        }

        Ok(candidate_ids.iter().map(|cid| cand_scores[cid] as f32).collect())
    }

    /// Recommend top-`k` items given a user/session interaction history.
    pub fn recommend_items(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
        k: usize,
        exclude_seen: bool,
    ) -> (Vec<i32>, Vec<f32>) {
        self.recommend_items_masked(history_items, history_times, history_events, k, exclude_seen, None)
    }

    /// Recommend top-`k` active items given a user/session interaction history.
    pub fn recommend_items_masked(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
        k: usize,
        exclude_seen: bool,
        active_mask: Option<&[bool]>,
    ) -> (Vec<i32>, Vec<f32>) {
        if k == 0 || self.n_items == 0 || history_items.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let seen: Option<AHashSet<usize>> = exclude_seen.then(|| history_items.iter().copied().collect());
        let weighted = self.history_weights(history_items, history_times, history_events);

        let mut scores: AHashMap<i32, f64> = AHashMap::new();
        for (item, h_w) in weighted {
            let start = self.indptr[item] as usize;
            let end = self.indptr[item + 1] as usize;
            for p in start..end {
                let nbr = self.indices[p];
                if seen.as_ref().is_some_and(|s| s.contains(&(nbr as usize))) {
                    continue;
                }
                if active_mask.is_some_and(|m| !m.get(nbr as usize).copied().unwrap_or(false)) {
                    continue;
                }
                *scores.entry(nbr).or_insert(0.0) += h_w * (self.data[p] as f64);
            }
        }

        if scores.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut candidates: Vec<(i32, f32)> = scores
            .into_iter()
            .filter_map(|(id, s)| {
                let sf = s as f32;
                (sf.is_finite() && sf > 0.0).then_some((id, sf))
            })
            .collect();
        if candidates.len() > k {
            candidates.select_nth_unstable_by(k - 1, cmp_score_desc);
            candidates.truncate(k);
        }
        candidates.sort_unstable_by(cmp_score_desc);
        candidates.into_iter().unzip()
    }

    /// Recommend top-`k` items for a batch of item histories.
    pub fn recommend_batch(&self, histories: &[Vec<usize>], k: usize, exclude_seen: bool) -> Vec<(Vec<i32>, Vec<f32>)> {
        #[cfg(feature = "parallel")]
        let out = histories
            .par_iter()
            .map(|h| self.recommend_items(h, None, None, k, exclude_seen))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out = histories
            .iter()
            .map(|h| self.recommend_items(h, None, None, k, exclude_seen))
            .collect();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_decay_and_max_gap_filtering() {
        let model = CoVisitation::new()
            .max_time_gap(5_000.0)
            .time_decay(TimeDecay::Inverse)
            .time_decay_tau(100.0)
            .alpha(0.0)
            .beta(0.0)
            .fit(&[vec![0, 1, 2]], Some(&[vec![0.0, 100.0, 10_000.0]]), None, 3)
            .unwrap();
        let (ids, scores) = model.similar_items(0, 5).unwrap();
        assert_eq!(ids, vec![1]);
        assert!((scores[0] - 0.5).abs() < 1e-6);

        let model2 = CoVisitation::new()
            .max_time_gap(0.0)
            .time_decay(TimeDecay::Exponential)
            .time_decay_tau(500.0)
            .alpha(0.0)
            .beta(0.0)
            .fit(&[vec![0, 1, 2]], Some(&[vec![0.0, 100.0, 1_000.0]]), None, 3)
            .unwrap();
        let (ids2, scores2) = model2.similar_items(0, 2).unwrap();
        assert_eq!(ids2, vec![1, 2]);
        assert!(scores2[0] > scores2[1]);
    }

    #[test]
    fn event_type_weighting_boosts_click_to_buy() {
        let model = CoVisitation::new()
            .alpha(0.0)
            .beta(0.0)
            .event_weights(vec![(0, 0, 1.0), (0, 1, 5.0)])
            .fit(&[vec![0, 1, 2]], None, Some(&[vec![0_u8, 0_u8, 1_u8]]), 3)
            .unwrap();
        let (ids, scores) = model.similar_items(0, 2).unwrap();
        assert_eq!(ids, vec![2, 1]);
        assert!((scores[0] / scores[1] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn popularity_debiasing_and_exclude_seen() {
        let sessions = vec![vec![0, 1], vec![0, 2], vec![3, 1], vec![4, 1], vec![5, 1]];
        let raw = CoVisitation::new()
            .alpha(0.0)
            .beta(0.0)
            .fit(&sessions, None, None, 6)
            .unwrap();
        let debiased = CoVisitation::new()
            .alpha(0.5)
            .beta(1.0)
            .fit(&sessions, None, None, 6)
            .unwrap();

        let (raw_ids, raw_scores) = raw.similar_items(0, 2).unwrap();
        assert_eq!(raw_ids, vec![1, 2]);
        assert!((raw_scores[0] - raw_scores[1]).abs() < 1e-6);

        let (deb_ids, deb_scores) = debiased.similar_items(0, 2).unwrap();
        assert_eq!(deb_ids, vec![2, 1]);
        assert!(deb_scores[0] > deb_scores[1]);

        let (rec_excl, _) = debiased.recommend_items(&[0, 2], None, None, 5, true);
        assert!(!rec_excl.contains(&0) && !rec_excl.contains(&2) && rec_excl.contains(&1));
        let (rec_incl, _) = debiased.recommend_items(&[0, 2], None, None, 5, false);
        assert!(rec_incl.contains(&2));
    }

    #[test]
    fn similar_items_batch_and_serde_round_trip() {
        let sessions = vec![vec![0, 1, 2], vec![1, 2, 3]];
        let model = CoVisitation::new()
            .symmetric(true)
            .event_weights(vec![(0, 1, 2.0)])
            .fit(&sessions, None, None, 4)
            .unwrap();
        assert_eq!(model.n_items(), 4);
        assert!(model.nnz() > 0);
        let (indptr, indices, data) = model.csr();
        let rebuilt = CoVisitationModel::from_csr(indptr.to_vec(), indices.to_vec(), data.to_vec(), 4).unwrap();
        assert_eq!(rebuilt.nnz(), model.nnz());

        let batch = model.recommend_batch(&[vec![0], vec![3]], 2, true);
        assert_eq!(batch.len(), 2);
        assert!(!batch[0].0.is_empty() && !batch[1].0.is_empty());
        assert!(model.similar_items(99, 2).is_err());

        #[cfg(feature = "serde")]
        {
            let json = serde_json::to_string(&model).unwrap();
            let decoded: CoVisitationModel = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded.n_items(), model.n_items());
            assert_eq!(decoded.csr(), model.csr());
        }
    }

    #[test]
    fn blend_prior_preserves_metadata_and_row_ordering() {
        use crate::recommend::graph_prior::RowNorm;

        let model = CoVisitation::new()
            .time_decay(TimeDecay::Exponential)
            .time_decay_tau(120.0)
            .recency_half_life(600.0)
            .event_weights(vec![(0, 1, 3.0), (1, 1, 5.0)])
            .alpha(0.0)
            .beta(0.0)
            .fit(&[vec![0, 1]], Some(&[vec![0.0, 10.0]]), Some(&[vec![0, 1]]), 3)
            .unwrap();
        let prior = SparsePrior::from_edges(3, &[0], &[2], &[1.0], None, None, true, RowNorm::L1).unwrap();
        let blended = model.blend_prior(&prior, 0.5, None, true).unwrap();

        assert_eq!(blended.time_decay(), TimeDecay::Exponential);
        assert_eq!(blended.time_decay_tau(), 120.0);
        assert_eq!(blended.recency_half_life, 600.0);
        assert_eq!(blended.event_weights, vec![(0, 1, 3.0), (1, 1, 5.0)]);

        let (ids, scores) = blended.similar_items(0, 2).unwrap();
        assert_eq!(ids.len(), 2);
        assert!(scores[0] >= scores[1]);
        assert!(ids.contains(&1) && ids.contains(&2));
    }

    #[test]
    fn masked_similar_batch_recommend_and_score_candidates() {
        let model = CoVisitation::new()
            .time_decay(TimeDecay::Inverse)
            .time_decay_tau(100.0)
            .recency_half_life(100.0)
            .event_weights(vec![(0, 0, 1.0), (1, 0, 3.0)])
            .alpha(0.0)
            .beta(0.0)
            .fit(
                &[vec![0, 1, 2], vec![0, 3]],
                Some(&[vec![0.0, 10.0, 20.0], vec![0.0, 5.0]]),
                Some(&[vec![0, 0, 0], vec![0, 0]]),
                4,
            )
            .unwrap();

        let mask = [true, false, true, true];
        let (sim_ids, _) = model.similar_items_masked(0, 2, Some(&mask)).unwrap();
        assert!(!sim_ids.contains(&1));
        assert_eq!(sim_ids.len(), 2);

        let batch = model.similar_items_batch(&[0, 1], 2, Some(&mask)).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].0, sim_ids);
        assert!(model.similar_items_masked(0, 1, Some(&[true])).is_err());

        let (rec_ids, rec_scores) =
            model.recommend_items_masked(&[0], Some(&[100.0]), Some(&[1]), 3, true, Some(&mask));
        assert!(!rec_ids.contains(&1));
        let cand_scores = model
            .score_candidates(&[0], Some(&[100.0]), Some(&[1]), &[rec_ids[0], 0, rec_ids[0]])
            .unwrap();
        assert_eq!(cand_scores.len(), 3);
        assert!((cand_scores[0] - rec_scores[0]).abs() < 1e-6);
        assert_eq!(cand_scores[1], 0.0);
        assert_eq!(cand_scores[0], cand_scores[2]);
        assert!(model.score_candidates(&[0], None, None, &[-1]).is_err());
        assert!(model.score_candidates(&[0], None, None, &[99]).is_err());
    }
}
