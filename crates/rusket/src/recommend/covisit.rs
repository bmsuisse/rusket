use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::scoring::cmp_score_desc;
use crate::recommend::graph_prior::{SparsePrior, blend_csr_graphs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(
    any(feature = "serde", feature = "safetensors"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum TimeDecay {
    #[default]
    Inverse,
    Exponential,
}

impl TimeDecay {
    #[inline]
    fn factor(self, dt: f64, tau: f64) -> f64 {
        let r = dt.max(0.0) / tau;
        match self {
            Self::Inverse => 1.0 / (1.0 + r),
            Self::Exponential => (-r).exp(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CoVisitation {
    pub max_time_gap: f64,
    pub time_decay: TimeDecay,
    pub time_decay_tau: f64,
    pub recency_half_life: f64,
    pub alpha: f32,
    pub beta: f32,
    pub top_k_neighbors: usize,
    pub max_session_len: usize,
    pub symmetric: bool,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max_time_gap(mut self, v: f64) -> Self {
        self.max_time_gap = v;
        self
    }

    pub fn time_decay(mut self, v: TimeDecay) -> Self {
        self.time_decay = v;
        self
    }

    pub fn time_decay_tau(mut self, v: f64) -> Self {
        self.time_decay_tau = v;
        self
    }

    pub fn recency_half_life(mut self, v: f64) -> Self {
        self.recency_half_life = v;
        self
    }

    pub fn alpha(mut self, v: f32) -> Self {
        self.alpha = v;
        self
    }

    pub fn beta(mut self, v: f32) -> Self {
        self.beta = v;
        self
    }

    pub fn top_k_neighbors(mut self, v: usize) -> Self {
        self.top_k_neighbors = v;
        self
    }

    pub fn max_session_len(mut self, v: usize) -> Self {
        self.max_session_len = v;
        self
    }

    pub fn symmetric(mut self, v: bool) -> Self {
        self.symmetric = v;
        self
    }

    pub fn event_weights(mut self, v: Vec<(u8, u8, f32)>) -> Self {
        self.event_weights = v;
        self
    }

    fn check_config(&self, n_items: usize) -> Result<()> {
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

    pub fn fit(
        &self,
        session_items: &[Vec<usize>],
        session_times: Option<&[Vec<f64>]>,
        session_events: Option<&[Vec<u8>]>,
        n_items: usize,
    ) -> Result<CoVisitationModel> {
        self.check_config(n_items)?;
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

        let mut latest_t = f64::NEG_INFINITY;
        let mut any_time = false;
        let mut degrees = vec![0.0f64; n_items];

        for (sid, items) in session_items.iter().enumerate() {
            if let Some(times) = session_times {
                let ts = &times[sid];
                if ts.len() != items.len() {
                    return Err(Error::InvalidShape(format!(
                        "session {sid}: times len {} != items len {}",
                        ts.len(),
                        items.len()
                    )));
                }
                for &t in ts {
                    if !t.is_finite() {
                        return Err(Error::InvalidParameter(format!(
                            "session {sid}: timestamp must be finite"
                        )));
                    }
                    latest_t = latest_t.max(t);
                    any_time = true;
                }
            }
            if let Some(events) = session_events
                && events[sid].len() != items.len()
            {
                return Err(Error::InvalidShape(format!(
                    "session {sid}: events len {} != items len {}",
                    events[sid].len(),
                    items.len()
                )));
            }
            for &it in items {
                if it >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "session {sid}: item index {it} >= n_items ({n_items})"
                    )));
                }
                degrees[it] += 1.0;
            }
        }

        if n_items == 0 || n_sessions == 0 || self.top_k_neighbors == 0 || self.max_session_len < 2 {
            return Ok(CoVisitationModel {
                n_items,
                indptr: vec![0i64; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                time_decay: self.time_decay,
                time_decay_tau: self.time_decay_tau,
                recency_half_life: self.recency_half_life,
                event_weights: self.event_weights.clone(),
            });
        }

        let pair_weights: AHashMap<(u8, u8), f64> =
            self.event_weights.iter().map(|&(s, d, w)| ((s, d), w as f64)).collect();
        let use_recency = any_time && self.recency_half_life > 0.0;
        let cap_gap = self.max_time_gap > 0.0;

        let mut graph: Vec<AHashMap<usize, f64>> = vec![AHashMap::new(); n_items];
        let mut perm: Vec<usize> = Vec::new();

        for (sid, items) in session_items.iter().enumerate() {
            if items.len() < 2 {
                continue;
            }
            let ts = session_times.map(|all| all[sid].as_slice());
            let evs = session_events.map(|all| all[sid].as_slice());

            perm.clear();
            perm.extend(0..items.len());
            if let Some(t) = ts
                && !t.windows(2).all(|w| w[0] <= w[1])
            {
                perm.sort_by(|&a, &b| t[a].total_cmp(&t[b]).then_with(|| a.cmp(&b)));
            }
            let window = &perm[items.len().saturating_sub(self.max_session_len)..];

            for (pos, &a) in window.iter().enumerate() {
                let src = items[a];
                for &b in &window[pos + 1..] {
                    let dst = items[b];
                    if src == dst {
                        continue;
                    }
                    let (dt, tb) = match ts {
                        Some(t) => ((t[b] - t[a]).max(0.0), t[b]),
                        None => (0.0, 0.0),
                    };
                    if ts.is_some() && cap_gap && dt > self.max_time_gap {
                        break;
                    }
                    let tw = if ts.is_some() {
                        self.time_decay.factor(dt, self.time_decay_tau)
                    } else {
                        1.0
                    };
                    let rw = if use_recency {
                        2.0f64.powf(-(latest_t - tb).max(0.0) / self.recency_half_life)
                    } else {
                        1.0
                    };
                    let ew = evs
                        .and_then(|ev| pair_weights.get(&(ev[a], ev[b])).copied())
                        .unwrap_or(1.0);
                    let weight = tw * rw * ew;
                    if weight > 0.0 && weight.is_finite() {
                        *graph[src].entry(dst).or_insert(0.0) += weight;
                        if self.symmetric {
                            *graph[dst].entry(src).or_insert(0.0) += weight;
                        }
                    }
                }
            }
        }

        let (alpha, beta, top_k) = (self.alpha as f64, self.beta as f64, self.top_k_neighbors);
        let finalize_row = |(i, edges): (usize, &AHashMap<usize, f64>)| -> Vec<(i32, f32)> {
            if edges.is_empty() {
                return Vec::new();
            }
            let src_norm = if alpha > 0.0 { degrees[i].powf(alpha) } else { 1.0 };
            if src_norm <= 0.0 || !src_norm.is_finite() {
                return Vec::new();
            }
            let mut row: Vec<(i32, f32)> = Vec::with_capacity(edges.len());
            for (&j, &raw_w) in edges {
                if j == i {
                    continue;
                }
                let dst_norm = if beta > 0.0 { degrees[j].powf(beta) } else { 1.0 };
                if dst_norm <= 0.0 || !dst_norm.is_finite() {
                    continue;
                }
                let score = (raw_w / (src_norm * dst_norm)) as f32;
                if score > 0.0 && score.is_finite() {
                    row.push((j as i32, score));
                }
            }
            if row.len() > top_k {
                row.select_nth_unstable_by(top_k - 1, cmp_score_desc);
                row.truncate(top_k);
            }
            row.sort_unstable_by(cmp_score_desc);
            row
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<Vec<(i32, f32)>> = graph.par_iter().enumerate().map(finalize_row).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Vec<(i32, f32)>> = graph.iter().enumerate().map(finalize_row).collect();

        let nnz: usize = rows.iter().map(Vec::len).sum();
        let mut indptr = Vec::with_capacity(n_items + 1);
        let mut indices = Vec::with_capacity(nnz);
        let mut data = Vec::with_capacity(nnz);
        indptr.push(0i64);
        for row in rows {
            for (col, val) in row {
                indices.push(col);
                data.push(val);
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

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "CoVisitationModelWire"))]
pub struct CoVisitationModel {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    time_decay: TimeDecay,
    #[cfg_attr(feature = "serde", serde(default = "default_decay_tau"))]
    time_decay_tau: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    recency_half_life: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    event_weights: Vec<(u8, u8, f32)>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct CoVisitationModelWire {
    n_items: usize,
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    #[serde(default)]
    time_decay: TimeDecay,
    #[serde(default = "default_decay_tau")]
    time_decay_tau: f64,
    #[serde(default)]
    recency_half_life: f64,
    #[serde(default)]
    event_weights: Vec<(u8, u8, f32)>,
}

#[cfg(feature = "serde")]
impl TryFrom<CoVisitationModelWire> for CoVisitationModel {
    type Error = String;

    fn try_from(wire: CoVisitationModelWire) -> std::result::Result<Self, Self::Error> {
        let model = Self {
            n_items: wire.n_items,
            indptr: wire.indptr,
            indices: wire.indices,
            data: wire.data,
            time_decay: wire.time_decay,
            time_decay_tau: wire.time_decay_tau,
            recency_half_life: wire.recency_half_life,
            event_weights: wire.event_weights,
        };
        model
            .validate()
            .map_err(|e| format!("invalid CoVisitationModel state: {e}"))?;
        Ok(model)
    }
}

#[cfg(feature = "serde")]
fn default_decay_tau() -> f64 {
    3_600.0
}

impl CoVisitationModel {
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    pub fn csr(&self) -> (&[i64], &[i32], &[f32]) {
        (&self.indptr, &self.indices, &self.data)
    }

    pub fn time_decay(&self) -> TimeDecay {
        self.time_decay
    }

    pub fn time_decay_tau(&self) -> f64 {
        self.time_decay_tau
    }

    pub fn recency_half_life(&self) -> f64 {
        self.recency_half_life
    }

    pub fn event_weights(&self) -> &[(u8, u8, f32)] {
        &self.event_weights
    }

    pub fn validate(&self) -> Result<()> {
        if i32::try_from(self.n_items).is_err() {
            return Err(Error::CapacityExceeded(format!(
                "n_items ({}) exceeds i32::MAX",
                self.n_items
            )));
        }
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
        let nnz = usize::try_from(*self.indptr.last().unwrap_or(&0))
            .map_err(|_| Error::InvalidSparseMatrix("indptr last entry exceeds usize".into()))?;
        if self.indices.len() != nnz || self.data.len() != nnz {
            return Err(Error::InvalidSparseMatrix(format!(
                "indices len ({}) and data len ({}) must equal indptr last ({nnz})",
                self.indices.len(),
                self.data.len()
            )));
        }
        if let Some(&bad) = self.indices.iter().find(|&&c| c < 0 || (c as usize) >= self.n_items) {
            return Err(Error::InvalidSparseMatrix(format!(
                "column index {bad} out of bounds for n_items ({})",
                self.n_items
            )));
        }
        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidSparseMatrix(
                "similarity data values must be finite".into(),
            ));
        }
        if !self.time_decay_tau.is_finite() || self.time_decay_tau <= 0.0 {
            return Err(Error::InvalidParameter("time_decay_tau must be finite and > 0".into()));
        }
        if !self.recency_half_life.is_finite() || self.recency_half_life < 0.0 {
            return Err(Error::InvalidParameter(
                "recency_half_life must be finite and >= 0".into(),
            ));
        }
        for &(src, dst, w) in &self.event_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "event weight for ({src}, {dst}) must be finite and >= 0"
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        n_items: usize,
        indptr: Vec<i64>,
        indices: Vec<i32>,
        data: Vec<f32>,
        time_decay: TimeDecay,
        time_decay_tau: f64,
        recency_half_life: f64,
        event_weights: Vec<(u8, u8, f32)>,
    ) -> Result<Self> {
        let model = Self {
            n_items,
            indptr,
            indices,
            data,
            time_decay,
            time_decay_tau,
            recency_half_life,
            event_weights,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn from_csr(indptr: Vec<i64>, indices: Vec<i32>, data: Vec<f32>, n_items: usize) -> Result<Self> {
        Self::from_parts(
            n_items,
            indptr,
            indices,
            data,
            TimeDecay::Inverse,
            3_600.0,
            0.0,
            Vec::new(),
        )
    }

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

    pub fn similar_items(&self, item_id: usize, k: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        self.similar_items_masked(item_id, k, None)
    }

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
        let lo = self.indptr[item_id] as usize;
        let hi = self.indptr[item_id + 1] as usize;
        let cap = k.min(hi - lo);
        let mut ids = Vec::with_capacity(cap);
        let mut vals = Vec::with_capacity(cap);
        for p in lo..hi {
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
        let run = |&id: &usize| self.similar_items_masked(id, k, active_mask);
        #[cfg(feature = "parallel")]
        return item_ids.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return item_ids.iter().map(run).collect();
    }

    fn weighted_history(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
    ) -> Vec<(usize, f64)> {
        let ts = history_times.filter(|t| t.len() == history_items.len());
        let evs = history_events.filter(|e| e.len() == history_items.len());
        let tref = ts.map(|v| {
            v.iter()
                .copied()
                .filter(|x| x.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });

        let mut ev_max: AHashMap<u8, f64> = AHashMap::new();
        if evs.is_some() {
            for &(src, _dst, w) in &self.event_weights {
                ev_max
                    .entry(src)
                    .and_modify(|cur| *cur = cur.max(w as f64))
                    .or_insert(w as f64);
            }
        }

        let mut out = Vec::with_capacity(history_items.len());
        for (pos, &item) in history_items.iter().enumerate() {
            if item >= self.n_items {
                continue;
            }
            let rw = match (ts, tref) {
                (Some(t), Some(top)) if self.recency_half_life > 0.0 && top.is_finite() && t[pos].is_finite() => {
                    2.0f64.powf(-(top - t[pos]).max(0.0) / self.recency_half_life)
                }
                _ => 1.0,
            };
            let ew = match evs {
                Some(e) if !ev_max.is_empty() => ev_max.get(&e[pos]).copied().unwrap_or(1.0),
                _ => 1.0,
            };
            let w = rw * ew;
            if w > 0.0 && w.is_finite() {
                out.push((item, w));
            }
        }
        out
    }

    pub fn score_candidates(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
        candidate_ids: &[i32],
    ) -> Result<Vec<f32>> {
        let mut scores: AHashMap<i32, f64> = AHashMap::with_capacity(candidate_ids.len());
        for &cid in candidate_ids {
            if cid < 0 || (cid as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "candidate item_id {cid} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            scores.entry(cid).or_insert(0.0);
        }
        if candidate_ids.is_empty() || history_items.is_empty() || self.n_items == 0 {
            return Ok(vec![0.0; candidate_ids.len()]);
        }

        for (item, hw) in self.weighted_history(history_items, history_times, history_events) {
            for p in self.indptr[item] as usize..self.indptr[item + 1] as usize {
                if let Some(slot) = scores.get_mut(&self.indices[p]) {
                    *slot += hw * self.data[p] as f64;
                }
            }
        }
        Ok(candidate_ids.iter().map(|cid| scores[cid] as f32).collect())
    }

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
        let mut acc: AHashMap<i32, f64> = AHashMap::new();

        for (item, hw) in self.weighted_history(history_items, history_times, history_events) {
            for p in self.indptr[item] as usize..self.indptr[item + 1] as usize {
                let nbr = self.indices[p];
                if seen.as_ref().is_some_and(|s| s.contains(&(nbr as usize))) {
                    continue;
                }
                if active_mask.is_some_and(|m| !m.get(nbr as usize).copied().unwrap_or(false)) {
                    continue;
                }
                *acc.entry(nbr).or_insert(0.0) += hw * self.data[p] as f64;
            }
        }

        let mut ranked: Vec<(i32, f32)> = acc
            .into_iter()
            .filter_map(|(id, total)| {
                let sc = total as f32;
                (sc.is_finite() && sc > 0.0).then_some((id, sc))
            })
            .collect();
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k - 1, cmp_score_desc);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(cmp_score_desc);
        ranked.into_iter().unzip()
    }

    pub fn recommend_batch(&self, histories: &[Vec<usize>], k: usize, exclude_seen: bool) -> Vec<(Vec<i32>, Vec<f32>)> {
        let run = |h: &Vec<usize>| self.recommend_items(h, None, None, k, exclude_seen);
        #[cfg(feature = "parallel")]
        return histories.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return histories.iter().map(run).collect();
    }
}

#[cfg(test)]
#[path = "covisit_tests.rs"]
mod tests;
