use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Cosine,
    InnerProduct,
}

pub type AnnMetric = DistanceMetric;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AnnNode {
    Split {
        normal_offset: u32,
        threshold: f32,
        left: u32,
        right: u32,
    },
    Leaf {
        start: u32,
        end: u32,
    },
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnnIndexState {
    pub metric: DistanceMetric,
    pub n_samples: usize,
    pub n_features: usize,
    pub data: Vec<f32>,
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub n_trees: usize,
    pub entry_point: u32,
    pub max_level: usize,
    pub levels: Vec<u8>,
    pub layers: Vec<Vec<Vec<u32>>>,
    pub extra_entries: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct AnnIndex {
    metric: DistanceMetric,
    n_samples: usize,
    n_features: usize,
    data: Vec<f32>,
    m: usize,
    m_max0: usize,
    ef_construction: usize,
    n_trees: usize,
    entry_point: u32,
    max_level: usize,
    levels: Vec<u8>,
    layers: Vec<Vec<Vec<u32>>>,
    extra_entries: Vec<u32>,
}

// Ordered by ascending distance then ascending node id; wrap in `Reverse` for a min-heap.
#[derive(Clone, Copy)]
struct ScoredNode {
    dist: f32,
    id: u32,
}

impl PartialEq for ScoredNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist).is_eq() && self.id == other.id
    }
}
impl Eq for ScoredNode {}
impl PartialOrd for ScoredNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ScoredNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.total_cmp(&other.dist).then_with(|| self.id.cmp(&other.id))
    }
}

struct VisitBits {
    words: Vec<u64>,
}

impl VisitBits {
    fn new(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
        }
    }

    fn reset(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn mark(&mut self, idx: usize) -> bool {
        let mask = 1u64 << (idx & 63);
        let slot = &mut self.words[idx >> 6];
        let fresh = (*slot & mask) == 0;
        *slot |= mask;
        fresh
    }
}

#[inline]
fn l2_normalize_into(src: &[f32], dst: &mut [f32]) {
    let mag = simd::norm(src);
    if mag > 0.0 && mag.is_finite() {
        let inv = 1.0 / mag;
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = v * inv;
        }
    } else {
        dst.fill(0.0);
    }
}

// Returns squared L2 for Euclidean to avoid sqrt inside graph traversal; sqrt is applied on output.
#[inline]
fn raw_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Euclidean => simd::dist_sq(a, b),
        DistanceMetric::Cosine => 1.0 - simd::dot(a, b),
        DistanceMetric::InnerProduct => -simd::dot(a, b),
    }
}

#[inline]
fn output_distance(metric: DistanceMetric, raw: f32) -> f32 {
    match metric {
        DistanceMetric::Euclidean => raw.max(0.0).sqrt(),
        DistanceMetric::Cosine | DistanceMetric::InnerProduct => raw,
    }
}

#[inline]
fn row_slice(data: &[f32], dim: usize, id: u32) -> &[f32] {
    let base = id as usize * dim;
    &data[base..base + dim]
}

fn greedy_descend(
    data: &[f32],
    dim: usize,
    metric: DistanceMetric,
    layer: &[Vec<u32>],
    query: &[f32],
    mut cur: u32,
    mut cur_d: f32,
) -> (u32, f32) {
    loop {
        let mut improved = false;
        for &nb in &layer[cur as usize] {
            let d = raw_distance(metric, query, row_slice(data, dim, nb));
            if d.is_finite() && d.total_cmp(&cur_d).is_lt() {
                cur = nb;
                cur_d = d;
                improved = true;
            }
        }
        if !improved {
            return (cur, cur_d);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn beam_search_layer(
    data: &[f32],
    dim: usize,
    metric: DistanceMetric,
    layer: &[Vec<u32>],
    query: &[f32],
    seeds: &[u32],
    ef: usize,
    visited: &mut VisitBits,
) -> Vec<ScoredNode> {
    visited.reset();
    let mut frontier: BinaryHeap<Reverse<ScoredNode>> = BinaryHeap::with_capacity(ef.saturating_mul(2));
    let mut best: BinaryHeap<ScoredNode> = BinaryHeap::with_capacity(ef + 1);

    for &s in seeds {
        if !visited.mark(s as usize) {
            continue;
        }
        let d = raw_distance(metric, query, row_slice(data, dim, s));
        if !d.is_finite() {
            continue;
        }
        let node = ScoredNode { dist: d, id: s };
        frontier.push(Reverse(node));
        best.push(node);
        if best.len() > ef {
            best.pop();
        }
    }

    while let Some(Reverse(curr)) = frontier.pop() {
        let worst = best.peek().map_or(f32::INFINITY, |n| n.dist);
        if best.len() >= ef && curr.dist.total_cmp(&worst).is_gt() {
            break;
        }
        for &nb in &layer[curr.id as usize] {
            if !visited.mark(nb as usize) {
                continue;
            }
            let d = raw_distance(metric, query, row_slice(data, dim, nb));
            if !d.is_finite() {
                continue;
            }
            let bound = best.peek().map_or(f32::INFINITY, |n| n.dist);
            if best.len() < ef || d.total_cmp(&bound).is_lt() {
                let node = ScoredNode { dist: d, id: nb };
                frontier.push(Reverse(node));
                best.push(node);
                if best.len() > ef {
                    best.pop();
                }
            }
        }
    }

    let mut out = best.into_vec();
    out.sort_unstable();
    out
}

// HNSW RNG-diversified neighbor selection (keeps pruned candidates as fallback); skipped for MIPS.
fn pick_neighbors(
    data: &[f32],
    dim: usize,
    metric: DistanceMetric,
    sorted_cands: &[ScoredNode],
    max_deg: usize,
    self_id: u32,
) -> Vec<u32> {
    if metric == DistanceMetric::InnerProduct {
        return sorted_cands
            .iter()
            .filter(|c| c.id != self_id)
            .take(max_deg)
            .map(|c| c.id)
            .collect();
    }

    let mut kept = Vec::with_capacity(max_deg);
    let mut overflow = Vec::new();
    for cand in sorted_cands {
        if cand.id == self_id {
            continue;
        }
        if kept.len() >= max_deg {
            break;
        }
        let c_vec = row_slice(data, dim, cand.id);
        let occluded = kept.iter().any(|&sel| {
            raw_distance(metric, c_vec, row_slice(data, dim, sel))
                .total_cmp(&cand.dist)
                .is_lt()
        });
        if occluded {
            overflow.push(cand.id);
        } else {
            kept.push(cand.id);
        }
    }
    for id in overflow {
        if kept.len() >= max_deg {
            break;
        }
        kept.push(id);
    }
    kept
}

fn shrink_adjacency(
    data: &[f32],
    dim: usize,
    metric: DistanceMetric,
    owner: u32,
    adj: &[u32],
    max_deg: usize,
) -> Vec<u32> {
    let owner_vec = row_slice(data, dim, owner);
    let mut scored: Vec<ScoredNode> = adj
        .iter()
        .filter(|&&nb| nb != owner)
        .filter_map(|&nb| {
            let d = raw_distance(metric, owner_vec, row_slice(data, dim, nb));
            d.is_finite().then_some(ScoredNode { dist: d, id: nb })
        })
        .collect();
    scored.sort_unstable();
    scored.dedup_by_key(|c| c.id);
    pick_neighbors(data, dim, metric, &scored, max_deg, owner)
}

impl AnnIndex {
    pub fn build(
        data: &[f32],
        n_samples: usize,
        n_features: usize,
        n_trees: usize,
        leaf_size: usize,
        metric: DistanceMetric,
        seed: u64,
    ) -> Result<Self> {
        if n_samples == 0 || n_features == 0 {
            return Err(Error::InvalidShape(
                "data must have at least one sample and feature".into(),
            ));
        }
        let expected = n_samples
            .checked_mul(n_features)
            .ok_or_else(|| Error::CapacityExceeded("data matrix size overflows usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} != {n_samples} * {n_features}",
                data.len()
            )));
        }
        if n_trees == 0 {
            return Err(Error::InvalidParameter("n_trees must be >= 1".into()));
        }

        let mut stored = vec![0.0f32; expected];
        if metric == DistanceMetric::Cosine {
            for (src, dst) in data.chunks_exact(n_features).zip(stored.chunks_exact_mut(n_features)) {
                l2_normalize_into(src, dst);
            }
        } else {
            stored.copy_from_slice(data);
        }

        let m = leaf_size.clamp(16, 48);
        let m_max0 = m.saturating_mul(2);
        let ef_construction = n_trees.saturating_mul(16).clamp(160, 400);
        let inv_ln_m = 1.0 / (m as f64).ln();

        let mut rng = XorShift64::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let levels: Vec<u8> = (0..n_samples)
            .map(|_| {
                let u = rng.next_f64().clamp(1e-12, 1.0);
                ((-u.ln() * inv_ln_m).floor() as usize).min(16) as u8
            })
            .collect();

        let peak_lvl = levels.iter().copied().max().unwrap_or(0) as usize;
        let mut layers: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); n_samples]; peak_lvl + 1];
        let mut visited = VisitBits::new(n_samples);

        let first_valid = (0..n_samples)
            .find(|&i| row_slice(&stored, n_features, i as u32).iter().all(|v| v.is_finite()))
            .unwrap_or(0);
        let mut entry_point = first_valid as u32;
        let mut max_level = levels[first_valid] as usize;

        for idx in 0..n_samples {
            if idx == first_valid {
                continue;
            }
            let node_id = idx as u32;
            let node_lvl = levels[idx] as usize;
            let vec_q = row_slice(&stored, n_features, node_id);

            let mut cur = entry_point;
            let mut cur_d = raw_distance(metric, vec_q, row_slice(&stored, n_features, cur));
            if max_level > node_lvl {
                for lvl in (node_lvl + 1..=max_level).rev() {
                    (cur, cur_d) = greedy_descend(&stored, n_features, metric, &layers[lvl], vec_q, cur, cur_d);
                }
            }

            let mut seeds = vec![cur];
            for lvl in (0..=max_level.min(node_lvl)).rev() {
                let cap = if lvl == 0 { m_max0 } else { m };
                let found = beam_search_layer(
                    &stored,
                    n_features,
                    metric,
                    &layers[lvl],
                    vec_q,
                    &seeds,
                    ef_construction,
                    &mut visited,
                );
                let neighbors = pick_neighbors(&stored, n_features, metric, &found, cap, node_id);
                layers[lvl][idx] = neighbors.clone();

                for nb in neighbors {
                    let adj = &mut layers[lvl][nb as usize];
                    if !adj.contains(&node_id) {
                        adj.push(node_id);
                    }
                    if adj.len() > cap {
                        layers[lvl][nb as usize] = shrink_adjacency(&stored, n_features, metric, nb, adj, cap);
                    }
                }

                seeds.clear();
                seeds.extend(found.iter().take(4).map(|c| c.id));
                if seeds.is_empty() {
                    seeds.push(cur);
                }
            }

            if node_lvl > max_level {
                max_level = node_lvl;
                entry_point = node_id;
            }
        }

        // Seed MIPS queries from top-norm vectors so traversal starts near large inner-product hubs.
        let extra_entries = if metric == DistanceMetric::InnerProduct {
            let mut norms: Vec<(f32, u32)> = (0..n_samples)
                .filter_map(|i| {
                    let v = row_slice(&stored, n_features, i as u32);
                    if v.iter().any(|x| !x.is_finite()) {
                        return None;
                    }
                    let nsq = simd::dot(v, v);
                    nsq.is_finite().then_some((nsq, i as u32))
                })
                .collect();
            norms.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut top: Vec<u32> = norms.into_iter().take(16).map(|(_, id)| id).collect();
            if !top.contains(&entry_point) {
                top.push(entry_point);
            }
            top
        } else {
            Vec::new()
        };

        Ok(Self {
            metric,
            n_samples,
            n_features,
            data: stored,
            m,
            m_max0,
            ef_construction,
            n_trees,
            entry_point,
            max_level,
            levels,
            layers,
            extra_entries,
        })
    }

    pub fn kneighbors(
        &self,
        queries: &[f32],
        n_queries: usize,
        n_neighbors: usize,
        search_k: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let expected = n_queries
            .checked_mul(self.n_features)
            .ok_or_else(|| Error::CapacityExceeded("query matrix size overflows usize".into()))?;
        if queries.len() != expected {
            return Err(Error::InvalidShape(format!(
                "queries length {} != {n_queries} * {}",
                queries.len(),
                self.n_features
            )));
        }
        if n_neighbors == 0 || n_queries == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let default_ef = n_neighbors
            .saturating_mul(self.n_trees.max(8))
            .max(128)
            .min(self.n_samples);
        let ef = search_k.unwrap_or(default_ef).max(n_neighbors).min(self.n_samples);

        let eval_query = |q_idx: usize| -> (Vec<u32>, Vec<f32>) {
            let raw_q = &queries[q_idx * self.n_features..(q_idx + 1) * self.n_features];
            let mut norm_q = Vec::new();
            let q: &[f32] = if self.metric == DistanceMetric::Cosine {
                norm_q.resize(self.n_features, 0.0);
                l2_normalize_into(raw_q, &mut norm_q);
                &norm_q
            } else {
                raw_q
            };

            let mut visited = VisitBits::new(self.n_samples);
            let single_entry;
            let seeds: &[u32] = if !self.extra_entries.is_empty() {
                &self.extra_entries
            } else {
                let mut cur = self.entry_point;
                let mut cur_d = raw_distance(self.metric, q, row_slice(&self.data, self.n_features, cur));
                for lvl in (1..=self.max_level).rev() {
                    (cur, cur_d) = greedy_descend(
                        &self.data,
                        self.n_features,
                        self.metric,
                        &self.layers[lvl],
                        q,
                        cur,
                        cur_d,
                    );
                }
                single_entry = [cur];
                &single_entry
            };

            let found = beam_search_layer(
                &self.data,
                self.n_features,
                self.metric,
                &self.layers[0],
                q,
                seeds,
                ef,
                &mut visited,
            );
            let mut ids = vec![u32::MAX; n_neighbors];
            let mut dists = vec![f32::INFINITY; n_neighbors];
            for (slot, item) in found.into_iter().take(n_neighbors).enumerate() {
                ids[slot] = item.id;
                dists[slot] = output_distance(self.metric, item.dist);
            }
            (ids, dists)
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<_> = (0..n_queries).into_par_iter().map(eval_query).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<_> = (0..n_queries).map(eval_query).collect();

        let mut all_ids = Vec::with_capacity(n_queries * n_neighbors);
        let mut all_dists = Vec::with_capacity(n_queries * n_neighbors);
        for (ids, dists) in rows {
            all_ids.extend_from_slice(&ids);
            all_dists.extend_from_slice(&dists);
        }
        Ok((all_ids, all_dists))
    }

    pub fn search(&self, query: &[f32], k: usize, ef_search: Option<usize>) -> Result<(Vec<u32>, Vec<f32>)> {
        self.kneighbors(query, 1, k, ef_search)
    }

    pub fn search_batch(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.kneighbors(queries, n_queries, k, ef_search)
    }

    pub fn get_state(&self) -> AnnIndexState {
        AnnIndexState {
            metric: self.metric,
            n_samples: self.n_samples,
            n_features: self.n_features,
            data: self.data.clone(),
            m: self.m,
            m_max0: self.m_max0,
            ef_construction: self.ef_construction,
            n_trees: self.n_trees,
            entry_point: self.entry_point,
            max_level: self.max_level,
            levels: self.levels.clone(),
            layers: self.layers.clone(),
            extra_entries: self.extra_entries.clone(),
        }
    }

    pub fn to_state(&self) -> AnnIndexState {
        self.get_state()
    }

    pub fn from_state(state: AnnIndexState) -> Result<Self> {
        if state.n_samples == 0 || state.n_features == 0 {
            return Err(Error::InvalidModel("state must have >= 1 sample and feature".into()));
        }
        let expected = state
            .n_samples
            .checked_mul(state.n_features)
            .ok_or_else(|| Error::InvalidModel("state dimensions overflow".into()))?;
        if state.data.len() != expected {
            return Err(Error::InvalidModel(format!(
                "state data len {} != {expected}",
                state.data.len()
            )));
        }
        if (state.entry_point as usize) >= state.n_samples {
            return Err(Error::InvalidModel("entry_point out of bounds".into()));
        }
        if state.layers.is_empty() || state.max_level >= state.layers.len() {
            return Err(Error::InvalidModel("invalid layers or max_level".into()));
        }
        if state.levels.len() != state.n_samples {
            return Err(Error::InvalidModel("levels length mismatch".into()));
        }
        for (lvl, layer) in state.layers.iter().enumerate() {
            if layer.len() != state.n_samples {
                return Err(Error::InvalidModel(format!("layer {lvl} length mismatch")));
            }
            if layer.iter().flatten().any(|&nb| nb as usize >= state.n_samples) {
                return Err(Error::InvalidModel(format!("layer {lvl} has out-of-bounds neighbor")));
            }
        }
        if state.extra_entries.iter().any(|&ep| ep as usize >= state.n_samples) {
            return Err(Error::InvalidModel("extra_entries contains out-of-bounds id".into()));
        }
        Ok(Self {
            metric: state.metric,
            n_samples: state.n_samples,
            n_features: state.n_features,
            data: state.data,
            m: state.m,
            m_max0: state.m_max0,
            ef_construction: state.ef_construction,
            n_trees: state.n_trees,
            entry_point: state.entry_point,
            max_level: state.max_level,
            levels: state.levels,
            layers: state.layers,
            extra_entries: state.extra_entries,
        })
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    #[inline]
    pub fn metric(&self) -> DistanceMetric {
        self.metric
    }

    #[inline]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_gaussian(rng: &mut XorShift64) -> f32 {
        // Box-Muller transform for deterministic standard normal draws.
        let u1 = rng.next_f64().clamp(1e-12, 1.0);
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }

    fn exact_top_k(data: &[f32], n: usize, d: usize, query: &[f32], k: usize, metric: DistanceMetric) -> Vec<u32> {
        let mut q_norm = vec![0.0f32; d];
        let q = if metric == DistanceMetric::Cosine {
            l2_normalize_into(query, &mut q_norm);
            &q_norm
        } else {
            query
        };
        let mut dists: Vec<(f32, u32)> = (0..n)
            .map(|i| {
                let raw = raw_distance(metric, q, &data[i * d..(i + 1) * d]);
                (raw, i as u32)
            })
            .collect();
        dists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        dists.into_iter().take(k).map(|(_, id)| id).collect()
    }

    #[test]
    fn hnsw_recall_at_10_gaussian_2000x64() {
        let (n, d, n_queries, k) = (2_000, 64, 100, 10);
        let mut rng = XorShift64::new(0x5eed_cafe_1234_5678);
        let data: Vec<f32> = (0..n * d).map(|_| next_gaussian(&mut rng)).collect();
        let queries: Vec<f32> = (0..n_queries * d).map(|_| next_gaussian(&mut rng)).collect();

        for &metric in &[
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
            DistanceMetric::InnerProduct,
        ] {
            let index = AnnIndex::build(&data, n, d, 12, 24, metric, 42).unwrap();
            let (idxs, dists) = index.search_batch(&queries, n_queries, k, Some(128)).unwrap();
            assert_eq!(idxs.len(), n_queries * k);
            assert_eq!(dists.len(), n_queries * k);

            let mut ref_data = data.clone();
            if metric == DistanceMetric::Cosine {
                for r in 0..n {
                    let src = data[r * d..(r + 1) * d].to_vec();
                    l2_normalize_into(&src, &mut ref_data[r * d..(r + 1) * d]);
                }
            }

            let mut hits = 0usize;
            for q in 0..n_queries {
                let gt = exact_top_k(&ref_data, n, d, &queries[q * d..(q + 1) * d], k, metric);
                let got = &idxs[q * k..(q + 1) * k];
                for &g in got {
                    if gt.contains(&g) {
                        hits += 1;
                    }
                }
            }
            let recall = hits as f64 / (n_queries * k) as f64;
            assert!(recall >= 0.95, "metric {metric:?} recall@{k} = {recall:.4} < 0.95");
        }
    }

    #[test]
    fn hnsw_determinism_and_state_roundtrip() {
        let (n, d, k) = (256, 32, 10);
        let mut rng = XorShift64::new(99);
        let data: Vec<f32> = (0..n * d).map(|_| next_gaussian(&mut rng)).collect();
        let queries: Vec<f32> = (0..16 * d).map(|_| next_gaussian(&mut rng)).collect();

        let idx_a = AnnIndex::build(&data, n, d, 10, 16, DistanceMetric::Cosine, 77).unwrap();
        let idx_b = AnnIndex::build(&data, n, d, 10, 16, DistanceMetric::Cosine, 77).unwrap();

        let (ia, da) = idx_a.search_batch(&queries, 16, k, Some(64)).unwrap();
        let (ib, db) = idx_b.search_batch(&queries, 16, k, Some(64)).unwrap();
        assert_eq!(ia, ib);
        assert_eq!(da, db);

        let restored = AnnIndex::from_state(idx_a.to_state()).unwrap();
        let (ir, dr) = restored.search_batch(&queries, 16, k, Some(64)).unwrap();
        assert_eq!(ia, ir);
        assert_eq!(da, dr);

        // Single-query convenience matches batch row 0.
        let (s_idx, s_dist) = idx_a.search(&queries[..d], k, Some(64)).unwrap();
        assert_eq!(s_idx, &ia[..k]);
        assert_eq!(s_dist, &da[..k]);
    }
}
