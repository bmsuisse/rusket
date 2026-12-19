//! Hierarchical Navigable Small World (HNSW) approximate nearest neighbor index.
//!
//! Supports Euclidean (L2), Cosine, and InnerProduct (MIPS) metrics using
//! SIMD-accelerated vector kernels, RNG-diversified neighbor pruning,
//! deterministic seeding, parallel batch queries, and explicit state
//! serialization.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

/// Distance / similarity metric used by [`AnnIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DistanceMetric {
    /// Euclidean (L2) distance. Smaller is closer.
    #[default]
    Euclidean,
    /// Cosine distance `1.0 - cosine_similarity(a, b)`. Smaller is closer.
    Cosine,
    /// Negative inner product `-dot(a, b)` for Maximum Inner Product Search (MIPS). Smaller is closer.
    InnerProduct,
}

/// Alias for [`DistanceMetric`].
pub type AnnMetric = DistanceMetric;

/// Node descriptor retained for API compatibility inside [`AnnIndex`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AnnNode {
    /// Internal hyperplane split node.
    Split {
        /// Unit-normalized split normal vector offset inside `split_normals`.
        normal_offset: u32,
        /// Split threshold (`dot(normal, x) <= threshold` goes left).
        threshold: f32,
        /// Index of left child node.
        left: u32,
        /// Index of right child node.
        right: u32,
    },
    /// Leaf node covering `leaf_indices[start..end]`.
    Leaf {
        /// Inclusive start offset into `leaf_indices`.
        start: u32,
        /// Exclusive end offset into `leaf_indices`.
        end: u32,
    },
}

/// Serializable snapshot of an [`AnnIndex`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnnIndexState {
    /// Distance metric used when building the index.
    pub metric: DistanceMetric,
    /// Number of indexed vectors.
    pub n_samples: usize,
    /// Dimensionality of each vector.
    pub n_features: usize,
    /// Row-major indexed vector data (unit-normalized if `metric == Cosine`).
    pub data: Vec<f32>,
    /// Maximum number of neighbors per node on upper layers (`level >= 1`).
    pub m: usize,
    /// Maximum number of neighbors per node on layer `0`.
    pub m_max0: usize,
    /// Construction beam width used when building the graph.
    pub ef_construction: usize,
    /// Caller-supplied forest size hint retained for API parity.
    pub n_trees: usize,
    /// Entry-point node id at `max_level`.
    pub entry_point: u32,
    /// Maximum active layer index (0-based).
    pub max_level: usize,
    /// Assigned level for each node (`len == n_samples`).
    pub levels: Vec<u8>,
    /// Adjacency lists grouped by layer: `layers[level][node_id]`.
    /// For `level >= 1`, only nodes with `levels[node_id] >= level` have non-empty lists.
    pub layers: Vec<Vec<Vec<u32>>>,
    /// Extra seed entry points on layer 0 for high-recall MIPS search.
    pub extra_entries: Vec<u32>,
}

/// Approximate nearest neighbor index backed by a multi-layer HNSW graph.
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

/// Candidate ordered as a **min-heap** (smallest distance popped first).
#[derive(Clone, Copy)]
struct MinCandidate {
    dist: f32,
    idx: u32,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist).is_eq() && self.idx == other.idx
    }
}
impl Eq for MinCandidate {}
impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Candidate ordered as a **max-heap** (largest distance popped first).
#[derive(Clone, Copy)]
struct MaxCandidate {
    dist: f32,
    idx: u32,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist).is_eq() && self.idx == other.idx
    }
}
impl Eq for MaxCandidate {}
impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// Lightweight per-query bitset to track visited node ids without hashing.
struct VisitedSet {
    bits: Vec<u64>,
}

impl VisitedSet {
    #[inline]
    fn new(n_samples: usize) -> Self {
        Self {
            bits: vec![0u64; n_samples.div_ceil(64)],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.bits.fill(0);
    }

    /// Returns `true` if `idx` was newly inserted, `false` if already present.
    #[inline]
    fn insert(&mut self, idx: usize) -> bool {
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        let entry = &mut self.bits[word];
        if (*entry & mask) != 0 {
            false
        } else {
            *entry |= mask;
            true
        }
    }
}

#[inline]
fn normalize_into(src: &[f32], dst: &mut [f32]) {
    let n = simd::norm(src);
    if n > 0.0 && n.is_finite() {
        let inv = 1.0 / n;
        for (o, &v) in dst.iter_mut().zip(src.iter()) {
            *o = v * inv;
        }
    } else {
        dst.fill(0.0);
    }
}

/// Fast internal distance used during graph navigation and construction.
/// For `Euclidean`, returns squared L2 distance (monotonic with L2, avoids `sqrt`).
#[inline]
fn search_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Euclidean => simd::dist_sq(a, b),
        DistanceMetric::Cosine => 1.0 - simd::dot(a, b),
        DistanceMetric::InnerProduct => -simd::dot(a, b),
    }
}

/// Convert internal search distance to user-facing metric distance.
#[inline]
fn finalize_distance(metric: DistanceMetric, raw: f32) -> f32 {
    match metric {
        DistanceMetric::Euclidean => raw.max(0.0).sqrt(),
        DistanceMetric::Cosine | DistanceMetric::InnerProduct => raw,
    }
}

#[inline]
fn vector_at(data: &[f32], n_features: usize, idx: u32) -> &[f32] {
    let start = idx as usize * n_features;
    &data[start..start + n_features]
}

/// Sample an HNSW layer level using exponential decay `floor(-ln(u) * m_l)`.
#[inline]
fn sample_level(rng: &mut XorShift64, m_l: f64, max_cap: u8) -> u8 {
    let u = (rng.next_f64()).clamp(1e-12, 1.0);
    let lvl = (-u.ln() * m_l).floor() as usize;
    lvl.min(max_cap as usize) as u8
}

/// Greedy single-step descent at upper layers to locate the closest node to `query`.
fn greedy_search_layer(
    data: &[f32],
    n_features: usize,
    metric: DistanceMetric,
    layer: &[Vec<u32>],
    query: &[f32],
    mut entry: u32,
    mut entry_dist: f32,
) -> (u32, f32) {
    loop {
        let mut changed = false;
        for &nbr in &layer[entry as usize] {
            let d = search_distance(metric, query, vector_at(data, n_features, nbr));
            if d.is_finite() && d.total_cmp(&entry_dist).is_lt() {
                entry = nbr;
                entry_dist = d;
                changed = true;
            }
        }
        if !changed {
            return (entry, entry_dist);
        }
    }
}

/// Beam search on a single graph layer returning up to `ef` closest candidates (sorted ascending).
#[allow(clippy::too_many_arguments)]
fn search_layer(
    data: &[f32],
    n_features: usize,
    metric: DistanceMetric,
    layer: &[Vec<u32>],
    query: &[f32],
    entries: &[u32],
    ef: usize,
    visited: &mut VisitedSet,
) -> Vec<MaxCandidate> {
    visited.clear();
    let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::with_capacity(ef.saturating_mul(2));
    let mut results: BinaryHeap<MaxCandidate> = BinaryHeap::with_capacity(ef + 1);

    for &ep in entries {
        if !visited.insert(ep as usize) {
            continue;
        }
        let d = search_distance(metric, query, vector_at(data, n_features, ep));
        if !d.is_finite() {
            continue;
        }
        candidates.push(MinCandidate { dist: d, idx: ep });
        results.push(MaxCandidate { dist: d, idx: ep });
        if results.len() > ef {
            results.pop();
        }
    }

    while let Some(curr) = candidates.pop() {
        let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
        if curr.dist.total_cmp(&worst_dist).is_gt() && results.len() >= ef {
            break;
        }
        for &nbr in &layer[curr.idx as usize] {
            if !visited.insert(nbr as usize) {
                continue;
            }
            let d = search_distance(metric, query, vector_at(data, n_features, nbr));
            if !d.is_finite() {
                continue;
            }
            let worst = results.peek().map_or(f32::INFINITY, |w| w.dist);
            if results.len() < ef || d.total_cmp(&worst).is_lt() {
                candidates.push(MinCandidate { dist: d, idx: nbr });
                results.push(MaxCandidate { dist: d, idx: nbr });
                if results.len() > ef {
                    results.pop();
                }
            }
        }
    }

    let mut out = results.into_vec();
    out.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.idx.cmp(&b.idx)));
    out
}

/// HNSW Algorithm 4: select up to `max_m` neighbors using RNG diversity pruning.
///
/// For `Euclidean` and `Cosine`, a candidate `e` is kept if it is closer to the
/// base node than to every already-selected neighbor `r`. Pruned candidates are
/// retained in fallback order (`keep_pruned = true`) so node degree remains rich.
/// For `InnerProduct` (MIPS), where the triangle inequality does not hold, the
/// top `max_m` candidates by negative inner product are kept directly.
fn select_neighbors(
    data: &[f32],
    n_features: usize,
    metric: DistanceMetric,
    candidates_sorted: &[MaxCandidate],
    max_m: usize,
    exclude_idx: u32,
) -> Vec<u32> {
    if metric == DistanceMetric::InnerProduct {
        return candidates_sorted
            .iter()
            .filter(|c| c.idx != exclude_idx)
            .take(max_m)
            .map(|c| c.idx)
            .collect();
    }

    let mut selected: Vec<u32> = Vec::with_capacity(max_m);
    let mut discarded: Vec<u32> = Vec::new();

    for cand in candidates_sorted {
        if cand.idx == exclude_idx {
            continue;
        }
        if selected.len() >= max_m {
            break;
        }
        let cand_vec = vector_at(data, n_features, cand.idx);
        let mut is_diverse = true;
        for &sel_idx in &selected {
            let d_pair = search_distance(metric, cand_vec, vector_at(data, n_features, sel_idx));
            if d_pair.total_cmp(&cand.dist).is_lt() {
                is_diverse = false;
                break;
            }
        }
        if is_diverse {
            selected.push(cand.idx);
        } else {
            discarded.push(cand.idx);
        }
    }

    if selected.len() < max_m {
        for idx in discarded {
            if selected.len() >= max_m {
                break;
            }
            selected.push(idx);
        }
    }

    selected
}

/// Prune an existing neighbor list of node `owner` down to `max_m` using [`select_neighbors`].
fn prune_neighbors(
    data: &[f32],
    n_features: usize,
    metric: DistanceMetric,
    owner: u32,
    neighbors: &[u32],
    max_m: usize,
) -> Vec<u32> {
    let owner_vec = vector_at(data, n_features, owner);
    let mut cands: Vec<MaxCandidate> = Vec::with_capacity(neighbors.len());
    for &nbr in neighbors {
        if nbr == owner {
            continue;
        }
        let d = search_distance(metric, owner_vec, vector_at(data, n_features, nbr));
        if d.is_finite() {
            cands.push(MaxCandidate { dist: d, idx: nbr });
        }
    }
    cands.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.idx.cmp(&b.idx)));
    cands.dedup_by_key(|c| c.idx);
    select_neighbors(data, n_features, metric, &cands, max_m, owner)
}

impl AnnIndex {
    /// Build a new [`AnnIndex`] from row-major `data` of shape `(n_samples, n_features)`.
    ///
    /// Parameters `n_trees` and `leaf_size` are preserved for API compatibility
    /// and mapped to HNSW construction parameters (`ef_construction` and `M`).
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
                "data must have at least one sample and one feature".into(),
            ));
        }
        let expected = n_samples
            .checked_mul(n_features)
            .ok_or_else(|| Error::CapacityExceeded("data matrix size overflows usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} != {n_samples} * {n_features} ({expected})",
                data.len()
            )));
        }
        if n_trees == 0 {
            return Err(Error::InvalidParameter("n_trees must be >= 1".into()));
        }

        let mut stored = vec![0.0f32; expected];
        if metric == DistanceMetric::Cosine {
            for r in 0..n_samples {
                normalize_into(
                    &data[r * n_features..(r + 1) * n_features],
                    &mut stored[r * n_features..(r + 1) * n_features],
                );
            }
        } else {
            stored.copy_from_slice(data);
        }

        // Map legacy tree parameters into robust HNSW defaults.
        let m = leaf_size.clamp(16, 48);
        let m_max0 = m.saturating_mul(2);
        let ef_construction = n_trees.saturating_mul(16).clamp(160, 400);
        let m_l = 1.0 / (m as f64).ln();

        let mut rng = XorShift64::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let max_level_cap = 16u8;
        let mut levels: Vec<u8> = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            levels.push(sample_level(&mut rng, m_l, max_level_cap));
        }

        let mut layers: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); n_samples]];

        // Pre-allocate layer vectors up to the max sampled level.
        let peak_level = levels.iter().copied().max().unwrap_or(0) as usize;
        while layers.len() <= peak_level {
            layers.push(vec![Vec::new(); n_samples]);
        }

        let mut visited = VisitedSet::new(n_samples);

        // Node 0 seeds the graph.
        let mut max_level = levels[0] as usize;
        let mut entry_point = 0u32;

        for node_idx in 1..n_samples {
            let node_id = node_idx as u32;
            let node_lvl = levels[node_idx] as usize;
            let q = vector_at(&stored, n_features, node_id);

            let mut curr = entry_point;
            let mut curr_dist = search_distance(metric, q, vector_at(&stored, n_features, curr));

            // 1. Greedy descent through layers strictly above `node_lvl`.
            if max_level > node_lvl {
                for lvl in (node_lvl + 1..=max_level).rev() {
                    let (next_ep, next_d) = greedy_search_layer(
                        &stored,
                        n_features,
                        metric,
                        &layers[lvl],
                        q,
                        curr,
                        curr_dist,
                    );
                    curr = next_ep;
                    curr_dist = next_d;
                }
            }

            // 2. Beam search and bidirectional link creation from min(max_level, node_lvl) down to 0.
            let top = max_level.min(node_lvl);
            let mut ep_buf = vec![curr];
            for lvl in (0..=top).rev() {
                let max_m = if lvl == 0 { m_max0 } else { m };
                let found = search_layer(
                    &stored,
                    n_features,
                    metric,
                    &layers[lvl],
                    q,
                    &ep_buf,
                    ef_construction,
                    &mut visited,
                );
                let neighbors = select_neighbors(&stored, n_features, metric, &found, max_m, node_id);

                // Connect node -> neighbors.
                layers[lvl][node_idx] = neighbors.clone();

                // Connect neighbors -> node, pruning if degree exceeds `max_m`.
                for nbr in neighbors {
                    let adj = &mut layers[lvl][nbr as usize];
                    if !adj.contains(&node_id) {
                        adj.push(node_id);
                    }
                    if adj.len() > max_m {
                        let pruned = prune_neighbors(
                            &stored,
                            n_features,
                            metric,
                            nbr,
                            adj,
                            max_m,
                        );
                        layers[lvl][nbr as usize] = pruned;
                    }
                }

                // Feed best discovered nodes into the next layer down.
                ep_buf.clear();
                for c in found.iter().take(4) {
                    ep_buf.push(c.idx);
                }
                if ep_buf.is_empty() {
                    ep_buf.push(curr);
                }
            }

            if node_lvl > max_level {
                max_level = node_lvl;
                entry_point = node_id;
            }
        }

        // For InnerProduct (MIPS), retain a small set of high-norm seed entries
        // so searches start near strong inner-product regions regardless of query angle.
        let extra_entries = if metric == DistanceMetric::InnerProduct {
            let mut norms: Vec<(f32, u32)> = (0..n_samples)
                .map(|i| {
                    let v = vector_at(&stored, n_features, i as u32);
                    (simd::dot(v, v), i as u32)
                })
                .collect();
            norms.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut seeds: Vec<u32> = norms.into_iter().take(16).map(|(_, id)| id).collect();
            if !seeds.contains(&entry_point) {
                seeds.push(entry_point);
            }
            seeds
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

    /// Query the approximate `n_neighbors` closest points for each row in `queries`.
    ///
    /// `search_k` specifies the layer-0 beam width (`ef_search`).
    /// Returns `(indices, distances)` in row-major `(n_queries, n_neighbors)` order.
    /// Returns empty vectors cleanly when `n_neighbors == 0` or `n_queries == 0`.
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
                "queries length {} != {n_queries} * {} ({expected})",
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

        let query_one = |q_idx: usize| -> (Vec<u32>, Vec<f32>) {
            let raw_q = &queries[q_idx * self.n_features..(q_idx + 1) * self.n_features];
            let mut norm_buf;
            let q: &[f32] = if self.metric == DistanceMetric::Cosine {
                norm_buf = vec![0.0f32; self.n_features];
                normalize_into(raw_q, &mut norm_buf);
                &norm_buf
            } else {
                raw_q
            };

            let mut visited = VisitedSet::new(self.n_samples);
            let entries: Vec<u32> = if !self.extra_entries.is_empty() {
                self.extra_entries.clone()
            } else {
                let mut curr = self.entry_point;
                let mut curr_dist =
                    search_distance(self.metric, q, vector_at(&self.data, self.n_features, curr));
                for lvl in (1..=self.max_level).rev() {
                    let (next_ep, next_d) = greedy_search_layer(
                        &self.data,
                        self.n_features,
                        self.metric,
                        &self.layers[lvl],
                        q,
                        curr,
                        curr_dist,
                    );
                    curr = next_ep;
                    curr_dist = next_d;
                }
                vec![curr]
            };

            let found = search_layer(
                &self.data,
                self.n_features,
                self.metric,
                &self.layers[0],
                q,
                &entries,
                ef,
                &mut visited,
            );

            let mut out_idx = vec![u32::MAX; n_neighbors];
            let mut out_dist = vec![f32::INFINITY; n_neighbors];
            for (i, item) in found.into_iter().take(n_neighbors).enumerate() {
                out_idx[i] = item.idx;
                out_dist[i] = finalize_distance(self.metric, item.dist);
            }
            (out_idx, out_dist)
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<_> = (0..n_queries).into_par_iter().map(query_one).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<_> = (0..n_queries).map(query_one).collect();

        let mut all_idx = Vec::with_capacity(n_queries * n_neighbors);
        let mut all_dist = Vec::with_capacity(n_queries * n_neighbors);
        for (ri, rd) in rows {
            all_idx.extend_from_slice(&ri);
            all_dist.extend_from_slice(&rd);
        }
        Ok((all_idx, all_dist))
    }

    /// Search for the `k` approximate nearest neighbors of a single query vector.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.kneighbors(query, 1, k, ef_search)
    }

    /// Batch search for `k` approximate nearest neighbors across `n_queries` row-major vectors.
    pub fn search_batch(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.kneighbors(queries, n_queries, k, ef_search)
    }

    /// Extract a serializable snapshot of this index.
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

    /// Alias for [`AnnIndex::get_state`].
    pub fn to_state(&self) -> AnnIndexState {
        self.get_state()
    }

    /// Restore an [`AnnIndex`] from a previously saved [`AnnIndexState`].
    pub fn from_state(state: AnnIndexState) -> Result<Self> {
        let expected_data = state
            .n_samples
            .checked_mul(state.n_features)
            .ok_or_else(|| Error::InvalidModel("n_samples * n_features overflows".into()))?;
        if state.data.len() != expected_data {
            return Err(Error::InvalidModel(format!(
                "state data len {} != {expected_data}",
                state.data.len()
            )));
        }
        if state.n_samples == 0 || state.n_features == 0 {
            return Err(Error::InvalidModel(
                "state must contain at least one sample and one feature".into(),
            ));
        }
        if (state.entry_point as usize) >= state.n_samples {
            return Err(Error::InvalidModel(format!(
                "entry_point {} out of bounds for {} samples",
                state.entry_point, state.n_samples
            )));
        }
        if state.layers.is_empty() || state.max_level >= state.layers.len() {
            return Err(Error::InvalidModel(
                "state layers missing or max_level out of bounds".into(),
            ));
        }
        if state.levels.len() != state.n_samples {
            return Err(Error::InvalidModel(format!(
                "levels len {} != n_samples {}",
                state.levels.len(),
                state.n_samples
            )));
        }
        for (lvl_idx, layer) in state.layers.iter().enumerate() {
            if layer.len() != state.n_samples {
                return Err(Error::InvalidModel(format!(
                    "layer {lvl_idx} len {} != n_samples {}",
                    layer.len(),
                    state.n_samples
                )));
            }
            for adj in layer {
                for &nbr in adj {
                    if (nbr as usize) >= state.n_samples {
                        return Err(Error::InvalidModel(format!(
                            "neighbor index {nbr} out of bounds for {} samples",
                            state.n_samples
                        )));
                    }
                }
            }
        }
        for &ep in &state.extra_entries {
            if (ep as usize) >= state.n_samples {
                return Err(Error::InvalidModel(format!(
                    "extra_entry {ep} out of bounds for {} samples",
                    state.n_samples
                )));
            }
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

    /// Number of indexed vectors.
    #[inline]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Dimensionality of indexed vectors.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Metric used by the index.
    #[inline]
    pub fn metric(&self) -> DistanceMetric {
        self.metric
    }

    /// Configured forest-size hint passed to [`AnnIndex::build`].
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

    fn exact_top_k(
        data: &[f32],
        n: usize,
        d: usize,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Vec<u32> {
        let mut q_norm = vec![0.0f32; d];
        let q = if metric == DistanceMetric::Cosine {
            normalize_into(query, &mut q_norm);
            &q_norm
        } else {
            query
        };
        let mut dists: Vec<(f32, u32)> = (0..n)
            .map(|i| {
                let raw = search_distance(metric, q, &data[i * d..(i + 1) * d]);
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
                    normalize_into(&src, &mut ref_data[r * d..(r + 1) * d]);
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
            assert!(
                recall >= 0.95,
                "metric {metric:?} recall@{k} = {recall:.4} < 0.95"
            );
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
