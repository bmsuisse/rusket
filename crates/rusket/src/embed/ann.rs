//! Random-projection forest approximate nearest neighbor index.
//!
//! Supports Euclidean (L2), Cosine, and InnerProduct (MIPS) metrics using
//! normalized hyperplane splits, candidate-point `search_k` semantics,
//! deterministic seeding, and explicit state serialization.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ahash::AHashSet;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

/// Distance / similarity metric used by [`AnnIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    /// Euclidean (L2) distance. Smaller is closer.
    #[default]
    Euclidean,
    /// Cosine distance `1.0 - cosine_similarity(a, b)`. Smaller is closer.
    Cosine,
    /// Negative inner product `-dot(a, b)` for Maximum Inner Product Search (MIPS). Smaller is closer.
    InnerProduct,
}

/// Tree node stored in [`AnnIndex`] (exposed inside [`AnnIndexState`] for serialization).
#[derive(Debug, Clone)]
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
pub struct AnnIndexState {
    /// Distance metric used when building the index.
    pub metric: DistanceMetric,
    /// Number of indexed vectors.
    pub n_samples: usize,
    /// Dimensionality of each vector.
    pub n_features: usize,
    /// Row-major indexed vector data (normalized if `metric == Cosine`).
    pub data: Vec<f32>,
    /// Flat array of unit-normalized split hyperplanes (`n_splits * n_features`).
    pub split_normals: Vec<f32>,
    /// All tree nodes across the forest.
    pub nodes: Vec<AnnNode>,
    /// Flattened leaf point indices referenced by [`AnnNode::Leaf`].
    pub leaf_indices: Vec<u32>,
    /// Root node index for each tree in the forest.
    pub roots: Vec<u32>,
}

/// Approximate nearest neighbor index backed by a forest of random projection trees.
#[derive(Debug, Clone)]
pub struct AnnIndex {
    metric: DistanceMetric,
    n_samples: usize,
    n_features: usize,
    data: Vec<f32>,
    split_normals: Vec<f32>,
    nodes: Vec<AnnNode>,
    leaf_indices: Vec<u32>,
    roots: Vec<u32>,
}

#[derive(Clone, Copy)]
struct PrioritizedBranch {
    priority: f32,
    node_idx: u32,
}

impl PartialEq for PrioritizedBranch {
    fn eq(&self, other: &Self) -> bool {
        self.priority.total_cmp(&other.priority).is_eq() && self.node_idx == other.node_idx
    }
}
impl Eq for PrioritizedBranch {}
impl PartialOrd for PrioritizedBranch {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PrioritizedBranch {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by priority (largest margin explored last).
        other.priority.total_cmp(&self.priority).then_with(|| self.node_idx.cmp(&other.node_idx))
    }
}

#[derive(Clone, Copy)]
struct TopK {
    dist: f32,
    idx: u32,
}

impl PartialEq for TopK {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist).is_eq() && self.idx == other.idx
    }
}
impl Eq for TopK {}
impl PartialOrd for TopK {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopK {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by distance so worst item sits at top.
        self.dist.total_cmp(&other.dist).then_with(|| self.idx.cmp(&other.idx))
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

#[inline]
fn metric_distance(metric: DistanceMetric, query: &[f32], vec: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Euclidean => simd::dist_sq(query, vec).max(0.0).sqrt(),
        DistanceMetric::Cosine => 1.0 - simd::dot(query, vec), // vectors are pre-normalized
        DistanceMetric::InnerProduct => -simd::dot(query, vec),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tree_recursive(
    indices: &mut [u32],
    data: &[f32],
    n_features: usize,
    leaf_size: usize,
    rng: &mut XorShift64,
    nodes: &mut Vec<AnnNode>,
    split_normals: &mut Vec<f32>,
    leaf_indices: &mut Vec<u32>,
) -> u32 {
    if indices.len() <= leaf_size {
        let start = leaf_indices.len() as u32;
        leaf_indices.extend_from_slice(indices);
        let end = leaf_indices.len() as u32;
        let node_idx = nodes.len() as u32;
        nodes.push(AnnNode::Leaf { start, end });
        return node_idx;
    }

    let p1_local = rng.next_usize(indices.len());
    let mut p2_local = rng.next_usize(indices.len());
    let mut attempts = 0;
    while p1_local == p2_local && attempts < 8 {
        p2_local = rng.next_usize(indices.len());
        attempts += 1;
    }
    let p1 = indices[p1_local] as usize;
    let p2 = indices[p2_local] as usize;
    let v1 = &data[p1 * n_features..(p1 + 1) * n_features];
    let v2 = &data[p2 * n_features..(p2 + 1) * n_features];

    let mut normal = vec![0.0f32; n_features];
    let mut norm_sq = 0.0f64;
    for f in 0..n_features {
        let diff = v2[f] - v1[f];
        normal[f] = diff;
        norm_sq += (diff as f64) * (diff as f64);
    }
    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
        let start = leaf_indices.len() as u32;
        leaf_indices.extend_from_slice(indices);
        let end = leaf_indices.len() as u32;
        let node_idx = nodes.len() as u32;
        nodes.push(AnnNode::Leaf { start, end });
        return node_idx;
    }
    let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
    let mut threshold = 0.0f64;
    for f in 0..n_features {
        normal[f] *= inv_norm;
        threshold += (normal[f] as f64) * (0.5 * (v1[f] as f64 + v2[f] as f64));
    }
    let threshold = threshold as f32;

    let mut i = 0usize;
    let mut j = indices.len();
    let mut flip = false;
    while i < j {
        let idx = indices[i] as usize;
        let x = &data[idx * n_features..(idx + 1) * n_features];
        let proj = simd::dot(&normal, x);
        let go_left = if proj < threshold {
            true
        } else if proj > threshold {
            false
        } else {
            flip = !flip;
            flip
        };
        if go_left {
            i += 1;
        } else {
            j -= 1;
            indices.swap(i, j);
        }
    }
    if i == 0 || i == indices.len() {
        i = indices.len() / 2;
    }

    let normal_offset = (split_normals.len() / n_features) as u32;
    split_normals.extend_from_slice(&normal);

    let (left_indices, right_indices) = indices.split_at_mut(i);
    let node_idx = nodes.len() as u32;
    nodes.push(AnnNode::Leaf { start: 0, end: 0 });

    let left = build_tree_recursive(
        left_indices,
        data,
        n_features,
        leaf_size,
        rng,
        nodes,
        split_normals,
        leaf_indices,
    );
    let right = build_tree_recursive(
        right_indices,
        data,
        n_features,
        leaf_size,
        rng,
        nodes,
        split_normals,
        leaf_indices,
    );

    nodes[node_idx as usize] = AnnNode::Split {
        normal_offset,
        threshold,
        left,
        right,
    };
    node_idx
}

impl AnnIndex {
    /// Build a new [`AnnIndex`] from row-major `data` of shape `(n_samples, n_features)`.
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
        let leaf_size = leaf_size.max(1);

        let mut stored = vec![0.0f32; expected];
        if metric == DistanceMetric::Cosine {
            for r in 0..n_samples {
                let src = &data[r * n_features..(r + 1) * n_features];
                let dst = &mut stored[r * n_features..(r + 1) * n_features];
                normalize_into(src, dst);
            }
        } else {
            stored.copy_from_slice(data);
        }

        let build_one = |t: usize| -> (Vec<AnnNode>, Vec<f32>, Vec<u32>, u32) {
            let mut rng = XorShift64::new(seed.wrapping_add((t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let mut point_indices: Vec<u32> = (0..n_samples as u32).collect();
            let mut local_nodes = Vec::new();
            let mut local_normals = Vec::new();
            let mut local_leaves = Vec::new();
            let root = build_tree_recursive(
                &mut point_indices,
                &stored,
                n_features,
                leaf_size,
                &mut rng,
                &mut local_nodes,
                &mut local_normals,
                &mut local_leaves,
            );
            (local_nodes, local_normals, local_leaves, root)
        };

        #[cfg(feature = "parallel")]
        let trees: Vec<_> = (0..n_trees).into_par_iter().map(build_one).collect();
        #[cfg(not(feature = "parallel"))]
        let trees: Vec<_> = (0..n_trees).map(build_one).collect();

        let mut nodes = Vec::new();
        let mut split_normals = Vec::new();
        let mut leaf_indices = Vec::new();
        let mut roots = Vec::with_capacity(n_trees);

        for (local_nodes, local_normals, local_leaves, root) in trees {
            let node_offset = nodes.len() as u32;
            let normal_offset_base = (split_normals.len() / n_features) as u32;
            let leaf_offset = leaf_indices.len() as u32;

            for mut node in local_nodes {
                match &mut node {
                    AnnNode::Split {
                        normal_offset,
                        left,
                        right,
                        ..
                    } => {
                        *normal_offset += normal_offset_base;
                        *left += node_offset;
                        *right += node_offset;
                    }
                    AnnNode::Leaf { start, end } => {
                        *start += leaf_offset;
                        *end += leaf_offset;
                    }
                }
                nodes.push(node);
            }
            split_normals.extend_from_slice(&local_normals);
            leaf_indices.extend_from_slice(&local_leaves);
            roots.push(root + node_offset);
        }

        Ok(Self {
            metric,
            n_samples,
            n_features,
            data: stored,
            split_normals,
            nodes,
            leaf_indices,
            roots,
        })
    }

    /// Query the approximate `n_neighbors` closest points for each row in `queries`.
    ///
    /// `search_k` specifies the maximum number of **candidate points** inspected per query.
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

        let target_candidates = search_k
            .unwrap_or_else(|| n_neighbors.saturating_mul(self.roots.len()).saturating_mul(8))
            .max(n_neighbors);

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

            let mut pq = BinaryHeap::new();
            for &root in &self.roots {
                pq.push(PrioritizedBranch {
                    priority: 0.0,
                    node_idx: root,
                });
            }

            let mut seen: AHashSet<u32> = AHashSet::with_capacity(target_candidates.min(self.n_samples));
            let mut topk: BinaryHeap<TopK> = BinaryHeap::with_capacity(n_neighbors + 1);

            while let Some(branch) = pq.pop() {
                if seen.len() >= target_candidates {
                    break;
                }
                let mut curr = branch.node_idx;
                loop {
                    match &self.nodes[curr as usize] {
                        AnnNode::Leaf { start, end } => {
                            for pos in *start..*end {
                                let idx = self.leaf_indices[pos as usize];
                                if seen.insert(idx) {
                                    let x = &self.data
                                        [idx as usize * self.n_features..(idx as usize + 1) * self.n_features];
                                    let dist = metric_distance(self.metric, q, x);
                                    if !dist.is_finite() {
                                        continue;
                                    }
                                    if topk.len() < n_neighbors {
                                        topk.push(TopK { dist, idx });
                                    } else if let Some(&worst) = topk.peek()
                                        && dist.total_cmp(&worst.dist).is_lt()
                                    {
                                        topk.pop();
                                        topk.push(TopK { dist, idx });
                                    }
                                }
                            }
                            break;
                        }
                        AnnNode::Split {
                            normal_offset,
                            threshold,
                            left,
                            right,
                        } => {
                            let noff = *normal_offset as usize * self.n_features;
                            let normal = &self.split_normals[noff..noff + self.n_features];
                            let proj = simd::dot(normal, q);
                            let margin = (proj - *threshold).abs();
                            if proj <= *threshold {
                                pq.push(PrioritizedBranch {
                                    priority: branch.priority.max(margin),
                                    node_idx: *right,
                                });
                                curr = *left;
                            } else {
                                pq.push(PrioritizedBranch {
                                    priority: branch.priority.max(margin),
                                    node_idx: *left,
                                });
                                curr = *right;
                            }
                        }
                    }
                }
            }

            let mut out_idx = vec![u32::MAX; n_neighbors];
            let mut out_dist = vec![f32::INFINITY; n_neighbors];
            let mut sorted: Vec<TopK> = topk.into_vec();
            sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.idx.cmp(&b.idx)));
            for (i, item) in sorted.into_iter().take(n_neighbors).enumerate() {
                out_idx[i] = item.idx;
                out_dist[i] = item.dist;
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

    /// Extract a serializable snapshot of this index.
    pub fn get_state(&self) -> AnnIndexState {
        AnnIndexState {
            metric: self.metric,
            n_samples: self.n_samples,
            n_features: self.n_features,
            data: self.data.clone(),
            split_normals: self.split_normals.clone(),
            nodes: self.nodes.clone(),
            leaf_indices: self.leaf_indices.clone(),
            roots: self.roots.clone(),
        }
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
        if state.roots.is_empty() {
            return Err(Error::InvalidModel("state contains no tree roots".into()));
        }
        for &r in &state.roots {
            if (r as usize) >= state.nodes.len() {
                return Err(Error::InvalidModel(format!(
                    "root index {r} out of bounds for {} nodes",
                    state.nodes.len()
                )));
            }
        }
        Ok(Self {
            metric: state.metric,
            n_samples: state.n_samples,
            n_features: state.n_features,
            data: state.data,
            split_normals: state.split_normals,
            nodes: state.nodes,
            leaf_indices: state.leaf_indices,
            roots: state.roots,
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

    /// Number of trees in the forest.
    #[inline]
    pub fn n_trees(&self) -> usize {
        self.roots.len()
    }
}
