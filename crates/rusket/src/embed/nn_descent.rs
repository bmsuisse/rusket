//! NN-Descent approximate k-NN graph construction (Dong et al. 2011).

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

/// Approximate k-NN graph returned by [`nn_descent_build`].
#[derive(Debug, Clone)]
pub struct NnDescentResult {
    /// Row-major neighbor indices of shape `(n, k)`, padded with `u32::MAX` if fewer exist.
    pub indices: Vec<u32>,
    /// Row-major squared Euclidean distances of shape `(n, k)`, padded with `f32::INFINITY`.
    pub distances: Vec<f32>,
    /// Number of points.
    pub n: usize,
    /// Number of neighbors per point.
    pub k: usize,
}

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    idx: u32,
    is_new: bool,
}

/// Fixed-capacity max-heap for maintaining the k nearest neighbors of one point.
#[derive(Clone)]
struct KnnHeap {
    items: Vec<HeapItem>,
    k: usize,
}

impl KnnHeap {
    fn new(k: usize) -> Self {
        Self {
            items: Vec::with_capacity(k),
            k,
        }
    }

    #[inline]
    fn worst_dist(&self) -> f32 {
        if self.items.is_empty() {
            f32::INFINITY
        } else {
            self.items[0].dist
        }
    }

    #[inline]
    fn is_better(a: f32, b: f32) -> bool {
        a.total_cmp(&b).is_lt()
    }

    #[inline]
    fn insert(&mut self, dist: f32, idx: u32) -> bool {
        if !dist.is_finite() {
            return false;
        }
        if self.items.len() == self.k && !Self::is_better(dist, self.worst_dist()) {
            return false;
        }
        for item in &self.items {
            if item.idx == idx {
                return false;
            }
        }
        if self.items.len() < self.k {
            self.items.push(HeapItem {
                dist,
                idx,
                is_new: true,
            });
            self.sift_up(self.items.len() - 1);
        } else {
            self.items[0] = HeapItem {
                dist,
                idx,
                is_new: true,
            };
            self.sift_down(0);
        }
        true
    }

    fn sorted_pairs(&self) -> Vec<(f32, u32)> {
        let mut pairs: Vec<(f32, u32)> = self.items.iter().map(|h| (h.dist, h.idx)).collect();
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pairs
    }

    fn drain_new(&mut self) -> (Vec<u32>, Vec<u32>) {
        let mut new = Vec::new();
        let mut old = Vec::new();
        for item in &mut self.items {
            if item.is_new {
                new.push(item.idx);
                item.is_new = false;
            } else {
                old.push(item.idx);
            }
        }
        (new, old)
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.items[idx].dist.total_cmp(&self.items[parent].dist).is_gt() {
                self.items.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let mut largest = idx;
            let left = 2 * idx + 1;
            let right = 2 * idx + 2;
            if left < len && self.items[left].dist.total_cmp(&self.items[largest].dist).is_gt() {
                largest = left;
            }
            if right < len && self.items[right].dist.total_cmp(&self.items[largest].dist).is_gt() {
                largest = right;
            }
            if largest == idx {
                break;
            }
            self.items.swap(idx, largest);
            idx = largest;
        }
    }
}

/// Cap a candidate slice to at most `max_candidates` entries via deterministic partial shuffle.
#[inline]
fn sample_cap(list: &mut Vec<u32>, max_candidates: usize, rng: &mut XorShift64) {
    if max_candidates == 0 || list.len() <= max_candidates {
        return;
    }
    let len = list.len();
    for i in 0..max_candidates {
        let j = i + rng.next_usize(len - i);
        list.swap(i, j);
    }
    list.truncate(max_candidates);
}

/// Build an approximate k-NN graph using NN-Descent.
///
/// Properly evaluates both `new × new` (with `u < v` to avoid duplication) and
/// `new × old_only` (without discarding half of the pairs due to ordering).
/// Applies `max_candidates` (ρ-sampling) to bound hub expansion per node.
#[allow(clippy::too_many_arguments)]
pub fn nn_descent_build(
    data: &[f32],
    n: usize,
    d: usize,
    k: usize,
    max_iters: usize,
    delta: f32,
    max_candidates: usize,
    seed: u64,
) -> Result<NnDescentResult> {
    if n < 2 {
        return Err(Error::InvalidParameter(
            "NN-Descent requires at least 2 data points".into(),
        ));
    }
    if d == 0 {
        return Err(Error::InvalidShape("feature dimension d must be >= 1".into()));
    }
    let expected = n
        .checked_mul(d)
        .ok_or_else(|| Error::CapacityExceeded("data matrix size overflows usize".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidShape(format!(
            "data length {} != {n} * {d} ({expected})",
            data.len()
        )));
    }
    if k == 0 || k >= n {
        return Err(Error::InvalidParameter(format!("k must be in [1, {n}), got {k}")));
    }

    let (indices, distances) = nn_descent_inner(data, n, d, k, max_iters, delta, max_candidates, seed);
    Ok(NnDescentResult {
        indices,
        distances,
        n,
        k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nn_descent_inner(
    data: &[f32],
    n: usize,
    d: usize,
    k: usize,
    max_iters: usize,
    delta: f32,
    max_candidates: usize,
    seed: u64,
) -> (Vec<u32>, Vec<f32>) {
    let cap = if max_candidates == 0 { k.min(60) } else { max_candidates };

    // 1. Random initialization.
    let init_one = |i: usize| -> KnnHeap {
        let mut rng = XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x5851_f42d_4c95_7f2d)));
        let mut heap = KnnHeap::new(k);
        let mut attempts = 0;
        let max_attempts = k.saturating_mul(10).max(n.min(64));
        while heap.items.len() < k && attempts < max_attempts {
            let j = rng.next_usize(n);
            if j != i {
                let dist = simd::dist_sq(&data[i * d..(i + 1) * d], &data[j * d..(j + 1) * d]);
                heap.insert(dist, j as u32);
            }
            attempts += 1;
        }
        heap
    };

    #[cfg(feature = "parallel")]
    let mut heaps: Vec<KnnHeap> = (0..n).into_par_iter().map(init_one).collect();
    #[cfg(not(feature = "parallel"))]
    let mut heaps: Vec<KnnHeap> = (0..n).map(init_one).collect();

    // 2. Iterative local joins.
    let convergence_threshold = (delta * n as f32 * k as f32) as usize;

    for iter in 0..max_iters {
        let mut new_fwd: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut old_fwd: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut new_rev: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut old_rev: Vec<Vec<u32>> = vec![Vec::new(); n];

        for (i, heap) in heaps.iter_mut().enumerate() {
            let (new_items, old_items) = heap.drain_new();
            for &j in &new_items {
                new_fwd[i].push(j);
                new_rev[j as usize].push(i as u32);
            }
            for &j in &old_items {
                old_fwd[i].push(j);
                old_rev[j as usize].push(i as u32);
            }
        }

        let iter_seed = seed.wrapping_add((iter as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));

        let join_one = |i: usize| -> Vec<(u32, f32, u32)> {
            let mut rng = XorShift64::new(iter_seed ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));

            let mut new_union: Vec<u32> = Vec::with_capacity(new_fwd[i].len() + new_rev[i].len());
            new_union.extend_from_slice(&new_fwd[i]);
            new_union.extend_from_slice(&new_rev[i]);
            new_union.retain(|&x| x as usize != i);
            new_union.sort_unstable();
            new_union.dedup();

            let mut old_only: Vec<u32> = Vec::with_capacity(old_fwd[i].len() + old_rev[i].len());
            old_only.extend_from_slice(&old_fwd[i]);
            old_only.extend_from_slice(&old_rev[i]);
            old_only.retain(|&x| x as usize != i);
            old_only.sort_unstable();
            old_only.dedup();
            // Exclude elements already present in new_union BEFORE shuffling via sample_cap.
            old_only.retain(|x| new_union.binary_search(x).is_err());
            sample_cap(&mut new_union, cap, &mut rng);
            sample_cap(&mut old_only, cap, &mut rng);

            let mut local_updates = Vec::new();
            let mut push_pair = |u: usize, v: usize| {
                if u == v {
                    return;
                }
                let dist = simd::dist_sq(&data[u * d..(u + 1) * d], &data[v * d..(v + 1) * d]);
                if !dist.is_finite() {
                    return;
                }
                let hu = &heaps[u];
                if hu.items.len() < hu.k || KnnHeap::is_better(dist, hu.items[0].dist) {
                    local_updates.push((u as u32, dist, v as u32));
                }
                let hv = &heaps[v];
                if hv.items.len() < hv.k || KnnHeap::is_better(dist, hv.items[0].dist) {
                    local_updates.push((v as u32, dist, u as u32));
                }
            };

            // (a) new × new: only evaluate each unordered pair once (a < b).
            for a in 0..new_union.len() {
                let u = new_union[a] as usize;
                for &vb in &new_union[a + 1..] {
                    push_pair(u, vb as usize);
                }
            }

            // (b) new × old_only: evaluate ALL pairs (NO u >= v skip!).
            for &ua in &new_union {
                let u = ua as usize;
                for &vb in &old_only {
                    push_pair(u, vb as usize);
                }
            }

            local_updates
        };

        #[cfg(feature = "parallel")]
        let updates: Vec<Vec<(u32, f32, u32)>> = (0..n).into_par_iter().map(join_one).collect();
        #[cfg(not(feature = "parallel"))]
        let updates: Vec<Vec<(u32, f32, u32)>> = (0..n).map(join_one).collect();

        let mut n_updates = 0usize;
        for batch in &updates {
            for &(point, dist, neighbor) in batch {
                if heaps[point as usize].insert(dist, neighbor) {
                    n_updates += 1;
                }
            }
        }

        if n_updates <= convergence_threshold {
            break;
        }
    }

    // 3. Extract sorted results.
    let mut indices = vec![u32::MAX; n * k];
    let mut distances = vec![f32::INFINITY; n * k];
    for (i, heap) in heaps.iter().enumerate() {
        let sorted = heap.sorted_pairs();
        let actual_k = sorted.len().min(k);
        for (j, &(dist, idx)) in sorted.iter().take(actual_k).enumerate() {
            indices[i * k + j] = idx;
            distances[i * k + j] = dist;
        }
    }

    (indices, distances)
}
