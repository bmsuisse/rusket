#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

#[derive(Debug, Clone)]
pub struct NnDescentResult {
    pub indices: Vec<u32>,
    pub distances: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
struct Entry {
    dist: f32,
    id: u32,
    fresh: bool,
}

// Fixed-capacity max-heap keeping the k smallest squared Euclidean distances for one point.
#[derive(Clone)]
struct NeighborHeap {
    buf: Vec<Entry>,
    cap: usize,
}

impl NeighborHeap {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            cap,
        }
    }

    #[inline]
    fn threshold(&self) -> f32 {
        if self.buf.len() < self.cap {
            f32::INFINITY
        } else {
            self.buf[0].dist
        }
    }

    #[inline]
    fn push(&mut self, dist: f32, id: u32) -> bool {
        if !dist.is_finite() {
            return false;
        }
        if self.buf.len() == self.cap && !dist.total_cmp(&self.buf[0].dist).is_lt() {
            return false;
        }
        if self.buf.iter().any(|e| e.id == id) {
            return false;
        }
        let item = Entry { dist, id, fresh: true };
        if self.buf.len() < self.cap {
            let pos = self.buf.len();
            self.buf.push(item);
            self.bubble_up(pos);
        } else {
            self.buf[0] = item;
            self.bubble_down(0);
        }
        true
    }

    fn take_fresh_and_old(&mut self) -> (Vec<u32>, Vec<u32>) {
        let mut fresh = Vec::new();
        let mut old = Vec::new();
        for e in &mut self.buf {
            if e.fresh {
                fresh.push(e.id);
                e.fresh = false;
            } else {
                old.push(e.id);
            }
        }
        (fresh, old)
    }

    fn into_sorted(self) -> Vec<(f32, u32)> {
        let mut out: Vec<(f32, u32)> = self.buf.into_iter().map(|e| (e.dist, e.id)).collect();
        out.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out
    }

    fn bubble_up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.buf[i].dist.total_cmp(&self.buf[p].dist).is_gt() {
                self.buf.swap(i, p);
                i = p;
            } else {
                break;
            }
        }
    }

    fn bubble_down(&mut self, mut i: usize) {
        let len = self.buf.len();
        loop {
            let left = (i << 1) + 1;
            let right = left + 1;
            let mut max_i = i;
            if left < len && self.buf[left].dist.total_cmp(&self.buf[max_i].dist).is_gt() {
                max_i = left;
            }
            if right < len && self.buf[right].dist.total_cmp(&self.buf[max_i].dist).is_gt() {
                max_i = right;
            }
            if max_i == i {
                break;
            }
            self.buf.swap(i, max_i);
            i = max_i;
        }
    }
}

fn reservoir_cap(ids: &mut Vec<u32>, limit: usize, rng: &mut XorShift64) {
    if limit == 0 || ids.len() <= limit {
        return;
    }
    let len = ids.len();
    for i in 0..limit {
        let j = i + rng.next_usize(len - i);
        ids.swap(i, j);
    }
    ids.truncate(limit);
}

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
        return Err(Error::InvalidParameter("NN-Descent requires at least 2 points".into()));
    }
    if d == 0 {
        return Err(Error::InvalidShape("feature dimension d must be >= 1".into()));
    }
    let expected = n
        .checked_mul(d)
        .ok_or_else(|| Error::CapacityExceeded("data matrix size overflows usize".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidShape(format!("data length {} != {n} * {d}", data.len())));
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

    let seed_heap = |i: usize| -> NeighborHeap {
        let mut rng = XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x5851_f42d_4c95_7f2d)));
        let mut heap = NeighborHeap::new(k);
        let row_i = &data[i * d..(i + 1) * d];
        let limit = k.saturating_mul(10).max(n.min(64));
        for _ in 0..limit {
            if heap.buf.len() >= k {
                break;
            }
            let j = rng.next_usize(n);
            if j != i {
                heap.push(simd::dist_sq(row_i, &data[j * d..(j + 1) * d]), j as u32);
            }
        }
        heap
    };

    #[cfg(feature = "parallel")]
    let mut heaps: Vec<NeighborHeap> = (0..n).into_par_iter().map(seed_heap).collect();
    #[cfg(not(feature = "parallel"))]
    let mut heaps: Vec<NeighborHeap> = (0..n).map(seed_heap).collect();

    let stop_threshold = (delta * n as f32 * k as f32) as usize;

    for iter in 0..max_iters {
        let mut new_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut old_adj: Vec<Vec<u32>> = vec![Vec::new(); n];

        for (i, heap) in heaps.iter_mut().enumerate() {
            let (fresh, old) = heap.take_fresh_and_old();
            for j in fresh {
                new_adj[i].push(j);
                new_adj[j as usize].push(i as u32);
            }
            for j in old {
                old_adj[i].push(j);
                old_adj[j as usize].push(i as u32);
            }
        }

        let iter_salt = seed.wrapping_add((iter as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));

        let local_join = |i: usize| -> Vec<(u32, f32, u32)> {
            let mut rng = XorShift64::new(iter_salt ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));

            let mut fresh = new_adj[i].clone();
            fresh.retain(|&x| x as usize != i);
            fresh.sort_unstable();
            fresh.dedup();

            let mut old = old_adj[i].clone();
            old.retain(|&x| x as usize != i);
            old.sort_unstable();
            old.dedup();
            // Exclude entries already in `fresh` before rho-sampling shrinks either list.
            old.retain(|x| fresh.binary_search(x).is_err());

            reservoir_cap(&mut fresh, cap, &mut rng);
            reservoir_cap(&mut old, cap, &mut rng);

            let mut proposals = Vec::new();
            let mut eval_pair = |u: usize, v: usize| {
                if u == v {
                    return;
                }
                let dist = simd::dist_sq(&data[u * d..(u + 1) * d], &data[v * d..(v + 1) * d]);
                if !dist.is_finite() {
                    return;
                }
                if dist.total_cmp(&heaps[u].threshold()).is_lt() {
                    proposals.push((u as u32, dist, v as u32));
                }
                if dist.total_cmp(&heaps[v].threshold()).is_lt() {
                    proposals.push((v as u32, dist, u as u32));
                }
            };

            for (pos, &ua) in fresh.iter().enumerate() {
                let u = ua as usize;
                for &vb in &fresh[pos + 1..] {
                    eval_pair(u, vb as usize);
                }
                for &vb in &old {
                    eval_pair(u, vb as usize);
                }
            }
            proposals
        };

        #[cfg(feature = "parallel")]
        let batches: Vec<Vec<(u32, f32, u32)>> = (0..n).into_par_iter().map(local_join).collect();
        #[cfg(not(feature = "parallel"))]
        let batches: Vec<Vec<(u32, f32, u32)>> = (0..n).map(local_join).collect();

        let mut updates = 0usize;
        for batch in batches {
            for (pt, dist, nb) in batch {
                if heaps[pt as usize].push(dist, nb) {
                    updates += 1;
                }
            }
        }
        if updates <= stop_threshold {
            break;
        }
    }

    let mut indices = vec![u32::MAX; n * k];
    let mut distances = vec![f32::INFINITY; n * k];
    for (i, heap) in heaps.into_iter().enumerate() {
        for (slot, (dist, id)) in heap.into_sorted().into_iter().take(k).enumerate() {
            indices[i * k + slot] = id;
            distances[i * k + slot] = dist;
        }
    }
    (indices, distances)
}
