//! PaCMAP: Pairwise Controlled Manifold Approximation Projection.
//!
//! Pure-Rust implementation following Wang et al. (2021) with:
//! - Scaled near-pair distance selection
//! - 6-sample 2nd-closest mid-near pair sampling
//! - Unnormalized tri-component loss with `d̃ = d² + 1`
//! - Phase 3 `w_mn = 0.0` schedule
//! - Safe `n_components` clamping and full seed propagation

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::embed::nn_descent;
use crate::embed::pca::{Pca, PcaSolver};
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;
use crate::ProgressObserver;

/// Configuration for [`pacmap_fit`].
#[derive(Debug, Clone)]
pub struct PacmapConfig {
    /// Target embedding dimensionality (clamped to `min(n_samples, n_features)`).
    pub n_components: usize,
    /// Number of nearest neighbors per point.
    pub n_neighbors: usize,
    /// Ratio of mid-near pairs per point relative to `n_neighbors`.
    pub mn_ratio: f32,
    /// Ratio of further (repulsive) pairs per point relative to `n_neighbors`.
    pub fp_ratio: f32,
    /// Total Adam optimization iterations across all 3 phases.
    pub num_iters: usize,
    /// Adam learning rate.
    pub lr: f32,
    /// Deterministic random seed propagated to all stages.
    pub seed: u64,
}

impl Default for PacmapConfig {
    fn default() -> Self {
        Self {
            n_components: 2,
            n_neighbors: 10,
            mn_ratio: 0.5,
            fp_ratio: 2.0,
            num_iters: 450,
            lr: 1.0,
            seed: 42,
        }
    }
}

/// Squared Euclidean distance in the low-dimensional embedding.
#[inline(always)]
fn embed_dist_sq(y: &[f32], i: usize, j: usize, nc: usize) -> f32 {
    simd::dist_sq(&y[i * nc..(i + 1) * nc], &y[j * nc..(j + 1) * nc])
}

/// Compute PaCMAP near pairs using scaled distances:
/// `d_scaled(i, j)^2 = d(i, j)^2 / (sigma_i * sigma_j)` where `sigma_i` is the mean
/// Euclidean distance of the 4th..6th nearest neighbors (clamped for small `k`).
fn sample_near_pairs_scaled(
    knn_indices: &[u32],
    knn_distances: &[f32],
    n: usize,
    k_search: usize,
    k_near: usize,
) -> Vec<(u32, u32)> {
    // Per-point local scale sigma_i from neighbors 3..6 (0-indexed: 4th to 6th).
    let lo = 3.min(k_search.saturating_sub(1));
    let hi = 6.min(k_search).max(lo + 1);
    let mut sigma = vec![1.0f32; n];
    for i in 0..n {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for j in lo..hi {
            let d2 = knn_distances[i * k_search + j];
            if d2.is_finite() {
                sum += d2.max(0.0).sqrt();
                cnt += 1;
            }
        }
        sigma[i] = if cnt > 0 {
            (sum / cnt as f32).max(1e-6)
        } else {
            1.0
        };
    }

    let mut pairs = Vec::with_capacity(n * k_near);
    let mut row_cands: Vec<(f32, u32)> = Vec::with_capacity(k_search);
    for i in 0..n {
        row_cands.clear();
        let si = sigma[i];
        for j in 0..k_search {
            let nb = knn_indices[i * k_search + j];
            let d2 = knn_distances[i * k_search + j];
            if nb != u32::MAX && d2.is_finite() {
                let scaled = d2 / (si * sigma[nb as usize]);
                row_cands.push((scaled, nb));
            }
        }
        row_cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, nb) in row_cands.iter().take(k_near) {
            pairs.push((i as u32, nb));
        }
    }
    pairs
}

/// Mid-near pairs per PaCMAP paper: for each pair, sample 6 random candidates (`!= i`)
/// and pick the 2nd closest.
fn sample_mid_near_pairs(
    data: &[f32],
    n: usize,
    d: usize,
    mn_per_point: usize,
    seed: u64,
) -> Vec<(u32, u32)> {
    let sample_one = |i: usize| -> Vec<(u32, u32)> {
        let mut rng =
            XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let mut local = Vec::with_capacity(mn_per_point);
        let mut cands: [(f32, u32); 6] = [(f32::INFINITY, 0); 6];
        let row_i = &data[i * d..(i + 1) * d];

        for _ in 0..mn_per_point {
            let mut filled = 0usize;
            while filled < 6 {
                let j = rng.next_usize(n);
                if j == i {
                    continue;
                }
                let dist = simd::dist_sq(row_i, &data[j * d..(j + 1) * d]);
                cands[filled] = (dist, j as u32);
                filled += 1;
            }
            cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            // 2nd closest candidate (index 1).
            local.push((i as u32, cands[1].1));
        }
        local
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u32, u32)> = (0..n).into_par_iter().flat_map(sample_one).collect();
    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u32, u32)> = (0..n).flat_map(sample_one).collect();
    pairs
}

/// Further pairs: random pairs for global repulsion.
fn sample_further_pairs(n: usize, fp_per_point: usize, seed: u64) -> Vec<(u32, u32)> {
    let sample_one = |i: usize| -> Vec<(u32, u32)> {
        let mut rng =
            XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x5851_f42d_4c95_7f2d) + 1));
        let mut local = Vec::with_capacity(fp_per_point);
        for _ in 0..fp_per_point {
            let mut j = rng.next_usize(n);
            if j == i {
                j = (j + 1) % n;
            }
            local.push((i as u32, j as u32));
        }
        local
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u32, u32)> = (0..n).into_par_iter().flat_map(sample_one).collect();
    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u32, u32)> = (0..n).flat_map(sample_one).collect();
    pairs
}

/// Initialize embedding via PCA (scaled to std = `1e-4` per component), with seeded
/// random fallback if PCA fails or `d > 500`.
fn pca_init(data: &[f32], n: usize, d: usize, nc: usize, seed: u64) -> Vec<f32> {
    if d <= 500
        && let Ok((_res, mut emb)) = Pca::new(nc)
            .solver(PcaSolver::Auto)
            .seed(seed)
            .fit_transform(data, n, d)
    {
        for c in 0..nc {
            let mut var_sum = 0.0f64;
            for i in 0..n {
                let v = emb[i * nc + c] as f64;
                var_sum += v * v;
            }
            let std = (var_sum / n as f64).sqrt() as f32;
            if std > 1e-10 {
                let scale = 1e-4 / std;
                for i in 0..n {
                    emb[i * nc + c] *= scale;
                }
            }
        }
        return emb;
    }

    let mut rng = XorShift64::new(seed);
    (0..n * nc)
        .map(|_| (rng.next_f32() - 0.5) * 2e-4)
        .collect()
}

struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
    beta1: f32,
    beta2: f32,
    eps: f32,
    t: u32,
}

impl AdamState {
    fn new(size: usize) -> Self {
        Self {
            m: vec![0.0; size],
            v: vec![0.0; size],
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-7,
            t: 0,
        }
    }

    fn step(&mut self, grad: &[f32], lr: f32, params: &mut [f32]) {
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        let lr_t = lr * bc2.sqrt() / bc1;
        let (beta1, beta2, eps) = (self.beta1, self.beta2, self.eps);

        let update = |(((m, v), p), g): (((&mut f32, &mut f32), &mut f32), &f32)| {
            *m = beta1 * *m + (1.0 - beta1) * g;
            *v = beta2 * *v + (1.0 - beta2) * g * g;
            *p -= lr_t * *m / (v.sqrt() + eps);
        };

        #[cfg(feature = "parallel")]
        self.m
            .par_iter_mut()
            .zip(self.v.par_iter_mut())
            .zip(params.par_iter_mut())
            .zip(grad.par_iter())
            .for_each(update);
        #[cfg(not(feature = "parallel"))]
        self.m
            .iter_mut()
            .zip(self.v.iter_mut())
            .zip(params.iter_mut())
            .zip(grad.iter())
            .for_each(update);
    }
}

const PAIR_NEAR: u8 = 0;
const PAIR_MN: u8 = 1;
const PAIR_FP: u8 = 2;

fn build_adjacency(
    n: usize,
    near_pairs: &[(u32, u32)],
    mn_pairs: &[(u32, u32)],
    fp_pairs: &[(u32, u32)],
) -> (Vec<u32>, Vec<(u32, u8)>) {
    let groups: [(&[(u32, u32)], u8); 3] = [
        (near_pairs, PAIR_NEAR),
        (mn_pairs, PAIR_MN),
        (fp_pairs, PAIR_FP),
    ];

    let mut degree = vec![0u32; n];
    for (pairs, _) in groups.iter() {
        for &(i, j) in *pairs {
            degree[i as usize] += 1;
            degree[j as usize] += 1;
        }
    }

    let mut offsets = vec![0u32; n + 1];
    for i in 0..n {
        offsets[i + 1] = offsets[i] + degree[i];
    }

    let mut adj: Vec<(u32, u8)> = vec![(0u32, 0u8); offsets[n] as usize];
    let mut cursor = offsets.clone();
    for (pairs, tag) in groups.iter() {
        for &(i, j) in *pairs {
            let (ii, jj) = (i as usize, j as usize);
            adj[cursor[ii] as usize] = (j, *tag);
            cursor[ii] += 1;
            adj[cursor[jj] as usize] = (i, *tag);
            cursor[jj] += 1;
        }
    }

    (offsets, adj)
}

#[allow(clippy::too_many_arguments)]
fn pacmap_optimize(
    embedding: &mut [f32],
    n: usize,
    nc: usize,
    near_pairs: &[(u32, u32)],
    mn_pairs: &[(u32, u32)],
    fp_pairs: &[(u32, u32)],
    n_iters: usize,
    lr: f32,
    progress: Option<&dyn ProgressObserver>,
) {
    let total = n * nc;
    let mut adam = AdamState::new(total);

    // Phase boundaries per PaCMAP paper (100/200/450 ≈ 0.22 / 0.44).
    let phase1_end = (n_iters as f32 * 0.22) as usize;
    let phase2_end = (n_iters as f32 * 0.45) as usize;

    let (offsets, adj) = build_adjacency(n, near_pairs, mn_pairs, fp_pairs);
    let mut grad = vec![0.0f32; total];

    for iter in 0..n_iters {
        // Paper Table 2:
        // Phase 1: w_near = 2.0, w_mn = 1000.0 -> 3.0, w_fp = 1.0
        // Phase 2: w_near = 3.0, w_mn = 3.0,           w_fp = 1.0
        // Phase 3: w_near = 1.0, w_mn = 0.0,           w_fp = 1.0
        let (w_near, w_mn, w_fp) = if iter < phase1_end {
            let t = iter as f32 / phase1_end.max(1) as f32;
            (2.0, 1000.0 * (1.0 - t) + 3.0 * t, 1.0)
        } else if iter < phase2_end {
            (3.0, 3.0, 1.0)
        } else {
            (1.0, 0.0, 1.0)
        };

        grad.fill(0.0);

        let compute_row = |(p, chunk): (usize, &mut [f32])| {
            let start = offsets[p] as usize;
            let end = offsets[p + 1] as usize;
            for &(q, tag) in &adj[start..end] {
                let q = q as usize;
                let d_tilde = embed_dist_sq(embedding, p, q, nc) + 1.0;
                let coeff = match tag {
                    PAIR_NEAR => {
                        let denom = 10.0 + d_tilde;
                        w_near * 20.0 / (denom * denom)
                    }
                    PAIR_MN => {
                        if w_mn == 0.0 {
                            continue;
                        }
                        let denom = 10000.0 + d_tilde;
                        w_mn * 20000.0 / (denom * denom)
                    }
                    _ => {
                        let denom = 1.0 + d_tilde;
                        w_fp * -2.0 / (denom * denom)
                    }
                };
                for c in 0..nc {
                    chunk[c] += coeff * (embedding[p * nc + c] - embedding[q * nc + c]);
                }
            }
        };

        #[cfg(feature = "parallel")]
        grad.par_chunks_mut(nc).enumerate().for_each(compute_row);
        #[cfg(not(feature = "parallel"))]
        grad.chunks_mut(nc).enumerate().for_each(compute_row);

        adam.step(&grad, lr, embedding);

        if let Some(obs) = progress {
            obs.on_step(iter + 1, n_iters, "pacmap");
        }
    }
}

/// Fit PaCMAP on a row-major `(n, d)` matrix and return a row-major `(n, n_components)` embedding.
pub fn pacmap_fit(
    data: &[f32],
    n: usize,
    d: usize,
    config: &PacmapConfig,
    progress: Option<&dyn ProgressObserver>,
) -> Result<Vec<f32>> {
    if n < 3 {
        return Err(Error::InvalidParameter(
            "PaCMAP requires at least 3 data points".into(),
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
    if config.n_components == 0 {
        return Err(Error::InvalidParameter(
            "n_components must be >= 1".into(),
        ));
    }

    // Clamp n_components safely so pca_init, optimization, and output shape always agree.
    let nc = config.n_components.min(n).min(d);
    let k_near = config.n_neighbors.max(1).min(n - 1);
    let k_search = (k_near + 6).min(n - 1).max(k_near);

    let (knn_indices, knn_distances) =
        nn_descent::nn_descent_inner(data, n, d, k_search, 12, 0.001, k_search.min(60), config.seed);

    let mn_per_point = ((k_near as f32 * config.mn_ratio) as usize).max(1);
    let fp_per_point = ((k_near as f32 * config.fp_ratio) as usize).max(1);

    let near_pairs = sample_near_pairs_scaled(&knn_indices, &knn_distances, n, k_search, k_near);
    let mn_pairs = sample_mid_near_pairs(data, n, d, mn_per_point, config.seed.wrapping_add(1));
    let fp_pairs = sample_further_pairs(n, fp_per_point, config.seed.wrapping_add(2));

    let mut embedding = pca_init(data, n, d, nc, config.seed.wrapping_add(3));
    pacmap_optimize(
        &mut embedding,
        n,
        nc,
        &near_pairs,
        &mn_pairs,
        &fp_pairs,
        config.num_iters,
        config.lr,
        progress,
    );

    Ok(embedding)
}
