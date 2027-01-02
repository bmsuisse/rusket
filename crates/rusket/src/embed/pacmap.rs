#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::ProgressObserver;
use crate::embed::nn_descent;
use crate::embed::pca::{Pca, PcaSolver};
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

#[derive(Debug, Clone)]
pub struct PacmapConfig {
    pub n_components: usize,
    pub n_neighbors: usize,
    pub mn_ratio: f32,
    pub fp_ratio: f32,
    pub num_iters: usize,
    pub lr: f32,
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

const KIND_NEAR: u8 = 0;
const KIND_MID: u8 = 1;
const KIND_FAR: u8 = 2;

fn select_scaled_near_pairs(
    knn_idx: &[u32],
    knn_dist_sq: &[f32],
    n: usize,
    k_search: usize,
    k_near: usize,
) -> Vec<(u32, u32)> {
    // Local scale sigma_i = mean Euclidean distance to 4th..6th neighbors (0-indexed 3..6).
    let lo = 3.min(k_search.saturating_sub(1));
    let hi = 6.min(k_search).max(lo + 1);
    let mut scales = vec![1.0f32; n];
    for i in 0..n {
        let mut total = 0.0f32;
        let mut count = 0usize;
        for slot in lo..hi {
            let d2 = knn_dist_sq[i * k_search + slot];
            if d2.is_finite() {
                total += d2.max(0.0).sqrt();
                count += 1;
            }
        }
        if count > 0 {
            scales[i] = (total / count as f32).max(1e-6);
        }
    }

    let mut pairs = Vec::with_capacity(n * k_near);
    let mut row_buf: Vec<(f32, u32)> = Vec::with_capacity(k_search);
    for i in 0..n {
        row_buf.clear();
        let si = scales[i];
        let base = i * k_search;
        for slot in 0..k_search {
            let nb = knn_idx[base + slot];
            let d2 = knn_dist_sq[base + slot];
            if nb != u32::MAX && d2.is_finite() {
                row_buf.push((d2 / (si * scales[nb as usize]), nb));
            }
        }
        row_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pairs.extend(row_buf.iter().take(k_near).map(|&(_, nb)| (i as u32, nb)));
    }
    pairs
}

// Per PaCMAP: draw 6 random points != i and keep the 2nd closest as a mid-near pair.
fn draw_mid_near_pairs(data: &[f32], n: usize, d: usize, per_point: usize, seed: u64) -> Vec<(u32, u32)> {
    let draw_for = |i: usize| -> Vec<(u32, u32)> {
        let mut rng = XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let mut out = Vec::with_capacity(per_point);
        let row_i = &data[i * d..(i + 1) * d];
        let mut pool = [(f32::INFINITY, 0u32); 6];
        for _ in 0..per_point {
            let mut got = 0usize;
            while got < 6 {
                let j = rng.next_usize(n);
                if j == i {
                    continue;
                }
                pool[got] = (simd::dist_sq(row_i, &data[j * d..(j + 1) * d]), j as u32);
                got += 1;
            }
            pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            out.push((i as u32, pool[1].1));
        }
        out
    };

    #[cfg(feature = "parallel")]
    {
        (0..n).into_par_iter().flat_map(draw_for).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).flat_map(draw_for).collect()
    }
}

fn draw_further_pairs(n: usize, per_point: usize, seed: u64) -> Vec<(u32, u32)> {
    let draw_for = |i: usize| -> Vec<(u32, u32)> {
        let mut rng = XorShift64::new(seed.wrapping_add((i as u64).wrapping_mul(0x5851_f42d_4c95_7f2d) + 1));
        let mut out = Vec::with_capacity(per_point);
        for _ in 0..per_point {
            let mut j = rng.next_usize(n);
            if j == i {
                j = (j + 1) % n;
            }
            out.push((i as u32, j as u32));
        }
        out
    };

    #[cfg(feature = "parallel")]
    {
        (0..n).into_par_iter().flat_map(draw_for).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).flat_map(draw_for).collect()
    }
}

fn init_embedding(data: &[f32], n: usize, d: usize, nc: usize, seed: u64) -> Vec<f32> {
    if d <= 500
        && let Ok((_res, mut coords)) = Pca::new(nc)
            .solver(PcaSolver::Auto)
            .seed(seed)
            .fit_transform(data, n, d)
    {
        for col in 0..nc {
            let sum_sq: f64 = (0..n).map(|i| (coords[i * nc + col] as f64).powi(2)).sum();
            let std = (sum_sq / n as f64).sqrt() as f32;
            if std > 1e-10 {
                let factor = 1e-4 / std;
                for i in 0..n {
                    coords[i * nc + col] *= factor;
                }
            }
        }
        return coords;
    }

    let mut rng = XorShift64::new(seed);
    (0..n * nc).map(|_| (rng.next_f32() - 0.5) * 2e-4).collect()
}

fn build_undirected_csr(
    n: usize,
    near: &[(u32, u32)],
    mid: &[(u32, u32)],
    far: &[(u32, u32)],
) -> (Vec<u32>, Vec<(u32, u8)>) {
    let tagged = [(near, KIND_NEAR), (mid, KIND_MID), (far, KIND_FAR)];
    let mut deg = vec![0u32; n];
    for (pairs, _) in tagged {
        for &(u, v) in pairs {
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    let mut ptr = vec![0u32; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut edges = vec![(0u32, 0u8); ptr[n] as usize];
    let mut fill = ptr.clone();
    for (pairs, kind) in tagged {
        for &(u, v) in pairs {
            let (ui, vi) = (u as usize, v as usize);
            edges[fill[ui] as usize] = (v, kind);
            fill[ui] += 1;
            edges[fill[vi] as usize] = (u, kind);
            fill[vi] += 1;
        }
    }
    (ptr, edges)
}

#[allow(clippy::too_many_arguments)]
fn optimize_adam(
    coords: &mut [f32],
    n: usize,
    nc: usize,
    near: &[(u32, u32)],
    mid: &[(u32, u32)],
    far: &[(u32, u32)],
    n_iters: usize,
    lr: f32,
    progress: Option<&dyn ProgressObserver>,
) {
    let total = n * nc;
    let (mut m1, mut m2) = (vec![0.0f32; total], vec![0.0f32; total]);
    let mut grad = vec![0.0f32; total];
    let (ptr, edges) = build_undirected_csr(n, near, mid, far);

    let p1_end = (n_iters as f32 * 0.22) as usize;
    let p2_end = (n_iters as f32 * 0.45) as usize;
    let (beta1, beta2, eps) = (0.9f32, 0.999f32, 1e-7f32);

    for iter in 0..n_iters {
        let (w_near, w_mid, w_far) = if iter < p1_end {
            let frac = iter as f32 / p1_end.max(1) as f32;
            (2.0f32, 1000.0 * (1.0 - frac) + 3.0 * frac, 1.0f32)
        } else if iter < p2_end {
            (3.0, 3.0, 1.0)
        } else {
            (1.0, 0.0, 1.0)
        };

        grad.fill(0.0);
        let row_grad = |(u, g_row): (usize, &mut [f32])| {
            let u_vec = &coords[u * nc..(u + 1) * nc];
            for &(v_raw, kind) in &edges[ptr[u] as usize..ptr[u + 1] as usize] {
                if kind == KIND_MID && w_mid == 0.0 {
                    continue;
                }
                let v = v_raw as usize;
                let v_vec = &coords[v * nc..(v + 1) * nc];
                let d_tilde = simd::dist_sq(u_vec, v_vec) + 1.0;
                let coeff = match kind {
                    KIND_NEAR => {
                        let den = 10.0 + d_tilde;
                        w_near * 20.0 / (den * den)
                    }
                    KIND_MID => {
                        let den = 10000.0 + d_tilde;
                        w_mid * 20000.0 / (den * den)
                    }
                    _ => {
                        let den = 1.0 + d_tilde;
                        w_far * -2.0 / (den * den)
                    }
                };
                for c in 0..nc {
                    g_row[c] += coeff * (u_vec[c] - v_vec[c]);
                }
            }
        };

        #[cfg(feature = "parallel")]
        grad.par_chunks_mut(nc).enumerate().for_each(row_grad);
        #[cfg(not(feature = "parallel"))]
        grad.chunks_mut(nc).enumerate().for_each(row_grad);

        let step_num = (iter + 1) as f32;
        let lr_t = lr * (1.0 - beta2.powf(step_num)).sqrt() / (1.0 - beta1.powf(step_num));
        let apply_adam = |(((m, v), p), &g): (((&mut f32, &mut f32), &mut f32), &f32)| {
            *m = beta1 * *m + (1.0 - beta1) * g;
            *v = beta2 * *v + (1.0 - beta2) * g * g;
            *p -= lr_t * *m / (v.sqrt() + eps);
        };

        #[cfg(feature = "parallel")]
        m1.par_iter_mut()
            .zip(m2.par_iter_mut())
            .zip(coords.par_iter_mut())
            .zip(grad.par_iter())
            .for_each(apply_adam);
        #[cfg(not(feature = "parallel"))]
        m1.iter_mut()
            .zip(m2.iter_mut())
            .zip(coords.iter_mut())
            .zip(grad.iter())
            .for_each(apply_adam);

        if let Some(obs) = progress {
            obs.on_step(iter + 1, n_iters, "pacmap");
        }
    }
}

pub fn pacmap_fit(
    data: &[f32],
    n: usize,
    d: usize,
    config: &PacmapConfig,
    progress: Option<&dyn ProgressObserver>,
) -> Result<Vec<f32>> {
    if n < 3 {
        return Err(Error::InvalidParameter("PaCMAP requires at least 3 data points".into()));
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
    if config.n_components == 0 {
        return Err(Error::InvalidParameter("n_components must be >= 1".into()));
    }

    let nc = config.n_components.min(n).min(d);
    let k_near = config.n_neighbors.max(1).min(n - 1);
    let k_search = (k_near + 6).min(n - 1).max(k_near);

    let (knn_idx, knn_dist_sq) =
        nn_descent::nn_descent_inner(data, n, d, k_search, 12, 0.001, k_search.min(60), config.seed);

    let mn_count = ((k_near as f32 * config.mn_ratio) as usize).max(1);
    let fp_count = ((k_near as f32 * config.fp_ratio) as usize).max(1);

    let near = select_scaled_near_pairs(&knn_idx, &knn_dist_sq, n, k_search, k_near);
    let mid = draw_mid_near_pairs(data, n, d, mn_count, config.seed.wrapping_add(1));
    let far = draw_further_pairs(n, fp_count, config.seed.wrapping_add(2));

    let mut coords = init_embedding(data, n, d, nc, config.seed.wrapping_add(3));
    optimize_adam(
        &mut coords,
        n,
        nc,
        &near,
        &mid,
        &far,
        config.num_iters,
        config.lr,
        progress,
    );
    Ok(coords)
}
