use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::simd;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PcaSolver {
    #[default]
    Auto,
    Exact,
    Randomized,
    Covariance,
}

#[derive(Debug, Clone)]
pub struct PcaResult {
    pub components: Vec<f32>,
    pub explained_variance: Vec<f32>,
    pub explained_variance_ratio: Vec<f32>,
    pub singular_values: Vec<f32>,
    pub mean: Vec<f32>,
    pub n_components: usize,
    pub n_features: usize,
    pub n_samples: usize,
    pub total_variance: f32,
}

#[derive(Debug, Clone)]
pub struct Pca {
    pub n_components: usize,
    pub solver: PcaSolver,
    pub n_iter: usize,
    pub oversampling: usize,
    pub seed: u64,
}

impl Pca {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            solver: PcaSolver::Auto,
            n_iter: 4,
            oversampling: 10,
            seed: 42,
        }
    }

    pub fn solver(mut self, solver: PcaSolver) -> Self {
        self.solver = solver;
        self
    }

    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    pub fn oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<PcaResult> {
        check_dense_shape(data, n_samples, n_features)?;
        if self.n_components == 0 {
            return Err(Error::InvalidParameter("n_components must be >= 1".into()));
        }

        let rank_cap = n_samples.min(n_features);
        let k = self.n_components.min(rank_cap);
        let par = default_par();

        let chosen = match self.solver {
            PcaSolver::Auto => {
                if n_samples > n_features.saturating_mul(2) && n_features <= 2048 {
                    PcaSolver::Covariance
                } else if k < rank_cap && n_samples.max(n_features) > 500 {
                    PcaSolver::Randomized
                } else {
                    PcaSolver::Exact
                }
            }
            PcaSolver::Covariance => {
                if n_features > 4096 && n_features > n_samples.saturating_mul(2) {
                    return Err(Error::InvalidParameter(format!(
                        "covariance solver is excessive for n_features={n_features} >> n_samples={n_samples}"
                    )));
                }
                PcaSolver::Covariance
            }
            explicit => explicit,
        };

        let (components, singular_values, mean, total_variance) = match chosen {
            PcaSolver::Covariance => solve_covariance_pca(data, n_samples, n_features, k, par)?,
            PcaSolver::Randomized => {
                let (mean, total_var) = mean_and_total_variance(data, n_samples, n_features);
                let (comps, svs) = solve_randomized_svd(
                    data,
                    n_samples,
                    n_features,
                    &mean,
                    k,
                    self.n_iter,
                    self.oversampling,
                    self.seed,
                    par,
                )?;
                (comps, svs, mean, total_var)
            }
            PcaSolver::Exact | PcaSolver::Auto => {
                let (mean, total_var) = mean_and_total_variance(data, n_samples, n_features);
                let (comps, svs) = solve_exact_svd(data, n_samples, n_features, &mean, k)?;
                (comps, svs, mean, total_var)
            }
        };

        let dof = (n_samples.saturating_sub(1)).max(1) as f64;
        let explained_variance: Vec<f32> = singular_values
            .iter()
            .map(|&s| ((s as f64 * s as f64) / dof) as f32)
            .collect();
        let inv_tot = if total_variance > 0.0 {
            1.0 / total_variance
        } else {
            0.0
        };
        let explained_variance_ratio: Vec<f32> = explained_variance.iter().map(|&v| v * inv_tot).collect();

        Ok(PcaResult {
            components,
            explained_variance,
            explained_variance_ratio,
            singular_values,
            mean,
            n_components: k,
            n_features,
            n_samples,
            total_variance,
        })
    }

    pub fn transform(data: &[f32], n_samples: usize, n_features: usize, result: &PcaResult) -> Result<Vec<f32>> {
        check_dense_shape(data, n_samples, n_features)?;
        if n_features != result.n_features {
            return Err(Error::InvalidShape(format!(
                "expected {} features, got {n_features}",
                result.n_features
            )));
        }
        if result.mean.len() != n_features {
            return Err(Error::InvalidShape(format!(
                "mean length {} != n_features ({n_features})",
                result.mean.len()
            )));
        }
        let k = result.n_components;
        let comp_len = k
            .checked_mul(n_features)
            .ok_or_else(|| Error::InvalidShape("components size overflow".into()))?;
        if result.components.len() != comp_len {
            return Err(Error::InvalidShape(format!(
                "components length {} != {comp_len}",
                result.components.len()
            )));
        }
        if k == 0 || n_samples == 0 {
            return Ok(Vec::new());
        }

        // Subtract mean in f64 to avoid precision loss when features have large offsets.
        let mut centered = vec![0.0f32; n_samples * n_features];
        for (src_row, dst_row) in data.chunks_exact(n_features).zip(centered.chunks_exact_mut(n_features)) {
            for j in 0..n_features {
                dst_row[j] = (src_row[j] as f64 - result.mean[j] as f64) as f32;
            }
        }

        let mut projected = vec![0.0f32; n_samples * k];
        let x_ref = MatRef::from_row_major_slice(&centered, n_samples, n_features);
        let c_ref = MatRef::from_row_major_slice(&result.components, k, n_features);
        let mut out_mut = MatMut::from_row_major_slice_mut(&mut projected, n_samples, k);
        matmul(
            out_mut.as_mut(),
            Accum::Replace,
            x_ref,
            c_ref.transpose(),
            1.0f32,
            default_par(),
        );
        Ok(projected)
    }

    pub fn fit_transform(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<(PcaResult, Vec<f32>)> {
        let model = self.fit(data, n_samples, n_features)?;
        let projected = Self::transform(data, n_samples, n_features, &model)?;
        Ok((model, projected))
    }
}

#[inline]
pub(crate) fn default_par() -> Par {
    #[cfg(feature = "parallel")]
    {
        Par::rayon(0)
    }
    #[cfg(not(feature = "parallel"))]
    {
        Par::Seq
    }
}

fn check_dense_shape(data: &[f32], n_samples: usize, n_features: usize) -> Result<()> {
    if n_samples == 0 || n_features == 0 {
        return Err(Error::InvalidShape("input matrix must be non-empty".into()));
    }
    let expected = n_samples
        .checked_mul(n_features)
        .ok_or_else(|| Error::CapacityExceeded("matrix dimensions overflow usize".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidShape(format!(
            "data length {} != {n_samples} * {n_features}",
            data.len()
        )));
    }
    Ok(())
}

fn accumulate_chunk_sums(chunk: &[f32], n_features: usize) -> Vec<f64> {
    let mut totals = vec![0.0f64; n_features];
    let mut sub_acc = vec![0.0f32; n_features];
    for sub in chunk.chunks(256 * n_features) {
        sub_acc.fill(0.0);
        for row in sub.chunks_exact(n_features) {
            simd::axpy(1.0, row, &mut sub_acc);
        }
        for (t, &v) in totals.iter_mut().zip(&sub_acc) {
            *t += v as f64;
        }
    }
    totals
}

pub(crate) fn compute_mean(data: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
    let merge = |mut lhs: Vec<f64>, rhs: Vec<f64>| -> Vec<f64> {
        for (a, b) in lhs.iter_mut().zip(rhs) {
            *a += b;
        }
        lhs
    };

    #[cfg(feature = "parallel")]
    let sums = data
        .par_chunks(2048 * n_features)
        .map(|c| accumulate_chunk_sums(c, n_features))
        .reduce(|| vec![0.0f64; n_features], merge);
    #[cfg(not(feature = "parallel"))]
    let sums = data
        .chunks(2048 * n_features)
        .map(|c| accumulate_chunk_sums(c, n_features))
        .fold(vec![0.0f64; n_features], merge);

    let inv = 1.0 / n_samples as f64;
    sums.into_iter().map(|s| (s * inv) as f32).collect()
}

fn mean_and_total_variance(data: &[f32], n_samples: usize, n_features: usize) -> (Vec<f32>, f32) {
    struct WelfordBlock {
        n: f64,
        mean: Vec<f64>,
        sse: f64,
    }

    let summarize = |chunk: &[f32]| -> WelfordBlock {
        let count = (chunk.len() / n_features) as f64;
        let sums = accumulate_chunk_sums(chunk, n_features);
        let inv = if count > 0.0 { 1.0 / count } else { 0.0 };
        let mean: Vec<f64> = sums.into_iter().map(|s| s * inv).collect();
        let mut sse = 0.0f64;
        for row in chunk.chunks_exact(n_features) {
            for j in 0..n_features {
                let diff = row[j] as f64 - mean[j];
                sse += diff * diff;
            }
        }
        WelfordBlock { n: count, mean, sse }
    };

    let combine = |mut a: WelfordBlock, b: WelfordBlock| -> WelfordBlock {
        if a.n == 0.0 {
            return b;
        }
        if b.n == 0.0 {
            return a;
        }
        let n_ab = a.n + b.n;
        let scale = (a.n * b.n) / n_ab;
        let ratio_b = b.n / n_ab;
        let mut delta_norm_sq = 0.0f64;
        for j in 0..n_features {
            let d = b.mean[j] - a.mean[j];
            delta_norm_sq += d * d;
            a.mean[j] += d * ratio_b;
        }
        a.sse += b.sse + delta_norm_sq * scale;
        a.n = n_ab;
        a
    };

    let identity = || WelfordBlock {
        n: 0.0,
        mean: vec![0.0f64; n_features],
        sse: 0.0,
    };

    #[cfg(feature = "parallel")]
    let merged = data
        .par_chunks(2048 * n_features)
        .map(summarize)
        .reduce(identity, combine);
    #[cfg(not(feature = "parallel"))]
    let merged = data.chunks(2048 * n_features).map(summarize).fold(identity(), combine);

    let dof = (n_samples.saturating_sub(1)).max(1) as f64;
    let mean_f32: Vec<f32> = merged.mean.into_iter().map(|v| v as f32).collect();
    (mean_f32, (merged.sse / dof) as f32)
}

// Enforce deterministic orientation: largest-magnitude finite entry in each component row is positive.
pub(crate) fn svd_flip(components: &mut [f32], n_features: usize) {
    if n_features == 0 {
        return;
    }
    for row in components.chunks_exact_mut(n_features) {
        let mut peak_idx = 0usize;
        let mut peak_abs = -1.0f32;
        for (j, &v) in row.iter().enumerate() {
            let av = v.abs();
            if av.is_finite() && av > peak_abs {
                peak_abs = av;
                peak_idx = j;
            }
        }
        if row[peak_idx].is_finite() && row[peak_idx] < 0.0 {
            for v in row.iter_mut() {
                *v = -*v;
            }
        }
    }
}

fn fused_mean_and_lower_gram(data: &[f32], n_samples: usize, n_features: usize, par: Par) -> (Vec<f32>, Mat<f32>) {
    #[cfg(feature = "parallel")]
    if n_samples >= 512 && n_features <= 1024 {
        let workers = rayon::current_num_threads().max(1);
        let tile = (n_samples / (workers * 2)).clamp(256, 2048);
        let (sums, gram) = data
            .par_chunks(tile * n_features)
            .map(|chunk| {
                let rows = chunk.len() / n_features;
                let sums = accumulate_chunk_sums(chunk, n_features);
                let x = MatRef::from_row_major_slice(chunk, rows, n_features);
                let mut g = Mat::<f32>::zeros(n_features, n_features);
                tri_matmul(
                    g.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    x.transpose(),
                    BlockStructure::Rectangular,
                    x,
                    BlockStructure::Rectangular,
                    1.0f32,
                    Par::Seq,
                );
                (sums, g)
            })
            .reduce(
                || (vec![0.0f64; n_features], Mat::<f32>::zeros(n_features, n_features)),
                |(mut s1, mut g1), (s2, g2)| {
                    for (a, b) in s1.iter_mut().zip(s2) {
                        *a += b;
                    }
                    for c in 0..n_features {
                        for r in c..n_features {
                            g1[(r, c)] += g2[(r, c)];
                        }
                    }
                    (s1, g1)
                },
            );
        let inv = 1.0 / n_samples as f64;
        return (sums.into_iter().map(|s| (s * inv) as f32).collect(), gram);
    }

    let mean = compute_mean(data, n_samples, n_features);
    let x = MatRef::from_row_major_slice(data, n_samples, n_features);
    let mut gram = Mat::<f32>::zeros(n_features, n_features);
    tri_matmul(
        gram.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        x.transpose(),
        BlockStructure::Rectangular,
        x,
        BlockStructure::Rectangular,
        1.0f32,
        par,
    );
    (mean, gram)
}

type PcaSolution = (Vec<f32>, Vec<f32>, Vec<f32>, f32);

fn solve_covariance_pca(data: &[f32], n_samples: usize, n_features: usize, k: usize, par: Par) -> Result<PcaSolution> {
    let (mean, mut gram_f32) = fused_mean_and_lower_gram(data, n_samples, n_features, par);
    let n_f = n_samples as f64;
    let dof = (n_samples.saturating_sub(1)).max(1) as f64;

    let mut trace = 0.0f64;
    let mut offset_energy = 0.0f64;
    let mut ill_conditioned = false;
    for c in 0..n_features {
        let mc = mean[c] as f64;
        offset_energy += n_f * mc * mc;
        for r in c..n_features {
            let shifted = gram_f32[(r, c)] as f64 - n_f * (mean[r] as f64) * mc;
            gram_f32[(r, c)] = shifted as f32;
            if r == c {
                if !shifted.is_finite() || shifted < 0.0 {
                    ill_conditioned = true;
                } else {
                    trace += shifted;
                }
            }
        }
    }

    if !ill_conditioned
        && offset_energy <= 100.0 * trace.max(0.0)
        && let Ok(eig) = gram_f32.self_adjoint_eigen(Side::Lower)
    {
        let evals = eig.S().column_vector();
        let evecs = eig.U();
        let mut comps = vec![0.0f32; k * n_features];
        let mut svs = Vec::with_capacity(k);
        for idx in 0..k {
            let col = n_features - 1 - idx;
            svs.push(evals[col].max(0.0).sqrt());
            for j in 0..n_features {
                comps[idx * n_features + j] = evecs[(j, col)];
            }
        }
        svd_flip(&mut comps, n_features);
        return Ok((comps, svs, mean, (trace.max(0.0) / dof) as f32));
    }

    // Offset dominates variance: recompute centered Gramian directly in f64 to avoid cancellation.
    let tile = 1024usize.min(n_samples);
    let block_gram = |chunk: &[f32]| -> Mat<f64> {
        let rows = chunk.len() / n_features;
        let centered = Mat::<f64>::from_fn(rows, n_features, |r, c| {
            chunk[r * n_features + c] as f64 - mean[c] as f64
        });
        let mut g = Mat::<f64>::zeros(n_features, n_features);
        tri_matmul(
            g.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            centered.transpose(),
            BlockStructure::Rectangular,
            centered.as_ref(),
            BlockStructure::Rectangular,
            1.0f64,
            Par::Seq,
        );
        g
    };
    let merge_gram = |mut a: Mat<f64>, b: Mat<f64>| -> Mat<f64> {
        for c in 0..n_features {
            for r in c..n_features {
                a[(r, c)] += b[(r, c)];
            }
        }
        a
    };

    #[cfg(feature = "parallel")]
    let gram_f64 = data
        .par_chunks(tile * n_features)
        .map(block_gram)
        .reduce(|| Mat::<f64>::zeros(n_features, n_features), merge_gram);
    #[cfg(not(feature = "parallel"))]
    let gram_f64 = data
        .chunks(tile * n_features)
        .map(block_gram)
        .fold(Mat::<f64>::zeros(n_features, n_features), merge_gram);

    let trace_f64: f64 = (0..n_features).map(|i| gram_f64[(i, i)].max(0.0)).sum();
    let eig = gram_f64
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| Error::NumericalFailure("covariance eigendecomposition failed".into()))?;
    let evals = eig.S().column_vector();
    let evecs = eig.U();
    let mut comps = vec![0.0f32; k * n_features];
    let mut svs = Vec::with_capacity(k);
    for idx in 0..k {
        let col = n_features - 1 - idx;
        svs.push(evals[col].max(0.0).sqrt() as f32);
        for j in 0..n_features {
            comps[idx * n_features + j] = evecs[(j, col)] as f32;
        }
    }
    svd_flip(&mut comps, n_features);
    Ok((comps, svs, mean, (trace_f64 / dof) as f32))
}

fn solve_exact_svd(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let centered = Mat::<f32>::from_fn(n_samples, n_features, |r, c| data[r * n_features + c] - mean[c]);
    let svd = centered
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("exact thin SVD failed".into()))?;
    let s_col = svd.S().column_vector();
    let v_mat = svd.V();

    let mut comps = vec![0.0f32; k * n_features];
    let mut svs = Vec::with_capacity(k);
    for idx in 0..k {
        svs.push(s_col[idx]);
        for j in 0..n_features {
            comps[idx * n_features + j] = v_mat[(j, idx)];
        }
    }
    svd_flip(&mut comps, n_features);
    Ok((comps, svs))
}

fn centered_right_mul(x: MatRef<'_, f32>, mean: &[f32], rhs: MatRef<'_, f32>, mut dst: MatMut<'_, f32>, par: Par) {
    let (n, d, m) = (x.nrows(), x.ncols(), rhs.ncols());
    matmul(dst.as_mut(), Accum::Replace, x, rhs, 1.0f32, par);
    for c in 0..m {
        let mut dot = 0.0f64;
        for j in 0..d {
            dot += mean[j] as f64 * rhs[(j, c)] as f64;
        }
        let bias = dot as f32;
        for r in 0..n {
            dst[(r, c)] -= bias;
        }
    }
}

fn centered_left_t_mul(x: MatRef<'_, f32>, mean: &[f32], rhs: MatRef<'_, f32>, mut dst: MatMut<'_, f32>, par: Par) {
    let (n, d, m) = (x.nrows(), x.ncols(), rhs.ncols());
    matmul(dst.as_mut(), Accum::Replace, x.transpose(), rhs, 1.0f32, par);
    for c in 0..m {
        let mut col_sum = 0.0f64;
        for r in 0..n {
            col_sum += rhs[(r, c)] as f64;
        }
        for j in 0..d {
            dst[(j, c)] -= (mean[j] as f64 * col_sum) as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_randomized_svd(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
    n_iter: usize,
    oversampling: usize,
    seed: u64,
    par: Par,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let sketch = k.saturating_add(oversampling).min(n_samples).min(n_features);
    let x = MatRef::from_row_major_slice(data, n_samples, n_features);

    let mut rng = XorShift64::new(seed);
    let mut omega = Mat::<f32>::zeros(n_features, sketch);
    for c in 0..sketch {
        let mut r = 0;
        while r < n_features {
            let u1 = rng.next_f32().max(1e-7);
            let u2 = rng.next_f32();
            let mag = (-2.0 * u1.ln()).sqrt();
            let angle = std::f32::consts::TAU * u2;
            omega[(r, c)] = mag * angle.cos();
            if r + 1 < n_features {
                omega[(r + 1, c)] = mag * angle.sin();
            }
            r += 2;
        }
    }

    let mut y = Mat::<f32>::zeros(n_samples, sketch);
    let mut z = Mat::<f32>::zeros(n_features, sketch);
    centered_right_mul(x, mean, omega.as_ref(), y.as_mut(), par);

    let mut q = y.as_ref().qr().compute_thin_Q();
    for _ in 0..n_iter {
        centered_left_t_mul(x, mean, q.as_ref(), z.as_mut(), par);
        let q_z = z.as_ref().qr().compute_thin_Q();
        centered_right_mul(x, mean, q_z.as_ref(), y.as_mut(), par);
        q = y.as_ref().qr().compute_thin_Q();
    }

    let mut b = Mat::<f32>::zeros(sketch, n_features);
    matmul(b.as_mut(), Accum::Replace, q.as_ref().transpose(), x, 1.0f32, par);
    for row_b in 0..sketch {
        let mut q_sum = 0.0f64;
        for r in 0..n_samples {
            q_sum += q[(r, row_b)] as f64;
        }
        for j in 0..n_features {
            b[(row_b, j)] -= (q_sum * mean[j] as f64) as f32;
        }
    }

    let svd = b
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("randomized SVD failed on projected sketch".into()))?;
    let s_col = svd.S().column_vector();
    let v_mat = svd.V();

    let mut comps = vec![0.0f32; k * n_features];
    let mut svs = Vec::with_capacity(k);
    for idx in 0..k {
        svs.push(s_col[idx]);
        for j in 0..n_features {
            comps[idx * n_features + j] = v_mat[(j, idx)];
        }
    }
    svd_flip(&mut comps, n_features);
    Ok((comps, svs))
}
