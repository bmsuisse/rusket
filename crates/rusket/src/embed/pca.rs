//! Pure-Rust Principal Component Analysis (PCA) backed by `faer`.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;

/// Solver strategy for [`Pca::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PcaSolver {
    /// Automatically choose between covariance eigendecomposition, randomized SVD, and exact SVD.
    #[default]
    Auto,
    /// Full thin SVD of the centered data matrix.
    Exact,
    /// Randomized SVD (Halko-Martinsson-Tropp) with QR-stabilized power iterations.
    Randomized,
    /// Eigendecomposition of the centered sample covariance matrix `X_c^T X_c`.
    Covariance,
}

/// Fitted PCA model parameters and variance diagnostics.
#[derive(Debug, Clone)]
pub struct PcaResult {
    /// Row-major principal axes of shape `(n_components, n_features)`.
    pub components: Vec<f32>,
    /// Variance explained by each principal component (`n_components`).
    pub explained_variance: Vec<f32>,
    /// Fraction of total variance explained by each component (`n_components`).
    pub explained_variance_ratio: Vec<f32>,
    /// Singular values corresponding to each component (`n_components`).
    pub singular_values: Vec<f32>,
    /// Per-feature sample mean (`n_features`).
    pub mean: Vec<f32>,
    /// Number of retained components.
    pub n_components: usize,
    /// Number of input features.
    pub n_features: usize,
    /// Number of training samples.
    pub n_samples: usize,
    /// Total sample variance `||X - mean||_F^2 / (n_samples - 1)`.
    pub total_variance: f32,
}

/// Configuration and entry point for Principal Component Analysis.
#[derive(Debug, Clone)]
pub struct Pca {
    /// Requested number of components (clamped to `min(n_samples, n_features)` at fit time).
    pub n_components: usize,
    /// SVD/eigendecomposition solver strategy.
    pub solver: PcaSolver,
    /// Number of QR-stabilized power iterations for randomized SVD.
    pub n_iter: usize,
    /// Oversampling dimension added to `n_components` for randomized SVD.
    pub oversampling: usize,
    /// Deterministic PRNG seed used by randomized SVD.
    pub seed: u64,
}

impl Pca {
    /// Create a new [`Pca`] configuration with default solver (`Auto`), `n_iter = 4`,
    /// `oversampling = 10`, and `seed = 42`.
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            solver: PcaSolver::Auto,
            n_iter: 4,
            oversampling: 10,
            seed: 42,
        }
    }

    /// Set the solver strategy.
    pub fn solver(mut self, solver: PcaSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Set the number of power iterations for randomized SVD.
    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    /// Set the oversampling parameter for randomized SVD.
    pub fn oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the deterministic seed for randomized SVD.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit PCA on a row-major `(n_samples, n_features)` matrix.
    pub fn fit(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<PcaResult> {
        validate_matrix(data, n_samples, n_features)?;
        if self.n_components == 0 {
            return Err(Error::InvalidParameter("n_components must be >= 1".into()));
        }

        let min_dim = n_samples.min(n_features);
        let k = self.n_components.min(min_dim);
        let par = default_par();

        let use_solver = match self.solver {
            PcaSolver::Auto => {
                if n_samples > n_features.saturating_mul(2) && n_features <= 2048 {
                    PcaSolver::Covariance
                } else if k < min_dim && n_samples.max(n_features) > 500 {
                    PcaSolver::Randomized
                } else {
                    PcaSolver::Exact
                }
            }
            PcaSolver::Covariance => {
                if n_features > 4096 && n_features > n_samples.saturating_mul(2) {
                    return Err(Error::InvalidParameter(format!(
                        "covariance solver is unsafe/excessive for n_features={n_features} >> n_samples={n_samples}; use Exact or Randomized"
                    )));
                }
                PcaSolver::Covariance
            }
            other => other,
        };

        let (components, singular_values, mean, total_variance) = match use_solver {
            PcaSolver::Covariance => {
                let (c, s, mean, tv) = fit_covariance(data, n_samples, n_features, k, par)?;
                (c, s, mean, tv)
            }
            PcaSolver::Randomized => {
                let (mean, total_variance) = compute_mean_and_total_variance(data, n_samples, n_features);
                let (c, s) = fit_randomized(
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
                (c, s, mean, total_variance)
            }
            PcaSolver::Exact | PcaSolver::Auto => {
                let (mean, total_variance) = compute_mean_and_total_variance(data, n_samples, n_features);
                let (c, s) = fit_exact(data, n_samples, n_features, &mean, k)?;
                (c, s, mean, total_variance)
            }
        };

        let dof = if n_samples > 1 { (n_samples - 1) as f64 } else { 1.0 };
        let explained_variance: Vec<f32> = singular_values
            .iter()
            .map(|&sv| ((sv as f64 * sv as f64) / dof) as f32)
            .collect();
        let inv_total = if total_variance > 0.0 {
            1.0 / total_variance
        } else {
            0.0
        };
        let explained_variance_ratio: Vec<f32> = explained_variance.iter().map(|&ev| ev * inv_total).collect();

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

    /// Project a row-major `(n_samples, n_features)` matrix into the fitted PCA subspace.
    pub fn transform(data: &[f32], n_samples: usize, n_features: usize, result: &PcaResult) -> Result<Vec<f32>> {
        validate_matrix(data, n_samples, n_features)?;
        if n_features != result.n_features {
            return Err(Error::InvalidShape(format!(
                "data has {n_features} features, expected {}",
                result.n_features
            )));
        }
        let k = result.n_components;
        if result.mean.len() != n_features {
            return Err(Error::InvalidShape(format!(
                "mean length {} != n_features ({n_features})",
                result.mean.len()
            )));
        }
        let comp_expected = k
            .checked_mul(n_features)
            .ok_or_else(|| Error::InvalidShape("components shape overflow".into()))?;
        if result.components.len() != comp_expected {
            return Err(Error::InvalidShape(format!(
                "components length {} != n_components*n_features ({comp_expected})",
                result.components.len()
            )));
        }
        if k == 0 || n_samples == 0 {
            return Ok(Vec::new());
        }
        // Center data in f64 before projecting to avoid catastrophic cancellation on offset data.
        let mut centered = vec![0.0f32; n_samples * n_features];
        for r in 0..n_samples {
            let src = &data[r * n_features..(r + 1) * n_features];
            let dst = &mut centered[r * n_features..(r + 1) * n_features];
            for f in 0..n_features {
                dst[f] = (src[f] as f64 - result.mean[f] as f64) as f32;
            }
        }
        let mut out = vec![0.0f32; n_samples * k];
        gemm_row_major(
            false,
            true,
            n_samples,
            k,
            n_features,
            1.0,
            &centered,
            &result.components,
            0.0,
            &mut out,
            default_par(),
        );
        Ok(out)
    }

    /// Fit PCA and return both the [`PcaResult`] and projected coordinates.
    pub fn fit_transform(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<(PcaResult, Vec<f32>)> {
        let result = self.fit(data, n_samples, n_features)?;
        let projected = Self::transform(data, n_samples, n_features, &result)?;
        Ok((result, projected))
    }
}

#[inline]
pub(crate) fn default_par() -> faer::Par {
    #[cfg(feature = "parallel")]
    {
        faer::Par::rayon(0)
    }
    #[cfg(not(feature = "parallel"))]
    {
        faer::Par::Seq
    }
}

fn validate_matrix(data: &[f32], n_samples: usize, n_features: usize) -> Result<()> {
    if n_samples == 0 || n_features == 0 {
        return Err(Error::InvalidShape(
            "input matrix must have at least one sample and one feature".into(),
        ));
    }
    let expected = n_samples
        .checked_mul(n_features)
        .ok_or_else(|| Error::CapacityExceeded("matrix dimensions overflow usize".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidShape(format!(
            "data length {} does not match {n_samples} * {n_features} ({expected})",
            data.len()
        )));
    }
    Ok(())
}

/// Compute per-feature means using SIMD `f32` 256-row sub-block accumulation flushed to `f64`.
pub(crate) fn compute_mean(data: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
    let chunk_rows = 2048;
    let fold_fn = |chunk: &[f32]| -> Vec<f64> {
        let mut acc = vec![0.0f64; n_features];
        let mut block = vec![0.0f32; n_features];
        for sub in chunk.chunks(256 * n_features) {
            block.fill(0.0);
            for row in sub.chunks_exact(n_features) {
                crate::math::simd::axpy(1.0, row, &mut block);
            }
            for f in 0..n_features {
                acc[f] += block[f] as f64;
            }
        }
        acc
    };
    let reduce_fn = |mut a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
        for f in 0..n_features {
            a[f] += b[f];
        }
        a
    };

    #[cfg(feature = "parallel")]
    let sums = data
        .par_chunks(chunk_rows * n_features)
        .map(fold_fn)
        .reduce(|| vec![0.0f64; n_features], reduce_fn);
    #[cfg(not(feature = "parallel"))]
    let sums = data
        .chunks(chunk_rows * n_features)
        .map(fold_fn)
        .fold(vec![0.0f64; n_features], reduce_fn);

    let inv_n = 1.0 / n_samples as f64;
    sums.into_iter().map(|s| (s * inv_n) as f32).collect()
}

/// Compute per-feature means and exact total sample variance in a single pass
/// using parallel Chan/Welford chunk merging in `f64`.
fn compute_mean_and_total_variance(data: &[f32], n_samples: usize, n_features: usize) -> (Vec<f32>, f32) {
    struct ChunkStats {
        count: f64,
        mean: Vec<f64>,
        m2: f64,
    }

    let chunk_rows = 2048;
    let fold_fn = |chunk: &[f32]| -> ChunkStats {
        let count = (chunk.len() / n_features) as f64;
        let mut sums = vec![0.0f64; n_features];
        for row in chunk.chunks_exact(n_features) {
            for f in 0..n_features {
                sums[f] += row[f] as f64;
            }
        }
        let inv = if count > 0.0 { 1.0 / count } else { 0.0 };
        let mean: Vec<f64> = sums.into_iter().map(|s| s * inv).collect();
        let mut m2 = 0.0f64;
        for row in chunk.chunks_exact(n_features) {
            for f in 0..n_features {
                let d = row[f] as f64 - mean[f];
                m2 += d * d;
            }
        }
        ChunkStats { count, mean, m2 }
    };

    let reduce_fn = |mut a: ChunkStats, b: ChunkStats| -> ChunkStats {
        if a.count == 0.0 {
            return b;
        }
        if b.count == 0.0 {
            return a;
        }
        let total = a.count + b.count;
        let factor = (a.count * b.count) / total;
        let wb = b.count / total;
        let mut delta_sq = 0.0f64;
        for f in 0..n_features {
            let delta = b.mean[f] - a.mean[f];
            delta_sq += delta * delta;
            a.mean[f] += delta * wb;
        }
        a.m2 += b.m2 + delta_sq * factor;
        a.count = total;
        a
    };

    #[cfg(feature = "parallel")]
    let stats = data.par_chunks(chunk_rows * n_features).map(fold_fn).reduce(
        || ChunkStats {
            count: 0.0,
            mean: vec![0.0f64; n_features],
            m2: 0.0,
        },
        reduce_fn,
    );
    #[cfg(not(feature = "parallel"))]
    let stats = data.chunks(chunk_rows * n_features).map(fold_fn).fold(
        ChunkStats {
            count: 0.0,
            mean: vec![0.0f64; n_features],
            m2: 0.0,
        },
        reduce_fn,
    );

    let dof = if n_samples > 1 { (n_samples - 1) as f64 } else { 1.0 };
    let mean_f32: Vec<f32> = stats.mean.into_iter().map(|m| m as f32).collect();
    (mean_f32, (stats.m2 / dof) as f32)
}

/// Deterministic, NaN-safe sign flip for SVD components (row-major `k * n_features`).
pub(crate) fn svd_flip(components: &mut [f32], n_features: usize) {
    if n_features == 0 {
        return;
    }
    let k = components.len() / n_features;
    for comp in 0..k {
        let row = &mut components[comp * n_features..(comp + 1) * n_features];
        let mut max_idx = 0usize;
        let mut max_abs = -1.0f32;
        for (i, &val) in row.iter().enumerate() {
            let a = val.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
                max_idx = i;
            }
        }
        if row[max_idx].is_finite() && row[max_idx] < 0.0 {
            for v in row.iter_mut() {
                *v = -*v;
            }
        }
    }
}

/// Row-major GEMM: `C = alpha * op(A) * op(B) + beta * C`.
///
/// Uses pure `faer::matmul` by default; Apple Accelerate is strictly opt-in via
/// `#[cfg(feature = "accelerate")]`.
#[allow(clippy::too_many_arguments)]
fn gemm_row_major(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
    par: faer::Par,
) {
    let (rows_a, cols_a) = if trans_a { (k, m) } else { (m, k) };
    let (rows_b, cols_b) = if trans_b { (n, k) } else { (k, n) };
    let a_mat = faer::MatRef::from_row_major_slice(a, rows_a, cols_a);
    let b_mat = faer::MatRef::from_row_major_slice(b, rows_b, cols_b);
    let a_ref = if trans_a { a_mat.transpose() } else { a_mat };
    let b_ref = if trans_b { b_mat.transpose() } else { b_mat };

    let accum = if beta == 0.0 {
        faer::Accum::Replace
    } else {
        if beta != 1.0 {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        faer::Accum::Add
    };
    let mut c_mat = faer::MatMut::from_row_major_slice_mut(c, m, n);
    faer::linalg::matmul::matmul(c_mat.as_mut(), accum, a_ref, b_ref, alpha, par);
}

/// Fused single-pass K-split parallel `mean` and lower-triangular `X^T X` in `f32`.
///
/// Each Rayon worker processes a cache-resident horizontal slice of `data`,
/// computing both column sums (256-row SIMD `f32` sub-blocks flushed to `f64`)
/// and `X_chunk^T X_chunk` in a single pass over memory.
fn compute_mean_and_gram_f32(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    par: faer::Par,
) -> (Vec<f32>, faer::Mat<f32>) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};

    #[cfg(feature = "parallel")]
    if n_samples >= 512 && n_features <= 1024 {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_rows = (n_samples / (n_threads * 2)).clamp(256, 2048);
        let (sums, gram) = data
            .par_chunks(chunk_rows * n_features)
            .map(|chunk| {
                let rows = chunk.len() / n_features;
                let mut acc = vec![0.0f64; n_features];
                let mut block = vec![0.0f32; n_features];
                for sub in chunk.chunks(256 * n_features) {
                    block.fill(0.0);
                    for row in sub.chunks_exact(n_features) {
                        crate::math::simd::axpy(1.0, row, &mut block);
                    }
                    for f in 0..n_features {
                        acc[f] += block[f] as f64;
                    }
                }
                let x_chunk = faer::MatRef::from_row_major_slice(chunk, rows, n_features);
                let mut local_gram = faer::Mat::<f32>::zeros(n_features, n_features);
                tri_matmul(
                    local_gram.as_mut(),
                    BlockStructure::TriangularLower,
                    faer::Accum::Replace,
                    x_chunk.transpose(),
                    BlockStructure::Rectangular,
                    x_chunk,
                    BlockStructure::Rectangular,
                    1.0f32,
                    faer::Par::Seq,
                );
                (acc, local_gram)
            })
            .reduce(
                || {
                    (
                        vec![0.0f64; n_features],
                        faer::Mat::<f32>::zeros(n_features, n_features),
                    )
                },
                |(mut a_sum, mut a_gram), (b_sum, b_gram)| {
                    for f in 0..n_features {
                        a_sum[f] += b_sum[f];
                    }
                    for col in 0..n_features {
                        for row in col..n_features {
                            a_gram[(row, col)] += b_gram[(row, col)];
                        }
                    }
                    (a_sum, a_gram)
                },
            );
        let inv_n = 1.0 / n_samples as f64;
        let mean: Vec<f32> = sums.into_iter().map(|s| (s * inv_n) as f32).collect();
        return (mean, gram);
    }

    let mean = compute_mean(data, n_samples, n_features);
    let x_ref = faer::MatRef::from_row_major_slice(data, n_samples, n_features);
    let mut gram_f32 = faer::Mat::<f32>::zeros(n_features, n_features);
    tri_matmul(
        gram_f32.as_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        x_ref.transpose(),
        BlockStructure::Rectangular,
        x_ref,
        BlockStructure::Rectangular,
        1.0f32,
        par,
    );
    (mean, gram_f32)
}

type CovPcaOut = (Vec<f32>, Vec<f32>, Vec<f32>, f32);

/// Covariance PCA using fused K-split single-pass `mean + X^T X` (with `f64` centering shift,
/// fast `f32` eigendecomposition when well-conditioned, and automatic exact parallel-centered
/// `f64` fallback when mean offset dominates variance).
/// Returns `(components, singular_values, mean, total_variance)`.
fn fit_covariance(data: &[f32], n_samples: usize, n_features: usize, k: usize, par: faer::Par) -> Result<CovPcaOut> {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};

    let (mean, mut gram_f32) = compute_mean_and_gram_f32(data, n_samples, n_features, par);

    let n_f64 = n_samples as f64;
    let mut trace_centered = 0.0f64;
    let mut mean_sq_sum = 0.0f64;
    let mut bad_diag = false;

    for col in 0..n_features {
        let mc = mean[col] as f64;
        mean_sq_sum += n_f64 * mc * mc;
        for row in col..n_features {
            let val = gram_f32[(row, col)] as f64 - n_f64 * (mean[row] as f64) * mc;
            gram_f32[(row, col)] = val as f32;
            if row == col {
                if !val.is_finite() || val < 0.0 {
                    bad_diag = true;
                } else {
                    trace_centered += val;
                }
            }
        }
    }

    let dof = if n_samples > 1 { (n_samples - 1) as f64 } else { 1.0 };

    // Fast path: well-conditioned `f32` self-adjoint eigendecomposition (~2x faster than f64).
    if !bad_diag
        && mean_sq_sum <= 100.0 * trace_centered.max(0.0)
        && let Ok(eig) = gram_f32.self_adjoint_eigen(faer::Side::Lower)
    {
        let total_variance = (trace_centered.max(0.0) / dof) as f32;
        let s_vals = eig.S().column_vector();
        let u_mat = eig.U();

        let mut components = vec![0.0f32; k * n_features];
        let mut singular_values = Vec::with_capacity(k);
        for comp in 0..k {
            let col = n_features - 1 - comp;
            let lam = s_vals[col].max(0.0);
            singular_values.push(lam.sqrt());
            for feat in 0..n_features {
                components[comp * n_features + feat] = u_mat[(feat, col)];
            }
        }
        svd_flip(&mut components, n_features);
        return Ok((components, singular_values, mean, total_variance));
    }

    // Fallback: exact parallel-centered `f64` Gramian when offset dominates variance.
    let block_rows = 1024usize.min(n_samples);
    let fold_gram = |chunk: &[f32]| -> faer::Mat<f64> {
        let rows = chunk.len() / n_features;
        let mut local_block = faer::Mat::<f64>::zeros(rows, n_features);
        let mut local_gram = faer::Mat::<f64>::zeros(n_features, n_features);
        for r in 0..rows {
            let src = &chunk[r * n_features..(r + 1) * n_features];
            for c in 0..n_features {
                local_block[(r, c)] = src[c] as f64 - mean[c] as f64;
            }
        }
        tri_matmul(
            local_gram.as_mut(),
            BlockStructure::TriangularLower,
            faer::Accum::Replace,
            local_block.transpose(),
            BlockStructure::Rectangular,
            local_block.as_ref(),
            BlockStructure::Rectangular,
            1.0f64,
            faer::Par::Seq,
        );
        local_gram
    };
    let reduce_gram = |mut a: faer::Mat<f64>, b: faer::Mat<f64>| -> faer::Mat<f64> {
        for col in 0..n_features {
            for row in col..n_features {
                a[(row, col)] += b[(row, col)];
            }
        }
        a
    };

    #[cfg(feature = "parallel")]
    let gram = data
        .par_chunks(block_rows * n_features)
        .map(fold_gram)
        .reduce(|| faer::Mat::<f64>::zeros(n_features, n_features), reduce_gram);
    #[cfg(not(feature = "parallel"))]
    let gram = data
        .chunks(block_rows * n_features)
        .map(fold_gram)
        .fold(faer::Mat::<f64>::zeros(n_features, n_features), reduce_gram);

    trace_centered = 0.0;
    for i in 0..n_features {
        trace_centered += gram[(i, i)].max(0.0);
    }
    let total_variance = (trace_centered.max(0.0) / dof) as f32;

    let eig = gram
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|_| Error::NumericalFailure("covariance eigendecomposition failed".into()))?;
    let s_vals = eig.S().column_vector();
    let u_mat = eig.U();

    let mut components = vec![0.0f32; k * n_features];
    let mut singular_values = Vec::with_capacity(k);
    for comp in 0..k {
        let col = n_features - 1 - comp;
        let lam = s_vals[col].max(0.0);
        singular_values.push(lam.sqrt() as f32);
        for feat in 0..n_features {
            components[comp * n_features + feat] = u_mat[(feat, col)] as f32;
        }
    }
    svd_flip(&mut components, n_features);
    Ok((components, singular_values, mean, total_variance))
}

/// Exact thin SVD on centered matrix.
fn fit_exact(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let centered = faer::Mat::<f32>::from_fn(n_samples, n_features, |r, c| data[r * n_features + c] - mean[c]);
    let svd = centered
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("exact SVD failed".into()))?;
    let s_vec = svd.S().column_vector();
    let v_mat = svd.V();

    let mut components = vec![0.0f32; k * n_features];
    let mut singular_values = Vec::with_capacity(k);
    for comp in 0..k {
        singular_values.push(s_vec[comp]);
        for feat in 0..n_features {
            components[comp * n_features + feat] = v_mat[(feat, comp)];
        }
    }
    svd_flip(&mut components, n_features);
    Ok((components, singular_values))
}

/// Randomized SVD with thin QR and zero-copy QR-stabilized power iterations.
#[allow(clippy::too_many_arguments)]
fn fit_randomized(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
    n_iter: usize,
    oversampling: usize,
    seed: u64,
    par: faer::Par,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let k_extra = k.saturating_add(oversampling).min(n_samples).min(n_features);
    let x_ref = faer::MatRef::from_row_major_slice(data, n_samples, n_features);

    let mut rng = XorShift64::new(seed);
    let mut omega = faer::Mat::<f32>::zeros(n_features, k_extra);
    for c in 0..k_extra {
        let mut r = 0;
        while r < n_features {
            let mut u1 = rng.next_f32();
            while u1 <= 1e-7 {
                u1 = rng.next_f32();
            }
            let u2 = rng.next_f32();
            let rad = (-2.0 * u1.ln()).sqrt();
            let theta = std::f32::consts::TAU * u2;
            omega[(r, c)] = rad * theta.cos();
            if r + 1 < n_features {
                omega[(r + 1, c)] = rad * theta.sin();
            }
            r += 2;
        }
    }

    // Centered sketch: Y = (X - mu) * Omega
    let mut y_mat = faer::Mat::<f32>::zeros(n_samples, k_extra);
    let mut z_mat = faer::Mat::<f32>::zeros(n_features, k_extra);
    mul_centered_right_mat(x_ref, mean, omega.as_ref(), y_mat.as_mut(), par);

    let mut q_mat = y_mat.as_ref().qr().compute_thin_Q();
    for _ in 0..n_iter {
        mul_centered_left_t_mat(x_ref, mean, q_mat.as_ref(), z_mat.as_mut(), par);
        let z_q = z_mat.as_ref().qr().compute_thin_Q();
        mul_centered_right_mat(x_ref, mean, z_q.as_ref(), y_mat.as_mut(), par);
        q_mat = y_mat.as_ref().qr().compute_thin_Q();
    }

    // B = Q^T * (X - mu)  (k_extra x n_features)
    let mut b_mat = faer::Mat::<f32>::zeros(k_extra, n_features);
    faer::linalg::matmul::matmul(
        b_mat.as_mut(),
        faer::Accum::Replace,
        q_mat.as_ref().transpose(),
        x_ref,
        1.0f32,
        par,
    );
    for i in 0..k_extra {
        let mut qs = 0.0f64;
        for r in 0..n_samples {
            qs += q_mat[(r, i)] as f64;
        }
        for j in 0..n_features {
            b_mat[(i, j)] -= (qs * mean[j] as f64) as f32;
        }
    }

    let svd = b_mat
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("randomized SVD failed on projected matrix".into()))?;
    let s_vec = svd.S().column_vector();
    let v_mat = svd.V();

    let mut components = vec![0.0f32; k * n_features];
    let mut singular_values = Vec::with_capacity(k);
    for comp in 0..k {
        singular_values.push(s_vec[comp]);
        for feat in 0..n_features {
            components[comp * n_features + feat] = v_mat[(feat, comp)];
        }
    }
    svd_flip(&mut components, n_features);
    Ok((components, singular_values))
}

/// Compute `out = (X - mean) * rhs` directly on `faer` matrix views.
fn mul_centered_right_mat(
    x: faer::MatRef<'_, f32>,
    mean: &[f32],
    rhs: faer::MatRef<'_, f32>,
    mut out: faer::MatMut<'_, f32>,
    par: faer::Par,
) {
    let n = x.nrows();
    let d = x.ncols();
    let cols = rhs.ncols();
    faer::linalg::matmul::matmul(out.as_mut(), faer::Accum::Replace, x, rhs, 1.0f32, par);
    for j in 0..cols {
        let mut mu_r = 0.0f64;
        for i in 0..d {
            mu_r += mean[i] as f64 * rhs[(i, j)] as f64;
        }
        let shift = mu_r as f32;
        for r in 0..n {
            out[(r, j)] -= shift;
        }
    }
}

/// Compute `out = (X - mean)^T * rhs` directly on `faer` matrix views.
fn mul_centered_left_t_mat(
    x: faer::MatRef<'_, f32>,
    mean: &[f32],
    rhs: faer::MatRef<'_, f32>,
    mut out: faer::MatMut<'_, f32>,
    par: faer::Par,
) {
    let n = x.nrows();
    let d = x.ncols();
    let cols = rhs.ncols();
    faer::linalg::matmul::matmul(out.as_mut(), faer::Accum::Replace, x.transpose(), rhs, 1.0f32, par);
    for j in 0..cols {
        let mut col_sum = 0.0f64;
        for r in 0..n {
            col_sum += rhs[(r, j)] as f64;
        }
        for f in 0..d {
            out[(f, j)] -= (mean[f] as f64 * col_sum) as f32;
        }
    }
}
