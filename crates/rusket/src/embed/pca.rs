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
            return Err(Error::InvalidParameter(
                "n_components must be >= 1".into(),
            ));
        }

        let min_dim = n_samples.min(n_features);
        let k = self.n_components.min(min_dim);
        let mean = compute_mean(data, n_samples, n_features);
        let total_variance = compute_total_variance(data, n_samples, n_features, &mean);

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

        let (components, singular_values) = match use_solver {
            PcaSolver::Covariance => {
                fit_covariance(data, n_samples, n_features, &mean, k, par)?
            }
            PcaSolver::Randomized => fit_randomized(
                data,
                n_samples,
                n_features,
                &mean,
                k,
                self.n_iter,
                self.oversampling,
                self.seed,
                par,
            )?,
            PcaSolver::Exact | PcaSolver::Auto => {
                fit_exact(data, n_samples, n_features, &mean, k)?
            }
        };

        let dof = if n_samples > 1 {
            (n_samples - 1) as f64
        } else {
            1.0
        };
        let explained_variance: Vec<f32> = singular_values
            .iter()
            .map(|&sv| ((sv as f64 * sv as f64) / dof) as f32)
            .collect();
        let inv_total = if total_variance > 0.0 {
            1.0 / total_variance
        } else {
            0.0
        };
        let explained_variance_ratio: Vec<f32> = explained_variance
            .iter()
            .map(|&ev| ev * inv_total)
            .collect();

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
    pub fn transform(
        data: &[f32],
        n_samples: usize,
        n_features: usize,
        result: &PcaResult,
    ) -> Result<Vec<f32>> {
        validate_matrix(data, n_samples, n_features)?;
        if n_features != result.n_features {
            return Err(Error::InvalidShape(format!(
                "data has {n_features} features, expected {}",
                result.n_features
            )));
        }
        let k = result.n_components;
        let mut out = vec![0.0f32; n_samples * k];
        gemm_row_major(
            false,
            true,
            n_samples,
            k,
            n_features,
            1.0,
            data,
            &result.components,
            0.0,
            &mut out,
            default_par(),
        );

        let mut mu_proj = vec![0.0f64; k];
        for c in 0..k {
            let row = &result.components[c * n_features..(c + 1) * n_features];
            let mut acc = 0.0f64;
            for f in 0..n_features {
                acc += result.mean[f] as f64 * row[f] as f64;
            }
            mu_proj[c] = acc;
        }

        let subtract = |row: &mut [f32]| {
            for c in 0..k {
                row[c] -= mu_proj[c] as f32;
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(k).for_each(subtract);
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(k).for_each(subtract);

        Ok(out)
    }

    /// Fit PCA and return both the [`PcaResult`] and projected coordinates.
    pub fn fit_transform(
        &self,
        data: &[f32],
        n_samples: usize,
        n_features: usize,
    ) -> Result<(PcaResult, Vec<f32>)> {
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

/// Compute per-feature means using `f64` accumulation.
pub(crate) fn compute_mean(data: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
    let chunk_rows = 2048;
    let fold_fn = |chunk: &[f32]| -> Vec<f64> {
        let mut acc = vec![0.0f64; n_features];
        for row in chunk.chunks_exact(n_features) {
            for f in 0..n_features {
                acc[f] += row[f] as f64;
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

/// Compute exact total sample variance `||X - mean||_F^2 / (n_samples - 1)` in `f64`.
fn compute_total_variance(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
) -> f32 {
    let chunk_fn = |chunk: &[f32]| -> f64 {
        let mut acc = 0.0f64;
        for row in chunk.chunks_exact(n_features) {
            for f in 0..n_features {
                let d = row[f] as f64 - mean[f] as f64;
                acc += d * d;
            }
        }
        acc
    };
    #[cfg(feature = "parallel")]
    let ss: f64 = data.par_chunks(2048 * n_features).map(chunk_fn).sum();
    #[cfg(not(feature = "parallel"))]
    let ss: f64 = data.chunks(2048 * n_features).map(chunk_fn).sum();

    let dof = if n_samples > 1 {
        (n_samples - 1) as f64
    } else {
        1.0
    };
    (ss / dof) as f32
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

/// Covariance PCA using blocked centered `faer::matmul` with `f64` accumulation
/// and `self_adjoint_eigen`.
fn fit_covariance(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
    par: faer::Par,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut gram = faer::Mat::<f64>::zeros(n_features, n_features);
    let block_rows = 1024usize.min(n_samples);
    let mut block = faer::Mat::<f64>::zeros(block_rows, n_features);

    let mut start = 0;
    while start < n_samples {
        let len = (start + block_rows).min(n_samples) - start;
        for r in 0..len {
            let src = &data[(start + r) * n_features..(start + r + 1) * n_features];
            for c in 0..n_features {
                block[(r, c)] = src[c] as f64 - mean[c] as f64;
            }
        }
        let b_sub = block.subrows(0, len);
        faer::linalg::matmul::matmul(
            gram.as_mut(),
            faer::Accum::Add,
            b_sub.transpose(),
            b_sub,
            1.0f64,
            par,
        );
        start += len;
    }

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
    Ok((components, singular_values))
}

/// Exact thin SVD on centered matrix.
fn fit_exact(
    data: &[f32],
    n_samples: usize,
    n_features: usize,
    mean: &[f32],
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let centered = faer::Mat::<f32>::from_fn(n_samples, n_features, |r, c| {
        data[r * n_features + c] - mean[c]
    });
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

/// Randomized SVD with thin QR and QR-stabilized power iterations.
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
    let mut rng = XorShift64::new(seed);
    let mut omega = vec![0.0f32; n_features * k_extra];
    for chunk in omega.chunks_mut(2) {
        let mut u1 = rng.next_f32();
        while u1 <= 1e-7 {
            u1 = rng.next_f32();
        }
        let u2 = rng.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        chunk[0] = r * theta.cos();
        if chunk.len() == 2 {
            chunk[1] = r * theta.sin();
        }
    }

    // Centered sketch: Y = (X - mu) * Omega
    let mut y_buf = vec![0.0f32; n_samples * k_extra];
    mul_centered_right(data, n_samples, n_features, mean, &omega, k_extra, &mut y_buf, par);

    // QR-stabilized power iterations
    let mut q_mat = faer::MatRef::from_row_major_slice(&y_buf, n_samples, k_extra)
        .qr()
        .compute_thin_Q();
    let mut z_buf = vec![0.0f32; n_features * k_extra];
    let mut q_buf = vec![0.0f32; n_samples * k_extra];

    for _ in 0..n_iter {
        for r in 0..n_samples {
            for c in 0..k_extra {
                q_buf[r * k_extra + c] = q_mat[(r, c)];
            }
        }
        mul_centered_left_t(data, n_samples, n_features, mean, &q_buf, k_extra, &mut z_buf, par);
        let z_q = faer::MatRef::from_row_major_slice(&z_buf, n_features, k_extra)
            .qr()
            .compute_thin_Q();
        for r in 0..n_features {
            for c in 0..k_extra {
                z_buf[r * k_extra + c] = z_q[(r, c)];
            }
        }
        mul_centered_right(data, n_samples, n_features, mean, &z_buf, k_extra, &mut y_buf, par);
        q_mat = faer::MatRef::from_row_major_slice(&y_buf, n_samples, k_extra)
            .qr()
            .compute_thin_Q();
    }

    for r in 0..n_samples {
        for c in 0..k_extra {
            q_buf[r * k_extra + c] = q_mat[(r, c)];
        }
    }

    // B = Q^T * (X - mu)  (k_extra x n_features)
    let mut b_buf = vec![0.0f32; k_extra * n_features];
    gemm_row_major(
        true,
        false,
        k_extra,
        n_features,
        n_samples,
        1.0,
        &q_buf,
        data,
        0.0,
        &mut b_buf,
        par,
    );
    let mut q_col_sums = vec![0.0f64; k_extra];
    for r in 0..n_samples {
        let row = &q_buf[r * k_extra..(r + 1) * k_extra];
        for c in 0..k_extra {
            q_col_sums[c] += row[c] as f64;
        }
    }
    for i in 0..k_extra {
        let qs = q_col_sums[i];
        let row = &mut b_buf[i * n_features..(i + 1) * n_features];
        for j in 0..n_features {
            row[j] -= (qs * mean[j] as f64) as f32;
        }
    }

    let b_mat = faer::MatRef::from_row_major_slice(&b_buf, k_extra, n_features);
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

/// Compute `out = (X - mean) * rhs` where `X` is `(n, d)` and `rhs` is `(d, cols)`.
#[allow(clippy::too_many_arguments)]
fn mul_centered_right(
    x: &[f32],
    n: usize,
    d: usize,
    mean: &[f32],
    rhs: &[f32],
    cols: usize,
    out: &mut [f32],
    par: faer::Par,
) {
    gemm_row_major(false, false, n, cols, d, 1.0, x, rhs, 0.0, out, par);
    let mut mu_rhs = vec![0.0f64; cols];
    for i in 0..d {
        let mi = mean[i] as f64;
        let row = &rhs[i * cols..(i + 1) * cols];
        for j in 0..cols {
            mu_rhs[j] += mi * row[j] as f64;
        }
    }
    let sub = |row: &mut [f32]| {
        for j in 0..cols {
            row[j] -= mu_rhs[j] as f32;
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(cols).for_each(sub);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(cols).for_each(sub);
}

/// Compute `out = (X - mean)^T * rhs` where `X` is `(n, d)` and `rhs` is `(n, cols)`.
#[allow(clippy::too_many_arguments)]
fn mul_centered_left_t(
    x: &[f32],
    n: usize,
    d: usize,
    mean: &[f32],
    rhs: &[f32],
    cols: usize,
    out: &mut [f32],
    par: faer::Par,
) {
    gemm_row_major(true, false, d, cols, n, 1.0, x, rhs, 0.0, out, par);
    let mut col_sums = vec![0.0f64; cols];
    for r in 0..n {
        let row = &rhs[r * cols..(r + 1) * cols];
        for j in 0..cols {
            col_sums[j] += row[j] as f64;
        }
    }
    for f in 0..d {
        let mf = mean[f] as f64;
        let row = &mut out[f * cols..(f + 1) * cols];
        for j in 0..cols {
            row[j] -= (mf * col_sums[j]) as f32;
        }
    }
}
