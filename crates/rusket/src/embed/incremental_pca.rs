//! Pure-Rust Incremental PCA (Ross et al. 2008 + Chan parallel variance update).

use crate::embed::pca::{compute_mean, svd_flip};
use crate::error::{Error, Result};

/// Streaming Principal Component Analysis updated batch-by-batch.
#[derive(Debug, Clone)]
pub struct IncrementalPca {
    n_components: usize,
    n_features: usize,
    n_samples_seen: usize,
    mean: Vec<f32>,
    components: Vec<f32>, // row-major (n_components, n_features)
    singular_values: Vec<f32>,
    explained_variance: Vec<f32>,
    explained_variance_ratio: Vec<f32>,
    m2: Vec<f64>, // per-feature sum of squared deviations (Chan's algorithm)
}

impl IncrementalPca {
    /// Create a new [`IncrementalPca`] instance for `n_components` and `n_features`.
    pub fn new(n_components: usize, n_features: usize) -> Result<Self> {
        if n_components == 0 {
            return Err(Error::InvalidParameter(
                "n_components must be >= 1".into(),
            ));
        }
        if n_features == 0 {
            return Err(Error::InvalidParameter(
                "n_features must be >= 1".into(),
            ));
        }
        let k = n_components.min(n_features);
        Ok(Self {
            n_components: k,
            n_features,
            n_samples_seen: 0,
            mean: vec![0.0; n_features],
            components: vec![0.0; k * n_features],
            singular_values: vec![0.0; k],
            explained_variance: vec![0.0; k],
            explained_variance_ratio: vec![0.0; k],
            m2: vec![0.0; n_features],
        })
    }

    /// Incrementally update the PCA model with a row-major batch `(n_samples, n_features)`.
    ///
    /// Empty batches (`n_samples == 0`) are treated as a safe no-op.
    pub fn partial_fit(&mut self, data: &[f32], n_samples: usize, n_features: usize) -> Result<()> {
        if n_features != self.n_features {
            return Err(Error::InvalidShape(format!(
                "batch has {n_features} features, expected {}",
                self.n_features
            )));
        }
        let expected = n_samples
            .checked_mul(n_features)
            .ok_or_else(|| Error::CapacityExceeded("batch size overflows usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} != {n_samples} * {n_features} ({expected})",
                data.len()
            )));
        }
        if n_samples == 0 {
            return Ok(());
        }

        let mu_batch = compute_mean(data, n_samples, n_features);

        // Batch sum of squared deviations per feature (for Chan's variance update).
        let mut batch_m2 = vec![0.0f64; n_features];
        for row in data.chunks_exact(n_features) {
            for f in 0..n_features {
                let d = row[f] as f64 - mu_batch[f] as f64;
                batch_m2[f] += d * d;
            }
        }

        let had_previous = self.n_samples_seen > 0;
        let mut mean_correction = vec![0.0f32; n_features];

        if !had_previous {
            self.mean.copy_from_slice(&mu_batch);
            self.m2 = batch_m2;
            self.n_samples_seen = n_samples;
        } else {
            let n_old = self.n_samples_seen as f64;
            let n_new = n_samples as f64;
            let n_total = n_old + n_new;
            let w_old = n_old / n_total;
            let w_new = n_new / n_total;
            let corr_factor = (n_old * n_new) / n_total;
            let corr_scale = corr_factor.sqrt() as f32;

            for f in 0..n_features {
                let delta = mu_batch[f] as f64 - self.mean[f] as f64;
                self.mean[f] = (self.mean[f] as f64 * w_old + mu_batch[f] as f64 * w_new) as f32;
                self.m2[f] += batch_m2[f] + delta * delta * corr_factor;
                mean_correction[f] = corr_scale * (-delta as f32);
            }
            self.n_samples_seen += n_samples;
        }

        // Build augmented matrix M = [diag(S) * V^T; X_batch - mu_batch; mean_correction]
        let prev_rows = if had_previous { self.n_components } else { 0 };
        let corr_rows = if had_previous { 1 } else { 0 };
        let total_rows = prev_rows + n_samples + corr_rows;
        let mut m_mat = faer::Mat::<f32>::zeros(total_rows, n_features);

        let mut row_idx = 0;
        if had_previous {
            for c in 0..self.n_components {
                let sv = self.singular_values[c];
                let comp = &self.components[c * n_features..(c + 1) * n_features];
                for f in 0..n_features {
                    m_mat[(row_idx, f)] = sv * comp[f];
                }
                row_idx += 1;
            }
        }
        for r in 0..n_samples {
            let src = &data[r * n_features..(r + 1) * n_features];
            for f in 0..n_features {
                m_mat[(row_idx, f)] = src[f] - mu_batch[f];
            }
            row_idx += 1;
        }
        if had_previous {
            for f in 0..n_features {
                m_mat[(row_idx, f)] = mean_correction[f];
            }
        }

        let svd = m_mat
            .thin_svd()
            .map_err(|_| Error::NumericalFailure("IncrementalPca SVD failed to converge".into()))?;
        let s_vec = svd.S().column_vector();
        let v_mat = svd.V();

        let k_actual = self.n_components.min(total_rows).min(n_features);
        self.components.fill(0.0);
        self.singular_values.fill(0.0);
        for c in 0..k_actual {
            self.singular_values[c] = s_vec[c];
            let dst = &mut self.components[c * n_features..(c + 1) * n_features];
            for f in 0..n_features {
                dst[f] = v_mat[(f, c)];
            }
        }
        svd_flip(&mut self.components, n_features);

        // Update explained variance and ratio using exact total variance from Chan's M2.
        let dof = if self.n_samples_seen > 1 {
            (self.n_samples_seen - 1) as f64
        } else {
            1.0
        };
        let total_var: f64 = self.m2.iter().sum::<f64>() / dof;
        let inv_total = if total_var > 0.0 {
            1.0 / total_var
        } else {
            0.0
        };
        for c in 0..self.n_components {
            let sv = self.singular_values[c] as f64;
            let ev = (sv * sv) / dof;
            self.explained_variance[c] = ev as f32;
            self.explained_variance_ratio[c] = (ev * inv_total) as f32;
        }

        Ok(())
    }

    /// Project a row-major `(n_samples, n_features)` matrix using the current components and mean.
    pub fn transform(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<Vec<f32>> {
        if n_features != self.n_features {
            return Err(Error::InvalidShape(format!(
                "data has {n_features} features, expected {}",
                self.n_features
            )));
        }
        let expected = n_samples
            .checked_mul(n_features)
            .ok_or_else(|| Error::CapacityExceeded("matrix size overflows usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} != {n_samples} * {n_features} ({expected})",
                data.len()
            )));
        }
        let k = self.n_components;
        let mut out = vec![0.0f32; n_samples * k];
        for r in 0..n_samples {
            let row = &data[r * n_features..(r + 1) * n_features];
            let out_row = &mut out[r * k..(r + 1) * k];
            for c in 0..k {
                let comp = &self.components[c * n_features..(c + 1) * n_features];
                let mut acc = 0.0f64;
                for f in 0..n_features {
                    acc += (row[f] as f64 - self.mean[f] as f64) * comp[f] as f64;
                }
                out_row[c] = acc as f32;
            }
        }
        Ok(out)
    }

    /// Number of retained principal components.
    #[inline]
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Number of input features.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Total number of samples observed across `partial_fit` calls.
    #[inline]
    pub fn n_samples_seen(&self) -> usize {
        self.n_samples_seen
    }

    /// Running per-feature sample mean (`n_features`).
    #[inline]
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// Current principal axes in row-major `(n_components, n_features)` order.
    #[inline]
    pub fn components(&self) -> &[f32] {
        &self.components
    }

    /// Singular values corresponding to each retained component.
    #[inline]
    pub fn singular_values(&self) -> &[f32] {
        &self.singular_values
    }

    /// Variance explained by each retained component.
    #[inline]
    pub fn explained_variance(&self) -> &[f32] {
        &self.explained_variance
    }

    /// Fraction of total variance explained by each retained component.
    #[inline]
    pub fn explained_variance_ratio(&self) -> &[f32] {
        &self.explained_variance_ratio
    }
}
