use faer::Mat;

use crate::embed::pca::{compute_mean, svd_flip};
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct IncrementalPca {
    n_components: usize,
    n_features: usize,
    n_samples_seen: usize,
    mean: Vec<f32>,
    components: Vec<f32>,
    singular_values: Vec<f32>,
    explained_variance: Vec<f32>,
    explained_variance_ratio: Vec<f32>,
    m2: Vec<f64>,
}

impl IncrementalPca {
    pub fn new(n_components: usize, n_features: usize) -> Result<Self> {
        if n_components == 0 || n_features == 0 {
            return Err(Error::InvalidParameter(
                "n_components and n_features must both be >= 1".into(),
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

    pub fn partial_fit(&mut self, data: &[f32], n_samples: usize, n_features: usize) -> Result<()> {
        if n_features != self.n_features {
            return Err(Error::InvalidShape(format!(
                "expected {} features, got {n_features}",
                self.n_features
            )));
        }
        let expected = n_samples
            .checked_mul(n_features)
            .ok_or_else(|| Error::CapacityExceeded("batch dimensions overflow usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} != {n_samples} * {n_features}",
                data.len()
            )));
        }
        if n_samples == 0 {
            return Ok(());
        }

        let batch_mean = compute_mean(data, n_samples, n_features);
        let mut batch_sse = vec![0.0f64; n_features];
        for row in data.chunks_exact(n_features) {
            for j in 0..n_features {
                let d = row[j] as f64 - batch_mean[j] as f64;
                batch_sse[j] += d * d;
            }
        }

        let has_history = self.n_samples_seen > 0;
        let mut correction = vec![0.0f32; n_features];

        if !has_history {
            self.mean.copy_from_slice(&batch_mean);
            self.m2 = batch_sse;
            self.n_samples_seen = n_samples;
        } else {
            let n_prev = self.n_samples_seen as f64;
            let n_cur = n_samples as f64;
            let n_tot = n_prev + n_cur;
            let cross = (n_prev * n_cur) / n_tot;
            let scale = cross.sqrt();
            for j in 0..n_features {
                let diff = batch_mean[j] as f64 - self.mean[j] as f64;
                self.mean[j] = ((self.mean[j] as f64 * n_prev + batch_mean[j] as f64 * n_cur) / n_tot) as f32;
                self.m2[j] += batch_sse[j] + diff * diff * cross;
                correction[j] = (-diff * scale) as f32;
            }
            self.n_samples_seen += n_samples;
        }

        let extra_rows = if has_history { self.n_components + 1 } else { 0 };
        let total_rows = extra_rows + n_samples;
        let mut stacked = Mat::<f32>::zeros(total_rows, n_features);

        let mut cursor = 0usize;
        if has_history {
            for c in 0..self.n_components {
                let s = self.singular_values[c];
                let axis = &self.components[c * n_features..(c + 1) * n_features];
                for j in 0..n_features {
                    stacked[(cursor, j)] = s * axis[j];
                }
                cursor += 1;
            }
        }
        for row in data.chunks_exact(n_features) {
            for j in 0..n_features {
                stacked[(cursor, j)] = row[j] - batch_mean[j];
            }
            cursor += 1;
        }
        if has_history {
            for (j, &val) in correction.iter().enumerate() {
                stacked[(cursor, j)] = val;
            }
        }

        let svd = stacked
            .thin_svd()
            .map_err(|_| Error::NumericalFailure("IncrementalPca SVD failed".into()))?;
        let s_col = svd.S().column_vector();
        let v_mat = svd.V();

        let kept = self.n_components.min(total_rows).min(n_features);
        self.components.fill(0.0);
        self.singular_values.fill(0.0);
        for c in 0..kept {
            self.singular_values[c] = s_col[c];
            let axis = &mut self.components[c * n_features..(c + 1) * n_features];
            for j in 0..n_features {
                axis[j] = v_mat[(j, c)];
            }
        }
        svd_flip(&mut self.components, n_features);

        let dof = (self.n_samples_seen.saturating_sub(1)).max(1) as f64;
        let total_var = self.m2.iter().sum::<f64>() / dof;
        let inv_tot = if total_var > 0.0 { 1.0 / total_var } else { 0.0 };
        for c in 0..self.n_components {
            let sv = self.singular_values[c] as f64;
            let var = (sv * sv) / dof;
            self.explained_variance[c] = var as f32;
            self.explained_variance_ratio[c] = (var * inv_tot) as f32;
        }
        Ok(())
    }

    pub fn transform(&self, data: &[f32], n_samples: usize, n_features: usize) -> Result<Vec<f32>> {
        if n_features != self.n_features {
            return Err(Error::InvalidShape(format!(
                "expected {} features, got {n_features}",
                self.n_features
            )));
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
        let k = self.n_components;
        let mut out = vec![0.0f32; n_samples * k];
        for (r, row) in data.chunks_exact(n_features).enumerate() {
            let dst = &mut out[r * k..(r + 1) * k];
            for (c, slot) in dst.iter_mut().enumerate() {
                let axis = &self.components[c * n_features..(c + 1) * n_features];
                let mut sum = 0.0f64;
                for j in 0..n_features {
                    sum += (row[j] as f64 - self.mean[j] as f64) * axis[j] as f64;
                }
                *slot = sum as f32;
            }
        }
        Ok(out)
    }

    #[inline]
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    #[inline]
    pub fn n_samples_seen(&self) -> usize {
        self.n_samples_seen
    }

    #[inline]
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    #[inline]
    pub fn components(&self) -> &[f32] {
        &self.components
    }

    #[inline]
    pub fn singular_values(&self) -> &[f32] {
        &self.singular_values
    }

    #[inline]
    pub fn explained_variance(&self) -> &[f32] {
        &self.explained_variance
    }

    #[inline]
    pub fn explained_variance_ratio(&self) -> &[f32] {
        &self.explained_variance_ratio
    }
}
