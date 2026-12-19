//! RP3beta (Random Walk with Restart / 3-step bipartite random walk) recommender.
//!
//! Implements Paudel et al. (2016), *Updatable, Accurate, Diverse, and Scalable
//! Recommendations for Interactive Applications*, computing the 3-step bipartite
//! transition matrix:
//!
//! ```text
//! W[i, j] = (sum_u P_iu[i, u] * P_ui[u, j])^alpha / d_j^beta,   i != j
//! ```
//!
//! with `f64` accumulation, optional row-wise normalization, deterministic row-wise
//! top-`K` sparsification, and Rayon parallelism gated behind `#[cfg(feature = "parallel")]`.

use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::{cmp_score_desc, top_k_from_scores};

thread_local! {
    /// Per-thread scratch buffers `(scores, seen, touched)` for sparse row accumulation.
    static RP3_SCRATCH: RefCell<(Vec<f64>, Vec<bool>, Vec<usize>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Builder for fitting an [`Rp3BetaModel`].
#[derive(Debug, Clone)]
pub struct Rp3Beta {
    /// Transition probability exponent `alpha >= 0` (typically in `[0.5, 1.0]`).
    pub alpha: f32,
    /// Popularity debiasing exponent `beta >= 0` (typically in `[0.0, 1.0]`).
    pub beta: f32,
    /// Maximum number of neighbors retained per item row (`0` keeps no edges).
    pub top_k: usize,
    /// Whether to L1-normalize each similarity row after top-`K` truncation.
    pub normalize_similarity: bool,
}

impl Default for Rp3Beta {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            beta: 0.4,
            top_k: 100,
            normalize_similarity: false,
        }
    }
}

impl Rp3Beta {
    /// Create a new [`Rp3Beta`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the transition probability exponent `alpha`.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the popularity debiasing exponent `beta`.
    pub fn beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    /// Set the maximum number of neighbors kept per item row.
    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Enable or disable row-wise L1 normalization of the similarity matrix.
    pub fn normalize_similarity(mut self, normalize_similarity: bool) -> Self {
        self.normalize_similarity = normalize_similarity;
        self
    }

    /// Validate hyperparameters.
    fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidParameter(
                "alpha must be finite and >= 0".into(),
            ));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(Error::InvalidParameter(
                "beta must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    /// Fit the RP3beta sparse item-item similarity graph from `interactions`.
    ///
    /// Computes `P_ui = A_ui / d_u`, `P_iu = A_ui / d_i`, and
    /// `W_ij = (P_iu^T P_ui)_ij^alpha / d_j^beta` with zero diagonal, using `f64`
    /// accumulation and row-wise top-`K` pruning.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<Rp3BetaModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();

        if n_items == 0 || n_users == 0 || self.top_k == 0 {
            return Ok(Rp3BetaModel {
                indptr: vec![0usize; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                n_items,
            });
        }

        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        // Compute user degrees d_u and item degrees d_i in f64.
        let mut user_deg = vec![0.0f64; n_users];
        let mut item_deg = vec![0.0f64; n_items];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            let mut sum_u = 0.0f64;
            for idx in s..e {
                let v = dt[idx] as f64;
                if v > 0.0 {
                    sum_u += v;
                    item_deg[ix[idx] as usize] += v;
                }
            }
            user_deg[u] = sum_u;
        }

        // Precompute item popularity penalty factor d_j^{-beta}.
        let beta = self.beta as f64;
        let alpha = self.alpha as f64;
        let item_pop_inv: Vec<f64> = item_deg
            .iter()
            .map(|&d| {
                if d > 0.0 {
                    if beta == 0.0 { 1.0 } else { d.powf(-beta) }
                } else {
                    0.0
                }
            })
            .collect();

        let item_deg_inv: Vec<f64> = item_deg
            .iter()
            .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
            .collect();

        // Build row-normalized P_ui CSR (users x items).
        let mut p_ui_data = vec![0.0f64; dt.len()];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            let d_u = user_deg[u];
            if d_u > 0.0 {
                let inv_u = 1.0 / d_u;
                for idx in s..e {
                    let v = dt[idx] as f64;
                    p_ui_data[idx] = if v > 0.0 { v * inv_u } else { 0.0 };
                }
            }
        }

        // Build P_iu CSR (items x users) via transpose of positive entries.
        let mut p_iu_indptr = vec![0usize; n_items + 1];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            for idx in s..e {
                if dt[idx] > 0.0 {
                    p_iu_indptr[ix[idx] as usize + 1] += 1;
                }
            }
        }
        for i in 0..n_items {
            p_iu_indptr[i + 1] += p_iu_indptr[i];
        }
        let nnz_pos = p_iu_indptr[n_items];
        let mut p_iu_indices = vec![0usize; nnz_pos];
        let mut p_iu_data = vec![0.0f64; nnz_pos];
        let mut cursor = p_iu_indptr[..n_items].to_vec();
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            for idx in s..e {
                let v = dt[idx] as f64;
                if v > 0.0 {
                    let item = ix[idx] as usize;
                    let pos = cursor[item];
                    p_iu_indices[pos] = u;
                    p_iu_data[pos] = v * item_deg_inv[item];
                    cursor[item] += 1;
                }
            }
        }

        let top_k = self.top_k;
        let normalize = self.normalize_similarity;

        let compute_row = |i: usize| -> (Vec<usize>, Vec<f32>) {
            RP3_SCRATCH.with(|cell| {
                let (scores, seen, touched) = &mut *cell.borrow_mut();
                if scores.len() < n_items {
                    scores.resize(n_items, 0.0);
                    seen.resize(n_items, false);
                }
                touched.clear();

                let rs = p_iu_indptr[i];
                let re = p_iu_indptr[i + 1];
                for pos in rs..re {
                    let u = p_iu_indices[pos];
                    let w_iu = p_iu_data[pos];
                    if w_iu == 0.0 {
                        continue;
                    }
                    let us = ip[u] as usize;
                    let ue = ip[u + 1] as usize;
                    for uidx in us..ue {
                        let w_uj = p_ui_data[uidx];
                        if w_uj == 0.0 {
                            continue;
                        }
                        let j = ix[uidx] as usize;
                        if j == i {
                            continue;
                        }
                        if !seen[j] {
                            seen[j] = true;
                            touched.push(j);
                        }
                        scores[j] += w_iu * w_uj;
                    }
                }

                let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(touched.len());
                for &j in touched.iter() {
                    let raw = scores[j];
                    scores[j] = 0.0;
                    seen[j] = false;
                    if raw > 0.0 && raw.is_finite() {
                        let powered = if alpha == 1.0 {
                            raw
                        } else if alpha == 0.0 {
                            1.0
                        } else {
                            raw.powf(alpha)
                        };
                        let val = powered * item_pop_inv[j];
                        if val > 0.0 && val.is_finite() {
                            candidates.push((j as i32, val as f32));
                        }
                    }
                }

                if candidates.is_empty() {
                    return (Vec::new(), Vec::new());
                }
                if candidates.len() > top_k {
                    candidates.select_nth_unstable_by(top_k - 1, cmp_score_desc);
                    candidates.truncate(top_k);
                }
                // Deterministic column ordering within each CSR row.
                candidates.sort_unstable_by_key(|&(idx, _)| idx);

                let mut row_idx = Vec::with_capacity(candidates.len());
                let mut row_val = Vec::with_capacity(candidates.len());
                if normalize {
                    let sum: f64 = candidates.iter().map(|&(_, v)| v as f64).sum();
                    if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0 / sum;
                        for (idx, v) in candidates {
                            row_idx.push(idx as usize);
                            row_val.push((v as f64 * inv) as f32);
                        }
                    }
                } else {
                    for (idx, v) in candidates {
                        row_idx.push(idx as usize);
                        row_val.push(v);
                    }
                }
                (row_idx, row_val)
            })
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<(Vec<usize>, Vec<f32>)> =
            (0..n_items).into_par_iter().map(compute_row).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<(Vec<usize>, Vec<f32>)> = (0..n_items).map(compute_row).collect();

        let mut indptr = Vec::with_capacity(n_items + 1);
        indptr.push(0usize);
        let mut total_nnz = 0usize;
        for (r_idx, _) in &rows {
            total_nnz += r_idx.len();
            indptr.push(total_nnz);
        }
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        for (r_idx, r_val) in rows {
            indices.extend(r_idx);
            data.extend(r_val);
        }

        Ok(Rp3BetaModel {
            indptr,
            indices,
            data,
            n_items,
        })
    }
}

/// Fitted RP3beta sparse item-item similarity model.
#[derive(Debug, Clone)]
pub struct Rp3BetaModel {
    /// CSR row pointer array of length `n_items + 1`.
    pub indptr: Vec<usize>,
    /// CSR column index array of length `nnz`.
    pub indices: Vec<usize>,
    /// CSR similarity weight array of length `nnz`.
    pub data: Vec<f32>,
    /// Number of items in the similarity matrix.
    pub n_items: usize,
}

impl Rp3BetaModel {
    /// Score all items for a user interaction vector `s = x * W` and return top-`n`.
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_indices.len() != user_data.len() {
            return Err(Error::InvalidShape(format!(
                "user_indices length {} != user_data length {}",
                user_indices.len(),
                user_data.len()
            )));
        }
        if n == 0 || self.n_items == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut scores = vec![0.0f32; self.n_items];
        for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
            if i_raw < 0 || (i_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {i_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let i = i_raw as usize;
            let s = self.indptr[i];
            let e = self.indptr[i + 1];
            for pos in s..e {
                let j = self.indices[pos];
                scores[j] += u_i * self.data[pos];
            }
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    /// Recommend top-`n` items for a batch of users from a CSR interaction matrix.
    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        let work = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
            let (idx, val) = interactions.row(uid)?;
            let excl = if exclude_seen { Some(idx) } else { None };
            self.recommend_items(idx, val, n, excl)
        };

        #[cfg(feature = "parallel")]
        let out: Result<Vec<_>> = user_ids.par_iter().map(work).collect();
        #[cfg(not(feature = "parallel"))]
        let out: Result<Vec<_>> = user_ids.iter().map(work).collect();
        out
    }

    /// Return the top-`n` most similar items to `item_id` (excluding `item_id` itself).
    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let s = self.indptr[item_id];
        let e = self.indptr[item_id + 1];
        let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(e - s);
        for pos in s..e {
            let j = self.indices[pos];
            let v = self.data[pos];
            if j != item_id && v.is_finite() {
                candidates.push((j as i32, v));
            }
        }
        if candidates.len() > n {
            candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
            candidates.truncate(n);
        }
        candidates.sort_unstable_by(cmp_score_desc);
        let ids = candidates.iter().map(|&(id, _)| id).collect();
        let vals = candidates.iter().map(|&(_, v)| v).collect();
        Ok((ids, vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;

    fn clustered_csr() -> CsrMatrix {
        // Cluster A: items 0, 1, 2, 3 (users 0, 1, 2, 3)
        // Cluster B: items 4, 5, 6, 7 (users 4, 5, 6, 7)
        let rows = [
            0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, // cluster A
            4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, // cluster B
        ];
        let cols = [
            0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3, // cluster A
            4, 5, 6, 4, 5, 7, 4, 6, 7, 5, 6, 7, // cluster B
        ];
        let vals = [1.0f32; 24];
        CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
    }

    #[test]
    fn rp3beta_recovers_clusters_and_excludes_seen() {
        let csr = clustered_csr();
        let model = Rp3Beta::new()
            .alpha(0.85)
            .beta(0.4)
            .top_k(10)
            .fit(&csr.as_view())
            .unwrap();

        // User 0 has seen {0, 1, 2}, should rank item 3 highest.
        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores[0] > 0.0);
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        // Diagonal must be zero.
        for i in 0..model.n_items {
            let s = model.indptr[i];
            let e = model.indptr[i + 1];
            assert!(!model.indices[s..e].contains(&i), "diagonal entry at {i}");
        }

        // similar_items for item 0 should return items from {1, 2, 3}.
        let (sim_ids, _) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        for &id in &sim_ids {
            assert!((1..=3).contains(&id), "unexpected neighbor {id}");
        }
    }

    #[test]
    fn rp3beta_normalize_and_batch_and_determinism() {
        let csr = clustered_csr();
        let builder = Rp3Beta::new()
            .alpha(0.75)
            .beta(0.25)
            .top_k(4)
            .normalize_similarity(true);
        let m1 = builder.fit(&csr.as_view()).unwrap();
        let m2 = builder.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.indptr, m2.indptr);
        assert_eq!(m1.indices, m2.indices);
        assert_eq!(m1.data, m2.data);

        for i in 0..m1.n_items {
            let s = m1.indptr[i];
            let e = m1.indptr[i + 1];
            let row_sum: f32 = m1.data[s..e].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "row {i} sum={row_sum}");
        }

        let batch = m1.recommend_batch(&csr.as_view(), &[0, 4], 2, true).unwrap();
        assert_eq!(batch[0].0[0], 3);
        assert_eq!(batch[1].0[0], 7);
    }

    #[test]
    fn rp3beta_validates_inputs() {
        let csr = clustered_csr();
        assert!(Rp3Beta::new().alpha(-0.1).fit(&csr.as_view()).is_err());
        assert!(Rp3Beta::new().beta(f32::NAN).fit(&csr.as_view()).is_err());
        let model = Rp3Beta::new().fit(&csr.as_view()).unwrap();
        assert!(model.similar_items(99, 5).is_err());
        assert!(model.recommend_items(&[0, 1], &[1.0], 5, None).is_err());
    }
}
