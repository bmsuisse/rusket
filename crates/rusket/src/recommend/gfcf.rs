//! GF-CF (Graph Signal Processing / Linear Graph Convolution Collaborative Filtering).
//!
//! Implements Shen et al. (CIKM 2021), *How Powerful is Graph Convolution for
//! Recommendation?*, combining an exact sparse 2-hop linear graph filter with an
//! ideal low-pass spectral filter computed via QR-stabilized randomized SVD on the
//! degree-normalized bipartite adjacency `A_norm = D_U^{-1/2} R D_I^{-1/2}`:
//!
//! ```text
//! F = alpha * (A_norm^T A_norm) + (1 - alpha) * (V_k V_k^T)
//! ```
//!
//! Never allocates a dense `n_users x n_items` or `n_items x n_items` matrix.

use faer::Mat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{cmp_score_desc, top_k_from_scores};
use crate::math::simd;

/// Builder for fitting a [`GfcfModel`].
#[derive(Debug, Clone)]
pub struct Gfcf {
    /// Number of right singular vectors `k` for the ideal low-pass filter `V_k V_k^T`.
    pub factors: usize,
    /// Mixing weight `alpha` in `[0, 1]` between 2-hop linear filter and low-pass filter.
    pub alpha: f32,
    /// Number of QR-stabilized power iterations for randomized SVD.
    pub n_iter: usize,
    /// Deterministic PRNG seed for the initial Gaussian sketch.
    pub seed: u64,
}

impl Default for Gfcf {
    fn default() -> Self {
        Self {
            factors: 64,
            alpha: 0.5,
            n_iter: 2,
            seed: 42,
        }
    }
}

impl Gfcf {
    /// Create a new [`Gfcf`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the spectral rank `factors`.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the linear vs. low-pass mixing weight `alpha` in `[0, 1]`.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the number of power iterations `n_iter` for randomized SVD.
    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha > 1.0 {
            return Err(Error::InvalidParameter("alpha must be finite and in [0, 1]".into()));
        }
        Ok(())
    }

    /// Fit a [`GfcfModel`] on `interactions` using sparse degree normalization
    /// and `faer` QR-stabilized randomized SVD.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<GfcfModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();

        if n_users == 0 || n_items == 0 {
            let empty_a = CsrMatrix::new(vec![0i64; n_users + 1], Vec::new(), Vec::new(), n_users, n_items)?;
            let empty_at = CsrMatrix::new(vec![0i64; n_items + 1], Vec::new(), Vec::new(), n_items, n_users)?;
            return Ok(GfcfModel {
                user_norm: vec![0.0f32; n_users],
                item_norm: vec![0.0f32; n_items],
                v_k: Vec::new(),
                a_norm: empty_a,
                a_norm_t: empty_at,
                n_users,
                n_items,
                n_factors: 0,
                alpha: self.alpha,
            });
        }

        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        // Compute degree normalizers D_U^{-1/2} and D_I^{-1/2}.
        let mut user_deg = vec![0.0f64; n_users];
        let mut item_deg = vec![0.0f64; n_items];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            for pos in s..e {
                let v = dt[pos] as f64;
                if v > 0.0 {
                    user_deg[u] += v;
                    item_deg[ix[pos] as usize] += v;
                }
            }
        }
        let user_norm: Vec<f32> = user_deg
            .iter()
            .map(|&d| if d > 0.0 { (1.0 / d.sqrt()) as f32 } else { 0.0 })
            .collect();
        let item_norm: Vec<f32> = item_deg
            .iter()
            .map(|&d| if d > 0.0 { (1.0 / d.sqrt()) as f32 } else { 0.0 })
            .collect();

        // Build sparse A_norm = D_U^{-1/2} R D_I^{-1/2}.
        let mut a_data = vec![0.0f32; dt.len()];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            let du = user_norm[u];
            for pos in s..e {
                let j = ix[pos] as usize;
                a_data[pos] = dt[pos] * du * item_norm[j];
            }
        }
        let a_norm = CsrMatrix::new(ip.to_vec(), ix.to_vec(), a_data, n_users, n_items)?;
        let a_norm_t = a_norm.as_view().transpose();

        // Randomized SVD on A_norm to extract top-k right singular vectors V_k.
        let k = self.factors.min(n_users).min(n_items);
        let oversample = 10usize;
        let l = (k + oversample).min(n_users).min(n_items);

        let v_k = if self.alpha < 1.0 && k > 0 {
            randomized_right_singular_vectors(&a_norm.as_view(), &a_norm_t.as_view(), k, l, self.n_iter, self.seed)?
        } else {
            vec![0.0f32; n_items * k]
        };

        Ok(GfcfModel {
            user_norm,
            item_norm,
            v_k,
            a_norm,
            a_norm_t,
            n_users,
            n_items,
            n_factors: if self.alpha < 1.0 { k } else { 0 },
            alpha: self.alpha,
        })
    }
}

/// Sparse CSR times dense column-major matrix: `out = csr * mat`.
fn spmm(csr: &CsrView<'_>, mat: &Mat<f64>) -> Mat<f64> {
    let n_rows = csr.n_rows();
    let n_cols = mat.ncols();
    let mut out = Mat::<f64>::zeros(n_rows, n_cols);
    let ip = csr.indptr();
    let ix = csr.indices();
    let dt = csr.data();

    for j in 0..n_cols {
        let out_col = out.col_as_slice_mut(j);
        let mat_col = mat.col_as_slice(j);
        for (r, out_cell) in out_col.iter_mut().enumerate() {
            let s = ip[r] as usize;
            let e = ip[r + 1] as usize;
            let mut acc = 0.0f64;
            for pos in s..e {
                acc += (dt[pos] as f64) * mat_col[ix[pos] as usize];
            }
            *out_cell = acc;
        }
    }
    out
}

/// Compute top-`k` right singular vectors `V_k` (row-major `n_items x k`) of `a_norm`
/// using QR-stabilized randomized SVD without allocating a dense `n_users x n_items` matrix.
fn randomized_right_singular_vectors(
    a_norm: &CsrView<'_>,
    a_norm_t: &CsrView<'_>,
    k: usize,
    l: usize,
    n_iter: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let n_items = a_norm.n_cols();

    // Generate Gaussian sketch Omega (n_items x l) deterministically via Box-Muller.
    let mut rng = XorShift64::new(seed);
    let mut omega = Mat::<f64>::zeros(n_items, l);
    for j in 0..l {
        for i in 0..n_items {
            let u1 = (1e-12 + rng.next_f64() * (1.0 - 1e-12)).min(1.0);
            let u2 = rng.next_f64() * std::f64::consts::TAU;
            omega[(i, j)] = (-2.0 * u1.ln()).sqrt() * u2.cos();
        }
    }

    // Y = A_norm * Omega  (n_users x l)
    let mut y = spmm(a_norm, &omega);

    // QR-stabilized power iterations.
    for _ in 0..n_iter {
        let q_y = y.qr().compute_thin_Q();
        let z = spmm(a_norm_t, &q_y);
        let q_z = z.qr().compute_thin_Q();
        y = spmm(a_norm, &q_z);
    }

    // Orthonormal basis Q (n_users x l).
    let q = y.qr().compute_thin_Q();

    // B^T = A_norm^T * Q  (n_items x l); left singular vectors of B^T are right singular vectors of A.
    let bt = spmm(a_norm_t, &q);
    let svd = bt
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("GFCF thin SVD failed to converge".into()))?;
    let u_bt = svd.U();

    // Extract first k columns into row-major Vec<f32> of shape (n_items, k).
    let mut v_k = vec![0.0f32; n_items * k];
    for i in 0..n_items {
        let row = &mut v_k[i * k..(i + 1) * k];
        for c in 0..k {
            row[c] = u_bt[(i, c)] as f32;
        }
    }
    Ok(v_k)
}

/// Fitted GF-CF graph filter model.
#[derive(Debug, Clone)]
pub struct GfcfModel {
    /// User degree normalization weights `D_U^{-1/2}` (length `n_users`).
    pub user_norm: Vec<f32>,
    /// Item degree normalization weights `D_I^{-1/2}` (length `n_items`).
    pub item_norm: Vec<f32>,
    /// Row-major right singular vectors `V_k` of shape `(n_items, n_factors)`.
    pub v_k: Vec<f32>,
    /// Degree-normalized adjacency `A_norm = D_U^{-1/2} R D_I^{-1/2}` (users x items).
    pub a_norm: CsrMatrix,
    /// Transposed normalized adjacency `A_norm^T` (items x users).
    pub a_norm_t: CsrMatrix,
    /// Number of users in the training matrix.
    pub n_users: usize,
    /// Number of items in the training matrix.
    pub n_items: usize,
    /// Number of retained singular vectors `k` (`0` when `alpha == 1.0`).
    pub n_factors: usize,
    /// Mixing weight `alpha` between sparse 2-hop filter and low-pass filter.
    pub alpha: f32,
}

impl GfcfModel {
    /// Score all items for a user interaction vector using the GFCF filter:
    /// `D_I^{-1/2} (alpha * A_norm^T A_norm + (1 - alpha) * V_k V_k^T) D_I^{1/2}`.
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

        // Validate indices and prepare degree-normalized user vector x_tilde = x * D_I^{-1/2}.
        let mut x_tilde: Vec<(usize, f32)> = Vec::with_capacity(user_indices.len());
        for (&i_raw, &v) in user_indices.iter().zip(user_data.iter()) {
            if i_raw < 0 || (i_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {i_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let i = i_raw as usize;
            x_tilde.push((i, v * self.item_norm[i]));
        }

        let mut scores = vec![0.0f32; self.n_items];

        // 1. Exact 2-hop sparse linear graph filter: alpha * (x_tilde * A_norm^T * A_norm).
        if self.alpha > 0.0 {
            let a_v = self.a_norm.as_view();
            let at_v = self.a_norm_t.as_view();
            thread_local! {
                static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<bool>, Vec<usize>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            let alpha = self.alpha;
            SCRATCH.with(|cell| -> Result<()> {
                struct ScratchGuard<'a>(&'a mut (Vec<f32>, Vec<bool>, Vec<usize>));
                impl Drop for ScratchGuard<'_> {
                    fn drop(&mut self) {
                        let (h, seen_u, touched_u) = &mut *self.0;
                        for u in touched_u.drain(..) {
                            h[u] = 0.0;
                            seen_u[u] = false;
                        }
                    }
                }

                let mut buf = cell.borrow_mut();
                let guard = ScratchGuard(&mut buf);
                let (h, seen_u, touched_u) = &mut *guard.0;
                if h.len() < self.n_users {
                    h.resize(self.n_users, 0.0);
                    seen_u.resize(self.n_users, false);
                }
                touched_u.clear();

                for &(i, val) in &x_tilde {
                    let (users, weights) = at_v.row(i)?;
                    for (&u_raw, &w) in users.iter().zip(weights.iter()) {
                        let u = u_raw as usize;
                        if u >= self.n_users {
                            return Err(Error::InvalidIndex(format!(
                                "user index {u} out of bounds for n_users={}",
                                self.n_users
                            )));
                        }
                        if !seen_u[u] {
                            seen_u[u] = true;
                            touched_u.push(u);
                        }
                        h[u] += val * w;
                    }
                }

                for u in touched_u.drain(..) {
                    let hu = h[u] * alpha;
                    h[u] = 0.0;
                    seen_u[u] = false;
                    let (items, weights) = a_v.row(u)?;
                    for (&j_raw, &w) in items.iter().zip(weights.iter()) {
                        let j = j_raw as usize;
                        if j >= self.n_items {
                            return Err(Error::InvalidIndex(format!(
                                "item index {j} out of bounds for n_items={}",
                                self.n_items
                            )));
                        }
                        scores[j] += hu * w;
                    }
                }
                Ok(())
            })?;
        }

        // 2. Ideal low-pass filter: (1 - alpha) * (x_tilde * V_k * V_k^T).
        let beta = 1.0 - self.alpha;
        if beta > 0.0 && self.n_factors > 0 {
            let k = self.n_factors;
            let mut z = vec![0.0f32; k];
            for &(i, val) in &x_tilde {
                let row = &self.v_k[i * k..(i + 1) * k];
                simd::axpy(val, row, &mut z);
            }
            for (j, s) in scores.iter_mut().enumerate() {
                let row = &self.v_k[j * k..(j + 1) * k];
                *s += beta * simd::dot(row, &z);
            }
        }

        // Multiply by D_I^{1/2} = 1 / item_norm[j] for active items.
        for (j, s) in scores.iter_mut().enumerate() {
            let inv = self.item_norm[j];
            if inv > 0.0 {
                *s /= inv;
            } else {
                *s = 0.0;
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

    /// Return the top-`n` most similar items to `item_id` under the GFCF filter
    /// (excluding `item_id`).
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
        let excl = [item_id as i32];
        let (ids, vals) = self.recommend_items(&excl, &[1.0], n, Some(&excl))?;
        let mut pairs: Vec<(i32, f32)> = ids.into_iter().zip(vals).collect();
        pairs.sort_unstable_by(cmp_score_desc);
        let out_ids = pairs.iter().map(|&(id, _)| id).collect();
        let out_vals = pairs.iter().map(|&(_, v)| v).collect();
        Ok((out_ids, out_vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clustered_csr() -> CsrMatrix {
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
    fn gfcf_recovers_clusters_and_excludes_seen() {
        let csr = clustered_csr();
        let model = Gfcf::new()
            .factors(2)
            .alpha(0.5)
            .n_iter(2)
            .seed(42)
            .fit(&csr.as_view())
            .unwrap();

        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores[0] > 0.0);
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        let (sim_ids, _) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        assert!(sim_ids.iter().all(|&id| (1..=3).contains(&id)));
    }

    #[test]
    fn gfcf_is_deterministic_and_validates_inputs() {
        let csr = clustered_csr();
        let b = Gfcf::new().factors(4).alpha(0.3).n_iter(2).seed(99);
        let m1 = b.fit(&csr.as_view()).unwrap();
        let m2 = b.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.v_k, m2.v_k);

        assert!(Gfcf::new().factors(0).fit(&csr.as_view()).is_err());
        assert!(Gfcf::new().alpha(-0.1).fit(&csr.as_view()).is_err());
        assert!(Gfcf::new().alpha(1.1).fit(&csr.as_view()).is_err());
        assert!(m1.similar_items(99, 2).is_err());
        assert!(m1.recommend_items(&[0, 1], &[1.0], 2, None).is_err());
    }
}
