use std::cell::RefCell;

use ahash::AHashMap;
use faer::Mat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{checked_csr_row, top_k_from_scores_masked};
use crate::math::simd;

#[derive(Debug, Clone)]
pub struct Gfcf {
    pub factors: usize,
    pub alpha: f32,
    pub n_iter: usize,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<GfcfModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(Error::InvalidParameter("alpha must be finite and in [0, 1]".into()));
        }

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

        let (ip, ix, dt) = (interactions.indptr(), interactions.indices(), interactions.data());
        let mut u_deg = vec![0.0f64; n_users];
        let mut i_deg = vec![0.0f64; n_items];
        for u in 0..n_users {
            for pos in ip[u] as usize..ip[u + 1] as usize {
                let v = dt[pos] as f64;
                if v > 0.0 {
                    u_deg[u] += v;
                    i_deg[ix[pos] as usize] += v;
                }
            }
        }
        let inv_sqrt = |d: f64| if d > 0.0 { (1.0 / d.sqrt()) as f32 } else { 0.0 };
        let user_norm: Vec<f32> = u_deg.into_iter().map(inv_sqrt).collect();
        let item_norm: Vec<f32> = i_deg.into_iter().map(inv_sqrt).collect();

        let mut a_vals = vec![0.0f32; dt.len()];
        for u in 0..n_users {
            let du = user_norm[u];
            for pos in ip[u] as usize..ip[u + 1] as usize {
                a_vals[pos] = dt[pos] * du * item_norm[ix[pos] as usize];
            }
        }
        let a_norm = CsrMatrix::new(ip.to_vec(), ix.to_vec(), a_vals, n_users, n_items)?;
        let a_norm_t = a_norm.as_view().transpose();

        let k = self.factors.min(n_users).min(n_items);
        let sketch_dim = (k + 10).min(n_users).min(n_items);
        let (v_k, n_factors) = if self.alpha < 1.0 && k > 0 {
            (
                randomized_right_svd(
                    &a_norm.as_view(),
                    &a_norm_t.as_view(),
                    k,
                    sketch_dim,
                    self.n_iter,
                    self.seed,
                )?,
                k,
            )
        } else {
            (Vec::new(), 0)
        };

        Ok(GfcfModel {
            user_norm,
            item_norm,
            v_k,
            a_norm,
            a_norm_t,
            n_users,
            n_items,
            n_factors,
            alpha: self.alpha,
        })
    }
}

fn csr_mat_mul(csr: &CsrView<'_>, mat: &Mat<f64>) -> Mat<f64> {
    let (n_rows, n_cols) = (csr.n_rows(), mat.ncols());
    let (ip, ix, dt) = (csr.indptr(), csr.indices(), csr.data());
    let mut out = Mat::<f64>::zeros(n_rows, n_cols);
    for c in 0..n_cols {
        let in_col = mat.col_as_slice(c);
        let out_col = out.col_as_slice_mut(c);
        for (r, slot) in out_col.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for pos in ip[r] as usize..ip[r + 1] as usize {
                sum += dt[pos] as f64 * in_col[ix[pos] as usize];
            }
            *slot = sum;
        }
    }
    out
}

fn randomized_right_svd(
    a_norm: &CsrView<'_>,
    a_norm_t: &CsrView<'_>,
    k: usize,
    l: usize,
    n_iter: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let n_items = a_norm.n_cols();
    let mut rng = XorShift64::new(seed);
    let mut omega = Mat::<f64>::zeros(n_items, l);
    for c in 0..l {
        for r in 0..n_items {
            let u1 = (1e-12 + rng.next_f64() * (1.0 - 1e-12)).min(1.0);
            let u2 = rng.next_f64() * std::f64::consts::TAU;
            omega[(r, c)] = (-2.0 * u1.ln()).sqrt() * u2.cos();
        }
    }

    let mut y = csr_mat_mul(a_norm, &omega);
    for _ in 0..n_iter {
        let qy = y.qr().compute_thin_Q();
        let qz = csr_mat_mul(a_norm_t, &qy).qr().compute_thin_Q();
        y = csr_mat_mul(a_norm, &qz);
    }

    let q = y.qr().compute_thin_Q();
    let bt = csr_mat_mul(a_norm_t, &q);
    let svd = bt
        .thin_svd()
        .map_err(|_| Error::NumericalFailure("GFCF thin SVD failed to converge".into()))?;
    let u = svd.U();

    let mut v_k = vec![0.0f32; n_items * k];
    for r in 0..n_items {
        let dst = &mut v_k[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] = u[(r, c)] as f32;
        }
    }
    Ok(v_k)
}

#[derive(Debug, Clone)]
pub struct GfcfModel {
    pub user_norm: Vec<f32>,
    pub item_norm: Vec<f32>,
    pub v_k: Vec<f32>,
    pub a_norm: CsrMatrix,
    pub a_norm_t: CsrMatrix,
    pub n_users: usize,
    pub n_items: usize,
    pub n_factors: usize,
    pub alpha: f32,
}

impl GfcfModel {
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        gfcf_recommend_from_slices(
            &self.user_norm,
            &self.item_norm,
            &self.v_k,
            self.a_norm.indptr(),
            self.a_norm.indices(),
            self.a_norm.data(),
            self.a_norm_t.indptr(),
            self.a_norm_t.indices(),
            self.a_norm_t.data(),
            self.alpha,
            self.n_users,
            self.n_items,
            self.n_factors,
            user_indices,
            user_data,
            n,
            exclude_sorted,
            None,
        )
    }

    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        gfcf_recommend_batch_from_slices(
            &self.user_norm,
            &self.item_norm,
            &self.v_k,
            self.a_norm.indptr(),
            self.a_norm.indices(),
            self.a_norm.data(),
            self.a_norm_t.indptr(),
            self.a_norm_t.indices(),
            self.a_norm_t.data(),
            self.alpha,
            self.n_users,
            self.n_items,
            self.n_factors,
            interactions.indptr(),
            interactions.indices(),
            interactions.data(),
            user_ids,
            n,
            exclude_seen,
            None,
        )
    }

    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        gfcf_similar_items_from_slices(
            &self.user_norm,
            &self.item_norm,
            &self.v_k,
            self.a_norm.indptr(),
            self.a_norm.indices(),
            self.a_norm.data(),
            self.a_norm_t.indptr(),
            self.a_norm_t.indices(),
            self.a_norm_t.data(),
            self.alpha,
            self.n_users,
            self.n_items,
            self.n_factors,
            item_id,
            n,
            None,
        )
    }
}

struct TwoHopScratch {
    acc: Vec<f32>,
    seen: Vec<bool>,
    touched: Vec<usize>,
}

impl TwoHopScratch {
    const fn new() -> Self {
        Self {
            acc: Vec::new(),
            seen: Vec::new(),
            touched: Vec::new(),
        }
    }

    fn reset_touched(&mut self) {
        for u in self.touched.drain(..) {
            self.acc[u] = 0.0;
            self.seen[u] = false;
        }
    }
}

struct ScratchCleanup<'a>(&'a mut TwoHopScratch);

impl Drop for ScratchCleanup<'_> {
    fn drop(&mut self) {
        self.0.reset_touched();
    }
}

thread_local! {
    static TWO_HOP_BUF: RefCell<TwoHopScratch> = const { RefCell::new(TwoHopScratch::new()) };
}

#[allow(clippy::too_many_arguments)]
fn propagate_two_hop(
    a_ip: &[i64],
    a_ix: &[i32],
    a_dt: &[f32],
    at_ip: &[i64],
    at_ix: &[i32],
    at_dt: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    x_norm: &[(usize, f32)],
    mut emit: impl FnMut(i32, f32),
) -> Result<()> {
    TWO_HOP_BUF.with(|cell| -> Result<()> {
        let mut borrow = cell.borrow_mut();
        let guard = ScratchCleanup(&mut borrow);
        let s = &mut *guard.0;
        if s.acc.len() < n_users {
            s.acc.resize(n_users, 0.0);
            s.seen.resize(n_users, false);
        }
        s.touched.clear();

        for &(item, val) in x_norm {
            let (users, weights) = checked_csr_row(at_ip, at_ix, at_dt, item, n_users)?;
            for (&u_raw, &w) in users.iter().zip(weights) {
                let u = u_raw as usize;
                if !s.seen[u] {
                    s.seen[u] = true;
                    s.touched.push(u);
                }
                s.acc[u] += val * w;
            }
        }
        for u in s.touched.drain(..) {
            let hu = s.acc[u] * alpha;
            s.acc[u] = 0.0;
            s.seen[u] = false;
            let (items, weights) = checked_csr_row(a_ip, a_ix, a_dt, u, n_items)?;
            for (&j_raw, &w) in items.iter().zip(weights) {
                emit(j_raw, hu * w);
            }
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn check_gfcf_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_ip: &[i64],
    a_ix: &[i32],
    a_dt: &[f32],
    at_ip: &[i64],
    at_ix: &[i32],
    at_dt: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    active_mask: Option<&[bool]>,
) -> Result<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidParameter("alpha must be finite and in [0, 1]".into()));
    }
    if user_norm.len() != n_users {
        return Err(Error::InvalidShape(format!(
            "user_norm length {} != n_users ({n_users})",
            user_norm.len()
        )));
    }
    if item_norm.len() != n_items {
        return Err(Error::InvalidShape(format!(
            "item_norm length {} != n_items ({n_items})",
            item_norm.len()
        )));
    }
    if 1.0 - alpha > 0.0 && n_factors > 0 {
        let expected_vk = n_items
            .checked_mul(n_factors)
            .ok_or_else(|| Error::CapacityExceeded("v_k size overflow".into()))?;
        if v_k.len() != expected_vk {
            return Err(Error::InvalidShape(format!(
                "v_k length {} != {n_items} * {n_factors}",
                v_k.len()
            )));
        }
    }
    let exp_u = n_users
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_users + 1 overflow".into()))?;
    if a_ip.len() != exp_u {
        return Err(Error::InvalidShape(format!(
            "a_norm_indptr length {} != n_users + 1 ({exp_u})",
            a_ip.len()
        )));
    }
    if a_ix.len() != a_dt.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "a_norm_indices length ({}) != a_norm_data length ({})",
            a_ix.len(),
            a_dt.len()
        )));
    }
    let exp_i = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if at_ip.len() != exp_i {
        return Err(Error::InvalidShape(format!(
            "a_norm_t_indptr length {} != n_items + 1 ({exp_i})",
            at_ip.len()
        )));
    }
    if at_ix.len() != at_dt.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "a_norm_t_indices length ({}) != a_norm_t_data length ({})",
            at_ix.len(),
            at_dt.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask length {} != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

fn build_normalized_query(
    user_indices: &[i32],
    user_data: &[f32],
    item_norm: &[f32],
    n_items: usize,
) -> Result<Vec<(usize, f32)>> {
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    let mut out = Vec::with_capacity(user_indices.len());
    for (&raw, &val) in user_indices.iter().zip(user_data) {
        if raw < 0 || (raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {raw} out of bounds for n_items={n_items}"
            )));
        }
        let idx = raw as usize;
        out.push((idx, val * item_norm[idx]));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let x_norm = build_normalized_query(user_indices, user_data, item_norm, n_items)?;
    let mut scores = vec![0.0f32; n_items];

    if alpha > 0.0 {
        propagate_two_hop(
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            &x_norm,
            |j, delta| scores[j as usize] += delta,
        )?;
    }

    let beta = 1.0 - alpha;
    if beta > 0.0 && n_factors > 0 {
        let mut z = vec![0.0f32; n_factors];
        for &(i, val) in &x_norm {
            simd::axpy(val, &v_k[i * n_factors..(i + 1) * n_factors], &mut z);
        }
        for (j, slot) in scores.iter_mut().enumerate() {
            *slot += beta * simd::dot(&v_k[j * n_factors..(j + 1) * n_factors], &z);
        }
    }

    for (j, slot) in scores.iter_mut().enumerate() {
        let inv = item_norm[j];
        *slot = if inv > 0.0 { *slot / inv } else { 0.0 };
    }
    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_batch_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    fit_indptr: &[i64],
    fit_indices: &[i32],
    fit_data: &[f32],
    user_ids: &[usize],
    n: usize,
    exclude_seen: bool,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if fit_indices.len() != fit_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "fit_indices length ({}) != fit_data length ({})",
            fit_indices.len(),
            fit_data.len()
        )));
    }
    let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        let (idx, val) = checked_csr_row(fit_indptr, fit_indices, fit_data, uid, n_items)?;
        let excl = exclude_seen.then_some(idx);
        gfcf_recommend_from_slices(
            user_norm,
            item_norm,
            v_k,
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            n_factors,
            idx,
            val,
            n,
            excl,
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    return user_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return user_ids.iter().map(run).collect();
}

#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let seed_item = [item_id as i32];
    gfcf_recommend_from_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        &seed_item,
        &[1.0],
        n,
        Some(&seed_item),
        active_mask,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items_batch_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    let run = |&id: &usize| {
        gfcf_similar_items_from_slices(
            user_norm,
            item_norm,
            v_k,
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            n_factors,
            id,
            n,
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    return item_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return item_ids.iter().map(run).collect();
}

#[allow(clippy::too_many_arguments)]
pub fn gfcf_score_candidates_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    check_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        None,
    )?;
    let x_norm = build_normalized_query(user_indices, user_data, item_norm, n_items)?;
    let mut cand_map: AHashMap<i32, f32> = AHashMap::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        cand_map.entry(cid).or_insert(0.0);
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }

    if alpha > 0.0 {
        propagate_two_hop(
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            &x_norm,
            |j, delta| {
                if let Some(slot) = cand_map.get_mut(&j) {
                    *slot += delta;
                }
            },
        )?;
    }

    let beta = 1.0 - alpha;
    let z = (beta > 0.0 && n_factors > 0).then(|| {
        let mut buf = vec![0.0f32; n_factors];
        for &(i, val) in &x_norm {
            simd::axpy(val, &v_k[i * n_factors..(i + 1) * n_factors], &mut buf);
        }
        buf
    });

    let out = candidate_ids
        .iter()
        .map(|&cid| {
            let j = cid as usize;
            let inv = item_norm[j];
            if inv <= 0.0 {
                return 0.0;
            }
            let mut s = cand_map[&cid];
            if let Some(ref z_vec) = z {
                s += beta * simd::dot(&v_k[j * n_factors..(j + 1) * n_factors], z_vec);
            }
            s / inv
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
#[path = "gfcf_tests.rs"]
mod tests;
