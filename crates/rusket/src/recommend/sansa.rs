use std::cmp::Ordering;

use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, top_k_from_scores, top_k_from_scores_masked};

#[derive(Debug, Clone)]
pub struct Sansa {
    pub l2: f32,
    pub density: f32,
    pub target_nnz_per_row: usize,
    pub refinement_steps: usize,
}

impl Default for Sansa {
    fn default() -> Self {
        Self {
            l2: 100.0,
            density: 0.01,
            target_nnz_per_row: 64,
            refinement_steps: 2,
        }
    }
}

impl Sansa {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn l2(mut self, l2: f32) -> Self {
        self.l2 = l2;
        self
    }

    pub fn density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    pub fn target_nnz_per_row(mut self, target_nnz_per_row: usize) -> Self {
        self.target_nnz_per_row = target_nnz_per_row;
        self
    }

    pub fn refinement_steps(mut self, refinement_steps: usize) -> Self {
        self.refinement_steps = refinement_steps;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<SansaModel> {
        if !self.l2.is_finite() || self.l2 <= 0.0 {
            return Err(Error::InvalidParameter("l2 must be finite and > 0".into()));
        }
        if !self.density.is_finite() || self.density <= 0.0 || self.density > 1.0 {
            return Err(Error::InvalidParameter("density must be finite and in (0, 1]".into()));
        }
        if self.target_nnz_per_row == 0 {
            return Err(Error::InvalidParameter("target_nnz_per_row must be > 0".into()));
        }

        let n_items = interactions.n_cols();
        if n_items == 0 {
            let empty = CsrMatrix::new(vec![0i64], Vec::new(), Vec::new(), 0, 0)?;
            return Ok(SansaModel {
                w1: empty.clone(),
                w2: empty,
                diag_inv: Vec::new(),
                n_items: 0,
            });
        }

        let density_limit = ((self.density as f64) * (n_items as f64)).ceil() as usize;
        let row_cap = self.target_nnz_per_row.min(density_limit.max(1)).max(1);
        let lam = self.l2 as f64;

        let gram_lower = assemble_lower_gram(interactions, lam);
        let (l_off, l_diag) = sparse_ichol_lower(&gram_lower, n_items, row_cap, lam);
        let w2 = refine_lower_inverse(&l_off, &l_diag, n_items, row_cap, self.refinement_steps)?;

        let mut p_diag = vec![0.0f64; n_items];
        for (&col, &val) in w2.indices().iter().zip(w2.data()) {
            p_diag[col as usize] += (val as f64) * (val as f64);
        }
        let diag_inv: Vec<f32> = p_diag
            .into_iter()
            .map(|d| {
                if d > 1e-24 && d.is_finite() {
                    (1.0 / d) as f32
                } else {
                    0.0
                }
            })
            .collect();

        let w1 = w2.as_view().transpose();
        Ok(SansaModel {
            w1,
            w2,
            diag_inv,
            n_items,
        })
    }
}

#[inline]
fn cmp_mag_desc(a: &(usize, f64), b: &(usize, f64)) -> Ordering {
    b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0))
}

fn truncate_off_diag(entries: &mut Vec<(usize, f64)>, off_cap: usize) {
    if entries.len() > off_cap {
        if off_cap == 0 {
            entries.clear();
        } else {
            entries.select_nth_unstable_by(off_cap - 1, cmp_mag_desc);
            entries.truncate(off_cap);
        }
    }
}

fn assemble_lower_gram(interactions: &CsrView<'_>, lam: f64) -> Vec<Vec<(usize, f64)>> {
    let n_items = interactions.n_cols();
    if interactions.n_rows() == 0 {
        return (0..n_items).map(|i| vec![(i, lam)]).collect();
    }
    let xt = interactions.transpose();
    let xtv = xt.as_view();

    let build_row = |i: usize| -> Vec<(usize, f64)> {
        let mut acc: AHashMap<usize, f64> = AHashMap::new();
        acc.insert(i, lam);
        let lo = xtv.indptr()[i] as usize;
        let hi = xtv.indptr()[i + 1] as usize;
        for (&u_raw, &vi) in xtv.indices()[lo..hi].iter().zip(&xtv.data()[lo..hi]) {
            let u = u_raw as usize;
            let vi_f = vi as f64;
            let u_lo = interactions.indptr()[u] as usize;
            let u_hi = interactions.indptr()[u + 1] as usize;
            for (&j_raw, &vj) in interactions.indices()[u_lo..u_hi]
                .iter()
                .zip(&interactions.data()[u_lo..u_hi])
            {
                let j = j_raw as usize;
                if j <= i {
                    *acc.entry(j).or_insert(0.0) += vi_f * (vj as f64);
                }
            }
        }
        let mut row: Vec<(usize, f64)> = acc.into_iter().collect();
        row.sort_unstable_by_key(|&(c, _)| c);
        row
    };

    #[cfg(feature = "parallel")]
    return (0..n_items).into_par_iter().map(build_row).collect();
    #[cfg(not(feature = "parallel"))]
    return (0..n_items).map(build_row).collect();
}

// Left-looking sparse incomplete Cholesky G ≈ L * L^T; returns strictly lower rows and positive diagonals.
fn sparse_ichol_lower(
    gram_lower: &[Vec<(usize, f64)>],
    n_items: usize,
    row_cap: usize,
    lam: f64,
) -> (Vec<Vec<(usize, f64)>>, Vec<f64>) {
    let mut l_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_items];
    let mut l_diag = vec![1.0f64; n_items];
    let mut acc = vec![0.0f64; n_items];
    let mut stamp = vec![0u32; n_items];
    let mut touched: Vec<usize> = Vec::new();
    let off_cap = row_cap.saturating_sub(1);
    let fallback_diag = lam.max(1e-6).sqrt();

    let mut epoch = 0u32;
    for i in 0..n_items {
        if epoch == u32::MAX {
            stamp.fill(0);
            epoch = 1;
        } else {
            epoch += 1;
        }
        let tag = epoch;
        touched.clear();
        let mut g_ii = lam;
        for &(j, v) in &gram_lower[i] {
            if j == i {
                g_ii = v;
            } else if j < i {
                if stamp[j] != tag {
                    stamp[j] = tag;
                    touched.push(j);
                }
                acc[j] = v;
            }
        }
        touched.sort_unstable();

        let mut row_entries: Vec<(usize, f64)> = Vec::with_capacity(touched.len());
        for &j in &touched {
            let mut sum = acc[j];
            for &(k, l_jk) in &l_rows[j] {
                if stamp[k] == tag {
                    sum -= l_jk * acc[k];
                }
            }
            let l_ij = sum / l_diag[j];
            acc[j] = l_ij;
            if l_ij != 0.0 && l_ij.is_finite() {
                row_entries.push((j, l_ij));
            }
        }

        truncate_off_diag(&mut row_entries, off_cap);
        row_entries.sort_unstable_by_key(|&(c, _)| c);

        let diag_sq: f64 = row_entries.iter().map(|&(_, v)| v * v).sum();
        let rem = g_ii - diag_sq;
        l_diag[i] = if rem > 1e-12 && rem.is_finite() {
            rem.sqrt()
        } else {
            fallback_diag
        };
        l_rows[i] = row_entries;
    }

    (l_rows, l_diag)
}

// Sparse Neumann refinement: M_{t+1} = M_t + D^{-1} * (I - L * M_t) with per-row sparsity cap.
fn refine_lower_inverse(
    l_rows: &[Vec<(usize, f64)>],
    l_diag: &[f64],
    n_items: usize,
    row_cap: usize,
    steps: usize,
) -> Result<CsrMatrix> {
    let d_inv: Vec<f64> = l_diag.iter().map(|&d| 1.0 / d).collect();
    let mut m_rows: Vec<Vec<(usize, f64)>> = (0..n_items).map(|i| vec![(i, d_inv[i])]).collect();
    let off_cap = row_cap.saturating_sub(1);

    for _ in 0..steps {
        let next_rows: Vec<Vec<(usize, f64)>> = {
            let refine_row = |i: usize| -> Vec<(usize, f64)> {
                let mut res: AHashMap<usize, f64> = AHashMap::new();
                res.insert(i, 1.0);
                let l_ii = l_diag[i];
                for &(j, m_ij) in &m_rows[i] {
                    *res.entry(j).or_insert(0.0) -= l_ii * m_ij;
                }
                for &(k, l_ik) in &l_rows[i] {
                    for &(j, m_kj) in &m_rows[k] {
                        *res.entry(j).or_insert(0.0) -= l_ik * m_kj;
                    }
                }
                let scale = d_inv[i];
                res.retain(|&j, _| j <= i);
                for v in res.values_mut() {
                    *v *= scale;
                }
                for &(j, m_ij) in &m_rows[i] {
                    if j <= i {
                        *res.entry(j).or_insert(0.0) += m_ij;
                    }
                }

                let diag_val = *res.get(&i).unwrap_or(&scale);
                let mut off: Vec<(usize, f64)> = res
                    .into_iter()
                    .filter(|&(j, v)| j < i && v != 0.0 && v.is_finite())
                    .collect();
                truncate_off_diag(&mut off, off_cap);
                off.push((i, diag_val));
                off.sort_unstable_by_key(|&(c, _)| c);
                off
            };

            #[cfg(feature = "parallel")]
            {
                (0..n_items).into_par_iter().map(refine_row).collect()
            }
            #[cfg(not(feature = "parallel"))]
            {
                (0..n_items).map(refine_row).collect()
            }
        };
        m_rows = next_rows;
    }

    let total_nnz: usize = m_rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(n_items + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    indptr.push(0i64);
    for row in m_rows {
        for (c, v) in row {
            indices.push(c as i32);
            data.push(v as f32);
        }
        indptr.push(indices.len() as i64);
    }
    CsrMatrix::new(indptr, indices, data, n_items, n_items)
}

#[derive(Debug, Clone)]
pub struct SansaModel {
    pub w1: CsrMatrix,
    pub w2: CsrMatrix,
    pub diag_inv: Vec<f32>,
    pub n_items: usize,
}

impl SansaModel {
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_indices.len() != user_data.len() {
            return Err(Error::InvalidShape(format!(
                "user_indices len {} != user_data len {}",
                user_indices.len(),
                user_data.len()
            )));
        }
        if n == 0 || self.n_items == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let w1v = self.w1.as_view();
        let w2v = self.w2.as_view();
        let mut hidden = vec![0.0f32; self.n_items];
        for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
            if it_raw < 0 || (it_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {it_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let (cols, vals) = w1v.row(it_raw as usize)?;
            for (&c, &v) in cols.iter().zip(vals) {
                hidden[c as usize] += u_val * v;
            }
        }

        let mut scores = vec![0.0f32; self.n_items];
        for (k, &hk) in hidden.iter().enumerate() {
            if hk == 0.0 {
                continue;
            }
            let (cols, vals) = w2v.row(k)?;
            for (&c, &v) in cols.iter().zip(vals) {
                scores[c as usize] += hk * v;
            }
        }

        for (slot, &d_inv) in scores.iter_mut().zip(&self.diag_inv) {
            *slot = -*slot * d_inv;
        }
        for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
            scores[it_raw as usize] += u_val;
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
            let (ix, dt) = interactions.row(uid)?;
            self.recommend_items(ix, dt, n, exclude_seen.then_some(ix))
        };
        #[cfg(feature = "parallel")]
        return user_ids.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return user_ids.iter().map(run).collect();
    }

    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let excl = [item_id as i32];
        self.recommend_items(&excl, &[1.0], n, Some(&excl))
    }
}

#[allow(clippy::too_many_arguments)]
fn check_sansa_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    active_mask: Option<&[bool]>,
) -> Result<()> {
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if w1_indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "w1_indptr len {} != n_items + 1 ({expected})",
            w1_indptr.len()
        )));
    }
    if w1_indices.len() != w1_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "w1_indices len ({}) != w1_data len ({})",
            w1_indices.len(),
            w1_data.len()
        )));
    }
    if w2_indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "w2_indptr len {} != n_items + 1 ({expected})",
            w2_indptr.len()
        )));
    }
    if w2_indices.len() != w2_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "w2_indices len ({}) != w2_data len ({})",
            w2_indices.len(),
            w2_data.len()
        )));
    }
    if diag_inv.len() != n_items {
        return Err(Error::InvalidShape(format!(
            "diag_inv len {} != n_items ({n_items})",
            diag_inv.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask len {} != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

// Compute s = x - ((x * w1) * w2) * diag_inv in two sparse stages.
#[allow(clippy::too_many_arguments)]
fn two_stage_scores(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
) -> Result<Vec<f32>> {
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len {} != user_data len {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    let mut hidden = vec![0.0f32; n_items];
    for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
        if it_raw < 0 || (it_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {it_raw} out of bounds for n_items={n_items}"
            )));
        }
        let (cols, vals) = checked_csr_row(w1_indptr, w1_indices, w1_data, it_raw as usize, n_items)?;
        for (&c, &v) in cols.iter().zip(vals) {
            hidden[c as usize] += u_val * v;
        }
    }

    let mut scores = vec![0.0f32; n_items];
    for (k, &hk) in hidden.iter().enumerate() {
        if hk == 0.0 {
            continue;
        }
        let (cols, vals) = checked_csr_row(w2_indptr, w2_indices, w2_data, k, n_items)?;
        for (&c, &v) in cols.iter().zip(vals) {
            scores[c as usize] += hk * v;
        }
    }

    for (slot, &d_inv) in scores.iter_mut().zip(diag_inv) {
        *slot = -*slot * d_inv;
    }
    for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
        scores[it_raw as usize] += u_val;
    }
    Ok(scores)
}

#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_from_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_sansa_slices(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        active_mask,
    )?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len {} != user_data len {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let scores = two_stage_scores(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        user_indices,
        user_data,
    )?;
    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_batch_from_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    fit_indptr: &[i64],
    fit_indices: &[i32],
    fit_data: &[f32],
    user_ids: &[usize],
    n: usize,
    exclude_seen: bool,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_sansa_slices(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        active_mask,
    )?;
    if fit_indices.len() != fit_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "fit_indices len ({}) != fit_data len ({})",
            fit_indices.len(),
            fit_data.len()
        )));
    }
    let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        let (ix, dt) = checked_csr_row(fit_indptr, fit_indices, fit_data, uid, n_items)?;
        sansa_recommend_from_slices(
            w1_indptr,
            w1_indices,
            w1_data,
            w2_indptr,
            w2_indices,
            w2_data,
            diag_inv,
            n_items,
            ix,
            dt,
            n,
            exclude_seen.then_some(ix),
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    return user_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return user_ids.iter().map(run).collect();
}

#[allow(clippy::too_many_arguments)]
pub fn sansa_similar_items_from_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_sansa_slices(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        active_mask,
    )?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    let excl = [item_id as i32];
    sansa_recommend_from_slices(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        &excl,
        &[1.0],
        n,
        Some(&excl),
        active_mask,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sansa_similar_items_batch_from_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_sansa_slices(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        active_mask,
    )?;
    let run = |&item_id: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        sansa_similar_items_from_slices(
            w1_indptr,
            w1_indices,
            w1_data,
            w2_indptr,
            w2_indices,
            w2_data,
            diag_inv,
            n_items,
            item_id,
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
pub fn sansa_score_candidates_from_slices(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    check_sansa_slices(
        w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, n_items, None,
    )?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len {} != user_data len {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    for &it_raw in user_indices {
        if it_raw < 0 || (it_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {it_raw} out of bounds for n_items={n_items}"
            )));
        }
    }
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }
    let scores = two_stage_scores(
        w1_indptr,
        w1_indices,
        w1_data,
        w2_indptr,
        w2_indices,
        w2_data,
        diag_inv,
        n_items,
        user_indices,
        user_data,
    )?;
    Ok(candidate_ids.iter().map(|&cid| scores[cid as usize]).collect())
}

#[cfg(test)]
#[path = "sansa_tests.rs"]
mod tests;
