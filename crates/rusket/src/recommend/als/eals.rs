//! Element-wise ALS (eALS) cyclic coordinate descent solver.
//!
//! Uses a consistent popularity-weighted objective on both user and item sides:
//!
//! ```text
//! L = sum_{u,i} c0_i * (0 - x_u^T y_i)^2
//!   + sum_{(u,i) in R} [ (c0_i + alpha * r_ui) * (1 - x_u^T y_i)^2 - c0_i * (x_u^T y_i)^2 ]
//!   + lambda * (||X||_F^2 + ||Y||_F^2)
//! ```
//!
//! Because observed confidence is `c0_i + alpha * r_ui`, the excess weight on
//! observed pairs is `w_ui = alpha * r_ui >= 0`, eliminating the negative
//! curvature `(c0_i - 1.0)` bug present in the legacy implementation.

use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

type EalsScratch = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

thread_local! {
    /// Per-thread scratch buffers `(r_hat, s_u, yi_cols, w_vec, c0_vec)`.
    static EALS_SCRATCH: RefCell<EalsScratch> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Solve one side of the eALS objective via cyclic coordinate descent.
///
/// - `is_item_side == false` (user side): `gram` must be the weighted item
///   Gramian `sum_i c0_i y_i y_i^T`; each observed entry `(u, i)` uses `c0_i`.
/// - `is_item_side == true` (item side): `gram` must be the unweighted user
///   Gramian `X^T X`; for item `i`, the effective Gramian is scaled by `c0_i`,
///   matching the exact same global objective.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_one_side_eals(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    other: &[f32],
    gram: &[f64],
    out: &mut [f32],
    k: usize,
    lambda: f32,
    alpha: f32,
    eals_iters: usize,
    item_pop_weights: Option<&[f32]>,
    is_item_side: bool,
) -> Result<()> {
    if k == 0 || out.is_empty() {
        return Ok(());
    }
    if gram.len() != k * k {
        return Err(Error::InvalidShape(format!(
            "eALS gramian length {} != k*k ({})",
            gram.len(),
            k * k
        )));
    }
    let eff_lambda = (lambda.max(1e-6)) as f64;
    let alpha_f64 = alpha as f64;

    let solve_row = |(entity, xu): (usize, &mut [f32])| {
        let start = indptr[entity] as usize;
        let end = indptr[entity + 1] as usize;
        let nnz = end - start;

        if nnz == 0 {
            xu.fill(0.0);
            return;
        }

        // On the item side, item `entity` has scalar unobserved weight `c0_entity`.
        let item_c0_scale = if is_item_side {
            item_pop_weights
                .and_then(|w| w.get(entity).copied())
                .unwrap_or(1.0)
                .max(0.0) as f64
        } else {
            1.0
        };

        EALS_SCRATCH.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let (ref mut r_hat, ref mut s_u, ref mut yi_cols, ref mut w_vec, ref mut c0_vec) =
                *borrow;

            r_hat.clear();
            r_hat.resize(nnz, 0.0);
            s_u.clear();
            s_u.resize(k, 0.0);
            yi_cols.clear();
            yi_cols.resize(k * nnz, 0.0);
            w_vec.clear();
            w_vec.resize(nnz, 0.0);
            c0_vec.clear();
            c0_vec.resize(nnz, 0.0);

            for (local, idx) in (start..end).enumerate() {
                let other_idx = indices[idx] as usize;
                let yi = &other[other_idx * k..(other_idx + 1) * k];
                let w = (alpha_f64 * data[idx] as f64).max(0.0);
                w_vec[local] = w;
                c0_vec[local] = if is_item_side {
                    item_c0_scale
                } else {
                    item_pop_weights
                        .and_then(|pw| pw.get(other_idx).copied())
                        .unwrap_or(1.0)
                        .max(0.0) as f64
                };

                for f in 0..k {
                    yi_cols[f * nnz + local] = yi[f] as f64;
                }
                r_hat[local] = simd::dot(xu, yi) as f64;
            }

            let mut x_cur = vec![0.0f64; k];
            for f in 0..k {
                x_cur[f] = xu[f] as f64;
            }

            for _pass in 0..eals_iters {
                // s_u = (item_c0_scale * Gram) * x_cur
                for f in 0..k {
                    let row = &gram[f * k..(f + 1) * k];
                    let mut sum = 0.0f64;
                    for g in 0..k {
                        sum += row[g] * x_cur[g];
                    }
                    s_u[f] = item_c0_scale * sum;
                }

                for f in 0..k {
                    let g_ff = item_c0_scale * gram[f * k + f];
                    let xu_f = x_cur[f];
                    let mut numer = -(s_u[f] - xu_f * g_ff);
                    let mut denom = eff_lambda + g_ff;

                    let yi_f = &yi_cols[f * nnz..(f + 1) * nnz];
                    for local in 0..nnz {
                        let w = w_vec[local];
                        let y_if = yi_f[local];
                        let c0_i = c0_vec[local];
                        let r_hat_val = r_hat[local];
                        let wy_if = w * y_if;
                        let wy2 = wy_if * y_if;

                        numer += c0_i * y_if + wy_if * (1.0 - r_hat_val) + xu_f * wy2;
                        denom += wy2;
                    }

                    if denom <= 0.0 || !denom.is_finite() {
                        continue;
                    }
                    let new_u_f = numer / denom;
                    let diff = new_u_f - xu_f;

                    if diff.abs() > 1e-12 && new_u_f.is_finite() {
                        for local in 0..nnz {
                            r_hat[local] += diff * yi_f[local];
                        }
                        let gram_row = &gram[f * k..(f + 1) * k];
                        let scaled_diff = diff * item_c0_scale;
                        for g in 0..k {
                            s_u[g] += scaled_diff * gram_row[g];
                        }
                        x_cur[f] = new_u_f;
                    }
                }
            }

            for f in 0..k {
                xu[f] = x_cur[f] as f32;
            }
        });
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().for_each(solve_row);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().for_each(solve_row);

    Ok(())
}
