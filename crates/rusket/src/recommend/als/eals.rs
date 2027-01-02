use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

#[derive(Default)]
struct EalsBufs {
    r_hat: Vec<f64>,
    s_u: Vec<f64>,
    y_cols: Vec<f64>,
    w: Vec<f64>,
    c0: Vec<f64>,
    x_cur: Vec<f64>,
}

thread_local! {
    static EALS_WORK: RefCell<EalsBufs> = RefCell::new(EalsBufs::default());
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_side_eals(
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
    let eff_reg = lambda.max(1e-6) as f64;
    let alpha_f64 = alpha as f64;

    let solve_row = |(entity, xu): (usize, &mut [f32])| {
        let lo = indptr[entity] as usize;
        let hi = indptr[entity + 1] as usize;
        let nnz = hi - lo;
        if nnz == 0 {
            xu.fill(0.0);
            return;
        }
        // Item side scales the unweighted user Gramian by c0_entity so both sides share one objective.
        let gram_scale = if is_item_side {
            item_pop_weights
                .and_then(|w| w.get(entity).copied())
                .unwrap_or(1.0)
                .max(0.0) as f64
        } else {
            1.0
        };

        EALS_WORK.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.r_hat.resize(nnz, 0.0);
            buf.s_u.resize(k, 0.0);
            buf.y_cols.resize(k * nnz, 0.0);
            buf.w.resize(nnz, 0.0);
            buf.c0.resize(nnz, 0.0);
            buf.x_cur.resize(k, 0.0);

            for (xc, &xv) in buf.x_cur.iter_mut().zip(xu.iter()) {
                *xc = xv as f64;
            }
            for (pos, idx) in (lo..hi).enumerate() {
                let col = indices[idx] as usize;
                let yi = &other[col * k..(col + 1) * k];
                buf.w[pos] = (alpha_f64 * data[idx] as f64).max(0.0);
                buf.c0[pos] = if is_item_side {
                    gram_scale
                } else {
                    item_pop_weights
                        .and_then(|pw| pw.get(col).copied())
                        .unwrap_or(1.0)
                        .max(0.0) as f64
                };
                for (f, &yv) in yi.iter().enumerate() {
                    buf.y_cols[f * nnz + pos] = yv as f64;
                }
                buf.r_hat[pos] = simd::dot(xu, yi) as f64;
            }

            let EalsBufs {
                r_hat,
                s_u,
                y_cols,
                w,
                c0,
                x_cur,
            } = &mut *buf;

            for _ in 0..eals_iters {
                for (f, su_f) in s_u.iter_mut().enumerate() {
                    let g_row = &gram[f * k..(f + 1) * k];
                    let dot: f64 = g_row.iter().zip(x_cur.iter()).map(|(&gv, &xv)| gv * xv).sum();
                    *su_f = gram_scale * dot;
                }
                for f in 0..k {
                    let g_ff = gram_scale * gram[f * k + f];
                    let x_f = x_cur[f];
                    let mut num = -(s_u[f] - x_f * g_ff);
                    let mut den = eff_reg + g_ff;
                    let y_f = &y_cols[f * nnz..(f + 1) * nnz];
                    for pos in 0..nnz {
                        let yv = y_f[pos];
                        let wy = w[pos] * yv;
                        let wy2 = wy * yv;
                        num += c0[pos] * yv + wy * (1.0 - r_hat[pos]) + x_f * wy2;
                        den += wy2;
                    }
                    if den <= 0.0 || !den.is_finite() {
                        continue;
                    }
                    let next_f = num / den;
                    let delta = next_f - x_f;
                    if delta.abs() > 1e-12 && next_f.is_finite() {
                        for (rh, &yv) in r_hat.iter_mut().zip(y_f) {
                            *rh += delta * yv;
                        }
                        let g_row = &gram[f * k..(f + 1) * k];
                        let sd = delta * gram_scale;
                        for (sg, &gv) in s_u.iter_mut().zip(g_row) {
                            *sg += sd * gv;
                        }
                        x_cur[f] = next_f;
                    }
                }
            }
            for (dst, &xv) in xu.iter_mut().zip(x_cur.iter()) {
                *dst = xv as f32;
            }
        });
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().for_each(solve_row);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().for_each(solve_row);
    Ok(())
}
