//! Conjugate Gradient (CG) solver for implicit ALS subproblems.

use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

type CgScratch = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

thread_local! {
    /// Per-thread scratch buffers `(b, r, p, ap, w_vec, x_cur)`.
    static CG_SCRATCH: RefCell<CgScratch> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Solve one side of the ALS objective using warm-started Conjugate Gradient
/// with `f64` Gramian and inner-product accumulation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_one_side_cg(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    other: &[f32],
    gram: &[f64],
    k: usize,
    lambda: f32,
    alpha: f32,
    cg_iters: usize,
    out: &mut [f32],
) -> Result<()> {
    if k == 0 || out.is_empty() {
        return Ok(());
    }
    if gram.len() != k * k {
        return Err(Error::InvalidShape(format!(
            "CG gramian length {} != k*k ({})",
            gram.len(),
            k * k
        )));
    }
    let eff_lambda = (lambda.max(1e-6)) as f64;
    let alpha_f64 = alpha as f64;

    let solve_row = |(u, xu): (usize, &mut [f32])| {
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        let nnz_u = end - start;

        if nnz_u == 0 {
            xu.fill(0.0);
            return;
        }

        CG_SCRATCH.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let (ref mut b, ref mut r, ref mut p, ref mut ap, ref mut w_vec, ref mut x_cur) = *borrow;
            b.clear();
            b.resize(k, 0.0);
            r.clear();
            r.resize(k, 0.0);
            p.clear();
            p.resize(k, 0.0);
            ap.clear();
            ap.resize(k, 0.0);
            w_vec.clear();
            w_vec.resize(nnz_u, 0.0);
            x_cur.clear();
            x_cur.resize(k, 0.0);

            for (local, idx) in (start..end).enumerate() {
                let i = indices[idx] as usize;
                let w = alpha_f64 * data[idx] as f64;
                let c = 1.0 + w;
                let yi = &other[i * k..(i + 1) * k];
                for f in 0..k {
                    b[f] += c * yi[f] as f64;
                }
                w_vec[local] = w;
            }

            let apply_a = |v: &[f64], dst: &mut [f64]| {
                for a in 0..k {
                    let row = &gram[a * k..(a + 1) * k];
                    let mut sum = 0.0f64;
                    for f in 0..k {
                        sum += row[f] * v[f];
                    }
                    dst[a] = sum + eff_lambda * v[a];
                }
                for (local, idx) in (start..end).enumerate() {
                    let w = w_vec[local];
                    if w == 0.0 {
                        continue;
                    }
                    let i = indices[idx] as usize;
                    let yi = &other[i * k..(i + 1) * k];
                    let mut dot = 0.0f64;
                    for f in 0..k {
                        dot += yi[f] as f64 * v[f];
                    }
                    let t = w * dot;
                    if t != 0.0 {
                        for f in 0..k {
                            dst[f] += t * yi[f] as f64;
                        }
                    }
                }
            };

            // Warm start in f64 from previous iterate `xu`.
            for f in 0..k {
                x_cur[f] = xu[f] as f64;
            }
            apply_a(x_cur, ap);
            let mut rsold = 0.0f64;
            let mut b_norm2 = 0.0f64;
            for f in 0..k {
                let res = b[f] - ap[f];
                r[f] = res;
                p[f] = res;
                rsold += res * res;
                b_norm2 += b[f] * b[f];
            }

            let rtol2 = 1e-12 * b_norm2;
            if rsold <= rtol2 || !rsold.is_finite() {
                return;
            }

            for _ in 0..cg_iters {
                apply_a(p, ap);
                let mut pap = 0.0f64;
                for f in 0..k {
                    pap += p[f] * ap[f];
                }
                if pap <= 0.0 || !pap.is_finite() {
                    break;
                }
                let ak = rsold / pap;

                let mut rsnew = 0.0f64;
                for f in 0..k {
                    x_cur[f] += ak * p[f];
                    r[f] -= ak * ap[f];
                    rsnew += r[f] * r[f];
                }
                if rsnew <= rtol2 || rsnew < 1e-24 || !rsnew.is_finite() {
                    break;
                }
                let beta = rsnew / rsold;
                for f in 0..k {
                    p[f] = r[f] + beta * p[f];
                }
                rsold = rsnew;
            }

            // Copy back converged vector to f32.
            for f in 0..k {
                xu[f] = x_cur[f] as f32;
            }
        });
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().for_each(solve_row);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().for_each(solve_row);

    // Prevent unused import warning when only f64 paths are compiled.
    let _ = simd::dot;

    Ok(())
}
