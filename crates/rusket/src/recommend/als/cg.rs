//! Conjugate Gradient (CG) solver for implicit ALS subproblems.

use std::cell::RefCell;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

type CgScratch = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

thread_local! {
    /// Per-thread scratch buffers `(b, r, p, ap, w_vec, x_cur)`.
    static CG_SCRATCH: RefCell<CgScratch> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Solve one side of the ALS objective using warm-started Conjugate Gradient
/// with SIMD `f32` vector kernels and `f64` scalar step ratios.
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
    let eff_lambda = lambda.max(1e-6);
    let mut gram_f32: Vec<f32> = gram.iter().map(|&v| v as f32).collect();
    for a in 0..k {
        gram_f32[a * k + a] += eff_lambda;
    }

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
                let w = alpha * data[idx];
                let c = 1.0 + w;
                let yi = &other[i * k..(i + 1) * k];
                simd::axpy(c, yi, b);
                w_vec[local] = w;
            }

            let apply_a = |v: &[f32], dst: &mut [f32]| {
                gram_matvec_f32(&gram_f32, v, dst, k);
                for (local, idx) in (start..end).enumerate() {
                    let w = w_vec[local];
                    if w == 0.0 {
                        continue;
                    }
                    let i = indices[idx] as usize;
                    let yi = &other[i * k..(i + 1) * k];
                    let t = w * simd::dot(yi, v);
                    if t != 0.0 {
                        simd::axpy(t, yi, dst);
                    }
                }
            };

            // Warm start from previous iterate `xu`.
            x_cur.copy_from_slice(xu);
            apply_a(x_cur, ap);
            for f in 0..k {
                let res = b[f] - ap[f];
                r[f] = res;
                p[f] = res;
            }
            let mut rsold = simd::dot(r, r) as f64;
            let b_norm2 = simd::dot(b, b) as f64;

            let rtol2 = 1e-10 * b_norm2;
            if rsold <= rtol2 || !rsold.is_finite() {
                return;
            }

            for _ in 0..cg_iters {
                apply_a(p, ap);
                let pap = simd::dot(p, ap) as f64;
                if pap <= 0.0 || !pap.is_finite() {
                    break;
                }
                let ak = (rsold / pap) as f32;

                simd::axpy(ak, p, x_cur);
                simd::axpy(-ak, ap, r);
                let rsnew = simd::dot(r, r) as f64;
                if rsnew <= rtol2 || rsnew < 1e-24 || !rsnew.is_finite() {
                    break;
                }
                let beta = (rsnew / rsold) as f32;
                for f in 0..k {
                    p[f] = r[f] + beta * p[f];
                }
                rsold = rsnew;
            }

            // Copy back converged vector.
            xu.copy_from_slice(x_cur);
        });
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().for_each(solve_row);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().for_each(solve_row);

    Ok(())
}

/// 4-row-tiled GEMV `dst = gram * v` in `f32` so `v` stays hot in registers across 4 rows.
#[inline]
fn gram_matvec_f32(gram: &[f32], v: &[f32], dst: &mut [f32], k: usize) {
    let mut a = 0usize;
    while a + 4 <= k {
        let r0 = &gram[a * k..(a + 1) * k];
        let r1 = &gram[(a + 1) * k..(a + 2) * k];
        let r2 = &gram[(a + 2) * k..(a + 3) * k];
        let r3 = &gram[(a + 3) * k..(a + 4) * k];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut f = 0usize;
        while f + 4 <= k {
            let v0 = v[f];
            let v1 = v[f + 1];
            let v2 = v[f + 2];
            let v3 = v[f + 3];
            s0 += r0[f] * v0 + r0[f + 1] * v1 + r0[f + 2] * v2 + r0[f + 3] * v3;
            s1 += r1[f] * v0 + r1[f + 1] * v1 + r1[f + 2] * v2 + r1[f + 3] * v3;
            s2 += r2[f] * v0 + r2[f + 1] * v1 + r2[f + 2] * v2 + r2[f + 3] * v3;
            s3 += r3[f] * v0 + r3[f + 1] * v1 + r3[f + 2] * v2 + r3[f + 3] * v3;
            f += 4;
        }
        while f < k {
            let vf = v[f];
            s0 += r0[f] * vf;
            s1 += r1[f] * vf;
            s2 += r2[f] * vf;
            s3 += r3[f] * vf;
            f += 1;
        }
        dst[a] = s0;
        dst[a + 1] = s1;
        dst[a + 2] = s2;
        dst[a + 3] = s3;
        a += 4;
    }
    while a < k {
        dst[a] = simd::dot(&gram[a * k..(a + 1) * k], v);
        a += 1;
    }
}
