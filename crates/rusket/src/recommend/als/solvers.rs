use std::cell::RefCell;
use std::collections::VecDeque;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::cholesky::llt::solve::{solve_in_place_scratch, solve_in_place_with_conj};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Conj, MatMut, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

#[derive(Default)]
struct CgBufs {
    b: Vec<f32>,
    r: Vec<f32>,
    p: Vec<f32>,
    ap: Vec<f32>,
    w: Vec<f32>,
    x: Vec<f32>,
}

thread_local! {
    static CG_BUFS: RefCell<CgBufs> = RefCell::new(CgBufs::default());
    static CHOL_STACK: RefCell<MemBuffer> = RefCell::new(MemBuffer::new(StackReq::EMPTY));
    static CHOL_WORK: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[inline]
fn sym_gemv_4x(gram: &[f32], v: &[f32], dst: &mut [f32], k: usize) {
    let mut row = 0usize;
    while row + 4 <= k {
        let g0 = &gram[row * k..(row + 1) * k];
        let g1 = &gram[(row + 1) * k..(row + 2) * k];
        let g2 = &gram[(row + 2) * k..(row + 3) * k];
        let g3 = &gram[(row + 3) * k..(row + 4) * k];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut c = 0usize;
        while c + 4 <= k {
            let (v0, v1, v2, v3) = (v[c], v[c + 1], v[c + 2], v[c + 3]);
            s0 += g0[c] * v0 + g0[c + 1] * v1 + g0[c + 2] * v2 + g0[c + 3] * v3;
            s1 += g1[c] * v0 + g1[c + 1] * v1 + g1[c + 2] * v2 + g1[c + 3] * v3;
            s2 += g2[c] * v0 + g2[c + 1] * v1 + g2[c + 2] * v2 + g2[c + 3] * v3;
            s3 += g3[c] * v0 + g3[c + 1] * v1 + g3[c + 2] * v2 + g3[c + 3] * v3;
            c += 4;
        }
        while c < k {
            let vc = v[c];
            s0 += g0[c] * vc;
            s1 += g1[c] * vc;
            s2 += g2[c] * vc;
            s3 += g3[c] * vc;
            c += 1;
        }
        dst[row] = s0;
        dst[row + 1] = s1;
        dst[row + 2] = s2;
        dst[row + 3] = s3;
        row += 4;
    }
    while row < k {
        dst[row] = simd::dot(&gram[row * k..(row + 1) * k], v);
        row += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_side_cg(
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
    let eff_reg = lambda.max(1e-6);
    let mut gram_reg: Vec<f32> = gram.iter().map(|&v| v as f32).collect();
    for d in 0..k {
        gram_reg[d * k + d] += eff_reg;
    }

    let solve_row = |(u, xu): (usize, &mut [f32])| {
        let lo = indptr[u] as usize;
        let hi = indptr[u + 1] as usize;
        let nnz = hi - lo;
        if nnz == 0 {
            xu.fill(0.0);
            return;
        }
        CG_BUFS.with(|cell| {
            let mut bufs = cell.borrow_mut();
            bufs.b.clear();
            bufs.b.resize(k, 0.0);
            bufs.r.resize(k, 0.0);
            bufs.p.resize(k, 0.0);
            bufs.ap.resize(k, 0.0);
            bufs.x.resize(k, 0.0);
            bufs.w.resize(nnz, 0.0);

            for (pos, idx) in (lo..hi).enumerate() {
                let col = indices[idx] as usize;
                let w = alpha * data[idx];
                bufs.w[pos] = w;
                simd::axpy(1.0 + w, &other[col * k..(col + 1) * k], &mut bufs.b);
            }

            let matvec = |v: &[f32], dst: &mut [f32], w_slice: &[f32]| {
                sym_gemv_4x(&gram_reg, v, dst, k);
                for (pos, idx) in (lo..hi).enumerate() {
                    let w = w_slice[pos];
                    if w == 0.0 {
                        continue;
                    }
                    let col = indices[idx] as usize;
                    let yi = &other[col * k..(col + 1) * k];
                    let scale = w * simd::dot(yi, v);
                    if scale != 0.0 {
                        simd::axpy(scale, yi, dst);
                    }
                }
            };

            let CgBufs { b, r, p, ap, w, x } = &mut *bufs;
            x.copy_from_slice(xu);
            matvec(x, ap, w);
            for (((&bf, &apf), rf), pf) in b.iter().zip(ap.iter()).zip(r.iter_mut()).zip(p.iter_mut()) {
                let res = bf - apf;
                *rf = res;
                *pf = res;
            }
            let mut rs_old = simd::dot(r, r) as f64;
            let tol2 = 1e-10 * (simd::dot(b, b) as f64);
            if rs_old <= tol2 || !rs_old.is_finite() {
                return;
            }

            for _ in 0..cg_iters {
                matvec(p, ap, w);
                let pap = simd::dot(p, ap) as f64;
                if pap <= 0.0 || !pap.is_finite() {
                    break;
                }
                let step = (rs_old / pap) as f32;
                simd::axpy(step, p, x);
                simd::axpy(-step, ap, r);
                let rs_new = simd::dot(r, r) as f64;
                if rs_new <= tol2 || rs_new < 1e-24 || !rs_new.is_finite() {
                    break;
                }
                let beta = (rs_new / rs_old) as f32;
                for (pf, &rf) in p.iter_mut().zip(r.iter()) {
                    *pf = rf + beta * *pf;
                }
                rs_old = rs_new;
            }
            xu.copy_from_slice(x);
        });
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().for_each(solve_row);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().for_each(solve_row);
    Ok(())
}

fn solve_cholesky_system(a: &mut [f64], b: &mut [f64], k: usize) -> Result<()> {
    let req = cholesky_in_place_scratch::<f64>(k, Par::Seq, Default::default()).or(solve_in_place_scratch::<f64>(
        k,
        1,
        Par::Seq,
    ));
    let factored = CHOL_STACK.with(|cell| {
        let mut mem = cell.borrow_mut();
        if mem.len() < req.size_bytes() {
            *mem = MemBuffer::new(req);
        }
        let stack = MemStack::new(&mut mem);
        let mut a_mat = MatMut::from_row_major_slice_mut(a, k, k);
        let mut b_mat = MatMut::from_column_major_slice_mut(b, k, 1);
        cholesky_in_place(a_mat.as_mut(), Default::default(), Par::Seq, stack, Default::default())
            .map(|_| solve_in_place_with_conj(a_mat.as_ref(), Conj::No, b_mat.as_mut(), Par::Seq, stack))
            .is_ok()
    });
    if !factored {
        return Err(Error::NumericalFailure(
            "ALS Cholesky factorization failed: normal matrix is not positive definite".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_side_cholesky(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    other: &[f32],
    gram: &[f64],
    k: usize,
    lambda: f32,
    alpha: f32,
    out: &mut [f32],
) -> Result<()> {
    if k == 0 || out.is_empty() {
        return Ok(());
    }
    if gram.len() != k * k {
        return Err(Error::InvalidShape(format!(
            "Cholesky gramian length {} != k*k ({})",
            gram.len(),
            k * k
        )));
    }
    let eff_reg = lambda.max(1e-6) as f64;
    let alpha_f64 = alpha as f64;

    let solve_row = |(u, xu): (usize, &mut [f32])| -> Result<()> {
        let lo = indptr[u] as usize;
        let hi = indptr[u + 1] as usize;
        let nnz = hi - lo;
        if nnz == 0 {
            xu.fill(0.0);
            return Ok(());
        }

        CHOL_WORK.with(|cell| -> Result<()> {
            let mut guard = cell.borrow_mut();
            let (a_buf, b_buf, y_buf) = &mut *guard;
            a_buf.clear();
            a_buf.extend_from_slice(gram);
            for d in 0..k {
                a_buf[d * k + d] += eff_reg;
            }
            b_buf.clear();
            b_buf.resize(k, 0.0);
            y_buf.clear();
            y_buf.resize(nnz * k, 0.0);

            for (pos, idx) in (lo..hi).enumerate() {
                let col = indices[idx] as usize;
                let w = alpha_f64 * data[idx] as f64;
                let conf = 1.0 + w;
                let yi = &other[col * k..(col + 1) * k];
                for (bf, &yv) in b_buf.iter_mut().zip(yi) {
                    *bf += conf * yv as f64;
                }
                if w > 0.0 {
                    let sw = w.sqrt();
                    let dst = &mut y_buf[pos * k..(pos + 1) * k];
                    for (df, &yv) in dst.iter_mut().zip(yi) {
                        *df = sw * yv as f64;
                    }
                }
            }

            if b_buf.iter().all(|&v| v == 0.0) {
                xu.fill(0.0);
                return Ok(());
            }

            let y_mat = MatRef::from_row_major_slice(&y_buf[..nnz * k], nnz, k);
            let mut a_mat = MatMut::from_row_major_slice_mut(a_buf, k, k);
            tri_matmul(
                a_mat.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Add,
                y_mat.transpose(),
                BlockStructure::Rectangular,
                y_mat,
                BlockStructure::Rectangular,
                1.0f64,
                Par::Seq,
            );
            solve_cholesky_system(a_buf, b_buf, k)?;
            for (dst, &bf) in xu.iter_mut().zip(b_buf.iter()) {
                *dst = bf as f32;
            }
            Ok(())
        })
    };

    #[cfg(feature = "parallel")]
    out.par_chunks_mut(k).enumerate().try_for_each(solve_row)?;
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(k).enumerate().try_for_each(solve_row)?;
    Ok(())
}

pub(super) struct AndersonMixer {
    depth: usize,
    xs: VecDeque<Vec<f32>>,
    fs: VecDeque<Vec<f32>>,
}

impl AndersonMixer {
    pub(super) fn new(depth: usize) -> Self {
        Self {
            depth,
            xs: VecDeque::with_capacity(depth),
            fs: VecDeque::with_capacity(depth),
        }
    }

    pub(super) fn step(&mut self, x_prev: Vec<f32>, resid: Vec<f32>) -> Vec<f32> {
        let dim = x_prev.len();
        if self.xs.len() == self.depth {
            self.xs.pop_front();
            self.fs.pop_front();
        }
        self.xs.push_back(x_prev);
        self.fs.push_back(resid);

        let h = self.fs.len();
        if h == 1 {
            return self.xs[0].iter().zip(&self.fs[0]).map(|(&x, &f)| x + f).collect();
        }

        let n = h + 1;
        let mut sys = vec![0.0f64; n * n];
        for i in 0..h {
            for j in i..h {
                let d: f64 = self.fs[i]
                    .iter()
                    .zip(&self.fs[j])
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                sys[i * n + j] = d;
                sys[j * n + i] = d;
            }
            sys[i * n + h] = 1.0;
            sys[h * n + i] = 1.0;
        }
        let mut rhs = vec![0.0f64; n];
        rhs[h] = 1.0;

        if !solve_pivoted_linear(&mut sys, &mut rhs, n) {
            return self.xs[h - 1]
                .iter()
                .zip(&self.fs[h - 1])
                .map(|(&x, &f)| x + f)
                .collect();
        }

        let mut acc = vec![0.0f64; dim];
        for (i, &w) in rhs[..h].iter().enumerate() {
            let (xi, fi) = (&self.xs[i], &self.fs[i]);
            for (a, (&xd, &fd)) in acc.iter_mut().zip(xi.iter().zip(fi)) {
                *a += w * (xd as f64 + fd as f64);
            }
        }
        acc.into_iter().map(|v| v as f32).collect()
    }
}

fn solve_pivoted_linear(mat: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    for col in 0..n {
        let mut piv_row = col;
        let mut best = mat[col * n + col].abs();
        for r in (col + 1)..n {
            let v = mat[r * n + col].abs();
            if v > best {
                best = v;
                piv_row = r;
            }
        }
        if best < 1e-14 || !best.is_finite() {
            return false;
        }
        if piv_row != col {
            for j in 0..n {
                mat.swap(col * n + j, piv_row * n + j);
            }
            rhs.swap(col, piv_row);
        }
        let piv = mat[col * n + col];
        for r in (col + 1)..n {
            let scale = mat[r * n + col] / piv;
            for j in col..n {
                mat[r * n + j] -= scale * mat[col * n + j];
            }
            rhs[r] -= scale * rhs[col];
        }
    }
    for col in (0..n).rev() {
        let diag = mat[col * n + col];
        if diag.abs() < 1e-14 || !diag.is_finite() {
            return false;
        }
        rhs[col] /= diag;
        let x_c = rhs[col];
        for (r, rhs_r) in rhs.iter_mut().enumerate().take(col) {
            *rhs_r -= mat[r * n + col] * x_c;
        }
    }
    true
}
