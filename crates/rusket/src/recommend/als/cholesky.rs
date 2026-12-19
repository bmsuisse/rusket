//! Direct Cholesky (LLT) solver for implicit ALS subproblems.

use std::cell::RefCell;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::cholesky::llt::solve::{solve_in_place_scratch, solve_in_place_with_conj};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::{Accum, Conj, MatMut, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};

thread_local! {
    /// Per-thread scratch memory for `faer` in-place Cholesky factorization & solve.
    static CHOL_MEM: RefCell<MemBuffer> =
        RefCell::new(MemBuffer::new(faer::dyn_stack::StackReq::EMPTY));
    /// Per-thread buffers `(a_buf, b_buf, yi_buf)`.
    static CHOL_BUFS: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Factor `A = L L^T` in place and solve `A x = b` in place.
///
/// Returns [`Error::NumericalFailure`] if `A` is not positive definite.
pub(crate) fn cholesky_solve_inplace(a: &mut [f64], b: &mut [f64], k: usize) -> Result<()> {
    let par = Par::Seq;
    let req = cholesky_in_place_scratch::<f64>(k, par, Default::default())
        .or(solve_in_place_scratch::<f64>(k, 1, par));

    let ok = CHOL_MEM.with(|cell| {
        let mut mem = cell.borrow_mut();
        if mem.len() < req.size_bytes() {
            *mem = MemBuffer::new(req);
        }
        let stack = MemStack::new(&mut mem);

        let mut a_mat = MatMut::from_row_major_slice_mut(a, k, k);
        let mut b_mat = MatMut::from_column_major_slice_mut(b, k, 1);

        cholesky_in_place(a_mat.as_mut(), Default::default(), par, stack, Default::default())
            .map(|_| {
                solve_in_place_with_conj(a_mat.as_ref(), Conj::No, b_mat.as_mut(), par, stack);
            })
            .is_ok()
    });

    if !ok {
        return Err(Error::NumericalFailure(
            "ALS Cholesky factorization failed: normal matrix is not positive definite".into(),
        ));
    }
    Ok(())
}

/// Solve one side of the ALS objective using exact `f64` Cholesky factorization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_one_side_cholesky(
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
    let eff_lambda = (lambda.max(1e-6)) as f64;
    let alpha_f64 = alpha as f64;

    let solve_row = |(u, xu): (usize, &mut [f32])| -> Result<()> {
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        let nnz_u = end - start;

        if nnz_u == 0 {
            xu.fill(0.0);
            return Ok(());
        }

        let (mut a_buf, mut b_buf, mut yi_buf) = CHOL_BUFS.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let (ref mut a, ref mut b, ref mut yi) = *borrow;
            (std::mem::take(a), std::mem::take(b), std::mem::take(yi))
        });

        a_buf.clear();
        a_buf.extend_from_slice(gram);
        for j in 0..k {
            a_buf[j * k + j] += eff_lambda;
        }
        b_buf.clear();
        b_buf.resize(k, 0.0);
        yi_buf.clear();
        yi_buf.resize(nnz_u * k, 0.0);

        for (local, idx) in (start..end).enumerate() {
            let i = indices[idx] as usize;
            let w = alpha_f64 * data[idx] as f64;
            let ci = 1.0 + w;
            let yi = &other[i * k..(i + 1) * k];

            for f in 0..k {
                b_buf[f] += ci * yi[f] as f64;
            }
            if w > 0.0 {
                let sw = w.sqrt();
                let dst = &mut yi_buf[local * k..(local + 1) * k];
                for f in 0..k {
                    dst[f] = sw * yi[f] as f64;
                }
            }
        }

        let res = if b_buf.iter().all(|&v| v == 0.0) {
            xu.fill(0.0);
            Ok(())
        } else {
            let w_mat = MatRef::from_row_major_slice(&yi_buf[..nnz_u * k], nnz_u, k);
            let mut a_mat = MatMut::from_row_major_slice_mut(&mut a_buf, k, k);
            triangular_matmul(
                a_mat.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Add,
                w_mat.transpose(),
                BlockStructure::Rectangular,
                w_mat,
                BlockStructure::Rectangular,
                1.0f64,
                Par::Seq,
            );

            match cholesky_solve_inplace(&mut a_buf, &mut b_buf, k) {
                Ok(()) => {
                    for f in 0..k {
                        xu[f] = b_buf[f] as f32;
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };

        CHOL_BUFS.with(|cell| {
            *cell.borrow_mut() = (a_buf, b_buf, yi_buf);
        });
        res
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(k).enumerate().try_for_each(solve_row)?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        out.chunks_mut(k).enumerate().try_for_each(solve_row)?;
    }
    Ok(())
}
