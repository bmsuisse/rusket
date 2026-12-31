use faer::Mat;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;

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
pub(super) fn randomized_right_singular_vectors(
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
