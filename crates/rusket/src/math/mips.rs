//! Asymmetric MIPS-to-Cosine transforms and row L2 normalization for vector databases.
//!
//! Converts dot-product collaborative filtering factors (optionally with item biases)
//! into cosine-equivalent vectors for databases such as Meilisearch that index cosine
//! similarity:
//!
//! ```text
//! z_i   = [v_i, b_i]   (if item_biases present)  or  v_i
//! z'_i  = [z_i / M, sqrt(1 - ||z_i||^2 / M^2)]
//! q_u   = [u, 1]       (if has_bias)             or  u
//! q'_u  = [q_u / ||q_u||, 0]
//! cos(q'_u, z'_i) = (u . v_i + b_i) / (M * ||q_u||)
//! ```
//!
//! Never run item-to-item `/similar` on MIPS-augmented vectors — low-norm tail items
//! share a residual coordinate near `1.0` and collapse together. Use [`l2_normalize_rows`]
//! on a separate embedder (e.g., `cf_cos`) for item-to-item similarity.

use crate::error::{Error, Result};

fn check_matrix_len(len: usize, rows: usize, dim: usize, name: &str) -> Result<()> {
    let expected = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::CapacityExceeded(format!("{name} shape ({rows}, {dim}) overflows usize")))?;
    if len != expected {
        return Err(Error::InvalidShape(format!(
            "expected {name} length {expected} ({rows} x {dim}), got {len}"
        )));
    }
    Ok(())
}

/// Transform row-major item factor vectors `(n_items, dim)` into MIPS-to-Cosine space.
///
/// Returns `(augmented_items, m_norm, out_dim)` where `out_dim = dim + (if item_biases.is_some() { 2 } else { 1 })`.
///
/// If `max_norm` is `Some(m)`, `m` is validated against every item norm (rejecting overflow
/// beyond `1e-6` tolerance) so incremental exports preserve a single catalog-wide scale `M`.
/// If `max_norm` is `None`, `M = max_i ||z_i|| * headroom` (or `1.0` for an all-zero catalog).
pub fn mips_to_cosine_items(
    item_factors: &[f32],
    n_items: usize,
    dim: usize,
    item_biases: Option<&[f32]>,
    max_norm: Option<f32>,
    headroom: f32,
) -> Result<(Vec<f32>, f32, usize)> {
    check_matrix_len(item_factors.len(), n_items, dim, "item_factors")?;
    if !headroom.is_finite() || headroom < 1.0 {
        return Err(Error::InvalidParameter("headroom must be finite and >= 1.0".into()));
    }
    if let Some(ib) = item_biases {
        if ib.len() != n_items {
            return Err(Error::InvalidShape(format!(
                "item_biases length ({}) must equal n_items ({n_items})",
                ib.len()
            )));
        }
        if ib.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter(
                "item_biases must contain only finite values".into(),
            ));
        }
    }
    if item_factors.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "item_factors must contain only finite values".into(),
        ));
    }

    let has_bias = item_biases.is_some();
    let out_dim = dim + if has_bias { 2 } else { 1 };
    if n_items == 0 {
        let m = max_norm.unwrap_or(1.0);
        if !m.is_finite() || m <= 0.0 {
            return Err(Error::InvalidParameter("max_norm must be finite and > 0".into()));
        }
        return Ok((Vec::new(), m, out_dim));
    }

    let mut norms_sq = Vec::with_capacity(n_items);
    let mut observed_max = 0.0f64;
    for i in 0..n_items {
        let row = &item_factors[i * dim..(i + 1) * dim];
        let mut nsq = 0.0f64;
        for &v in row {
            let vf = v as f64;
            nsq += vf * vf;
        }
        if let Some(ib) = item_biases {
            let bf = ib[i] as f64;
            nsq += bf * bf;
        }
        if !nsq.is_finite() {
            return Err(Error::InvalidParameter(format!("item {i} norm overflows f64")));
        }
        let nrm = nsq.sqrt();
        if nrm > observed_max {
            observed_max = nrm;
        }
        norms_sq.push(nsq);
    }

    let m_f64 = match max_norm {
        Some(m) => {
            if !m.is_finite() || m <= 0.0 {
                return Err(Error::InvalidParameter("max_norm must be finite and > 0".into()));
            }
            let mf = m as f64;
            let tol = 1e-6 * mf.max(1.0);
            if observed_max > mf + tol {
                return Err(Error::InvalidParameter(format!(
                    "item norm {observed_max:.6} exceeds persisted max_norm {mf:.6}; re-export full catalog with a larger max_norm"
                )));
            }
            mf
        }
        None => {
            if observed_max == 0.0 {
                1.0
            } else {
                observed_max * (headroom as f64)
            }
        }
    };
    let inv_m = 1.0 / m_f64;
    let m_sq = m_f64 * m_f64;

    let mut out = vec![0.0f32; n_items * out_dim];
    for i in 0..n_items {
        let src = &item_factors[i * dim..(i + 1) * dim];
        let dst = &mut out[i * out_dim..(i + 1) * out_dim];
        for (d, &v) in src.iter().enumerate() {
            dst[d] = (v as f64 * inv_m) as f32;
        }
        if let Some(ib) = item_biases {
            dst[dim] = (ib[i] as f64 * inv_m) as f32;
        }
        let rem = 1.0 - norms_sq[i] / m_sq;
        let rem_clamped = if rem >= 0.0 {
            rem
        } else if rem >= -1e-6 {
            0.0
        } else {
            return Err(Error::InvalidParameter(format!(
                "negative residual norm^2 ({rem}) for item {i}"
            )));
        };
        dst[out_dim - 1] = rem_clamped.sqrt() as f32;
    }

    Ok((out, m_f64 as f32, out_dim))
}

/// Transform row-major user factor vectors `(n_users, dim)` into MIPS-to-Cosine query space.
///
/// Returns `(augmented_queries, out_dim)` where `out_dim = dim + (if has_bias { 2 } else { 1 })`.
/// Zero-norm unbiased queries emit all-zero vectors safely.
pub fn mips_to_cosine_queries(
    user_factors: &[f32],
    n_users: usize,
    dim: usize,
    has_bias: bool,
) -> Result<(Vec<f32>, usize)> {
    check_matrix_len(user_factors.len(), n_users, dim, "user_factors")?;
    if user_factors.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "user_factors must contain only finite values".into(),
        ));
    }
    let out_dim = dim + if has_bias { 2 } else { 1 };
    let mut out = vec![0.0f32; n_users * out_dim];
    for u in 0..n_users {
        let src = &user_factors[u * dim..(u + 1) * dim];
        let dst = &mut out[u * out_dim..(u + 1) * out_dim];
        let mut nsq = 0.0f64;
        for &v in src {
            let vf = v as f64;
            nsq += vf * vf;
        }
        if has_bias {
            nsq += 1.0;
        }
        let nrm = nsq.sqrt();
        if nrm > 0.0 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for (d, &v) in src.iter().enumerate() {
                dst[d] = (v as f64 * inv) as f32;
            }
            if has_bias {
                dst[dim] = inv as f32;
            }
        }
        // Trailing coordinate dst[out_dim - 1] stays 0.0.
    }
    Ok((out, out_dim))
}

/// L2-normalize each row of a row-major `(n_rows, dim)` matrix (zero rows remain zero).
pub fn l2_normalize_rows(matrix: &[f32], n_rows: usize, dim: usize) -> Result<Vec<f32>> {
    check_matrix_len(matrix.len(), n_rows, dim, "matrix")?;
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter("matrix must contain only finite values".into()));
    }
    let mut out = vec![0.0f32; n_rows * dim];
    for r in 0..n_rows {
        let src = &matrix[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut nsq = 0.0f64;
        for &v in src {
            let vf = v as f64;
            nsq += vf * vf;
        }
        let nrm = nsq.sqrt();
        if nrm > 0.0 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for (o, &v) in dst.iter_mut().zip(src) {
                *o = (v as f64 * inv) as f32;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    #[test]
    fn mips_to_cosine_preserves_exact_biased_and_unbiased_dot_product_ranking() {
        let items = [1.0f32, 0.2, 0.1, 0.1, 0.5, 2.0, 0.0, 0.0];
        let biases = [0.5f32, 2.0, -0.5, 0.1];
        let users = [1.0f32, 0.5, 0.0, 0.0, -1.0, 1.0];

        for use_bias in [false, true] {
            let ib = use_bias.then_some(&biases[..]);
            let (aug_i, m, d_out) = mips_to_cosine_items(&items, 4, 2, ib, None, 1.05).unwrap();
            let (aug_q, q_out) = mips_to_cosine_queries(&users, 3, 2, use_bias).unwrap();
            assert_eq!(d_out, q_out);

            for u in 0..3 {
                let q = &users[u * 2..(u + 1) * 2];
                let qa = &aug_q[u * d_out..(u + 1) * d_out];
                let qn = if use_bias {
                    ((q[0] as f64).powi(2) + (q[1] as f64).powi(2) + 1.0).sqrt()
                } else {
                    ((q[0] as f64).powi(2) + (q[1] as f64).powi(2)).sqrt()
                };
                for i in 0..4 {
                    let it = &items[i * 2..(i + 1) * 2];
                    let ia = &aug_i[i * d_out..(i + 1) * d_out];
                    let dot = q[0] as f64 * it[0] as f64
                        + q[1] as f64 * it[1] as f64
                        + if use_bias { biases[i] as f64 } else { 0.0 };
                    let expected = if qn == 0.0 { 0.0 } else { dot / (m as f64 * qn) };
                    assert!(
                        (cosine(qa, ia) - expected).abs() < 1e-5,
                        "bias={use_bias} u={u} i={i}: got={} exp={expected}",
                        cosine(qa, ia)
                    );
                }
            }
            // Reject undersized max_norm.
            assert!(mips_to_cosine_items(&items, 4, 2, ib, Some(0.1), 1.0).is_err());
        }
    }
}
