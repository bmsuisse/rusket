use crate::error::{Error, Result};

fn validate_dense(buf: &[f32], rows: usize, dim: usize, name: &str) -> Result<()> {
    let expected = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::CapacityExceeded(format!("{name} shape ({rows}, {dim}) overflow")))?;
    if buf.len() != expected {
        return Err(Error::InvalidShape(format!(
            "{name} len {} != ({rows} * {dim})",
            buf.len()
        )));
    }
    if buf.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(format!("{name} contains non-finite values")));
    }
    Ok(())
}

fn row_norm_sq_f64(row: &[f32]) -> f64 {
    row.iter().fold(0.0f64, |acc, &v| {
        let f = v as f64;
        acc + f * f
    })
}

// Asymmetric MIPS-to-cosine transform: appends optional bias and residual sqrt(1 - ||z||^2 / M^2).
pub fn mips_to_cosine_items(
    item_factors: &[f32],
    n_items: usize,
    dim: usize,
    item_biases: Option<&[f32]>,
    max_norm: Option<f32>,
    headroom: f32,
) -> Result<(Vec<f32>, f32, usize)> {
    validate_dense(item_factors, n_items, dim, "item_factors")?;
    if !headroom.is_finite() || headroom < 1.0 {
        return Err(Error::InvalidParameter("headroom must be finite and >= 1.0".into()));
    }
    if let Some(ib) = item_biases {
        if ib.len() != n_items {
            return Err(Error::InvalidShape(format!(
                "item_biases len {} != {n_items}",
                ib.len()
            )));
        }
        if ib.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter("item_biases contains non-finite values".into()));
        }
    }

    let out_dim = dim + if item_biases.is_some() { 2 } else { 1 };
    if n_items == 0 {
        let m = max_norm.unwrap_or(1.0);
        if !m.is_finite() || m <= 0.0 {
            return Err(Error::InvalidParameter("max_norm must be finite and > 0".into()));
        }
        return Ok((Vec::new(), m, out_dim));
    }

    let mut norms_sq = Vec::with_capacity(n_items);
    let mut peak_norm = 0.0f64;
    for i in 0..n_items {
        let mut nsq = row_norm_sq_f64(&item_factors[i * dim..(i + 1) * dim]);
        if let Some(ib) = item_biases {
            let b = ib[i] as f64;
            nsq += b * b;
        }
        if !nsq.is_finite() {
            return Err(Error::InvalidParameter(format!("item {i} norm overflow")));
        }
        peak_norm = peak_norm.max(nsq.sqrt());
        norms_sq.push(nsq);
    }

    let scale_m = match max_norm {
        Some(m) => {
            if !m.is_finite() || m <= 0.0 {
                return Err(Error::InvalidParameter("max_norm must be finite and > 0".into()));
            }
            let mf = m as f64;
            if peak_norm > mf + 1e-6 * mf.max(1.0) {
                return Err(Error::InvalidParameter(format!(
                    "item norm {peak_norm:.6} exceeds max_norm {mf:.6}"
                )));
            }
            mf
        }
        None if peak_norm == 0.0 => 1.0,
        None => peak_norm * headroom as f64,
    };

    let inv_m = 1.0 / scale_m;
    let m_sq = scale_m * scale_m;
    let mut out = vec![0.0f32; n_items * out_dim];

    for i in 0..n_items {
        let src = &item_factors[i * dim..(i + 1) * dim];
        let dst = &mut out[i * out_dim..(i + 1) * out_dim];
        for (o, &v) in dst[..dim].iter_mut().zip(src) {
            *o = (v as f64 * inv_m) as f32;
        }
        if let Some(ib) = item_biases {
            dst[dim] = (ib[i] as f64 * inv_m) as f32;
        }
        let residual = 1.0 - norms_sq[i] / m_sq;
        if residual < -1e-6 {
            return Err(Error::InvalidParameter(format!(
                "negative residual norm^2 ({residual}) at item {i}"
            )));
        }
        dst[out_dim - 1] = residual.max(0.0).sqrt() as f32;
    }

    Ok((out, scale_m as f32, out_dim))
}

pub fn mips_to_cosine_queries(
    user_factors: &[f32],
    n_users: usize,
    dim: usize,
    has_bias: bool,
) -> Result<(Vec<f32>, usize)> {
    validate_dense(user_factors, n_users, dim, "user_factors")?;
    let out_dim = dim + if has_bias { 2 } else { 1 };
    let mut out = vec![0.0f32; n_users * out_dim];

    for u in 0..n_users {
        let src = &user_factors[u * dim..(u + 1) * dim];
        let dst = &mut out[u * out_dim..(u + 1) * out_dim];
        let nsq = row_norm_sq_f64(src) + if has_bias { 1.0 } else { 0.0 };
        let norm = nsq.sqrt();
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
            for (o, &v) in dst[..dim].iter_mut().zip(src) {
                *o = (v as f64 * inv) as f32;
            }
            if has_bias {
                dst[dim] = inv as f32;
            }
        }
    }
    Ok((out, out_dim))
}

pub fn l2_normalize_rows(matrix: &[f32], n_rows: usize, dim: usize) -> Result<Vec<f32>> {
    validate_dense(matrix, n_rows, dim, "matrix")?;
    let mut out = vec![0.0f32; n_rows * dim];
    for r in 0..n_rows {
        let src = &matrix[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let norm = row_norm_sq_f64(src).sqrt();
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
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
