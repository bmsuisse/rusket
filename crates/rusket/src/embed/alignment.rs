use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::linalg::solvers::Solve;
use faer::{Accum, Mat, Side};

use crate::embed::pca::default_par;
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct EmbeddingAligner {
    pub regularization: f64,
    pub fit_intercept: bool,
    pub normalize_weights: bool,
}

impl Default for EmbeddingAligner {
    fn default() -> Self {
        Self {
            regularization: 1.0,
            fit_intercept: true,
            normalize_weights: true,
        }
    }
}

impl EmbeddingAligner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn regularization(mut self, regularization: f64) -> Self {
        self.regularization = regularization;
        self
    }

    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn normalize_weights(mut self, normalize_weights: bool) -> Self {
        self.normalize_weights = normalize_weights;
        self
    }

    pub fn fit(
        &self,
        source: &[f32],
        target: &[f32],
        n_samples: usize,
        d_in: usize,
        d_out: usize,
        weights: Option<&[f32]>,
    ) -> Result<EmbeddingAlignerModel> {
        if n_samples == 0 || d_in == 0 || d_out == 0 {
            return Err(Error::InvalidShape("n_samples, d_in, and d_out must all be > 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and > 0".into()));
        }
        validate_flat_matrix(source, n_samples, d_in, "source")?;
        validate_flat_matrix(target, n_samples, d_out, "target")?;
        d_in.checked_mul(d_out)
            .ok_or_else(|| Error::CapacityExceeded("projection shape d_in * d_out overflows".into()))?;
        require_finite(source, "source")?;
        require_finite(target, "target")?;

        let active = extract_active_rows(weights, n_samples, self.normalize_weights)?;
        let n_effective = active.len();

        let (src_mean, tgt_mean) = if self.fit_intercept {
            weighted_column_means(source, target, d_in, d_out, &active)?
        } else {
            (vec![0.0f64; d_in], vec![0.0f64; d_out])
        };

        let x = Mat::<f64>::from_fn(n_effective, d_in, |i, j| {
            let (row, w) = active[i];
            w.sqrt() * (source[row * d_in + j] as f64 - src_mean[j])
        });
        let y = Mat::<f64>::from_fn(n_effective, d_out, |i, k| {
            let (row, w) = active[i];
            w.sqrt() * (target[row * d_out + k] as f64 - tgt_mean[k])
        });

        let w_mat = ridge_solve(x, y, self.regularization)?;

        let mut flat_w = Vec::with_capacity(d_in * d_out);
        for j in 0..d_in {
            for k in 0..d_out {
                let v = w_mat[(j, k)];
                let vf = v as f32;
                if !v.is_finite() || !vf.is_finite() {
                    return Err(Error::NumericalFailure(format!("non-finite weight at ({j}, {k})")));
                }
                flat_w.push(vf);
            }
        }

        let mut bias = vec![0.0f32; d_out];
        if self.fit_intercept {
            for (k, slot) in bias.iter_mut().enumerate() {
                let shifted = tgt_mean[k]
                    - src_mean
                        .iter()
                        .enumerate()
                        .fold(0.0f64, |acc, (j, &m)| acc + m * w_mat[(j, k)]);
                let bf = shifted as f32;
                if !shifted.is_finite() || !bf.is_finite() {
                    return Err(Error::NumericalFailure(format!("non-finite bias at index {k}")));
                }
                *slot = bf;
            }
        }

        Ok(EmbeddingAlignerModel {
            weights: flat_w,
            bias,
            d_in,
            d_out,
            fit_intercept: self.fit_intercept,
            regularization: self.regularization,
            n_effective,
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "EmbeddingAlignerModelSerde"))]
pub struct EmbeddingAlignerModel {
    weights: Vec<f32>,
    bias: Vec<f32>,
    d_in: usize,
    d_out: usize,
    fit_intercept: bool,
    regularization: f64,
    n_effective: usize,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct EmbeddingAlignerModelSerde {
    weights: Vec<f32>,
    bias: Vec<f32>,
    d_in: usize,
    d_out: usize,
    fit_intercept: bool,
    regularization: f64,
    n_effective: usize,
}

#[cfg(feature = "serde")]
impl TryFrom<EmbeddingAlignerModelSerde> for EmbeddingAlignerModel {
    type Error = String;

    fn try_from(raw: EmbeddingAlignerModelSerde) -> std::result::Result<Self, Self::Error> {
        let m = Self {
            weights: raw.weights,
            bias: raw.bias,
            d_in: raw.d_in,
            d_out: raw.d_out,
            fit_intercept: raw.fit_intercept,
            regularization: raw.regularization,
            n_effective: raw.n_effective,
        };
        m.validate()?;
        Ok(m)
    }
}

impl EmbeddingAlignerModel {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.d_in == 0 || self.d_out == 0 {
            return Err("EmbeddingAlignerModel dimensions must be > 0".into());
        }
        let w_len = self
            .d_in
            .checked_mul(self.d_out)
            .ok_or("EmbeddingAlignerModel weights size overflow")?;
        if self.weights.len() != w_len {
            return Err(format!("weights len {} != {w_len}", self.weights.len()));
        }
        if self.bias.len() != self.d_out {
            return Err(format!("bias len {} != {}", self.bias.len(), self.d_out));
        }
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err("regularization must be finite and > 0".into());
        }
        if self.weights.iter().any(|v| !v.is_finite()) || self.bias.iter().any(|v| !v.is_finite()) {
            return Err("model parameters must be finite".into());
        }
        Ok(())
    }

    pub fn transform(&self, embeddings: &[f32], n_samples: usize) -> Result<Vec<f32>> {
        self.validate().map_err(Error::InvalidModel)?;
        validate_flat_matrix(embeddings, n_samples, self.d_in, "embeddings")?;
        let out_len = n_samples
            .checked_mul(self.d_out)
            .ok_or_else(|| Error::CapacityExceeded("output shape overflow".into()))?;
        require_finite(embeddings, "embeddings")?;
        if n_samples == 0 {
            return Ok(Vec::new());
        }

        let e_mat = Mat::<f64>::from_fn(n_samples, self.d_in, |i, j| embeddings[i * self.d_in + j] as f64);
        let w_mat = Mat::<f64>::from_fn(self.d_in, self.d_out, |j, k| self.weights[j * self.d_out + k] as f64);
        let mut prod = Mat::<f64>::zeros(n_samples, self.d_out);
        matmul(
            prod.as_mut(),
            Accum::Replace,
            e_mat.as_ref(),
            w_mat.as_ref(),
            1.0f64,
            default_par(),
        );

        let mut out = Vec::with_capacity(out_len);
        for i in 0..n_samples {
            for k in 0..self.d_out {
                let v = prod[(i, k)] + self.bias[k] as f64;
                let vf = v as f32;
                if !v.is_finite() || !vf.is_finite() {
                    return Err(Error::NumericalFailure(format!(
                        "non-finite transformed value at ({i}, {k})"
                    )));
                }
                out.push(vf);
            }
        }
        Ok(out)
    }

    pub fn d_in(&self) -> usize {
        self.d_in
    }

    pub fn d_out(&self) -> usize {
        self.d_out
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    pub fn fit_intercept(&self) -> bool {
        self.fit_intercept
    }

    pub fn regularization(&self) -> f64 {
        self.regularization
    }

    pub fn n_effective(&self) -> usize {
        self.n_effective
    }
}

// Cold rows (interaction_counts[i] == 0.0) bypass reading `observed` so NaN/Inf placeholders are safe.
pub fn blend_embeddings(
    projected: &[f32],
    observed: &[f32],
    n_items: usize,
    dim: usize,
    interaction_counts: &[f32],
    prior_strength: f32,
) -> Result<Vec<f32>> {
    if !prior_strength.is_finite() || prior_strength < 0.0 {
        return Err(Error::InvalidParameter("prior_strength must be finite and >= 0".into()));
    }
    validate_flat_matrix(projected, n_items, dim, "projected")?;
    validate_flat_matrix(observed, n_items, dim, "observed")?;
    if interaction_counts.len() != n_items {
        return Err(Error::InvalidShape(format!(
            "interaction_counts length {} != {n_items}",
            interaction_counts.len()
        )));
    }
    require_finite(projected, "projected")?;
    for (i, &c) in interaction_counts.iter().enumerate() {
        if !c.is_finite() || c < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "interaction_counts[{i}] must be finite and >= 0, got {c}"
            )));
        }
    }

    let total = n_items * dim;
    if total == 0 {
        return Ok(Vec::new());
    }

    let prior = prior_strength as f64;
    let mut out = vec![0.0f32; total];
    for (i, &cnt) in interaction_counts.iter().enumerate() {
        let range = i * dim..(i + 1) * dim;
        let p_row = &projected[range.clone()];
        let o_row = &observed[range.clone()];
        let dst = &mut out[range];

        if cnt == 0.0 {
            dst.copy_from_slice(p_row);
            continue;
        }
        if let Some((j, _)) = o_row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::NumericalFailure(format!(
                "non-finite observed embedding at item {i}, dim {j}"
            )));
        }
        if prior_strength == 0.0 {
            dst.copy_from_slice(o_row);
            continue;
        }
        let c = cnt as f64;
        let denom = c + prior;
        let w_obs = c / denom;
        let w_proj = prior / denom;
        for j in 0..dim {
            let val = (w_obs * o_row[j] as f64 + w_proj * p_row[j] as f64) as f32;
            if !val.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "non-finite blended embedding at item {i}, dim {j}"
                )));
            }
            dst[j] = val;
        }
    }
    Ok(out)
}

fn validate_flat_matrix(buf: &[f32], rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::CapacityExceeded(format!("{label} shape ({rows}, {cols}) overflows")))?;
    if buf.len() != expected {
        return Err(Error::InvalidShape(format!(
            "{label} length {} != {rows} * {cols}",
            buf.len()
        )));
    }
    Ok(())
}

fn require_finite(buf: &[f32], label: &str) -> Result<()> {
    if let Some((idx, &v)) = buf.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(Error::NumericalFailure(format!(
            "{label} contains non-finite value {v} at index {idx}"
        )));
    }
    Ok(())
}

fn extract_active_rows(
    weights: Option<&[f32]>,
    n_samples: usize,
    normalize_weights: bool,
) -> Result<Vec<(usize, f64)>> {
    let Some(w) = weights else {
        return Ok((0..n_samples).map(|i| (i, 1.0f64)).collect());
    };
    if w.len() != n_samples {
        return Err(Error::InvalidShape(format!(
            "weights length {} != {n_samples}",
            w.len()
        )));
    }
    let mut active = Vec::with_capacity(n_samples);
    let mut total = 0.0f64;
    for (i, &wi) in w.iter().enumerate() {
        if !wi.is_finite() || wi < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "weights[{i}] must be finite and >= 0, got {wi}"
            )));
        }
        if wi > 0.0 {
            let wf = wi as f64;
            active.push((i, wf));
            total += wf;
        }
    }
    if active.is_empty() {
        return Err(Error::InvalidParameter(
            "at least one sample must have strictly positive weight".into(),
        ));
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::NumericalFailure(
            "sum of active weights must be finite and > 0".into(),
        ));
    }
    if normalize_weights {
        let factor = active.len() as f64 / total;
        if !factor.is_finite() {
            return Err(Error::NumericalFailure("weight normalization scale overflowed".into()));
        }
        for (_, wi) in &mut active {
            *wi *= factor;
            if !wi.is_finite() {
                return Err(Error::NumericalFailure("normalized sample weight overflowed".into()));
            }
        }
    }
    Ok(active)
}

fn weighted_column_means(
    source: &[f32],
    target: &[f32],
    d_in: usize,
    d_out: usize,
    active: &[(usize, f64)],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut s_mean = vec![0.0f64; d_in];
    let mut t_mean = vec![0.0f64; d_out];
    let mut sum_w = 0.0f64;

    for &(row, w) in active {
        sum_w += w;
        for (m, &v) in s_mean.iter_mut().zip(&source[row * d_in..(row + 1) * d_in]) {
            *m += w * v as f64;
        }
        for (m, &v) in t_mean.iter_mut().zip(&target[row * d_out..(row + 1) * d_out]) {
            *m += w * v as f64;
        }
    }
    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err(Error::NumericalFailure(
            "total active weight must be finite and > 0".into(),
        ));
    }
    let inv = 1.0 / sum_w;
    for m in &mut s_mean {
        *m *= inv;
        if !m.is_finite() {
            return Err(Error::NumericalFailure("non-finite source weighted mean".into()));
        }
    }
    for m in &mut t_mean {
        *m *= inv;
        if !m.is_finite() {
            return Err(Error::NumericalFailure("non-finite target weighted mean".into()));
        }
    }
    Ok((s_mean, t_mean))
}

fn ridge_solve(x: Mat<f64>, y: Mat<f64>, lambda: f64) -> Result<Mat<f64>> {
    let (n_eff, d_in, d_out) = (x.nrows(), x.ncols(), y.ncols());
    let par = default_par();

    if d_in <= n_eff {
        let mut normal = Mat::<f64>::zeros(d_in, d_in);
        tri_matmul(
            normal.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            x.transpose(),
            BlockStructure::Rectangular,
            x.as_ref(),
            BlockStructure::Rectangular,
            1.0f64,
            par,
        );
        for j in 0..d_in {
            normal[(j, j)] += lambda;
        }
        let mut rhs = Mat::<f64>::zeros(d_in, d_out);
        matmul(rhs.as_mut(), Accum::Replace, x.transpose(), y.as_ref(), 1.0f64, par);
        let factor = normal
            .llt(Side::Lower)
            .map_err(|_| Error::NumericalFailure("primal ridge Cholesky factorization failed".into()))?;
        factor.solve_in_place(&mut rhs);
        Ok(rhs)
    } else {
        let mut gram = Mat::<f64>::zeros(n_eff, n_eff);
        tri_matmul(
            gram.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            x.as_ref(),
            BlockStructure::Rectangular,
            x.transpose(),
            BlockStructure::Rectangular,
            1.0f64,
            par,
        );
        for i in 0..n_eff {
            gram[(i, i)] += lambda;
        }
        let mut dual = y;
        let factor = gram
            .llt(Side::Lower)
            .map_err(|_| Error::NumericalFailure("dual ridge Cholesky factorization failed".into()))?;
        factor.solve_in_place(&mut dual);
        let mut weights = Mat::<f64>::zeros(d_in, d_out);
        matmul(
            weights.as_mut(),
            Accum::Replace,
            x.transpose(),
            dual.as_ref(),
            1.0f64,
            par,
        );
        Ok(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::rng::XorShift64;

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = XorShift64::new(seed);
        (0..rows * cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
    }

    fn apply_linear(e: &[f32], w: &[f32], b: &[f32], n: usize, d_in: usize, d_out: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * d_out];
        for i in 0..n {
            for k in 0..d_out {
                let mut acc = b[k] as f64;
                for j in 0..d_in {
                    acc += e[i * d_in + j] as f64 * w[j * d_out + k] as f64;
                }
                out[i * d_out + k] = acc as f32;
            }
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={b}, diff={} > tol={tol}",
                (a - b).abs()
            );
        }
    }

    fn solve_primal_reference(
        source: &[f32],
        target: &[f32],
        n: usize,
        d_in: usize,
        d_out: usize,
        lambda: f64,
        fit_intercept: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut e_mean = vec![0.0f64; d_in];
        let mut v_mean = vec![0.0f64; d_out];
        if fit_intercept {
            for i in 0..n {
                for j in 0..d_in {
                    e_mean[j] += source[i * d_in + j] as f64;
                }
                for k in 0..d_out {
                    v_mean[k] += target[i * d_out + k] as f64;
                }
            }
            for m in &mut e_mean {
                *m /= n as f64;
            }
            for m in &mut v_mean {
                *m /= n as f64;
            }
        }

        let mut gram = Mat::<f64>::zeros(d_in, d_in);
        let mut rhs = Mat::<f64>::zeros(d_in, d_out);
        for i in 0..n {
            for j in 0..d_in {
                let xij = source[i * d_in + j] as f64 - e_mean[j];
                for l in 0..d_in {
                    let xil = source[i * d_in + l] as f64 - e_mean[l];
                    gram[(j, l)] += xij * xil;
                }
                for k in 0..d_out {
                    let yik = target[i * d_out + k] as f64 - v_mean[k];
                    rhs[(j, k)] += xij * yik;
                }
            }
        }
        for j in 0..d_in {
            gram[(j, j)] += lambda;
        }
        let chol = gram.llt(Side::Lower).unwrap();
        chol.solve_in_place(&mut rhs);

        let mut w = Vec::with_capacity(d_in * d_out);
        for j in 0..d_in {
            for k in 0..d_out {
                w.push(rhs[(j, k)] as f32);
            }
        }
        let mut b = vec![0.0f32; d_out];
        if fit_intercept {
            for (k, bk) in b.iter_mut().enumerate() {
                let mut acc = v_mean[k];
                for (j, &em) in e_mean.iter().enumerate() {
                    acc -= em * rhs[(j, k)];
                }
                *bk = acc as f32;
            }
        }
        (w, b)
    }

    #[test]
    fn primal_exact_recovery_with_intercept() {
        let (n, d_in, d_out) = (24, 4, 3);
        let mut source = random_matrix(n, d_in, 101);
        for v in &mut source {
            *v += 3.5;
        }
        let w_true = random_matrix(d_in, d_out, 202);
        let b_true = vec![1.25f32, -2.5, 0.75];
        let target = apply_linear(&source, &w_true, &b_true, n, d_in, d_out);

        let model = EmbeddingAligner::new()
            .regularization(1e-8)
            .fit_intercept(true)
            .fit(&source, &target, n, d_in, d_out, None)
            .unwrap();

        assert_eq!(model.d_in(), d_in);
        assert_eq!(model.d_out(), d_out);
        assert!(model.fit_intercept());
        assert_eq!(model.regularization(), 1e-8);
        assert_eq!(model.n_effective(), n);
        assert_close(model.weights(), &w_true, 1e-4, "weights");
        assert_close(model.bias(), &b_true, 1e-4, "bias");

        let pred = model.transform(&source, n).unwrap();
        assert_close(&pred, &target, 1e-4, "transform");
    }

    #[test]
    fn intercept_off_vs_on() {
        let (n, d_in, d_out) = (20, 3, 2);
        let mut source = random_matrix(n, d_in, 303);
        for v in &mut source {
            *v += 2.0;
        }
        let w_true = random_matrix(d_in, d_out, 404);
        let zero_bias = vec![0.0f32; d_out];
        let target_no_bias = apply_linear(&source, &w_true, &zero_bias, n, d_in, d_out);

        let model_no_int = EmbeddingAligner::new()
            .regularization(1e-8)
            .fit_intercept(false)
            .fit(&source, &target_no_bias, n, d_in, d_out, None)
            .unwrap();
        assert!(!model_no_int.fit_intercept());
        assert_eq!(model_no_int.bias(), &[0.0, 0.0]);
        assert_close(model_no_int.weights(), &w_true, 1e-4, "no-intercept weights");
        let pred = model_no_int.transform(&source, n).unwrap();
        assert_close(&pred, &target_no_bias, 1e-4, "no-intercept transform");

        let shifted_bias = vec![5.0f32, -4.0];
        let target_biased = apply_linear(&source, &w_true, &shifted_bias, n, d_in, d_out);
        let model_biased_no_int = EmbeddingAligner::new()
            .regularization(1e-8)
            .fit_intercept(false)
            .fit(&source, &target_biased, n, d_in, d_out, None)
            .unwrap();
        assert_eq!(model_biased_no_int.bias(), &[0.0, 0.0]);
        let max_err_no_int = model_biased_no_int
            .transform(&source, n)
            .unwrap()
            .iter()
            .zip(&target_biased)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_no_int > 0.1, "expected bias error without intercept");
    }

    #[test]
    fn dual_matches_primal_analytical_ridge() {
        let (n, d_in, d_out) = (3, 6, 2);
        let source = random_matrix(n, d_in, 505);
        let target = random_matrix(n, d_out, 606);
        let lambda = 0.75f64;

        for fit_intercept in [true, false] {
            let model = EmbeddingAligner::new()
                .regularization(lambda)
                .fit_intercept(fit_intercept)
                .fit(&source, &target, n, d_in, d_out, None)
                .unwrap();
            let (ref_w, ref_b) = solve_primal_reference(&source, &target, n, d_in, d_out, lambda, fit_intercept);
            assert_close(model.weights(), &ref_w, 1e-5, "dual vs primal weights");
            assert_close(model.bias(), &ref_b, 1e-5, "dual vs primal bias");
        }

        // Square boundary d_in == n_eff uses primal path and matches reference.
        let (n_sq, d_sq, out_sq) = (4, 4, 2);
        let src_sq = random_matrix(n_sq, d_sq, 707);
        let tgt_sq = random_matrix(n_sq, out_sq, 808);
        let sq_model = EmbeddingAligner::new()
            .regularization(lambda)
            .fit(&src_sq, &tgt_sq, n_sq, d_sq, out_sq, None)
            .unwrap();
        let (ref_w, ref_b) = solve_primal_reference(&src_sq, &tgt_sq, n_sq, d_sq, out_sq, lambda, true);
        assert_close(sq_model.weights(), &ref_w, 1e-5, "square weights");
        assert_close(sq_model.bias(), &ref_b, 1e-5, "square bias");
    }

    #[test]
    fn zero_weight_rows_ignored_and_normalize_weights_behavior() {
        let (n_active, d_in, d_out) = (8, 3, 2);
        let src_active = random_matrix(n_active, d_in, 909);
        let tgt_active = random_matrix(n_active, d_out, 1010);

        let mut src_all = src_active.clone();
        let mut tgt_all = tgt_active.clone();
        // Append two extreme finite outlier rows with weight 0.0.
        src_all.extend_from_slice(&[500.0, -500.0, 250.0, -300.0, 400.0, -100.0]);
        tgt_all.extend_from_slice(&[1000.0, -1000.0, -2000.0, 1500.0]);
        let mut weights = vec![1.0f32; n_active];
        weights.extend_from_slice(&[0.0, 0.0]);

        let base = EmbeddingAligner::new()
            .regularization(0.5)
            .fit(&src_active, &tgt_active, n_active, d_in, d_out, None)
            .unwrap();
        let masked = EmbeddingAligner::new()
            .regularization(0.5)
            .fit(&src_all, &tgt_all, n_active + 2, d_in, d_out, Some(&weights))
            .unwrap();

        assert_eq!(masked.n_effective(), n_active);
        assert_close(masked.weights(), base.weights(), 1e-6, "masked weights");
        assert_close(masked.bias(), base.bias(), 1e-6, "masked bias");

        // Doubling all active weights is invariant with normalize_weights=true,
        // and equivalent to halving lambda with normalize_weights=false.
        let doubled = vec![2.0f32; n_active];
        let norm_m = EmbeddingAligner::new()
            .regularization(0.5)
            .normalize_weights(true)
            .fit(&src_active, &tgt_active, n_active, d_in, d_out, Some(&doubled))
            .unwrap();
        assert_close(norm_m.weights(), base.weights(), 1e-6, "normalized weights");
        assert_close(norm_m.bias(), base.bias(), 1e-6, "normalized bias");

        let unnorm_m = EmbeddingAligner::new()
            .regularization(0.5)
            .normalize_weights(false)
            .fit(&src_active, &tgt_active, n_active, d_in, d_out, Some(&doubled))
            .unwrap();
        let half_lambda = EmbeddingAligner::new()
            .regularization(0.25)
            .fit(&src_active, &tgt_active, n_active, d_in, d_out, None)
            .unwrap();
        assert_close(unnorm_m.weights(), half_lambda.weights(), 1e-6, "unnormalized weights");
        assert_close(unnorm_m.bias(), half_lambda.bias(), 1e-6, "unnormalized bias");
    }

    #[test]
    fn blend_embeddings_cold_warm_and_nan_safety() {
        let projected = vec![
            1.0f32, 2.0, 3.0, // cold item
            0.0, 4.0, 8.0, // warm item (50/50)
            4.0, 0.0, 8.0, // warm item (75/25)
        ];
        let observed = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY, // ignored because count == 0.0
            10.0,
            8.0,
            4.0,
            8.0,
            4.0,
            0.0,
        ];
        let counts = vec![0.0f32, 10.0, 3.0];

        let blended = blend_embeddings(&projected, &observed, 3, 3, &counts, 10.0).unwrap();
        assert!(blended.iter().all(|v| v.is_finite()));
        assert_close(&blended[0..3], &[1.0, 2.0, 3.0], 0.0, "cold item");
        assert_close(&blended[3..6], &[5.0, 6.0, 6.0], 1e-6, "warm item 50/50");
        // alpha = 3 / 13, 1 - alpha = 10 / 13
        let expected_row2 = [
            ((3.0 * 8.0 + 10.0 * 4.0) / 13.0) as f32,
            ((3.0 * 4.0 + 10.0 * 0.0) / 13.0) as f32,
            ((3.0 * 0.0 + 10.0 * 8.0) / 13.0) as f32,
        ];
        assert_close(&blended[6..9], &expected_row2, 1e-6, "warm item 3/13");

        // prior_strength == 0 copies observed directly for warm rows, projected for cold rows.
        let hard = blend_embeddings(&projected, &observed, 3, 3, &counts, 0.0).unwrap();
        assert_close(&hard[0..3], &[1.0, 2.0, 3.0], 0.0, "hard cold");
        assert_close(&hard[3..9], &observed[3..9], 0.0, "hard warm");

        // Warm item containing NaN must fail.
        let bad_obs = vec![0.0, 0.0, 0.0, f32::NAN, 1.0, 2.0, 1.0, 1.0, 1.0];
        assert!(blend_embeddings(&projected, &bad_obs, 3, 3, &counts, 1.0).is_err());
    }

    #[test]
    fn invalid_inputs_rejected() {
        let src = vec![1.0f32, 2.0, 3.0, 4.0];
        let tgt = vec![5.0f32, 6.0];
        let aligner = EmbeddingAligner::new();

        assert!(aligner.fit(&src, &tgt, 0, 2, 1, None).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 0, 1, None).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 2, 0, None).is_err());
        assert!(aligner.fit(&src[..3], &tgt, 2, 2, 1, None).is_err());
        assert!(aligner.fit(&src, &tgt[..1], 2, 2, 1, None).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 2, 1, Some(&[1.0])).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 2, 1, Some(&[0.0, 0.0])).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 2, 1, Some(&[-1.0, 1.0])).is_err());
        assert!(aligner.fit(&src, &tgt, 2, 2, 1, Some(&[f32::NAN, 1.0])).is_err());
        assert!(aligner.fit(&[f32::NAN, 1.0, 2.0, 3.0], &tgt, 2, 2, 1, None).is_err());
        assert!(aligner.fit(&src, &[f32::INFINITY, 1.0], 2, 2, 1, None).is_err());

        for bad_reg in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                EmbeddingAligner::new()
                    .regularization(bad_reg)
                    .fit(&src, &tgt, 2, 2, 1, None)
                    .is_err()
            );
        }

        let model = aligner.fit(&src, &tgt, 2, 2, 1, None).unwrap();
        assert!(model.transform(&[1.0], 1).is_err());
        assert!(model.transform(&[f32::NAN, 0.0], 1).is_err());
        assert_eq!(model.transform(&[], 0).unwrap(), Vec::<f32>::new());

        // blend_embeddings validation
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[1.0], -0.1).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[1.0], f32::NAN).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[1.0], f32::INFINITY).is_err());
        assert!(blend_embeddings(&[1.0], &[1.0, 2.0], 1, 2, &[1.0], 1.0).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0], 1, 2, &[1.0], 1.0).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[1.0, 2.0], 1.0).is_err());
        assert!(blend_embeddings(&[f32::NAN, 2.0], &[1.0, 2.0], 1, 2, &[0.0], 1.0).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[-1.0], 1.0).is_err());
        assert!(blend_embeddings(&[1.0, 2.0], &[1.0, 2.0], 1, 2, &[f32::NAN], 1.0).is_err());

        // Direct validate() checks including non-finite fields.
        let mut bad_model = model.clone();
        bad_model.weights[0] = f32::NAN;
        assert!(bad_model.validate().is_err());
        let mut bad_bias = model;
        bad_bias.bias[0] = f32::INFINITY;
        assert!(bad_bias.validate().is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_json_round_trip_and_validation_rejection() {
        let (n, d_in, d_out) = (12, 4, 3);
        let source = random_matrix(n, d_in, 1111);
        let target = random_matrix(n, d_out, 2222);
        let model = EmbeddingAligner::new()
            .regularization(0.25)
            .fit_intercept(true)
            .fit(&source, &target, n, d_in, d_out, None)
            .unwrap();

        let json = serde_json::to_string(&model).unwrap();
        let restored: EmbeddingAlignerModel = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.d_in(), model.d_in());
        assert_eq!(restored.d_out(), model.d_out());
        assert_eq!(restored.fit_intercept(), model.fit_intercept());
        assert_eq!(restored.regularization(), model.regularization());
        assert_eq!(restored.n_effective(), model.n_effective());
        assert_close(restored.weights(), model.weights(), 0.0, "serde weights");
        assert_close(restored.bias(), model.bias(), 0.0, "serde bias");
        assert_close(
            &restored.transform(&source, n).unwrap(),
            &model.transform(&source, n).unwrap(),
            0.0,
            "serde transform",
        );

        let base: serde_json::Value = serde_json::from_str(&json).unwrap();

        let mut bad_dim = base.clone();
        bad_dim["d_in"] = serde_json::json!(0);
        assert!(serde_json::from_value::<EmbeddingAlignerModel>(bad_dim).is_err());

        let mut bad_w_len = base.clone();
        bad_w_len["weights"] = serde_json::json!([1.0]);
        assert!(serde_json::from_value::<EmbeddingAlignerModel>(bad_w_len).is_err());

        let mut bad_b_len = base.clone();
        bad_b_len["bias"] = serde_json::json!([0.0]);
        assert!(serde_json::from_value::<EmbeddingAlignerModel>(bad_b_len).is_err());

        let mut bad_reg = base;
        bad_reg["regularization"] = serde_json::json!(0.0);
        assert!(serde_json::from_value::<EmbeddingAlignerModel>(bad_reg).is_err());
    }
}
