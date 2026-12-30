//! Anderson acceleration for fixed-point ALS iterations.

use std::collections::VecDeque;

/// Type-I/II Anderson mixing buffer operating on flattened factor vectors.
pub(crate) struct AndersonAccel {
    m: usize,
    x_hist: VecDeque<Vec<f32>>,
    f_hist: VecDeque<Vec<f32>>,
}

impl AndersonAccel {
    /// Create a new Anderson accelerator retaining the last `m` iterates.
    pub(crate) fn new(m: usize) -> Self {
        Self {
            m,
            x_hist: VecDeque::new(),
            f_hist: VecDeque::new(),
        }
    }

    /// Push `x_old` (before the ALS step) and residual `f = x_new - x_old`.
    /// Returns the Anderson-mixed iterate.
    pub(crate) fn push_and_mix(&mut self, x_old: Vec<f32>, f: Vec<f32>) -> Vec<f32> {
        let dim = x_old.len();

        if self.x_hist.len() == self.m {
            self.x_hist.pop_front();
            self.f_hist.pop_front();
        }
        self.x_hist.push_back(x_old);
        self.f_hist.push_back(f);

        let h = self.f_hist.len();
        if h == 1 {
            return self.x_hist[0]
                .iter()
                .zip(&self.f_hist[0])
                .map(|(x, fi)| x + fi)
                .collect();
        }

        let mut g = vec![0.0f64; h * h];
        for i in 0..h {
            for j in i..h {
                let d: f64 = self.f_hist[i]
                    .iter()
                    .zip(&self.f_hist[j])
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                g[i * h + j] = d;
                g[j * h + i] = d;
            }
        }

        let n = h + 1;
        let mut mat = vec![0.0f64; n * n];
        for i in 0..h {
            for j in 0..h {
                mat[i * n + j] = g[i * h + j];
            }
            mat[i * n + h] = 1.0;
            mat[h * n + i] = 1.0;
        }
        let mut rhs = vec![0.0f64; n];
        rhs[h] = 1.0;

        if !gauss_solve_inplace(&mut mat, &mut rhs, n) {
            return self.x_hist[h - 1]
                .iter()
                .zip(&self.f_hist[h - 1])
                .map(|(x, fi)| x + fi)
                .collect();
        }

        let mut out = vec![0.0f64; dim];
        for (i, &theta) in rhs.iter().enumerate().take(h) {
            let xi = &self.x_hist[i];
            let fi = &self.f_hist[i];
            for d in 0..dim {
                out[d] += theta * (xi[d] as f64 + fi[d] as f64);
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }
}

/// Gaussian elimination with partial pivoting in `f64`.
fn gauss_solve_inplace(mat: &mut [f64], rhs: &mut [f64], n: usize) -> bool {
    for col in 0..n {
        let mut max_row = col;
        let mut max_val = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let v = mat[row * n + col].abs();
            if v > max_val {
                max_val = v;
                max_row = row;
            }
        }
        if max_val < 1e-14 || !max_val.is_finite() {
            return false;
        }
        if max_row != col {
            for j in 0..n {
                mat.swap(col * n + j, max_row * n + j);
            }
            rhs.swap(col, max_row);
        }
        let pivot = mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] / pivot;
            for j in col..n {
                let v = factor * mat[col * n + j];
                mat[row * n + j] -= v;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for col in (0..n).rev() {
        let diag = mat[col * n + col];
        if diag.abs() < 1e-14 || !diag.is_finite() {
            return false;
        }
        rhs[col] /= diag;
        for row in 0..col {
            let v = mat[row * n + col] * rhs[col];
            rhs[row] -= v;
        }
    }
    true
}
