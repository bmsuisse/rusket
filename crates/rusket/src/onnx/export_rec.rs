//! ONNX opset-17 exporters for MF, linear autoencoders, graph filters, FM, FPMC, and PCA.

use crate::error::{Error, Result};
use crate::onnx::builder::{DEFAULT_EXTERNAL_THRESHOLD_BYTES, GraphBuilder};
use crate::onnx::proto::{DataType, Dim};

fn transpose_row_major(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let src = &data[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c * rows + r] = src[c];
        }
    }
    out
}

/// Export a matrix-factorization recommender (`ALS`, `BPR`, `SVD`, `NMF`, `LightGCN`, `LightFM`).
///
/// Graph: `user_ids: int64 [batch]` → `scores: float32 [batch, n_items]`.
#[allow(clippy::too_many_arguments)]
pub fn export_mf_onnx(
    model_type: &str,
    user_factors: &[f32],
    item_factors: &[f32],
    n_users: usize,
    n_items: usize,
    factors: usize,
    global_bias: Option<f32>,
    user_biases: Option<&[f32]>,
    item_biases: Option<&[f32]>,
    external_location: Option<&str>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if user_factors.len() != n_users * factors {
        return Err(Error::InvalidShape("user_factors shape mismatch".into()));
    }
    if item_factors.len() != n_items * factors {
        return Err(Error::InvalidShape("item_factors shape mismatch".into()));
    }

    let mut gb = GraphBuilder::new(&format!("rusket_{model_type}"));
    if let Some(loc) = external_location {
        gb = gb.with_external_data(loc, DEFAULT_EXTERNAL_THRESHOLD_BYTES);
    }

    gb.add_input("user_ids", DataType::Int64, &[Dim::sym("batch")]);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let uf = gb.add_f32_tensor("user_factors", &[n_users as i64, factors as i64], user_factors);
    let if_t_data = transpose_row_major(item_factors, n_items, factors);
    let if_t = gb.add_f32_tensor("item_factors_t", &[factors as i64, n_items as i64], &if_t_data);

    let u_vec = gb.gather(&uf, "user_ids", 0);
    let mut cur = gb.matmul(&u_vec, &if_t);

    if let Some(ub_data) = user_biases {
        if ub_data.len() != n_users {
            return Err(Error::InvalidShape("user_biases length mismatch".into()));
        }
        let ub = gb.add_f32_tensor("user_biases", &[n_users as i64], ub_data);
        let ub_u = gb.gather(&ub, "user_ids", 0);
        let ub_col = gb.unsqueeze(&ub_u, &[1]);
        cur = gb.add(&cur, &ub_col);
    }
    if let Some(ib_data) = item_biases {
        if ib_data.len() != n_items {
            return Err(Error::InvalidShape("item_biases length mismatch".into()));
        }
        let ib = gb.add_f32_tensor("item_biases", &[n_items as i64], ib_data);
        cur = gb.add(&cur, &ib);
    }
    if let Some(gb_val) = global_bias
        && gb_val != 0.0
    {
        let g = gb.add_f32_scalar("global_bias", gb_val);
        cur = gb.add(&cur, &g);
    }

    // Rename final node output to declared graph output "scores".
    gb.add_node("Identity", &[&cur], &["scores"], &[]);
    let n_items_s = n_items.to_string();
    let n_users_s = n_users.to_string();
    Ok(gb.finish(&[
        ("model_type", model_type),
        ("n_users", &n_users_s),
        ("n_items", &n_items_s),
    ]))
}

/// Export a dense linear item-item recommender (`EASE`, `RP3Beta`, `ItemKNN`, `CoVisitation`).
///
/// Graph: `user_history: float32 [batch, n_items]` → `scores: float32 [batch, n_items]`.
pub fn export_linear_onnx(
    model_type: &str,
    weights: &[f32],
    n_items: usize,
    external_location: Option<&str>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if weights.len() != n_items * n_items {
        return Err(Error::InvalidShape("weights shape must be (n_items, n_items)".into()));
    }
    let mut gb = GraphBuilder::new(&format!("rusket_{model_type}"));
    if let Some(loc) = external_location {
        gb = gb.with_external_data(loc, DEFAULT_EXTERNAL_THRESHOLD_BYTES);
    }
    gb.add_input(
        "user_history",
        DataType::Float,
        &[Dim::sym("batch"), Dim::fixed(n_items)],
    );
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let w = gb.add_f32_tensor("weights", &[n_items as i64, n_items as i64], weights);
    gb.add_node("MatMul", &["user_history", &w], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    Ok(gb.finish(&[("model_type", model_type), ("n_items", &n_items_s)]))
}

/// Export a low-rank zero-diagonal **ELSA** model: `score(x) = (x @ A) @ A^T - x`.
///
/// Graph: `user_history: float32 [batch, n_items]` → `scores: float32 [batch, n_items]`.
pub fn export_elsa_onnx(factors: &[f32], n_items: usize, rank: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if factors.len() != n_items * rank {
        return Err(Error::InvalidShape("ELSA factors shape mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_elsa");
    gb.add_input(
        "user_history",
        DataType::Float,
        &[Dim::sym("batch"), Dim::fixed(n_items)],
    );
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let a = gb.add_f32_tensor("elsa_a", &[n_items as i64, rank as i64], factors);
    let a_t_data = transpose_row_major(factors, n_items, rank);
    let a_t = gb.add_f32_tensor("elsa_a_t", &[rank as i64, n_items as i64], &a_t_data);

    let h = gb.matmul("user_history", &a);
    let recon = gb.matmul(&h, &a_t);
    gb.add_node("Sub", &[&recon, "user_history"], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    let rank_s = rank.to_string();
    Ok(gb.finish(&[("model_type", "elsa"), ("n_items", &n_items_s), ("rank", &rank_s)]))
}

/// Export a **SANSA** model (dense materialized `W1`, `W2`, and `diag_inv`):
/// `score(x) = -(x @ W1 @ W2) * diag_inv + x`.
pub fn export_sansa_onnx(
    w1: &[f32],
    w2: &[f32],
    diag_inv: &[f32],
    n_items: usize,
    external_location: Option<&str>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if w1.len() != n_items * n_items || w2.len() != n_items * n_items || diag_inv.len() != n_items {
        return Err(Error::InvalidShape("SANSA matrix shape mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_sansa");
    if let Some(loc) = external_location {
        gb = gb.with_external_data(loc, DEFAULT_EXTERNAL_THRESHOLD_BYTES);
    }
    gb.add_input(
        "user_history",
        DataType::Float,
        &[Dim::sym("batch"), Dim::fixed(n_items)],
    );
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let neg_d: Vec<f32> = diag_inv.iter().map(|&v| -v).collect();
    let w1_t = gb.add_f32_tensor("sansa_w1", &[n_items as i64, n_items as i64], w1);
    let w2_t = gb.add_f32_tensor("sansa_w2", &[n_items as i64, n_items as i64], w2);
    let d_t = gb.add_f32_tensor("sansa_neg_diag_inv", &[n_items as i64], &neg_d);

    let h = gb.matmul("user_history", &w1_t);
    let z = gb.matmul(&h, &w2_t);
    let scaled = gb.mul(&z, &d_t);
    gb.add_node("Add", &[&scaled, "user_history"], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    Ok(gb.finish(&[("model_type", "sansa"), ("n_items", &n_items_s)]))
}

/// Export a **GFCF** model: `score(x) = ((x * d) @ (alpha * A^T A + (1 - alpha) * V_k V_k^T)) / d`.
#[allow(clippy::too_many_arguments)]
pub fn export_gfcf_onnx(
    item_norm: &[f32],
    a_norm_dense: Option<&[f32]>,
    n_users: usize,
    v_k: Option<&[f32]>,
    n_factors: usize,
    alpha: f32,
    n_items: usize,
    external_location: Option<&str>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if item_norm.len() != n_items {
        return Err(Error::InvalidShape("GFCF item_norm length mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_gfcf");
    if let Some(loc) = external_location {
        gb = gb.with_external_data(loc, DEFAULT_EXTERNAL_THRESHOLD_BYTES);
    }
    gb.add_input(
        "user_history",
        DataType::Float,
        &[Dim::sym("batch"), Dim::fixed(n_items)],
    );
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let d_t = gb.add_f32_tensor("item_norm", &[n_items as i64], item_norm);
    let inv_d_data: Vec<f32> = item_norm.iter().map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 }).collect();
    let inv_d_t = gb.add_f32_tensor("inv_item_norm", &[n_items as i64], &inv_d_data);

    let x_tilde = gb.mul("user_history", &d_t);
    let mut accum: Option<String> = None;

    if alpha > 0.0
        && let Some(a_data) = a_norm_dense
    {
        if a_data.len() != n_users * n_items {
            return Err(Error::InvalidShape("GFCF a_norm shape mismatch".into()));
        }
        let a_t_data = transpose_row_major(a_data, n_users, n_items);
        let a_t = gb.add_f32_tensor("a_norm_t", &[n_items as i64, n_users as i64], &a_t_data);
        let a = gb.add_f32_tensor("a_norm", &[n_users as i64, n_items as i64], a_data);
        let alpha_s = gb.add_f32_scalar("alpha", alpha);
        let h = gb.matmul(&x_tilde, &a_t);
        let y = gb.matmul(&h, &a);
        let scaled = gb.mul(&y, &alpha_s);
        accum = Some(scaled);
    }

    let beta = 1.0 - alpha;
    if beta > 0.0
        && n_factors > 0
        && let Some(vk_data) = v_k
    {
        if vk_data.len() != n_items * n_factors {
            return Err(Error::InvalidShape("GFCF v_k shape mismatch".into()));
        }
        let vk_t_data = transpose_row_major(vk_data, n_items, n_factors);
        let vk = gb.add_f32_tensor("v_k", &[n_items as i64, n_factors as i64], vk_data);
        let vk_t = gb.add_f32_tensor("v_k_t", &[n_factors as i64, n_items as i64], &vk_t_data);
        let beta_s = gb.add_f32_scalar("beta", beta);
        let z = gb.matmul(&x_tilde, &vk);
        let y = gb.matmul(&z, &vk_t);
        let scaled = gb.mul(&y, &beta_s);
        accum = Some(match accum {
            Some(prev) => gb.add(&prev, &scaled),
            None => scaled,
        });
    }

    let sum = accum.unwrap_or_else(|| {
        let zero = gb.add_f32_scalar("zero", 0.0);
        gb.mul(&x_tilde, &zero)
    });
    gb.add_node("Mul", &[&sum, &inv_d_t], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    Ok(gb.finish(&[("model_type", "gfcf"), ("n_items", &n_items_s)]))
}

/// Export a **Factorization Machine (`FM`)** model:
/// `proba = sigmoid(w0 + x @ w + 0.5 * sum((x @ V)^2 - x^2 @ V^2))`.
pub fn export_fm_onnx(w0: f32, w: &[f32], v: &[f32], n_features: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if w.len() != n_features || v.len() != n_features * k {
        return Err(Error::InvalidShape("FM weight/factor shape mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_fm");
    gb.add_input("x", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_features)]);
    gb.add_output("proba", DataType::Float, &[Dim::sym("batch"), Dim::fixed(1)]);

    let w0_t = gb.add_f32_scalar("w0", w0);
    let w_t = gb.add_f32_tensor("w", &[n_features as i64, 1], w);
    let v_t = gb.add_f32_tensor("v", &[n_features as i64, k as i64], v);
    let v_sq_data: Vec<f32> = v.iter().map(|&x| x * x).collect();
    let v_sq_t = gb.add_f32_tensor("v_sq", &[n_features as i64, k as i64], &v_sq_data);
    let half = gb.add_f32_scalar("half", 0.5);

    let xw = gb.matmul("x", &w_t);
    let lin = gb.add(&xw, &w0_t);

    let vx = gb.matmul("x", &v_t);
    let sum_sq = gb.mul(&vx, &vx);
    let x_sq = gb.mul("x", "x");
    let sq_sum = gb.matmul(&x_sq, &v_sq_t);
    let diff = gb.sub(&sum_sq, &sq_sum);
    let rsum = gb.reduce_sum(&diff, &[1], true);
    let cross = gb.mul(&half, &rsum);

    let logit = gb.add(&lin, &cross);
    gb.add_node("Sigmoid", &[&logit], &["proba"], &[]);

    let nf_s = n_features.to_string();
    Ok(gb.finish(&[("model_type", "fm"), ("n_features", &nf_s)]))
}

/// Export an **FPMC** model: `score(u, l) = V_UI[u] @ V_IU^T + V_LI[l] @ V_IL^T`.
#[allow(clippy::too_many_arguments)]
pub fn export_fpmc_onnx(
    v_ui: &[f32],
    v_iu: &[f32],
    v_il: &[f32],
    v_li: &[f32],
    n_users: usize,
    n_items: usize,
    factors: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if v_ui.len() != n_users * factors
        || v_iu.len() != n_items * factors
        || v_il.len() != n_items * factors
        || v_li.len() != n_items * factors
    {
        return Err(Error::InvalidShape("FPMC factor shape mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_fpmc");
    gb.add_input("user_ids", DataType::Int64, &[Dim::sym("batch")]);
    gb.add_input("last_item_ids", DataType::Int64, &[Dim::sym("batch")]);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let vui_t = gb.add_f32_tensor("v_ui", &[n_users as i64, factors as i64], v_ui);
    let viu_t_data = transpose_row_major(v_iu, n_items, factors);
    let viu_t = gb.add_f32_tensor("v_iu_t", &[factors as i64, n_items as i64], &viu_t_data);
    let vli_t = gb.add_f32_tensor("v_li", &[n_items as i64, factors as i64], v_li);
    let vil_t_data = transpose_row_major(v_il, n_items, factors);
    let vil_t = gb.add_f32_tensor("v_il_t", &[factors as i64, n_items as i64], &vil_t_data);

    let u_vec = gb.gather(&vui_t, "user_ids", 0);
    let mf_score = gb.matmul(&u_vec, &viu_t);
    let l_vec = gb.gather(&vli_t, "last_item_ids", 0);
    let mc_score = gb.matmul(&l_vec, &vil_t);
    gb.add_node("Add", &[&mf_score, &mc_score], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    Ok(gb.finish(&[("model_type", "fpmc"), ("n_items", &n_items_s)]))
}

/// Export a **PCA / IncrementalPCA** transform: `Z = (X - mean) @ components^T`.
pub fn export_pca_onnx(
    mean: &[f32],
    components: &[f32],
    n_components: usize,
    n_features: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if mean.len() != n_features || components.len() != n_components * n_features {
        return Err(Error::InvalidShape("PCA mean/components shape mismatch".into()));
    }
    let mut gb = GraphBuilder::new("rusket_pca");
    gb.add_input("x", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_features)]);
    gb.add_output(
        "projected",
        DataType::Float,
        &[Dim::sym("batch"), Dim::fixed(n_components)],
    );

    let m_t = gb.add_f32_tensor("mean", &[n_features as i64], mean);
    let ct_data = transpose_row_major(components, n_components, n_features);
    let ct = gb.add_f32_tensor("components_t", &[n_features as i64, n_components as i64], &ct_data);

    let centered = gb.sub("x", &m_t);
    gb.add_node("MatMul", &[&centered, &ct], &["projected"], &[]);

    let nc_s = n_components.to_string();
    let nf_s = n_features.to_string();
    Ok(gb.finish(&[("model_type", "pca"), ("n_components", &nc_s), ("n_features", &nf_s)]))
}
