//! ONNX opset-17 exporters for sequential models (`GRU4Rec`, `SASRec`, `BERT4Rec`).

use crate::error::Result;
use crate::onnx::builder::GraphBuilder;
use crate::onnx::proto::{DataType, Dim, attr_int};
use crate::sequential::gru4rec::{Gru4RecInt8Weights, QuantizedMatrixI8, SPECIAL_TOKENS};
use crate::sequential::transformer::{Activation, LN_EPS, TransformerBlock};
use crate::sequential::{Bert4RecModel, Gru4RecModel, SasRecModel};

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

fn transpose_row_major_i8(data: &[i8], rows: usize, cols: usize) -> Vec<i8> {
    let mut out = vec![0i8; rows * cols];
    for r in 0..rows {
        let src = &data[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c * rows + r] = src[c];
        }
    }
    out
}

#[cfg(feature = "sequential")]
fn build_gru4rec_common_inputs_and_h0(gb: &mut GraphBuilder, model: &Gru4RecModel) -> (String, String, usize, usize) {
    let d = model.factors();
    let n_users = model.n_users();
    let n_slots = model.n_context_slots();
    let slot_sizes = model.context_slot_sizes();

    gb.add_input("tokens", DataType::Int64, &[Dim::sym("seq_len"), Dim::sym("batch")]);
    gb.add_input("sequence_lens", DataType::Int32, &[Dim::sym("batch")]);
    gb.add_input("user_ids", DataType::Int64, &[Dim::sym("batch")]);
    if n_slots == 1 {
        gb.add_input("context_ids", DataType::Int64, &[Dim::sym("batch")]);
    } else {
        gb.add_input(
            "context_ids",
            DataType::Int64,
            &[Dim::sym("batch"), Dim::fixed(n_slots)],
        );
    }

    let ue = gb.add_f32_tensor("user_emb", &[(n_users + 1) as i64, d as i64], model.user_embeddings());
    let u_vec = gb.gather(&ue, "user_ids", 0);

    let mut h0_2d = u_vec;
    if n_slots == 1 {
        let ce = gb.add_f32_tensor(
            "context_emb",
            &[(slot_sizes[0] + 1) as i64, d as i64],
            model.context_embeddings(),
        );
        let c_vec = gb.gather(&ce, "context_ids", 0);
        h0_2d = gb.add(&h0_2d, &c_vec);
    } else {
        for (slot, &nk) in slot_sizes.iter().enumerate() {
            let name = if slot == 0 {
                "context_emb".to_owned()
            } else {
                format!("context_emb_{slot}")
            };
            let tbl = model.context_slot_embeddings(slot).unwrap_or(&[]);
            let ce = gb.add_f32_tensor(&name, &[(nk + 1) as i64, d as i64], tbl);
            let idx_name = format!("ctx_slot_idx_{slot}");
            let slot_idx = gb.add_i64_tensor(&idx_name, &[], &[slot as i64]);
            let slot_ids = gb.gather("context_ids", &slot_idx, 1);
            let c_vec = gb.gather(&ce, &slot_ids, 0);
            h0_2d = gb.add(&h0_2d, &c_vec);
        }
    }
    let h0 = gb.unsqueeze(&h0_2d, &[0]);
    (h0, "context_ids".to_owned(), n_slots, model.n_aux_tokens())
}

#[cfg(feature = "sequential")]
fn emit_gru4rec_eos_head(gb: &mut GraphBuilder, h_last: &str, model: &Gru4RecModel, d: usize) {
    if let Some((w_eos, b_eos)) = model.eos_weights() {
        gb.add_output("end_prob", DataType::Float, &[Dim::sym("batch")]);
        let w_eos_t = gb.add_f32_tensor("w_eos", &[d as i64, 1], w_eos);
        let b_eos_t = gb.add_f32_tensor("b_eos", &[1], &[b_eos]);
        let eos_mm = gb.matmul(h_last, &w_eos_t);
        let eos_logit = gb.add(&eos_mm, &b_eos_t);
        let eos_sig = gb.sigmoid(&eos_logit);
        let sq_axes = gb.add_i64_tensor("eos_sq_axes", &[1], &[1]);
        gb.add_node("Squeeze", &[&eos_sig, &sq_axes], &["end_prob"], &[]);
    }
}

/// Export a fitted [`Gru4RecModel`] to ONNX opset 17 (FP32 weights).
///
/// Exact match to `gru4rec`:
/// - `linear_before_reset = 1`
/// - ONNX gate order `[z, r, h]` (reordered from Rust's `[r, z, n]`)
/// - `h_0 = user_emb[user_ids] + sum_k context_emb_k[context_ids_k]`
/// - Input embedding table covers `PAD/BOS/UNK` + target items + auxiliary tokens.
/// - Output projection uses only catalog rows `item_emb[SPECIAL_TOKENS..SPECIAL_TOKENS + n_items]`.
///
/// Inputs:
/// - `tokens: int64 [seq_len, batch]` (caller provides `[BOS=1, tok_0 + 3, ...]` truncated to the last `max_seq` items)
/// - `sequence_lens: int32 [batch]`
/// - `user_ids: int64 [batch]` (`0` for unknown)
/// - `context_ids: int64 [batch]` when `n_context_slots == 1`, else `int64 [batch, n_context_slots]`
///
/// Outputs:
/// - `scores: float32 [batch, n_items]`
/// - `end_prob: float32 [batch]` (only when `model.has_eos_head()`)
#[cfg(feature = "sequential")]
pub fn export_gru4rec_onnx(model: &Gru4RecModel) -> Result<(Vec<u8>, Vec<u8>)> {
    let d = model.factors();
    let n_items = model.n_items();
    let n_aux = model.n_aux_tokens();
    let n_vocab = n_items + n_aux;

    let (w_ir, w_iz, w_in, w_hr, w_hz, w_hn, b_ir, b_iz, b_in, b_hr, b_hz, b_hn) = model.gru_weights();

    // ONNX GRU expects gate order [z, r, h].
    let mut w_onnx = Vec::with_capacity(3 * d * d);
    w_onnx.extend_from_slice(w_iz);
    w_onnx.extend_from_slice(w_ir);
    w_onnx.extend_from_slice(w_in);

    let mut r_onnx = Vec::with_capacity(3 * d * d);
    r_onnx.extend_from_slice(w_hz);
    r_onnx.extend_from_slice(w_hr);
    r_onnx.extend_from_slice(w_hn);

    let mut b_onnx = Vec::with_capacity(6 * d);
    b_onnx.extend_from_slice(b_iz);
    b_onnx.extend_from_slice(b_ir);
    b_onnx.extend_from_slice(b_in);
    b_onnx.extend_from_slice(b_hz);
    b_onnx.extend_from_slice(b_hr);
    b_onnx.extend_from_slice(b_hn);

    let mut gb = GraphBuilder::new("rusket_gru4rec");
    let (h0, _ctx_name, n_slots, _) = build_gru4rec_common_inputs_and_h0(&mut gb, model);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let item_emb_all = model.item_embeddings();
    let ie = gb.add_f32_tensor("item_emb", &[(n_vocab + SPECIAL_TOKENS) as i64, d as i64], item_emb_all);
    let w_t = gb.add_f32_tensor("gru_w", &[1, (3 * d) as i64, d as i64], &w_onnx);
    let r_t = gb.add_f32_tensor("gru_r", &[1, (3 * d) as i64, d as i64], &r_onnx);
    let b_t = gb.add_f32_tensor("gru_b", &[1, (6 * d) as i64], &b_onnx);

    let catalog_end = (SPECIAL_TOKENS + n_items) * d;
    let catalog_emb = &item_emb_all[SPECIAL_TOKENS * d..catalog_end];
    let cat_t_data = transpose_row_major(catalog_emb, n_items, d);
    let cat_t = gb.add_f32_tensor("catalog_emb_t", &[d as i64, n_items as i64], &cat_t_data);

    let x = gb.gather(&ie, "tokens", 0);
    let (_y, y_h) = gb.gru(&x, &w_t, &r_t, &b_t, "sequence_lens", &h0, d);
    let h_last = gb.squeeze(&y_h, &[0]);
    gb.add_node("MatMul", &[&h_last, &cat_t], &["scores"], &[]);
    emit_gru4rec_eos_head(&mut gb, &h_last, model, d);

    let n_items_s = n_items.to_string();
    let n_aux_s = n_aux.to_string();
    let d_s = d.to_string();
    let max_seq_s = model.max_seq().to_string();
    let n_slots_s = n_slots.to_string();
    let has_eos_s = if model.has_eos_head() { "true" } else { "false" };
    Ok(gb.finish(&[
        ("model_type", "gru4rec"),
        ("n_items", &n_items_s),
        ("n_aux_tokens", &n_aux_s),
        ("factors", &d_s),
        ("max_seq", &max_seq_s),
        ("n_context_slots", &n_slots_s),
        ("has_eos_head", has_eos_s),
        ("quantization", "fp32"),
    ]))
}

#[cfg(feature = "sequential")]
fn stack_three_i8_matrices(a: &QuantizedMatrixI8, b: &QuantizedMatrixI8, c: &QuantizedMatrixI8) -> (Vec<i8>, Vec<f32>) {
    let mut data = Vec::with_capacity(a.data.len() + b.data.len() + c.data.len());
    data.extend_from_slice(&a.data);
    data.extend_from_slice(&b.data);
    data.extend_from_slice(&c.data);
    let mut scales = Vec::with_capacity(a.scales.len() + b.scales.len() + c.scales.len());
    scales.extend_from_slice(&a.scales);
    scales.extend_from_slice(&b.scales);
    scales.extend_from_slice(&c.scales);
    (data, scales)
}

/// Export a fitted [`Gru4RecModel`] to ONNX opset 17 with symmetric per-row INT8 weights.
///
/// Uses `Cast(Int8 -> Float) * scale` dequantization so any standard ONNX Runtime CPU/GPU
/// provider executes the graph natively with 4x smaller weight storage for embeddings and
/// GRU matrices. Inputs and outputs match [`export_gru4rec_onnx`].
#[cfg(feature = "sequential")]
pub fn export_gru4rec_onnx_int8(model: &Gru4RecModel) -> Result<(Vec<u8>, Vec<u8>)> {
    let d = model.factors();
    let n_items = model.n_items();
    let n_aux = model.n_aux_tokens();
    let n_vocab = n_items + n_aux;
    let vocab_rows = n_vocab + SPECIAL_TOKENS;
    let q = model
        .int8_weights()
        .cloned()
        .unwrap_or_else(|| Gru4RecInt8Weights::from_model(model));

    // ONNX GRU expects gate order [z, r, h].
    let (w_data, w_scales) = stack_three_i8_matrices(&q.w_iz, &q.w_ir, &q.w_in);
    let (r_data, r_scales) = stack_three_i8_matrices(&q.w_hz, &q.w_hr, &q.w_hn);

    let (_, _, _, _, _, _, b_ir, b_iz, b_in, b_hr, b_hz, b_hn) = model.gru_weights();
    let mut b_onnx = Vec::with_capacity(6 * d);
    b_onnx.extend_from_slice(b_iz);
    b_onnx.extend_from_slice(b_ir);
    b_onnx.extend_from_slice(b_in);
    b_onnx.extend_from_slice(b_hz);
    b_onnx.extend_from_slice(b_hr);
    b_onnx.extend_from_slice(b_hn);

    let mut gb = GraphBuilder::new("rusket_gru4rec_int8");
    let (h0, _ctx_name, n_slots, _) = build_gru4rec_common_inputs_and_h0(&mut gb, model);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let ie_q = gb.add_i8_tensor("item_emb_q", &[vocab_rows as i64, d as i64], &q.item_emb.data);
    let ie_sc = gb.add_f32_tensor("item_emb_scale", &[vocab_rows as i64], &q.item_emb.scales);
    let w_q = gb.add_i8_tensor("gru_w_q", &[1, (3 * d) as i64, d as i64], &w_data);
    let w_sc = gb.add_f32_tensor("gru_w_scale", &[1, (3 * d) as i64, 1], &w_scales);
    let r_q = gb.add_i8_tensor("gru_r_q", &[1, (3 * d) as i64, d as i64], &r_data);
    let r_sc = gb.add_f32_tensor("gru_r_scale", &[1, (3 * d) as i64, 1], &r_scales);
    let b_t = gb.add_f32_tensor("gru_b", &[1, (6 * d) as i64], &b_onnx);

    let cat_start = SPECIAL_TOKENS * d;
    let cat_end = (SPECIAL_TOKENS + n_items) * d;
    let cat_t_q_data = transpose_row_major_i8(&q.item_emb.data[cat_start..cat_end], n_items, d);
    let cat_t_q = gb.add_i8_tensor("catalog_emb_t_q", &[d as i64, n_items as i64], &cat_t_q_data);
    let cat_sc = gb.add_f32_tensor(
        "catalog_emb_scale",
        &[1, n_items as i64],
        &q.item_emb.scales[SPECIAL_TOKENS..SPECIAL_TOKENS + n_items],
    );

    let x_q = gb.gather(&ie_q, "tokens", 0);
    let x_f = gb.cast(&x_q, DataType::Float);
    let x_sc_g = gb.gather(&ie_sc, "tokens", 0);
    let x_sc = gb.unsqueeze(&x_sc_g, &[-1]);
    let x = gb.mul(&x_f, &x_sc);

    let w_f_raw = gb.cast(&w_q, DataType::Float);
    let w_f = gb.mul(&w_f_raw, &w_sc);
    let r_f_raw = gb.cast(&r_q, DataType::Float);
    let r_f = gb.mul(&r_f_raw, &r_sc);

    let (_y, y_h) = gb.gru(&x, &w_f, &r_f, &b_t, "sequence_lens", &h0, d);
    let h_last = gb.squeeze(&y_h, &[0]);

    let cat_f_raw = gb.cast(&cat_t_q, DataType::Float);
    let cat_f = gb.mul(&cat_f_raw, &cat_sc);
    gb.add_node("MatMul", &[&h_last, &cat_f], &["scores"], &[]);
    emit_gru4rec_eos_head(&mut gb, &h_last, model, d);

    let n_items_s = n_items.to_string();
    let n_aux_s = n_aux.to_string();
    let d_s = d.to_string();
    let max_seq_s = model.max_seq().to_string();
    let n_slots_s = n_slots.to_string();
    let has_eos_s = if model.has_eos_head() { "true" } else { "false" };
    Ok(gb.finish(&[
        ("model_type", "gru4rec"),
        ("n_items", &n_items_s),
        ("n_aux_tokens", &n_aux_s),
        ("factors", &d_s),
        ("max_seq", &max_seq_s),
        ("n_context_slots", &n_slots_s),
        ("has_eos_head", has_eos_s),
        ("quantization", "int8"),
    ]))
}

#[cfg(feature = "sequential")]
fn emit_transformer_block(gb: &mut GraphBuilder, x: &str, blk: &TransformerBlock, causal: bool, idx: usize) -> String {
    let d = blk.d_model;
    let h = blk.n_heads;
    let dh = d / h;
    let pfx = format!("blk{idx}");

    // 1. Pre-LN self-attention
    let ln1_g = gb.add_f32_tensor(&format!("{pfx}_ln1_g"), &[d as i64], &blk.ln1.gamma);
    let ln1_b = gb.add_f32_tensor(&format!("{pfx}_ln1_b"), &[d as i64], &blk.ln1.beta);
    let xn = gb.layer_norm(x, &ln1_g, &ln1_b, LN_EPS);

    // w_q/w_k/w_v/w_o are already stored in (d_model, d_model) layout matching n1 @ W.
    let wq = gb.add_f32_tensor(&format!("{pfx}_wq"), &[d as i64, d as i64], &blk.w_q);
    let wk = gb.add_f32_tensor(&format!("{pfx}_wk"), &[d as i64, d as i64], &blk.w_k);
    let wv = gb.add_f32_tensor(&format!("{pfx}_wv"), &[d as i64, d as i64], &blk.w_v);
    let wo = gb.add_f32_tensor(&format!("{pfx}_wo"), &[d as i64, d as i64], &blk.w_o);

    let q = gb.matmul(&xn, &wq);
    let k = gb.matmul(&xn, &wk);
    let v = gb.matmul(&xn, &wv);

    // Reshape [B, T, d] -> [B, T, H, dh] -> [B, H, T, dh]
    let shape_4d = gb.add_i64_tensor(&format!("{pfx}_shape4d"), &[4], &[0, 0, h as i64, dh as i64]);
    let shape_3d = gb.add_i64_tensor(&format!("{pfx}_shape3d"), &[3], &[0, 0, d as i64]);

    let q_r = gb.reshape(&q, &shape_4d);
    let q4 = gb.transpose(&q_r, &[0, 2, 1, 3]);
    let k_r = gb.reshape(&k, &shape_4d);
    let k4 = gb.transpose(&k_r, &[0, 2, 1, 3]);
    let v_r = gb.reshape(&v, &shape_4d);
    let v4 = gb.transpose(&v_r, &[0, 2, 1, 3]);

    let k4_t = gb.transpose(&k4, &[0, 1, 3, 2]);
    let mut scores = gb.matmul(&q4, &k4_t);
    let scale = gb.add_f32_scalar(&format!("{pfx}_scale"), 1.0 / (dh as f32).sqrt());
    scores = gb.mul(&scores, &scale);

    if causal {
        // Dynamic causal upper-triangular mask: 0 for j <= i, -1e9 for j > i.
        let zero_i64 = gb.add_i64_tensor(&format!("{pfx}_z0"), &[], &[0]);
        let one_i64 = gb.add_i64_tensor(&format!("{pfx}_o1"), &[], &[1]);
        let neg_inf = gb.add_f32_scalar(&format!("{pfx}_neginf"), -1e9);

        let shape_x = gb.fresh(&format!("{pfx}_shpx"));
        gb.add_node("Shape", &[x], &[&shape_x], &[]);
        let t_len = gb.fresh(&format!("{pfx}_tlen"));
        gb.add_node("Gather", &[&shape_x, &one_i64], &[&t_len], &[attr_int("axis", 0)]);

        let pos = gb.fresh(&format!("{pfx}_pos"));
        gb.add_node("Range", &[&zero_i64, &t_len, &one_i64], &[&pos], &[]);
        let row_idx = gb.unsqueeze(&pos, &[1]); // [T, 1]
        let col_idx = gb.unsqueeze(&pos, &[0]); // [1, T]
        let upper = gb.fresh(&format!("{pfx}_upper"));
        gb.add_node("Greater", &[&col_idx, &row_idx], &[&upper], &[]);
        let upper_f = gb.fresh(&format!("{pfx}_upper_f"));
        gb.add_node(
            "Cast",
            &[&upper],
            &[&upper_f],
            &[attr_int("to", DataType::Float as i64)],
        );
        let mask_bias = gb.mul(&upper_f, &neg_inf); // [T, T]
        scores = gb.add(&scores, &mask_bias);
    }

    let probs = gb.softmax(&scores, -1);
    let ctx4 = gb.matmul(&probs, &v4);
    let ctx_t = gb.transpose(&ctx4, &[0, 2, 1, 3]);
    let ctx = gb.reshape(&ctx_t, &shape_3d);
    let attn_out = gb.matmul(&ctx, &wo);
    let h1 = gb.add(x, &attn_out);

    // 2. Pre-LN FFN
    let ln2_g = gb.add_f32_tensor(&format!("{pfx}_ln2_g"), &[d as i64], &blk.ln2.gamma);
    let ln2_b = gb.add_f32_tensor(&format!("{pfx}_ln2_b"), &[d as i64], &blk.ln2.beta);
    let h1n = gb.layer_norm(&h1, &ln2_g, &ln2_b, LN_EPS);

    let d_ff = blk.d_ff;
    // w1 is (d_model, d_ff), w2 is (d_ff, d_model) — already in MatMul layout.
    let w1 = gb.add_f32_tensor(&format!("{pfx}_w1"), &[d as i64, d_ff as i64], &blk.w1);
    let b1 = gb.add_f32_tensor(&format!("{pfx}_b1"), &[d_ff as i64], &blk.b1);
    let w2 = gb.add_f32_tensor(&format!("{pfx}_w2"), &[d_ff as i64, d as i64], &blk.w2);
    let b2 = gb.add_f32_tensor(&format!("{pfx}_b2"), &[d as i64], &blk.b2);

    let ffn_mm1 = gb.matmul(&h1n, &w1);
    let ffn_lin = gb.add(&ffn_mm1, &b1);
    let ffn_act = match blk.activation {
        Activation::Relu => gb.relu(&ffn_lin),
        Activation::Gelu => gb.gelu_tanh(&ffn_lin),
    };
    let ffn_mm2 = gb.matmul(&ffn_act, &w2);
    let ffn_out = gb.add(&ffn_mm2, &b2);
    gb.add(&h1, &ffn_out)
}

#[cfg(feature = "sequential")]
fn emit_recency_pos_emb(gb: &mut GraphBuilder, x_emb: &str, pos_emb_data: &[f32], max_seq: usize, d: usize) -> String {
    let pe = gb.add_f32_tensor("pos_emb", &[max_seq as i64, d as i64], pos_emb_data);
    let zero_i64 = gb.add_i64_tensor("pos_z0", &[], &[0]);
    let one_i64 = gb.add_i64_tensor("pos_o1", &[], &[1]);

    let shp = gb.fresh("inp_shape");
    gb.add_node("Shape", &[x_emb], &[&shp], &[]);
    let t_len = gb.fresh("inp_tlen");
    gb.add_node("Gather", &[&shp, &one_i64], &[&t_len], &[attr_int("axis", 0)]);

    let range_t = gb.fresh("pos_range");
    gb.add_node("Range", &[&zero_i64, &t_len, &one_i64], &[&range_t], &[]);
    let last_idx = gb.sub(&t_len, &one_i64);
    let rev_idx = gb.sub(&last_idx, &range_t);
    let pos_vecs = gb.gather(&pe, &rev_idx, 0); // [T, d]
    gb.add(x_emb, &pos_vecs)
}

#[cfg(feature = "sequential")]
fn emit_last_token_scores(
    gb: &mut GraphBuilder,
    hidden: &str,
    final_ln_gamma: &[f32],
    final_ln_beta: &[f32],
    catalog_emb: &[f32],
    n_items: usize,
    d: usize,
) -> String {
    let neg_one = gb.add_i64_tensor("last_idx", &[], &[-1]);
    let h_last = gb.fresh("h_last");
    gb.add_node("Gather", &[hidden, &neg_one], &[&h_last], &[attr_int("axis", 1)]);

    let fln_g = gb.add_f32_tensor("final_ln_g", &[d as i64], final_ln_gamma);
    let fln_b = gb.add_f32_tensor("final_ln_b", &[d as i64], final_ln_beta);
    let hn = gb.layer_norm(&h_last, &fln_g, &fln_b, LN_EPS);

    let cat_t_data = transpose_row_major(catalog_emb, n_items, d);
    let cat_t = gb.add_f32_tensor("catalog_emb_t", &[d as i64, n_items as i64], &cat_t_data);
    gb.matmul(&hn, &cat_t)
}

/// Export a fitted [`SasRecModel`] (gSASRec) to ONNX opset 17.
///
/// Input: `item_ids: int64 [batch, seq_len]` (0-based catalog IDs, `1 <= seq_len <= max_seq`).
/// Output: `scores: float32 [batch, n_items]`.
#[cfg(feature = "sequential")]
pub fn export_sasrec_onnx(model: &SasRecModel) -> Result<(Vec<u8>, Vec<u8>)> {
    if model.max_time_steps() > 0 {
        return Err(crate::error::Error::InvalidParameter(
            "ONNX export does not yet support time_aware SASRec models (max_time_steps > 0).".into(),
        ));
    }
    let d = model.factors();
    let n_items = model.n_items();
    let max_seq = model.max_seq();

    let mut gb = GraphBuilder::new("rusket_sasrec");
    gb.add_input("item_ids", DataType::Int64, &[Dim::sym("batch"), Dim::sym("seq_len")]);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let ie = gb.add_f32_tensor("item_emb", &[n_items as i64, d as i64], model.item_embeddings());
    let x_raw = gb.gather(&ie, "item_ids", 0);
    let mut h = emit_recency_pos_emb(&mut gb, &x_raw, model.position_embeddings(), max_seq, d);

    for (idx, blk) in model.layers().iter().enumerate() {
        h = emit_transformer_block(&mut gb, &h, blk, true, idx);
    }

    let scores = emit_last_token_scores(
        &mut gb,
        &h,
        &model.final_ln().gamma,
        &model.final_ln().beta,
        model.item_embeddings(),
        n_items,
        d,
    );
    gb.add_node("Identity", &[&scores], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    let max_seq_s = max_seq.to_string();
    Ok(gb.finish(&[
        ("model_type", "sasrec"),
        ("n_items", &n_items_s),
        ("max_seq", &max_seq_s),
    ]))
}

/// Export a fitted [`Bert4RecModel`] (Cloze bidirectional Transformer) to ONNX opset 17.
///
/// Input: `item_ids: int64 [batch, seq_len]` (0-based catalog IDs, with `[MASK] = n_items` at last position).
/// Output: `scores: float32 [batch, n_items]`.
#[cfg(feature = "sequential")]
pub fn export_bert4rec_onnx(model: &Bert4RecModel) -> Result<(Vec<u8>, Vec<u8>)> {
    let d = model.factors();
    let n_items = model.n_items();
    let max_seq = model.max_seq();

    let mut gb = GraphBuilder::new("rusket_bert4rec");
    gb.add_input("item_ids", DataType::Int64, &[Dim::sym("batch"), Dim::sym("seq_len")]);
    gb.add_output("scores", DataType::Float, &[Dim::sym("batch"), Dim::fixed(n_items)]);

    let item_emb_all = model.item_embeddings();
    let ie = gb.add_f32_tensor("item_emb", &[(n_items + 1) as i64, d as i64], item_emb_all);
    let x_raw = gb.gather(&ie, "item_ids", 0);
    let mut h = emit_recency_pos_emb(&mut gb, &x_raw, model.position_embeddings(), max_seq, d);

    for (idx, blk) in model.layers().iter().enumerate() {
        h = emit_transformer_block(&mut gb, &h, blk, false, idx);
    }

    let catalog_emb = &item_emb_all[..n_items * d];
    let scores = emit_last_token_scores(
        &mut gb,
        &h,
        &model.final_ln().gamma,
        &model.final_ln().beta,
        catalog_emb,
        n_items,
        d,
    );
    gb.add_node("Identity", &[&scores], &["scores"], &[]);

    let n_items_s = n_items.to_string();
    let max_seq_s = max_seq.to_string();
    Ok(gb.finish(&[
        ("model_type", "bert4rec"),
        ("n_items", &n_items_s),
        ("max_seq", &max_seq_s),
    ]))
}
