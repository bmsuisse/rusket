//! Portable `.rusket` safetensors serialization for [`Gru4RecModel`].

use std::borrow::Cow;
use std::path::Path;

use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::sequential::gru4rec::{Gru4RecInt8Weights, Gru4RecModel, QuantizedMatrixI8, SPECIAL_TOKENS};

use super::{
    FORMAT_VERSION, deserialize_tensors, encode_f32_le, encode_i8, ensure_finite_f32, has_tensor, make_view,
    read_f32_tensor, read_i8_tensor, read_manifest_and_tensors, validate_header, write_bundle,
};

const MODEL_TYPE: &str = "gru4rec";
const INT8_NAMES: [&str; 7] = ["item_emb", "w_ir", "w_iz", "w_in", "w_hr", "w_hz", "w_hn"];

/// Metadata stored in `manifest.json` for a serialized [`Gru4RecModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gru4RecManifest {
    /// Format version (currently [`FORMAT_VERSION`]).
    pub format_version: u32,
    /// Producer library version.
    pub producer_version: String,
    /// Canonical model type identifier (`"gru4rec"`).
    pub model_type: String,
    /// Number of target catalog items.
    pub n_items: usize,
    /// Number of non-target auxiliary input tokens.
    #[serde(default)]
    pub n_aux_tokens: usize,
    /// Number of known users (row 0 is reserved for unknown).
    pub n_users: usize,
    /// Number of slot-0 context buckets (row 0 is reserved for default/missing).
    pub n_contexts: usize,
    /// Cardinalities of additional context slots `1..K`.
    #[serde(default)]
    pub extra_n_contexts: Vec<usize>,
    /// Latent embedding and GRU hidden dimensionality.
    pub factors: usize,
    /// Maximum input prefix length.
    pub max_seq: usize,
    /// Whether a binary EOS stop-probability head is present.
    #[serde(default)]
    pub predict_end: bool,
    /// Binary EOS head bias term.
    #[serde(default)]
    pub b_eos: f32,
    /// Whether INT8 quantized inference weights are active.
    #[serde(default)]
    pub quantized_int8: bool,
}

type EncodedTensor<'a> = (String, Dtype, Vec<usize>, Cow<'a, [u8]>);

fn push_f32<'a>(out: &mut Vec<EncodedTensor<'a>>, name: String, shape: Vec<usize>, values: &'a [f32]) {
    out.push((name, Dtype::F32, shape, encode_f32_le(values)));
}

fn push_int8<'a>(out: &mut Vec<EncodedTensor<'a>>, name: &str, mat: &'a QuantizedMatrixI8) {
    out.push((
        format!("int8.{name}.data"),
        Dtype::I8,
        vec![mat.rows, mat.cols],
        encode_i8(&mat.data),
    ));
    out.push((
        format!("int8.{name}.scales"),
        Dtype::F32,
        vec![mat.rows],
        encode_f32_le(&mat.scales),
    ));
}

fn read_finite_f32(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let vals = read_f32_tensor(st, name, shape)?;
    ensure_finite_f32(name, &vals)?;
    Ok(vals)
}

fn read_int8_matrix(st: &SafeTensors<'_>, name: &str, rows: usize, cols: usize) -> Result<QuantizedMatrixI8> {
    let data_name = format!("int8.{name}.data");
    let scales_name = format!("int8.{name}.scales");
    let data = read_i8_tensor(st, &data_name, &[rows, cols])?;
    let scales = read_finite_f32(st, &scales_name, &[rows])?;
    if scales.iter().any(|&s| s < 0.0) {
        return Err(Error::InvalidModel(format!(
            "tensor '{scales_name}' scales must be non-negative"
        )));
    }
    Ok(QuantizedMatrixI8 {
        rows,
        cols,
        data,
        scales,
    })
}

/// Save a fitted [`Gru4RecModel`] to a portable `.rusket` directory.
pub fn save_gru4rec_model(model: &Gru4RecModel, dir: impl AsRef<Path>) -> Result<()> {
    model.validate().map_err(Error::InvalidModel)?;

    let d = model.factors();
    let n_items = model.n_items();
    let n_aux_tokens = model.n_aux_tokens();
    let n_users = model.n_users();
    let n_contexts = model.n_contexts();
    let extra_n_contexts = model.extra_n_contexts();
    let predict_end = model.predict_end();
    let vocab_rows = SPECIAL_TOKENS
        .checked_add(n_items)
        .and_then(|v| v.checked_add(n_aux_tokens))
        .ok_or_else(|| Error::InvalidModel("vocab_rows overflow".into()))?;
    let b_eos = model.eos_weights().map_or(0.0, |(_, b)| b);
    let int8_weights = model.int8_weights();

    let manifest = Gru4RecManifest {
        format_version: FORMAT_VERSION,
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_type: MODEL_TYPE.to_owned(),
        n_items,
        n_aux_tokens,
        n_users,
        n_contexts,
        extra_n_contexts: extra_n_contexts.to_vec(),
        factors: d,
        max_seq: model.max_seq(),
        predict_end,
        b_eos,
        quantized_int8: int8_weights.is_some(),
    };

    let (w_ir, w_iz, w_in, w_hr, w_hz, w_hn, b_ir, b_iz, b_in, b_hr, b_hz, b_hn) = model.gru_weights();
    let mut encoded: Vec<EncodedTensor<'_>> = Vec::with_capacity(
        15 + extra_n_contexts.len() + usize::from(predict_end) + if int8_weights.is_some() { 14 } else { 0 },
    );

    push_f32(
        &mut encoded,
        "item_emb".to_owned(),
        vec![vocab_rows, d],
        model.item_embeddings(),
    );
    push_f32(
        &mut encoded,
        "user_emb".to_owned(),
        vec![n_users + 1, d],
        model.user_embeddings(),
    );
    push_f32(
        &mut encoded,
        "context_emb".to_owned(),
        vec![n_contexts + 1, d],
        model.context_embeddings(),
    );
    for (s, (&nk, tbl)) in extra_n_contexts
        .iter()
        .zip(model.extra_context_embeddings())
        .enumerate()
    {
        push_f32(&mut encoded, format!("extra_context_emb_{s}"), vec![nk + 1, d], tbl);
    }
    for (name, buf) in [
        ("w_ir", w_ir),
        ("w_iz", w_iz),
        ("w_in", w_in),
        ("w_hr", w_hr),
        ("w_hz", w_hz),
        ("w_hn", w_hn),
    ] {
        push_f32(&mut encoded, name.to_owned(), vec![d, d], buf);
    }
    for (name, buf) in [
        ("b_ir", b_ir),
        ("b_iz", b_iz),
        ("b_in", b_in),
        ("b_hr", b_hr),
        ("b_hz", b_hz),
        ("b_hn", b_hn),
    ] {
        push_f32(&mut encoded, name.to_owned(), vec![d], buf);
    }
    if predict_end && let Some((w_eos, _)) = model.eos_weights() {
        push_f32(&mut encoded, "w_eos".to_owned(), vec![d], w_eos);
    }
    if let Some(q) = int8_weights {
        for (name, mat) in [
            ("item_emb", &q.item_emb),
            ("w_ir", &q.w_ir),
            ("w_iz", &q.w_iz),
            ("w_in", &q.w_in),
            ("w_hr", &q.w_hr),
            ("w_hz", &q.w_hz),
            ("w_hn", &q.w_hn),
        ] {
            push_int8(&mut encoded, name, mat);
        }
    }

    let tensors = encoded
        .iter()
        .map(|(name, dtype, shape, bytes)| Ok((name.clone(), make_view(*dtype, shape.clone(), bytes.as_ref())?)))
        .collect::<Result<Vec<_>>>()?;
    write_bundle(dir.as_ref(), &manifest, tensors)
}

/// Load a fitted [`Gru4RecModel`] from a portable `.rusket` directory.
pub fn load_gru4rec_model(dir: impl AsRef<Path>) -> Result<Gru4RecModel> {
    let (manifest, tensor_bytes) = read_manifest_and_tensors::<Gru4RecManifest>(dir.as_ref())?;
    validate_header(manifest.format_version, &manifest.model_type, MODEL_TYPE)?;
    if manifest.factors == 0 || manifest.max_seq == 0 {
        return Err(Error::InvalidModel(format!(
            "invalid Gru4Rec dims: factors={}, max_seq={}",
            manifest.factors, manifest.max_seq
        )));
    }
    if !manifest.b_eos.is_finite() {
        return Err(Error::InvalidModel("b_eos must be finite".into()));
    }
    let st = deserialize_tensors(&tensor_bytes)?;

    let d = manifest.factors;
    let vocab_rows = SPECIAL_TOKENS
        .checked_add(manifest.n_items)
        .and_then(|v| v.checked_add(manifest.n_aux_tokens))
        .ok_or_else(|| Error::InvalidModel("vocab_rows overflow".into()))?;
    let user_rows = manifest
        .n_users
        .checked_add(1)
        .ok_or_else(|| Error::InvalidModel("n_users + 1 overflow".into()))?;
    let ctx_rows = manifest
        .n_contexts
        .checked_add(1)
        .ok_or_else(|| Error::InvalidModel("n_contexts + 1 overflow".into()))?;

    let item_emb = read_finite_f32(&st, "item_emb", &[vocab_rows, d])?;
    let user_emb = read_finite_f32(&st, "user_emb", &[user_rows, d])?;
    let context_emb = read_finite_f32(&st, "context_emb", &[ctx_rows, d])?;

    let mut extra_context_embs = Vec::with_capacity(manifest.extra_n_contexts.len());
    for (s, &nk) in manifest.extra_n_contexts.iter().enumerate() {
        let rows = nk
            .checked_add(1)
            .ok_or_else(|| Error::InvalidModel(format!("extra_n_contexts[{s}] + 1 overflow")))?;
        extra_context_embs.push(read_finite_f32(&st, &format!("extra_context_emb_{s}"), &[rows, d])?);
    }

    let w_ir = read_finite_f32(&st, "w_ir", &[d, d])?;
    let w_iz = read_finite_f32(&st, "w_iz", &[d, d])?;
    let w_in = read_finite_f32(&st, "w_in", &[d, d])?;
    let w_hr = read_finite_f32(&st, "w_hr", &[d, d])?;
    let w_hz = read_finite_f32(&st, "w_hz", &[d, d])?;
    let w_hn = read_finite_f32(&st, "w_hn", &[d, d])?;
    let b_ir = read_finite_f32(&st, "b_ir", &[d])?;
    let b_iz = read_finite_f32(&st, "b_iz", &[d])?;
    let b_in = read_finite_f32(&st, "b_in", &[d])?;
    let b_hr = read_finite_f32(&st, "b_hr", &[d])?;
    let b_hz = read_finite_f32(&st, "b_hz", &[d])?;
    let b_hn = read_finite_f32(&st, "b_hn", &[d])?;
    let w_eos = if manifest.predict_end {
        read_finite_f32(&st, "w_eos", &[d])?
    } else {
        Vec::new()
    };

    let mut need_requantize = false;
    let int8_weights = if manifest.quantized_int8 {
        let mut present = 0usize;
        for name in INT8_NAMES {
            if has_tensor(&st, &format!("int8.{name}.data"))? {
                present += 1;
            }
            if has_tensor(&st, &format!("int8.{name}.scales"))? {
                present += 1;
            }
        }
        if present == 0 {
            need_requantize = true;
            None
        } else if present == INT8_NAMES.len() * 2 {
            Some(Gru4RecInt8Weights {
                item_emb: read_int8_matrix(&st, "item_emb", vocab_rows, d)?,
                w_ir: read_int8_matrix(&st, "w_ir", d, d)?,
                w_iz: read_int8_matrix(&st, "w_iz", d, d)?,
                w_in: read_int8_matrix(&st, "w_in", d, d)?,
                w_hr: read_int8_matrix(&st, "w_hr", d, d)?,
                w_hz: read_int8_matrix(&st, "w_hz", d, d)?,
                w_hn: read_int8_matrix(&st, "w_hn", d, d)?,
            })
        } else {
            return Err(Error::InvalidModel(format!(
                "incomplete INT8 tensor set: found {present} of {} tensors",
                INT8_NAMES.len() * 2
            )));
        }
    } else {
        None
    };

    let mut model = Gru4RecModel::from_parts(
        manifest.n_items,
        manifest.n_aux_tokens,
        manifest.n_users,
        manifest.n_contexts,
        manifest.extra_n_contexts,
        d,
        manifest.max_seq,
        manifest.predict_end,
        item_emb,
        user_emb,
        context_emb,
        extra_context_embs,
        w_ir,
        w_iz,
        w_in,
        w_hr,
        w_hz,
        w_hn,
        b_ir,
        b_iz,
        b_in,
        b_hr,
        b_hz,
        b_hn,
        w_eos,
        manifest.b_eos,
        int8_weights,
    )?;
    if need_requantize {
        model.quantize_int8();
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::io::temp_model_dir;
    use crate::progress::NoopProgress;
    use crate::sequential::gru4rec::Gru4Rec;

    fn fit_sample_model(predict_end: bool, extra_slots: &[usize], n_aux: usize) -> Gru4RecModel {
        let mut slot_sizes = vec![2usize];
        slot_sizes.extend_from_slice(extra_slots);
        let ctxs: Vec<Vec<usize>> = (0..3)
            .map(|i| {
                let mut row = vec![(i % 2) + 1];
                for &sz in extra_slots {
                    row.push((i % sz) + 1);
                }
                row
            })
            .collect();
        let seqs = vec![vec![0, 1, 2], vec![1, 3, 2, 0], vec![2, 0, 1]];
        Gru4Rec::new(6)
            .with_max_seq(8)
            .with_epochs(2)
            .with_batch_size(2)
            .with_predict_end(predict_end)
            .with_seed(17)
            .fit_extended(
                &seqs,
                3,
                n_aux,
                Some(&[1, 2, 1]),
                2,
                Some(&ctxs),
                &slot_sizes,
                None,
                &NoopProgress,
            )
            .unwrap()
    }

    #[test]
    fn gru4rec_full_metadata_eos_aux_and_extra_contexts_roundtrip() {
        let model = fit_sample_model(true, &[2, 3], 2);
        let tmp = temp_model_dir("gru4rec_full");
        save_gru4rec_model(&model, &tmp).unwrap();
        let loaded = load_gru4rec_model(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(loaded.n_items(), model.n_items());
        assert_eq!(loaded.n_aux_tokens(), 2);
        assert_eq!(loaded.n_users(), model.n_users());
        assert_eq!(loaded.n_contexts(), model.n_contexts());
        assert_eq!(loaded.extra_n_contexts(), &[2, 3]);
        assert_eq!(loaded.factors(), model.factors());
        assert_eq!(loaded.max_seq(), model.max_seq());
        assert!(loaded.predict_end());
        assert!(loaded.has_eos_head());
        assert!(!loaded.is_quantized_int8());
        assert_eq!(loaded.item_embeddings(), model.item_embeddings());
        assert_eq!(loaded.extra_context_embeddings(), model.extra_context_embeddings());
        assert_eq!(loaded.eos_weights(), model.eos_weights());

        let ctx = [1, 2, 3];
        assert_eq!(
            loaded.score_prefix_multi(&[0, 3, 1], 1, &ctx),
            model.score_prefix_multi(&[0, 3, 1], 1, &ctx)
        );
        assert_eq!(
            loaded.predict_end_probability(&[0, 3, 1], 1, &ctx),
            model.predict_end_probability(&[0, 3, 1], 1, &ctx)
        );
        assert_eq!(
            loaded.recommend_multi(&[0, 3], 1, &ctx, 2, true, None),
            model.recommend_multi(&[0, 3], 1, &ctx, 2, true, None)
        );
    }

    #[test]
    fn gru4rec_without_eos_omits_w_eos_tensor() {
        let model = fit_sample_model(false, &[], 0);
        let tmp = temp_model_dir("gru4rec_no_eos");
        save_gru4rec_model(&model, &tmp).unwrap();
        let raw = fs::read(tmp.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        assert!(!has_tensor(&st, "w_eos").unwrap());
        let loaded = load_gru4rec_model(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert!(!loaded.predict_end());
        assert!(!loaded.has_eos_head());
        assert_eq!(
            loaded.score_prefix_multi(&[0, 1], 1, &[1]),
            model.score_prefix_multi(&[0, 1], 1, &[1])
        );
        assert_eq!(loaded.predict_end_probability(&[0, 1], 1, &[1]), 0.0);
    }

    #[test]
    fn gru4rec_int8_roundtrip_and_fallback_requantize() {
        let model = fit_sample_model(true, &[2], 1).with_quantized_int8();
        let tmp = temp_model_dir("gru4rec_int8");
        save_gru4rec_model(&model, &tmp).unwrap();
        let loaded = load_gru4rec_model(&tmp).unwrap();

        assert!(loaded.is_quantized_int8());
        assert_eq!(
            loaded.score_prefix_multi(&[0, 3], 1, &[1, 2]),
            model.score_prefix_multi(&[0, 3], 1, &[1, 2])
        );
        assert_eq!(
            loaded.predict_end_probability(&[0, 3], 1, &[1, 2]),
            model.predict_end_probability(&[0, 3], 1, &[1, 2])
        );

        // Save FP32 copy and flip manifest.quantized_int8 = true with all int8.* omitted.
        let fp32 = fit_sample_model(true, &[2], 1);
        let tmp_fb = temp_model_dir("gru4rec_int8_fallback");
        save_gru4rec_model(&fp32, &tmp_fb).unwrap();
        let mut m: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(tmp_fb.join("manifest.json")).unwrap()).unwrap();
        m["quantized_int8"] = serde_json::json!(true);
        fs::write(tmp_fb.join("manifest.json"), m.to_string()).unwrap();
        let loaded_fb = load_gru4rec_model(&tmp_fb).unwrap();
        assert!(loaded_fb.is_quantized_int8());
        let fp32_q = fp32.with_quantized_int8();
        assert_eq!(
            loaded_fb.score_prefix_multi(&[0, 3], 1, &[1, 2]),
            fp32_q.score_prefix_multi(&[0, 3], 1, &[1, 2])
        );

        let _ = fs::remove_dir_all(&tmp);
        let _ = fs::remove_dir_all(&tmp_fb);
    }

    #[test]
    fn gru4rec_rejects_corrupt_dtype_shape_non_finite_and_partial_int8() {
        let model = fit_sample_model(true, &[2], 1).with_quantized_int8();

        // Non-finite b_eos via manifest overflow and via from_parts.
        let d_beos = temp_model_dir("gru4rec_bad_beos");
        save_gru4rec_model(&model, &d_beos).unwrap();
        let raw_manifest = fs::read_to_string(d_beos.join("manifest.json")).unwrap();
        let patched = raw_manifest.replace("\"b_eos\": 0.0", "\"b_eos\": 1e309");
        if patched != raw_manifest {
            fs::write(d_beos.join("manifest.json"), patched).unwrap();
            assert!(load_gru4rec_model(&d_beos).is_err());
        } else {
            let mut m: serde_json::Value = serde_json::from_str(&raw_manifest).unwrap();
            let raw_with_inf = raw_manifest.replace(&format!("{}", m["b_eos"]), "1e309");
            fs::write(d_beos.join("manifest.json"), raw_with_inf).unwrap();
            assert!(load_gru4rec_model(&d_beos).is_err());
            m["predict_end"] = serde_json::json!(true);
        }
        let _ = fs::remove_dir_all(&d_beos);

        // Partial INT8 tensor set rejected.
        let d_partial = temp_model_dir("gru4rec_partial_int8");
        save_gru4rec_model(&model, &d_partial).unwrap();
        let raw = fs::read(d_partial.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        let partial_views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .names()
            .into_iter()
            .filter(|name| *name != "int8.w_hn.scales")
            .map(|name| (name.to_owned(), st.tensor(name).unwrap()))
            .collect();
        fs::write(
            d_partial.join("tensors.safetensors"),
            safetensors::serialize(partial_views, &None).unwrap(),
        )
        .unwrap();
        assert!(load_gru4rec_model(&d_partial).is_err());
        let _ = fs::remove_dir_all(&d_partial);

        // Wrong dtype on item_emb (F64 instead of F32).
        let d_dtype = temp_model_dir("gru4rec_bad_dtype");
        save_gru4rec_model(&model, &d_dtype).unwrap();
        let raw = fs::read(d_dtype.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        let f64_bytes: Vec<u8> = model
            .item_embeddings()
            .iter()
            .flat_map(|&x| (x as f64).to_le_bytes())
            .collect();
        let bad_shape = st.tensor("item_emb").unwrap().shape().to_vec();
        let mut views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .names()
            .into_iter()
            .filter(|n| *n != "item_emb")
            .map(|n| (n.to_owned(), st.tensor(n).unwrap()))
            .collect();
        views.push((
            "item_emb".to_owned(),
            make_view(Dtype::F64, bad_shape, &f64_bytes).unwrap(),
        ));
        fs::write(
            d_dtype.join("tensors.safetensors"),
            safetensors::serialize(views, &None).unwrap(),
        )
        .unwrap();
        assert!(load_gru4rec_model(&d_dtype).is_err());
        let _ = fs::remove_dir_all(&d_dtype);

        // Non-finite item_emb rejected.
        let d_nan = temp_model_dir("gru4rec_nan_emb");
        save_gru4rec_model(&model, &d_nan).unwrap();
        let raw = fs::read(d_nan.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        let mut bad_emb = model.item_embeddings().to_vec();
        bad_emb[0] = f32::NAN;
        let bad_emb_bytes = encode_f32_le(&bad_emb).into_owned();
        let emb_shape = st.tensor("item_emb").unwrap().shape().to_vec();
        let mut views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .names()
            .into_iter()
            .filter(|n| *n != "item_emb")
            .map(|n| (n.to_owned(), st.tensor(n).unwrap()))
            .collect();
        views.push((
            "item_emb".to_owned(),
            make_view(Dtype::F32, emb_shape, &bad_emb_bytes).unwrap(),
        ));
        fs::write(
            d_nan.join("tensors.safetensors"),
            safetensors::serialize(views, &None).unwrap(),
        )
        .unwrap();
        assert!(load_gru4rec_model(&d_nan).is_err());
        let _ = fs::remove_dir_all(&d_nan);

        // Negative int8 scales rejected.
        let d_neg_scale = temp_model_dir("gru4rec_neg_scale");
        save_gru4rec_model(&model, &d_neg_scale).unwrap();
        let raw = fs::read(d_neg_scale.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        let mut bad_scales = model.int8_weights().unwrap().w_ir.scales.clone();
        bad_scales[0] = -0.5;
        let bad_scale_bytes = encode_f32_le(&bad_scales).into_owned();
        let scale_shape = st.tensor("int8.w_ir.scales").unwrap().shape().to_vec();
        let mut views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .names()
            .into_iter()
            .filter(|n| *n != "int8.w_ir.scales")
            .map(|n| (n.to_owned(), st.tensor(n).unwrap()))
            .collect();
        views.push((
            "int8.w_ir.scales".to_owned(),
            make_view(Dtype::F32, scale_shape, &bad_scale_bytes).unwrap(),
        ));
        fs::write(
            d_neg_scale.join("tensors.safetensors"),
            safetensors::serialize(views, &None).unwrap(),
        )
        .unwrap();
        assert!(load_gru4rec_model(&d_neg_scale).is_err());
        let _ = fs::remove_dir_all(&d_neg_scale);

        // Wrong shape (item_emb row count) and missing w_eos when predict_end == true.
        let d_shape = temp_model_dir("gru4rec_bad_shape");
        save_gru4rec_model(&model, &d_shape).unwrap();
        let mut m: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(d_shape.join("manifest.json")).unwrap()).unwrap();
        m["n_items"] = serde_json::json!(99);
        fs::write(d_shape.join("manifest.json"), m.to_string()).unwrap();
        assert!(load_gru4rec_model(&d_shape).is_err());
        let _ = fs::remove_dir_all(&d_shape);

        let d_no_weos = temp_model_dir("gru4rec_missing_weos");
        save_gru4rec_model(&model, &d_no_weos).unwrap();
        let raw = fs::read(d_no_weos.join("tensors.safetensors")).unwrap();
        let st = deserialize_tensors(&raw).unwrap();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .names()
            .into_iter()
            .filter(|n| *n != "w_eos")
            .map(|n| (n.to_owned(), st.tensor(n).unwrap()))
            .collect();
        fs::write(
            d_no_weos.join("tensors.safetensors"),
            safetensors::serialize(views, &None).unwrap(),
        )
        .unwrap();
        assert!(load_gru4rec_model(&d_no_weos).is_err());
        let _ = fs::remove_dir_all(&d_no_weos);

        // Non-finite b_eos rejected directly by Gru4RecModel::from_parts as well.
        let (w_ir, w_iz, w_in, w_hr, w_hz, w_hn, b_ir, b_iz, b_in, b_hr, b_hz, b_hn) = model.gru_weights();
        let (w_eos, _) = model.eos_weights().unwrap();
        assert!(
            Gru4RecModel::from_parts(
                model.n_items(),
                model.n_aux_tokens(),
                model.n_users(),
                model.n_contexts(),
                model.extra_n_contexts().to_vec(),
                model.factors(),
                model.max_seq(),
                true,
                model.item_embeddings().to_vec(),
                model.user_embeddings().to_vec(),
                model.context_embeddings().to_vec(),
                model.extra_context_embeddings().to_vec(),
                w_ir.to_vec(),
                w_iz.to_vec(),
                w_in.to_vec(),
                w_hr.to_vec(),
                w_hz.to_vec(),
                w_hn.to_vec(),
                b_ir.to_vec(),
                b_iz.to_vec(),
                b_in.to_vec(),
                b_hr.to_vec(),
                b_hz.to_vec(),
                b_hn.to_vec(),
                w_eos.to_vec(),
                f32::NAN,
                None,
            )
            .is_err()
        );
    }
}
