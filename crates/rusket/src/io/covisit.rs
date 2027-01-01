//! Portable `.rusket` safetensors serialization for [`CoVisitationModel`].

use std::path::Path;

use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::recommend::{CoVisitationModel, TimeDecay};

use super::{
    FORMAT_VERSION, deserialize_tensors, encode_f32_le, encode_i32_le, encode_i64_le, make_view, read_f32_tensor,
    read_i32_tensor, read_i64_tensor, read_manifest_and_tensors, validate_header, write_bundle,
};

const MODEL_TYPE: &str = "covisit";

fn default_tau() -> f64 {
    3_600.0
}

/// Metadata stored in `manifest.json` for a serialized [`CoVisitationModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoVisitationManifest {
    /// Format version (currently [`FORMAT_VERSION`]).
    pub format_version: u32,
    /// Producer library version.
    pub producer_version: String,
    /// Canonical model type identifier (`"covisit"`).
    pub model_type: String,
    /// Number of items represented by the matrix.
    pub n_items: usize,
    /// Number of stored non-zero similarity entries.
    pub nnz: usize,
    /// Configured pairwise time-decay kernel.
    #[serde(default)]
    pub time_decay: TimeDecay,
    /// Configured pairwise time-decay scale parameter `tau`.
    #[serde(default = "default_tau")]
    pub time_decay_tau: f64,
    /// Configured recency decay half-life (`0.0` disables recency decay).
    #[serde(default)]
    pub recency_half_life: f64,
    /// Optional `(src_event, dst_event, weight)` pair weight overrides.
    #[serde(default)]
    pub event_weights: Vec<(u8, u8, f32)>,
}

/// Save a fitted [`CoVisitationModel`] to a portable `.rusket` directory.
pub fn save_covisit_model(model: &CoVisitationModel, dir: impl AsRef<Path>) -> Result<()> {
    model.validate()?;
    let (indptr, indices, data) = model.csr();
    let n_items = model.n_items();
    let nnz = indices.len();

    let manifest = CoVisitationManifest {
        format_version: FORMAT_VERSION,
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_type: MODEL_TYPE.to_owned(),
        n_items,
        nnz,
        time_decay: model.time_decay(),
        time_decay_tau: model.time_decay_tau(),
        recency_half_life: model.recency_half_life(),
        event_weights: model.event_weights().to_vec(),
    };

    let indptr_bytes = encode_i64_le(indptr);
    let indices_bytes = encode_i32_le(indices);
    let data_bytes = encode_f32_le(data);

    let tensors = vec![
        (
            "indptr".to_owned(),
            make_view(Dtype::I64, vec![n_items + 1], indptr_bytes.as_ref())?,
        ),
        (
            "indices".to_owned(),
            make_view(Dtype::I32, vec![nnz], indices_bytes.as_ref())?,
        ),
        (
            "data".to_owned(),
            make_view(Dtype::F32, vec![nnz], data_bytes.as_ref())?,
        ),
    ];
    write_bundle(dir.as_ref(), &manifest, tensors)
}

/// Load a fitted [`CoVisitationModel`] from a portable `.rusket` directory.
pub fn load_covisit_model(dir: impl AsRef<Path>) -> Result<CoVisitationModel> {
    let (manifest, tensor_bytes) = read_manifest_and_tensors::<CoVisitationManifest>(dir.as_ref())?;
    validate_header(manifest.format_version, &manifest.model_type, MODEL_TYPE)?;
    let st = deserialize_tensors(&tensor_bytes)?;

    let indptr_len = manifest
        .n_items
        .checked_add(1)
        .ok_or_else(|| Error::InvalidModel("n_items + 1 overflow".into()))?;
    let indptr = read_i64_tensor(&st, "indptr", &[indptr_len])?;
    let indices = read_i32_tensor(&st, "indices", &[manifest.nnz])?;
    let data = read_f32_tensor(&st, "data", &[manifest.nnz])?;

    CoVisitationModel::from_parts(
        manifest.n_items,
        indptr,
        indices,
        data,
        manifest.time_decay,
        manifest.time_decay_tau,
        manifest.recency_half_life,
        manifest.event_weights,
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::io::temp_model_dir;
    use crate::recommend::CoVisitation;

    fn sample_model() -> CoVisitationModel {
        CoVisitation::new()
            .time_decay(TimeDecay::Exponential)
            .time_decay_tau(180.0)
            .recency_half_life(600.0)
            .event_weights(vec![(0, 1, 2.5), (1, 1, 4.0)])
            .alpha(0.5)
            .beta(0.25)
            .fit(
                &[vec![0, 1, 2], vec![1, 2, 3], vec![0, 3]],
                Some(&[vec![0.0, 20.0, 40.0], vec![10.0, 30.0, 60.0], vec![5.0, 15.0]]),
                Some(&[vec![0, 1, 1], vec![0, 0, 1], vec![0, 1]]),
                4,
            )
            .unwrap()
    }

    #[test]
    fn covisit_safetensors_roundtrip_and_parity() {
        let model = sample_model();
        let tmp = temp_model_dir("covisit_roundtrip");
        save_covisit_model(&model, &tmp).unwrap();
        let loaded = load_covisit_model(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(loaded.n_items(), model.n_items());
        assert_eq!(loaded.nnz(), model.nnz());
        assert_eq!(loaded.csr(), model.csr());
        assert_eq!(loaded.time_decay(), model.time_decay());
        assert_eq!(loaded.time_decay_tau(), model.time_decay_tau());
        assert_eq!(loaded.recency_half_life(), model.recency_half_life());
        assert_eq!(loaded.event_weights(), model.event_weights());

        assert_eq!(loaded.similar_items(0, 3).unwrap(), model.similar_items(0, 3).unwrap());
        let times = [10.0, 50.0];
        let events = [0_u8, 1_u8];
        assert_eq!(
            loaded.recommend_items(&[0, 1], Some(&times), Some(&events), 3, true),
            model.recommend_items(&[0, 1], Some(&times), Some(&events), 3, true)
        );
        assert_eq!(
            loaded
                .score_candidates(&[0, 1], Some(&times), Some(&events), &[2, 3, 0])
                .unwrap(),
            model
                .score_candidates(&[0, 1], Some(&times), Some(&events), &[2, 3, 0])
                .unwrap()
        );
    }

    #[test]
    fn covisit_empty_csr_roundtrip() {
        for n_items in [0usize, 3] {
            let model = CoVisitation::new().fit(&[], None, None, n_items).unwrap();
            assert_eq!(model.nnz(), 0);
            let tmp = temp_model_dir(&format!("covisit_empty_{n_items}"));
            save_covisit_model(&model, &tmp).unwrap();
            let loaded = load_covisit_model(&tmp).unwrap();
            let _ = fs::remove_dir_all(&tmp);

            assert_eq!(loaded.n_items(), n_items);
            assert_eq!(loaded.nnz(), 0);
            assert_eq!(loaded.csr(), model.csr());
        }
    }

    #[test]
    fn covisit_rejects_corrupt_and_invalid_bundles() {
        let model = sample_model();
        let write_raw = |label: &str, manifest_json: &str, tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>| {
            let dir = temp_model_dir(label);
            fs::create_dir_all(&dir).unwrap();
            let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
                .iter()
                .map(|(k, dt, shape, bytes)| (k.clone(), make_view(*dt, shape.clone(), bytes).unwrap()))
                .collect();
            let st_bytes = safetensors::serialize(views, &None).unwrap();
            fs::write(dir.join("manifest.json"), manifest_json).unwrap();
            fs::write(dir.join("tensors.safetensors"), st_bytes).unwrap();
            dir
        };

        // Wrong format version and model type.
        let dir = temp_model_dir("covisit_bad_ver");
        save_covisit_model(&model, &dir).unwrap();
        let raw_manifest = fs::read_to_string(dir.join("manifest.json")).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&raw_manifest).unwrap();
        v["format_version"] = serde_json::json!(99);
        fs::write(dir.join("manifest.json"), v.to_string()).unwrap();
        assert!(load_covisit_model(&dir).is_err());

        v["format_version"] = serde_json::json!(FORMAT_VERSION);
        v["model_type"] = serde_json::json!("als");
        fs::write(dir.join("manifest.json"), v.to_string()).unwrap();
        assert!(load_covisit_model(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);

        // Wrong dtype (indptr as I32).
        let manifest_ok = serde_json::to_string(&CoVisitationManifest {
            format_version: FORMAT_VERSION,
            producer_version: "0.0.0".to_owned(),
            model_type: MODEL_TYPE.to_owned(),
            n_items: 2,
            nnz: 1,
            time_decay: TimeDecay::Inverse,
            time_decay_tau: 10.0,
            recency_half_life: 0.0,
            event_weights: Vec::new(),
        })
        .unwrap();
        let d1 = write_raw(
            "covisit_bad_dtype",
            &manifest_ok,
            vec![
                (
                    "indptr".into(),
                    Dtype::I32,
                    vec![3],
                    encode_i32_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
            ],
        );
        assert!(load_covisit_model(&d1).is_err());
        let _ = fs::remove_dir_all(&d1);

        // Wrong shape (indices length mismatch).
        let d2 = write_raw(
            "covisit_bad_shape",
            &manifest_ok,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                (
                    "indices".into(),
                    Dtype::I32,
                    vec![2],
                    encode_i32_le(&[1, 0]).into_owned(),
                ),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
            ],
        );
        assert!(load_covisit_model(&d2).is_err());
        let _ = fs::remove_dir_all(&d2);

        // Out-of-bounds column index.
        let d3 = write_raw(
            "covisit_oob_col",
            &manifest_ok,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[2]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
            ],
        );
        assert!(load_covisit_model(&d3).is_err());
        let _ = fs::remove_dir_all(&d3);

        // Non-finite data.
        let d4 = write_raw(
            "covisit_nan_data",
            &manifest_ok,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                (
                    "data".into(),
                    Dtype::F32,
                    vec![1],
                    encode_f32_le(&[f32::NAN]).into_owned(),
                ),
            ],
        );
        assert!(load_covisit_model(&d4).is_err());
        let _ = fs::remove_dir_all(&d4);

        // Non-monotonic indptr.
        let d5 = write_raw(
            "covisit_bad_indptr",
            &manifest_ok,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 2, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
            ],
        );
        assert!(load_covisit_model(&d5).is_err());
        let _ = fs::remove_dir_all(&d5);

        // Invalid metadata: non-positive tau and negative event weight.
        let manifest_bad_tau = manifest_ok.replace("10.0", "0.0");
        let d6 = write_raw(
            "covisit_bad_tau",
            &manifest_bad_tau,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
            ],
        );
        assert!(load_covisit_model(&d6).is_err());
        let _ = fs::remove_dir_all(&d6);

        assert!(
            CoVisitationModel::from_parts(
                2,
                vec![0, 0, 0],
                Vec::new(),
                Vec::new(),
                TimeDecay::Inverse,
                10.0,
                0.0,
                vec![(0, 1, -1.0)],
            )
            .is_err()
        );
        assert!(
            CoVisitationModel::from_parts(
                2,
                vec![0, 0, 0],
                Vec::new(),
                Vec::new(),
                TimeDecay::Inverse,
                f64::NAN,
                0.0,
                Vec::new(),
            )
            .is_err()
        );
        assert!(
            CoVisitationModel::from_parts(
                2,
                vec![0, 0, 0],
                Vec::new(),
                Vec::new(),
                TimeDecay::Inverse,
                10.0,
                0.0,
                vec![(0, 1, f32::INFINITY)],
            )
            .is_err()
        );
    }
}
