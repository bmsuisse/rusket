//! Portable `.rusket` safetensors serialization for [`SparsePrior`].

use std::path::Path;

use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::recommend::{RowNorm, SparsePrior};

use super::{
    FORMAT_VERSION, deserialize_tensors, encode_f32_le, encode_i32_le, encode_i64_le, encode_u32_le, make_view,
    read_f32_tensor, read_i32_tensor, read_i64_tensor, read_manifest_and_tensors, read_u32_tensor, validate_header,
    write_bundle,
};

const MODEL_TYPE: &str = "sparse_prior";

/// Metadata stored in `manifest.json` for a serialized [`SparsePrior`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparsePriorManifest {
    /// Format version (currently [`FORMAT_VERSION`]).
    pub format_version: u32,
    /// Producer library version.
    pub producer_version: String,
    /// Canonical model type identifier (`"sparse_prior"`).
    pub model_type: String,
    /// Number of items (rows and columns) in the prior graph.
    pub n_items: usize,
    /// Number of stored non-zero directed edges.
    pub nnz: usize,
    /// Total number of flattened per-edge relation provenance entries.
    pub total_rels: usize,
    /// Row normalization mode applied to each row.
    pub row_norm: RowNorm,
}

/// Save a [`SparsePrior`] graph to a portable `.rusket` directory.
pub fn save_sparse_prior(prior: &SparsePrior, dir: impl AsRef<Path>) -> Result<()> {
    prior.validate().map_err(Error::InvalidModel)?;

    let n_items = prior.n_items();
    let nnz = prior.indices().len();
    let edge_relations = prior.edge_relations();
    let total_rels: usize = edge_relations.iter().map(Vec::len).sum();

    let mut edge_rel_indptr = Vec::with_capacity(nnz + 1);
    let mut edge_rel_ids = Vec::with_capacity(total_rels);
    let mut edge_rel_weights = Vec::with_capacity(total_rels);
    edge_rel_indptr.push(0_i64);
    for rels in edge_relations {
        for &(rel_id, weight) in rels {
            edge_rel_ids.push(rel_id);
            edge_rel_weights.push(weight);
        }
        let next = i64::try_from(edge_rel_ids.len())
            .map_err(|_| Error::CapacityExceeded("total_rels exceeds i64::MAX".into()))?;
        edge_rel_indptr.push(next);
    }

    let manifest = SparsePriorManifest {
        format_version: FORMAT_VERSION,
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_type: MODEL_TYPE.to_owned(),
        n_items,
        nnz,
        total_rels,
        row_norm: prior.row_norm(),
    };

    let indptr_bytes = encode_i64_le(prior.indptr());
    let indices_bytes = encode_i32_le(prior.indices());
    let data_bytes = encode_f32_le(prior.data());
    let rel_indptr_bytes = encode_i64_le(&edge_rel_indptr);
    let rel_ids_bytes = encode_u32_le(&edge_rel_ids);
    let rel_weights_bytes = encode_f32_le(&edge_rel_weights);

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
        (
            "edge_rel_indptr".to_owned(),
            make_view(Dtype::I64, vec![nnz + 1], rel_indptr_bytes.as_ref())?,
        ),
        (
            "edge_rel_ids".to_owned(),
            make_view(Dtype::U32, vec![total_rels], rel_ids_bytes.as_ref())?,
        ),
        (
            "edge_rel_weights".to_owned(),
            make_view(Dtype::F32, vec![total_rels], rel_weights_bytes.as_ref())?,
        ),
    ];
    write_bundle(dir.as_ref(), &manifest, tensors)
}

/// Load a [`SparsePrior`] graph from a portable `.rusket` directory.
pub fn load_sparse_prior(dir: impl AsRef<Path>) -> Result<SparsePrior> {
    let (manifest, tensor_bytes) = read_manifest_and_tensors::<SparsePriorManifest>(dir.as_ref())?;
    validate_header(manifest.format_version, &manifest.model_type, MODEL_TYPE)?;
    let st = deserialize_tensors(&tensor_bytes)?;

    let indptr_len = manifest
        .n_items
        .checked_add(1)
        .ok_or_else(|| Error::InvalidModel("n_items + 1 overflow".into()))?;
    let rel_indptr_len = manifest
        .nnz
        .checked_add(1)
        .ok_or_else(|| Error::InvalidModel("nnz + 1 overflow".into()))?;

    let indptr = read_i64_tensor(&st, "indptr", &[indptr_len])?;
    let indices = read_i32_tensor(&st, "indices", &[manifest.nnz])?;
    let data = read_f32_tensor(&st, "data", &[manifest.nnz])?;
    let edge_rel_indptr = read_i64_tensor(&st, "edge_rel_indptr", &[rel_indptr_len])?;
    let edge_rel_ids = read_u32_tensor(&st, "edge_rel_ids", &[manifest.total_rels])?;
    let edge_rel_weights = read_f32_tensor(&st, "edge_rel_weights", &[manifest.total_rels])?;

    if edge_rel_indptr.first().copied() != Some(0) {
        return Err(Error::InvalidModel("edge_rel_indptr[0] must be 0".into()));
    }
    for w in edge_rel_indptr.windows(2) {
        if w[0] < 0 || w[1] < w[0] {
            return Err(Error::InvalidModel(format!(
                "edge_rel_indptr must be non-negative and monotonic, got [{}, {}]",
                w[0], w[1]
            )));
        }
    }
    let last_rel = usize::try_from(*edge_rel_indptr.last().unwrap_or(&0))
        .map_err(|_| Error::InvalidModel("edge_rel_indptr last entry exceeds usize".into()))?;
    if last_rel != manifest.total_rels {
        return Err(Error::InvalidModel(format!(
            "edge_rel_indptr last entry ({last_rel}) != total_rels ({})",
            manifest.total_rels
        )));
    }

    let mut edge_relations = Vec::with_capacity(manifest.nnz);
    for w in edge_rel_indptr.windows(2) {
        let start = usize::try_from(w[0]).map_err(|_| Error::InvalidModel("negative edge_rel_indptr".into()))?;
        let end = usize::try_from(w[1]).map_err(|_| Error::InvalidModel("negative edge_rel_indptr".into()))?;
        let mut rels = Vec::with_capacity(end - start);
        for p in start..end {
            rels.push((edge_rel_ids[p], edge_rel_weights[p]));
        }
        edge_relations.push(rels);
    }

    SparsePrior::from_parts(
        manifest.n_items,
        indptr,
        indices,
        data,
        manifest.row_norm,
        edge_relations,
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::io::temp_model_dir;

    #[test]
    fn sparse_prior_safetensors_roundtrip_and_provenance() {
        let prior = SparsePrior::from_edges(
            4,
            &[0, 0, 0, 1, 3],
            &[2, 1, 2, 2, 0],
            &[1.0, 3.0, 2.0, 4.0, 2.5],
            Some(&[2, 0, 1, 1, 3]),
            Some(&[1.0, 2.0, 3.0, 1.5]),
            true,
            RowNorm::L1,
        )
        .unwrap();
        let tmp = temp_model_dir("sparse_prior_roundtrip");
        save_sparse_prior(&prior, &tmp).unwrap();
        let loaded = load_sparse_prior(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(loaded.n_items(), prior.n_items());
        assert_eq!(loaded.indptr(), prior.indptr());
        assert_eq!(loaded.indices(), prior.indices());
        assert_eq!(loaded.data(), prior.data());
        assert_eq!(loaded.row_norm(), prior.row_norm());
        assert_eq!(loaded.edge_relations(), prior.edge_relations());
        assert_eq!(loaded.relations_for_edge(0, 2), prior.relations_for_edge(0, 2));
        assert!(loaded.relations_for_edge(2, 0).is_empty());
    }

    #[test]
    fn sparse_prior_empty_roundtrip() {
        for n_items in [0usize, 3] {
            let prior = SparsePrior::from_edges(n_items, &[], &[], &[], None, None, true, RowNorm::L2).unwrap();
            let tmp = temp_model_dir(&format!("sparse_prior_empty_{n_items}"));
            save_sparse_prior(&prior, &tmp).unwrap();
            let loaded = load_sparse_prior(&tmp).unwrap();
            let _ = fs::remove_dir_all(&tmp);

            assert_eq!(loaded.n_items(), n_items);
            assert_eq!(loaded.indptr(), prior.indptr());
            assert!(loaded.indices().is_empty());
            assert!(loaded.data().is_empty());
            assert!(loaded.edge_relations().is_empty());
            assert_eq!(loaded.row_norm(), RowNorm::L2);
        }
    }

    #[test]
    fn sparse_prior_rejects_corrupt_and_invalid_bundles() {
        let write_raw =
            |label: &str, manifest: &SparsePriorManifest, tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>| {
                let dir = temp_model_dir(label);
                fs::create_dir_all(&dir).unwrap();
                let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
                    .iter()
                    .map(|(k, dt, shape, bytes)| (k.clone(), make_view(*dt, shape.clone(), bytes).unwrap()))
                    .collect();
                let st_bytes = safetensors::serialize(views, &None).unwrap();
                fs::write(
                    dir.join("manifest.json"),
                    serde_json::to_string_pretty(manifest).unwrap(),
                )
                .unwrap();
                fs::write(dir.join("tensors.safetensors"), st_bytes).unwrap();
                dir
            };
        let manifest = SparsePriorManifest {
            format_version: FORMAT_VERSION,
            producer_version: "0.0.0".to_owned(),
            model_type: MODEL_TYPE.to_owned(),
            n_items: 2,
            nnz: 1,
            total_rels: 2,
            row_norm: RowNorm::None,
        };

        // Non-monotonic edge_rel_indptr.
        let d1 = write_raw(
            "prior_nonmono_rel",
            &manifest,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[2, 1]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::U32,
                    vec![2],
                    encode_u32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, 0.5]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d1).is_err());
        let _ = fs::remove_dir_all(&d1);

        // Final edge_rel_indptr != total_rels.
        let d2 = write_raw(
            "prior_bad_rel_end",
            &manifest,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::U32,
                    vec![2],
                    encode_u32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, 0.5]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d2).is_err());
        let _ = fs::remove_dir_all(&d2);

        // Wrong dtype on edge_rel_ids (I32 instead of U32).
        let d3 = write_raw(
            "prior_bad_rel_dtype",
            &manifest,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[0, 2]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::I32,
                    vec![2],
                    encode_i32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, 0.5]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d3).is_err());
        let _ = fs::remove_dir_all(&d3);

        // Non-finite relation weight.
        let d4 = write_raw(
            "prior_nan_rel_weight",
            &manifest,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[0, 2]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::U32,
                    vec![2],
                    encode_u32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, f32::INFINITY]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d4).is_err());
        let _ = fs::remove_dir_all(&d4);

        // Out-of-bounds CSR column index and wrong model_type.
        let d5 = write_raw(
            "prior_oob_col",
            &manifest,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[5]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[0, 2]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::U32,
                    vec![2],
                    encode_u32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, 0.5]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d5).is_err());
        let _ = fs::remove_dir_all(&d5);

        let mut bad_type = manifest;
        bad_type.model_type = "covisit".to_owned();
        let d6 = write_raw(
            "prior_bad_type",
            &bad_type,
            vec![
                (
                    "indptr".into(),
                    Dtype::I64,
                    vec![3],
                    encode_i64_le(&[0, 1, 1]).into_owned(),
                ),
                ("indices".into(), Dtype::I32, vec![1], encode_i32_le(&[1]).into_owned()),
                ("data".into(), Dtype::F32, vec![1], encode_f32_le(&[1.0]).into_owned()),
                (
                    "edge_rel_indptr".into(),
                    Dtype::I64,
                    vec![2],
                    encode_i64_le(&[0, 2]).into_owned(),
                ),
                (
                    "edge_rel_ids".into(),
                    Dtype::U32,
                    vec![2],
                    encode_u32_le(&[0, 1]).into_owned(),
                ),
                (
                    "edge_rel_weights".into(),
                    Dtype::F32,
                    vec![2],
                    encode_f32_le(&[0.5, 0.5]).into_owned(),
                ),
            ],
        );
        assert!(load_sparse_prior(&d6).is_err());
        let _ = fs::remove_dir_all(&d6);
    }
}
