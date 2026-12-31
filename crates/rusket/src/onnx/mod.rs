//! Zero-dependency pure-Rust ONNX exporter (IR version 8, opset 17).
//!
//! Exports every recommender, linear autoencoder, graph filter, factorization machine,
//! sequential neural network (`GRU4Rec`, `SASRec`, `BERT4Rec`), and `PCA` model to
//! standard `.onnx` protobuf files with zero external crate dependencies and zero `unsafe`.

pub mod builder;
pub mod export_rec;
#[cfg(feature = "sequential")]
pub mod export_seq;
pub mod proto;

pub use builder::{DEFAULT_EXTERNAL_THRESHOLD_BYTES, GraphBuilder};
pub use export_rec::{
    export_elsa_onnx, export_fm_onnx, export_fpmc_onnx, export_gfcf_onnx, export_linear_onnx, export_mf_onnx,
    export_pca_onnx, export_sansa_onnx,
};
#[cfg(feature = "sequential")]
pub use export_seq::{export_bert4rec_onnx, export_gru4rec_onnx, export_gru4rec_onnx_int8, export_sasrec_onnx};
pub use proto::{DataType, Dim, ONNX_IR_VERSION, ONNX_OPSET_VERSION};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::proto::ProtoWriter;

    #[test]
    fn proto_varint_negative_int64_and_header_magic() {
        let mut w = ProtoWriter::new();
        w.write_int64(1, -1);
        let bytes = w.finish();
        // Field 1, wire 0 -> 0x08; -1i64 as 10-byte two's-complement varint.
        assert_eq!(bytes[0], 0x08);
        assert_eq!(bytes.len(), 11);
        assert_eq!(bytes[10], 0x01);

        let (model_bytes, ext) = export_mf_onnx(
            "als",
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5],
            2,
            3,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        // ModelProto.ir_version (field 1, varint) = 8 -> [0x08, 0x08]
        assert_eq!(&model_bytes[..2], &[0x08, ONNX_IR_VERSION as u8]);
        assert!(ext.is_empty());
    }

    #[test]
    fn external_data_spills_when_threshold_exceeded() {
        let mut gb = GraphBuilder::new("ext_test").with_external_data("weights.onnx.data", 8);
        gb.add_input("x", DataType::Float, &[Dim::sym("batch"), Dim::fixed(2)]);
        gb.add_output("y", DataType::Float, &[Dim::sym("batch"), Dim::fixed(2)]);
        gb.add_f32_tensor("w", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        gb.add_node("MatMul", &["x", "w"], &["y"], &[]);
        let (model, ext) = gb.finish(&[("model_type", "test")]);
        assert_eq!(ext.len(), 16);
        assert!(model.windows(17).any(|w| w == b"weights.onnx.data"));
    }
}
