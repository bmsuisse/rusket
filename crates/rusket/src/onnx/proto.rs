//! Zero-dependency write-only protobuf wire encoder for ONNX (IR 8, opset 17).
//!
//! Covers only the subset of `onnx.proto` needed to emit valid `.onnx` models:
//! `ModelProto`, `OperatorSetIdProto`, `StringStringEntryProto`, `GraphProto`,
//! `NodeProto`, `AttributeProto`, `TensorProto` (inline `raw_data` or
//! `external_data`), `ValueInfoProto`, `TypeProto`, `TensorShapeProto`, and
//! `Dimension`.
//!
//! Zero external dependencies and zero `unsafe` code.

/// ONNX IR version emitted by `rusket`.
pub const ONNX_IR_VERSION: i64 = 8;

/// Default ONNX opset version emitted by `rusket`.
///
/// Opset 17 is the first opset with native `LayerNormalization` and is broadly
/// supported across `onnxruntime>=1.12`, Tract, Candle, CoreML, and TensorRT.
pub const ONNX_OPSET_VERSION: i64 = 17;

/// ONNX `TensorProto.DataType` enum values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum DataType {
    /// 32-bit IEEE-754 float.
    Float = 1,
    /// 8-bit signed integer.
    Int8 = 3,
    /// 32-bit signed integer.
    Int32 = 6,
    /// 64-bit signed integer.
    Int64 = 7,
    /// Boolean (`0` or `1` byte).
    Bool = 9,
    /// 64-bit IEEE-754 float.
    Double = 11,
}

/// ONNX `AttributeProto.AttributeType` discriminator values (field 20).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AttributeType {
    /// Single `f32` (`field 2`).
    Float = 1,
    /// Single `i64` (`field 3`).
    Int = 2,
    /// UTF-8 string bytes (`field 4`).
    String = 3,
    /// Embedded `TensorProto` (`field 5`).
    Tensor = 4,
    /// Repeated `f32` (`field 7`).
    Floats = 6,
    /// Repeated `i64` (`field 8`).
    Ints = 7,
    /// Repeated UTF-8 string bytes (`field 9`).
    Strings = 8,
}

/// Minimal protobuf binary writer.
#[derive(Debug, Default, Clone)]
pub struct ProtoWriter {
    buf: Vec<u8>,
}

impl ProtoWriter {
    /// Create an empty writer.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Create a writer with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Consume the writer and return the encoded protobuf bytes.
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }

    /// Borrow the encoded bytes so far.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Write a raw unsigned LEB128 varint.
    #[inline]
    pub fn write_raw_varint(&mut self, mut value: u64) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    /// Write a protobuf field tag `(field_number << 3) | wire_type`.
    #[inline]
    pub fn write_tag(&mut self, field: u32, wire_type: u32) {
        self.write_raw_varint(((field as u64) << 3) | (wire_type as u64));
    }

    /// Write a signed `int64` / `int32` varint field (`wire = 0`).
    ///
    /// Negative values are encoded as two's-complement 10-byte varints per protobuf spec.
    #[inline]
    pub fn write_int64(&mut self, field: u32, value: i64) {
        self.write_tag(field, 0);
        self.write_raw_varint(value as u64);
    }

    /// Write a fixed32 IEEE-754 `f32` field (`wire = 5`, little-endian).
    #[inline]
    pub fn write_float(&mut self, field: u32, value: f32) {
        self.write_tag(field, 5);
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Write a length-delimited byte slice (`wire = 2`).
    #[inline]
    pub fn write_bytes(&mut self, field: u32, bytes: &[u8]) {
        self.write_tag(field, 2);
        self.write_raw_varint(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    /// Write a length-delimited UTF-8 string (`wire = 2`).
    #[inline]
    pub fn write_string(&mut self, field: u32, s: &str) {
        self.write_bytes(field, s.as_bytes());
    }

    /// Write a nested protobuf submessage (`wire = 2`).
    #[inline]
    pub fn write_message(&mut self, field: u32, sub: &ProtoWriter) {
        self.write_bytes(field, sub.as_bytes());
    }

    /// Write a packed repeated `int64` field (`wire = 2`).
    pub fn write_packed_int64(&mut self, field: u32, values: &[i64]) {
        let mut sub = ProtoWriter::new();
        for &v in values {
            sub.write_raw_varint(v as u64);
        }
        self.write_bytes(field, sub.as_bytes());
    }

    /// Write a packed repeated `f32` field (`wire = 2`).
    pub fn write_packed_float(&mut self, field: u32, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(field, &bytes);
    }
}

/// Encode a `StringStringEntryProto`.
pub fn encode_kv(key: &str, value: &str) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, key);
    w.write_string(2, value);
    w
}

/// Encode an `OperatorSetIdProto`.
pub fn encode_opset_import(domain: &str, version: i64) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, domain);
    w.write_int64(2, version);
    w
}

/// Encode a `Dimension` (either static integer or dynamic symbolic name).
#[derive(Debug, Clone)]
pub enum Dim {
    /// Fixed static dimension size.
    Static(i64),
    /// Symbolic dynamic dimension name (e.g. `"batch"`, `"seq_len"`).
    Dynamic(String),
}

impl Dim {
    /// Convenience static dimension constructor.
    pub fn fixed(v: usize) -> Self {
        Self::Static(v as i64)
    }

    /// Convenience dynamic dimension constructor.
    pub fn sym(name: &str) -> Self {
        Self::Dynamic(name.to_owned())
    }
}

/// Encode a `ValueInfoProto` for a tensor input or output.
pub fn encode_value_info(name: &str, elem_type: DataType, shape: &[Dim]) -> ProtoWriter {
    let mut shape_proto = ProtoWriter::new();
    for dim in shape {
        let mut d = ProtoWriter::new();
        match dim {
            Dim::Static(v) => d.write_int64(1, *v),
            Dim::Dynamic(s) => d.write_string(2, s),
        }
        shape_proto.write_message(1, &d);
    }
    let mut tensor_type = ProtoWriter::new();
    tensor_type.write_int64(1, elem_type as i64);
    tensor_type.write_message(2, &shape_proto);

    let mut type_proto = ProtoWriter::new();
    type_proto.write_message(1, &tensor_type);

    let mut vi = ProtoWriter::new();
    vi.write_string(1, name);
    vi.write_message(2, &type_proto);
    vi
}

/// Encode an `AttributeProto` holding a single `i64`.
pub fn attr_int(name: &str, value: i64) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    w.write_int64(3, value);
    w.write_int64(20, AttributeType::Int as i64);
    w
}

/// Encode an `AttributeProto` holding a single `f32`.
pub fn attr_float(name: &str, value: f32) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    w.write_float(2, value);
    w.write_int64(20, AttributeType::Float as i64);
    w
}

/// Encode an `AttributeProto` holding a UTF-8 string.
pub fn attr_string(name: &str, value: &str) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    w.write_string(4, value);
    w.write_int64(20, AttributeType::String as i64);
    w
}

/// Encode an `AttributeProto` holding repeated `i64` values.
pub fn attr_ints(name: &str, values: &[i64]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    w.write_packed_int64(8, values);
    w.write_int64(20, AttributeType::Ints as i64);
    w
}

/// Encode an `AttributeProto` holding repeated `f32` values.
pub fn attr_floats(name: &str, values: &[f32]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    w.write_packed_float(7, values);
    w.write_int64(20, AttributeType::Floats as i64);
    w
}

/// Encode an `AttributeProto` holding repeated UTF-8 strings.
pub fn attr_strings(name: &str, values: &[&str]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string(1, name);
    for &s in values {
        w.write_string(9, s);
    }
    w.write_int64(20, AttributeType::Strings as i64);
    w
}

/// Encode a `TensorProto` initializer with inline little-endian `raw_data`.
pub fn encode_tensor_inline(name: &str, data_type: DataType, dims: &[i64], raw_data: &[u8]) -> ProtoWriter {
    let mut w = ProtoWriter::with_capacity(raw_data.len() + 64);
    for &d in dims {
        w.write_int64(1, d);
    }
    w.write_int64(2, data_type as i64);
    w.write_string(8, name);
    w.write_bytes(9, raw_data);
    w
}

/// Encode a `TensorProto` initializer referencing an external binary file.
pub fn encode_tensor_external(
    name: &str,
    data_type: DataType,
    dims: &[i64],
    location: &str,
    offset: u64,
    length: u64,
) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    for &d in dims {
        w.write_int64(1, d);
    }
    w.write_int64(2, data_type as i64);
    w.write_string(8, name);
    w.write_message(13, &encode_kv("location", location));
    w.write_message(13, &encode_kv("offset", &offset.to_string()));
    w.write_message(13, &encode_kv("length", &length.to_string()));
    w.write_int64(14, 1); // DataLocation::EXTERNAL = 1
    w
}

/// Helper to convert an `&[i8]` slice to raw two's-complement bytes.
pub fn i8_to_le_bytes(data: &[i8]) -> Vec<u8> {
    data.iter().map(|&v| v as u8).collect()
}

/// Helper to convert an `&[f32]` slice to packed little-endian bytes.
pub fn f32_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Helper to convert an `&[i64]` slice to packed little-endian bytes.
pub fn i64_to_le_bytes(data: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 8);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode a `NodeProto`.
pub fn encode_node(
    op_type: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: &[ProtoWriter],
) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    for &inp in inputs {
        w.write_string(1, inp);
    }
    for &out in outputs {
        w.write_string(2, out);
    }
    w.write_string(3, name);
    w.write_string(4, op_type);
    for attr in attributes {
        w.write_message(5, attr);
    }
    w
}

/// Encode a complete `ModelProto` wrapping a `GraphProto`.
pub fn encode_model(graph: &ProtoWriter, metadata: &[(&str, &str)], opset_version: i64) -> Vec<u8> {
    let mut w = ProtoWriter::with_capacity(graph.as_bytes().len() + 128);
    w.write_int64(1, ONNX_IR_VERSION);
    w.write_string(2, "rusket");
    w.write_string(3, env!("CARGO_PKG_VERSION"));
    w.write_string(4, "ai.rusket");
    w.write_int64(5, 1);
    w.write_message(7, graph);
    w.write_message(8, &encode_opset_import("", opset_version));
    for &(k, v) in metadata {
        w.write_message(14, &encode_kv(k, v));
    }
    w.finish()
}
