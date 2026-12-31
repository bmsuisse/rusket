//! Ergonomic ONNX opset-17 `GraphProto` builder with optional external-data spilling.

use crate::onnx::proto::{
    DataType, Dim, ONNX_OPSET_VERSION, ProtoWriter, attr_float, attr_int, attr_ints, attr_string, attr_strings,
    encode_model, encode_node, encode_tensor_external, encode_tensor_inline, encode_value_info, f32_to_le_bytes,
    i8_to_le_bytes, i64_to_le_bytes,
};

/// Default threshold above which a single initializer spills into an external data file (1.5 GiB).
pub const DEFAULT_EXTERNAL_THRESHOLD_BYTES: usize = 1_500_000_000;

/// Builder for a single ONNX `GraphProto` (opset 17).
#[derive(Debug)]
pub struct GraphBuilder {
    name: String,
    nodes: Vec<ProtoWriter>,
    initializers: Vec<ProtoWriter>,
    inputs: Vec<ProtoWriter>,
    outputs: Vec<ProtoWriter>,
    counter: usize,
    external_location: Option<String>,
    external_threshold: usize,
    inline_bytes: usize,
    external_bytes: Vec<u8>,
}

impl GraphBuilder {
    /// Create a new graph builder with the given graph name.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            counter: 0,
            external_location: None,
            external_threshold: DEFAULT_EXTERNAL_THRESHOLD_BYTES,
            inline_bytes: 0,
            external_bytes: Vec::new(),
        }
    }

    /// Enable automatic external-data spilling to `location` when a tensor exceeds `threshold_bytes`.
    pub fn with_external_data(mut self, location: &str, threshold_bytes: usize) -> Self {
        self.external_location = Some(location.to_owned());
        self.external_threshold = threshold_bytes;
        self
    }

    /// Allocate a unique intermediate tensor name.
    pub fn fresh(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}_{}", self.counter)
    }

    /// Register a graph input.
    pub fn add_input(&mut self, name: &str, dtype: DataType, shape: &[Dim]) {
        self.inputs.push(encode_value_info(name, dtype, shape));
    }

    /// Register a graph output.
    pub fn add_output(&mut self, name: &str, dtype: DataType, shape: &[Dim]) {
        self.outputs.push(encode_value_info(name, dtype, shape));
    }

    /// Add a `float32` tensor initializer (spilling to external data if configured and large).
    pub fn add_f32_tensor(&mut self, name: &str, dims: &[i64], data: &[f32]) -> String {
        let raw = f32_to_le_bytes(data);
        self.add_raw_tensor(name, DataType::Float, dims, &raw);
        name.to_owned()
    }

    /// Add an `int8` tensor initializer.
    pub fn add_i8_tensor(&mut self, name: &str, dims: &[i64], data: &[i8]) -> String {
        let raw = i8_to_le_bytes(data);
        self.add_raw_tensor(name, DataType::Int8, dims, &raw);
        name.to_owned()
    }

    /// Add an `int64` tensor initializer.
    pub fn add_i64_tensor(&mut self, name: &str, dims: &[i64], data: &[i64]) -> String {
        let raw = i64_to_le_bytes(data);
        self.add_raw_tensor(name, DataType::Int64, dims, &raw);
        name.to_owned()
    }

    /// Add a scalar `float32` initializer.
    pub fn add_f32_scalar(&mut self, name: &str, value: f32) -> String {
        self.add_f32_tensor(name, &[], &[value])
    }

    fn add_raw_tensor(&mut self, name: &str, dtype: DataType, dims: &[i64], raw: &[u8]) {
        if let Some(ref loc) = self.external_location
            && !raw.is_empty()
            && (raw.len() >= self.external_threshold
                || self.inline_bytes.saturating_add(raw.len()) > self.external_threshold)
        {
            let offset = self.external_bytes.len() as u64;
            let length = raw.len() as u64;
            self.external_bytes.extend_from_slice(raw);
            self.initializers
                .push(encode_tensor_external(name, dtype, dims, loc, offset, length));
        } else {
            self.inline_bytes = self.inline_bytes.saturating_add(raw.len());
            self.initializers.push(encode_tensor_inline(name, dtype, dims, raw));
        }
    }

    /// Append a raw ONNX node and return its primary output name.
    pub fn add_node(&mut self, op_type: &str, inputs: &[&str], outputs: &[&str], attrs: &[ProtoWriter]) {
        let node_name = self.fresh(op_type);
        self.nodes
            .push(encode_node(op_type, &node_name, inputs, outputs, attrs));
    }

    /// Emit `Gather(data, indices, axis=axis)`.
    pub fn gather(&mut self, data: &str, indices: &str, axis: i64) -> String {
        let out = self.fresh("gather");
        self.add_node("Gather", &[data, indices], &[&out], &[attr_int("axis", axis)]);
        out
    }

    /// Emit `Cast(x, to=to)`.
    pub fn cast(&mut self, x: &str, to: DataType) -> String {
        let out = self.fresh("cast");
        self.add_node("Cast", &[x], &[&out], &[attr_int("to", to as i64)]);
        out
    }

    /// Emit `MatMul(a, b)`.
    pub fn matmul(&mut self, a: &str, b: &str) -> String {
        let out = self.fresh("matmul");
        self.add_node("MatMul", &[a, b], &[&out], &[]);
        out
    }

    /// Emit `Add(a, b)`.
    pub fn add(&mut self, a: &str, b: &str) -> String {
        let out = self.fresh("add");
        self.add_node("Add", &[a, b], &[&out], &[]);
        out
    }

    /// Emit `Sub(a, b)`.
    pub fn sub(&mut self, a: &str, b: &str) -> String {
        let out = self.fresh("sub");
        self.add_node("Sub", &[a, b], &[&out], &[]);
        out
    }

    /// Emit `Mul(a, b)`.
    pub fn mul(&mut self, a: &str, b: &str) -> String {
        let out = self.fresh("mul");
        self.add_node("Mul", &[a, b], &[&out], &[]);
        out
    }

    /// Emit `Relu(x)`.
    pub fn relu(&mut self, x: &str) -> String {
        let out = self.fresh("relu");
        self.add_node("Relu", &[x], &[&out], &[]);
        out
    }

    /// Emit `Tanh(x)`.
    pub fn tanh(&mut self, x: &str) -> String {
        let out = self.fresh("tanh");
        self.add_node("Tanh", &[x], &[&out], &[]);
        out
    }

    /// Emit `Sigmoid(x)`.
    pub fn sigmoid(&mut self, x: &str) -> String {
        let out = self.fresh("sigmoid");
        self.add_node("Sigmoid", &[x], &[&out], &[]);
        out
    }

    /// Emit `Softmax(x, axis=axis)`.
    pub fn softmax(&mut self, x: &str, axis: i64) -> String {
        let out = self.fresh("softmax");
        self.add_node("Softmax", &[x], &[&out], &[attr_int("axis", axis)]);
        out
    }

    /// Emit opset-17 tanh-approximation GELU: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    pub fn gelu_tanh(&mut self, x: &str) -> String {
        let n_half = self.fresh("gelu_half");
        let c_half = self.add_f32_scalar(&n_half, 0.5);
        let n_one = self.fresh("gelu_one");
        let c_one = self.add_f32_scalar(&n_one, 1.0);
        let n_alpha = self.fresh("gelu_alpha");
        let c_alpha = self.add_f32_scalar(&n_alpha, 0.044_715);
        let n_k = self.fresh("gelu_k");
        let c_k = self.add_f32_scalar(&n_k, 0.797_884_6);

        let x2 = self.mul(x, x);
        let x3 = self.mul(&x2, x);
        let inner = self.mul(&x3, &c_alpha);
        let sum = self.add(x, &inner);
        let scaled = self.mul(&sum, &c_k);
        let t = self.tanh(&scaled);
        let one_plus = self.add(&c_one, &t);
        let half_x = self.mul(x, &c_half);
        self.mul(&half_x, &one_plus)
    }

    /// Emit opset-17 `LayerNormalization(x, gamma, beta, axis=-1, epsilon=eps)`.
    pub fn layer_norm(&mut self, x: &str, gamma: &str, beta: &str, eps: f32) -> String {
        let out = self.fresh("ln");
        self.add_node(
            "LayerNormalization",
            &[x, gamma, beta],
            &[&out],
            &[
                attr_int("axis", -1),
                attr_float("epsilon", eps),
                attr_int("stash_type", 1),
            ],
        );
        out
    }

    /// Emit `ReduceSum(x, axes_tensor, keepdims=keepdims)` (opset-13+ interface).
    pub fn reduce_sum(&mut self, x: &str, axes: &[i64], keepdims: bool) -> String {
        let n_axes = self.fresh("axes");
        let axes_name = self.add_i64_tensor(&n_axes, &[axes.len() as i64], axes);
        let out = self.fresh("rsum");
        self.add_node(
            "ReduceSum",
            &[x, &axes_name],
            &[&out],
            &[attr_int("keepdims", if keepdims { 1 } else { 0 })],
        );
        out
    }

    /// Emit `Unsqueeze(x, axes_tensor)` (opset-13+ interface).
    pub fn unsqueeze(&mut self, x: &str, axes: &[i64]) -> String {
        let n_axes = self.fresh("unsq_axes");
        let axes_name = self.add_i64_tensor(&n_axes, &[axes.len() as i64], axes);
        let out = self.fresh("unsqueeze");
        self.add_node("Unsqueeze", &[x, &axes_name], &[&out], &[]);
        out
    }

    /// Emit `Squeeze(x, axes_tensor)` (opset-13+ interface).
    pub fn squeeze(&mut self, x: &str, axes: &[i64]) -> String {
        let n_axes = self.fresh("sq_axes");
        let axes_name = self.add_i64_tensor(&n_axes, &[axes.len() as i64], axes);
        let out = self.fresh("squeeze");
        self.add_node("Squeeze", &[x, &axes_name], &[&out], &[]);
        out
    }

    /// Emit `Transpose(x, perm=perm)`.
    pub fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        let out = self.fresh("transpose");
        self.add_node("Transpose", &[x], &[&out], &[attr_ints("perm", perm)]);
        out
    }

    /// Emit `Reshape(x, shape_tensor)`.
    pub fn reshape(&mut self, x: &str, shape: &str) -> String {
        let out = self.fresh("reshape");
        self.add_node("Reshape", &[x, shape], &[&out], &[]);
        out
    }

    /// Emit `GRU(x, w, r, b, seq_lens, h0)` with `linear_before_reset=1` (gate order `[z, r, h]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gru(
        &mut self,
        x: &str,
        w: &str,
        r: &str,
        b: &str,
        seq_lens: &str,
        h0: &str,
        hidden_size: usize,
    ) -> (String, String) {
        let y = self.fresh("gru_y");
        let y_h = self.fresh("gru_yh");
        self.add_node(
            "GRU",
            &[x, w, r, b, seq_lens, h0],
            &[&y, &y_h],
            &[
                attr_int("hidden_size", hidden_size as i64),
                attr_string("direction", "forward"),
                attr_int("layout", 0),
                attr_int("linear_before_reset", 1),
                attr_strings("activations", &["Sigmoid", "Tanh"]),
            ],
        );
        (y, y_h)
    }

    /// Finalize the graph into `(model_onnx_bytes, external_data_bytes)`.
    pub fn finish(self, metadata: &[(&str, &str)]) -> (Vec<u8>, Vec<u8>) {
        let mut g = ProtoWriter::new();
        for node in &self.nodes {
            g.write_message(1, node);
        }
        g.write_string(2, &self.name);
        for init in &self.initializers {
            g.write_message(5, init);
        }
        // NOTE: GraphProto.input is field 11, GraphProto.output is field 12.
        for inp in &self.inputs {
            g.write_message(11, inp);
        }
        for out in &self.outputs {
            g.write_message(12, out);
        }
        let model_bytes = encode_model(&g, metadata, ONNX_OPSET_VERSION);
        (model_bytes, self.external_bytes)
    }
}
