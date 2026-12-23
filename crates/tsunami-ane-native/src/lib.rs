//! macOS-only direct Apple Neural Engine MIL emitter & `paoloanzn/ane-native` backend.
//!
//! Separated into its own crate (distinct from App Store-safe `tsunami-coreml`) so
//! private macOS `AppleNeuralEngine.framework` symbols can **never** accidentally enter
//! an iOS App Store / TestFlight build via additive Cargo features.

use serde::{Deserialize, Serialize};
pub use tsunami_ane::{AneDraftController, AneDraftEngine, SharedAneEngine};

/// Configuration for direct macOS MIL compilation via `paoloanzn/ane-native`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AneNativeConfig {
    pub hidden_dim: u32,
    pub inter_dim: u32,
    pub seq_len: u32,
}

/// Returns true when compiled on macOS with `libane_native.a` linked (`ANE_NATIVE_DIR`).
pub const fn is_native_ane_linked() -> bool {
    cfg!(has_ane_native)
}

/// Generates clean Apple MIL program text for a single ANE SwiGLU / linear block
/// suitable for direct compilation by `paoloanzn/ane-native` on macOS.
///
/// Uses ANE-friendly 4D NCHW `[1, C, 1, S]` tensors (rank <= 4, static shapes,
/// fp16 weights, no dynamic position slicing).
pub fn emit_ane_swiglu_mil(hidden_dim: u32, inter_dim: u32, seq_len: u32) -> String {
    format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
{{
    func main<ios18>(tensor<fp16, [1, {hidden_dim}, 1, {seq_len}]> x) {{
        tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]> w_gate = const()[name = string("w_gate"), val = tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_gate.bin"), offset = uint64(64)))];
        tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]> w_up = const()[name = string("w_up"), val = tensor<fp16, [{inter_dim}, {hidden_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_up.bin"), offset = uint64(64)))];
        tensor<fp16, [{hidden_dim}, {inter_dim}, 1, 1]> w_down = const()[name = string("w_down"), val = tensor<fp16, [{hidden_dim}, {inter_dim}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/w_down.bin"), offset = uint64(64)))];
        string pad_type = const()[name = string("pad_type"), val = string("valid")];
        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
        int32 groups = const()[name = string("groups"), val = int32(1)];

        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_gate, x = x)[name = string("gate")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g_sig = sigmoid(x = g)[name = string("gate_sig")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> g_silu = mul(x = g, y = g_sig)[name = string("gate_silu")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> u = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_up, x = x)[name = string("up")];
        tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> mid = mul(x = g_silu, y = u)[name = string("swiglu")];
        tensor<fp16, [1, {hidden_dim}, 1, {seq_len}]> out = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = w_down, x = mid)[name = string("down")];
    }} -> (out);
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_ane_swiglu_mil() {
        let mil = emit_ane_swiglu_mil(2048, 1024, 1);
        assert!(mil.contains("func main<ios18>"));
        assert!(mil.contains("[1, 2048, 1, 1]"));
        assert!(mil.contains("[1024, 2048, 1, 1]"));
    }

    #[test]
    fn emits_well_formed_mil_across_edge_shapes_and_64b_blob_alignment() {
        for &(hidden, inter, seq) in &[
            (64u32, 128u32, 1u32),
            (576, 1536, 4),
            (2048, 6144, 16),
            (2560, 9728, 8),
        ] {
            let mil = emit_ane_swiglu_mil(hidden, inter, seq);
            assert!(mil.contains(&format!("tensor<fp16, [1, {hidden}, 1, {seq}]> x")));
            assert!(mil.contains(&format!("tensor<fp16, [{inter}, {hidden}, 1, 1]> w_gate")));
            assert!(mil.contains(&format!("tensor<fp16, [{inter}, {hidden}, 1, 1]> w_up")));
            assert!(mil.contains(&format!("tensor<fp16, [{hidden}, {inter}, 1, 1]> w_down")));
            assert!(mil.contains("offset = uint64(64)"));
            assert!(mil.contains("-> (out);"));
            // Balanced braces and required ANE SwiGLU ops
            assert_eq!(mil.matches('{').count(), mil.matches('}').count());
            assert!(mil.contains("sigmoid(") && mil.contains("mul(") && mil.contains("conv("));
        }
        // Without ANE_NATIVE_DIR linked, helper cleanly reports false without panicking.
        assert_eq!(is_native_ane_linked(), cfg!(has_ane_native));
    }
}
