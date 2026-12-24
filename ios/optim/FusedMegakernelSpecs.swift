import Foundation

/// Stand-alone Metal benchmark kernels the on-device LLM can rewrite, compile via
/// `MTLDevice.makeLibrary(source:)`, verify against the reference output, and time.
///
/// They are synthetic: a 2048×2048 4-bit (Q4) matrix-vector product with different
/// epilogues, sharing one signature. They are not the kernels the engine runs (Magnitude
/// forms its own per-format kernels, e.g. `routed_gate_up_part` for IQ2_XS experts, and
/// tunes them at load), and a faster lab kernel does not change engine speed.
struct MegakernelSpec: Identifiable, Hashable {
    let id: String
    let displayName: String
    let functionName: String
    let summary: String
    let baselineMSL: String
    let optimizationHints: String
}

enum FusedMegakernelSpecs {
    static let all: [MegakernelSpec] = [
        fusedRmsNormSwiGluQ4,
        moeQ4Gemv,
        fusedRopeQkvQ4,
        fusedResidualNormOutQ4,
    ]

    /// 1. Fused RMSNorm + Gate/Up Q4 GEMV + SiLU activation.
    static let fusedRmsNormSwiGluQ4 = MegakernelSpec(
        id: "fused_rmsnorm_swiglu_q4",
        displayName: "Norm → Q4 matvec → SiLU",
        functionName: "moe_q4_gemv",
        summary: "RMS-normalizes the input, multiplies by a 4-bit weight matrix and applies SiLU, all in one dispatch. Stands in for an expert's gate/up projection.",
        baselineMSL: """
        #include <metal_stdlib>
        using namespace metal;

        kernel void moe_q4_gemv(
            device const uchar*  w_q4   [[buffer(0)]],
            device const half*   scales [[buffer(1)]],
            device const half*   x      [[buffer(2)]],
            device float*        y      [[buffer(3)]],
            constant uint&       N      [[buffer(4)]],
            constant uint&       K      [[buffer(5)]],
            uint                 gid    [[thread_position_in_grid]]
        ) {
            if (gid >= N) return;
            float ss = 0.0f;
            for (uint k = 0; k < K; k++) {
                float xv = float(x[k]);
                ss += xv * xv;
            }
            float inv_rms = rsqrt(ss / float(K) + 1e-6f);

            uint groups = K / 32;
            uint row_q_off = gid * (K / 2);
            uint row_s_off = gid * groups;
            float acc = 0.0f;
            for (uint g = 0; g < groups; g++) {
                float sc = float(scales[row_s_off + g]) * inv_rms;
                uint base_q = row_q_off + g * 16;
                uint base_x = g * 32;
                for (uint i = 0; i < 16; i++) {
                    uchar packed = w_q4[base_q + i];
                    float lo = float(int(packed & 0x0Fu) - 8) * sc;
                    float hi = float(int((packed >> 4) & 0x0Fu) - 8) * sc;
                    acc += lo * float(x[base_x + i * 2]);
                    acc += hi * float(x[base_x + i * 2 + 1]);
                }
            }
            y[gid] = acc / (1.0f + exp(-acc));
        }
        """,
        optimizationHints: "Cache normalized x in threadgroup memory once per threadgroup (shared across rows), use simd_sum + threadgroup reduction for RMS and dot products, and vectorize Q4 loads with uchar4/half4."
    )

    /// 2. Standalone Q4 MoE expert dequant-GEMV.
    static let moeQ4Gemv = MegakernelSpec(
        id: "moe_q4_gemv",
        displayName: "Q4 matvec (reference)",
        functionName: "moe_q4_gemv",
        summary: "Plain 4-bit matrix × vector, 2048×2048. The building block the other three add an epilogue to.",
        baselineMSL: MetalProfiler.defaultBaselineMSL,
        optimizationHints: "Use 1 threadgroup per output row (`threadgroup_position_in_grid`), `simd_sum` + `threadgroup float` reduction, vectorized `uchar4`/`half4` loads, and loop unrolling."
    )

    /// 3. Fused RoPE rotation + QKV Q4 projection.
    static let fusedRopeQkvQ4 = MegakernelSpec(
        id: "fused_rope_qkv_q4",
        displayName: "Q4 matvec → rotary",
        functionName: "moe_q4_gemv",
        summary: "4-bit matvec with a rotary-position epilogue applied in registers, like an attention Q/K projection.",
        baselineMSL: """
        #include <metal_stdlib>
        using namespace metal;

        kernel void moe_q4_gemv(
            device const uchar*  w_q4   [[buffer(0)]],
            device const half*   scales [[buffer(1)]],
            device const half*   x      [[buffer(2)]],
            device float*        y      [[buffer(3)]],
            constant uint&       N      [[buffer(4)]],
            constant uint&       K      [[buffer(5)]],
            uint                 gid    [[thread_position_in_grid]]
        ) {
            if (gid >= N) return;
            uint groups = K / 32;
            uint row_q_off = gid * (K / 2);
            uint row_s_off = gid * groups;
            float acc = 0.0f;
            for (uint g = 0; g < groups; g++) {
                float sc = float(scales[row_s_off + g]);
                uint base_q = row_q_off + g * 16;
                uint base_x = g * 32;
                for (uint i = 0; i < 16; i++) {
                    uchar packed = w_q4[base_q + i];
                    float lo = float(int(packed & 0x0Fu) - 8) * sc;
                    float hi = float(int((packed >> 4) & 0x0Fu) - 8) * sc;
                    acc += lo * float(x[base_x + i * 2]);
                    acc += hi * float(x[base_x + i * 2 + 1]);
                }
            }
            float theta = float(gid & 63u) * 0.015625f;
            float c = cos(theta);
            float s = sin(theta);
            y[gid] = acc * c + (float(x[gid % K]) * 0.01f) * s;
        }
        """,
        optimizationHints: "Use `simd_sum` across K with `uchar4`/`half4` loads and fuse fast `sincos(theta)` directly at epilogue writeout."
    )

    /// 4. Fused Attention Output Q4 Projection + Residual Add.
    static let fusedResidualNormOutQ4 = MegakernelSpec(
        id: "fused_residual_out_q4",
        displayName: "Q4 matvec → residual + softcap",
        functionName: "moe_q4_gemv",
        summary: "4-bit matvec that adds the residual and a tanh soft-cap before writing, like an attention output projection.",
        baselineMSL: """
        #include <metal_stdlib>
        using namespace metal;

        kernel void moe_q4_gemv(
            device const uchar*  w_q4   [[buffer(0)]],
            device const half*   scales [[buffer(1)]],
            device const half*   x      [[buffer(2)]],
            device float*        y      [[buffer(3)]],
            constant uint&       N      [[buffer(4)]],
            constant uint&       K      [[buffer(5)]],
            uint                 gid    [[thread_position_in_grid]]
        ) {
            if (gid >= N) return;
            uint groups = K / 32;
            uint row_q_off = gid * (K / 2);
            uint row_s_off = gid * groups;
            float acc = 0.0f;
            for (uint g = 0; g < groups; g++) {
                float sc = float(scales[row_s_off + g]);
                uint base_q = row_q_off + g * 16;
                uint base_x = g * 32;
                for (uint i = 0; i < 16; i++) {
                    uchar packed = w_q4[base_q + i];
                    float lo = float(int(packed & 0x0Fu) - 8) * sc;
                    float hi = float(int((packed >> 4) & 0x0Fu) - 8) * sc;
                    acc += lo * float(x[base_x + i * 2]);
                    acc += hi * float(x[base_x + i * 2 + 1]);
                }
            }
            float res = float(x[gid % K]);
            y[gid] = res + 30.0f * tanh(acc / 30.0f);
        }
        """,
        optimizationHints: "Tile K across SIMD lanes (`threadgroup_position_in_grid`), load 4 packed weight bytes (`uchar4`) per lane, accumulate in fp32, and fuse residual add + softcap on lane 0."
    )
}
