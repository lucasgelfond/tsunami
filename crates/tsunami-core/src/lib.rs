//! Architecture-neutral tensor, quantization, and model execution plan types.
//!
//! Designed so dense transformers, sparse MoE models (OLMoE, Qwen3-MoE, Qwen4-MoE),
//! hybrid attention/recurrent models, and looped (recurrent-depth) transformers all
//! share a single uniform `ForwardPlan` representation.

use serde::{Deserialize, Serialize};

/// Supported weight and activation storage formats (pinned to GGML v0.9.0 type IDs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4M3 = 43,
}

impl DType {
    pub fn from_ggml_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            34 => Some(Self::TQ1_0),
            35 => Some(Self::TQ2_0),
            39 => Some(Self::MXFP4),
            40 => Some(Self::NVFP4),
            41 => Some(Self::Q1_0),
            42 => Some(Self::Q2_0),
            43 => Some(Self::F8E4M3),
            _ => None,
        }
    }

    /// Number of scalar elements per quantization block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::F64
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F8E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL
            | Self::MXFP4 => 32,
            Self::NVFP4 | Self::Q2_0 => 64,
            Self::Q1_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ1M
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
        }
    }

    /// Encoded size in bytes of one quantization block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::I8 | Self::F8E4M3 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::MXFP4 => 17,
            Self::Q4_0 | Self::IQ4NL | Self::Q1_0 | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 | Self::NVFP4 => 36,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::IQ2XXS | Self::TQ1_0 => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::Q2K => 84,
            Self::IQ3XXS => 98,
            Self::Q3K | Self::IQ3S => 110,
            Self::IQ4XS => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::TQ2_0 => 66,
        }
    }

    /// Exact encoded byte size for `num_elements` (must be a multiple of `block_elements()`).
    pub fn byte_size(self, num_elements: u64) -> Option<u64> {
        let blk = self.block_elements() as u64;
        if num_elements % blk != 0 {
            return None;
        }
        Some((num_elements / blk) * self.block_bytes() as u64)
    }
}

/// Identifies a single routed expert in a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertId {
    /// Weight-block index (note: in looped models, multiple steps can reference the same block).
    pub block: u16,
    /// Expert index within that block (`0..num_experts`).
    pub expert: u16,
}

impl ExpertId {
    pub const fn new(block: u16, expert: u16) -> Self {
        Self { block, expert }
    }
}

/// Attention / sequence-mixing mechanism for a transformer block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MixerKind {
    /// Standard Multi-Head or Grouped-Query Attention with RoPE.
    Gqa {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        qk_norm: bool,
        sliding_window: Option<u32>,
    },
    /// Linear / recurrent attention (e.g. Gated DeltaNet / Mamba-2 hybrid layers).
    Recurrent {
        state_dim: u32,
        conv_kernel: u32,
    },
}

/// Feed-forward / MoE mechanism for a transformer block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    /// Standard dense SwiGLU FFN (always resident in VRAM).
    Dense { intermediate_dim: u32 },
    /// Sparse Mixture of Experts with optional always-on shared expert(s).
    MoE {
        num_experts: u32,
        experts_per_token: u32,
        expert_intermediate_dim: u32,
        shared_expert_intermediate_dim: Option<u32>,
        norm_topk_prob: bool,
    },
}

/// Weight definition of one unique transformer block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockSpec {
    pub block_id: u16,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

/// One execution step in a forward pass.
///
/// For standard dense/MoE models, `step i` executes `weight_block = i, kv_layer = i, loop_iter = 0`.
/// For **looped / recurrent-depth** models (e.g. Ouro, Huginn), multiple steps reference the same
/// `weight_block` with distinct `loop_iter` and either shared or distinct `kv_layer` slots!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForwardStep {
    pub weight_block: u16,
    pub kv_layer: u16,
    pub loop_iter: u16,
}

/// High-level model family classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFamily {
    Olmoe,
    Qwen3MoE,
    QwenDense,
    LlamaDense,
    LoopedTransformer,
    Generic,
}

/// Complete architectural specification of a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub family: ModelFamily,
    pub vocab_size: u32,
    pub hidden_dim: u32,
    pub rms_norm_eps: f32,
    pub max_context_len: u32,
    /// Unique weight blocks stored in `.tsu` / GGUF.
    pub blocks: Vec<BlockSpec>,
    /// Ordered execution schedule for one forward pass (supports looped depth!).
    pub schedule: Vec<ForwardStep>,
    /// Optional Multi-Token Prediction (MTP) / speculative head count.
    pub mtp_heads: u32,
}

impl ModelSpec {
    /// Total number of KV cache layers required by `schedule`.
    pub fn num_kv_layers(&self) -> usize {
        self.schedule
            .iter()
            .map(|s| s.kv_layer as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// Returns true if any block in the model has routed experts.
    pub fn has_moe(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| matches!(b.ffn, FfnKind::MoE { .. }))
    }

    /// Returns true if any weight block is executed more than once per forward pass.
    pub fn is_looped(&self) -> bool {
        self.schedule.len() > self.blocks.len()
    }

    /// Preset for **OLMoE-1B-7B** (ideal fast-to-test MoE: 16 layers, 64 experts, top-8, ~4 GB Q4).
    pub fn olmoe_1b_7b() -> Self {
        let num_layers = 16u16;
        let blocks = (0..num_layers)
            .map(|i| BlockSpec {
                block_id: i,
                mixer: MixerKind::Gqa {
                    num_heads: 16,
                    num_kv_heads: 16,
                    head_dim: 128,
                    rope_theta: 10_000.0,
                    qk_norm: true,
                    sliding_window: None,
                },
                ffn: FfnKind::MoE {
                    num_experts: 64,
                    experts_per_token: 8,
                    expert_intermediate_dim: 1024,
                    shared_expert_intermediate_dim: None,
                    norm_topk_prob: false,
                },
            })
            .collect();
        let schedule = (0..num_layers)
            .map(|i| ForwardStep {
                weight_block: i,
                kv_layer: i,
                loop_iter: 0,
            })
            .collect();
        Self {
            name: "OLMoE-1B-7B".into(),
            family: ModelFamily::Olmoe,
            vocab_size: 50_304,
            hidden_dim: 2048,
            rms_norm_eps: 1e-5,
            max_context_len: 4096,
            blocks,
            schedule,
            mtp_heads: 0,
        }
    }

    /// Preset for **Qwen3-30B-A3B** (48 layers, 128 experts, top-8, ~18 GB Q4 — prime SSD streaming target).
    pub fn qwen3_30b_a3b() -> Self {
        let num_layers = 48u16;
        let blocks = (0..num_layers)
            .map(|i| BlockSpec {
                block_id: i,
                mixer: MixerKind::Gqa {
                    num_heads: 32,
                    num_kv_heads: 4,
                    head_dim: 128,
                    rope_theta: 1_000_000.0,
                    qk_norm: true,
                    sliding_window: None,
                },
                ffn: FfnKind::MoE {
                    num_experts: 128,
                    experts_per_token: 8,
                    expert_intermediate_dim: 768,
                    shared_expert_intermediate_dim: None,
                    norm_topk_prob: true,
                },
            })
            .collect();
        let schedule = (0..num_layers)
            .map(|i| ForwardStep {
                weight_block: i,
                kv_layer: i,
                loop_iter: 0,
            })
            .collect();
        Self {
            name: "Qwen3-30B-A3B".into(),
            family: ModelFamily::Qwen3MoE,
            vocab_size: 151_936,
            hidden_dim: 2048,
            rms_norm_eps: 1e-6,
            max_context_len: 32_768,
            blocks,
            schedule,
            mtp_heads: 0,
        }
    }

    /// Construct a **looped (recurrent-depth)** dense or MoE transformer:
    /// `prelude` blocks run once, `recurrent_blocks` loop `num_loops` times, `coda` blocks run once.
    pub fn looped_dense(
        name: impl Into<String>,
        hidden_dim: u32,
        num_heads: u32,
        num_kv_heads: u32,
        intermediate_dim: u32,
        prelude: u16,
        recurrent: u16,
        coda: u16,
        num_loops: u16,
        distinct_kv_per_loop: bool,
    ) -> Self {
        let total_unique = prelude + recurrent + coda;
        let head_dim = hidden_dim / num_heads;
        let blocks = (0..total_unique)
            .map(|i| BlockSpec {
                block_id: i,
                mixer: MixerKind::Gqa {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rope_theta: 10_000.0,
                    qk_norm: false,
                    sliding_window: None,
                },
                ffn: FfnKind::Dense { intermediate_dim },
            })
            .collect();

        let mut schedule = Vec::new();
        let mut next_kv = 0u16;
        for b in 0..prelude {
            schedule.push(ForwardStep {
                weight_block: b,
                kv_layer: next_kv,
                loop_iter: 0,
            });
            next_kv += 1;
        }
        let rec_kv_base = next_kv;
        for iter in 0..num_loops {
            for r in 0..recurrent {
                let kv_layer = if distinct_kv_per_loop {
                    let k = next_kv;
                    next_kv += 1;
                    k
                } else {
                    rec_kv_base + r
                };
                schedule.push(ForwardStep {
                    weight_block: prelude + r,
                    kv_layer,
                    loop_iter: iter,
                });
            }
        }
        if !distinct_kv_per_loop {
            next_kv = rec_kv_base + recurrent;
        }
        for c in 0..coda {
            schedule.push(ForwardStep {
                weight_block: prelude + recurrent + c,
                kv_layer: next_kv,
                loop_iter: 0,
            });
            next_kv += 1;
        }

        Self {
            name: name.into(),
            family: ModelFamily::LoopedTransformer,
            vocab_size: 32_000,
            hidden_dim,
            rms_norm_eps: 1e-5,
            max_context_len: 4096,
            blocks,
            schedule,
            mtp_heads: 0,
        }
    }
}

/// Pluggable backend family (swappable across WebGPU, experimental WebNN, and future native Metal/ANE).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    WebGpu,
    WebNnNpu,
    WebNnGpu,
    Metal,
    AneCoreMl,
    CpuRef,
}

/// Hardware capabilities probed in the browser (WebGPU + optional WebNN + OPFS) or native host.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub adapter_name: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub supports_f16: bool,
    pub supports_subgroups: bool,
    pub supports_subgroup_matrix: bool,
    pub webnn_available: bool,
    pub webnn_devices: Vec<String>,
    pub webnn_webgpu_interop: bool,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub opfs_quota_bytes: u64,
    pub measured_opfs_read_mb_s: f64,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            adapter_name: "default-webgpu".into(),
            max_buffer_size: 1024 * 1024 * 1024,
            max_storage_buffer_binding_size: 512 * 1024 * 1024,
            supports_f16: true,
            supports_subgroups: true,
            supports_subgroup_matrix: false,
            webnn_available: false,
            webnn_devices: Vec::new(),
            webnn_webgpu_interop: false,
            vram_budget_bytes: 2 * 1024 * 1024 * 1024,
            ram_budget_bytes: 1024 * 1024 * 1024,
            opfs_quota_bytes: 32 * 1024 * 1024 * 1024,
            measured_opfs_read_mb_s: 2500.0,
        }
    }
}

/// Swappable compute backend boundary (`tsunami-webgpu`, `tsunami-webnn`, `tsunami-metal`, `tsunami-ane`).
pub trait ComputeBackend {
    type Buffer;
    type Error: core::fmt::Debug;

    fn kind(&self) -> BackendKind;
    fn allocate_buffer(&mut self, byte_len: u64) -> Result<Self::Buffer, Self::Error>;
    fn write_buffer(&mut self, buf: &mut Self::Buffer, offset: u64, data: &[u8]) -> Result<(), Self::Error>;
    fn read_buffer(&self, buf: &Self::Buffer, offset: u64, out: &mut [u8]) -> Result<(), Self::Error>;
}

/// Swappable speculative / MTP drafter sidecar (e.g. WebNN NPU in Chrome Canary, Core ML ANE on iOS/Mac,
/// or small WebGPU/Metal draft model) returning `k` candidate token IDs for parallel target verification.
pub trait DrafterBackend {
    type Error: core::fmt::Debug;

    fn kind(&self) -> BackendKind;
    fn draft_tokens(&mut self, context_tail: &[u32], k: usize) -> Result<Vec<u32>, Self::Error>;
}

/// Quantize `f32` values into GGML `Q4_0` blocks (32 elements -> 18 bytes: f16 scale + 16 packed nibbles).
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q4_0 input length must be multiple of 32");
    let num_blocks = src.len() / 32;
    let mut out = Vec::with_capacity(num_blocks * 18);
    for blk in src.chunks_exact(32) {
        let mut amax = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16_bits(d);
        out.extend_from_slice(&d_f16.to_le_bytes());
        for j in 0..16 {
            let x0 = (blk[j] * id + 8.5).floor().clamp(0.0, 15.0) as u8;
            let x1 = (blk[j + 16] * id + 8.5).floor().clamp(0.0, 15.0) as u8;
            out.push((x0 & 0x0F) | ((x1 & 0x0F) << 4));
        }
    }
    out
}

/// Dequantize GGML `Q4_0` bytes back to `f32`.
pub fn dequantize_q4_0(src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len() % 18, 0);
    let num_blocks = src.len() / 18;
    assert_eq!(out.len(), num_blocks * 32);
    for (b, blk) in src.chunks_exact(18).enumerate() {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = ((byte >> 4) & 0x0F) as i32 - 8;
            dst[j] = (lo as f32) * d;
            dst[j + 16] = (hi as f32) * d;
        }
    }
}

/// Exact encoded byte length of Tsunami's 4-byte-aligned split `WgpuQ4_0` layout:
/// - `[0 .. num_blocks * 16)`: 4-byte-aligned `qs` (`4 * u32` per 32-element block)
/// - `[num_blocks * 16 .. aligned_end)`: packed f16 `scales` (`2 * f16` per `u32`, padded to 4B)
///
/// Same byte footprint as raw GGML `Q4_0` (0% bloat), eliminates unaligned byte loads in WGSL,
/// and is bit-for-bit identical in dequantized values to GGML `Q4_0`.
pub const fn wgpu_q4_0_byte_len(ggml_q4_0_bytes: u64) -> u64 {
    let num_blocks = ggml_q4_0_bytes / 18;
    let raw = num_blocks * 16 + num_blocks * 2;
    (raw + 3) & !3
}

/// Offset of the packed f16 `scales` section inside a `WgpuQ4_0` buffer (always multiple of 16).
pub const fn wgpu_q4_0_scales_offset(ggml_q4_0_bytes: u64) -> u64 {
    (ggml_q4_0_bytes / 18) * 16
}

/// Repack raw GGML `Q4_0` (18-byte unaligned blocks) into Tsunami's 4-byte-aligned `WgpuQ4_0` layout.
pub fn repack_ggml_q4_0_to_wgpu(src: &[u8]) -> Vec<u8> {
    assert_eq!(src.len() % 18, 0, "GGML Q4_0 payload must be a multiple of 18 bytes");
    let num_blocks = src.len() / 18;
    let qs_bytes = num_blocks * 16;
    let total = wgpu_q4_0_byte_len(src.len() as u64) as usize;
    let mut out = vec![0u8; total];
    for (b, blk) in src.chunks_exact(18).enumerate() {
        // Copy 16 nibble bytes into 4-byte-aligned `qs` region
        out[b * 16..(b + 1) * 16].copy_from_slice(&blk[2..18]);
        // Copy 2-byte f16 scale into packed `scales` region
        out[qs_bytes + b * 2..qs_bytes + (b + 1) * 2].copy_from_slice(&blk[0..2]);
    }
    out
}

/// Dequantize Tsunami's `WgpuQ4_0` buffer back to `f32` (matches WGSL aligned kernels bit-for-bit).
pub fn dequantize_wgpu_q4_0(src: &[u8], num_blocks: usize, out: &mut [f32]) {
    let qs_bytes = num_blocks * 16;
    assert!(src.len() >= qs_bytes + num_blocks * 2);
    assert_eq!(out.len(), num_blocks * 32);
    for b in 0..num_blocks {
        let s_off = qs_bytes + b * 2;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[s_off], src[s_off + 1]]));
        let q_blk = &src[b * 16..(b + 1) * 16];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = q_blk[j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = ((byte >> 4) & 0x0F) as i32 - 8;
            dst[j] = (lo as f32) * d;
            dst[j + 16] = (hi as f32) * d;
        }
    }
}

/// IEEE 754 binary16 -> binary32 conversion (zero dependencies).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (rounded as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_looped_schedule() {
        let olmoe = ModelSpec::olmoe_1b_7b();
        assert!(olmoe.has_moe());
        assert!(!olmoe.is_looped());
        assert_eq!(olmoe.num_kv_layers(), 16);

        let qwen = ModelSpec::qwen3_30b_a3b();
        assert_eq!(qwen.blocks.len(), 48);

        let looped = ModelSpec::looped_dense("ouro-tiny", 512, 8, 4, 1536, 1, 2, 1, 4, true);
        assert!(looped.is_looped());
        assert!(!looped.has_moe());
        assert_eq!(looped.blocks.len(), 4);
        assert_eq!(looped.schedule.len(), 1 + 2 * 4 + 1);
        assert_eq!(looped.num_kv_layers(), 10);
    }

    #[test]
    fn q4_0_roundtrip_and_wgpu_repack_bit_exact_parity() {
        let src: Vec<f32> = (0..96).map(|i| (i as f32 - 48.0) * 0.07).collect();
        let ggml_q = quantize_q4_0(&src);
        assert_eq!(ggml_q.len(), 3 * 18);

        let mut ggml_deq = vec![0.0f32; 96];
        dequantize_q4_0(&ggml_q, &mut ggml_deq);
        for (a, b) in src.iter().zip(ggml_deq.iter()) {
            assert!((a - b).abs() < 0.45, "a={a}, b={b}");
        }

        // Verify WgpuQ4_0 split repack is 4-byte aligned and bit-for-bit identical to GGML Q4_0!
        let wgpu_q = repack_ggml_q4_0_to_wgpu(&ggml_q);
        assert_eq!(wgpu_q.len() % 4, 0);
        let mut wgpu_deq = vec![0.0f32; 96];
        dequantize_wgpu_q4_0(&wgpu_q, 3, &mut wgpu_deq);
        for (a, b) in ggml_deq.iter().zip(wgpu_deq.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "WgpuQ4_0 diverged from GGML Q4_0");
        }
    }
}
