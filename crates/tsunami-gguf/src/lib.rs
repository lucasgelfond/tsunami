//! Streaming GGUF v2/v3 header parser and Tsunami Packed Format (`.tsu`) repacker.
//!
//! Why repack GGUF -> `.tsu` on browser ingest?
//! Standard GGUF stores all experts of `blk.{L}.ffn_gate_exps` together, then all of
//! `ffn_up_exps`, then `ffn_down_exps`. Reading one expert at runtime requires 3 scattered
//! reads. Tsunami's `.tsu` layout bundles `(gate, up, down)` for each `(block, expert)`
//! into a single **4 KiB-aligned contiguous span** so every OPFS cache miss is a single
//! `FileSystemSyncAccessHandle.read()` straight into a staging buffer — while only needing
//! 1 layer of scratch memory during download (1x OPFS disk usage, not 2x!).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tsunami_core::{
    repack_ggml_q4_0_to_wgpu, wgpu_q4_0_byte_len, BlockSpec, DType, ExpertId, FfnKind, ForwardStep,
    MixerKind, ModelFamily, ModelSpec,
};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const TSU_MAGIC: &[u8; 4] = b"TSU1";
pub const TSU_ALIGNMENT: u64 = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    UnexpectedEof,
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    InvalidUtf8,
    UnknownValueType(u32),
    UnknownDType(u32),
    InvalidTensorSize(String),
}

impl core::fmt::Display for GgufError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for GgufError {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayLen(usize),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) => u32::try_from(v).ok(),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: DType,
    /// Offset relative to `data_offset` in the GGUF file.
    pub rel_offset: u64,
    /// Exact encoded byte size of this tensor.
    pub byte_len: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.pos + n > self.buf.len() {
            return Err(GgufError::UnexpectedEof);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| GgufError::InvalidUtf8)
    }

    fn skip_value(&mut self, ty: u32) -> Result<(), GgufError> {
        match ty {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            8 => {
                let len = self.u64()? as usize;
                self.take(len)?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let len = self.u64()? as usize;
                for _ in 0..len {
                    self.skip_value(elem_ty)?;
                }
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            other => return Err(GgufError::UnknownValueType(other)),
        }
        Ok(())
    }

    fn metadata_value(&mut self, ty: u32) -> Result<MetadataValue, GgufError> {
        Ok(match ty {
            0 => MetadataValue::U8(self.u8()?),
            1 => MetadataValue::I8(self.u8()? as i8),
            2 => MetadataValue::U16(self.u16()?),
            3 => MetadataValue::I16(self.u16()? as i16),
            4 => MetadataValue::U32(self.u32()?),
            5 => MetadataValue::I32(self.u32()? as i32),
            6 => MetadataValue::F32(self.f32()?),
            7 => MetadataValue::Bool(self.u8()? != 0),
            8 => MetadataValue::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let len = self.u64()? as usize;
                for _ in 0..len {
                    self.skip_value(elem_ty)?;
                }
                MetadataValue::ArrayLen(len)
            }
            10 => MetadataValue::U64(self.u64()?),
            11 => MetadataValue::I64(self.u64()? as i64),
            12 => MetadataValue::F64(self.f64()?),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}

pub const fn align_up(v: u64, align: u64) -> u64 {
    if align == 0 {
        v
    } else {
        (v + align - 1) & !(align - 1)
    }
}

impl GgufHeader {
    /// Parse a GGUF v2/v3 header from the leading bytes of a file (e.g. an HTTP `Range: bytes=0-...`).
    pub fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        let mut c = Cursor::new(bytes);
        let magic: [u8; 4] = c.take(4)?.try_into().unwrap();
        if &magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = c.u64()? as usize;
        let kv_count = c.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.metadata_value(ty)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_u32)
            .map(u64::from)
            .unwrap_or(32);

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut num_elems = 1u64;
            for _ in 0..n_dims {
                let d = c.u64()?;
                dims.push(d);
                num_elems = num_elems
                    .checked_mul(d)
                    .ok_or_else(|| GgufError::InvalidTensorSize(name.clone()))?;
            }
            let raw_dtype = c.u32()?;
            let dtype = DType::from_ggml_u32(raw_dtype).ok_or(GgufError::UnknownDType(raw_dtype))?;
            let rel_offset = c.u64()?;
            let byte_len = dtype
                .byte_size(num_elems)
                .ok_or_else(|| GgufError::InvalidTensorSize(name.clone()))?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                rel_offset,
                byte_len,
            });
        }

        let data_offset = align_up(c.pos as u64, alignment);
        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    /// Infer a `ModelSpec` (supporting dense, MoE, hybrid, and looped metadata) from GGUF KV pairs.
    pub fn infer_model_spec(&self) -> ModelSpec {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .unwrap_or("generic");
        let name = self
            .metadata
            .get("general.name")
            .and_then(MetadataValue::as_str)
            .unwrap_or(arch)
            .to_owned();

        let get_u32 = |suffix: &str, default: u32| -> u32 {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(MetadataValue::as_u32)
                .unwrap_or(default)
        };
        let get_f32 = |suffix: &str, default: f32| -> f32 {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(MetadataValue::as_f32)
                .unwrap_or(default)
        };

        let block_count = get_u32("block_count", 16) as u16;
        let hidden_dim = get_u32("embedding_length", 2048);
        let num_heads = get_u32("attention.head_count", 16);
        let num_kv_heads = get_u32("attention.head_count_kv", num_heads);
        let head_dim = get_u32("attention.key_length", hidden_dim / num_heads.max(1));
        let rope_theta = get_f32("rope.freq_base", 10_000.0);
        let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon", 1e-5);
        let max_context_len = get_u32("context_length", 4096);
        let vocab_size = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                MetadataValue::ArrayLen(n) => Some(*n as u32),
                _ => None,
            })
            .unwrap_or_else(|| get_u32("vocab_size", 32_000));

        let expert_count = get_u32("expert_count", 0);
        let experts_used = get_u32("expert_used_count", 0);
        let ffn_dim = get_u32("feed_forward_length", hidden_dim * 4);
        let expert_ffn_dim = get_u32("expert_feed_forward_length", ffn_dim);
        let shared_ffn = self
            .metadata
            .get(&format!("{arch}.expert_shared_feed_forward_length"))
            .and_then(MetadataValue::as_u32);
        let mtp_heads = get_u32("nextn_predict_layers", 0);
        let loop_count = get_u32("recurrent_depth.loop_count", 1) as u16;

        let family = match arch {
            "olmoe" => ModelFamily::Olmoe,
            "qwen3moe" | "qwen2moe" | "qwen3next" => ModelFamily::Qwen3MoE,
            "qwen2" | "qwen3" => ModelFamily::QwenDense,
            "llama" => ModelFamily::LlamaDense,
            _ if loop_count > 1 => ModelFamily::LoopedTransformer,
            _ => ModelFamily::Generic,
        };

        let qk_norm = matches!(family, ModelFamily::Olmoe | ModelFamily::Qwen3MoE);
        let norm_topk_prob = matches!(family, ModelFamily::Qwen3MoE);

        let blocks: Vec<BlockSpec> = (0..block_count)
            .map(|i| BlockSpec {
                block_id: i,
                mixer: MixerKind::Gqa {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rope_theta,
                    qk_norm,
                    sliding_window: None,
                },
                ffn: if expert_count > 0 {
                    FfnKind::MoE {
                        num_experts: expert_count,
                        experts_per_token: experts_used.max(1),
                        expert_intermediate_dim: expert_ffn_dim,
                        shared_expert_intermediate_dim: shared_ffn,
                        norm_topk_prob,
                    }
                } else {
                    FfnKind::Dense {
                        intermediate_dim: ffn_dim,
                    }
                },
            })
            .collect();

        let mut schedule = Vec::new();
        let mut kv_layer = 0u16;
        for iter in 0..loop_count.max(1) {
            for b in 0..block_count {
                schedule.push(ForwardStep {
                    weight_block: b,
                    kv_layer,
                    loop_iter: iter,
                });
                kv_layer += 1;
            }
        }

        ModelSpec {
            name,
            family,
            vocab_size,
            hidden_dim,
            rms_norm_eps,
            max_context_len,
            blocks,
            schedule,
            mtp_heads,
        }
    }
}

/// Byte range inside the source GGUF file (for streaming HTTP `Range` fetches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSpan {
    pub offset: u64,
    pub len: u64,
}

/// Location of a resident tensor in `resident.tsu`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentEntry {
    pub name: String,
    pub dtype: DType,
    pub dims: Vec<u64>,
    pub src: FileSpan,
    pub dst_offset: u64,
    pub byte_len: u64,
}

/// Contiguous 4 KiB-aligned bundle of `(gate, up, down)` for one `(block, expert)` in `experts.tsu`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleEntry {
    pub id: ExpertId,
    pub dtype: DType,
    /// Offset & total aligned size inside `experts.tsu` (always a multiple of `TSU_ALIGNMENT`).
    pub dst_offset: u64,
    pub aligned_byte_len: u64,
    /// Sub-offsets inside the contiguous bundle.
    pub gate_in_bundle: u64,
    pub gate_len: u64,
    pub up_in_bundle: u64,
    pub up_len: u64,
    pub down_in_bundle: u64,
    pub down_len: u64,
    /// Source GGUF spans to read during streaming repack.
    pub src_gate: FileSpan,
    pub src_up: FileSpan,
    pub src_down: FileSpan,
}

/// Complete manifest & streaming repack plan generated from a GGUF header alone.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RepackPlan {
    pub spec: ModelSpec,
    pub resident: Vec<ResidentEntry>,
    pub resident_total_bytes: u64,
    pub experts: Vec<ExpertBundleEntry>,
    pub experts_total_bytes: u64,
    /// Maximum per-layer scratch bytes needed to repack with 1x disk footprint.
    pub max_layer_scratch_bytes: u64,
}

/// Parse tensor name `blk.{L}.ffn_{gate|up|down}_exps.weight` (stacked 3D expert tensor in GGUF)
/// or `blk.{L}.ffn_{gate|up|down}.{E}.weight` (per-expert split tensors in older GGUFs).
fn classify_expert_tensor(name: &str) -> Option<(u16, &'static str, Option<u16>)> {
    let rest = name.strip_prefix("blk.")?;
    let (blk_str, tail) = rest.split_once('.')?;
    let block: u16 = blk_str.parse().ok()?;
    for kind in ["gate", "up", "down"] {
        if tail == format!("ffn_{kind}_exps.weight") {
            return Some((block, kind, None));
        }
        if let Some(after) = tail.strip_prefix(&format!("ffn_{kind}.")) {
            if let Some(exp_str) = after.strip_suffix(".weight") {
                if let Ok(exp) = exp_str.parse::<u16>() {
                    return Some((block, kind, Some(exp)));
                }
            }
        }
    }
    None
}

impl RepackPlan {
    /// Plan a streaming GGUF -> `.tsu` repack from only the parsed GGUF header.
    pub fn from_gguf(header: &GgufHeader) -> Self {
        let spec = header.infer_model_spec();
        let mut resident = Vec::new();
        let mut resident_cursor = 0u64;

        // Collect stacked `[cols, rows, num_experts]` or split per-expert spans.
        let mut expert_parts: BTreeMap<ExpertId, (Option<(DType, FileSpan)>, Option<(DType, FileSpan)>, Option<(DType, FileSpan)>)> =
            BTreeMap::new();

        for t in &header.tensors {
            let abs_off = header.data_offset + t.rel_offset;
            if let Some((block, kind, maybe_exp)) = classify_expert_tensor(&t.name) {
                match maybe_exp {
                    Some(exp) => {
                        let entry = expert_parts.entry(ExpertId::new(block, exp)).or_default();
                        let span = Some((t.dtype, FileSpan { offset: abs_off, len: t.byte_len }));
                        match kind {
                            "gate" => entry.0 = span,
                            "up" => entry.1 = span,
                            "down" => entry.2 = span,
                            _ => {}
                        }
                    }
                    None => {
                        // Stacked 3D GGUF expert tensor: last dim is `num_experts`.
                        let num_experts = t.dims.last().copied().unwrap_or(1);
                        let per_expert_bytes = t.byte_len / num_experts.max(1);
                        for exp in 0..num_experts {
                            let entry = expert_parts
                                .entry(ExpertId::new(block, exp as u16))
                                .or_default();
                            let span = Some((
                                t.dtype,
                                FileSpan {
                                    offset: abs_off + exp * per_expert_bytes,
                                    len: per_expert_bytes,
                                },
                            ));
                            match kind {
                                "gate" => entry.0 = span,
                                "up" => entry.1 = span,
                                "down" => entry.2 = span,
                                _ => {}
                            }
                        }
                    }
                }
            } else {
                let dst_offset = align_up(resident_cursor, 256);
                let packed_len = if t.dtype == DType::Q4_0 {
                    wgpu_q4_0_byte_len(t.byte_len)
                } else {
                    t.byte_len
                };
                resident.push(ResidentEntry {
                    name: t.name.clone(),
                    dtype: t.dtype,
                    dims: t.dims.clone(),
                    src: FileSpan {
                        offset: abs_off,
                        len: t.byte_len,
                    },
                    dst_offset,
                    byte_len: packed_len,
                });
                resident_cursor = dst_offset + packed_len;
            }
        }

        let mut experts = Vec::with_capacity(expert_parts.len());
        let mut experts_cursor = 0u64;
        let mut per_layer_bytes: BTreeMap<u16, u64> = BTreeMap::new();

        for (id, (gate, up, down)) in expert_parts {
            let (Some((dtype, src_gate)), Some((_, src_up)), Some((_, src_down))) = (gate, up, down)
            else {
                continue;
            };
            let packed_len = |raw_len: u64| -> u64 {
                if dtype == DType::Q4_0 {
                    wgpu_q4_0_byte_len(raw_len)
                } else {
                    raw_len
                }
            };
            let gate_len = packed_len(src_gate.len);
            let up_len = packed_len(src_up.len);
            let down_len = packed_len(src_down.len);
            let gate_in_bundle = 0u64;
            let up_in_bundle = align_up(gate_len, 256);
            let down_in_bundle = align_up(up_in_bundle + up_len, 256);
            let raw_total = down_in_bundle + down_len;
            let aligned_byte_len = align_up(raw_total, TSU_ALIGNMENT);

            experts.push(ExpertBundleEntry {
                id,
                dtype,
                dst_offset: experts_cursor,
                aligned_byte_len,
                gate_in_bundle,
                gate_len,
                up_in_bundle,
                up_len,
                down_in_bundle,
                down_len,
                src_gate,
                src_up,
                src_down,
            });
            experts_cursor += aligned_byte_len;
            *per_layer_bytes.entry(id.block).or_default() += aligned_byte_len;
        }

        let max_layer_scratch_bytes = per_layer_bytes.values().copied().max().unwrap_or(0);
        Self {
            spec,
            resident,
            resident_total_bytes: align_up(resident_cursor, TSU_ALIGNMENT),
            experts,
            experts_total_bytes: experts_cursor,
            max_layer_scratch_bytes,
        }
    }

    /// Execute the repack in-memory (repacks GGML `Q4_0` into 4-byte-aligned `WgpuQ4_0`
    /// and packs each expert's `(gate, up, down)` into one 4 KiB-aligned contiguous chunk).
    pub fn repack_bytes(&self, gguf_bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let mut resident_out = vec![0u8; self.resident_total_bytes as usize];
        for r in &self.resident {
            let src = &gguf_bytes[r.src.offset as usize..(r.src.offset + r.src.len) as usize];
            if r.dtype == DType::Q4_0 {
                let packed = repack_ggml_q4_0_to_wgpu(src);
                resident_out[r.dst_offset as usize..r.dst_offset as usize + packed.len()]
                    .copy_from_slice(&packed);
            } else {
                let dst =
                    &mut resident_out[r.dst_offset as usize..(r.dst_offset + r.byte_len) as usize];
                dst.copy_from_slice(src);
            }
        }

        let mut experts_out = vec![0u8; self.experts_total_bytes as usize];
        for e in &self.experts {
            let base = e.dst_offset as usize;
            let copy = |dst_buf: &mut [u8], rel: u64, span: FileSpan| {
                let s = &gguf_bytes[span.offset as usize..(span.offset + span.len) as usize];
                if e.dtype == DType::Q4_0 {
                    let packed = repack_ggml_q4_0_to_wgpu(s);
                    dst_buf[base + rel as usize..base + rel as usize + packed.len()]
                        .copy_from_slice(&packed);
                } else {
                    let d = &mut dst_buf
                        [base + rel as usize..base + rel as usize + span.len as usize];
                    d.copy_from_slice(s);
                }
            };
            copy(&mut experts_out, e.gate_in_bundle, e.src_gate);
            copy(&mut experts_out, e.up_in_bundle, e.src_up);
            copy(&mut experts_out, e.down_in_bundle, e.src_down);
        }
        (resident_out, experts_out)
    }

    /// Look up the contiguous `.tsu` bundle entry for a specific expert.
    pub fn find_expert(&self, id: ExpertId) -> Option<&ExpertBundleEntry> {
        self.experts
            .binary_search_by_key(&id, |e| e.id)
            .ok()
            .map(|idx| &self.experts[idx])
    }
}

/// Minimal synthetic GGUF v3 builder for deterministic unit tests & browser synthetic benchmarks.
pub fn build_synthetic_gguf(
    metadata: &[(&str, MetadataValue)],
    tensors: &[(&str, &[u64], DType, &[u8])],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    for (k, v) in metadata {
        write_str(&mut out, k);
        match v {
            MetadataValue::U32(n) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            MetadataValue::F32(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::String(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                write_str(&mut out, s);
            }
            _ => panic!("unsupported synthetic metadata type in helper"),
        }
    }

    let alignment = 32u64;
    let mut rel_offset = 0u64;
    let mut padded_offsets = Vec::with_capacity(tensors.len());
    for (name, dims, dtype, data) in tensors {
        write_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*dtype as u32).to_le_bytes());
        let off = align_up(rel_offset, alignment);
        out.extend_from_slice(&off.to_le_bytes());
        padded_offsets.push(off);
        rel_offset = off + data.len() as u64;
    }

    let data_offset = align_up(out.len() as u64, alignment) as usize;
    out.resize(data_offset, 0);
    for ((_, _, _, data), off) in tensors.iter().zip(padded_offsets) {
        let abs = data_offset + off as usize;
        if out.len() < abs {
            out.resize(abs, 0);
        }
        out.extend_from_slice(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tsunami_core::quantize_q4_0;

    #[test]
    fn synthetic_moe_gguf_repacks_to_contiguous_aligned_experts() {
        // 1 block, 4 experts, hidden=32, inter=32 (Q4_0: 32*32 = 1024 elems -> 576 bytes per matrix)
        let num_experts = 4u64;
        let per_mat = 576usize;
        let mut gate_all = Vec::with_capacity(per_mat * 4);
        let mut up_all = Vec::with_capacity(per_mat * 4);
        let mut down_all = Vec::with_capacity(per_mat * 4);

        for e in 0..4 {
            let vals: Vec<f32> = (0..1024).map(|i| ((i % 7) as f32 + e as f32) * 0.05).collect();
            gate_all.extend_from_slice(&quantize_q4_0(&vals));
            let vals_up: Vec<f32> = (0..1024).map(|i| ((i % 5) as f32 - e as f32) * 0.05).collect();
            up_all.extend_from_slice(&quantize_q4_0(&vals_up));
            let vals_dn: Vec<f32> = (0..1024).map(|i| ((i % 3) as f32 + 1.0 + e as f32) * 0.05).collect();
            down_all.extend_from_slice(&quantize_q4_0(&vals_dn));
        }

        let router_bytes = vec![0xABu8; 32 * 4 * 4]; // f32 [32, 4]
        let gguf = build_synthetic_gguf(
            &[
                ("general.architecture", MetadataValue::String("olmoe".into())),
                ("general.name", MetadataValue::String("olmoe-micro".into())),
                ("olmoe.block_count", MetadataValue::U32(1)),
                ("olmoe.embedding_length", MetadataValue::U32(32)),
                ("olmoe.attention.head_count", MetadataValue::U32(4)),
                ("olmoe.expert_count", MetadataValue::U32(4)),
                ("olmoe.expert_used_count", MetadataValue::U32(2)),
                ("olmoe.expert_feed_forward_length", MetadataValue::U32(32)),
            ],
            &[
                ("blk.0.ffn_gate_inp.weight", &[32, 4], DType::F32, &router_bytes),
                ("blk.0.ffn_gate_exps.weight", &[32, 32, num_experts], DType::Q4_0, &gate_all),
                ("blk.0.ffn_up_exps.weight", &[32, 32, num_experts], DType::Q4_0, &up_all),
                ("blk.0.ffn_down_exps.weight", &[32, 32, num_experts], DType::Q4_0, &down_all),
            ],
        );

        let header = GgufHeader::parse(&gguf).expect("parse synthetic GGUF");
        let plan = RepackPlan::from_gguf(&header);

        assert_eq!(plan.spec.family, ModelFamily::Olmoe);
        assert_eq!(plan.resident.len(), 1);
        assert_eq!(plan.experts.len(), 4);

        let (resident_tsu, experts_tsu) = plan.repack_bytes(&gguf);
        assert_eq!(&resident_tsu[..router_bytes.len()], &router_bytes[..]);

        // Verify expert #2 is 4 KiB-aligned and decodes bit-identically to raw GGML Q4_0!
        let e2 = plan.find_expert(ExpertId::new(0, 2)).unwrap();
        assert_eq!(e2.dst_offset % TSU_ALIGNMENT, 0);
        assert_eq!(e2.aligned_byte_len % TSU_ALIGNMENT, 0);
        let chunk = &experts_tsu[e2.dst_offset as usize..(e2.dst_offset + e2.aligned_byte_len) as usize];
        assert_eq!(
            &chunk[e2.gate_in_bundle as usize..(e2.gate_in_bundle + e2.gate_len) as usize],
            &repack_ggml_q4_0_to_wgpu(&gate_all[2 * per_mat..3 * per_mat])
        );
        assert_eq!(
            &chunk[e2.up_in_bundle as usize..(e2.up_in_bundle + e2.up_len) as usize],
            &repack_ggml_q4_0_to_wgpu(&up_all[2 * per_mat..3 * per_mat])
        );
        assert_eq!(
            &chunk[e2.down_in_bundle as usize..(e2.down_in_bundle + e2.down_len) as usize],
            &repack_ggml_q4_0_to_wgpu(&down_all[2 * per_mat..3 * per_mat])
        );
    }
}
