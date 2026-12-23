//! Seismic Direct-Native Backend Seams for **WebGPU**, **WebNN**, and **ANE**.
//!
//! Mirrors the exact direct-native composition root of `seismic-vulkan` and
//! `seismic-native-target` (`ProgramSource`, `ProgramEntry`, `ToolchainIdentity`,
//! `Artifact`, `Toolchain`, `DirectDevice`, `OpenedKind`) so these backends can:
//!   1. Run standalone inside Tsunami today (Web + macOS + iOS), and
//!   2. Upstream cleanly into `magnitude-inference/seismic/backends/{webgpu,webnn,ane}`
//!      and `seismic-runtime/src/backends/` once `magnitude#750` feature gates land.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tsunami_core::{BackendKind, HardwareProfile};

// ============================================================================
// 1. Seismic-native-target compatible contracts (1:1 with `seismic/native-target/src/program.rs`)
// ============================================================================

/// Rendered source in a backend's native language (WGSL, WebNN Graph JSON, or Apple MIL).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramSource {
    pub text: String,
    pub entries: Vec<ProgramEntry>,
}

/// One kernel / graph entry inside a `ProgramSource`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramEntry {
    pub symbol: String,
    pub group_size: Option<[u32; 3]>,
    pub constants: Vec<u32>,
}

impl ProgramEntry {
    pub fn named(symbol: impl Into<String>) -> Self {
        Self {
            symbol: symbol.into(),
            group_size: None,
            constants: Vec::new(),
        }
    }
}

/// Stable cache & tuning identity for a backend toolchain.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolchainIdentity {
    pub namespace: &'static str,
    pub material: String,
    pub stored: String,
}

/// Serialized compiled program artifact stored by a Seismic artifact store.
pub trait Artifact: Sized + Send + Sync {
    const ENCODING: u32;
    fn encode(&self) -> Vec<u8>;
    fn decode(bytes: &[u8]) -> Option<Self>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompilationError {
    EmptySource,
    MissingEntry(String),
    UnsupportedBackend(String),
    Backend(String),
}

impl core::fmt::Display for CompilationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CompilationError {}

/// Seismic `Toolchain` contract: turns `ProgramSource` -> `(Artifact, Program)` and reloads from `Artifact`.
pub trait Toolchain: Send + Sync {
    type Artifact: Artifact;
    type Program: Send + Sync;

    fn identity(&self) -> &ToolchainIdentity;
    fn compile(&self, source: &ProgramSource) -> Result<(Self::Artifact, Self::Program), CompilationError>;
    fn load(&self, artifact: &Self::Artifact) -> Result<Self::Program, CompilationError>;
}

/// Mirrors `seismic_vulkan::DeviceInfo` / `seismic_runtime::backends::vulkan::VulkanOpened` surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceDescription {
    pub kind: BackendKind,
    pub name: String,
    pub uuid: [u8; 16],
    pub max_allocation_bytes: u64,
    pub max_allocation_alignment: u64,
    pub supports_f16: bool,
    pub supports_subgroups: bool,
    pub supports_matrix: bool,
}

/// Opaque handle to a device allocation managed by a Seismic direct backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferHandle(pub u64);

/// Uniform `Storage` + `Device` contract matching `seismic/runtime/src/backends/vulkan.rs`.
pub trait DirectDevice: Send + Sync {
    fn description(&self) -> &DeviceDescription;
    fn allocate(&self, bytes: u64, alignment: u64) -> Result<BufferHandle, String>;
    fn free(&self, handle: BufferHandle) -> Result<(), String>;
    fn write(&self, handle: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String>;
    fn read(&self, handle: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String>;
    fn allocated_bytes(&self) -> u64;
}

/// Shared host-backed shadow storage used for contract verification, offline tests, and
/// browser staging mirrors before GPU/NPU/ANE submission.
#[derive(Default)]
struct ShadowAllocator {
    next_id: u64,
    buffers: HashMap<u64, Vec<u8>>,
    total_bytes: u64,
}

impl ShadowAllocator {
    fn allocate(&mut self, bytes: u64, max_bytes: u64) -> Result<BufferHandle, String> {
        if bytes > max_bytes {
            return Err(format!("allocation {bytes} exceeds limit {max_bytes}"));
        }
        self.next_id += 1;
        let id = self.next_id;
        self.buffers.insert(id, vec![0u8; bytes as usize]);
        self.total_bytes += bytes;
        Ok(BufferHandle(id))
    }

    fn free(&mut self, h: BufferHandle) -> Result<(), String> {
        let buf = self
            .buffers
            .remove(&h.0)
            .ok_or_else(|| format!("unknown buffer handle {}", h.0))?;
        self.total_bytes = self.total_bytes.saturating_sub(buf.len() as u64);
        Ok(())
    }

    fn write(&mut self, h: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .get_mut(&h.0)
            .ok_or_else(|| format!("unknown buffer handle {}", h.0))?;
        let start = offset as usize;
        let end = start.checked_add(data.len()).ok_or("offset overflow")?;
        if end > buf.len() {
            return Err(format!("write [{start}..{end}] out of bounds for len {}", buf.len()));
        }
        buf[start..end].copy_from_slice(data);
        Ok(())
    }

    fn read(&self, h: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .get(&h.0)
            .ok_or_else(|| format!("unknown buffer handle {}", h.0))?;
        let start = offset as usize;
        let end = start.checked_add(out.len()).ok_or("offset overflow")?;
        if end > buf.len() {
            return Err(format!("read [{start}..{end}] out of bounds for len {}", buf.len()));
        }
        out.copy_from_slice(&buf[start..end]);
        Ok(())
    }
}

// ============================================================================
// 2. `seismic-webgpu` direct-native backend seam (WGSL toolchain + paged storage)
// ============================================================================

pub mod webgpu {
    use super::*;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct WebGpuFeatures {
        pub subgroup_lanes: u32,
        pub float16: bool,
        pub subgroups: bool,
        pub subgroup_matrix: bool,
        pub max_storage_binding: u64,
    }

    impl WebGpuFeatures {
        pub fn from_profile(hw: &HardwareProfile) -> Self {
            Self {
                subgroup_lanes: 32,
                float16: hw.supports_f16,
                subgroups: hw.supports_subgroups,
                subgroup_matrix: hw.supports_subgroup_matrix,
                max_storage_binding: hw.max_storage_buffer_binding_size,
            }
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct WgslArtifact {
        pub source: String,
        pub entries: Vec<ProgramEntry>,
    }

    impl Artifact for WgslArtifact {
        const ENCODING: u32 = 1;
        fn encode(&self) -> Vec<u8> {
            serde_json::to_vec(self).expect("encode WgslArtifact")
        }
        fn decode(bytes: &[u8]) -> Option<Self> {
            serde_json::from_slice(bytes).ok()
        }
    }

    pub struct WgslProgram {
        pub entries: Vec<String>,
        pub wgsl: String,
    }

    pub struct WebGpuToolchain {
        identity: ToolchainIdentity,
    }

    impl WebGpuToolchain {
        pub fn new(features: &WebGpuFeatures) -> Self {
            Self {
                identity: ToolchainIdentity {
                    namespace: "webgpu",
                    material: format!(
                        "wgsl-sg{}-f16:{}-mat:{}",
                        features.subgroup_lanes, features.float16, features.subgroup_matrix
                    ),
                    stored: "tsunami-webgpu-v1".into(),
                },
            }
        }
    }

    impl Toolchain for WebGpuToolchain {
        type Artifact = WgslArtifact;
        type Program = WgslProgram;

        fn identity(&self) -> &ToolchainIdentity {
            &self.identity
        }

        fn compile(&self, source: &ProgramSource) -> Result<(WgslArtifact, WgslProgram), CompilationError> {
            if source.text.trim().is_empty() {
                return Err(CompilationError::EmptySource);
            }
            for e in &source.entries {
                if !source.text.contains(&format!("fn {}", e.symbol)) {
                    return Err(CompilationError::MissingEntry(e.symbol.clone()));
                }
            }
            let art = WgslArtifact {
                source: source.text.clone(),
                entries: source.entries.clone(),
            };
            let prog = self.load(&art)?;
            Ok((art, prog))
        }

        fn load(&self, artifact: &WgslArtifact) -> Result<WgslProgram, CompilationError> {
            Ok(WgslProgram {
                entries: artifact.entries.iter().map(|e| e.symbol.clone()).collect(),
                wgsl: artifact.source.clone(),
            })
        }
    }

    pub struct WebGpuDevice {
        desc: DeviceDescription,
        pub features: WebGpuFeatures,
        alloc: Mutex<ShadowAllocator>,
    }

    impl WebGpuDevice {
        pub fn open(hw: &HardwareProfile) -> Self {
            let features = WebGpuFeatures::from_profile(hw);
            let desc = DeviceDescription {
                kind: BackendKind::WebGpu,
                name: hw.adapter_name.clone(),
                uuid: [0x57, 0x47, 0x50, 0x55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                max_allocation_bytes: hw.max_buffer_size,
                max_allocation_alignment: 4096,
                supports_f16: hw.supports_f16,
                supports_subgroups: hw.supports_subgroups,
                supports_matrix: hw.supports_subgroup_matrix,
            };
            Self {
                desc,
                features,
                alloc: Mutex::new(ShadowAllocator::default()),
            }
        }

        pub fn toolchain(&self) -> WebGpuToolchain {
            WebGpuToolchain::new(&self.features)
        }
    }

    impl DirectDevice for WebGpuDevice {
        fn description(&self) -> &DeviceDescription {
            &self.desc
        }
        fn allocate(&self, bytes: u64, _alignment: u64) -> Result<BufferHandle, String> {
            self.alloc.lock().unwrap().allocate(bytes, self.desc.max_allocation_bytes)
        }
        fn free(&self, handle: BufferHandle) -> Result<(), String> {
            self.alloc.lock().unwrap().free(handle)
        }
        fn write(&self, handle: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().write(handle, offset, data)
        }
        fn read(&self, handle: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().read(handle, offset, out)
        }
        fn allocated_bytes(&self) -> u64 {
            self.alloc.lock().unwrap().total_bytes
        }
    }
}

// ============================================================================
// 3. `seismic-webnn` direct-native backend seam (MLGraph toolchain for NPU/GPU)
// ============================================================================

pub mod webnn {
    use super::*;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct WebNnFeatures {
        pub device_type: String, // "npu" | "gpu" | "cpu"
        pub webgpu_interop: bool,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct WebNnArtifact {
        pub graph_ir_json: String,
        pub entries: Vec<ProgramEntry>,
    }

    impl Artifact for WebNnArtifact {
        const ENCODING: u32 = 1;
        fn encode(&self) -> Vec<u8> {
            serde_json::to_vec(self).expect("encode WebNnArtifact")
        }
        fn decode(bytes: &[u8]) -> Option<Self> {
            serde_json::from_slice(bytes).ok()
        }
    }

    pub struct WebNnProgram {
        pub graph_ir_json: String,
        pub entries: Vec<String>,
    }

    pub struct WebNnToolchain {
        identity: ToolchainIdentity,
    }

    impl WebNnToolchain {
        pub fn new(features: &WebNnFeatures) -> Self {
            Self {
                identity: ToolchainIdentity {
                    namespace: "webnn",
                    material: format!(
                        "webnn-{}-interop:{}",
                        features.device_type, features.webgpu_interop
                    ),
                    stored: "tsunami-webnn-v1".into(),
                },
            }
        }
    }

    impl Toolchain for WebNnToolchain {
        type Artifact = WebNnArtifact;
        type Program = WebNnProgram;

        fn identity(&self) -> &ToolchainIdentity {
            &self.identity
        }

        fn compile(&self, source: &ProgramSource) -> Result<(WebNnArtifact, WebNnProgram), CompilationError> {
            // Validate JSON MLGraph IR description.
            let _: serde_json::Value = serde_json::from_str(&source.text)
                .map_err(|e| CompilationError::Backend(format!("invalid WebNN graph IR JSON: {e}")))?;
            let art = WebNnArtifact {
                graph_ir_json: source.text.clone(),
                entries: source.entries.clone(),
            };
            let prog = self.load(&art)?;
            Ok((art, prog))
        }

        fn load(&self, artifact: &WebNnArtifact) -> Result<WebNnProgram, CompilationError> {
            Ok(WebNnProgram {
                graph_ir_json: artifact.graph_ir_json.clone(),
                entries: artifact.entries.iter().map(|e| e.symbol.clone()).collect(),
            })
        }
    }

    pub struct WebNnDevice {
        desc: DeviceDescription,
        pub features: WebNnFeatures,
        alloc: Mutex<ShadowAllocator>,
    }

    impl WebNnDevice {
        pub fn open(hw: &HardwareProfile, device_type: impl Into<String>) -> Self {
            let device_type = device_type.into();
            let kind = if device_type == "npu" {
                BackendKind::WebNnNpu
            } else {
                BackendKind::WebNnGpu
            };
            let features = WebNnFeatures {
                device_type: device_type.clone(),
                webgpu_interop: hw.webnn_webgpu_interop,
            };
            let desc = DeviceDescription {
                kind,
                name: format!("webnn-{device_type}"),
                uuid: [0x57, 0x4E, 0x4E, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                max_allocation_bytes: hw.vram_budget_bytes,
                max_allocation_alignment: 256,
                supports_f16: true,
                supports_subgroups: false,
                supports_matrix: true,
            };
            Self {
                desc,
                features,
                alloc: Mutex::new(ShadowAllocator::default()),
            }
        }

        pub fn toolchain(&self) -> WebNnToolchain {
            WebNnToolchain::new(&self.features)
        }
    }

    impl DirectDevice for WebNnDevice {
        fn description(&self) -> &DeviceDescription {
            &self.desc
        }
        fn allocate(&self, bytes: u64, _alignment: u64) -> Result<BufferHandle, String> {
            self.alloc.lock().unwrap().allocate(bytes, self.desc.max_allocation_bytes)
        }
        fn free(&self, handle: BufferHandle) -> Result<(), String> {
            self.alloc.lock().unwrap().free(handle)
        }
        fn write(&self, handle: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().write(handle, offset, data)
        }
        fn read(&self, handle: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().read(handle, offset, out)
        }
        fn allocated_bytes(&self) -> u64 {
            self.alloc.lock().unwrap().total_bytes
        }
    }
}

// ============================================================================
// 4. `seismic-ane` direct-native backend seam (MIL / `ane-native` + Core ML)
// ============================================================================

pub mod ane {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub enum AneRuntimeMode {
        /// Public Core ML `.mlmodelc` with `MLComputeUnitsCPUAndNeuralEngine` (App Store safe).
        CoreMlPublic,
        /// Direct macOS MIL compilation via `paoloanzn/ane-native`.
        MacOsAneNative,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct AneFeatures {
        pub mode: AneRuntimeMode,
        pub supports_pal4: bool,
        pub supports_int8_per_channel: bool,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct AneMilArtifact {
        pub mil_source: String,
        pub entries: Vec<ProgramEntry>,
    }

    impl Artifact for AneMilArtifact {
        const ENCODING: u32 = 1;
        fn encode(&self) -> Vec<u8> {
            serde_json::to_vec(self).expect("encode AneMilArtifact")
        }
        fn decode(bytes: &[u8]) -> Option<Self> {
            serde_json::from_slice(bytes).ok()
        }
    }

    pub struct AneProgram {
        pub mil_source: String,
        pub entries: Vec<String>,
    }

    pub struct AneToolchain {
        identity: ToolchainIdentity,
    }

    impl AneToolchain {
        pub fn new(features: &AneFeatures) -> Self {
            Self {
                identity: ToolchainIdentity {
                    namespace: "ane",
                    material: format!(
                        "ane-{:?}-pal4:{}-i8c:{}",
                        features.mode, features.supports_pal4, features.supports_int8_per_channel
                    ),
                    stored: "tsunami-ane-v1".into(),
                },
            }
        }
    }

    impl Toolchain for AneToolchain {
        type Artifact = AneMilArtifact;
        type Program = AneProgram;

        fn identity(&self) -> &ToolchainIdentity {
            &self.identity
        }

        fn compile(&self, source: &ProgramSource) -> Result<(AneMilArtifact, AneProgram), CompilationError> {
            if !source.text.contains("program(") {
                return Err(CompilationError::Backend("ANE source must be Apple MIL program(...)".into()));
            }
            let art = AneMilArtifact {
                mil_source: source.text.clone(),
                entries: source.entries.clone(),
            };
            let prog = self.load(&art)?;
            Ok((art, prog))
        }

        fn load(&self, artifact: &AneMilArtifact) -> Result<AneProgram, CompilationError> {
            Ok(AneProgram {
                mil_source: artifact.mil_source.clone(),
                entries: artifact.entries.iter().map(|e| e.symbol.clone()).collect(),
            })
        }
    }

    pub struct AneDevice {
        desc: DeviceDescription,
        pub features: AneFeatures,
        alloc: Mutex<ShadowAllocator>,
    }

    impl AneDevice {
        pub fn open(mode: AneRuntimeMode) -> Self {
            let features = AneFeatures {
                mode,
                supports_pal4: true,
                supports_int8_per_channel: true,
            };
            let desc = DeviceDescription {
                kind: BackendKind::AneCoreMl,
                name: match mode {
                    AneRuntimeMode::CoreMlPublic => "apple-ane-coreml".into(),
                    AneRuntimeMode::MacOsAneNative => "apple-ane-native".into(),
                },
                uuid: [0x41, 0x4E, 0x45, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                max_allocation_bytes: 2 * 1024 * 1024 * 1024,
                max_allocation_alignment: 64,
                supports_f16: true,
                supports_subgroups: false,
                supports_matrix: true,
            };
            Self {
                desc,
                features,
                alloc: Mutex::new(ShadowAllocator::default()),
            }
        }

        pub fn toolchain(&self) -> AneToolchain {
            AneToolchain::new(&self.features)
        }
    }

    impl DirectDevice for AneDevice {
        fn description(&self) -> &DeviceDescription {
            &self.desc
        }
        fn allocate(&self, bytes: u64, _alignment: u64) -> Result<BufferHandle, String> {
            self.alloc.lock().unwrap().allocate(bytes, self.desc.max_allocation_bytes)
        }
        fn free(&self, handle: BufferHandle) -> Result<(), String> {
            self.alloc.lock().unwrap().free(handle)
        }
        fn write(&self, handle: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().write(handle, offset, data)
        }
        fn read(&self, handle: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String> {
            self.alloc.lock().unwrap().read(handle, offset, out)
        }
        fn allocated_bytes(&self) -> u64 {
            self.alloc.lock().unwrap().total_bytes
        }
    }
}

// ============================================================================
// 5. Unified Seismic `OpenedKind` closed sum over WebGPU, WebNN, and ANE
// ============================================================================

/// Mirrors `seismic_runtime::backends::OpenedKind` for alternate targets.
pub enum OpenedKind {
    WebGpu(Arc<webgpu::WebGpuDevice>),
    WebNn(Arc<webnn::WebNnDevice>),
    Ane(Arc<ane::AneDevice>),
}

impl OpenedKind {
    pub fn as_device(&self) -> &dyn DirectDevice {
        match self {
            Self::WebGpu(d) => d.as_ref(),
            Self::WebNn(d) => d.as_ref(),
            Self::Ane(d) => d.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_seismic_direct_backends_compile_and_roundtrip_storage() {
        let hw = HardwareProfile {
            webnn_available: true,
            webnn_devices: vec!["npu".into()],
            webnn_webgpu_interop: true,
            ..Default::default()
        };

        // 1. seismic-webgpu: compiles Tsunami's slot-mapped MoE WGSL kernel through Seismic Toolchain seam
        let gpu = Arc::new(webgpu::WebGpuDevice::open(&hw));
        let gpu_tc = gpu.toolchain();
        let wgsl_src = ProgramSource {
            text: tsunami_webgpu::SHADER_MOE_SLOT_MATMUL_Q4_0.into(),
            entries: vec![
                ProgramEntry::named("moe_gate_up_swiglu"),
                ProgramEntry::named("moe_down_accum"),
            ],
        };
        let (art, prog) = gpu_tc.compile(&wgsl_src).unwrap();
        let decoded = webgpu::WgslArtifact::decode(&art.encode()).unwrap();
        assert_eq!(gpu_tc.load(&decoded).unwrap().entries, prog.entries);

        // 2. seismic-webnn: compiles MLGraph JSON IR
        let wnn = Arc::new(webnn::WebNnDevice::open(&hw, "npu"));
        let wnn_tc = wnn.toolchain();
        let graph_src = ProgramSource {
            text: r#"{"ops":["matmul","sigmoid","mul"],"device":"npu"}"#.into(),
            entries: vec![ProgramEntry::named("draft_mlp")],
        };
        let (wnn_art, _) = wnn_tc.compile(&graph_src).unwrap();
        assert!(webnn::WebNnArtifact::decode(&wnn_art.encode()).is_some());

        // 3. seismic-ane: compiles Apple MIL emitted by `tsunami-ane`
        let ane_dev = Arc::new(ane::AneDevice::open(ane::AneRuntimeMode::MacOsAneNative));
        let ane_tc = ane_dev.toolchain();
        let mil_src = ProgramSource {
            text: tsunami_ane_native::emit_ane_swiglu_mil(1024, 2048, 1),
            entries: vec![ProgramEntry::named("main")],
        };
        let (ane_art, _) = ane_tc.compile(&mil_src).unwrap();
        assert!(ane::AneMilArtifact::decode(&ane_art.encode()).is_some());

        // Uniform `OpenedKind` storage roundtrip across all 3 backends
        for opened in [OpenedKind::WebGpu(gpu), OpenedKind::WebNn(wnn), OpenedKind::Ane(ane_dev)] {
            let dev = opened.as_device();
            let buf = dev.allocate(4096, 256).unwrap();
            let payload = [0xDE, 0xAD, 0xBE, 0xEF];
            dev.write(buf, 64, &payload).unwrap();
            let mut out = [0u8; 4];
            dev.read(buf, 64, &mut out).unwrap();
            assert_eq!(out, payload);
            dev.free(buf).unwrap();
            assert_eq!(dev.allocated_bytes(), 0);
        }
    }
}
