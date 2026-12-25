//! Seismic Direct-Native Backend Seams for **WebGPU**, **WebNN**, and **ANE**.
//!
//! Mirrors the direct-native composition root of `seismic-vulkan` and
//! `seismic-native-target` (`ProgramSource`, `ProgramEntry`, `ToolchainIdentity`,
//! `Artifact`, `Toolchain`, `DirectDevice`, `OpenedKind`) so these backends can
//! run standalone inside Tsunami today (Web + macOS + iOS) and upstream cleanly
//! into `magnitude-inference/seismic/backends/{webgpu,webnn,ane}`.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tsunami_core::BackendKind;

pub mod ane;
pub mod webgpu;
pub mod webnn;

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
pub(crate) struct ShadowAllocator {
    next_id: u64,
    buffers: HashMap<u64, Vec<u8>>,
    pub(crate) total_bytes: u64,
}

impl ShadowAllocator {
    pub(crate) fn allocate(&mut self, bytes: u64, max_bytes: u64) -> Result<BufferHandle, String> {
        if bytes > max_bytes {
            return Err(format!("allocation {bytes} exceeds limit {max_bytes}"));
        }
        self.next_id += 1;
        let id = self.next_id;
        self.buffers.insert(id, vec![0u8; bytes as usize]);
        self.total_bytes += bytes;
        Ok(BufferHandle(id))
    }

    pub(crate) fn free(&mut self, h: BufferHandle) -> Result<(), String> {
        let buf = self
            .buffers
            .remove(&h.0)
            .ok_or_else(|| format!("unknown buffer handle {}", h.0))?;
        self.total_bytes = self.total_bytes.saturating_sub(buf.len() as u64);
        Ok(())
    }

    pub(crate) fn write(&mut self, h: BufferHandle, offset: u64, data: &[u8]) -> Result<(), String> {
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

    pub(crate) fn read(&self, h: BufferHandle, offset: u64, out: &mut [u8]) -> Result<(), String> {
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
    use tsunami_core::HardwareProfile;

    #[test]
    fn all_three_seismic_direct_backends_compile_and_roundtrip_storage() {
        let hw = HardwareProfile {
            webnn_available: true,
            webnn_devices: vec!["npu".into()],
            webnn_webgpu_interop: true,
            ..Default::default()
        };

        // 1. webgpu: compiles WGSL kernel through Seismic Toolchain seam
        let gpu = Arc::new(webgpu::WebGpuDevice::open(&hw));
        let gpu_tc = gpu.toolchain();
        let wgsl_src = ProgramSource {
            text: "@compute @workgroup_size(64) fn moe_gate_up_swiglu() {}\n@compute @workgroup_size(64) fn moe_down_accum() {}".into(),
            entries: vec![
                ProgramEntry::named("moe_gate_up_swiglu"),
                ProgramEntry::named("moe_down_accum"),
            ],
        };
        let (art, prog) = gpu_tc.compile(&wgsl_src).unwrap();
        let decoded = webgpu::WgslArtifact::decode(&art.encode()).unwrap();
        assert_eq!(gpu_tc.load(&decoded).unwrap().entries, prog.entries);

        // 2. webnn: compiles MLGraph JSON IR
        let wnn = Arc::new(webnn::WebNnDevice::open(&hw, "npu"));
        let wnn_tc = wnn.toolchain();
        let graph_src = ProgramSource {
            text: r#"{"ops":["matmul","sigmoid","mul"],"device":"npu"}"#.into(),
            entries: vec![ProgramEntry::named("draft_mlp")],
        };
        let (wnn_art, _) = wnn_tc.compile(&graph_src).unwrap();
        assert!(webnn::WebNnArtifact::decode(&wnn_art.encode()).is_some());

        // 3. ane: compiles Apple MIL emitted by `tsunami-ane`
        let ane_dev = Arc::new(ane::AneDevice::open(ane::AneRuntimeMode::MacOsAneNative));
        let ane_tc = ane_dev.toolchain();
        let mil_src = ProgramSource {
            text: tsunami_ane::emit_ane_swiglu_mil(1024, 2048, 1),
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
