//! WebGPU direct-native backend seam (WGSL toolchain + paged storage).

use crate::{
    Artifact, BufferHandle, CompilationError, DeviceDescription, DirectDevice, ProgramEntry,
    ProgramSource, ShadowAllocator, Toolchain, ToolchainIdentity,
};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tsunami_core::{BackendKind, HardwareProfile};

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
