//! WebNN direct-native backend seam (MLGraph toolchain for NPU/GPU).

use crate::{
    Artifact, BufferHandle, CompilationError, DeviceDescription, DirectDevice, ProgramEntry,
    ProgramSource, ShadowAllocator, Toolchain, ToolchainIdentity,
};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tsunami_core::{BackendKind, HardwareProfile};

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
