//! Apple Neural Engine direct-native backend seam (MIL / `ane-native` + Core ML).

use crate::{
    Artifact, BufferHandle, CompilationError, DeviceDescription, DirectDevice, ProgramEntry,
    ProgramSource, ShadowAllocator, Toolchain, ToolchainIdentity,
};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tsunami_core::BackendKind;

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
