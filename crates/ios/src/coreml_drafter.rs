//! A Core ML DFlash2 drafter as the engine's external drafter: it reads the target's fused layers and proposes from the Neural Engine.

use magnitude_artifacts::gguf::GgufArtifact;
use magnitude_executor::{FeatureRows, TokenId};
use magnitude_generation::{ExternalDraftSession, ExternalDrafter};
use std::path::Path;
use std::sync::Arc;
use tsunami_ane::dflash2::{DFlash2, Embed, History};

pub struct CoreMlDrafter {
    identity: String,
    drafter: Arc<DFlash2>,
}

impl CoreMlDrafter {
    /// `folder` holds `drafter.mlmodelc`, `codebooks.bin` and `drafter.json`; the embeddings are the target's own.
    pub fn open(folder: &Path, target: &Path) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        struct Settings {
            mask_token: u32,
            rope_theta: f32,
        }
        let settings = std::fs::read(folder.join("drafter.json")).map_err(|e| format!("drafter.json: {e}"))?;
        let Settings { mask_token, rope_theta } = serde_json::from_slice(&settings).map_err(|e| format!("drafter.json: {e}"))?;
        let drafter = DFlash2::load(&folder.join("drafter.mlmodelc"), &folder.join("codebooks.bin"), mask_token, rope_theta, embeddings(target)?)?;
        Ok(Self { identity: format!("coreml:{}", folder.display()), drafter: Arc::new(drafter) })
    }
}

fn embeddings(target: &Path) -> Result<Embed, String> {
    let table = GgufArtifact::open(target).and_then(|file| file.tensor("token_embd.weight")).map_err(|e| e.to_string())?;
    let (rows, width) = (table.shape[0], table.shape[1]);
    let element = magnitude_executor::source_element(table.encoding, width).ok_or("the target's embeddings cannot be read")?;
    let row = table.nbytes / rows;
    Ok(Box::new(move |token| {
        let bytes = table.source.read(table.offset + u64::from(token) * row, row as usize).map_err(|e| e.to_string())?;
        element.decode_f32_host(&[1, width], &bytes).ok_or_else(|| "the target's embeddings cannot be read".into())
    }))
}

impl ExternalDrafter for CoreMlDrafter {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn wants_target_features(&self) -> bool {
        true
    }

    fn create_session(&self) -> Result<Box<dyn ExternalDraftSession>, String> {
        Ok(Box::new(Session { history: Arc::new(self.drafter.history()), drafter: self.drafter.clone(), rows: Vec::new(), anchor: None }))
    }
}

#[derive(Clone)]
struct Session {
    drafter: Arc<DFlash2>,
    history: Arc<History>,
    /// The target's rows not read yet.
    rows: Vec<f32>,
    anchor: Option<TokenId>,
}

impl Session {
    /// The engine keeps them as bfloat16: a float's upper half.
    fn take(&mut self, count: usize, features: Option<&FeatureRows>) -> Result<(), String> {
        let features = features.ok_or("the drafter was not given the target's layers")?;
        if features.rows() != count || features.row_bytes() != self.drafter.hidden * 2 {
            return Err(format!("the drafter reads {count} rows of {} bfloat16 and was given {} of {} bytes", self.drafter.hidden, features.rows(), features.row_bytes()));
        }
        self.rows.extend(features.bytes().chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)));
        Ok(())
    }
}

impl ExternalDraftSession for Session {
    fn fork(&self) -> Box<dyn ExternalDraftSession> {
        Box::new(self.clone())
    }

    fn prime(&mut self, tokens: &[TokenId], next: Option<TokenId>, features: Option<&FeatureRows>) -> Result<(), String> {
        self.anchor = next;
        self.take(tokens.len(), features)
    }

    fn propose(&mut self, most: usize) -> Result<Vec<TokenId>, String> {
        let Some(anchor) = self.anchor else { return Ok(Vec::new()) };
        let rows = std::mem::take(&mut self.rows);
        let drafted = self.drafter.draft(Arc::make_mut(&mut self.history), &rows, anchor.0, most)?;
        Ok(drafted.into_iter().map(TokenId).collect())
    }

    fn observe(&mut self, accepted: &[TokenId], bonus: TokenId, features: Option<&FeatureRows>) -> Result<(), String> {
        self.anchor = Some(bonus);
        self.take(accepted.len() + 1, features)
    }

    fn evict(&mut self) {
        self.rows = Vec::new();
    }
}
