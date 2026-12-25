//! Thin WebAssembly bridge exposing Magnitude's real GGUF header reader,
//! family recognizers (`magnitude-family-registry` + `magnitude-family-dflash`),
//! `magnitude-chat` BPE/SentencePiece tokenizer, and GGUF Jinja chat template
//! renderer (`minijinja` with Python compatibility) directly to Tsunami's
//! browser TypeScript runtime.

use magnitude_artifacts::{
    gguf::{self, Directory, Element, Elements, TensorDescriptor, Value as GgufValue},
    ArtifactIdentity, PackageIdentity, TemplatePayload, TokenId, TokenizerPayload,
};
use magnitude_chat::{artifacts::gguf_byte_bpe, ByteBpeTokenizer, SpecialTokens};
use magnitude_family_contracts::{DraftDefinition, ModelDefinition};
use magnitude_family_registry::FAMILIES;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use wasm_bindgen::prelude::*;

fn js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn synthetic_package_identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([0u8; 32]),
        projector: None,
    }
}

#[derive(Serialize)]
struct InspectedDecoder {
    family: String,
    architecture: Option<String>,
    data_offset: u64,
    definition: ModelDefinition,
    tensors: Vec<TensorDescriptor>,
    chat_template: Option<String>,
    metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Serialize)]
struct InspectedDraft {
    data_offset: u64,
    definition: DraftDefinition,
    tensors: Vec<TensorDescriptor>,
}

fn scalar_metadata_map(dir: &Directory) -> BTreeMap<String, serde_json::Value> {
    let mut out = BTreeMap::new();
    for entry in &dir.metadata {
        let val = match &entry.value {
            GgufValue::Scalar(s) => match s {
                gguf::Scalar::Unsigned(n) => serde_json::Value::from(*n),
                gguf::Scalar::Signed(n) => serde_json::Value::from(*n),
                gguf::Scalar::Float(f) => serde_json::json!(*f),
                gguf::Scalar::Bool(b) => serde_json::Value::from(*b),
                gguf::Scalar::String(s) => serde_json::Value::from(s.as_str()),
            },
            GgufValue::Array(_) => continue,
        };
        out.insert(entry.name.clone(), val);
    }
    out
}

fn extract_default_chat_template(dir: &Directory) -> Option<String> {
    let tpl = TemplatePayload::from_directory(dir, "gguf").ok()?;
    tpl.sources
        .iter()
        .find(|s| s.name == "default")
        .or_else(|| tpl.sources.first())
        .map(|s| s.source.clone())
}

fn resolve_token_str(dir: &Directory, key: &str) -> Option<String> {
    let id = dir.value(key)?.unsigned()? as usize;
    let GgufValue::Array(tokens) = dir.value("tokenizer.ggml.tokens")? else {
        return None;
    };
    let elem = tokens.element(id).ok()??;
    match elem {
        Element::String(s) => Some(s.to_owned()),
        _ => None,
    }
}

/// Inspect a raw GGUF header prefix using Magnitude's real `FAMILIES` registry.
/// Returns JSON containing `{ family, architecture, data_offset, definition, tensors, chat_template, metadata }`.
#[wasm_bindgen]
pub fn inspect_gguf_decoder(header_bytes: &[u8]) -> Result<String, JsValue> {
    let mut dir = gguf::read_header(header_bytes.to_vec()).map_err(js_err)?;
    let metadata = scalar_metadata_map(&dir);
    let chat_template = extract_default_chat_template(&dir);
    let architecture = dir
        .value("general.architecture")
        .and_then(GgufValue::string)
        .map(str::to_owned);

    // Magnitude PR #647 currently refuses `nanbeige.skip_loop_final_norm = false`
    // because Magnitude's native decoder omits inter-loop output_norm; Tsunami's
    // WebGPU executor supports inter-loop norm via `metadata["nanbeige.skip_loop_final_norm"]`.
    if architecture.as_deref() == Some("nanbeige") {
        let has_skip = dir
            .metadata
            .iter_mut()
            .find(|e| e.name == "nanbeige.skip_loop_final_norm");
        if let Some(entry) = has_skip {
            entry.value = GgufValue::Scalar(gguf::Scalar::Bool(true));
        } else {
            dir.metadata.push(gguf::Metadata {
                name: "nanbeige.skip_loop_final_norm".into(),
                value: GgufValue::Scalar(gguf::Scalar::Bool(true)),
            });
        }
    }

    let family = FAMILIES
        .iter()
        .copied()
        .find(|f| f.recognizes(&dir))
        .ok_or_else(|| {
            let arch = architecture.as_deref().unwrap_or("<missing>");
            js_err(format!(
                "Magnitude family registry did not recognize architecture {arch:?}"
            ))
        })?;

    let definition = family
        .inspect(&dir, None, synthetic_package_identity())
        .map_err(js_err)?;

    let result = InspectedDecoder {
        family: family.name().to_owned(),
        architecture,
        data_offset: dir.data_offset,
        definition,
        tensors: dir.tensors.clone(),
        chat_template,
        metadata,
    };

    serde_json::to_string(&result).map_err(js_err)
}

/// Inspect a DFlash / DSpark / DFlash2 / LiLiCorr GGUF draft header against its
/// target Magnitude `ModelDefinition` JSON and target `family` name.
#[wasm_bindgen]
pub fn inspect_gguf_dflash(
    draft_header_bytes: &[u8],
    target_family: &str,
    target_definition_json: &str,
) -> Result<String, JsValue> {
    let draft_dir = gguf::read_header(draft_header_bytes.to_vec()).map_err(js_err)?;
    let target_def: ModelDefinition =
        serde_json::from_str(target_definition_json).map_err(js_err)?;
    let family = FAMILIES
        .iter()
        .copied()
        .find(|f| f.name() == target_family)
        .ok_or_else(|| js_err(format!("Unknown Magnitude family {target_family:?}")))?;

    let definition = magnitude_family_dflash::inspect(
        &draft_dir,
        &target_def,
        &|layer| family.layer_entry(&target_def, layer),
    )
    .map_err(js_err)?;

    let result = InspectedDraft {
        data_offset: draft_dir.data_offset,
        definition,
        tensors: draft_dir.tensors.clone(),
    };
    serde_json::to_string(&result).map_err(js_err)
}

/// Inspect raw GGUF header metadata & tensor directory without requiring family admission.
#[wasm_bindgen]
pub fn parse_gguf_directory(header_bytes: &[u8]) -> Result<String, JsValue> {
    let dir = gguf::read_header(header_bytes.to_vec()).map_err(js_err)?;
    #[derive(Serialize)]
    struct RawDir {
        version: u32,
        alignment: u64,
        data_offset: u64,
        tensors: Vec<TensorDescriptor>,
        chat_template: Option<String>,
        metadata: BTreeMap<String, serde_json::Value>,
    }
    let out = RawDir {
        version: dir.version,
        alignment: dir.alignment,
        data_offset: dir.data_offset,
        tensors: dir.tensors.clone(),
        chat_template: extract_default_chat_template(&dir),
        metadata: scalar_metadata_map(&dir),
    };
    serde_json::to_string(&out).map_err(js_err)
}

enum TokenizerBackend {
    Magnitude(ByteBpeTokenizer),
    HfJson {
        inner: tokenizers::Tokenizer,
        bos_id: Option<u32>,
        eos_ids: Vec<u32>,
    },
}

/// Unified browser tokenizer backed by Magnitude's `magnitude-chat` `ByteBpeTokenizer`
/// (for GGUF headers — including SentencePiece BPE & all family profiles) or HuggingFace
/// `tokenizers` JSON, plus pure-Rust Jinja chat template rendering via `minijinja`.
#[wasm_bindgen]
pub struct MagnitudeTokenizer {
    backend: TokenizerBackend,
    chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    architecture: Option<String>,
}

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[wasm_bindgen]
impl MagnitudeTokenizer {
    /// Construct directly from a GGUF header using Magnitude's `gguf_byte_bpe`
    /// and `ByteBpeTokenizer`.
    #[wasm_bindgen(js_name = fromGgufHeader)]
    pub fn from_gguf_header(header_bytes: &[u8]) -> Result<MagnitudeTokenizer, JsValue> {
        let dir = gguf::read_header(header_bytes.to_vec()).map_err(js_err)?;
        let payload = TokenizerPayload::from_directory(&dir);
        let config = gguf_byte_bpe(&payload, "gguf".into()).map_err(js_err)?;
        let tok = ByteBpeTokenizer::new(config).map_err(js_err)?;
        let chat_template = extract_default_chat_template(&dir);
        let bos_token = resolve_token_str(&dir, "tokenizer.ggml.bos_token_id");
        let eos_token = resolve_token_str(&dir, "tokenizer.ggml.eos_token_id");
        let architecture = dir
            .value("general.architecture")
            .and_then(GgufValue::string)
            .map(str::to_owned);
        Ok(MagnitudeTokenizer {
            backend: TokenizerBackend::Magnitude(tok),
            chat_template,
            bos_token,
            eos_token,
            architecture,
        })
    }

    /// Construct from a HuggingFace `tokenizer.json` string (optional chat template / special tokens).
    #[wasm_bindgen(js_name = fromHfJson)]
    pub fn from_hf_json(
        tokenizer_json: &str,
        chat_template: Option<String>,
        bos_token: Option<String>,
        eos_token: Option<String>,
        architecture: Option<String>,
    ) -> Result<MagnitudeTokenizer, JsValue> {
        let inner = tokenizers::Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(js_err)?;
        let bos_id = bos_token
            .as_deref()
            .and_then(|s| inner.token_to_id(s))
            .or_else(|| inner.token_to_id("<|startoftext|>"))
            .or_else(|| inner.token_to_id("<bos>"))
            .or_else(|| inner.token_to_id("<s>"));

        let mut eos_ids = Vec::new();
        for cand in [
            eos_token.as_deref(),
            Some("<|im_end|>"),
            Some("<|endoftext|>"),
            Some("<|eot_id|>"),
            Some("<end_of_turn>"),
            Some("</s>"),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(id) = inner.token_to_id(cand) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }

        Ok(MagnitudeTokenizer {
            backend: TokenizerBackend::HfJson {
                inner,
                bos_id,
                eos_ids,
            },
            chat_template,
            bos_token,
            eos_token,
            architecture,
        })
    }

    #[wasm_bindgen(js_name = vocabSize)]
    pub fn vocab_size(&self) -> usize {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => t.vocabulary(),
            TokenizerBackend::HfJson { inner, .. } => inner.get_vocab_size(true),
        }
    }

    #[wasm_bindgen(js_name = bosId)]
    pub fn bos_id(&self) -> Option<u32> {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => t.implicit_bos().map(|id| id.0),
            TokenizerBackend::HfJson { bos_id, .. } => *bos_id,
        }
    }

    #[wasm_bindgen(js_name = eosIds)]
    pub fn eos_ids(&self) -> Vec<u32> {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => t.stop_tokens().iter().map(|id| id.0).collect(),
            TokenizerBackend::HfJson { eos_ids, .. } => eos_ids.clone(),
        }
    }

    #[wasm_bindgen(js_name = chatTemplate)]
    pub fn chat_template(&self) -> Option<String> {
        self.chat_template.clone()
    }

    /// Encode text to token IDs. When `recognize_special` is true, special tokens
    /// like `<|im_start|>` and `<|im_end|>` are matched directly.
    pub fn encode(&self, text: &str, recognize_special: bool) -> Result<Vec<u32>, JsValue> {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => {
                let mode = if recognize_special {
                    SpecialTokens::Recognize
                } else {
                    SpecialTokens::Literal
                };
                let ids = t.encode(text, mode).map_err(js_err)?;
                Ok(ids.into_iter().map(|id| id.0).collect())
            }
            TokenizerBackend::HfJson { inner, .. } => {
                let enc = inner.encode(text, false).map_err(js_err)?;
                Ok(enc.get_ids().to_vec())
            }
        }
    }

    /// Encode a rendered chat prompt using Magnitude's `encode_sequence` (which
    /// handles implicit BOS insertion according to the GGUF header's `add_bos_token`).
    #[wasm_bindgen(js_name = encodeSequence)]
    pub fn encode_sequence(&self, text: &str) -> Result<Vec<u32>, JsValue> {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => {
                let seq = t.encode_sequence(text).map_err(js_err)?;
                Ok(seq.tokens.into_iter().map(|id| id.0).collect())
            }
            TokenizerBackend::HfJson { inner, bos_id, .. } => {
                let enc = inner.encode(text, false).map_err(js_err)?;
                let mut ids = enc.get_ids().to_vec();
                if let Some(bos) = *bos_id {
                    if ids.first().copied() != Some(bos) {
                        ids.insert(0, bos);
                    }
                }
                Ok(ids)
            }
        }
    }

    /// Decode token IDs to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, JsValue> {
        match &self.backend {
            TokenizerBackend::Magnitude(t) => {
                let mut dec = t.decoder(skip_special);
                let mut out = String::new();
                for &id in ids {
                    out.push_str(&dec.push(TokenId(id)).map_err(js_err)?);
                }
                out.push_str(&dec.finish().map_err(js_err)?);
                Ok(out)
            }
            TokenizerBackend::HfJson { inner, .. } => {
                inner.decode(ids, skip_special).map_err(js_err)
            }
        }
    }

    /// Render a chat message array JSON (`[{ role, content }, ...]`) using the
    /// model's own GGUF `tokenizer.chat_template` via `minijinja` (with Python
    /// string/dict compatibility). Falls back to ChatML if no template is embedded.
    #[wasm_bindgen(js_name = renderChat)]
    pub fn render_chat(
        &self,
        messages_json: &str,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, JsValue> {
        let messages: Vec<ChatMessage> = serde_json::from_str(messages_json).map_err(js_err)?;
        if let Some(tpl_src) = &self.chat_template {
            if let Ok(rendered) = render_jinja_template(
                tpl_src,
                &messages,
                add_generation_prompt,
                enable_thinking,
                self.bos_token.as_deref().unwrap_or(""),
                self.eos_token.as_deref().unwrap_or(""),
            ) {
                return Ok(rendered);
            }
        }
        Ok(fallback_chatml(
            &messages,
            add_generation_prompt,
            self.bos_token.as_deref(),
            self.architecture.as_deref(),
        ))
    }
}

fn render_jinja_template(
    source: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    enable_thinking: bool,
    bos_token: &str,
    eos_token: &str,
) -> Result<String, minijinja::Error> {
    // Strip HuggingFace training-only `{% generation %}` / `{% endgeneration %}` tags
    // (no-ops during inference, not part of standard Jinja2).
    let cleaned = source
        .replace("{%- generation -%}", "")
        .replace("{%- generation %}", "")
        .replace("{% generation -%}", "")
        .replace("{% generation %}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{%- endgeneration %}", "")
        .replace("{% endgeneration -%}", "")
        .replace("{% endgeneration %}", "");
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
        Err(minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            msg,
        ))
    });
    env.add_template("chat", &cleaned)?;
    let tmpl = env.get_template("chat")?;
    tmpl.render(minijinja::context! {
        messages => messages,
        add_generation_prompt => add_generation_prompt,
        enable_thinking => enable_thinking,
        bos_token => bos_token,
        eos_token => eos_token,
    })
}

fn fallback_chatml(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    bos_token: Option<&str>,
    architecture: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(bos) = bos_token {
        if !bos.is_empty() && !matches!(architecture, Some("qwen2" | "qwen3" | "nanbeige")) {
            out.push_str(bos);
        }
    }
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

/// Helper: resolve token strings array from a GGUF header (for diagnostics/tests).
#[wasm_bindgen]
pub fn gguf_vocab_len(header_bytes: &[u8]) -> Result<usize, JsValue> {
    let dir = gguf::read_header(header_bytes.to_vec()).map_err(js_err)?;
    let GgufValue::Array(arr) = dir
        .value("tokenizer.ggml.tokens")
        .ok_or_else(|| js_err("missing tokenizer.ggml.tokens"))?
    else {
        return Err(js_err("tokenizer.ggml.tokens is not an array"));
    };
    match arr.elements().map_err(js_err)? {
        Elements::String(s) => Ok(s.len()),
        _ => Err(js_err("tokenizer.ggml.tokens is not a string array")),
    }
}
