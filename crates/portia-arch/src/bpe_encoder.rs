//! Pluggable natural-vocabulary BPE encoder (`PlainBpeEncoder`) unifying Rust `ContextTree` /
//! `Collar4SplicePlan` / `SnapshotReplayPlan` token counts with Python's `PlainVocabCodec`
//! (`< INKLING_NATURAL_VOCAB_LIMIT = 199_998`, `ADR-08`, `ADR-12`).

use crate::error::{HarnessInternalError, ModelVisibleToolError};
use portia_core::exo::{PlainBpeTokens, INKLING_NATURAL_VOCAB_LIMIT};
use std::path::{Component, Path, PathBuf};
use tokenizers::Tokenizer;

/// Natural-vocabulary BPE encoder producing sealed [`PlainBpeTokens`] (`< 199_998`) with zero
/// `tml_v0` control-token injection.
pub trait PlainBpeEncoder: Send + Sync + std::fmt::Debug {
    /// Encode plain UTF-8 text without adding special framing tokens, rejecting any token ID
    /// `>= INKLING_NATURAL_VOCAB_LIMIT`.
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError>;
}

/// Deterministic `byte + 1` (`1..=256`) encoder strictly for offline mock-worker unit and
/// `proptest` suites that synthesize `1`-token-per-byte mock responses without a checkpoint on disk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BytePlusOneBpeEncoder;

impl BytePlusOneBpeEncoder {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PlainBpeEncoder for BytePlusOneBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        if text.is_empty() {
            return Ok(PlainBpeTokens::empty());
        }
        let ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
        PlainBpeTokens::try_new(ids).map_err(|err| ModelVisibleToolError::PlainBpeEncoding {
            detail: err.to_string(),
        })
    }
}

/// Real HuggingFace `tokenizers::Tokenizer` natural-vocabulary BPE encoder matching Python's
/// `PlainVocabCodec` (`encode(text, add_special_tokens=False, split_special_tokens=True)` and
/// `< INKLING_NATURAL_VOCAB_LIMIT`).
pub struct HfPlainBpeEncoder {
    tokenizer: Tokenizer,
    natural_vocab_limit: u32,
}

impl std::fmt::Debug for HfPlainBpeEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfPlainBpeEncoder")
            .field("natural_vocab_limit", &self.natural_vocab_limit)
            .finish_non_exhaustive()
    }
}

fn strip_reserved_special_added_tokens(
    raw_bytes: &[u8],
    natural_vocab_limit: u32,
) -> Result<Vec<u8>, HarnessInternalError> {
    let mut doc: serde_json::Value = serde_json::from_slice(raw_bytes).map_err(|err| {
        HarnessInternalError::Tokenizer {
            detail: format!("invalid tokenizer.json: {err}"),
        }
    })?;
    if let Some(added) = doc
        .as_object_mut()
        .and_then(|obj| obj.get_mut("added_tokens"))
        .and_then(serde_json::Value::as_array_mut)
    {
        added.retain(|entry| {
            let is_special = entry
                .get("special")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let id = entry.get("id").and_then(serde_json::Value::as_u64);
            !matches!(id, Some(raw_id) if is_special && raw_id >= u64::from(natural_vocab_limit))
        });
    }
    serde_json::to_vec(&doc).map_err(|err| HarnessInternalError::Tokenizer {
        detail: format!("re-serializing filtered tokenizer.json failed: {err}"),
    })
}

impl HfPlainBpeEncoder {
    /// Wrap an in-memory [`Tokenizer`], disabling padding and truncation and enforcing
    /// `< INKLING_NATURAL_VOCAB_LIMIT`.
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Result<Self, HarnessInternalError> {
        Self::from_tokenizer_with_limit(tokenizer, INKLING_NATURAL_VOCAB_LIMIT)
    }

    /// Wrap an in-memory [`Tokenizer`] with an explicit `natural_vocab_limit <= INKLING_NATURAL_VOCAB_LIMIT`.
    pub fn from_tokenizer_with_limit(
        mut tokenizer: Tokenizer,
        natural_vocab_limit: u32,
    ) -> Result<Self, HarnessInternalError> {
        if natural_vocab_limit == 0 || natural_vocab_limit > INKLING_NATURAL_VOCAB_LIMIT {
            return Err(HarnessInternalError::Tokenizer {
                detail: format!(
                    "natural_vocab_limit {natural_vocab_limit} must lie in 1..={INKLING_NATURAL_VOCAB_LIMIT}"
                ),
            });
        }
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|err| HarnessInternalError::Tokenizer {
                detail: format!("disabling tokenizer truncation failed: {err}"),
            })?;
        Ok(Self {
            tokenizer,
            natural_vocab_limit,
        })
    }

    /// Load a `tokenizer.json` byte buffer, stripping `special == true` added tokens
    /// `>= INKLING_NATURAL_VOCAB_LIMIT` so `encode(text, false)` matches Python's
    /// `split_special_tokens=True` behavior.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, HarnessInternalError> {
        let filtered = strip_reserved_special_added_tokens(bytes, INKLING_NATURAL_VOCAB_LIMIT)?;
        let tokenizer =
            Tokenizer::from_bytes(&filtered).map_err(|err| HarnessInternalError::Tokenizer {
                detail: format!("loading tokenizer from JSON bytes failed: {err}"),
            })?;
        Self::from_tokenizer(tokenizer)
    }

    /// Load `<checkpoint_dir>/tokenizer.json` (or a direct `tokenizer.json` file path).
    pub fn from_file(path: &Path) -> Result<Self, HarnessInternalError> {
        let tok_path = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        let bytes = std::fs::read(&tok_path).map_err(|err| HarnessInternalError::Tokenizer {
            detail: format!("reading {}: {err}", tok_path.display()),
        })?;
        Self::from_json_bytes(&bytes)
    }

    /// Resolve `model` as a local `tokenizer.json`, local checkpoint directory, or cached
    /// HuggingFace Hub repository ID (`thinkingmachines/Inkling-2-Mini`) and load its BPE encoder.
    pub fn from_model_or_cache(model: &str) -> Result<Self, HarnessInternalError> {
        let tok_path = resolve_tokenizer_json_for_model(model).ok_or_else(|| {
            HarnessInternalError::Tokenizer {
                detail: format!(
                    "could not locate tokenizer.json for model {model:?} locally or in HuggingFace Hub cache"
                ),
            }
        })?;
        Self::from_file(&tok_path)
    }

    #[must_use]
    pub const fn natural_vocab_limit(&self) -> u32 {
        self.natural_vocab_limit
    }
}

impl PlainBpeEncoder for HfPlainBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        if text.is_empty() {
            return Ok(PlainBpeTokens::empty());
        }
        let encoding = self.tokenizer.encode(text, false).map_err(|err| {
            ModelVisibleToolError::PlainBpeEncoding {
                detail: format!("tokenizers encode failed: {err}"),
            }
        })?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        if let Some((idx, &tid)) = ids
            .iter()
            .enumerate()
            .find(|(_, &t)| t >= self.natural_vocab_limit)
        {
            return Err(ModelVisibleToolError::PlainBpeEncoding {
                detail: format!(
                    "plain BPE token at index {idx} carries reserved/control ID {tid} >= {}",
                    self.natural_vocab_limit
                ),
            });
        }
        PlainBpeTokens::try_new(ids).map_err(|err| ModelVisibleToolError::PlainBpeEncoding {
            detail: err.to_string(),
        })
    }
}

fn non_empty_trimmed(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

fn resolve_hf_hub_cache_root_env() -> Option<PathBuf> {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let huggingface_hub_cache = std::env::var("HUGGINGFACE_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let home = std::env::var("HOME").ok();
    if let Some(hub) = non_empty_trimmed(hf_hub_cache.as_deref()) {
        return Some(PathBuf::from(hub));
    }
    if let Some(hub) = non_empty_trimmed(huggingface_hub_cache.as_deref()) {
        return Some(PathBuf::from(hub));
    }
    if let Some(hf_root) = non_empty_trimmed(hf_home.as_deref()) {
        return Some(PathBuf::from(hf_root).join("hub"));
    }
    non_empty_trimmed(home.as_deref()).map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
}

fn is_single_normal_component(rev: &str) -> bool {
    let mut comps = Path::new(rev).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// Resolve `tokenizer.json` for `model` inside an explicit HuggingFace Hub `cache_root`.
#[must_use]
pub fn resolve_tokenizer_json_in_cache_root(cache_root: &Path, model: &str) -> Option<PathBuf> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return None;
    }
    let hub_dir = if trimmed.starts_with("models--") {
        trimmed.to_string()
    } else if let Some((org, repo)) = trimmed.split_once('/') {
        format!("models--{org}--{repo}")
    } else {
        trimmed.to_string()
    };
    let repo_dir = cache_root.join(hub_dir);
    let snaps_dir = repo_dir.join("snapshots");
    if !snaps_dir.is_dir() {
        return None;
    }
    if let Ok(raw_ref) = std::fs::read_to_string(repo_dir.join("refs/main")) {
        let rev = raw_ref.trim();
        if is_single_normal_component(rev) {
            let candidate = snaps_dir.join(rev).join("tokenizer.json");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let mut valid: Vec<PathBuf> = std::fs::read_dir(snaps_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path().join("tokenizer.json")))
        .filter(|p| p.is_file())
        .collect();
    valid.sort();
    valid.pop()
}

/// Resolve `tokenizer.json` for `model` from a direct file path, local checkpoint directory, or
/// local HuggingFace Hub cache (`HF_HUB_CACHE` -> `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` ->
/// `$HOME/.cache/huggingface/hub`).
#[must_use]
pub fn resolve_tokenizer_json_for_model(model: &str) -> Option<PathBuf> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.is_file() && direct.file_name().is_some_and(|n| n == "tokenizer.json") {
        return Some(direct.to_path_buf());
    }
    let in_dir = direct.join("tokenizer.json");
    if in_dir.is_file() {
        return Some(in_dir);
    }
    let cache_root = resolve_hf_hub_cache_root_env()?;
    resolve_tokenizer_json_in_cache_root(&cache_root, trimmed)
}
