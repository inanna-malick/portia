//! Checkpoint tokenizer selection and plain or explicitly framed encoding.
use crate::model_identity::EffectiveTokenizer;
use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokenizers::Tokenizer;

#[derive(Debug, thiserror::Error)]
#[error("{detail}")]
pub struct PlainBpeError {
    pub detail: String,
}

fn encoding_error(detail: impl ToString) -> PlainBpeError {
    PlainBpeError {
        detail: detail.to_string(),
    }
}

/// Exclusive upper bound of ordinary tokens in an effective checkpoint vocabulary.
/// Individual special tokens can also occur below this bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NaturalVocabCeiling(NonZeroU32);

impl NaturalVocabCeiling {
    pub(crate) fn from_width(width: usize, special: &BTreeSet<u32>) -> Result<Self, PlainBpeError> {
        let width = u32::try_from(width).map_err(encoding_error)?;
        (0..width)
            .rev()
            .find(|id| !special.contains(id))
            .and_then(|last| NonZeroU32::new(last + 1))
            .map(Self)
            .ok_or_else(|| encoding_error("checkpoint has no natural vocabulary"))
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Encode unframed text into ordinary tokens of the loaded checkpoint.
pub trait PlainBpeEncoder: Send + Sync + std::fmt::Debug {
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, PlainBpeError>;
}

/// One ordinary token per byte for deterministic mock workers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BytePlusOneBpeEncoder;

impl PlainBpeEncoder for BytePlusOneBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, PlainBpeError> {
        Ok(text.bytes().map(|b| u32::from(b) + 1).collect())
    }
}

pub struct HfPlainBpeEncoder {
    wire: Tokenizer,
    plain: OnceLock<Tokenizer>,
    special: BTreeSet<u32>,
    natural_ceiling: NaturalVocabCeiling,
}

impl std::fmt::Debug for HfPlainBpeEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfPlainBpeEncoder")
            .field("natural_ceiling", &self.natural_ceiling)
            .finish_non_exhaustive()
    }
}

impl HfPlainBpeEncoder {
    pub(crate) fn from_tokenizer(
        mut tokenizer: Tokenizer,
        special: BTreeSet<u32>,
    ) -> Result<Self, PlainBpeError> {
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(encoding_error)?;
        tokenizer.set_encode_special_tokens(false);
        let natural_ceiling =
            NaturalVocabCeiling::from_width(tokenizer.get_vocab_size(true), &special)?;
        Ok(Self {
            wire: tokenizer,
            plain: OnceLock::new(),
            special,
            natural_ceiling,
        })
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, PlainBpeError> {
        EffectiveTokenizer::from_worker(bytes)
            .and_then(EffectiveTokenizer::encoder)
            .map_err(encoding_error)
    }

    pub fn from_file(path: &Path) -> Result<Self, PlainBpeError> {
        EffectiveTokenizer::read(path)
            .and_then(EffectiveTokenizer::encoder)
            .map_err(encoding_error)
    }

    pub fn from_model_or_cache(model: &str) -> Result<Self, PlainBpeError> {
        let path = resolve_tokenizer_json_for_model(model).ok_or_else(|| {
            encoding_error(format!("could not locate tokenizer.json for {model:?}"))
        })?;
        Self::from_file(&path)
    }

    /// Encode already framed wire exactly as worker prefill does, retaining role
    /// delimiters without applying a second template or adding BOS/EOS.
    pub fn encode_checkpoint_wire(&self, text: &str) -> Result<Vec<u32>, PlainBpeError> {
        let encoding = self.wire.encode(text, false).map_err(encoding_error)?;
        Ok(encoding.get_ids().to_vec())
    }
}

impl PlainBpeEncoder for HfPlainBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, PlainBpeError> {
        let tokenizer = self.plain.get_or_init(|| {
            let mut tokenizer = self.wire.clone();
            let protocol: Vec<_> = tokenizer
                .get_added_tokens_decoder()
                .into_iter()
                .filter(|(id, token)| !token.special && self.special.contains(id))
                .map(|(_, token)| token.special(true))
                .collect();
            if !protocol.is_empty() {
                tokenizer.add_special_tokens(&protocol);
            }
            tokenizer.set_encode_special_tokens(true);
            tokenizer
        });
        let encoded = tokenizer.encode(text, false).map_err(encoding_error)?;
        let ids = encoded.get_ids();
        if let Some(id) = ids
            .iter()
            .find(|id| **id >= self.natural_ceiling.get() || self.special.contains(*id))
        {
            return Err(encoding_error(format!(
                "plain text encoded as reserved ID {id}"
            )));
        }
        Ok(ids.to_vec())
    }
}

/// Resolve `tokenizer.json` in an explicit HF Hub cache.
#[must_use]
pub fn resolve_tokenizer_json_in_cache_root(cache_root: &Path, model: &str) -> Option<PathBuf> {
    crate::hf_cache::resolve_snapshot_with(cache_root, model, |dir| {
        dir.join("tokenizer.json").is_file()
    })
    .map(|dir| dir.join("tokenizer.json"))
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
    crate::hf_cache::resolve_cached_snapshot_with(trimmed, |dir| {
        dir.join("tokenizer.json").is_file()
    })
    .map(|dir| dir.join("tokenizer.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    #[test]
    fn high_ordinary_token_and_role_have_different_plain_and_wire_access() {
        let high_id = 200_002;
        let mut vocab = serde_json::Map::new();
        for id in 0..=high_id {
            vocab.insert(format!("word{id}"), Value::from(id));
        }
        let mut tokenizer = Tokenizer::from_bytes(
            serde_json::to_vec(&json!({
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "word0" }
            }))
            .unwrap(),
        )
        .unwrap();
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("word1", true)]);
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<role>", true)]);
        let doc: Value = serde_json::from_str(&tokenizer.to_string(false).unwrap()).unwrap();
        let enc = HfPlainBpeEncoder::from_json_bytes(&serde_json::to_vec(&doc).unwrap()).unwrap();
        assert_eq!(enc.natural_ceiling.get(), high_id + 1);
        assert_eq!(enc.encode_plain("word200002").unwrap(), [high_id]);
        assert!(enc.encode_plain("word1").is_err());
        assert_eq!(enc.encode_checkpoint_wire("word1").unwrap(), [1]);
        assert_eq!(enc.encode_checkpoint_wire("<role>").unwrap(), [high_id + 1]);
        assert!(!enc.encode_plain("<role>").unwrap().contains(&(high_id + 1)));
    }
}
