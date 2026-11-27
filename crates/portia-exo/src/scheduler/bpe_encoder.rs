//! Exo-facing error adapter for the shared natural-vocabulary tokenizer.
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use portia_arch::bpe_encoder as shared;
use portia_core::exo::PlainBpeTokens;
use std::path::Path;
use tokenizers::Tokenizer;

pub use shared::{
    resolve_tokenizer_json_for_model, resolve_tokenizer_json_in_cache_root, BytePlusOneBpeEncoder,
};

pub trait PlainBpeEncoder: Send + Sync + std::fmt::Debug {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError>;
}

impl PlainBpeEncoder for BytePlusOneBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        shared::PlainBpeEncoder::encode_plain(self, text).map_err(encoding_error)
    }
}

fn encoding_error(err: shared::PlainBpeError) -> ModelVisibleToolError {
    ModelVisibleToolError::PlainBpeEncoding { detail: err.detail }
}

#[derive(Debug)]
pub struct HfPlainBpeEncoder(shared::HfPlainBpeEncoder);

impl HfPlainBpeEncoder {
    fn wrap(
        result: Result<shared::HfPlainBpeEncoder, shared::PlainBpeError>,
    ) -> Result<Self, HarnessInternalError> {
        result
            .map(Self)
            .map_err(|err| HarnessInternalError::Tokenizer { detail: err.detail })
    }
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_tokenizer(tokenizer))
    }

    pub fn from_tokenizer_with_limit(
        tokenizer: Tokenizer,
        natural_vocab_limit: u32,
    ) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_tokenizer_with_limit(
            tokenizer,
            natural_vocab_limit,
        ))
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_json_bytes(bytes))
    }

    pub fn from_file(path: &Path) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_file(path))
    }

    pub fn from_model_or_cache(model: &str) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_model_or_cache(model))
    }
    #[must_use]
    pub const fn natural_vocab_limit(&self) -> u32 {
        self.0.natural_vocab_limit()
    }
}

impl PlainBpeEncoder for HfPlainBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        shared::PlainBpeEncoder::encode_plain(&self.0, text).map_err(encoding_error)
    }
}
