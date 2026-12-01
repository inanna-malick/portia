//! Exo-facing error adapter for the shared natural-vocabulary tokenizer.
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use portia_arch::bpe_encoder as shared;
use portia_core::exo::PlainBpeTokens;
use std::path::Path;

pub use shared::{
    resolve_tokenizer_json_for_model, resolve_tokenizer_json_in_cache_root, BytePlusOneBpeEncoder,
};

pub trait PlainBpeEncoder: Send + Sync + std::fmt::Debug {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError>;
}

impl PlainBpeEncoder for BytePlusOneBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        seal_plain(shared::PlainBpeEncoder::encode_plain(self, text))
    }
}

fn seal_plain(
    ids: Result<Vec<u32>, shared::PlainBpeError>,
) -> Result<PlainBpeTokens, ModelVisibleToolError> {
    let ids = ids.map_err(|err| ModelVisibleToolError::PlainBpeEncoding { detail: err.detail })?;
    PlainBpeTokens::try_new(ids).map_err(|err| ModelVisibleToolError::PlainBpeEncoding {
        detail: err.to_string(),
    })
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
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_json_bytes(bytes))
    }

    pub fn from_file(path: &Path) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_file(path))
    }

    pub fn from_model_or_cache(model: &str) -> Result<Self, HarnessInternalError> {
        Self::wrap(shared::HfPlainBpeEncoder::from_model_or_cache(model))
    }
}

impl PlainBpeEncoder for HfPlainBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
        seal_plain(shared::PlainBpeEncoder::encode_plain(&self.0, text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::exo::INKLING_NATURAL_VOCAB_LIMIT;

    #[test]
    fn checkpoint_tokens_still_pass_the_inkling_plain_witness() {
        assert!(seal_plain(Ok(vec![INKLING_NATURAL_VOCAB_LIMIT - 1])).is_ok());
        assert!(seal_plain(Ok(vec![INKLING_NATURAL_VOCAB_LIMIT])).is_err());
    }
}
