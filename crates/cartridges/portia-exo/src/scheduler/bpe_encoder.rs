//! Exo-facing error adapter for the shared natural-vocabulary tokenizer.
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use portia_arch::bpe_encoder as shared;
use portia_core::exo::InklingPlainBpeTokens;
use std::path::Path;

pub use shared::{
    resolve_tokenizer_json_for_model, resolve_tokenizer_json_in_cache_root, BytePlusOneBpeEncoder,
};

pub trait PlainBpeEncoder: Send + Sync + std::fmt::Debug {
    fn encode_plain(&self, text: &str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>;
}

impl PlainBpeEncoder for BytePlusOneBpeEncoder {
    fn encode_plain(&self, text: &str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError> {
        seal_plain(shared::PlainBpeEncoder::encode_plain(self, text))
    }
}

fn seal_plain(
    ids: Result<portia_core::bpe::PlainBpeTokens, shared::PlainBpeError>,
) -> Result<InklingPlainBpeTokens, ModelVisibleToolError> {
    let ids = ids.map_err(|err| ModelVisibleToolError::PlainBpeEncoding { detail: err.detail })?;
    InklingPlainBpeTokens::try_from(ids).map_err(|err| ModelVisibleToolError::PlainBpeEncoding {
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
    fn encode_plain(&self, text: &str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError> {
        seal_plain(shared::PlainBpeEncoder::encode_plain(&self.0, text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::bpe::NaturalVocabulary;
    use portia_core::exo::{INKLING_NATURAL_VOCAB_LIMIT, TOK_MESSAGE_SYSTEM};

    #[test]
    fn checkpoint_plain_tokens_must_pass_the_fixed_inkling_isa_before_framing() {
        let qwen = NaturalVocabulary::from_effective_width(201_000, Default::default()).unwrap();
        let valid = qwen.seal(vec![INKLING_NATURAL_VOCAB_LIMIT - 1]).unwrap();
        assert_eq!(
            seal_plain(Ok(valid)).unwrap().as_slice(),
            &[INKLING_NATURAL_VOCAB_LIMIT - 1]
        );
        for id in [INKLING_NATURAL_VOCAB_LIMIT, TOK_MESSAGE_SYSTEM] {
            let checkpoint_text = qwen.seal(vec![31, id]).unwrap();
            assert!(seal_plain(Ok(checkpoint_text)).is_err());
        }
    }
}
