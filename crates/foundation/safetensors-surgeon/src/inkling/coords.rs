//! Validated standalone domain coordinates (`LayerIndex`, `ExpertIndex`, `ExoPatchableTokenId`)
//! for `safetensors-surgeon`, preventing raw integer mixups and `200_054` `image_token` overwrites
//! by construction without pulling external workspace dependencies into `Cargo.toml`.

use crate::inkling::tokenizer::{INKLING_IMAGE_TOKEN_ID, INKLING_UNPADDED_VOCAB_SIZE};
use crate::SurgeonError;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Physical Transformer decoder layer index (`0 .. num_layers`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerIndex(pub usize);

impl LayerIndex {
    #[inline]
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for LayerIndex {
    #[inline]
    fn from(index: usize) -> Self {
        Self(index)
    }
}

impl From<LayerIndex> for usize {
    #[inline]
    fn from(index: LayerIndex) -> Self {
        index.0
    }
}

impl fmt::Display for LayerIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Routed MoE expert index (`0 ..= 254`; `255` reserved strictly as the Parquet pad sentinel).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct ExpertIndex(u8);

impl ExpertIndex {
    pub const PARQUET_PAD_SENTINEL: u8 = u8::MAX;
    pub const INKLING_BASE_EXPERT_COUNT: u8 = 128;

    pub fn try_new(index: u8) -> Result<Self, SurgeonError> {
        if index == Self::PARQUET_PAD_SENTINEL {
            return Err(SurgeonError::ConfigMismatch(
                "expert index 255 is reserved as the Parquet right-pad sentinel".into(),
            ));
        }
        Ok(Self(index))
    }

    pub(crate) const fn new_const(index: u8) -> Self {
        assert!(index != Self::PARQUET_PAD_SENTINEL);
        Self(index)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl TryFrom<u8> for ExpertIndex {
    type Error = SurgeonError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl TryFrom<usize> for ExpertIndex {
    type Error = SurgeonError;

    fn try_from(raw: usize) -> Result<Self, Self::Error> {
        let byte = u8::try_from(raw).map_err(|_| {
            SurgeonError::ConfigMismatch(format!("expert index {raw} exceeds u8 range 0..255"))
        })?;
        Self::try_new(byte)
    }
}

impl From<ExpertIndex> for u8 {
    #[inline]
    fn from(idx: ExpertIndex) -> Self {
        idx.0
    }
}

impl fmt::Display for ExpertIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Validated `Inkling-2-Mini` vocabulary row index legal for zero-resize `Exo` ISA surgery
/// (`< 200_058` unpadded limit and `!= 200_054` reserved `image_token`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct ExoPatchableTokenId(u32);

impl ExoPatchableTokenId {
    pub fn try_new(id: u32) -> Result<Self, SurgeonError> {
        if id as usize == INKLING_IMAGE_TOKEN_ID {
            return Err(SurgeonError::ConfigMismatch(format!(
                "token_id {id} is reserved for Inkling2Processor image_token and must never be patched"
            )));
        }
        if id as usize >= INKLING_UNPADDED_VOCAB_SIZE {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: "vocab".into(),
                row_index: id as usize,
                num_rows: INKLING_UNPADDED_VOCAB_SIZE,
            });
        }
        Ok(Self(id))
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl TryFrom<u32> for ExoPatchableTokenId {
    type Error = SurgeonError;

    fn try_from(id: u32) -> Result<Self, Self::Error> {
        Self::try_new(id)
    }
}

impl TryFrom<usize> for ExoPatchableTokenId {
    type Error = SurgeonError;

    fn try_from(id: usize) -> Result<Self, Self::Error> {
        if id == INKLING_IMAGE_TOKEN_ID {
            return Err(SurgeonError::ConfigMismatch(format!(
                "token_id {id} is reserved for Inkling2Processor image_token and must never be patched"
            )));
        }
        if id >= INKLING_UNPADDED_VOCAB_SIZE {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: "vocab".into(),
                row_index: id,
                num_rows: INKLING_UNPADDED_VOCAB_SIZE,
            });
        }
        Ok(Self(id as u32))
    }
}

impl From<ExoPatchableTokenId> for u32 {
    #[inline]
    fn from(id: ExoPatchableTokenId) -> Self {
        id.0
    }
}

impl fmt::Display for ExoPatchableTokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
