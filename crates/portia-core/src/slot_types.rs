//! Strongly-typed vocabulary token IDs, layer indices, and widened MLP slot offsets.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Strongly-typed vocabulary token ID (`0 .. vocab_size`), preventing local row/class offsets
/// (`0 .. 6`) from being confused with Qwen3.5 BPE token IDs (`5140`, `18104`, etc.).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TokenId(pub u32);

impl TokenId {
    /// First special/chat-control token ID in Qwen3.5 (`<|endoftext|>` / `<|im_start|>` block).
    pub const QWEN35_NATURAL_VOCAB_LIMIT: u32 = 248_044;

    #[inline]
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// True iff `self` lies strictly below the Qwen3.5 special/reserved token block.
    #[inline]
    #[must_use]
    pub const fn is_qwen35_natural_token(self) -> bool {
        self.0 < Self::QWEN35_NATURAL_VOCAB_LIMIT
    }
}

impl From<u32> for TokenId {
    #[inline]
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl From<TokenId> for u32 {
    #[inline]
    fn from(id: TokenId) -> Self {
        id.0
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Transformer decoder layer index (`0 .. num_layers`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

impl std::str::FromStr for LayerIndex {
    type Err = std::num::ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.trim().parse::<usize>().map(Self)
    }
}

/// Stock MLP `intermediate_size` ($M_{\text{base}}$, e.g. `3584` on `Qwen3.5-0.8B`, `12288` on `9B`)
/// before appending reserved cartridge slots.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BaseIntermediateSize(pub usize);

impl BaseIntermediateSize {
    #[inline]
    #[must_use]
    pub const fn new(size: usize) -> Self {
        Self(size)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Zero-based slot offset within the reserved `[0 .. widened_slots)` cartridge region.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RelativeSlotOffset(pub usize);

impl RelativeSlotOffset {
    #[inline]
    #[must_use]
    pub const fn new(offset: usize) -> Self {
        Self(offset)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Physical MLP neuron index (`base_intermediate_size + relative_offset`) in the widened MLP.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PhysicalSlotIndex(pub usize);

impl PhysicalSlotIndex {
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

    /// Resolve a boundary integer (encoded either as a `< base` relative offset or `>= base`
    /// physical index) into canonical `(RelativeSlotOffset, PhysicalSlotIndex)` once at
    /// deserialization boundaries so internal code never guesses from magnitude.
    #[inline]
    #[must_use]
    pub const fn resolve_flexible_boundary(
        raw: usize,
        base: BaseIntermediateSize,
    ) -> (RelativeSlotOffset, Self) {
        if raw >= base.0 {
            (RelativeSlotOffset(raw - base.0), Self(raw))
        } else {
            (RelativeSlotOffset(raw), Self(base.0 + raw))
        }
    }
}
