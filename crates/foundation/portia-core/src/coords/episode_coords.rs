//! Episode-horizon, D1 anchor, MoE expert, physical slot-span, and VCS identity coordinates
//! (`|Type| == |ValidStates|`; parsed once at CLI/wire/Parquet doors, carried as witnesses inside).

use super::loop_topology::CoordError;
use super::slot_types::PhysicalSlotIndex;
use crate::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
};
use crate::CoreProtocolError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;

/// Monotonic cross-actor episode step index (`0, 1, 2, ...`), strictly distinct from an actor's
/// local `TurnId(u32)` so multi-actor flights can never alias global step `4` with child turn `4`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GlobalStep(pub u32);

impl GlobalStep {
    #[inline]
    #[must_use]
    pub const fn new(step: u32) -> Self {
        Self(step)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn saturating_add(self, delta: u32) -> Self {
        Self(self.0.saturating_add(delta))
    }

    #[inline]
    #[must_use]
    pub const fn saturating_sub(self, delta: u32) -> Self {
        Self(self.0.saturating_sub(delta))
    }
}

impl From<u32> for GlobalStep {
    #[inline]
    fn from(step: u32) -> Self {
        Self(step)
    }
}

impl From<GlobalStep> for u32 {
    #[inline]
    fn from(step: GlobalStep) -> Self {
        step.0
    }
}

impl fmt::Display for GlobalStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for GlobalStep {
    type Err = std::num::ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let digits = trimmed
            .strip_prefix("step:")
            .or_else(|| trimmed.strip_prefix('s'))
            .unwrap_or(trimmed);
        digits.parse::<u32>().map(Self)
    }
}

/// Non-negative row identifier coupling `anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, and `states.safetensors` (`0 .. N_anchors`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "i64", into = "i64")]
pub struct AnchorId(pub u64);

impl AnchorId {
    #[inline]
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub fn as_i64(self) -> i64 {
        i64::try_from(self.0).unwrap_or(i64::MAX)
    }
}

impl TryFrom<i64> for AnchorId {
    type Error = CoreProtocolError;

    fn try_from(raw: i64) -> Result<Self, Self::Error> {
        u64::try_from(raw).map(Self).map_err(|_| {
            CoreProtocolError::BoundaryViolation(format!(
                "AnchorId must be non-negative, got {raw}"
            ))
        })
    }
}

impl From<AnchorId> for i64 {
    #[inline]
    fn from(id: AnchorId) -> Self {
        id.as_i64()
    }
}

impl fmt::Display for AnchorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Explicit causal parent link for a `D1` anchor row (`Root` vs `ChildOf(AnchorId)`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum AnchorParent {
    #[default]
    Root,
    ChildOf(AnchorId),
}

impl AnchorParent {
    pub fn from_optional_i64(raw: Option<i64>) -> Result<Self, CoreProtocolError> {
        match raw {
            None => Ok(Self::Root),
            Some(v) => AnchorId::try_from(v).map(Self::ChildOf),
        }
    }

    #[inline]
    #[must_use]
    pub fn to_optional_i64(self) -> Option<i64> {
        match self {
            Self::Root => None,
            Self::ChildOf(id) => Some(id.as_i64()),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_anchor_id(self) -> Option<AnchorId> {
        match self {
            Self::Root => None,
            Self::ChildOf(id) => Some(id),
        }
    }
}

/// Zero-based BPE token position inside a sequence (`0 .. seq_len`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "i64", into = "u32")]
pub struct TokenOffset(pub u32);

impl TokenOffset {
    #[inline]
    #[must_use]
    pub const fn new(offset: u32) -> Self {
        Self(offset)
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

impl TryFrom<i64> for TokenOffset {
    type Error = CoreProtocolError;

    fn try_from(raw: i64) -> Result<Self, Self::Error> {
        u32::try_from(raw).map(Self).map_err(|_| {
            CoreProtocolError::BoundaryViolation(format!(
                "TokenOffset must lie in 0..=u32::MAX, got {raw}"
            ))
        })
    }
}

impl From<u32> for TokenOffset {
    #[inline]
    fn from(offset: u32) -> Self {
        Self(offset)
    }
}

impl From<TokenOffset> for u32 {
    #[inline]
    fn from(offset: TokenOffset) -> Self {
        offset.0
    }
}

impl fmt::Display for TokenOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Deserialize)]
struct RawTokenSpan {
    start: TokenOffset,
    end: TokenOffset,
}

/// Validated half-open `[start, end)` BPE token interval enforcing `start <= end` on construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawTokenSpan")]
pub struct TokenSpan {
    start: TokenOffset,
    end: TokenOffset,
}

impl TokenSpan {
    pub fn try_new(start: TokenOffset, end: TokenOffset) -> Result<Self, CoreProtocolError> {
        if start > end {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "TokenSpan start ({start}) > end ({end})"
            )));
        }
        Ok(Self { start, end })
    }

    #[inline]
    #[must_use]
    pub const fn start(self) -> TokenOffset {
        self.start
    }

    #[inline]
    #[must_use]
    pub const fn end(self) -> TokenOffset {
        self.end
    }

    #[inline]
    #[must_use]
    pub const fn len(self) -> u32 {
        self.end.0.saturating_sub(self.start.0)
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start.0 >= self.end.0
    }
}

impl TryFrom<RawTokenSpan> for TokenSpan {
    type Error = CoreProtocolError;

    fn try_from(raw: RawTokenSpan) -> Result<Self, Self::Error> {
        Self::try_new(raw.start, raw.end)
    }
}

/// Routed MoE expert index (`0 ..= 254`; `255` reserved strictly as the Parquet fixed-list pad sentinel).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct ExpertIndex(u8);

impl ExpertIndex {
    pub const PARQUET_PAD_SENTINEL: u8 = u8::MAX;
    pub const INKLING_BASE_EXPERT_COUNT: u8 = 128;

    pub const fn try_new(index: u8) -> Result<Self, CoordError> {
        if index == Self::PARQUET_PAD_SENTINEL {
            Err(CoordError::InvalidSyntax {
                raw: String::new(),
                detail: String::new(),
            })
        } else {
            Ok(Self(index))
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_parquet_u8(raw: u8) -> Option<Self> {
        if raw == Self::PARQUET_PAD_SENTINEL {
            None
        } else {
            Some(Self(raw))
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_parquet_u8(opt: Option<Self>) -> u8 {
        match opt {
            Some(idx) => idx.0,
            None => Self::PARQUET_PAD_SENTINEL,
        }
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

    #[inline]
    #[must_use]
    pub const fn is_base_inkling_expert(self) -> bool {
        self.0 < Self::INKLING_BASE_EXPERT_COUNT
    }
}

impl TryFrom<u8> for ExpertIndex {
    type Error = CoreProtocolError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        if raw == Self::PARQUET_PAD_SENTINEL {
            Err(CoreProtocolError::BoundaryViolation(
                "expert index 255 is reserved as the Parquet right-pad sentinel".to_string(),
            ))
        } else {
            Ok(Self(raw))
        }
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
        write!(f, "e{}", self.0)
    }
}

/// Non-empty contiguous `[lo .. lo + count)` physical slot span (`0..0` and `lo > hi` unconstructable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalSlotSpan {
    lo: PhysicalSlotIndex,
    count: NonZeroUsize,
}

impl PhysicalSlotSpan {
    #[inline]
    #[must_use]
    pub const fn new(lo: PhysicalSlotIndex, count: NonZeroUsize) -> Self {
        Self { lo, count }
    }

    pub fn try_from_lo_hi(lo: usize, hi: usize) -> Result<Self, CoreProtocolError> {
        let len = hi.checked_sub(lo).and_then(NonZeroUsize::new).ok_or_else(|| {
            CoreProtocolError::BoundaryViolation(format!(
                "PhysicalSlotSpan requires lo < hi, got [{lo}..{hi})"
            ))
        })?;
        Ok(Self {
            lo: PhysicalSlotIndex::new(lo),
            count: len,
        })
    }

    #[inline]
    #[must_use]
    pub const fn lo(self) -> PhysicalSlotIndex {
        self.lo
    }

    #[inline]
    #[must_use]
    pub const fn hi(self) -> PhysicalSlotIndex {
        PhysicalSlotIndex::new(self.lo.0 + self.count.get())
    }

    #[inline]
    #[must_use]
    pub const fn count(self) -> NonZeroUsize {
        self.count
    }
}

/// Validated `Inkling-2-Mini` vocabulary row index legal for `Exo` ISA surgery
/// (`< 200_058` unpadded limit and `!= 200_054` `TOK_IMAGE_PLACEHOLDER`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct ExoPatchableTokenId(u32);

impl ExoPatchableTokenId {
    pub fn try_new(id: u32) -> Result<Self, CoreProtocolError> {
        if id as usize >= INKLING_UNPADDED_VOCAB_SIZE {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "token ID {id} >= INKLING_UNPADDED_VOCAB_SIZE ({INKLING_UNPADDED_VOCAB_SIZE})"
            )));
        }
        if id == TOK_IMAGE_PLACEHOLDER {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "token ID {id} is reserved TOK_IMAGE_PLACEHOLDER and must never be patched"
            )));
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
    type Error = CoreProtocolError;

    fn try_from(id: u32) -> Result<Self, Self::Error> {
        Self::try_new(id)
    }
}

impl From<ExoPatchableTokenId> for u32 {
    #[inline]
    fn from(id: ExoPatchableTokenId) -> Self {
        id.0
    }
}

impl From<ExoChannel> for ExoPatchableTokenId {
    #[inline]
    fn from(ch: ExoChannel) -> Self {
        Self(ch.token_id())
    }
}

impl TryFrom<ExoRoleEnvelope> for ExoPatchableTokenId {
    type Error = CoreProtocolError;

    fn try_from(role: ExoRoleEnvelope) -> Result<Self, Self::Error> {
        Self::try_new(role.token_id())
    }
}

impl fmt::Display for ExoPatchableTokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Validated lowercase hexadecimal Git commit identifier (`7..=64` hex chars), distinct from `JjOpId`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct GitCommitSha(String);

impl GitCommitSha {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, CoreProtocolError> {
        let norm = raw.as_ref().trim().to_ascii_lowercase();
        if !(7..=64).contains(&norm.len()) || !norm.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid GitCommitSha {:?}: expected 7..=64 ASCII hex chars",
                raw.as_ref()
            )));
        }
        Ok(Self(norm))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for GitCommitSha {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for GitCommitSha {
    type Error = CoreProtocolError;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<GitCommitSha> for String {
    #[inline]
    fn from(sha: GitCommitSha) -> Self {
        sha.0
    }
}

impl FromStr for GitCommitSha {
    type Err = CoreProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_new(s)
    }
}

impl fmt::Display for GitCommitSha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated Jujutsu operation-log identifier (`non-empty ASCII hex`), distinct from `GitCommitSha`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct JjOpId(String);

impl JjOpId {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, CoreProtocolError> {
        let norm = raw.as_ref().trim().to_ascii_lowercase();
        if norm.is_empty() || norm.len() > 128 || !norm.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid JjOpId {:?}: expected non-empty ASCII hex string",
                raw.as_ref()
            )));
        }
        Ok(Self(norm))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for JjOpId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for JjOpId {
    type Error = CoreProtocolError;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<JjOpId> for String {
    #[inline]
    fn from(id: JjOpId) -> Self {
        id.0
    }
}

impl FromStr for JjOpId {
    type Err = CoreProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_new(s)
    }
}

impl fmt::Display for JjOpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated Jujutsu change identifier (`non-empty ASCII lowercase alphanumeric`, e.g. `k..z` reverse hex).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct JjChangeId(String);

impl JjChangeId {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, CoreProtocolError> {
        let norm = raw.as_ref().trim().to_ascii_lowercase();
        if norm.is_empty() || norm.len() > 128 || !norm.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid JjChangeId {:?}: expected non-empty ASCII alphanumeric string",
                raw.as_ref()
            )));
        }
        Ok(Self(norm))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for JjChangeId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for JjChangeId {
    type Error = CoreProtocolError;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<JjChangeId> for String {
    #[inline]
    fn from(id: JjChangeId) -> Self {
        id.0
    }
}

impl FromStr for JjChangeId {
    type Err = CoreProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_new(s)
    }
}

impl fmt::Display for JjChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated non-empty Docker container ID or container name (`no whitespace or NUL bytes`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ContainerId(String);

impl ContainerId {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, CoreProtocolError> {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty()
            || trimmed.len() > 256
            || trimmed
                .bytes()
                .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid ContainerId {:?}",
                raw.as_ref()
            )));
        }
        Ok(Self(trimmed.to_string()))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for ContainerId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ContainerId {
    type Error = CoreProtocolError;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<ContainerId> for String {
    #[inline]
    fn from(id: ContainerId) -> Self {
        id.0
    }
}

impl FromStr for ContainerId {
    type Err = CoreProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_new(s)
    }
}

impl fmt::Display for ContainerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
