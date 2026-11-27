//! Authoritative checkpoint compatibility & artifact provenance contract (`Boundary D`).
//! Seals [`CheckpointCompatibilityKey`] + [`ProvenanceAttestation`] (`|Type| == |ValidStates|`, `0` `_ =>`).

pub mod model_witness;

/// Default dynamic widened slot bank capacity.
pub const TOTAL_RESERVED_SLOTS: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireCartridgeHeader {
    pub model_family: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_sha256: Option<String>,
}

pub use model_witness::{
    LayerAttentionKind, MeasuredWorkerHello, OutputHeadBinding, QueryLayout, QwenToolTokenWitness,
    RmsNormWeightConvention,
};

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

/// Canonical floating-point compute precision for activation capture and cartridge execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ComputeDtype {
    #[serde(rename = "bfloat16", alias = "bf16", alias = "torch.bfloat16", alias = "BF16")]
    Bfloat16,
    #[serde(rename = "float16", alias = "fp16", alias = "torch.float16", alias = "F16")]
    Float16,
    #[serde(rename = "float32", alias = "fp32", alias = "torch.float32", alias = "F32")]
    Float32,
}

impl ComputeDtype {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bfloat16 => "bfloat16",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
        }
    }

    pub fn parse_canonical(raw: &str) -> Result<Self, ProvenanceError> {
        let lower = raw.trim().to_ascii_lowercase();
        let s = lower.strip_prefix("torch.").unwrap_or(&lower);
        if s == "bfloat16" || s == "bf16" {
            Ok(Self::Bfloat16)
        } else if s == "float16" || s == "fp16" || s == "half" {
            Ok(Self::Float16)
        } else if s == "float32" || s == "fp32" || s == "float" {
            Ok(Self::Float32)
        } else {
            Err(ProvenanceError::UnsupportedComputeDtype(raw.to_string()))
        }
    }
}

impl fmt::Display for ComputeDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityAxis {
    CanonicalModelFamily,
    CheckpointConfigSha256,
    TokenizerSha256,
    ComputeDtype,
}

impl CompatibilityAxis {
    pub const ALL: [Self; 4] = [
        Self::CanonicalModelFamily,
        Self::CheckpointConfigSha256,
        Self::TokenizerSha256,
        Self::ComputeDtype,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CanonicalModelFamily => "canonical_model_family",
            Self::CheckpointConfigSha256 => "checkpoint_config_sha256",
            Self::TokenizerSha256 => "tokenizer_sha256",
            Self::ComputeDtype => "compute_dtype",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    ActivationCapture,
    CompiledCartridge,
    EvaluationReceipt,
    RuntimeSession,
}

impl ArtifactKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActivationCapture => "activation_capture",
            Self::CompiledCartridge => "compiled_cartridge",
            Self::EvaluationReceipt => "evaluation_receipt",
            Self::RuntimeSession => "runtime_session",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProvenanceError {
    #[error("empty canonical_model_family in checkpoint compatibility key")]
    EmptyModelFamily,
    #[error("invalid model family or HuggingFace org/repo identifier {0:?}")]
    InvalidModelFamily(String),
    #[error("invalid SHA-256 hex digest for {field}: {value:?}")]
    InvalidSha256Hex { field: &'static str, value: String },
    #[error("unsupported compute_dtype {0:?}; expected bfloat16, float16, or float32")]
    UnsupportedComputeDtype(String),
    #[error("empty timestamp in provenance attestation ({field})")]
    EmptyTimestamp { field: &'static str },
    #[error("legacy_incomplete provenance must list at least one missing compatibility axis")]
    EmptyMissingAxes,
    #[error("cannot overwrite run-time attestation with post-hoc recomputed metadata")]
    CannotOverwriteRecordedAtRun,
    #[error("compatibility mismatch across {mismatches:?}")]
    IncompatibleCheckpoint { mismatches: Vec<AxisMismatch> },
    #[error("provenance attestation is legacy_incomplete (missing {missing_axes:?})")]
    IncompleteProvenance { missing_axes: Vec<String> },
    #[error("wire path must be absolute and lexically normalized (no `.` or `..`), got {0:?}")]
    NonCanonicalClientPath(String),
    #[error("invalid measured worker hello geometry: {0}")]
    InvalidMeasuredHelloGeometry(String),
}

/// Lexically normalized absolute filesystem path (`is_absolute()` with zero `.` or `..` segments),
/// resolved on the client against the client's working directory before crossing RPC or daemon wires.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "PathBuf", into = "PathBuf")]
pub struct CanonicalClientPath(PathBuf);

impl CanonicalClientPath {
    /// Validate an already-normalized absolute path (used when deserializing RPC wire payloads).
    pub fn try_new(raw: impl Into<PathBuf>) -> Result<Self, ProvenanceError> {
        let p = raw.into();
        if p.as_os_str().is_empty() || !p.is_absolute() {
            return Err(ProvenanceError::NonCanonicalClientPath(
                p.display().to_string(),
            ));
        }
        for comp in p.components() {
            if matches!(comp, Component::CurDir | Component::ParentDir) {
                return Err(ProvenanceError::NonCanonicalClientPath(
                    p.display().to_string(),
                ));
            }
        }
        Ok(Self(p))
    }

    /// Anchor a client-supplied path against an absolute `base_dir` (`cwd`) and collapse `.` / `..`
    /// segments lexically without requiring target existence on disk.
    pub fn from_client_path_with_base(
        raw: impl AsRef<Path>,
        base_dir: impl AsRef<Path>,
    ) -> Result<Self, ProvenanceError> {
        let raw_p = raw.as_ref();
        if raw_p.as_os_str().is_empty() {
            return Err(ProvenanceError::NonCanonicalClientPath(String::new()));
        }
        let base_p = base_dir.as_ref();
        if !raw_p.is_absolute() && !base_p.is_absolute() {
            return Err(ProvenanceError::NonCanonicalClientPath(
                base_p.display().to_string(),
            ));
        }
        let joined = if raw_p.is_absolute() {
            raw_p.to_path_buf()
        } else {
            base_p.join(raw_p)
        };
        let mut normalized = PathBuf::new();
        for comp in joined.components() {
            match comp {
                Component::Prefix(pref) => normalized.push(pref.as_os_str()),
                Component::RootDir => normalized.push(comp.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !normalized.pop() {
                        return Err(ProvenanceError::NonCanonicalClientPath(
                            joined.display().to_string(),
                        ));
                    }
                }
                Component::Normal(seg) => normalized.push(seg),
            }
        }
        Self::try_new(normalized)
    }

    #[inline]
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn into_path_buf(self) -> PathBuf {
        self.0
    }
}

impl AsRef<Path> for CanonicalClientPath {
    #[inline]
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl TryFrom<PathBuf> for CanonicalClientPath {
    type Error = ProvenanceError;
    fn try_from(raw: PathBuf) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<CanonicalClientPath> for PathBuf {
    #[inline]
    fn from(p: CanonicalClientPath) -> Self {
        p.0
    }
}

impl fmt::Display for CanonicalClientPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.display())
    }
}

/// Canonical parameter scale band across `Qwen3` (`0.6B..32B`) and `Qwen3.5` (`0.8B..27B`) checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QwenScaleBand {
    #[serde(rename = "0.6B", alias = "0.6b", alias = "06b")]
    B0_6,
    #[serde(rename = "0.8B", alias = "0.8b", alias = "08b")]
    B0_8,
    #[serde(rename = "1.7B", alias = "1.7b", alias = "17b")]
    B1_7,
    #[serde(rename = "2B", alias = "2b")]
    B2,
    #[serde(rename = "4B", alias = "4b")]
    B4,
    #[serde(rename = "8B", alias = "8b")]
    B8,
    #[serde(rename = "9B", alias = "9b")]
    B9,
    #[serde(rename = "14B", alias = "14b")]
    B14,
    #[serde(rename = "27B", alias = "27b")]
    B27,
    #[serde(rename = "32B", alias = "32b")]
    B32,
}

impl QwenScaleBand {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::B0_6 => "0.6B",
            Self::B0_8 => "0.8B",
            Self::B1_7 => "1.7B",
            Self::B2 => "2B",
            Self::B4 => "4B",
            Self::B8 => "8B",
            Self::B9 => "9B",
            Self::B14 => "14B",
            Self::B27 => "27B",
            Self::B32 => "32B",
        }
    }

    /// True iff `self` is a valid published `Qwen3` dense scale (`0.6B, 1.7B, 4B, 8B, 14B, 32B`).
    #[inline]
    #[must_use]
    pub const fn is_qwen3_scale(self) -> bool {
        matches!(
            self,
            Self::B0_6 | Self::B1_7 | Self::B4 | Self::B8 | Self::B14 | Self::B32
        )
    }

    /// True iff `self` is a valid `Qwen3.5` hybrid scale (`0.8B, 2B, 4B, 9B, 27B`).
    #[inline]
    #[must_use]
    pub const fn is_qwen3_5_scale(self) -> bool {
        matches!(
            self,
            Self::B0_8 | Self::B2 | Self::B4 | Self::B9 | Self::B27
        )
    }

    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0.6b" | "06b" => Some(Self::B0_6),
            "0.8b" | "08b" => Some(Self::B0_8),
            "1.7b" | "17b" => Some(Self::B1_7),
            "2b" => Some(Self::B2),
            "4b" => Some(Self::B4),
            "8b" => Some(Self::B8),
            "9b" => Some(Self::B9),
            "14b" => Some(Self::B14),
            "27b" => Some(Self::B27),
            "32b" => Some(Self::B32),
            _ => None,
        }
    }
}

/// Base pretrained vs. instruction-tuned Qwen checkpoint variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenTuningVariant {
    Base,
    Instruct,
}

/// Validated two-segment `"org/repo"` HuggingFace repository identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct CanonicalRepoId(String);

impl CanonicalRepoId {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, ProvenanceError> {
        let trimmed = raw.as_ref().trim();
        let parts: Vec<&str> = trimmed.split('/').collect();
        let valid = parts.len() == 2
            && parts.iter().all(|p| {
                !p.is_empty()
                    && *p != "."
                    && *p != ".."
                    && p.chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            });
        if !valid {
            return Err(ProvenanceError::InvalidModelFamily(
                raw.as_ref().to_string(),
            ));
        }
        Ok(Self(trimmed.to_string()))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for CanonicalRepoId {
    type Error = ProvenanceError;
    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<CanonicalRepoId> for String {
    fn from(id: CanonicalRepoId) -> Self {
        id.0
    }
}

impl fmt::Display for CanonicalRepoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Closed-domain model architecture & family identity (`0` `Option<String>` model-family mush!).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ModelFamily {
    Qwen3 {
        scale: QwenScaleBand,
        variant: QwenTuningVariant,
    },
    Qwen3_5 {
        scale: QwenScaleBand,
        variant: QwenTuningVariant,
    },
    Inkling2Mini,
    CustomRepo(CanonicalRepoId),
}

impl ModelFamily {
    pub const INKLING_2_MINI_ID: &'static str = "thinkingmachines/Inkling-2-Mini";

    #[must_use]
    pub const fn is_inkling(&self) -> bool {
        matches!(self, Self::Inkling2Mini)
    }

    #[must_use]
    pub const fn is_qwen3(&self) -> bool {
        matches!(self, Self::Qwen3 { .. })
    }

    #[must_use]
    pub const fn is_qwen3_5(&self) -> bool {
        matches!(self, Self::Qwen3_5 { .. })
    }

    #[must_use]
    pub fn canonical_id(&self) -> String {
        match self {
            Self::Inkling2Mini => Self::INKLING_2_MINI_ID.to_string(),
            Self::Qwen3 { scale, variant } => match variant {
                QwenTuningVariant::Base => format!("Qwen/Qwen3-{}-Base", scale.as_str()),
                QwenTuningVariant::Instruct => format!("Qwen/Qwen3-{}", scale.as_str()),
            },
            Self::Qwen3_5 { scale, variant } => match variant {
                QwenTuningVariant::Base => format!("Qwen/Qwen3.5-{}-Base", scale.as_str()),
                QwenTuningVariant::Instruct => format!("Qwen/Qwen3.5-{}", scale.as_str()),
            },
            Self::CustomRepo(repo) => repo.as_str().to_string(),
        }
    }

    #[must_use]
    pub const fn default_sql_cartridge_filename(&self) -> Option<&'static str> {
        match self {
            Self::Qwen3_5 {
                scale: QwenScaleBand::B0_8,
                variant: QwenTuningVariant::Base,
            } => Some("portia_v3_unified_cartridge_08b_base.json"),
            Self::Qwen3_5 {
                scale: QwenScaleBand::B2,
                variant: QwenTuningVariant::Base,
            } => Some("portia_v3_unified_cartridge_2b_base.json"),
            Self::Qwen3_5 {
                scale: QwenScaleBand::B4,
                variant: QwenTuningVariant::Base,
            } => Some("portia_v3_unified_cartridge_4b_base.json"),
            Self::Qwen3 { .. } | Self::Qwen3_5 { .. } | Self::Inkling2Mini | Self::CustomRepo(_) => {
                None
            }
        }
    }

    /// Parse shorthand CLI aliases (`"0.8b-base"`, `"2b-base"`, `"4b-base"` -> `Qwen3_5`;
    /// `"qwen3-0.6b"`, `"qwen3-4b-base"` -> `Qwen3`; `"inkling"` -> `Inkling2Mini`),
    /// HuggingFace cache paths, or `"org/repo"` IDs.
    ///
    /// Explicit cross-family scale mismatches (such as `"Qwen/Qwen3-0.8B"` or `"Qwen/Qwen3.5-0.6B"`)
    /// fail closed with [`ProvenanceError::InvalidModelFamily`] rather than falling through to `CustomRepo`.
    pub fn parse_flexible(raw: &str) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        let lower = trimmed.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "inkling"
                | "inkling2"
                | "inkling-2-mini"
                | "inkling2-mini"
                | "inkling_2_mini"
                | "inkling2_mini"
                | "thinkingmachines/inkling-2-mini"
                | "thinkingmachines/inkling2-mini"
                | "thinkingmachines/inkling_2_mini"
                | "thinkingmachines/inkling2_mini"
        ) || lower.contains("models--thinkingmachines--inkling-2-mini")
        {
            return Ok(Self::Inkling2Mini);
        }

        if let Some(idx) = lower.find("models--qwen--qwen3.5-") {
            let tail = &lower[idx + "models--qwen--qwen3.5-".len()..];
            let seg = tail.split('/').next().unwrap_or(tail);
            return Self::parse_qwen3_5_tail_strict(seg, trimmed);
        }
        if let Some(idx) = lower.find("models--qwen--qwen3-") {
            let tail = &lower[idx + "models--qwen--qwen3-".len()..];
            let seg = tail.split('/').next().unwrap_or(tail);
            return Self::parse_qwen3_tail_strict(seg, trimmed);
        }

        if let Some(rest) = lower
            .strip_prefix("qwen/qwen3.5-")
            .or_else(|| lower.strip_prefix("qwen3.5-"))
        {
            return Self::parse_qwen3_5_tail_strict(rest, trimmed);
        }

        if let Some(rest) = lower
            .strip_prefix("qwen/qwen3-")
            .or_else(|| lower.strip_prefix("qwen3-"))
        {
            return Self::parse_qwen3_tail_strict(rest, trimmed);
        }

        if let Some(rest) = lower.strip_prefix("qwen-") {
            return Self::parse_qwen3_5_tail_strict(rest, trimmed);
        }

        if let Some((scale, variant)) = Self::split_qwen_tail(&lower) {
            if scale.is_qwen3_5_scale() {
                return Ok(Self::Qwen3_5 { scale, variant });
            }
            return Err(ProvenanceError::InvalidModelFamily(trimmed.to_string()));
        }

        CanonicalRepoId::try_new(trimmed).map(Self::CustomRepo)
    }

    fn split_qwen_tail(tail_lower: &str) -> Option<(QwenScaleBand, QwenTuningVariant)> {
        let (size_part, variant) = tail_lower
            .strip_suffix("-base")
            .or_else(|| tail_lower.strip_suffix("_base"))
            .map_or((tail_lower, QwenTuningVariant::Instruct), |s| {
                (s, QwenTuningVariant::Base)
            });
        QwenScaleBand::parse_flexible(size_part).map(|scale| (scale, variant))
    }

    fn parse_qwen3_tail_strict(tail_lower: &str, original: &str) -> Result<Self, ProvenanceError> {
        let Some((scale, variant)) = Self::split_qwen_tail(tail_lower) else {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        };
        if !scale.is_qwen3_scale() {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        }
        Ok(Self::Qwen3 { scale, variant })
    }

    fn parse_qwen3_5_tail_strict(tail_lower: &str, original: &str) -> Result<Self, ProvenanceError> {
        let Some((scale, variant)) = Self::split_qwen_tail(tail_lower) else {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        };
        if !scale.is_qwen3_5_scale() {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        }
        Ok(Self::Qwen3_5 { scale, variant })
    }
}

impl std::str::FromStr for ModelFamily {
    type Err = ProvenanceError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_flexible(s)
    }
}

impl TryFrom<String> for ModelFamily {
    type Error = ProvenanceError;
    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::parse_flexible(&raw)
    }
}

impl From<ModelFamily> for String {
    fn from(fam: ModelFamily) -> Self {
        fam.canonical_id()
    }
}

impl fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_id())
    }
}

/// Checkpoint source location separated from [`ModelFamily`] architecture identity so pinned
/// HuggingFace cache snapshots (`/home/.../models--Qwen--.../snapshots/<rev>`) and local widened
/// directories are never collapsed to `"Qwen/Qwen3.5-2B-Base"` before worker launch or pooling.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum ModelSourceSpec {
    CatalogFamily(ModelFamily),
    HfRepo(CanonicalRepoId),
    LocalCheckpointDir {
        path: CanonicalClientPath,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inferred_family: Option<ModelFamily>,
    },
}

impl ModelSourceSpec {
    /// True when `raw` syntactically denotes a filesystem path rather than a shorthand alias or `"org/repo"`.
    #[must_use]
    pub fn looks_like_filesystem_path(raw: &str) -> bool {
        let t = raw.trim();
        t.starts_with('/')
            || t.starts_with("./")
            || t.starts_with("../")
            || t.starts_with("~/")
            || t.contains('\\')
            || t.contains("models--")
            || t.split('/').count() > 2
    }

    /// Parse a client `--model` specification against `base_dir` (`cwd`), treating `raw` as a
    /// [`Self::LocalCheckpointDir`] whenever `path_exists_on_client` holds or `raw` is path-shaped.
    pub fn parse_with_base_dir(
        raw: &str,
        base_dir: &Path,
        path_exists_on_client: bool,
    ) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        if path_exists_on_client || Self::looks_like_filesystem_path(trimmed) {
            let path = CanonicalClientPath::from_client_path_with_base(Path::new(trimmed), base_dir)?;
            let inferred_family = ModelFamily::parse_flexible(trimmed)
                .ok()
                .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)));
            return Ok(Self::LocalCheckpointDir {
                path,
                inferred_family,
            });
        }
        match ModelFamily::parse_flexible(trimmed)? {
            ModelFamily::CustomRepo(repo) => Ok(Self::HfRepo(repo)),
            fam => Ok(Self::CatalogFamily(fam)),
        }
    }

    /// Parse an RPC/wire model specification that must already have any local path canonicalized.
    pub fn parse_wire_strict(raw: &str) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        if Self::looks_like_filesystem_path(trimmed) {
            let path = CanonicalClientPath::try_new(PathBuf::from(trimmed))?;
            let inferred_family = ModelFamily::parse_flexible(trimmed)
                .ok()
                .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)));
            return Ok(Self::LocalCheckpointDir {
                path,
                inferred_family,
            });
        }
        match ModelFamily::parse_flexible(trimmed)? {
            ModelFamily::CustomRepo(repo) => Ok(Self::HfRepo(repo)),
            fam => Ok(Self::CatalogFamily(fam)),
        }
    }

    /// Exact `--model-path` / worker pool string preserving local snapshot directories verbatim.
    #[must_use]
    pub fn worker_model_id(&self) -> String {
        match self {
            Self::CatalogFamily(fam) => fam.canonical_id(),
            Self::HfRepo(repo) => repo.as_str().to_string(),
            Self::LocalCheckpointDir { path, .. } => path.as_path().to_string_lossy().into_owned(),
        }
    }

    #[must_use]
    pub fn family(&self) -> Option<&ModelFamily> {
        match self {
            Self::CatalogFamily(fam) => Some(fam),
            Self::HfRepo(_) => None,
            Self::LocalCheckpointDir {
                inferred_family, ..
            } => inferred_family.as_ref(),
        }
    }

    #[must_use]
    pub const fn local_checkpoint_dir(&self) -> Option<&CanonicalClientPath> {
        match self {
            Self::LocalCheckpointDir { path, .. } => Some(path),
            Self::CatalogFamily(_) | Self::HfRepo(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisMismatch {
    pub axis: CompatibilityAxis,
    pub expected: String,
    pub actual: String,
}

#[must_use]
pub fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn validate_sha256(field: &'static str, raw: &str) -> Result<String, ProvenanceError> {
    let norm = raw.trim().to_ascii_lowercase();
    if is_valid_sha256_hex(&norm) {
        Ok(norm)
    } else {
        Err(ProvenanceError::InvalidSha256Hex {
            field,
            value: raw.into(),
        })
    }
}

#[derive(Deserialize)]
struct RawCheckpointCompatibilityKey {
    canonical_model_family: String,
    checkpoint_config_sha256: String,
    tokenizer_sha256: String,
    compute_dtype: ComputeDtype,
    #[serde(default)]
    git_tree_digest: Option<String>,
}

impl TryFrom<RawCheckpointCompatibilityKey> for CheckpointCompatibilityKey {
    type Error = ProvenanceError;
    fn try_from(r: RawCheckpointCompatibilityKey) -> Result<Self, Self::Error> {
        Self::new(
            r.canonical_model_family,
            &r.checkpoint_config_sha256,
            &r.tokenizer_sha256,
            r.compute_dtype,
            r.git_tree_digest,
        )
    }
}

/// Authoritative compatibility key shared across captures, cartridges, and runtime model loads.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "RawCheckpointCompatibilityKey")]
pub struct CheckpointCompatibilityKey {
    canonical_model_family: String,
    checkpoint_config_sha256: String,
    tokenizer_sha256: String,
    compute_dtype: ComputeDtype,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    git_tree_digest: Option<String>,
}

impl CheckpointCompatibilityKey {
    #[must_use]
    pub fn canonical_model_family(&self) -> &str {
        &self.canonical_model_family
    }
    #[must_use]
    pub fn checkpoint_config_sha256(&self) -> &str {
        &self.checkpoint_config_sha256
    }
    #[must_use]
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }
    #[must_use]
    pub const fn compute_dtype(&self) -> ComputeDtype {
        self.compute_dtype
    }
    #[must_use]
    pub fn git_tree_digest(&self) -> Option<&str> {
        self.git_tree_digest.as_deref()
    }
    pub fn new(
        canonical_model_family: impl Into<String>,
        checkpoint_config_sha256: &str,
        tokenizer_sha256: &str,
        compute_dtype: ComputeDtype,
        git_tree_digest: Option<String>,
    ) -> Result<Self, ProvenanceError> {
        let family = canonical_model_family.into().trim().to_string();
        if family.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        Ok(Self {
            canonical_model_family: family,
            checkpoint_config_sha256: validate_sha256(
                "checkpoint_config_sha256",
                checkpoint_config_sha256,
            )?,
            tokenizer_sha256: validate_sha256("tokenizer_sha256", tokenizer_sha256)?,
            compute_dtype,
            git_tree_digest: git_tree_digest
                .map(|r| validate_sha256("git_tree_digest", &r))
                .transpose()?,
        })
    }

    pub fn validate(&self) -> Result<(), ProvenanceError> {
        Self::new(
            &self.canonical_model_family,
            &self.checkpoint_config_sha256,
            &self.tokenizer_sha256,
            self.compute_dtype,
            self.git_tree_digest.clone(),
        )
        .map(|_| ())
    }

    pub fn verify_compatible_with(&self, actual: &Self) -> Result<(), ProvenanceError> {
        self.validate()?;
        actual.validate()?;
        let mut mismatches: Vec<AxisMismatch> = [
            (
                CompatibilityAxis::CanonicalModelFamily,
                &self.canonical_model_family,
                &actual.canonical_model_family,
            ),
            (
                CompatibilityAxis::CheckpointConfigSha256,
                &self.checkpoint_config_sha256,
                &actual.checkpoint_config_sha256,
            ),
            (
                CompatibilityAxis::TokenizerSha256,
                &self.tokenizer_sha256,
                &actual.tokenizer_sha256,
            ),
        ]
        .into_iter()
        .filter(|(_, exp, act)| exp != act)
        .map(|(axis, exp, act)| AxisMismatch {
            axis,
            expected: exp.clone(),
            actual: act.clone(),
        })
        .collect();
        if self.compute_dtype != actual.compute_dtype {
            mismatches.push(AxisMismatch {
                axis: CompatibilityAxis::ComputeDtype,
                expected: self.compute_dtype.as_str().into(),
                actual: actual.compute_dtype.as_str().into(),
            });
        }
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(ProvenanceError::IncompatibleCheckpoint { mismatches })
        }
    }
}

/// Sealed provenance origin sum type (`Lead 8`): never conflates original run vs post-hoc metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "attestation_kind", rename_all = "snake_case")]
pub enum ProvenanceAttestation {
    RecordedAtRun {
        recorded_at_utc: String,
        compatibility: CheckpointCompatibilityKey,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        runtime_bindings: BTreeMap<String, String>,
    },
    RecomputedPostHoc {
        recomputed_at_utc: String,
        original_limitations: Vec<String>,
        compatibility: CheckpointCompatibilityKey,
    },
    LegacyIncomplete {
        present_fields: BTreeMap<String, String>,
        missing_compatibility_axes: Vec<String>,
    },
}

impl ProvenanceAttestation {
    pub fn validate(&self) -> Result<(), ProvenanceError> {
        match self {
            Self::RecordedAtRun {
                recorded_at_utc,
                compatibility,
                runtime_bindings: _,
            } => {
                if recorded_at_utc.trim().is_empty() {
                    return Err(ProvenanceError::EmptyTimestamp {
                        field: "recorded_at_utc",
                    });
                }
                compatibility.validate()
            }
            Self::RecomputedPostHoc {
                recomputed_at_utc,
                original_limitations: _,
                compatibility,
            } => {
                if recomputed_at_utc.trim().is_empty() {
                    return Err(ProvenanceError::EmptyTimestamp {
                        field: "recomputed_at_utc",
                    });
                }
                compatibility.validate()
            }
            Self::LegacyIncomplete {
                present_fields: _,
                missing_compatibility_axes,
            } => {
                if missing_compatibility_axes.is_empty() {
                    Err(ProvenanceError::EmptyMissingAxes)
                } else {
                    Ok(())
                }
            }
        }
    }

    pub fn require_compatibility(&self) -> Result<&CheckpointCompatibilityKey, ProvenanceError> {
        match self {
            Self::RecordedAtRun { compatibility, .. }
            | Self::RecomputedPostHoc { compatibility, .. } => Ok(compatibility),
            Self::LegacyIncomplete {
                missing_compatibility_axes,
                ..
            } => Err(ProvenanceError::IncompleteProvenance {
                missing_axes: missing_compatibility_axes.clone(),
            }),
        }
    }
}

#[derive(Deserialize)]
struct RawArtifactProvenanceRecord {
    artifact_kind: ArtifactKind,
    #[serde(default)]
    artifact_sha256: Option<String>,
    attestation: ProvenanceAttestation,
}

impl TryFrom<RawArtifactProvenanceRecord> for ArtifactProvenanceRecord {
    type Error = ProvenanceError;
    fn try_from(raw: RawArtifactProvenanceRecord) -> Result<Self, Self::Error> {
        Self::new(
            raw.artifact_kind,
            raw.artifact_sha256.as_deref(),
            raw.attestation,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawArtifactProvenanceRecord")]
pub struct ArtifactProvenanceRecord {
    artifact_kind: ArtifactKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    artifact_sha256: Option<String>,
    attestation: ProvenanceAttestation,
}

impl ArtifactProvenanceRecord {
    #[must_use]
    pub const fn artifact_kind(&self) -> ArtifactKind {
        self.artifact_kind
    }
    #[must_use]
    pub fn artifact_sha256(&self) -> Option<&str> {
        self.artifact_sha256.as_deref()
    }
    #[must_use]
    pub const fn attestation(&self) -> &ProvenanceAttestation {
        &self.attestation
    }
    pub fn new(
        artifact_kind: ArtifactKind,
        artifact_sha256: Option<&str>,
        attestation: ProvenanceAttestation,
    ) -> Result<Self, ProvenanceError> {
        attestation.validate()?;
        Ok(Self {
            artifact_kind,
            artifact_sha256: artifact_sha256
                .map(|r| validate_sha256("artifact_sha256", r))
                .transpose()?,
            attestation,
        })
    }

    pub fn attach_post_hoc_compatibility(
        &self,
        recomputed_at_utc: impl Into<String>,
        compatibility: CheckpointCompatibilityKey,
        extra_notes: &[String],
    ) -> Result<Self, ProvenanceError> {
        let mut original_limitations = match &self.attestation {
            ProvenanceAttestation::RecordedAtRun { .. } => {
                return Err(ProvenanceError::CannotOverwriteRecordedAtRun)
            }
            ProvenanceAttestation::RecomputedPostHoc {
                original_limitations,
                ..
            } => original_limitations.clone(),
            ProvenanceAttestation::LegacyIncomplete {
                missing_compatibility_axes,
                ..
            } => missing_compatibility_axes
                .iter()
                .map(|a| format!("missing_at_original_run:{a}"))
                .collect(),
        };
        original_limitations.extend(extra_notes.iter().cloned());
        Self::new(
            self.artifact_kind,
            self.artifact_sha256.as_deref(),
            ProvenanceAttestation::RecomputedPostHoc {
                recomputed_at_utc: recomputed_at_utc.into(),
                original_limitations,
                compatibility,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(dtype: ComputeDtype, tok: char, cfg: char) -> CheckpointCompatibilityKey {
        CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B",
            &cfg.to_string().repeat(64),
            &tok.to_string().repeat(64),
            dtype,
            Some("c".repeat(64)),
        )
        .unwrap()
    }

    #[test]
    fn compatibility_matching_and_axis_mismatch_rejection() {
        let base = key(ComputeDtype::Bfloat16, 'b', 'a');
        assert_eq!(
            base.verify_compatible_with(&CheckpointCompatibilityKey {
                git_tree_digest: None,
                ..base.clone()
            }),
            Ok(())
        );
        assert_eq!(
            ComputeDtype::parse_canonical("torch.bfloat16"),
            Ok(ComputeDtype::Bfloat16)
        );
        assert!(base
            .verify_compatible_with(&key(ComputeDtype::Float16, 'b', 'a'))
            .is_err());
        assert!(base
            .verify_compatible_with(&key(ComputeDtype::Bfloat16, 'd', 'a'))
            .is_err());
        assert!(base
            .verify_compatible_with(&key(ComputeDtype::Bfloat16, 'b', '9'))
            .is_err());
    }

    #[test]
    fn provenance_sum_types_preserve_origin_and_round_trip() {
        let k = key(ComputeDtype::Bfloat16, 'b', 'a');
        let run = ArtifactProvenanceRecord::new(
            ArtifactKind::CompiledCartridge,
            Some(&"e".repeat(64)),
            ProvenanceAttestation::RecordedAtRun {
                recorded_at_utc: "2026-11-14T00:00:00Z".into(),
                compatibility: k.clone(),
                runtime_bindings: BTreeMap::from([("capture_sha256".into(), "f".repeat(64))]),
            },
        )
        .unwrap();
        assert_eq!(
            run.attach_post_hoc_compatibility("2026-11-14T01:00:00Z", k.clone(), &[]),
            Err(ProvenanceError::CannotOverwriteRecordedAtRun)
        );
        let legacy = ArtifactProvenanceRecord::new(
            ArtifactKind::EvaluationReceipt,
            None,
            ProvenanceAttestation::LegacyIncomplete {
                present_fields: BTreeMap::from([("model_id".into(), "Qwen/Qwen3.5-0.8B".into())]),
                missing_compatibility_axes: vec![
                    "tokenizer_sha256".into(),
                    "compute_dtype".into(),
                ],
            },
        )
        .unwrap();
        assert!(matches!(
            legacy.attestation.require_compatibility(),
            Err(ProvenanceError::IncompleteProvenance { .. })
        ));
        let post = legacy
            .attach_post_hoc_compatibility("2026-11-14T02:00:00Z", k, &["hub_snapshot".into()])
            .unwrap();
        for rec in [&run, &legacy, &post] {
            assert_eq!(
                &serde_json::from_str::<ArtifactProvenanceRecord>(
                    &serde_json::to_string(rec).unwrap()
                )
                .unwrap(),
                rec
            );
        }
    }

    #[test]
    fn canonical_client_path_and_model_source_preserve_snapshot_identity() {
        assert!(CanonicalClientPath::try_new("examples/bgp.sqlite").is_err());
        assert!(CanonicalClientPath::try_new("/work/repo/../secret.sqlite").is_err());
        let anchored = CanonicalClientPath::from_client_path_with_base(
            "examples/../examples/bgp.sqlite",
            "/work/checkout_a",
        )
        .unwrap();
        assert_eq!(
            anchored.as_path(),
            Path::new("/work/checkout_a/examples/bgp.sqlite")
        );

        let snap_path = "/home/op/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/0123456789abcdef0123456789abcdef01234567";
        let src = ModelSourceSpec::parse_wire_strict(snap_path).unwrap();
        assert_eq!(src.worker_model_id(), snap_path);
        assert_eq!(
            src.family(),
            Some(&ModelFamily::Qwen3_5 {
                scale: QwenScaleBand::B2,
                variant: QwenTuningVariant::Base,
            })
        );

        let local_two_seg = ModelSourceSpec::parse_with_base_dir(
            "local_org/local_snap",
            Path::new("/work/client"),
            true,
        )
        .unwrap();
        assert_eq!(
            local_two_seg.worker_model_id(),
            "/work/client/local_org/local_snap"
        );
        assert!(local_two_seg.local_checkpoint_dir().is_some());
    }

    #[test]
    fn qwen3_and_qwen3_5_aliases_resolve_cleanly_and_reject_cross_family_scales() {
        // Unprefixed SQL shorthands stay mapped to Qwen3_5:
        for (raw, scale, variant) in [
            ("0.8b-base", QwenScaleBand::B0_8, QwenTuningVariant::Base),
            ("2b-base", QwenScaleBand::B2, QwenTuningVariant::Base),
            ("4b-base", QwenScaleBand::B4, QwenTuningVariant::Base),
            ("9b-base", QwenScaleBand::B9, QwenTuningVariant::Base),
            ("qwen-4b-base", QwenScaleBand::B4, QwenTuningVariant::Base),
        ] {
            assert_eq!(
                ModelFamily::parse_flexible(raw).unwrap(),
                ModelFamily::Qwen3_5 { scale, variant }
            );
        }

        // Explicit Qwen3 identifiers across all 6 scales:
        for (raw, expected_id, scale, variant) in [
            (
                "qwen3-0.6b-base",
                "Qwen/Qwen3-0.6B-Base",
                QwenScaleBand::B0_6,
                QwenTuningVariant::Base,
            ),
            (
                "Qwen/Qwen3-0.6B",
                "Qwen/Qwen3-0.6B",
                QwenScaleBand::B0_6,
                QwenTuningVariant::Instruct,
            ),
            (
                "qwen3-1.7b-base",
                "Qwen/Qwen3-1.7B-Base",
                QwenScaleBand::B1_7,
                QwenTuningVariant::Base,
            ),
            (
                "qwen3-4b-base",
                "Qwen/Qwen3-4B-Base",
                QwenScaleBand::B4,
                QwenTuningVariant::Base,
            ),
            (
                "Qwen/Qwen3-8B-Base",
                "Qwen/Qwen3-8B-Base",
                QwenScaleBand::B8,
                QwenTuningVariant::Base,
            ),
            (
                "Qwen/Qwen3-14B",
                "Qwen/Qwen3-14B",
                QwenScaleBand::B14,
                QwenTuningVariant::Instruct,
            ),
            (
                "models--Qwen--Qwen3-32B/snapshots/abcdef",
                "Qwen/Qwen3-32B",
                QwenScaleBand::B32,
                QwenTuningVariant::Instruct,
            ),
        ] {
            let fam = ModelFamily::parse_flexible(raw).unwrap();
            assert_eq!(fam, ModelFamily::Qwen3 { scale, variant });
            assert_eq!(fam.canonical_id(), expected_id);
        }

        // Cross-family invalid scale pairs fail closed instead of becoming CustomRepo:
        for bad in [
            "Qwen/Qwen3-0.8B",
            "qwen3-2b-base",
            "Qwen/Qwen3-9B",
            "Qwen/Qwen3.5-0.6B",
            "qwen3.5-1.7b",
            "Qwen/Qwen3.5-8B",
            "qwen-0.6b",
            "0.6b-base",
        ] {
            assert!(
                ModelFamily::parse_flexible(bad).is_err(),
                "expected {bad:?} to fail closed"
            );
        }
    }
}
