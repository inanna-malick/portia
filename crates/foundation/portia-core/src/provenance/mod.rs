//! Authoritative checkpoint compatibility & artifact provenance contract (`Boundary D`).
//! Seals [`CheckpointCompatibilityKey`] + [`ProvenanceAttestation`] (`|Type| == |ValidStates|`, `0` `_ =>`).

mod model_source;
pub use model_source::{
    CanonicalRepoId, ModelFamily, ModelSourceSpec, QwenScaleBand, QwenTuningVariant, SqlCartridgeLookup,
};
mod attestation;
pub use attestation::{
    is_valid_sha256_hex, ArtifactProvenanceRecord, AxisMismatch, CheckpointCompatibilityKey,
    ProvenanceAttestation,
};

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
    #[serde(
        rename = "bfloat16",
        alias = "bf16",
        alias = "torch.bfloat16",
        alias = "BF16"
    )]
    Bfloat16,
    #[serde(
        rename = "float16",
        alias = "fp16",
        alias = "torch.float16",
        alias = "F16"
    )]
    Float16,
    #[serde(
        rename = "float32",
        alias = "fp32",
        alias = "torch.float32",
        alias = "F32"
    )]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_base_tuning_is_independent_of_the_wire_and_shipped_cartridges() {
        for (id, base) in [
            ("Qwen/Qwen3-4B", false),
            ("Qwen/Qwen3-4B-Base", true),
            ("Qwen/Qwen3.5-4B", false),
            ("Qwen/Qwen3.5-4B-Base", true),
            ("thinkingmachines/Inkling-2-Mini", false),
            ("test/model", false),
        ] {
            let family = ModelFamily::parse_flexible(id).unwrap();
            assert_eq!(family.is_qwen_base(), base, "{id}");
            assert_eq!(
                family.default_qwen_wire_style(),
                crate::QwenTurnWireStyle::PostThinkDirect
            );
        }
        for scale in ["0.8B", "2B", "4B"] {
            let family = ModelFamily::parse_flexible(&format!("Qwen/Qwen3.5-{scale}-Base")).unwrap();
            assert_eq!(
                family.default_sql_cartridge_filename(SqlCartridgeLookup::ShippedOnly),
                None
            );
            assert!(family
                .default_sql_cartridge_filename(SqlCartridgeLookup::IncludeUserInstalled)
                .is_some());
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
