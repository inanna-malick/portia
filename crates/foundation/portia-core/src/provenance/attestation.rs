use super::*;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisMismatch {
    pub axis: CompatibilityAxis,
    pub expected: String,
    pub actual: String,
}

#[must_use]
pub fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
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
                missing_compatibility_axes: vec!["tokenizer_sha256".into(), "compute_dtype".into()],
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
