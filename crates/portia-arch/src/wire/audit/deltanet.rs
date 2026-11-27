use serde::{Deserialize, Serialize};

/// Realized post-`bf16` physical telemetry for a lowered `Organ::DeltaNetControl` leaf.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DeltaNetControlAuditKind {
    DecayScrub {
        min_flush_head_da: f64,
        max_lock_head_da: f64,
        max_beta_crosstalk: f64,
    },
    WriteShield {
        max_shield_head_db: f64,
        max_alpha_crosstalk: f64,
        max_unshielded_beta_crosstalk: f64,
    },
}

/// Receipt audit emitted per lowered `Organ::DeltaNetControl` leaf (evaluated on post-`bf16` weights).
///
/// The verdict is computed directly via [`Self::passed`] (`Self::check_passed`); JSON serialization
/// emits `"passed": self.passed()` and deserialization rejects any explicit `"passed"` boolean that
/// contradicts [`Self::check_passed`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetControlAudit {
    pub leaf_label: String,
    pub upstream_mlp_layer: usize,
    pub target_deltanet_layer: usize,
    pub wu_leakage_norm: f64,
    pub detail: DeltaNetControlAuditKind,
}

impl DeltaNetControlAudit {
    /// Verify that the raw post-`bf16` `DeltaNet` gate shifts and crosstalk bounds hold.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        if !self.wu_leakage_norm.is_finite() || self.wu_leakage_norm >= 0.05 {
            return false;
        }
        match &self.detail {
            DeltaNetControlAuditKind::DecayScrub {
                min_flush_head_da,
                max_lock_head_da,
                max_beta_crosstalk,
            } => {
                min_flush_head_da.is_finite()
                    && *min_flush_head_da > 0.0
                    && max_lock_head_da.is_finite()
                    && *max_lock_head_da <= 0.0
                    && max_beta_crosstalk.is_finite()
                    && *max_beta_crosstalk < 0.25
            }
            DeltaNetControlAuditKind::WriteShield {
                max_shield_head_db,
                max_alpha_crosstalk,
                max_unshielded_beta_crosstalk,
            } => {
                max_shield_head_db.is_finite()
                    && *max_shield_head_db < 0.0
                    && max_alpha_crosstalk.is_finite()
                    && *max_alpha_crosstalk < 0.25
                    && max_unshielded_beta_crosstalk.is_finite()
                    && *max_unshielded_beta_crosstalk < 0.25
            }
        }
    }

    /// Authoritative pass verdict derived directly from [`Self::check_passed`].
    #[inline]
    #[must_use]
    pub fn passed(&self) -> bool {
        self.check_passed()
    }
}

#[derive(Serialize, Deserialize)]
struct DeltaNetControlAuditWire {
    leaf_label: String,
    upstream_mlp_layer: usize,
    target_deltanet_layer: usize,
    wu_leakage_norm: f64,
    detail: DeltaNetControlAuditKind,
    #[serde(default)]
    passed: Option<bool>,
}

impl Serialize for DeltaNetControlAudit {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        DeltaNetControlAuditWire {
            leaf_label: self.leaf_label.clone(),
            upstream_mlp_layer: self.upstream_mlp_layer,
            target_deltanet_layer: self.target_deltanet_layer,
            wu_leakage_norm: self.wu_leakage_norm,
            detail: self.detail.clone(),
            passed: Some(self.passed()),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DeltaNetControlAudit {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = DeltaNetControlAuditWire::deserialize(deserializer)?;
        let audit = Self {
            leaf_label: wire.leaf_label,
            upstream_mlp_layer: wire.upstream_mlp_layer,
            target_deltanet_layer: wire.target_deltanet_layer,
            wu_leakage_norm: wire.wu_leakage_norm,
            detail: wire.detail,
        };
        let actual = audit.check_passed();
        if let Some(claimed) = wire.passed {
            if claimed != actual {
                return Err(serde::de::Error::custom(format!(
                    "DeltaNetControlAudit({:?}) JSON claims passed={claimed}, but check_passed() is {actual}",
                    audit.leaf_label
                )));
            }
        }
        Ok(audit)
    }
}
