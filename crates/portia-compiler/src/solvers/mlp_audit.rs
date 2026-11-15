//! Validated receipt audit for `Organ::ReflexGateClamp` (`solvers::mlp_audit`).
//!
//! Computes [`ReflexClampAudit::passed`] directly via [`ReflexClampAudit::check_passed`] and
//! rejects any explicit `"passed"` JSON field that disagrees with [`ReflexClampAudit::check_passed`].

use serde::{Deserialize, Serialize};

/// Receipt audit for `Organ::ReflexGateClamp` (evaluated on post-`bf16` 2-slot weights).
#[derive(Debug, Clone, PartialEq)]
pub struct ReflexClampAudit {
    pub leaf_label: String,
    pub upstream_mlp_layer: usize,
    pub target_mlp_layer: usize,
    pub clamped_neuron_indices: Vec<usize>,
    pub mean_gate_delta_on_clamped: f64,
    pub direct_reflex_dir_leak: f64,
    pub wu_leakage_norm: f64,
    pub mean_downstream_reflex_suppression: f64,
}

impl ReflexClampAudit {
    /// Verify downstream `SwiGLU` reflex suppression and `W_{U,top}` nullspace leakage bounds.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        !self.clamped_neuron_indices.is_empty()
            && self.mean_gate_delta_on_clamped.is_finite()
            && self.direct_reflex_dir_leak.is_finite()
            && self.wu_leakage_norm.is_finite()
            && self.wu_leakage_norm < 0.05
            && self.mean_downstream_reflex_suppression.is_finite()
            && self.mean_downstream_reflex_suppression > 0.0
    }

    /// Authoritative pass verdict derived directly from [`Self::check_passed`].
    #[inline]
    #[must_use]
    pub fn passed(&self) -> bool {
        self.check_passed()
    }
}

#[derive(Serialize, Deserialize)]
struct ReflexClampAuditWire {
    leaf_label: String,
    upstream_mlp_layer: usize,
    target_mlp_layer: usize,
    clamped_neuron_indices: Vec<usize>,
    mean_gate_delta_on_clamped: f64,
    direct_reflex_dir_leak: f64,
    wu_leakage_norm: f64,
    mean_downstream_reflex_suppression: f64,
    #[serde(default)]
    passed: Option<bool>,
}

impl Serialize for ReflexClampAudit {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ReflexClampAuditWire {
            leaf_label: self.leaf_label.clone(),
            upstream_mlp_layer: self.upstream_mlp_layer,
            target_mlp_layer: self.target_mlp_layer,
            clamped_neuron_indices: self.clamped_neuron_indices.clone(),
            mean_gate_delta_on_clamped: self.mean_gate_delta_on_clamped,
            direct_reflex_dir_leak: self.direct_reflex_dir_leak,
            wu_leakage_norm: self.wu_leakage_norm,
            mean_downstream_reflex_suppression: self.mean_downstream_reflex_suppression,
            passed: Some(self.passed()),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ReflexClampAudit {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ReflexClampAuditWire::deserialize(deserializer)?;
        let audit = Self {
            leaf_label: wire.leaf_label,
            upstream_mlp_layer: wire.upstream_mlp_layer,
            target_mlp_layer: wire.target_mlp_layer,
            clamped_neuron_indices: wire.clamped_neuron_indices,
            mean_gate_delta_on_clamped: wire.mean_gate_delta_on_clamped,
            direct_reflex_dir_leak: wire.direct_reflex_dir_leak,
            wu_leakage_norm: wire.wu_leakage_norm,
            mean_downstream_reflex_suppression: wire.mean_downstream_reflex_suppression,
        };
        let actual = audit.check_passed();
        if let Some(claimed) = wire.passed {
            if claimed != actual {
                return Err(serde::de::Error::custom(format!(
                    "ReflexClampAudit({:?}) JSON claims passed={claimed}, but check_passed() is {actual}",
                    audit.leaf_label
                )));
            }
        }
        Ok(audit)
    }
}
