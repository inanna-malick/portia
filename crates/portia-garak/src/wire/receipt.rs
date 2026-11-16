//! Wire `Serialize` / `Deserialize` implementations for [`crate::GarakCompileReceipt`]
//! and [`crate::GarakDiagnosticSplitRole`].
//!
//! `guard_within_threshold` is a derived predicate (`guard_bg_max <= max_bg_rss_leakage` with
//! finite bounds), never a mutable stored boolean that can drift from the numeric audit scalars.
//! On JSON `Serialize` it is still emitted for downstream lab tooling, and on JSON `Deserialize`
//! any explicit boolean contradicting `guard_within_threshold()` fails closed in both directions.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::specs::audit_stage::AuditStage;
use crate::specs::{GarakCalibratedAngles, GarakCompileReceipt, GarakSlotDiagnosticCell};

/// Role of an audited capture split relative to a probe family's SwiGLU slot (`|Type| == 2`).
///
/// Serializes as a JSON boolean at `"cold"` (`ColdGuard <-> true`, `TargetSplit <-> false`)
/// so wire receipts remain 100% compatible with existing lab JSON consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GarakDiagnosticSplitRole {
    #[default]
    TargetSplit,
    ColdGuard,
}

impl GarakDiagnosticSplitRole {
    #[inline]
    #[must_use]
    pub const fn is_cold_guard(self) -> bool {
        matches!(self, Self::ColdGuard)
    }
}

impl Serialize for GarakDiagnosticSplitRole {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bool(self.is_cold_guard())
    }
}

impl<'de> Deserialize<'de> for GarakDiagnosticSplitRole {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if bool::deserialize(deserializer)? {
            Ok(Self::ColdGuard)
        } else {
            Ok(Self::TargetSplit)
        }
    }
}

#[derive(Serialize, Deserialize)]
struct GarakCompileReceiptWire {
    #[serde(flatten)]
    audit_stage: AuditStage,
    model_id: String,
    target_layer: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    upstream_pointer_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_gqa_layer: Option<usize>,
    hidden_dim: usize,
    base_intermediate_size: usize,
    widened_intermediate_size: usize,
    widened_slots: usize,
    slot_lo: usize,
    slot_hi: usize,
    scale_factor_sx: f64,
    calibrated_angles: GarakCalibratedAngles,
    guard_bg_max: f64,
    max_bg_rss_leakage: f64,
    #[serde(default)]
    guard_within_threshold: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lang_leakage_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slot3_pkg_negative_gate_max: Option<f64>,
    slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    out_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<f64>,
}

impl Serialize for GarakCompileReceipt {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        GarakCompileReceiptWire {
            audit_stage: self.audit_stage.clone(),
            model_id: self.model_id.clone(),
            target_layer: self.target_layer,
            upstream_pointer_layer: self.upstream_pointer_layer,
            target_gqa_layer: self.target_gqa_layer,
            hidden_dim: self.hidden_dim,
            base_intermediate_size: self.base_intermediate_size,
            widened_intermediate_size: self.widened_intermediate_size,
            widened_slots: self.widened_slots,
            slot_lo: self.slot_lo,
            slot_hi: self.slot_hi,
            scale_factor_sx: self.scale_factor_sx,
            calibrated_angles: self.calibrated_angles,
            guard_bg_max: self.guard_bg_max,
            max_bg_rss_leakage: self.max_bg_rss_leakage,
            guard_within_threshold: Some(self.guard_within_threshold()),
            lang_leakage_max: self.lang_leakage_max,
            slot3_pkg_negative_gate_max: self.slot3_pkg_negative_gate_max,
            slot_diagnostics: self.slot_diagnostics.clone(),
            out_json: self.out_json.clone(),
            elapsed_ms: self.elapsed_ms,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GarakCompileReceipt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = GarakCompileReceiptWire::deserialize(deserializer)?;
        let receipt = Self {
            audit_stage: wire.audit_stage,
            model_id: wire.model_id,
            target_layer: wire.target_layer,
            upstream_pointer_layer: wire.upstream_pointer_layer,
            target_gqa_layer: wire.target_gqa_layer,
            hidden_dim: wire.hidden_dim,
            base_intermediate_size: wire.base_intermediate_size,
            widened_intermediate_size: wire.widened_intermediate_size,
            widened_slots: wire.widened_slots,
            slot_lo: wire.slot_lo,
            slot_hi: wire.slot_hi,
            scale_factor_sx: wire.scale_factor_sx,
            calibrated_angles: wire.calibrated_angles,
            guard_bg_max: wire.guard_bg_max,
            max_bg_rss_leakage: wire.max_bg_rss_leakage,
            lang_leakage_max: wire.lang_leakage_max,
            slot3_pkg_negative_gate_max: wire.slot3_pkg_negative_gate_max,
            slot_diagnostics: wire.slot_diagnostics,
            out_json: wire.out_json,
            elapsed_ms: wire.elapsed_ms,
        };
        let actual = receipt.guard_within_threshold();
        if let Some(claimed) = wire.guard_within_threshold {
            if claimed != actual {
                return Err(serde::de::Error::custom(format!(
                    "GarakCompileReceipt JSON claims guard_within_threshold={claimed}, \
                     but guard_bg_max ({}) <= max_bg_rss_leakage ({}) evaluates to {actual}",
                    receipt.guard_bg_max, receipt.max_bg_rss_leakage
                )));
            }
        }
        Ok(receipt)
    }
}
