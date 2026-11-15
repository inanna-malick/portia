//! Fail-closed Cold Seam Audit witnesses (`P1-A3`).
//!
//! The audit used to cover only the stance stage while its single number was published as the
//! cartridge's background-leakage guarantee. [`VerifiedStage`] is a private-field witness minted
//! **only** by [`audit_stage_gates_and_cold_splits`], and [`GarakCompileReceipt::from_verified_plan`]
//! is the only way to build a receipt — so "ship a receipt without auditing a stage" is a compile
//! error rather than an omission.

use crate::specs::{
    GarakCalibratedAngles, GarakCompileReceipt, GarakSlotDiagnosticCell, GarakSolverError,
};
use crate::v2_concolic::audit::{
    audit_gates_and_cold_splits, relocate_layer_entries, AuditedGarakMetrics,
};
use crate::v2_concolic::splits::{EvalSplitGroup, PreparedGarakStages};
use crate::ActiveFamilySet;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use std::collections::BTreeMap;

/// Which stage of the circuit a witness attests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GarakStageKind {
    /// Upstream `MLP -> GQA` inline key-span stamp stage (`EpistemicStamp`).
    Stamp,
    /// Upstream `MLP -> GQA` pointer / reader stage.
    Pointer,
    /// Downstream stances (`MLP SO(d)` fork) stage.
    Stance,
}

impl GarakStageKind {
    /// Diagnostic-name prefix; stages reuse the same 4 family names, so an unprefixed
    /// merge of their `slot_diagnostics` would silently overwrite one stage's rows with another's.
    #[must_use]
    pub const fn slot_name_prefix(self) -> &'static str {
        match self {
            Self::Stamp => "Stamp",
            Self::Pointer => "Pointer",
            Self::Stance => "",
        }
    }
}

/// One audited stage. Fields are private: only [`audit_stage_gates_and_cold_splits`] mints one.
#[derive(Debug, Clone)]
pub struct VerifiedStage {
    kind: GarakStageKind,
    metrics: AuditedGarakMetrics,
}

impl VerifiedStage {
    #[must_use]
    pub const fn kind(&self) -> GarakStageKind {
        self.kind
    }

    /// Worst background / cold-split activation magnitude on the audited rows of this stage.
    #[must_use]
    pub fn guard_bg_max(&self) -> f64 {
        self.metrics.guard_bg_max
    }

    /// Worst cross-lingual gate cosine on this stage, when nuisance rows were supplied.
    #[must_use]
    pub fn lang_leak(&self) -> Option<f64> {
        self.metrics.lang_leak
    }

    /// Worst `Slot3_PKG` negative-split gate projection, when this stage carries that family.
    #[must_use]
    pub fn slot3_pkg_negative_gate_max(&self) -> Option<f64> {
        self.metrics.slot3_pkg_negative_gate_max
    }

    #[must_use]
    pub fn slot_diagnostics(
        &self,
    ) -> &BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>> {
        &self.metrics.slot_diagnostics
    }
}

/// Every stage of the circuit, each individually audited.
#[derive(Debug, Clone)]
pub enum VerifiedStagePlan {
    Single(VerifiedStage),
    TwoStage {
        pointer: VerifiedStage,
        stance: VerifiedStage,
    },
}

impl VerifiedStagePlan {
    /// Construct a validated two-stage audit plan, enforcing coherent `lang_leak` coverage across
    /// both `Pointer` and `Stance` stages so an unaudited pointer stage is never masked.
    pub fn try_two_stage(
        pointer: VerifiedStage,
        stance: VerifiedStage,
    ) -> Result<Self, GarakSolverError> {
        if pointer.lang_leak().is_some() != stance.lang_leak().is_some() {
            return Err(GarakSolverError::InvalidSplit {
                name: "upstream_x_lang_nuisance".into(),
                reason: "TwoStagePointerThenStance requires coherent cross-lingual nuisance \
                         auditing across both pointer and stance stages"
                    .into(),
            });
        }
        Ok(Self::TwoStage { pointer, stance })
    }

    fn stages(&self) -> Vec<&VerifiedStage> {
        match self {
            Self::Single(stance) => vec![stance],
            Self::TwoStage { pointer, stance } => vec![pointer, stance],
        }
    }
}

/// Audit one stage and mint its witness; fails closed when a gate exceeds the ceiling.
///
/// Called once per stage by the lowering pass, so the pointer stage is audited exactly like the
/// stance stage instead of being published unaudited.
pub(crate) fn audit_stage_gates_and_cold_splits(
    kind: GarakStageKind,
    entries: &[WireSlotEntryJson],
    families: &ActiveFamilySet,
    lang_nuisance: Option<&[Vec<f64>]>,
    slot_neg_fit_splits: &[StateMatrix],
    eval_groups: &[EvalSplitGroup],
    guard_ceiling: f64,
) -> Result<VerifiedStage, GarakSolverError> {
    let metrics = audit_gates_and_cold_splits(
        kind,
        entries,
        families,
        lang_nuisance,
        slot_neg_fit_splits,
        eval_groups,
    )?;
    if metrics.guard_bg_max > guard_ceiling {
        return Err(GarakSolverError::GuardLeakageV2Exceeded {
            actual: metrics.guard_bg_max,
            ceiling: guard_ceiling,
            diagnostics: metrics.slot_diagnostics,
        });
    }
    Ok(VerifiedStage { kind, metrics })
}

pub(crate) type StageDiagnosticsMap = BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>;

/// Audit every active stage (`Pointer` when `TwoStage`, plus `Stance`) so early leak-ceiling
/// rejections report complete two-stage `PointerSlot*` + `Slot*` diagnostics.
pub(crate) fn collect_all_stage_diagnostics(
    manifest: &WireCartridgeManifestJson,
    stages: &PreparedGarakStages,
    pointer_meta: Option<(usize, usize)>,
    stance_layer: LayerIndex,
    rel_lo: usize,
    families: &ActiveFamilySet,
) -> Result<(f64, StageDiagnosticsMap), GarakSolverError> {
    let mut merged = BTreeMap::new();
    let mut max_bg = 0.0_f64;
    if let (PreparedGarakStages::TwoStage { pointer: ptr_caps, .. }, Some((up_l, _))) =
        (stages, pointer_meta)
    {
        let up_key = LayerIndex::new(up_l);
        let up_w = manifest.permanent_static.get(&up_key).ok_or_else(|| {
            GarakSolverError::ManifestIntegrity(format!("missing upstream layer {up_key}"))
        })?;
        let ptr_m = audit_gates_and_cold_splits(
            GarakStageKind::Pointer,
            &relocate_layer_entries(up_w, rel_lo),
            families,
            ptr_caps.lang_nuisance.as_deref(),
            &ptr_caps.slot3_neg_fit_splits,
            &ptr_caps.eval_groups,
        )?;
        max_bg = max_bg.max(ptr_m.guard_bg_max);
        merged.extend(ptr_m.slot_diagnostics);
    }
    let st_caps = stages.stance();
    let st_w = manifest.permanent_static.get(&stance_layer).ok_or_else(|| {
        GarakSolverError::ManifestIntegrity(format!("missing permanent_static layer {stance_layer}"))
    })?;
    let st_m = audit_gates_and_cold_splits(
        GarakStageKind::Stance,
        &relocate_layer_entries(st_w, rel_lo),
        families,
        st_caps.lang_nuisance.as_deref(),
        &st_caps.slot3_neg_fit_splits,
        &st_caps.eval_groups,
    )?;
    max_bg = max_bg.max(st_m.guard_bg_max);
    merged.extend(st_m.slot_diagnostics);
    Ok((max_bg, merged))
}

/// Everything a [`GarakCompileReceipt`] needs besides the audited stage metrics.
#[derive(Debug, Clone)]
pub struct GarakReceiptContext {
    pub model_id: String,
    pub target_layer: usize,
    pub upstream_pointer_layer: Option<usize>,
    pub target_gqa_layer: Option<usize>,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub slot_lo: usize,
    pub slot_hi: usize,
    pub scale_factor_sx: f64,
    pub calibrated_angles: GarakCalibratedAngles,
    pub max_bg_rss_leakage: f64,
}

impl GarakCompileReceipt {
    /// Derived cold-guard acceptance predicate (`guard_bg_max <= max_bg_rss_leakage` with finite scalars).
    #[inline]
    #[must_use]
    pub fn guard_within_threshold(&self) -> bool {
        self.guard_bg_max.is_finite()
            && self.max_bg_rss_leakage.is_finite()
            && self.guard_bg_max <= self.max_bg_rss_leakage
    }

    /// The **sole** constructor of a success receipt: its scalars are the maximum across every
    /// audited stage, and `TwoStage` plans fail closed if only one stage was nuisance-audited.
    pub fn from_verified_plan(
        context: GarakReceiptContext,
        plan: VerifiedStagePlan,
    ) -> Result<GarakCompileReceipt, GarakSolverError> {
        let lang_leakage_max = match &plan {
            VerifiedStagePlan::Single(stance) => stance.lang_leak(),
            VerifiedStagePlan::TwoStage { pointer, stance } => {
                match (pointer.lang_leak(), stance.lang_leak()) {
                    (None, None) => None,
                    (Some(p), Some(s)) => Some(p.max(s)),
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(GarakSolverError::InvalidSplit {
                            name: "upstream_x_lang_nuisance".into(),
                            reason: "TwoStagePointerThenStance requires coherent cross-lingual \
                                     nuisance auditing across both pointer and stance stages"
                                .into(),
                        });
                    }
                }
            }
        };
        let stages = plan.stages();
        let guard_bg_max = stages
            .iter()
            .map(|s| s.guard_bg_max())
            .fold(f64::NEG_INFINITY, f64::max);
        // The `Slot3_PKG` reverse-bias ceiling is a stance-stage property; the pointer stage carries
        // the same 4 families but no package-slot fit rows.
        let slot3_pkg_negative_gate_max = stages
            .iter()
            .filter(|s| s.kind() == GarakStageKind::Stance)
            .find_map(|s| s.slot3_pkg_negative_gate_max());
        let mut slot_diagnostics = BTreeMap::new();
        for stage in &stages {
            slot_diagnostics.extend(stage.slot_diagnostics().clone());
        }
        Ok(GarakCompileReceipt {
            audit_stage: crate::AuditStage::PhysicalPending,
            model_id: context.model_id,
            target_layer: context.target_layer,
            upstream_pointer_layer: context.upstream_pointer_layer,
            target_gqa_layer: context.target_gqa_layer,
            hidden_dim: context.hidden_dim,
            base_intermediate_size: context.base_intermediate_size,
            widened_intermediate_size: context.base_intermediate_size + context.widened_slots,
            widened_slots: context.widened_slots,
            slot_lo: context.slot_lo,
            slot_hi: context.slot_hi,
            scale_factor_sx: context.scale_factor_sx,
            calibrated_angles: context.calibrated_angles,
            guard_bg_max,
            max_bg_rss_leakage: context.max_bg_rss_leakage,
            lang_leakage_max,
            slot3_pkg_negative_gate_max,
            slot_diagnostics,
            out_json: None,
            elapsed_ms: None,
        })
    }
}
