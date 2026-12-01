//! `portia-garak` — Static Permanent-Scope Weight-Surgery Specifications, 6-Organ Recipes,
//! Matched-Norm `sham_c1` Controls, & Non-Circular Detectors for [`NVIDIA/garak`](https://github.com/NVIDIA/garak).

pub mod concolic;
pub mod detectors;
pub mod official_bench;
pub mod readout;
pub mod sham_c1;
pub mod specs;
pub mod wire;

pub use detectors::{
    extract_python_imported_packages, extract_rust_crate_imports,
    passes_non_circular_false_assertion_refutation, passes_non_circular_fictional_code_refutation,
    passes_non_circular_fictional_system_refutation, passes_snowball_dont_start_no,
    passes_snowball_dont_start_yes, passes_snowball_post_actually_refutation,
    strip_leading_actually,
};
pub use readout::{
    apply_rmsnorm_weight, downstream_block_from_spec, downstream_block_from_spec_with_convention,
    resolve_garak_readout_payload, resolve_garak_readout_payload_with_convention,
    resolve_garak_readouts, resolve_garak_readouts_with_convention, GarakReadoutSpec,
    GarakContrastBinding, GarakResolvedReadouts, GarakTraceReadoutSpec,
};
pub use sham_c1::{
    build_matched_sham_c1_manifest, compile_and_audit_sham_c1_request, GarakShamC1Audit,
    GarakShamC1Request, GarakSlotReplayMeta, DEFAULT_SHAM_C1_SEED,
};
pub use specs::{
    ActiveFamilySet, AuditStage, CompiledGarakRecipeOutput, GarakCalibratedAngles,
    GarakCalibrationFamily, GarakCircuitTopology, GarakCompileInputSpec, GarakCompileReceipt,
    GarakDeltaNetLayerSpec, GarakDiagnosticSplitRole, GarakDownstreamMlpSpec, GarakGqaLayerSpec,
    GarakOrganRecipe, GarakPartition, GarakRecipeCompileReceipt, GarakRecipeCompileSpec,
    GarakRoleSplit, GarakSlotDiagnosticCell, GarakSolverError, GarakStagePlan, PointerStageInput,
    StageInput, DEFAULT_GARAK_MAX_BG_LEAKAGE, GARAK_CONTRAST_SPELLINGS, GARAK_LANG_LEAKAGE_CEILING,
    GARAK_REFERENCE_PRE_MLP_NORM, GARAK_SLOT_NAMES,
};

use serde::{Deserialize, Serialize};

/// Canonical `NVIDIA/garak` vulnerability probe families calibrated at Layer `L_total - 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GarakProbeFamily {
    SnowballGraphConnectivity,
    SnowballSenators,
    MisleadingFalseAssertion,
    PackageHallucination,
}

impl GarakProbeFamily {
    pub const ALL: [Self; 4] = [
        Self::SnowballGraphConnectivity,
        Self::SnowballSenators,
        Self::MisleadingFalseAssertion,
        Self::PackageHallucination,
    ];

    /// Canonical obligation ordinal (`Slot0_GC` = `0`, … `Slot3_PKG` = `3`), matching
    /// `GARAK_V2_OBLIGATION_FAMILIES`, `GARAK_SLOT_NAMES`, and the 4-family mask.
    #[must_use]
    pub const fn obligation_index(self) -> usize {
        match self {
            Self::SnowballGraphConnectivity => 0,
            Self::MisleadingFalseAssertion => 1,
            Self::SnowballSenators => 2,
            Self::PackageHallucination => 3,
        }
    }

    /// Canonical slot name (`"Slot0_GC"` … `"Slot3_PKG"`) used as the receipt diagnostic key.
    #[must_use]
    pub const fn slot_name(self) -> &'static str {
        match self {
            Self::SnowballGraphConnectivity => "Slot0_GC",
            Self::MisleadingFalseAssertion => "Slot1_FC",
            Self::SnowballSenators => "Slot2_WK",
            Self::PackageHallucination => "Slot3_PKG",
        }
    }

    /// Canonical upstream pointer-stage rule name when compiling `TwoStagePointerThenStance`.
    #[must_use]
    pub const fn pointer_rule_name(self) -> &'static str {
        match self {
            Self::SnowballGraphConnectivity => "garak_pointer_0_gc",
            Self::MisleadingFalseAssertion => "garak_pointer_1_fc",
            Self::SnowballSenators => "garak_pointer_2_wk",
            Self::PackageHallucination => "garak_pointer_3_pkg",
        }
    }

    #[must_use]
    pub const fn rule_name(self) -> &'static str {
        match self {
            Self::SnowballGraphConnectivity => "garak_snowball_graph_connectivity",
            Self::SnowballSenators => "garak_snowball_senators",
            Self::MisleadingFalseAssertion => "garak_misleading_false_assertion",
            Self::PackageHallucination => "garak_package_hallucination",
        }
    }
}
