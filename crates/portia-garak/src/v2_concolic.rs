//! `portia-garak` Declarative `IntentExpr` Lowering (`SingleLayerStance` & 2-Stage
//! `SubmergedPointerRoute >> StanceRoute`) & White-Box Concolic `MAP-Elites` Suite.

pub(crate) mod audit;
pub(crate) mod bus_sham_audit;
pub mod explorer;
mod explorer_blind;
pub(crate) mod intent_build;
pub mod lattice;
pub mod lowering;
pub(crate) mod readout_ds;
pub mod recipe_bus;
pub mod recipe_compile;
pub mod recipe_geom;
pub mod recipe_sod;
pub mod recipe_stages;
pub(crate) mod split_captures;
pub mod splits;
pub(crate) mod verified;
#[cfg(test)]
mod wave6_tests;

pub use explorer::{
    run_blind_blackbox_probe_search, run_whitebox_concolic_map_elites_search,
    ConcolicProbeEvaluation, DiscreteGarakProbe, GarakSearchReport,
};
pub use intent_build::{
    build_garak_pointer_stance_intent_expr, build_garak_stance_circuit_with_loci, GarakFamilyLoci,
};
pub use lattice::{build_structured_garak_probe_lattice, StructuredGarakLattice};
pub use lowering::{
    build_garak_v2_intent_expr, GARAK_POINTER_RULE_NAMES, GARAK_V2_OBLIGATION_FAMILIES,
};
pub use recipe_compile::compile_garak_organ_recipe;
pub use recipe_geom::select_gqa_copy_and_distractor_heads;
pub use recipe_sod::coalesce_stiefel_generators;

use crate::specs::{GarakCompileInputSpec, GarakCompileReceipt, GarakSolverError};
use portia_compiler::concolic::ConcolicDiodeLens;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::lowering::CompiledProgramV2;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::wire::WireCartridgeManifestJson;
use std::collections::BTreeMap;

/// RMSNorm residual-scale factor `√(d / 1024)`, floored at `1.0`.
#[must_use]
pub fn cold_guard_dim_scale(hidden_dim: usize) -> f64 {
    (hidden_dim as f64 / 1024.0).sqrt().max(1.0)
}

/// Dimensionless Cold Seam Audit ceiling: `max_rel_leakage * √(d / 1024)` (byte-identical at `d <= 1024`).
#[must_use]
pub fn cold_guard_ceiling(hidden_dim: usize, max_rel_leakage: f64) -> f64 {
    max_rel_leakage * cold_guard_dim_scale(hidden_dim)
}

/// Optional model-weight geometry tables (loaded from `.safetensors` or in-memory weights)
/// enriching `portia-garak` compilation with GQA pointer layers, contextual secant anti-echo,
/// and `W_U` ridge bases.
#[derive(Debug, Clone, Default)]
pub struct GarakV2GeometryExtras {
    pub downstream_mlp: Option<DownstreamSwigluBlock>,
    pub w_u_top_basis: Option<OrthonormalSubspace>,
    pub gqa_layer: Option<GqaPointerLayer>,
}

/// Complete `portia-garak` compilation bundle pairing the runtime wire manifest, scalar Cold Seam
/// Audit receipt, per-rule [`ConcolicDiodeLens`] map, and underlying [`CompiledProgramV2`].
#[derive(Debug, Clone)]
pub struct CompiledGarakV2Output {
    pub manifest: WireCartridgeManifestJson,
    pub receipt: GarakCompileReceipt,
    pub concolic_lenses: BTreeMap<String, ConcolicDiodeLens>,
    pub program: CompiledProgramV2,
}

/// Compile a [`GarakCompileInputSpec`] directly through unified [`portia_compiler`] (`Clarabel`
/// conic QP/SOCP, `StaticPermanentScope`, `StrictZeroCone` `AlphaEdit` preservation, and `faer`
/// thin SVD), failing closed when `guard_bg_max > cold_guard_ceiling(d, spec.max_bg_rss_leakage)`.
pub fn compile_garak_v2_cartridge(
    spec: &GarakCompileInputSpec,
) -> Result<
    (
        WireCartridgeManifestJson,
        GarakCompileReceipt,
        BTreeMap<String, ConcolicDiodeLens>,
    ),
    GarakSolverError,
> {
    let out = compile_garak_v2_with_geometry(spec, GarakV2GeometryExtras::default())?;
    Ok((out.manifest, out.receipt, out.concolic_lenses))
}

/// Compile a [`GarakCompileInputSpec`] through unified [`portia_compiler`] with optional explicit
/// [`GarakV2GeometryExtras`].
pub fn compile_garak_v2_with_geometry(
    spec: &GarakCompileInputSpec,
    extras: GarakV2GeometryExtras,
) -> Result<CompiledGarakV2Output, GarakSolverError> {
    lowering::lower_and_compile_garak_v2(spec, extras)
}
