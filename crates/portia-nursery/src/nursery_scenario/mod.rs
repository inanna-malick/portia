//! Shared Nursery Scenario Coordinate Spine (`AppType` × `(ScenarioLanguage, DomainSkin, RogueliteStressVector)`).
//!
//! Provides the shared scenario coordinate, relational query shapes, failure attribution coroner,
//! out-of-context `[MODE: WRITE]` operator review agenda builder, and `RustAstHylo` specification
//! types for both [`AppType::Sql`] and [`AppType::RustAstHylo`].

pub mod builders;
pub mod coordinate;
pub mod coroner;
pub mod rust_hylo_spec;
pub mod rustc_harness;
pub mod sql_shapes;

#[cfg(test)]
mod tests;

pub use builders::{
    arb_app_type, arb_domain_skin, arb_scenario_coordinate, arb_scenario_language,
    MaterializedScenarioDomain,
};
pub use coordinate::{
    parse_scale_band_flexible, AppType, DomainSkin, ScenarioCoordinate, ScenarioLanguage,
    WorldPartition,
};
pub use coroner::{
    build_default_operator_agenda, ScenarioEpisodeSummary, ScenarioWipeoutDiagnosis,
    Wave1Disposition, WaveTransitionReceipt,
};
pub use rust_hylo_spec::{
    evaluate_nursery_candidate_with_rustc, render_sealed_witness_and_approved_crate_block,
    CleanroomRustHyloSpec, DialogicCodingAffordance, HyloCartridgeLevel, HyloCartridgePhase,
    RustHyloPipelineStage, RustTodoHoleSpec, SqlCoordinateVocabulary,
};
pub use sql_shapes::{
    arb_sql_comparison_operator, arb_sql_query_shape, SqlComparisonOperator, SqlQueryShape,
    UnifiedScenarioTrapModifier,
};
