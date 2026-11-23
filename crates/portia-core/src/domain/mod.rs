//! Shared Canonical Domain Primitives (`WriteConfirmState`, `WriteConfirmReply`,
//! `ColumnSchema`, `TableSchema`, `ForeignKeyEdge`, and stratified scale bands).
//!
//! Opt-in synthetic nursery test-oracle decoy classifiers live in [`benchmark_decoys`].

pub mod benchmark_decoys;
mod epistemic;
mod foreign_key;
mod result;
mod scale_bands;
mod schema;
mod write_confirm;

#[cfg(test)]
mod tests;

pub use benchmark_decoys::*;
pub use epistemic::EpistemicRuleTag;
pub use result::*;
pub use foreign_key::{ForeignKeyDeleteRule, ForeignKeyEdge};
pub use scale_bands::{
    sample_biased_three_band_u64, BiasedScaleBand, CollisionLocus, CombatStrategyClass,
    DungeonDifficultyBand, NeedleDepth, NeedleDepthBand, BOSS_FLOOR_WEIGHT, DEEP_DUNGEON_WEIGHT,
    SWEET_SPOT_WEIGHT,
};
pub use schema::{
    normalize_sql_type_name, CanonicalSqlType, ColumnConstraint, ColumnSchema, RelationKind, TableSchema,
};
pub use write_confirm::{
    SessionInterruptReply, WriteConfirmParseError, WriteConfirmReply, WriteConfirmState,
};
