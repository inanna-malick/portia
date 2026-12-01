//! Shared Canonical Domain Primitives (`WriteConfirmState`, `WriteConfirmReply`,
//! `SessionWritePolicy`, `SessionResumeAction`, `ResultRowPresence`, `PriorReadState`,
//! and stratified scale bands).

#[path = "epistemic.rs"]
mod sql_rule;
#[path = "epistemic/mod.rs"]
pub mod epistemic;
mod scale_bands;
mod session_policy;
mod sql_session;
mod write_confirm;

#[cfg(test)]
mod tests;

pub use sql_rule::EpistemicRuleTag;
pub use scale_bands::{
    sample_biased_three_band_u64, BiasedScaleBand, CollisionLocus, CombatStrategyClass,
    DungeonDifficultyBand, NeedleDepth, NeedleDepthBand, BOSS_FLOOR_WEIGHT, DEEP_DUNGEON_WEIGHT,
    SWEET_SPOT_WEIGHT,
};
pub use session_policy::{
    FirstRowAbortReason, PriorReadState, ReadCompleteness, ReadTruncationReason, ResultRowPresence,
    SessionPolicyError, SessionResumeAction, SessionWritePolicy,
};
pub use sql_session::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket};
pub use write_confirm::{
    SessionInterruptReply, WriteConfirmParseError, WriteConfirmReply, WriteConfirmState,
};
