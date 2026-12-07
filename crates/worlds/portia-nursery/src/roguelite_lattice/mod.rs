//! Multi-dimensional Roguelite stress lattice, biased band samplers, identifier swarms,
//! cliff sweepers, primary-key isomorphisms, and product-poset antichain shrinkers.

pub mod model;
pub mod sampling;
mod shrinking;

#[cfg(test)]
mod tests;

pub use portia_core::domain::{
    sample_biased_three_band_u64, BiasedScaleBand, CollisionLocus, CombatStrategyClass,
    DungeonDifficultyBand, NeedleDepth, NeedleDepthBand, BOSS_FLOOR_WEIGHT, DEEP_DUNGEON_WEIGHT,
    SWEET_SPOT_WEIGHT,
};

pub use model::dimensions::{
    arb_biased_three_band_range, arb_needle_depth, DimensionBandSpec, RogueliteDimension,
    NUM_ROGUELITE_DIMENSIONS,
};
pub use model::stress_vector::{
    CombatStrategyAssessment, DeltaNetWashoutRisk, GqaCollisionRisk, RogueliteStressVector,
};
pub use sampling::isomorphisms::PrimaryKeyIsomorphism;
pub use sampling::proptest_support::{
    draw_value_tree, dimension_biased_strategy, roguelite_stress_vector_strategy, RogueliteStressStrategy,
};
pub use sampling::swarm::{char_hamming_distance, generate_identifier_swarm, IdentifierSwarm};
pub use sampling::value_tree::{sample_biased_roguelite_stress_vector, RogueliteValueTree};
#[cfg(test)]
pub use shrinking::cliff_sweep::{
    find_exact_wipeout_cliff, find_multi_axis_ray_wipeout_cliff, interpolate_stress_ray,
    log_spaced_cliff_ladder, MultiAxisRayCliffReceipt, WipeoutCliffReceipt,
};
pub use shrinking::hylo_shrinker::{
    shrink_failure_antichain, smallest_reproducing_causal_pair,
    smallest_reproducing_world_causal_pair, FailureOrder, MinimalFailure, OperationalShrinkAxis,
    StressAxis, StressCase,
};
