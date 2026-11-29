//! 3-Act Roguelite Curriculum & 4-Scope Game-World Deck (`FloorRelic` -> `SessionEnvelope` ->
//! `RoseTree<TurnIntentSpec>`) built on composable `proptest` [`Strategy`] combinators.

use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

use crate::procedural_sql::lexicon::mix64;

pub mod act_eval;
mod act_eval_rose;
pub mod act_worlds;
pub mod acts;
pub mod archetypes;
mod floor_forest;
pub mod modifiers;
pub mod turn_hazards;

pub use act_eval::{
    arb_act_eval_tree, arb_act_eval_tree_on_world, arb_encounter_forest_for_world,
    arb_encounter_rose_tree, arb_encounter_session, arb_encounter_session_for_channel,
    arb_eval_encounter, arb_eval_language, arb_session_envelope, EncounterSessionSpec,
    EvalEncounterSpec,
};
pub use act_worlds::{
    arb_world_spec_for_act, arb_world_spec_for_band, eval_archetype_base_offsets,
    world_spec_for_act, world_spec_for_act_with_visibility,
};
pub use acts::{
    arb_nursery_act, arb_xhard_flavor, stratified_calibration_act_schedule, EvalDifficultyTier,
    NurseryAct, XHardFlavor,
};
pub use archetypes::{
    arb_schema_archetype, sample_schema_archetype, stratified_archetype_schedule, SchemaArchetype,
};
pub use modifiers::{
    arb_actor_traits_for_session, arb_floor_relics_for_act, arb_floor_relics_for_topology,
    arb_persona_card, arb_persona_card_for_language, roll_actor_traits, ActorChannelCard,
    DiagnosticReadStyle, FloorRelic, InteractionChannel, ModifierCard, PersonaCard,
    SchemaVisibility, SessionAccessMode, SessionEnvelope, UserActorProfile,
};
pub use turn_hazards::{arb_turn_hazards, roll_turn_hazards, TurnHazardCard, TurnHazardContext};

/// Build a deterministic `ChaCha` [`TestRunner`] from a 64-bit seed so CLI benchmark sweeps and
/// `proptest!` property suites execute the exact same [`Strategy`] combinators.
#[must_use]
pub fn seeded_test_runner(seed: u64) -> TestRunner {
    let mut seed_bytes = [0u8; 32];
    for (idx, chunk) in seed_bytes.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&mix64(seed, 0x9E37_0000 + idx as u64).to_le_bytes());
    }
    TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &seed_bytes),
    )
}

/// Draw one value from a constructive (rejection-free) `proptest` [`Strategy`] using `runner`.
pub fn draw_strategy<S: Strategy>(runner: &mut TestRunner, strategy: S) -> S::Value {
    strategy
        .new_tree(runner)
        .expect("constructive proptest combinator cannot reject")
        .current()
}
