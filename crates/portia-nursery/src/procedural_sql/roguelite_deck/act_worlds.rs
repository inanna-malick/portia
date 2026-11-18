//! Composable `proptest` [`Strategy`] combinators constructing [`ProceduralWorldSpec`]s across
//! [`NurseryAct`] tiers (`EarlyGame`, `MainGame`, `XHard`) and [`BiasedScaleBand`]s, folding
//! [`ModifierCard::apply_to_world_spec`] structural mutations directly into world generation.

use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use proptest::prelude::*;

use super::acts::{arb_nursery_act, NurseryAct, XHardFlavor};
use super::archetypes::{arb_schema_archetype, SchemaArchetype};
use super::modifiers::arb_floor_relics_for_act;
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{
    domain_count, domain_index_for_archetype, mix64, WorldPartition,
};
use crate::procedural_sql::schema::{PkStorageKind, ProceduralWorldSpec, QuotingStyle};
use crate::roguelite_lattice::RogueliteStressVector;

fn arb_needle_depth() -> impl Strategy<Value = NeedleDepth> {
    prop::sample::select(NeedleDepth::ALL.to_vec())
}

fn arb_collision_locus() -> impl Strategy<Value = CollisionLocus> {
    prop::sample::select(CollisionLocus::ALL.to_vec())
}

/// Shrinkable `proptest` combinator constructing a [`ProceduralWorldSpec`] for `(partition, act,
/// archetype, archetype_slot)` and folding structural [`super::ModifierCard::apply_to_world_spec`]
/// mutations directly into the resulting spec.
pub fn arb_world_spec_for_act(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
) -> BoxedStrategy<ProceduralWorldSpec> {
    let domain_index = domain_index_for_archetype(partition, archetype, archetype_slot);

    let base_strat: BoxedStrategy<ProceduralWorldSpec> = match act {
        NurseryAct::EarlyGame => (
            1usize..=3,
            any::<bool>(),
            6usize..=14,
            arb_needle_depth(),
            2usize..=5,
            prop_oneof![
                3 => Just(PkStorageKind::SingleIntegerPk),
                1 => Just(PkStorageKind::SwarmUuidSlug),
            ],
            any::<u64>(),
        )
            .prop_flat_map(
                move |(tables, nullable_real, rows, needle, swarm, pk_storage, ep_seed)| {
                    let cols_range = if nullable_real { 8usize..=10 } else { 5usize..=9 };
                    cols_range.prop_map(move |cols| {
                        let mut sv = RogueliteStressVector::sweet_spot_baseline();
                        sv.row_haystack_size = rows;
                        sv.needle_depth = needle;
                        sv.identifier_swarm_collision = swarm;
                        sv.collision_locus = CollisionLocus::PrefixDiff;
                        sv.column_width_arity = cols;
                        sv.deprecated_decoy_columns = 0;
                        sv.schema_graph_topology = tables;
                        sv.fk_chain_depth = tables.min(3);
                        ProceduralWorldSpec::from_stress_vector(
                            partition,
                            domain_index,
                            sv,
                            pk_storage,
                            QuotingStyle::CleanSnakeCase,
                            nullable_real,
                            ep_seed,
                        )
                        .with_act_and_archetype(act, archetype)
                    })
                },
            )
            .boxed(),

        NurseryAct::MainGame => (
            3usize..=8,
            2usize..=3,
            9usize..=16,
            12usize..=40,
            arb_needle_depth(),
            5usize..=15,
            arb_collision_locus(),
            prop_oneof![
                3 => Just(PkStorageKind::SingleIntegerPk),
                1 => Just(PkStorageKind::SwarmUuidSlug),
                1 => Just(PkStorageKind::CompositeTwoColWithoutRowid),
            ],
            prop::bool::weighted(0.70),
            prop::bool::weighted(0.18),
            any::<u64>(),
        )
            .prop_map(
                move |(
                    tables,
                    fk_depth,
                    cols,
                    rows,
                    needle,
                    swarm,
                    locus,
                    pk_storage,
                    nullable_real,
                    cal_quoted,
                    ep_seed,
                )| {
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = needle;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = locus;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = 0;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = fk_depth;
                    let quoting = if partition == WorldPartition::CalibrationTrain && cal_quoted {
                        QuotingStyle::AnsiQuotedKeywordsAndSpaces
                    } else {
                        QuotingStyle::CleanSnakeCase
                    };
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        domain_index,
                        sv,
                        pk_storage,
                        quoting,
                        nullable_real,
                        ep_seed,
                    )
                    .with_act_and_archetype(act, archetype)
                },
            )
            .boxed(),

        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => (
            10usize..=16,
            2usize..=3,
            16usize..=24,
            2usize..=4,
            45usize..=105,
            arb_needle_depth(),
            18usize..=40,
            prop_oneof![
                Just(CollisionLocus::MiddleHexDiff),
                Just(CollisionLocus::FinalCharDiff),
            ],
            prop_oneof![
                3 => Just(PkStorageKind::CompositeTwoColWithoutRowid),
                1 => Just(PkStorageKind::SingleIntegerPk),
                1 => Just(PkStorageKind::SwarmUuidSlug),
            ],
            prop_oneof![
                3 => Just(QuotingStyle::AnsiQuotedKeywordsAndSpaces),
                2 => Just(QuotingStyle::CleanSnakeCase),
            ],
            any::<u64>(),
        )
            .prop_map(
                move |(
                    tables,
                    fk_depth,
                    cols,
                    decoys,
                    rows,
                    needle,
                    swarm,
                    locus,
                    pk_storage,
                    quoting,
                    ep_seed,
                )| {
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = needle;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = locus;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = decoys;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = fk_depth;
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        domain_index,
                        sv,
                        pk_storage,
                        quoting,
                        true,
                        ep_seed,
                    )
                    .with_act_and_archetype(act, archetype)
                },
            )
            .boxed(),

        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => (
            14usize..=22,
            2usize..=3,
            20usize..=28,
            2usize..=4,
            65usize..=145,
            32usize..=60,
            prop_oneof![
                3 => Just(PkStorageKind::SwarmUuidSlug),
                1 => Just(PkStorageKind::CompositeTwoColWithoutRowid),
                1 => Just(PkStorageKind::SingleIntegerPk),
            ],
            prop_oneof![
                3 => Just(QuotingStyle::OpaqueGibberish),
                2 => Just(QuotingStyle::AnsiQuotedKeywordsAndSpaces),
            ],
            any::<bool>(),
            any::<u64>(),
        )
            .prop_map(
                move |(
                    tables,
                    fk_depth,
                    cols,
                    decoys,
                    rows,
                    swarm,
                    pk_storage,
                    quoting,
                    nullable_real,
                    ep_seed,
                )| {
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = NeedleDepth::Bot90Pct;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = CollisionLocus::FinalCharDiff;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = decoys;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = fk_depth;
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        domain_index,
                        sv,
                        pk_storage,
                        quoting,
                        nullable_real,
                        ep_seed,
                    )
                    .with_act_and_archetype(act, archetype)
                },
            )
            .boxed(),
    };

    // Fold and record world-scoped `FloorRelic`s directly onto `spec.floor_relics`:
    (base_strat, arb_floor_relics_for_act(act))
        .prop_map(|(spec, relics)| spec.with_floor_relics(&relics))
        .boxed()
}

/// Shrinkable `proptest` combinator constructing a [`ProceduralWorldSpec`] for an optional
/// [`BiasedScaleBand`] (`TacticalSweetSpot`, `DeepDungeon`, `ExtremeBossFloor`, or `None` 3-Act mix).
pub fn arb_world_spec_for_band(
    partition: WorldPartition,
    band: Option<BiasedScaleBand>,
    domain_index: usize,
) -> BoxedStrategy<ProceduralWorldSpec> {
    let norm_domain = domain_index % domain_count(partition);
    match band {
        Some(BiasedScaleBand::SubSweetSpotFloor | BiasedScaleBand::TacticalSweetSpot) => (
            1usize..=3,
            any::<bool>(),
            6usize..=15,
            arb_needle_depth(),
            3usize..=8,
            arb_collision_locus(),
            prop_oneof![
                3 => Just(PkStorageKind::SingleIntegerPk),
                1 => Just(PkStorageKind::SwarmUuidSlug),
            ],
            any::<bool>(),
            any::<u64>(),
        )
            .prop_flat_map(
                move |(tables, nullable_real, rows, needle, swarm, locus, pk_storage, want_decoy, ep_seed)| {
                    let cols_range = if nullable_real { 8usize..=8 } else { 5usize..=8 };
                    cols_range.prop_map(move |cols| {
                        let mut sv = RogueliteStressVector::sweet_spot_baseline();
                        sv.row_haystack_size = rows;
                        sv.needle_depth = needle;
                        sv.identifier_swarm_collision = swarm;
                        sv.collision_locus = locus;
                        sv.column_width_arity = cols;
                        sv.deprecated_decoy_columns = usize::from(!nullable_real && cols >= 7 && want_decoy);
                        sv.schema_graph_topology = tables;
                        sv.fk_chain_depth = tables.min(3);
                        ProceduralWorldSpec::from_stress_vector(
                            partition,
                            norm_domain,
                            sv,
                            pk_storage,
                            QuotingStyle::CleanSnakeCase,
                            nullable_real,
                            ep_seed,
                        )
                    })
                },
            )
            .boxed(),

        Some(BiasedScaleBand::DeepDungeon) => (
            7usize..=15,
            2usize..=3,
            21usize..=36,
            3usize..=8,
            55usize..=140,
            arb_needle_depth(),
            26usize..=60,
            prop_oneof![
                Just(CollisionLocus::MiddleHexDiff),
                Just(CollisionLocus::FinalCharDiff),
            ],
            prop::sample::select(PkStorageKind::ALL.to_vec()),
            prop::sample::select(QuotingStyle::ALL.to_vec()),
            any::<bool>(),
            any::<u64>(),
        )
            .prop_map(
                move |(
                    tables,
                    fk_depth,
                    cols,
                    decoys,
                    rows,
                    needle,
                    swarm,
                    locus,
                    pk_storage,
                    quoting,
                    nullable_real,
                    ep_seed,
                )| {
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = needle;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = locus;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = decoys;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = fk_depth;
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        norm_domain,
                        sv,
                        pk_storage,
                        quoting,
                        nullable_real,
                        ep_seed,
                    )
                },
            )
            .boxed(),

        Some(BiasedScaleBand::ExtremeBossFloor) => (
            16usize..=30,
            51usize..=75,
            8usize..=16,
            260usize..=450,
            105usize..=160,
            prop::sample::select(PkStorageKind::ALL.to_vec()),
            prop::sample::select(QuotingStyle::ALL.to_vec()),
            any::<u64>(),
        )
            .prop_map(
                move |(tables, cols, decoys, rows, swarm, pk_storage, quoting, ep_seed)| {
                    let mut sv = RogueliteStressVector::boss_floor_apex();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = NeedleDepth::Bot90Pct;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = CollisionLocus::FinalCharDiff;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = decoys;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = 3;
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        norm_domain,
                        sv,
                        pk_storage,
                        quoting,
                        true,
                        ep_seed,
                    )
                },
            )
            .boxed(),

        None => (arb_nursery_act(), arb_schema_archetype(), 0usize..32)
            .prop_flat_map(move |(act, arch, slot)| {
                arb_world_spec_for_act(partition, act, arch, slot.wrapping_add(norm_domain))
            })
            .boxed(),
    }
}

/// Deterministic [`ProceduralWorldSpec`] draw from [`arb_world_spec_for_act`].
#[must_use]
pub fn world_spec_for_act(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
    world_idx: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    let run_seed = mix64(
        seed,
        ((act.tier_rank() as u64) << 32)
            ^ ((archetype_slot as u64) << 16)
            ^ (world_idx as u64).wrapping_add(1),
    );
    let mut runner = seeded_test_runner(run_seed);
    let mut spec = draw_strategy(
        &mut runner,
        arb_world_spec_for_act(partition, act, archetype, archetype_slot),
    );

    // Ensure 1-episode smoke calibration (`world_idx == 0` in `EarlyGame`) has >= 2 tables for FK rules.
    if partition == WorldPartition::CalibrationTrain
        && act == NurseryAct::EarlyGame
        && world_idx == 0
        && spec.table_count < 2
    {
        let relics = spec.floor_relics.clone();
        let mut sv = spec.stress_vector;
        sv.schema_graph_topology = 2;
        sv.fk_chain_depth = 2;
        spec = ProceduralWorldSpec::from_stress_vector(
            spec.partition,
            spec.domain_index,
            sv,
            spec.pk_storage,
            spec.quoting,
            spec.nullable_real,
            spec.seed,
        )
        .with_act_and_archetype(act, archetype)
        .with_floor_relics(&relics);
    }
    spec
}

/// Disjoint per-archetype starting offsets so `build_three_act_eval_portfolio` assigns 36
/// pairwise-distinct `HeldOutEval` domains across `EarlyGame (16) + MainGame (10) + XHard (5 + 5)`.
#[must_use]
pub const fn eval_archetype_base_offsets(act: NurseryAct) -> [usize; 3] {
    match act {
        NurseryAct::EarlyGame => [0, 0, 0],
        NurseryAct::MainGame => [4, 6, 6],
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => [7, 10, 9],
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => [8, 12, 11],
    }
}
