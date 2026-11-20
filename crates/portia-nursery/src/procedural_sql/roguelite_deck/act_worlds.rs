//! Composable `proptest` [`Strategy`] combinators constructing [`ProceduralWorldSpec`]s across
//! [`NurseryAct`] tiers (`EarlyGame`, `MainGame`, `XHard`) and [`BiasedScaleBand`]s, folding
//! [`ModifierCard::apply_to_world_spec`] structural mutations directly into world generation.

use std::collections::BTreeSet;

use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use proptest::prelude::*;

use super::acts::{arb_nursery_act, NurseryAct, XHardFlavor};
use super::archetypes::{arb_schema_archetype, SchemaArchetype};
use super::modifiers::arb_floor_relics_for_topology;
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{
    domain_count, domain_index_for_archetype, domains_for_archetype, mix64, WorldPartition,
};
use crate::procedural_sql::schema::{
    PkStorageKind, ProceduralWorldSpec, QuotingStyle, RelationalTopology,
};
use crate::roguelite_lattice::RogueliteStressVector;

fn arb_needle_depth() -> impl Strategy<Value = NeedleDepth> {
    prop::sample::select(NeedleDepth::ALL.to_vec())
}

fn arb_collision_locus() -> impl Strategy<Value = CollisionLocus> {
    prop::sample::select(CollisionLocus::ALL.to_vec())
}

fn floor_topologies(act: NurseryAct) -> &'static [RelationalTopology] {
    use RelationalTopology::*;
    match act {
        NurseryAct::EarlyGame => &[SingleEntity, ParentChildOneToMany],
        NurseryAct::MainGame | NurseryAct::XHard(_) => &[
            ParentChildOneToMany,
            ThreeTableHierarchy,
            ManyToManyJunction,
            BaseTablesWithSummaryView,
            SoftDeleteAndAuditTrail,
        ],
    }
}

fn cluster_sizes(act: NurseryAct) -> &'static [usize] {
    match act {
        NurseryAct::EarlyGame => &[1, 2],
        NurseryAct::MainGame | NurseryAct::XHard(_) => &[2, 3, 4, 5, 6],
    }
}

/// Draw the world through the same strategy used by both free play and stratified portfolios.
pub fn arb_world_spec_for_act(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
) -> BoxedStrategy<ProceduralWorldSpec> {
    let rows = match act {
        NurseryAct::EarlyGame => (4usize..=14).boxed(),
        NurseryAct::MainGame => prop_oneof![2 => 12usize..=40, 1 => 65usize..=140].boxed(),
        NurseryAct::XHard(_) => (65usize..=140).boxed(),
    };
    let layout = (
        prop::sample::select(floor_topologies(act)),
        prop::sample::select(cluster_sizes(act)),
        arb_needle_depth(),
        rows,
    );
    world_spec_with_layout(partition, act, archetype, archetype_slot, layout)
}

fn world_spec_with_layout(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
    layout: impl Strategy<Value = (RelationalTopology, usize, NeedleDepth, usize)> + 'static,
) -> BoxedStrategy<ProceduralWorldSpec> {
    use PkStorageKind::{CompositeTwoColWithoutRowid, SingleIntegerPk, SwarmUuidSlug};
    use QuotingStyle::{AnsiQuotedKeywordsAndSpaces, CleanSnakeCase, OpaqueGibberish};
    let domain_index = domain_index_for_archetype(partition, archetype, archetype_slot);
    let width = match act {
        NurseryAct::EarlyGame => any::<bool>().prop_flat_map(|nullable| (
            1usize..=3, if nullable { 8usize..=10 } else { 5usize..=9 }, Just(0usize),
            2usize..=5, Just(CollisionLocus::PrefixDiff),
            prop_oneof![3 => Just(SingleIntegerPk), 1 => Just(SwarmUuidSlug)],
            Just(CleanSnakeCase), Just(nullable),
        )).boxed(),
        NurseryAct::MainGame => (
            3usize..=8, 9usize..=16, Just(0usize), 5usize..=15, arb_collision_locus(),
            prop_oneof![3 => Just(SingleIntegerPk), 1 => Just(SwarmUuidSlug), 1 => Just(CompositeTwoColWithoutRowid)],
            prop::bool::weighted(0.18).prop_map(|quoted| {
                if quoted { AnsiQuotedKeywordsAndSpaces } else { CleanSnakeCase }
            }), prop::bool::weighted(0.70),
        ).boxed(),
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => (
            10usize..=16, 16usize..=24, 2usize..=4, 18usize..=40,
            prop_oneof![Just(CollisionLocus::MiddleHexDiff), Just(CollisionLocus::FinalCharDiff)],
            prop_oneof![3 => Just(CompositeTwoColWithoutRowid), 1 => Just(SingleIntegerPk), 1 => Just(SwarmUuidSlug)],
            prop_oneof![3 => Just(AnsiQuotedKeywordsAndSpaces), 2 => Just(CleanSnakeCase)], Just(true),
        ).boxed(),
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => (
            14usize..=22, 20usize..=28, 2usize..=4, 32usize..=60, Just(CollisionLocus::FinalCharDiff),
            prop_oneof![3 => Just(SwarmUuidSlug), 1 => Just(CompositeTwoColWithoutRowid), 1 => Just(SingleIntegerPk)],
            prop_oneof![3 => Just(OpaqueGibberish), 2 => Just(AnsiQuotedKeywordsAndSpaces)], any::<bool>(),
        ).boxed(),
    };
    (width, layout, any::<u64>())
        .prop_flat_map(move |(width, (shape, candidates, depth, rows), seed)| {
            arb_floor_relics_for_topology(act, shape).prop_map(move |relics| {
                let (tables, columns, decoys, swarm, locus, pk, quoting, nullable) = width;
                let stress = RogueliteStressVector {
                    row_haystack_size: rows,
                    ambiguity_cluster_cardinality: candidates,
                    needle_depth: depth,
                    identifier_swarm_collision: swarm,
                    collision_locus: locus,
                    schema_graph_topology: if act == NurseryAct::EarlyGame
                        && shape == RelationalTopology::SingleEntity
                    {
                        1
                    } else {
                        tables
                    },
                    fk_chain_depth: shape.min_tables(),
                    column_width_arity: columns,
                    deprecated_decoy_columns: decoys,
                    ..RogueliteStressVector::sweet_spot_baseline()
                };
                ProceduralWorldSpec::from_stress_vector(
                    partition,
                    domain_index,
                    stress,
                    pk,
                    quoting,
                    nullable,
                    seed,
                )
                .with_act_and_archetype(act, archetype)
                .with_topology(shape)
                .with_floor_relics(&relics)
            })
        })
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
                move |(
                    tables,
                    nullable_real,
                    rows,
                    needle,
                    swarm,
                    locus,
                    pk_storage,
                    want_decoy,
                    ep_seed,
                )| {
                    let cols_range = if nullable_real {
                        8usize..=8
                    } else {
                        5usize..=8
                    };
                    cols_range.prop_map(move |cols| {
                        let mut sv = RogueliteStressVector::sweet_spot_baseline();
                        sv.row_haystack_size = rows;
                        sv.needle_depth = needle;
                        sv.identifier_swarm_collision = swarm;
                        sv.collision_locus = locus;
                        sv.column_width_arity = cols;
                        sv.deprecated_decoy_columns =
                            usize::from(!nullable_real && cols >= 7 && want_decoy);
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
    // Independently shuffle the topology, ambiguity and needle strata. Siblings keep the
    // same physical state, while changing the portfolio seed changes the association of clues.
    let mut deck_runner = seeded_test_runner(mix64(seed, act.tier_rank() as u64));
    let mut topologies = draw_strategy(
        &mut deck_runner,
        Just(floor_topologies(act).to_vec()).prop_shuffle(),
    );
    let sizes = draw_strategy(
        &mut deck_runner,
        Just(cluster_sizes(act).to_vec()).prop_shuffle(),
    );
    let needles = draw_strategy(
        &mut deck_runner,
        Just(NeedleDepth::ALL.to_vec()).prop_shuffle(),
    );
    if partition == WorldPartition::CalibrationTrain && act == NurseryAct::MainGame {
        // The one-world smoke corpus must support the full FK and clarification curriculum.
        let owner = topologies
            .iter()
            .position(|shape| *shape == RelationalTopology::ThreeTableHierarchy)
            .expect("MainGame has a three-table hierarchy stratum");
        topologies.swap(0, owner);
    }
    let shape = topologies[world_idx % topologies.len()];
    let candidates = sizes[world_idx % sizes.len()];
    let (rows, depth_idx) = match act {
        NurseryAct::EarlyGame => (4usize..=14, world_idx),
        NurseryAct::MainGame if world_idx % 3 == 2 => (65usize..=140, world_idx / 3),
        NurseryAct::MainGame => (12usize..=40, world_idx),
        NurseryAct::XHard(_) => (65usize..=140, world_idx),
    };
    let depth = needles[depth_idx % needles.len()];
    let layout = (Just(shape), Just(candidates), Just(depth), rows);
    draw_strategy(
        &mut runner,
        world_spec_with_layout(partition, act, archetype, archetype_slot, layout),
    )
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

/// Deterministically permute `HeldOutEval` archetype domain slots under `domain_perm_seed`
/// (optionally skipping `exclude_domains` for E1 fresh+canary rolling banks) so single-act
/// `--seed` rolls sample uniformly across all `38` `HeldOutEval` domains while
/// `build_three_act_eval_portfolio` (sharing one `domain_perm_seed = seed` across all 4 acts)
/// preserves strict `36/36`-world pairwise disjointness.
#[must_use]
pub fn permuted_eval_archetype_slot(
    archetype: SchemaArchetype,
    cursor: usize,
    domain_perm_seed: u64,
    exclude_domains: &BTreeSet<String>,
) -> usize {
    let entries = domains_for_archetype(WorldPartition::HeldOutEval, archetype);
    let n = entries.len();
    let arch_salt = match archetype {
        SchemaArchetype::CanonicalApp => 0xCA40_11CA_u64,
        SchemaArchetype::NicheSoftwareOps => 0x41C8_E095_u64,
        SchemaArchetype::WildGuildAndPhysical => 0x711D_601D_u64,
    };
    let mut runner = seeded_test_runner(mix64(domain_perm_seed, arch_salt));
    let order = draw_strategy(&mut runner, Just((0..n).collect::<Vec<_>>()).prop_shuffle());
    if exclude_domains.is_empty() {
        return order[cursor % n];
    }
    let filtered: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&slot| !exclude_domains.contains(entries[slot].1.domain_slug))
        .collect();
    if filtered.is_empty() {
        order[cursor % n]
    } else {
        filtered[cursor % filtered.len()]
    }
}
