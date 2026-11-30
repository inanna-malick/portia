//! Low-level SQLite fixture sampling, used to exercise catalog and legacy storage behavior.

use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use proptest::prelude::*;

use crate::procedural_sql::tree::{NurseryAct, XHardFlavor};
use crate::procedural_sql::tree::SchemaArchetype;
use crate::procedural_sql::tasks::{FloorRelic, SchemaVisibility};
use crate::roguelite_lattice::sampling::proptest_support::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{
    domain_count, domain_index_for_archetype, mix64, WorldPartition,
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

fn pk_deck_for_act(act: NurseryAct) -> Vec<PkStorageKind> {
    use PkStorageKind::{
        CompositeTwoColWithoutRowid as C, SingleIntegerPk as I, SwarmUuidSlug as S,
    };
    match act {
        NurseryAct::EarlyGame => vec![I, I, I, I, S],
        NurseryAct::MainGame => vec![I, I, S, C],
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => vec![C, C, S, I, C],
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => vec![S, C, S, I, S],
    }
}

fn quoting_deck_for_act(act: NurseryAct) -> Vec<QuotingStyle> {
    use QuotingStyle::{
        AnsiQuotedKeywordsAndSpaces as Q, CleanSnakeCase as S, OpaqueGibberish as G,
    };
    match act {
        NurseryAct::EarlyGame => vec![S],
        NurseryAct::MainGame => vec![S, S, S, Q],
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => vec![Q, Q, S, Q, S],
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => vec![G, Q, G, Q, G],
    }
}

/// Select [`FloorRelic`]s compatible with the already-drawn spec traits so relics never clobber
/// stratified `ambiguity_cluster_cardinality`, `nullable_real`, or `topology`.
fn arb_floor_relics_matching_spec(
    act: NurseryAct,
    topology: RelationalTopology,
    nullable: bool,
    candidates: usize,
    decoys: usize,
) -> BoxedStrategy<Vec<FloorRelic>> {
    let matches_spec = |r: FloorRelic| match r {
        FloorRelic::NullableTrap => nullable,
        FloorRelic::SoftDeletedGhosts => topology.has_ghost_rows(),
        FloorRelic::AmbiguousDisplayClusters => candidates >= 2,
        FloorRelic::LegacyDeprecatedColCruft => decoys >= 2,
    };
    match act {
        NurseryAct::EarlyGame => Just(Vec::new()).boxed(),
        NurseryAct::MainGame => {
            let pool: Vec<FloorRelic> = FloorRelic::MAIN_POOL
                .into_iter()
                .filter(|&r| matches_spec(r))
                .collect();
            if pool.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                prop_oneof![
                    1 => Just(Vec::new()),
                    3 => prop::sample::select(pool).prop_map(|r| vec![r]),
                ]
                .boxed()
            }
        }
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => {
            let main_compat: Vec<FloorRelic> = FloorRelic::MAIN_POOL
                .into_iter()
                .filter(|&r| matches_spec(r))
                .collect();
            let has_cruft = matches_spec(FloorRelic::LegacyDeprecatedColCruft);
            if main_compat.is_empty() {
                return Just(if has_cruft {
                    vec![FloorRelic::LegacyDeprecatedColCruft]
                } else {
                    Vec::new()
                })
                .boxed();
            }
            prop::sample::subsequence(main_compat, 0..=1)
                .prop_map(move |mut extra| {
                    if has_cruft {
                        extra.insert(0, FloorRelic::LegacyDeprecatedColCruft);
                    }
                    extra
                })
                .boxed()
        }
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
            let pool: Vec<FloorRelic> = FloorRelic::MAIN_POOL
                .into_iter()
                .filter(|&r| matches_spec(r))
                .collect();
            if pool.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                let hi = pool.len().min(2);
                prop::sample::subsequence(pool, 1..=hi).boxed()
            }
        }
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
        prop::sample::select(pk_deck_for_act(act)),
        prop::sample::select(quoting_deck_for_act(act)),
    );
    world_spec_with_layout(partition, act, archetype, archetype_slot, layout)
}

fn world_spec_with_layout(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
    layout: impl Strategy<
            Value = (
                RelationalTopology,
                usize,
                NeedleDepth,
                usize,
                PkStorageKind,
                QuotingStyle,
            ),
        > + 'static,
) -> BoxedStrategy<ProceduralWorldSpec> {
    let domain_index = domain_index_for_archetype(partition, archetype, archetype_slot);
    layout
        .prop_flat_map(move |(shape, candidates, depth, rows, pk, quoting)| {
            let width = match act {
                // World 1-1 (`EarlyGame`) keeps `nullable_real = false` (`FloorRelic::NullableTrap`
                // graduates at `MainGame`).
                NurseryAct::EarlyGame => (
                    Just(shape.min_tables()),
                    5usize..=9,
                    Just(0usize),
                    2usize..=5,
                    Just(CollisionLocus::PrefixDiff),
                    Just(false),
                )
                    .boxed(),
                NurseryAct::MainGame => (
                    3usize..=8,
                    9usize..=16,
                    Just(0usize),
                    5usize..=15,
                    arb_collision_locus(),
                    prop::bool::weighted(0.70),
                )
                    .boxed(),
                NurseryAct::XHard(XHardFlavor::CursedEnterprise) => (
                    10usize..=16,
                    16usize..=24,
                    2usize..=4,
                    18usize..=40,
                    prop_oneof![
                        Just(CollisionLocus::MiddleHexDiff),
                        Just(CollisionLocus::FinalCharDiff),
                    ],
                    Just(true),
                )
                    .boxed(),
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
                    if quoting == QuotingStyle::OpaqueGibberish {
                        (
                            4usize..=8,
                            14usize..=18,
                            2usize..=3,
                            24usize..=48,
                            Just(CollisionLocus::FinalCharDiff),
                            any::<bool>(),
                        )
                            .boxed()
                    } else {
                        (
                            10usize..=16,
                            18usize..=24,
                            2usize..=4,
                            28usize..=56,
                            Just(CollisionLocus::FinalCharDiff),
                            any::<bool>(),
                        )
                            .boxed()
                    }
                }
            };
            (width, any::<u64>()).prop_flat_map(
                move |((tables, columns, decoys, swarm, locus, nullable), seed)| {
                    arb_floor_relics_matching_spec(act, shape, nullable, candidates, decoys)
                        .prop_map(move |relics| {
                            let effective_swarm =
                                if relics.contains(&FloorRelic::AmbiguousDisplayClusters) {
                                    swarm.max(12)
                                } else {
                                    swarm
                                };
                            let stress = RogueliteStressVector {
                                row_haystack_size: rows,
                                ambiguity_cluster_cardinality: candidates,
                                needle_depth: depth,
                                identifier_swarm_collision: effective_swarm,
                                collision_locus: locus,
                                schema_graph_topology: if act == NurseryAct::EarlyGame {
                                    shape.min_tables()
                                } else {
                                    tables.max(shape.min_tables())
                                },
                                fk_chain_depth: shape.min_tables(),
                                column_width_arity: columns,
                                deprecated_decoy_columns: decoys,
                            };
                            let mut spec = ProceduralWorldSpec::from_stress_vector(
                                partition,
                                domain_index,
                                stress,
                                pk,
                                quoting,
                                nullable,
                                seed,
                            )
                            .with_act_and_archetype(act, archetype)
                            .with_topology(shape);
                            spec.floor_relics = relics;
                            spec
                        })
                },
            )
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
            1usize..=2,
            5usize..=8,
            6usize..=15,
            arb_needle_depth(),
            3usize..=8,
            arb_collision_locus(),
            prop_oneof![
                3 => Just(PkStorageKind::SingleIntegerPk),
                1 => Just(PkStorageKind::SwarmUuidSlug),
            ],
            any::<u64>(),
        )
            .prop_map(
                move |(tables, cols, rows, needle, swarm, locus, pk_storage, ep_seed)| {
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = needle;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = locus;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = 0;
                    sv.schema_graph_topology = tables;
                    sv.fk_chain_depth = tables.min(2);
                    ProceduralWorldSpec::from_stress_vector(
                        partition,
                        norm_domain,
                        sv,
                        pk_storage,
                        QuotingStyle::CleanSnakeCase,
                        false,
                        ep_seed,
                    )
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
                    let capped_tables = if quoting == QuotingStyle::OpaqueGibberish {
                        tables.min(8)
                    } else {
                        tables
                    };
                    let mut sv = RogueliteStressVector::sweet_spot_baseline();
                    sv.row_haystack_size = rows;
                    sv.needle_depth = needle;
                    sv.identifier_swarm_collision = swarm;
                    sv.collision_locus = locus;
                    sv.column_width_arity = cols;
                    sv.deprecated_decoy_columns = decoys;
                    sv.schema_graph_topology = capped_tables;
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
            prop::sample::select(vec![
                QuotingStyle::CleanSnakeCase,
                QuotingStyle::AnsiQuotedKeywordsAndSpaces,
            ]),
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

/// Deterministic [`ProceduralWorldSpec`] draw with shuffled stratified decks over `topology`,
/// `ambiguity_cluster_cardinality`, `needle_depth`, `pk_storage`, and `quoting`.
#[must_use]
pub fn world_spec_for_act(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
    world_idx: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    world_spec_for_act_with_visibility(
        partition,
        act,
        archetype,
        archetype_slot,
        world_idx,
        seed,
        None,
    )
}

/// Visibility-aware [`world_spec_for_act`] ensuring explicit `BlindDomainConcepts` (`--blind-schema`)
/// never draws `QuotingStyle::OpaqueGibberish`.
#[must_use]
pub fn world_spec_for_act_with_visibility(
    partition: WorldPartition,
    act: NurseryAct,
    archetype: SchemaArchetype,
    archetype_slot: usize,
    world_idx: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> ProceduralWorldSpec {
    let forbid_opaque = visibility == Some(SchemaVisibility::BlindDomainConcepts);
    let act_salt = match act {
        NurseryAct::EarlyGame => 0xEA11_u64,
        NurseryAct::MainGame => 0xAA17_u64,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0xCE99_u64,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0xAD99_u64,
    };
    let run_seed = mix64(
        seed,
        (act_salt << 32) ^ ((archetype_slot as u64) << 16) ^ (world_idx as u64).wrapping_add(1),
    );
    let mut runner = seeded_test_runner(run_seed);
    let mut deck_runner = seeded_test_runner(mix64(seed, act_salt));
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
    let pk_deck = draw_strategy(&mut deck_runner, Just(pk_deck_for_act(act)).prop_shuffle());
    let mut quoting_deck = match act {
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
            let pair = draw_strategy(
                &mut deck_runner,
                Just(vec![
                    QuotingStyle::OpaqueGibberish,
                    QuotingStyle::AnsiQuotedKeywordsAndSpaces,
                ])
                .prop_shuffle(),
            );
            vec![
                pair[0],
                pair[1],
                QuotingStyle::OpaqueGibberish,
                pair[0],
                pair[1],
            ]
        }
        NurseryAct::EarlyGame
        | NurseryAct::MainGame
        | NurseryAct::XHard(XHardFlavor::CursedEnterprise) => draw_strategy(
            &mut deck_runner,
            Just(quoting_deck_for_act(act)).prop_shuffle(),
        ),
    };
    if forbid_opaque {
        for q in &mut quoting_deck {
            if *q == QuotingStyle::OpaqueGibberish {
                *q = match act {
                    NurseryAct::XHard(_) => QuotingStyle::AnsiQuotedKeywordsAndSpaces,
                    NurseryAct::EarlyGame | NurseryAct::MainGame => QuotingStyle::CleanSnakeCase,
                };
            }
        }
    }

    if partition == WorldPartition::CalibrationTrain && act == NurseryAct::MainGame {
        let owner = topologies
            .iter()
            .position(|shape| *shape == RelationalTopology::ThreeTableHierarchy)
            .expect("MainGame has a three-table hierarchy stratum");
        topologies.swap(0, owner);
    }
    let shape = topologies[world_idx % topologies.len()];
    let candidates = sizes[world_idx % sizes.len()];
    let pk = pk_deck[world_idx % pk_deck.len()];
    let quoting = quoting_deck[world_idx % quoting_deck.len()];
    let (rows, depth_idx) = match act {
        NurseryAct::EarlyGame => (4usize..=14, world_idx),
        NurseryAct::MainGame if world_idx % 3 == 2 => (65usize..=140, world_idx / 3),
        NurseryAct::MainGame => (12usize..=40, world_idx),
        NurseryAct::XHard(_) => (65usize..=140, world_idx),
    };
    let depth = needles[depth_idx % needles.len()];
    let layout = (
        Just(shape),
        Just(candidates),
        Just(depth),
        rows,
        Just(pk),
        Just(quoting),
    );
    let mut spec = draw_strategy(
        &mut runner,
        world_spec_with_layout(partition, act, archetype, archetype_slot, layout),
    );
    if act == NurseryAct::MainGame && world_idx.is_multiple_of(3) {
        FloorRelic::NullableTrap.apply_to_world_spec(&mut spec);
        spec.floor_relics = vec![FloorRelic::NullableTrap];
    }
    spec
}


/// Build a [`ProceduralWorldSpec`] for `(partition, band, episode_index, seed)` drawn from
/// [`arb_world_spec_for_band`] (keeping `CalibrationTrain` `episode_index == 0` multi-table +
/// composite-PK capable for 1-episode 20-rule smoke harvests).
#[must_use]
pub fn stratified_world_spec_for_band(
    partition: WorldPartition,
    band: Option<BiasedScaleBand>,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    let ep_seed = mix64(seed, (episode_index as u64).wrapping_add(1));
    let domain_index = episode_index % domain_count(partition);

    if partition == WorldPartition::CalibrationTrain && band.is_none() && episode_index == 0 {
        let mut sv = RogueliteStressVector::sweet_spot_baseline();
        sv.row_haystack_size = 10;
        sv.ambiguity_cluster_cardinality = 3;
        sv.identifier_swarm_collision = 5;
        sv.column_width_arity = 12;
        sv.deprecated_decoy_columns = 2;
        sv.schema_graph_topology = 6;
        sv.fk_chain_depth = 3;
        return ProceduralWorldSpec::from_stress_vector(
            partition,
            0,
            sv,
            PkStorageKind::CompositeTwoColWithoutRowid,
            QuotingStyle::CleanSnakeCase,
            true,
            ep_seed,
        );
    }

    if partition == WorldPartition::CalibrationTrain && band.is_none() {
        let act_deck = stratified_calibration_act_schedule(8, seed ^ 0xCA11_AC70);
        let arch_deck = stratified_archetype_schedule(8, seed ^ 0xCA11_A4C8);
        let slot = episode_index % 8;
        return world_spec_for_act(
            partition,
            act_deck[slot],
            arch_deck[slot],
            episode_index,
            episode_index,
            seed,
        );
    }

    let mut runner = seeded_test_runner(ep_seed);
    let mut spec = draw_strategy(
        &mut runner,
        arb_world_spec_for_band(partition, band, domain_index),
    );
    if partition == WorldPartition::CalibrationTrain && episode_index == 0 {
        spec.stress_vector.ambiguity_cluster_cardinality =
            spec.stress_vector.ambiguity_cluster_cardinality.max(2);
        spec = spec.with_topology(RelationalTopology::ThreeTableHierarchy);
    }
    spec
}

/// Build a stratified [`ProceduralWorldSpec`] across the balanced 3-Act schedule (`band = None`).
#[must_use]
pub fn stratified_world_spec(
    partition: WorldPartition,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    stratified_world_spec_for_band(partition, None, episode_index, seed)
}

/// `proptest` strategy for [`XHardFlavor`].
pub fn arb_xhard_flavor() -> impl Strategy<Value = XHardFlavor> {
    prop_oneof![
        Just(XHardFlavor::CursedEnterprise),
        Just(XHardFlavor::MechanicalDungeon),
    ]
}

/// Weighted `proptest` strategy (`35% EarlyGame`, `50% MainGame`, `15% XHard`).
pub fn arb_nursery_act() -> impl Strategy<Value = NurseryAct> {
    prop_oneof![
        35 => Just(NurseryAct::EarlyGame),
        50 => Just(NurseryAct::MainGame),
        8 => Just(NurseryAct::XHard(XHardFlavor::CursedEnterprise)),
        7 => Just(NurseryAct::XHard(XHardFlavor::MechanicalDungeon)),
    ]
}

/// `proptest` combinator generating a `35% EarlyGame / 50% MainGame / 15% XHard` calibration
/// act deck (keeping slot 0 on `MainGame` for 1-episode multi-table smoke parity and shuffling
/// the remainder via `prop_shuffle`).
fn arb_calibration_act_deck(count: usize) -> BoxedStrategy<Vec<NurseryAct>> {
    if count == 0 {
        return Just(Vec::new()).boxed();
    }
    if count == 1 {
        return Just(vec![NurseryAct::MainGame]).boxed();
    }

    let n_early = (count * 35 + 50) / 100;
    let n_main = ((count * 50 + 50) / 100).min(count.saturating_sub(n_early));
    let n_xhard = count.saturating_sub(n_early + n_main);
    let n_cursed = n_xhard.div_ceil(2);
    let n_dungeon = n_xhard.saturating_sub(n_cursed);

    let mut tail = Vec::with_capacity(count.saturating_sub(1));
    tail.extend(std::iter::repeat_n(NurseryAct::EarlyGame, n_early));
    tail.extend(std::iter::repeat_n(
        NurseryAct::MainGame,
        n_main.saturating_sub(1),
    ));
    tail.extend(std::iter::repeat_n(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        n_cursed,
    ));
    tail.extend(std::iter::repeat_n(
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
        n_dungeon,
    ));

    let anchor = if n_main > 0 {
        NurseryAct::MainGame
    } else {
        tail.pop().unwrap_or(NurseryAct::MainGame)
    };

    Just(tail)
        .prop_shuffle()
        .prop_map(move |mut rest| {
            rest.insert(0, anchor);
            rest
        })
        .boxed()
}

/// Deterministic `35% EarlyGame / 50% MainGame / 15% XHard` calibration act schedule drawn
/// directly from [`arb_calibration_act_deck`].
#[must_use]
fn stratified_calibration_act_schedule(count: usize, seed: u64) -> Vec<NurseryAct> {
    let mut runner = seeded_test_runner(seed ^ 0xAC70_0000);
    draw_strategy(&mut runner, arb_calibration_act_deck(count))
}

/// Weighted `proptest` strategy (`25% CanonicalApp`, `40% NicheSoftwareOps`, `35% WildGuildAndPhysical`).
pub fn arb_schema_archetype() -> impl Strategy<Value = SchemaArchetype> {
    prop_oneof![
        25 => Just(SchemaArchetype::CanonicalApp),
        40 => Just(SchemaArchetype::NicheSoftwareOps),
        35 => Just(SchemaArchetype::WildGuildAndPhysical),
    ]
}

/// `proptest` combinator generating a shuffled `count`-element [`SchemaArchetype`] deck matching
/// the `25% CanonicalApp / 40% NicheSoftwareOps / 35% WildGuildAndPhysical` curriculum weights.
fn arb_stratified_archetype_deck(count: usize) -> BoxedStrategy<Vec<SchemaArchetype>> {
    if count == 0 {
        return Just(Vec::new()).boxed();
    }
    if count == 1 {
        return arb_schema_archetype().prop_map(|a| vec![a]).boxed();
    }

    let n_canonical = (count * 25 + 50) / 100;
    let n_niche = ((count * 40 + 50) / 100).min(count.saturating_sub(n_canonical));
    let n_wild = count.saturating_sub(n_canonical + n_niche);

    let mut raw = Vec::with_capacity(count);
    raw.extend(std::iter::repeat_n(SchemaArchetype::CanonicalApp, n_canonical));
    raw.extend(std::iter::repeat_n(SchemaArchetype::NicheSoftwareOps, n_niche));
    raw.extend(std::iter::repeat_n(
        SchemaArchetype::WildGuildAndPhysical,
        n_wild,
    ));

    Just(raw).prop_shuffle().boxed()
}

/// Deterministic `count`-world [`SchemaArchetype`] schedule drawn from [`arb_stratified_archetype_deck`].
#[must_use]
fn stratified_archetype_schedule(count: usize, seed: u64) -> Vec<SchemaArchetype> {
    let mut runner = seeded_test_runner(seed ^ 0x51A7_0000);
    draw_strategy(&mut runner, arb_stratified_archetype_deck(count))
}
