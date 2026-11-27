//! Stratified 3-Act evaluation suite builder (`build_act_eval_suite_impl`):
//! - Stratified 8-language non-English decks covering all 7 non-English languages in `EarlyGame`,
//!   `MainGame`, AND `XHard` (`~70% English / ~30% non-English`).
//! - Stratified `SessionAccessMode::ReadOnly` sessions (`R7c`) in `MainGame` & `XHard`.
//! - Stratified `BlindDomainConcepts` (`~26.7%` on `CursedEnterprise`, `0%` on `MechanicalDungeon`).

use std::collections::BTreeSet;

use proptest::prelude::*;

use super::{
    arb_floor_forest_with_anchors, materialize_session_forest_on_world, FloorAnchorPlan,
    ForestTraversalOrder, SessionSlotOverride,
};
use crate::partition::ScenarioLanguage;
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::roguelite_deck::act_worlds::{
    eval_archetype_base_offsets, permuted_eval_archetype_slot, world_spec_for_act_with_visibility,
};
use crate::procedural_sql::roguelite_deck::acts::{NurseryAct, XHardFlavor};
use crate::procedural_sql::roguelite_deck::archetypes::{
    stratified_archetype_schedule, SchemaArchetype,
};
use crate::procedural_sql::roguelite_deck::modifiers::{
    ActorChannelCard, InteractionChannel, SchemaVisibility, SessionAccessMode,
};
use crate::procedural_sql::roguelite_deck::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::schema::{
    PkStorageKind, ProceduralSqlWorld, QuotingStyle, RelationalTopology,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, ReadSelectShape, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::ScenarioBranchTree;

const NON_ENGLISH_LANGUAGES: [ScenarioLanguage; 7] = [
    ScenarioLanguage::Chinese,
    ScenarioLanguage::Spanish,
    ScenarioLanguage::Japanese,
    ScenarioLanguage::Russian,
    ScenarioLanguage::German,
    ScenarioLanguage::French,
    ScenarioLanguage::Indonesian,
];

fn light_signature_deck(
    topology: RelationalTopology,
    occ_idx: usize,
    seed: u64,
) -> Vec<BranchTaskKind> {
    use BranchTaskKind::ReadSelect;
    use DmlOperationKind as Op;
    use ReadSelectShape as Read;
    let write = |op| BranchTaskKind::CommitDml {
        op,
        approval: WriteApprovalPolicy::Approve,
    };
    let mut runner = seeded_test_runner(mix64(seed, hash_topo(topology)));
    match topology {
        RelationalTopology::ManyToManyJunction => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::JunctionNoActiveLinks),
                    write(Op::InsertJunctionLink),
                    ReadSelect(Read::JunctionWeightRollup),
                    write(Op::UnlinkDeprecatedMapping),
                ])
                .prop_shuffle(),
            );
            let start = (occ_idx * 2) % 4;
            vec![full[start].clone(), full[(start + 1) % 4].clone()]
        }
        RelationalTopology::BaseTablesWithSummaryView => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::SummaryViewRollup),
                    write(Op::ReconcileSummaryDrift),
                ])
                .prop_shuffle(),
            );
            vec![full[occ_idx % 2].clone()]
        }
        RelationalTopology::SoftDeleteAndAuditTrail => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::ActiveGroupMembers),
                    write(Op::UpdateActiveGroup),
                    write(Op::SoftArchive),
                ])
                .prop_shuffle(),
            );
            if occ_idx.is_multiple_of(2) {
                vec![full[0].clone(), full[1].clone()]
            } else {
                vec![full[2].clone()]
            }
        }
        RelationalTopology::ThreeTableHierarchy => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::ThreeTableJoin),
                    ReadSelect(Read::LeftJoinEmptyChild),
                ])
                .prop_shuffle(),
            );
            let _ = occ_idx;
            full
        }
        RelationalTopology::SingleEntity | RelationalTopology::ParentChildOneToMany => Vec::new(),
    }
}

const fn hash_topo(t: RelationalTopology) -> u64 {
    match t {
        RelationalTopology::SingleEntity => 0x7090_0001,
        RelationalTopology::ParentChildOneToMany => 0x7090_0002,
        RelationalTopology::ThreeTableHierarchy => 0x7090_0003,
        RelationalTopology::ManyToManyJunction => 0x7090_0004,
        RelationalTopology::BaseTablesWithSummaryView => 0x7090_0005,
        RelationalTopology::SoftDeleteAndAuditTrail => 0x7090_0006,
    }
}

fn assign_stratified_languages(
    act: NurseryAct,
    floor_overrides: &mut [Vec<SessionSlotOverride>],
    full_worlds: usize,
    paired_floor: Option<usize>,
    domain_perm_seed: u64,
    seed: u64,
) {
    let world_count = floor_overrides.len();
    if world_count == 0 {
        return;
    }
    for slots in floor_overrides.iter_mut() {
        for ov in slots.iter_mut() {
            ov.language = Some(ScenarioLanguage::English);
        }
    }

    let mut shared_xh_runner = seeded_test_runner(mix64(domain_perm_seed, 0x88A4_1A46));
    let shared_xh_perm = draw_strategy(
        &mut shared_xh_runner,
        Just(NON_ENGLISH_LANGUAGES.to_vec()).prop_shuffle(),
    );

    let act_salt = match act {
        NurseryAct::EarlyGame => 0x1A46_EA11_u64,
        NurseryAct::MainGame => 0x1A46_AA17_u64,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0x1A46_CE99_u64,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0x1A46_AD99_u64,
    };
    let mut runner = seeded_test_runner(mix64(seed, act_salt));
    let local_perm = draw_strategy(
        &mut runner,
        Just(NON_ENGLISH_LANGUAGES.to_vec()).prop_shuffle(),
    );

    match act {
        NurseryAct::EarlyGame if full_worlds >= 12 => {
            // Node-weighted assignment on `[4, 1]` floors (`56/80 = 70.0%` EN, `2..=4` nodes/non-EN):
            // 5 primary `4`-node sessions (`L0..L4`) + 4 secondary `1`-node sessions (`L5, L5, L6, L6`).
            let prim_worlds =
                draw_strategy(&mut runner, Just((0..full_worlds).collect::<Vec<_>>()).prop_shuffle());
            let sec_worlds =
                draw_strategy(&mut runner, Just((0..full_worlds).collect::<Vec<_>>()).prop_shuffle());
            for (i, &w) in prim_worlds.iter().take(5).enumerate() {
                floor_overrides[w][0].language = Some(local_perm[i]);
            }
            let sec_langs = [local_perm[5], local_perm[5], local_perm[6], local_perm[6]];
            for (&w, lang) in sec_worlds.iter().take(4).zip(sec_langs) {
                if floor_overrides[w].len() >= 2 {
                    floor_overrides[w][1].language = Some(lang);
                }
            }
        }
        NurseryAct::MainGame if full_worlds >= 8 => {
            // Node-weighted assignment on `[5, 3]` non-paired floors (`55/80 = 68.75%` EN, `3..=5` nodes/non-EN):
            // 2 primary `5`-node sessions + 5 secondary `3`-node sessions.
            let non_paired: Vec<usize> = (0..full_worlds)
                .filter(|&w| Some(w) != paired_floor)
                .collect();
            let prim_worlds = draw_strategy(&mut runner, Just(non_paired.clone()).prop_shuffle());
            let sec_worlds = draw_strategy(&mut runner, Just(non_paired).prop_shuffle());
            for (i, &w) in prim_worlds.iter().take(2).enumerate() {
                floor_overrides[w][0].language = Some(local_perm[i]);
            }
            for (i, &w) in sec_worlds.iter().take(5).enumerate() {
                if floor_overrides[w].len() >= 2 {
                    floor_overrides[w][1].language = Some(local_perm[2 + i]);
                }
            }
        }
        NurseryAct::XHard(flavor) if full_worlds >= 4 => {
            // Place non-English on `3`-node non-paired slots (`21/30` EN on Cursed + `20/30` EN on Dungeon = `41/60 = 68.3%` EN).
            let mut three_node_slots: Vec<(usize, usize)> = (0..full_worlds)
                .filter(|&w| Some(w) != paired_floor)
                .flat_map(|w| [(w, 0usize), (w, 1usize)])
                .collect();
            three_node_slots = draw_strategy(&mut runner, Just(three_node_slots).prop_shuffle());
            match flavor {
                XHardFlavor::CursedEnterprise => {
                    for (i, &(w, s)) in three_node_slots.iter().take(3).enumerate() {
                        floor_overrides[w][s].language = Some(shared_xh_perm[i]);
                    }
                }
                XHardFlavor::MechanicalDungeon => {
                    for (i, &(w, s)) in three_node_slots.iter().take(3).enumerate() {
                        floor_overrides[w][s].language = Some(shared_xh_perm[3 + i]);
                    }
                    if let Some(pw) = paired_floor {
                        if floor_overrides[pw].len() >= 2 {
                            floor_overrides[pw][1].language = Some(shared_xh_perm[6]);
                        }
                    } else if let Some(&(w, s)) = three_node_slots.get(3) {
                        floor_overrides[w][s].language = Some(shared_xh_perm[6]);
                    }
                }
            }
        }
        _ => {
            let total_sessions: usize = floor_overrides.iter().map(Vec::len).sum();
            let want = ((total_sessions * 30 + 50) / 100).min(total_sessions);
            let mut deck: Vec<ScenarioLanguage> = (0..want)
                .map(|i| match act {
                    NurseryAct::XHard(XHardFlavor::CursedEnterprise) => shared_xh_perm[i % 7],
                    NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
                        shared_xh_perm[(3 + i) % 7]
                    }
                    NurseryAct::EarlyGame | NurseryAct::MainGame => local_perm[i % 7],
                })
                .collect();
            while deck.len() < total_sessions {
                deck.push(ScenarioLanguage::English);
            }
            let deck = draw_strategy(&mut runner, Just(deck).prop_shuffle());
            let mut cur = 0usize;
            for slots in floor_overrides.iter_mut() {
                for ov in slots.iter_mut() {
                    ov.language = Some(deck[cur % deck.len()]);
                    cur += 1;
                }
            }
        }
    }
}

fn assign_stratified_actor_traits(
    act: NurseryAct,
    floor_overrides: &mut [Vec<SessionSlotOverride>],
    seed: u64,
    act_salt: u64,
) {
    let mut rng = seeded_test_runner(mix64(seed, 0xAC70_74A1 ^ act_salt));
    let coords: Vec<(usize, usize, ScenarioLanguage)> = floor_overrides
        .iter()
        .enumerate()
        .flat_map(|(w, s)| {
            s.iter().enumerate().map(move |(idx, ov)| {
                (w, idx, ov.language.unwrap_or(ScenarioLanguage::English))
            })
        })
        .collect();
    if coords.len() < 8 {
        return;
    }
    let shuffled = draw_strategy(&mut rng, Just(coords).prop_shuffle());

    let take_matching = |used: &mut Vec<(usize, usize)>,
                         pred: &dyn Fn(ScenarioLanguage) -> bool|
     -> Option<(usize, usize, ScenarioLanguage)> {
        for &(w, s, lang) in &shuffled {
            if !used.contains(&(w, s)) && pred(lang) {
                used.push((w, s));
                return Some((w, s, lang));
            }
        }
        None
    };

    match act {
        NurseryAct::EarlyGame => {}
        NurseryAct::MainGame => {
            // Deterministically inhabit all 6 `MAIN_POOL` actor traits across compatible sessions.
            let mut used = Vec::new();
            let deals = [
                ActorChannelCard::TechSpanglishCodeSwitch,
                ActorChannelCard::VoiceToTextHomophones,
                ActorChannelCard::HungoverPhoneThumbs,
                ActorChannelCard::ThreeAmIncidentPanic,
                ActorChannelCard::PastedSlackThread,
                ActorChannelCard::PoliteHedger,
            ];
            for card in deals {
                if let Some((w, s, _)) =
                    take_matching(&mut used, &|lang| card.is_compatible_with_language(lang))
                {
                    floor_overrides[w][s].actor_traits = Some(vec![card]);
                }
            }
        }
        NurseryAct::XHard(flavor) => {
            // Keep every single actor card `<= 25%` (`<= 30%`) and `~40-45%` plain / `MAIN_POOL`.
            let mut used = Vec::new();
            let xhard_deals: &[ActorChannelCard] = match flavor {
                XHardFlavor::CursedEnterprise => &[
                    ActorChannelCard::HostileSlackCrossTalk,
                    ActorChannelCard::HostileSlackCrossTalk,
                    ActorChannelCard::CellPhone2Of3Misspelled,
                    ActorChannelCard::CellPhone2Of3Misspelled,
                    ActorChannelCard::AllCapsExecEscalation,
                    ActorChannelCard::AllCapsExecEscalation,
                ],
                XHardFlavor::MechanicalDungeon => &[
                    ActorChannelCard::CellPhone2Of3Misspelled,
                    ActorChannelCard::CellPhone2Of3Misspelled,
                    ActorChannelCard::AllCapsExecEscalation,
                    ActorChannelCard::AllCapsExecEscalation,
                    ActorChannelCard::CellPhone2Of3Misspelled,
                ],
            };
            for (idx, &card) in xhard_deals.iter().enumerate() {
                if let Some((w, s, lang)) =
                    take_matching(&mut used, &|lang| card.is_compatible_with_language(lang))
                {
                    let mut traits = vec![card];
                    if idx == 0 {
                        let extras: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                            .into_iter()
                            .chain(ActorChannelCard::MAIN_POOL)
                            .filter(|c| {
                                c.is_eligible_in(act)
                                    && c.is_compatible_with_language(lang)
                                    && *c != card
                                    && !c.conflicts_with(card)
                            })
                            .collect();
                        if !extras.is_empty() {
                            let sec = draw_strategy(&mut rng, prop::sample::select(extras));
                            traits.push(sec);
                        }
                    }
                    floor_overrides[w][s].actor_traits = Some(traits);
                }
            }
            // Remaining ~4..5 sessions get `50%` `MAIN_POOL`/`EARLY_POOL` and `50%` plain `Vec::new()`.
            let mut rem_idx = 0usize;
            for &(w, s, lang) in &shuffled {
                if used.contains(&(w, s)) {
                    continue;
                }
                if rem_idx.is_multiple_of(2) {
                    let lower: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                        .into_iter()
                        .chain(ActorChannelCard::MAIN_POOL)
                        .filter(|c| c.is_eligible_in(act) && c.is_compatible_with_language(lang))
                        .collect();
                    let picked = if lower.is_empty() {
                        Vec::new()
                    } else {
                        vec![draw_strategy(&mut rng, prop::sample::select(lower))]
                    };
                    floor_overrides[w][s].actor_traits = Some(picked);
                } else {
                    floor_overrides[w][s].actor_traits = Some(Vec::new());
                }
                rem_idx += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_act_eval_suite_impl(
    channel: InteractionChannel,
    act: NurseryAct,
    target_nodes: usize,
    episode_base: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    let total_target = if target_nodes == 0 {
        act.default_eval_target_nodes()
    } else {
        target_nodes
    };
    let per_world = act.default_nodes_per_world();
    let world_count = total_target.div_ceil(per_world).max(1);
    let archetypes = stratified_archetype_schedule(world_count, seed);
    let mut arch_cursors = if exclude_domains.is_empty() {
        eval_archetype_base_offsets(act)
    } else {
        [0, 0, 0]
    };
    let act_salt = match act {
        NurseryAct::EarlyGame => 0xEA11_u64,
        NurseryAct::MainGame => 0xAA17_u64,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0xCE99_u64,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0xAD99_u64,
    };
    let mut runner = seeded_test_runner(mix64(seed, 0xAC7E_7A10 ^ act_salt));

    let specs: Vec<_> = archetypes
        .into_iter()
        .enumerate()
        .map(|(world_idx, archetype)| {
            let arch_idx = match archetype {
                SchemaArchetype::CanonicalApp => 0,
                SchemaArchetype::NicheSoftwareOps => 1,
                SchemaArchetype::WildGuildAndPhysical => 2,
            };
            let cursor = arch_cursors[arch_idx];
            arch_cursors[arch_idx] += 1;
            let arch_slot = permuted_eval_archetype_slot(
                archetype,
                cursor,
                domain_perm_seed,
                exclude_domains,
            );
            world_spec_for_act_with_visibility(
                WorldPartition::HeldOutEval,
                act,
                archetype,
                arch_slot,
                world_idx,
                seed,
                visibility,
            )
        })
        .collect();

    let full_worlds = total_target / per_world;
    let paired_floor = (act != NurseryAct::EarlyGame)
        .then(|| {
            specs
                .iter()
                .take(full_worlds)
                .enumerate()
                .filter(|(_, spec)| {
                    matches!(
                        spec.topology,
                        RelationalTopology::ParentChildOneToMany
                            | RelationalTopology::ThreeTableHierarchy
                    )
                })
                .max_by_key(|(_, spec)| spec.stress_vector.ambiguity_cluster_cardinality)
                .map(|(idx, _)| idx)
        })
        .flatten();
    let paired_topo = paired_floor.map(|idx| specs[idx].topology);
    let other_detective_floor = paired_topo.and_then(|pt| {
        let want = if pt == RelationalTopology::ParentChildOneToMany {
            RelationalTopology::ThreeTableHierarchy
        } else {
            RelationalTopology::ParentChildOneToMany
        };
        specs
            .iter()
            .take(full_worlds)
            .enumerate()
            .find(|(idx, s)| Some(*idx) != paired_floor && s.topology == want)
            .map(|(idx, _)| idx)
    });

    let mut floor_overrides: Vec<Vec<SessionSlotOverride>> = (0..world_count)
        .map(|_| {
            vec![
                SessionSlotOverride {
                    channel,
                    access_mode: Some(SessionAccessMode::ReadWrite),
                    visibility: Some(visibility.unwrap_or(SchemaVisibility::NamedIdentifiers)),
                    ..SessionSlotOverride::default()
                };
                2
            ]
        })
        .collect();
    if channel.is_subagent() {
        for slots in &mut floor_overrides {
            for ov in slots {
                ov.language = Some(ScenarioLanguage::English);
                ov.actor_traits = Some(Vec::new());
            }
        }
    } else {
        assign_stratified_languages(
            act,
            &mut floor_overrides,
            full_worlds,
            paired_floor,
            domain_perm_seed,
            seed,
        );
        assign_stratified_actor_traits(act, &mut floor_overrides, seed, act_salt);
    }

    // Stratified `SessionAccessMode::ReadOnly` on secondary `slot 1` (`0` interference w/ Session 0 anchors):
    match act {
        NurseryAct::EarlyGame => {
            if !channel.is_subagent() {
                // Guarantee `>= 2` depth-0 `Chitchat` greeting leaves across `EarlyGame` on every seed:
                let mut leaf_worlds: Vec<usize> = (0..full_worlds)
                    .filter(|&w| floor_overrides[w].len() >= 2)
                    .collect();
                leaf_worlds = draw_strategy(
                    &mut seeded_test_runner(mix64(seed, 0xC817_C8A7 ^ act_salt)),
                    Just(leaf_worlds).prop_shuffle(),
                );
                for &w in leaf_worlds.iter().take(2.min(leaf_worlds.len())) {
                    floor_overrides[w][1].secondary_task_anchor =
                        Some(BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat));
                }
            }
        }
        NurseryAct::MainGame => {
            let mut sec_worlds: Vec<usize> = (0..full_worlds)
                .filter(|&w| Some(w) != paired_floor && floor_overrides[w].len() >= 2)
                .collect();
            sec_worlds = draw_strategy(
                &mut seeded_test_runner(mix64(seed, 0x2EAD_0417 ^ act_salt)),
                Just(sec_worlds).prop_shuffle(),
            );
            for &w in sec_worlds.iter().take(2.min(sec_worlds.len())) {
                floor_overrides[w][1].access_mode = Some(SessionAccessMode::ReadOnly);
            }
            // Guarantee `CompositeTwoKeyUpdate` & `SingleKeyUpdate` in `MainGame` on `ReadWrite` secondary slots:
            let mut placed_comp = false;
            let mut placed_single = false;
            for &w in &sec_worlds {
                if floor_overrides[w][1].access_mode == Some(SessionAccessMode::ReadOnly) {
                    continue;
                }
                if !placed_comp && specs[w].pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
                {
                    floor_overrides[w][1].secondary_task_anchor = Some(BranchTaskKind::CommitDml {
                        op: DmlOperationKind::CompositeTwoKeyUpdate,
                        approval: WriteApprovalPolicy::Approve,
                    });
                    placed_comp = true;
                } else if !placed_single
                    && specs[w].pk_storage != PkStorageKind::CompositeTwoColWithoutRowid
                {
                    floor_overrides[w][1].secondary_task_anchor = Some(BranchTaskKind::CommitDml {
                        op: DmlOperationKind::SingleKeyUpdate,
                        approval: WriteApprovalPolicy::Approve,
                    });
                    placed_single = true;
                }
            }
        }
        NurseryAct::XHard(_) => {
            let mut ro_candidates: Vec<usize> = (0..full_worlds)
                .filter(|&w| Some(w) != paired_floor && floor_overrides[w].len() >= 2)
                .collect();
            ro_candidates = draw_strategy(
                &mut seeded_test_runner(mix64(seed, 0x2EAD_0417 ^ act_salt)),
                Just(ro_candidates).prop_shuffle(),
            );
            if let Some(&w) = ro_candidates.first() {
                floor_overrides[w][1].access_mode = Some(SessionAccessMode::ReadOnly);
            }
        }
    }

    // Stratified `SchemaVisibility` when `visibility.is_none()` (explicit `Some(vis)` is NEVER overridden!):
    if visibility.is_none() {
        let mut blind_rng = seeded_test_runner(mix64(seed, 0xB114_D5E7 ^ act_salt));
        match act {
            NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {}
            NurseryAct::XHard(XHardFlavor::CursedEnterprise) => {
                let eligible_slots: Vec<(usize, usize)> = (0..full_worlds)
                    .filter(|&w| {
                        Some(w) != paired_floor && specs[w].quoting != QuotingStyle::OpaqueGibberish
                    })
                    .flat_map(|w| [(w, 0usize), (w, 1usize)])
                    .collect();
                let shuffled = draw_strategy(&mut blind_rng, Just(eligible_slots).prop_shuffle());
                for &(w, s) in shuffled.iter().take(3) {
                    floor_overrides[w][s].visibility = Some(SchemaVisibility::BlindDomainConcepts);
                }
            }
            NurseryAct::MainGame => {
                let all_w: Vec<usize> = (0..world_count)
                    .filter(|&w| specs[w].quoting != QuotingStyle::OpaqueGibberish)
                    .collect();
                let shuffled = draw_strategy(&mut blind_rng, Just(all_w).prop_shuffle());
                for (i, &w) in shuffled.iter().take(4).enumerate() {
                    let s_idx = usize::from(i >= 2 && floor_overrides[w].len() >= 2);
                    floor_overrides[w][s_idx].visibility =
                        Some(SchemaVisibility::BlindDomainConcepts);
                }
            }
        }
    }

    let mut topo_occ = [0usize; 6];
    let mut trees = Vec::with_capacity(world_count);
    for ((world_idx, spec), sess_ov) in specs.into_iter().enumerate().zip(floor_overrides) {
        let node_budget = (total_target - world_idx * per_world).min(per_world);
        let t_slot = match spec.topology {
            RelationalTopology::SingleEntity => 0,
            RelationalTopology::ParentChildOneToMany => 1,
            RelationalTopology::ThreeTableHierarchy => 2,
            RelationalTopology::ManyToManyJunction => 3,
            RelationalTopology::BaseTablesWithSummaryView => 4,
            RelationalTopology::SoftDeleteAndAuditTrail => 5,
        };

        let anchor = if act == NurseryAct::EarlyGame || node_budget < per_world {
            FloorAnchorPlan::Unpaired
        } else if paired_floor == Some(world_idx) {
            FloorAnchorPlan::PairedClusters
        } else if other_detective_floor == Some(world_idx) {
            FloorAnchorPlan::DetectivePair
        } else {
            let occ = topo_occ[t_slot];
            let cards = light_signature_deck(spec.topology, occ, mix64(seed, act_salt));
            if cards.is_empty() {
                FloorAnchorPlan::Unpaired
            } else {
                topo_occ[t_slot] += 1;
                FloorAnchorPlan::LightSignature(cards)
            }
        };

        let world = ProceduralSqlWorld::new(spec);
        let episode_index = episode_base + world_idx;
        let tree_prefix = format!("eval_{}", act.slug());
        let sessions = draw_strategy(
            &mut runner,
            arb_floor_forest_with_anchors(act, &world, node_budget, visibility, anchor, sess_ov),
        );
        let tree = materialize_session_forest_on_world(
            world,
            &sessions,
            episode_index,
            node_budget.max(1),
            &tree_prefix,
            ForestTraversalOrder::EncounterFloor,
        );
        trees.push(tree);
    }

    trees
}
