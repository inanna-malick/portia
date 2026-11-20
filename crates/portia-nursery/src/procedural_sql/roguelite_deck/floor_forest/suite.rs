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
    eval_archetype_base_offsets, permuted_eval_archetype_slot, world_spec_for_act,
};
use crate::procedural_sql::roguelite_deck::acts::{NurseryAct, XHardFlavor};
use crate::procedural_sql::roguelite_deck::archetypes::{
    stratified_archetype_schedule, SchemaArchetype,
};
use crate::procedural_sql::roguelite_deck::modifiers::{SchemaVisibility, SessionAccessMode};
use crate::procedural_sql::roguelite_deck::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::schema::{ProceduralSqlWorld, QuotingStyle, RelationalTopology};
use crate::procedural_sql::tasks::{
    BranchTaskKind, DmlOperationKind, ReadSelectShape, WriteApprovalPolicy,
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
            vec![full[occ_idx % 2].clone()]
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

fn build_stratified_session_languages(
    act: NurseryAct,
    session_count: usize,
    domain_perm_seed: u64,
    seed: u64,
) -> Vec<ScenarioLanguage> {
    if session_count == 0 {
        return Vec::new();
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

    let non_en_langs: Vec<ScenarioLanguage> = match act {
        NurseryAct::EarlyGame => {
            let want = ((session_count * 30 + 50) / 100).min(session_count);
            (0..want).map(|i| local_perm[i % 7]).collect()
        }
        NurseryAct::MainGame => {
            let want = if session_count >= 14 {
                ((session_count * 35) / 100).max(7).min(session_count)
            } else {
                ((session_count * 30 + 50) / 100).min(session_count)
            };
            (0..want).map(|i| local_perm[i % 7]).collect()
        }
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => {
            if (4..=6).contains(&session_count) {
                shared_xh_perm[0..3.min(session_count)].to_vec()
            } else {
                let want = ((session_count * 35 + 50) / 100).min(session_count);
                (0..want).map(|i| shared_xh_perm[i % 7]).collect()
            }
        }
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
            if (4..=6).contains(&session_count) {
                shared_xh_perm[3..(3 + 4.min(session_count)).min(7)].to_vec()
            } else {
                let want = ((session_count * 30 + 50) / 100).min(session_count);
                (0..want).map(|i| shared_xh_perm[(3 + i) % 7]).collect()
            }
        }
    };

    let mut deck = Vec::with_capacity(session_count);
    deck.extend(non_en_langs);
    while deck.len() < session_count {
        deck.push(ScenarioLanguage::English);
    }
    draw_strategy(&mut runner, Just(deck).prop_shuffle())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_act_eval_suite_impl(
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
            world_spec_for_act(
                WorldPartition::HeldOutEval,
                act,
                archetype,
                arch_slot,
                world_idx,
                seed,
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

    let sessions_per_floor: Vec<usize> = (0..world_count)
        .map(|_| match act {
            NurseryAct::EarlyGame | NurseryAct::MainGame => 2,
            NurseryAct::XHard(_) => 1,
        })
        .collect();
    let total_sessions: usize = sessions_per_floor.iter().sum();
    let lang_deck = build_stratified_session_languages(act, total_sessions, domain_perm_seed, seed);

    // Build stratified session-level overrides (`language`, `ReadOnly`, `BlindDomainConcepts`):
    let mut floor_overrides: Vec<Vec<SessionSlotOverride>> = sessions_per_floor
        .iter()
        .map(|&n| vec![SessionSlotOverride::default(); n])
        .collect();
    let mut l_cur = 0usize;
    for slots in &mut floor_overrides {
        for ov in slots.iter_mut() {
            ov.language = Some(lang_deck[l_cur % lang_deck.len()]);
            l_cur += 1;
        }
    }

    // Stratified `SessionAccessMode::ReadOnly` (`0` interference w/ paired or detective ReadWrite anchors):
    match act {
        NurseryAct::EarlyGame => {}
        NurseryAct::MainGame => {
            let mut sec_worlds: Vec<usize> = (0..full_worlds)
                .filter(|&w| floor_overrides[w].len() >= 2)
                .collect();
            sec_worlds = draw_strategy(
                &mut seeded_test_runner(mix64(seed, 0x2EAD_0417 ^ act_salt)),
                Just(sec_worlds).prop_shuffle(),
            );
            for &w in sec_worlds.iter().take(2.min(sec_worlds.len())) {
                floor_overrides[w][1].access_mode = Some(SessionAccessMode::ReadOnly);
            }
        }
        NurseryAct::XHard(_) => {
            let mut ro_candidates: Vec<usize> = (0..full_worlds)
                .filter(|&w| Some(w) != paired_floor && Some(w) != other_detective_floor)
                .collect();
            ro_candidates = draw_strategy(
                &mut seeded_test_runner(mix64(seed, 0x2EAD_0417 ^ act_salt)),
                Just(ro_candidates).prop_shuffle(),
            );
            if let Some(&w) = ro_candidates.first() {
                floor_overrides[w][0].access_mode = Some(SessionAccessMode::ReadOnly);
            }
        }
    }

    // Stratified `SchemaVisibility`: `CursedEnterprise` -> `20%` (`6/30` = 1 connected 6-node floor),
    // `MechanicalDungeon` & `EarlyGame` -> `0%`, `MainGame` -> `~20%` (`~16/80` nodes).
    for (w, spec) in specs.iter().enumerate() {
        for ov in &mut floor_overrides[w] {
            ov.visibility = Some(visibility.unwrap_or(SchemaVisibility::NamedIdentifiers));
            if spec.quoting == QuotingStyle::OpaqueGibberish {
                ov.visibility = Some(SchemaVisibility::NamedIdentifiers);
            }
        }
    }
    if visibility.is_none() {
        let mut blind_rng = seeded_test_runner(mix64(seed, 0xB114_D5E7 ^ act_salt));
        match act {
            NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {}
            NurseryAct::XHard(XHardFlavor::CursedEnterprise) => {
                let eligible: Vec<usize> = (0..world_count)
                    .filter(|&w| specs[w].quoting != QuotingStyle::OpaqueGibberish)
                    .collect();
                let shuffled = draw_strategy(&mut blind_rng, Just(eligible).prop_shuffle());
                if let Some(&w0) = shuffled.first() {
                    floor_overrides[w0][0].visibility = Some(SchemaVisibility::BlindDomainConcepts);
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
        let occ = topo_occ[t_slot];
        topo_occ[t_slot] += 1;

        let is_ro_primary = sess_ov
            .first()
            .is_some_and(|ov| ov.access_mode == Some(SessionAccessMode::ReadOnly));
        let anchor = if act == NurseryAct::EarlyGame || node_budget < per_world || is_ro_primary {
            FloorAnchorPlan::Weighted
        } else if paired_floor == Some(world_idx) {
            FloorAnchorPlan::PairedClusters
        } else if other_detective_floor == Some(world_idx) {
            FloorAnchorPlan::DetectivePair
        } else {
            let cards = light_signature_deck(spec.topology, occ, mix64(seed, act_salt));
            if cards.is_empty() {
                FloorAnchorPlan::Weighted
            } else {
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
