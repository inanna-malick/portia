use super::*;
use crate::procedural_sql::{
    tasks::causal, BranchNodeCoord, CausalWorldState, DispatchFrontier, NodeWorldState,
    SessionEnvelope, SqlPromptLexemeScanner,
};
use std::collections::BTreeSet;

fn projections() -> Vec<DbProjectionOp> {
    let mut projections = Vec::new();
    for flag in [false, true] {
        for frontier in [
            DispatchFrontier::ShiftComplete,
            DispatchFrontier::IngestLagging,
        ] {
            projections.push(DbProjectionOp::Dispatch {
                frontier,
                observed_miss: flag,
            });
        }
        projections.extend([
            DbProjectionOp::Billing {
                retained_history: flag,
            },
            DbProjectionOp::Cohort {
                unfinished_jobs: flag,
            },
            DbProjectionOp::CohortRollup {
                window_scoped_cap: flag,
            },
            DbProjectionOp::Rollup { retry_fanout: flag },
            DbProjectionOp::Workspace { open_invoice: flag },
        ]);
    }
    projections.extend(
        [
            ReceiptEvidence::LinkedPosted,
            ReceiptEvidence::LinkedMissing,
            ReceiptEvidence::UnlinkedMovement,
            ReceiptEvidence::OffDatabase,
        ]
        .map(|evidence| DbProjectionOp::Receiving { evidence }),
    );
    projections
}

fn operational_node(world: &ProceduralSqlWorld, beat: StoryBeat) -> ScenarioBranchNode {
    let depth = StoryBeat::ALL
        .iter()
        .position(|candidate| *candidate == beat)
        .unwrap();
    let coord = BranchNodeCoord {
        node_id: depth,
        parent_node_id: depth.checked_sub(1),
        depth,
        branch_slot: 0,
    };
    let session = SessionEnvelope::default();
    let entering = NodeWorldState::default();
    match world.operational().unwrap().state.projection {
        DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            causal::tracers::node(world, beat, coord, &session, &entering)
        }
        _ => causal::domains::node(world, beat, coord, &session, &entering),
    }
}

#[test]
fn operational_twins_preserve_every_contract_across_languages_and_projection_branches() {
    use InteractionChannel::{HumanColleague, SubagentIpc};
    use OperationalPromptFlavor::{Plain, ShiftHandoff};

    for partition in WorldPartition::ALL {
        let mut blind_twins = std::collections::HashMap::new();
        for projection in projections() {
            let state = CausalWorldState {
                projection,
                operational_rows: 25.try_into().unwrap(),
            };
            let world = ProceduralSqlWorld::from_causal(partition, 841, state);
            let inventory = world.identifier_inventory().all_identifiers_lower();
            for beat in StoryBeat::ALL {
                let node = operational_node(&world, beat);
                let ipc = render_operational_request(
                    &world,
                    &node,
                    SubagentIpc,
                    ScenarioLanguage::English,
                    Plain,
                )
                .unwrap();
                let canonical = node.canonical_spec.as_deref().unwrap();
                assert_eq!(ipc.canonical_spec, canonical);
                SqlPromptLexemeScanner::verify_prompt_contract(&ipc.prompt_contract, canonical)
                    .unwrap_or_else(|err| {
                        panic!("{projection:?} {beat:?} canonical {canonical}: {err}")
                    });
                let mut translations = BTreeSet::new();
                for lang in ScenarioLanguage::ALL {
                    let plain =
                        render_operational_request(&world, &node, HumanColleague, lang, Plain)
                            .unwrap();
                    assert!(
                        translations.insert(plain.user_prompt.clone()),
                        "{projection:?} {beat:?}: duplicate translation for {lang:?}"
                    );
                    // Before the evidence has been read or the counterparty has clarified,
                    // indistinguishable business requests must have identical surfaces.
                    if beat != StoryBeat::Resolution {
                        let key = (std::mem::discriminant(&projection), beat, lang);
                        if let Some(peer) = blind_twins.insert(key, plain.clone()) {
                            assert_eq!(plain, peer, "hidden projection affected {lang:?} {beat:?}");
                        }
                    }
                    for flavor in [Plain, ShiftHandoff] {
                        let human =
                            render_operational_request(&world, &node, HumanColleague, lang, flavor)
                                .unwrap();
                        assert_eq!(human.prompt_contract, ipc.prompt_contract);
                        assert_eq!(human.canonical_spec, canonical);
                        if flavor == ShiftHandoff {
                            assert_ne!(human.user_prompt, plain.user_prompt);
                        }
                        SqlPromptLexemeScanner::verify_prompt_contract(
                            &human.prompt_contract,
                            &human.user_prompt,
                        )
                        .unwrap_or_else(|err| {
                            panic!(
                                "{projection:?} {beat:?} {lang:?} {}: {err}",
                                human.user_prompt
                            )
                        });
                        let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                            &human.user_prompt,
                            &inventory,
                            &BTreeSet::new(),
                        );
                        assert!(
                            leaked.is_empty(),
                            "{lang:?} {projection:?} {beat:?} leaked {leaked:?}"
                        );
                        let mut localized = node.clone();
                        localized.user_prompt = human.user_prompt;
                        localized.canonical_spec = Some(human.canonical_spec);
                        localized.prompt_contract = human.prompt_contract;
                        let twin = render_operational_request(
                            &world,
                            &localized,
                            SubagentIpc,
                            lang,
                            flavor,
                        )
                        .unwrap();
                        assert_eq!(twin, ipc);
                    }
                }
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &ipc.prompt_contract,
                    &ipc.user_prompt,
                )
                .unwrap();
            }
        }
    }
}
