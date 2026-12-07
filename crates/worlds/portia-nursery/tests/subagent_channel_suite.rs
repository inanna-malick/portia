//! End-to-end `H = 0` verification and `proptest` suite for `InteractionChannel::SubagentIpc`
//! (`LLM <-> LLM` orchestrating parent agent -> SQL subagent delegation channel).

use std::collections::BTreeSet;

use portia_nursery::procedural_sql::{
    build_three_act_eval_portfolio_for_channel, calibration_corpus_for_channel,
    evaluate_node_submission, replay_lineage_on_live_driver, write_node_pre_state_sqlite_file,
    BranchTreeConfig, ClientVisibleSession, InteractionChannel, NodeEvalVerdict, NodeSubmission,
    NurseryAct, ScenarioLanguage, SessionEnvelope, SqlPromptLexemeScanner, TraceSteps,
    WorldPartition, XHardFlavor,
};
use proptest::prelude::*;

#[test]
fn subagent_standard_worlds_preserve_all_216_physical_turns() {
    use portia_nursery::procedural_sql::{OperationalWorldPurpose, StoryBeat};
    let portfolio = build_three_act_eval_portfolio_for_channel(
        InteractionChannel::SubagentIpc,
        0x50BA_6E77_2026,
        None,
        portia_nursery::EntityNameStyle::RealisticCorporate,
    );
    assert_eq!(portfolio.len(), 72);
    for tree in portfolio {
        assert_eq!(
            tree.world.operational().purpose,
            OperationalWorldPurpose::Standard
        );
        assert_eq!(tree.nodes.len(), 3);
        for (beat, node) in StoryBeat::ALL.into_iter().zip(&tree.nodes) {
            assert_eq!(node.scenario.beat, beat);
            assert_eq!(node.session.channel, InteractionChannel::SubagentIpc);
            assert_eq!(node.language(), ScenarioLanguage::English);
            assert!(node.session.actor.actor_traits.is_empty());
            SqlPromptLexemeScanner::verify_prompt_contract(
                &node.prompt_contract,
                &node.user_prompt,
            )
            .unwrap();
        }
    }
}

#[test]
fn subagent_calibration_pairs_are_distinct_from_scored_worlds() {
    use portia_nursery::procedural_sql::OperationalWorldPurpose;
    let corpus = calibration_corpus_for_channel(
        InteractionChannel::SubagentIpc,
        None,
        24,
        0xCA11_50BA,
        None,
        portia_nursery::EntityNameStyle::RealisticCorporate,
    );
    assert!(corpus.len() > 24);
    let mut ids = BTreeSet::new();
    for tree in corpus {
        let world = tree.world.operational();
        assert_eq!(world.purpose, OperationalWorldPurpose::Calibration);
        assert_eq!(world.partition, WorldPartition::CalibrationTrain);
        assert!(ids.insert(tree.tree_id));
        assert!(tree
            .nodes
            .iter()
            .all(|n| n.session.channel == InteractionChannel::SubagentIpc));
    }
}

#[test]
fn channel_serde_defaults_and_client_visible_session_wire_preserve_colleague_parity() {
    let legacy_session_json = r#"{
        "actor": {
            "language": "en",
            "persona": "direct_engineer",
            "schema_visibility": "named_identifiers",
            "actor_traits": []
        },
        "access_mode": "read_write"
    }"#;
    let decoded: SessionEnvelope = serde_json::from_str(legacy_session_json).unwrap();
    assert_eq!(decoded.channel, InteractionChannel::HumanColleague);

    let colleague_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: InteractionChannel::HumanColleague,
        scale_band: None,
        episode_index: 0,
        seed: 42,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        blind_schema: false,
        ..Default::default()
    }
    .materialize();
    let subagent_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: InteractionChannel::SubagentIpc,
        scale_band: None,
        episode_index: 0,
        seed: 42,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        blind_schema: false,
        ..Default::default()
    }
    .materialize();

    let tmp = tempfile::tempdir().unwrap();
    let c_pre = tmp.path().join("c_pre.sqlite");
    write_node_pre_state_sqlite_file(&colleague_tree.world, &colleague_tree.nodes[0], &c_pre)
        .unwrap();
    let c_vis = ClientVisibleSession::capture(
        &colleague_tree.world,
        &colleague_tree.nodes[0],
        &[],
        (&portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&c_pre), &portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&c_pre)),
        &[],
    )
    .unwrap();
    let c_raw = serde_json::to_value(&c_vis).unwrap();
    assert!(
        c_raw.get("channel").is_none(),
        "HumanColleague ClientVisibleSession must omit `channel` to preserve v4 digests: {c_raw}"
    );

    let s_pre = tmp.path().join("s_pre.sqlite");
    write_node_pre_state_sqlite_file(&subagent_tree.world, &subagent_tree.nodes[0], &s_pre)
        .unwrap();
    let s_vis = ClientVisibleSession::capture(
        &subagent_tree.world,
        &subagent_tree.nodes[0],
        &[],
        (&portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&s_pre), &portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&s_pre)),
        &[],
    )
    .unwrap();
    let s_raw = serde_json::to_value(&s_vis).unwrap();
    assert_eq!(
        s_raw.get("channel").and_then(|v| v.as_str()),
        Some("subagent_ipc")
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_subagent_ipc_branch_trees_and_sessions_uphold_invariants(
        ep_idx in 0usize..12,
        seed in any::<u64>(),
        blind_schema in any::<bool>(),
        act in prop_oneof![
            Just(NurseryAct::EarlyGame),
            Just(NurseryAct::MainGame),
            Just(NurseryAct::XHard(XHardFlavor::CursedEnterprise)),
            Just(NurseryAct::XHard(XHardFlavor::MechanicalDungeon)),
        ],
    ) {
        let tree = BranchTreeConfig {
            partition: WorldPartition::HeldOutEval,
            channel: InteractionChannel::SubagentIpc,
            scale_band: None,
            episode_index: ep_idx + (act.slug().len() % 3),
            seed,
            branch_factor: 2,
            max_depth: 2,
            max_total_nodes: 5,
            blind_schema,
            ..Default::default()
        }
        .materialize();

        prop_assert_eq!(tree.channel, InteractionChannel::SubagentIpc);
        for node in &tree.nodes {
            prop_assert_eq!(node.session.channel, InteractionChannel::SubagentIpc);
            prop_assert_eq!(node.language(), ScenarioLanguage::English);
            prop_assert!(!matches!(node.oracle, portia_nursery::NodeOracleSpec::ChitchatAsk));
            prop_assert!(node.session.actor.actor_traits.is_empty());
            prop_assert!(node.turn_hazards.is_empty());
            prop_assert_eq!(node.scenario.arc, tree.world.operational().story_arc());
            prop_assert!(
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &node.prompt_contract,
                    &node.user_prompt
                )
                .is_ok()
            );
            let replay = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: TraceSteps::Recorded(&replay.observed_steps),
                    pre_state: None,
                    post_state: None,
                },
            );
            prop_assert_eq!(verdict, NodeEvalVerdict::Perfect);
        }
    }
}
