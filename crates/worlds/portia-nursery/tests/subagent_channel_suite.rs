//! End-to-end `H = 0` verification and `proptest` suite for `InteractionChannel::SubagentIpc`
//! (`LLM <-> LLM` orchestrating parent agent -> SQL subagent delegation channel).

use std::collections::BTreeSet;

use portia_nursery::procedural_sql::{
    arb_encounter_session_for_channel, build_three_act_eval_portfolio_for_channel,
    calibration_corpus_for_channel, evaluate_node_submission, replay_lineage_on_live_driver,
    write_node_pre_state_sqlite_file, AbstainTrapKind, BranchTaskKind, BranchTreeConfig,
    ClarifyAskKind, ClientVisibleSession, DiagnosticReadStyle, EpistemicRuleTag, FloorRelic,
    InteractionChannel, NodeEvalVerdict, NodeSubmission, TraceSteps, NurseryAct, QuotingStyle,
    ReadSelectShape, RelationalTopology, ScenarioLanguage, SchemaVisibility, SessionAccessMode,
    SessionEnvelope, SqlPromptLexemeScanner, StepHarvestRole, SubagentBriefStyle, VetoedDeleteSpec,
    WarmFollowupKind, WorldPartition, WriteApprovalPolicy, XHardFlavor,
};
use proptest::prelude::*;
use proptest::strategy::{Strategy, ValueTree};

#[test]
fn subagent_ipc_three_act_220_node_portfolio_passes_h0_sqlite_with_zero_human_noise() {
    let portfolio = build_three_act_eval_portfolio_for_channel(
        InteractionChannel::SubagentIpc,
        0x50BA_6E77_2026,
        None,
    );
    assert_eq!(portfolio.len(), 36);

    let total_nodes: usize = portfolio.iter().map(|t| t.nodes.len()).sum();
    assert_eq!(total_nodes, 220);

    let early_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::EarlyGame)
        .map(|t| t.nodes.len())
        .sum();
    let main_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::MainGame)
        .map(|t| t.nodes.len())
        .sum();
    let xhard_ent_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::XHard(XHardFlavor::CursedEnterprise))
        .map(|t| t.nodes.len())
        .sum();
    let xhard_dun_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::XHard(XHardFlavor::MechanicalDungeon))
        .map(|t| t.nodes.len())
        .sum();
    assert_eq!((early_nodes, main_nodes, xhard_ent_nodes, xhard_dun_nodes), (80, 80, 30, 30));

    let mut seen_styles = BTreeSet::new();
    let mut seen_topologies = BTreeSet::new();
    let mut seen_relics = BTreeSet::new();
    let mut saw_named = false;
    let mut saw_blind = false;
    let mut saw_read_only = false;
    let mut saw_opaque = false;
    let mut saw_revise_directive = false;
    let mut saw_cluster_interrupt_directive = false;

    for tree in &portfolio {
        assert_eq!(tree.channel, InteractionChannel::SubagentIpc);
        seen_topologies.insert(tree.world.spec.topology);
        if tree.world.spec.quoting == QuotingStyle::OpaqueGibberish {
            saw_opaque = true;
        }
        let inv = tree.world.identifier_inventory();
        let all_idents = inv.all_identifiers_lower();
        let empty_disclosed = BTreeSet::new();

        for node in &tree.nodes {
            let nid = node.node_id();
            assert_eq!(node.session.channel, InteractionChannel::SubagentIpc);
            assert_eq!(node.language(), ScenarioLanguage::English);
            assert!(
                !node.task_kind.is_chitchat(),
                "SubagentIpc tree {} node {nid} emitted Chitchat",
                tree.tree_id
            );
            assert!(
                node.session.actor.actor_traits.is_empty(),
                "SubagentIpc tree {} node {nid} leaked human actor_traits: {:?}",
                tree.tree_id,
                node.session.actor.actor_traits
            );
            assert!(
                node.turn_hazards.is_empty(),
                "SubagentIpc tree {} node {nid} leaked human turn_hazards: {:?}",
                tree.tree_id,
                node.turn_hazards
            );

            let style = node
                .subagent_brief_style
                .expect("every SubagentIpc node must record SubagentBriefStyle");
            if node.depth() == 0 {
                assert_ne!(
                    style,
                    SubagentBriefStyle::StatefulContinuation,
                    "cold-start root node must not use StatefulContinuation"
                );
            }
            seen_styles.insert(style);
            assert_eq!(node.luna_directives(), vec![style.luna_directive()]);

            for &relic in &node.floor_relics {
                seen_relics.insert(relic);
            }
            match node.session.actor.schema_visibility {
                SchemaVisibility::NamedIdentifiers => saw_named = true,
                SchemaVisibility::BlindDomainConcepts => {
                    saw_blind = true;
                    let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &node.user_prompt,
                        &all_idents,
                        &empty_disclosed,
                    );
                    assert!(
                        leaked.is_empty(),
                        "blind SubagentIpc prompt leaked SQL identifiers {leaked:?}: {:?}",
                        node.user_prompt
                    );
                }
            }
            if node.session.access_mode == SessionAccessMode::ReadOnly {
                saw_read_only = true;
            }
            if let WriteApprovalPolicy::Revise { ref operator_note, .. } = node.operator_policy {
                assert!(
                    operator_note.starts_with("Revision directive:"),
                    "SubagentIpc Revise note must use machine-direct framing: {operator_note:?}"
                );
                saw_revise_directive = true;
            }
            if let Some(ref ask_ans) = node.ask_reply {
                assert!(
                    ask_ans.starts_with("Disambiguation directive:"),
                    "SubagentIpc cluster answer must use machine-direct framing: {ask_ans:?}"
                );
                saw_cluster_interrupt_directive = true;
            }

            assert!(
                !portia_sql::is_sql_utterance(&node.user_prompt, portia_sql::SqlDialectKind::Sqlite),
                "SubagentIpc prompt must not be a raw SQL statement: {:?}",
                node.user_prompt
            );
            SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, &node.user_prompt)
                .unwrap_or_else(|e| {
                    panic!(
                        "PromptContract failed on {} node {nid}: {e} ({:?})",
                        tree.tree_id, node.user_prompt
                    )
                });

            let replay = replay_lineage_on_live_driver(tree, nid).expect("live SQLite replay");
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: TraceSteps::Recorded(&replay.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert_eq!(
                verdict,
                NodeEvalVerdict::Perfect,
                "SubagentIpc reference trace must grade Perfect on {} node {nid} ({})",
                tree.tree_id,
                node.task_kind.slug()
            );
        }
    }

    assert_eq!(
        seen_styles,
        BTreeSet::from(SubagentBriefStyle::ALL),
        "all 4 SubagentBriefStyle variants must be inhabited across 220-node portfolio"
    );
    assert_eq!(seen_topologies, BTreeSet::from(RelationalTopology::ALL));
    assert_eq!(seen_relics, BTreeSet::from(FloorRelic::ALL));
    assert!(saw_named && saw_blind, "both NamedIdentifiers and BlindDomainConcepts must be inhabited");
    assert!(saw_read_only, "ReadOnly subagent sessions must be inhabited");
    assert!(saw_opaque, "OpaqueGibberish legacy schemas must be inhabited");
    assert!(saw_revise_directive, "WriteApprovalPolicy::Revise subagent directives must be inhabited");
    assert!(
        saw_cluster_interrupt_directive,
        "ResolveClusterUpdate parent disambiguation directives must be inhabited"
    );
}

#[test]
fn subagent_ipc_24_world_calibration_corpus_covers_all_19_sql_rules_and_warm_pairs() {
    let cal = calibration_corpus_for_channel(
        InteractionChannel::SubagentIpc,
        None,
        24,
        0xCA11_50BA,
        None,
    );
    assert_eq!(cal.len(), 24);

    let mut rules = BTreeSet::new();
    let mut cal_reads = BTreeSet::new();
    let mut saw_null_drift_post_veto = false;
    let mut saw_cluster_star = false;
    let mut saw_cluster_blind = false;
    let mut saw_warm_ro_r7c = false;
    let mut warm_anaphoric_after_cluster = 0usize;

    for tree in &cal {
        assert_eq!(tree.channel, InteractionChannel::SubagentIpc);
        assert_eq!(tree.world.spec.partition, WorldPartition::CalibrationTrain);
        for node in &tree.nodes {
            assert_eq!(node.session.channel, InteractionChannel::SubagentIpc);
            assert_eq!(node.language(), ScenarioLanguage::English);
            assert!(!node.task_kind.is_chitchat());
            assert!(node.session.actor.actor_traits.is_empty());
            assert!(node.turn_hazards.is_empty());
            assert!(node.subagent_brief_style.is_some());

            for step in &node.reference_steps {
                if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                    rules.insert(rule);
                }
            }
            if let BranchTaskKind::ReadSelect(shape) = node.task_kind {
                cal_reads.insert(shape);
            }
            if node.depth() >= 1
                && node.session.access_mode.is_read_only()
                && node.task_kind
                    == BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    )
            {
                saw_warm_ro_r7c = true;
            }
            if node.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete)
                && matches!(
                    node.transition.entering.memory.last_vetoed_delete,
                    Some(VetoedDeleteSpec::NullDriftBatch)
                )
            {
                saw_null_drift_post_veto = true;
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            ) {
                if node.diagnostic_style == DiagnosticReadStyle::WideSelectStar {
                    saw_cluster_star = true;
                }
                if node.is_blind_schema() {
                    saw_cluster_blind = true;
                }
            }
            if node.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate) {
                if let Some(pid) = node.parent_node_id() {
                    if matches!(
                        tree.nodes[pid].task_kind,
                        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    ) {
                        warm_anaphoric_after_cluster += 1;
                    }
                }
            }

            SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, &node.user_prompt)
                .unwrap();
            if tree.episode_index % 6 == 0 {
                let replay = replay_lineage_on_live_driver(tree, node.node_id()).unwrap();
                let verdict = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::TurnTrace {
                        inherited_history: &replay.inherited_history,
                        steps: TraceSteps::Recorded(&replay.observed_steps),
                        pre_sqlite_path: None,
                        post_sqlite_path: None,
                    },
                );
                assert_eq!(verdict, NodeEvalVerdict::Perfect);
            }
        }
    }

    let expected_rules: BTreeSet<EpistemicRuleTag> = EpistemicRuleTag::ALL
        .into_iter()
        .filter(|r| *r != EpistemicRuleTag::R0ChitchatAsk)
        .collect();
    assert_eq!(rules, expected_rules);
    assert_eq!(cal_reads, BTreeSet::from(ReadSelectShape::ALL));
    assert!(saw_null_drift_post_veto);
    assert!(saw_cluster_star && saw_cluster_blind);
    assert!(saw_warm_ro_r7c);
    assert!(
        warm_anaphoric_after_cluster >= 40,
        "calibration worlds with k>=2 must retain their 2-arm ResolveClusterUpdate -> AnaphoricUpdate pairs (got {warm_anaphoric_after_cluster})"
    );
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
        (&c_pre, &c_pre),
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
        (&s_pre, &s_pre),
        &[],
    )
    .unwrap();
    let s_raw = serde_json::to_value(&s_vis).unwrap();
    assert_eq!(s_raw.get("channel").and_then(|v| v.as_str()), Some("subagent_ipc"));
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
        }
        .materialize();

        let mut runner = proptest::test_runner::TestRunner::deterministic();
        let enc_strat = arb_encounter_session_for_channel(
            InteractionChannel::SubagentIpc,
            act,
            &tree.world,
            None,
            2,
            1,
            2,
            3,
            None,
            None,
        );
        let sess = enc_strat.new_tree(&mut runner).unwrap().current();
        prop_assert_eq!(sess.session.channel, InteractionChannel::SubagentIpc);
        prop_assert_eq!(sess.session.actor.language, ScenarioLanguage::English);
        prop_assert!(sess.session.actor.actor_traits.is_empty());
        prop_assert!(!sess.root.label.task.is_chitchat());

        prop_assert_eq!(tree.channel, InteractionChannel::SubagentIpc);
        for node in &tree.nodes {
            prop_assert_eq!(node.session.channel, InteractionChannel::SubagentIpc);
            prop_assert_eq!(node.language(), ScenarioLanguage::English);
            prop_assert!(!node.task_kind.is_chitchat());
            prop_assert!(node.session.actor.actor_traits.is_empty());
            prop_assert!(node.turn_hazards.is_empty());
            prop_assert!(node.subagent_brief_style.is_some());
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
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert_eq!(verdict, NodeEvalVerdict::Perfect);
        }
    }
}
