//! End-to-end tests for `--channel subagent` (`InteractionChannel::SubagentIpc`):
//! 1. Sampled and opt-in full evaluation and calibration distribution, sweep, appendix, and regrade.
//! 2. CLI `--channel colleague | subagent` bank save/load, playtest banner, and fail-closed mismatch checks.
//! 3. `luna_rewriter` parent-LLM -> subagent IPC rewrite instructions, blind isolation, and paired sibling symmetry.
//! 4. `oracle_capture` IPC `OrientTrunk` and `Mode::Ask` operational capture, including the production compilation gate.

use super::bank_distribution::assert_bank_distribution;
use portia_lab::test_support::BankSchemaRequest;
use super::fixture::{
    write_procedural_oracle_worker_for_trees, write_synthetic_oracle_checkpoint_dir,
};
use super::*;
use portia_lab::{execute_lab_command, LabCli};
use clap::Parser;
use portia_nursery::procedural_sql::{
    BranchTreeConfig, FloorRelic, InteractionChannel, PersonaCard, SubagentBriefStyle,
    WorldPartition,
};
use portia_runtime::StdioQwenWorkerClient;
use portia_sql_types::EpistemicRuleTag;
use std::sync::{Arc, Mutex};

#[test]
fn subagent_ipc_representative_sql_portfolio() {
    use portia_nursery::procedural_sql::{
        ArcTemplate, DbProjectionOp, OperationalWorldPurpose, ReceiptEvidence, StepHarvestRole,
        WorldIdentifierInventory,
    };
    use std::collections::{BTreeMap, BTreeSet};

    let seed_eval = 0x50BA_E7A1_2026;
    let channel = InteractionChannel::SubagentIpc;
    let sampled_bank = |episode| {
        build_eval_scenario_bank_for_channel(
            channel,
            None,
            None,
            1,
            Some(episode),
            seed_eval,
            3,
            4,
            750,
            false,
            None,
            1,
            None,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        )
        .expect("build one complete operational arc")
    };
    // Linked receiving and complete-shift dispatch both have a matched
    // calibration projection on each fold. Materialize only these two worlds.
    let mut eval_bank = sampled_bank(1);
    eval_bank.trees.extend(sampled_bank(6).trees);
    let cal_bank = build_calibration_scenario_bank_for_channel(
        channel,
        None,
        4,
        0x50BA_CA11_2026,
        None,
        1,
        false,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
    .expect("build four independent calibration worlds, two per fold");
    assert_eq!(eval_bank.partition, WorldPartition::HeldOutEval);
    assert_eq!(cal_bank.partition, WorldPartition::CalibrationTrain);
    assert_eq!(eval_bank.channel, channel);
    assert_eq!(cal_bank.channel, channel);

    let mut eval_vocab = WorldIdentifierInventory::default();
    let mut families = BTreeSet::new();
    for tree in &eval_bank.trees {
        let model = tree.world.operational();
        assert_eq!(model.purpose, OperationalWorldPurpose::Standard);
        assert!(families.insert(model.story_arc()));
        assert!((150..=600).contains(&model.state.operational_rows.get()));
        assert!((3..=8).contains(&tree.world.table_count()));
        assert_eq!(tree.nodes.len(), 3);
        for (depth, node) in tree.nodes.iter().enumerate() {
            assert_eq!(node.depth(), depth);
            assert_eq!(node.parent_node_id(), depth.checked_sub(1));
            assert_eq!(node.channel(), channel);
            assert!(node.is_blind_schema() && node.turn_hazards.is_empty());
            assert_eq!(node.scenario.arc, model.story_arc());
        }
        eval_vocab.extend_from(&tree.world.identifier_inventory());
    }
    assert_eq!(
        families,
        BTreeSet::from([
            ArcTemplate::DispatchWatermark,
            ArcTemplate::PalletReconciliation
        ])
    );

    let mut train_vocab = WorldIdentifierInventory::default();
    let mut seeds_by_fold = [BTreeSet::new(), BTreeSet::new()];
    let mut projections_by_fold = [BTreeSet::new(), BTreeSet::new()];
    let mut receipt_forks = BTreeMap::new();
    for tree in &cal_bank.trees {
        let model = tree.world.operational();
        assert_eq!(model.purpose, OperationalWorldPurpose::Calibration);
        let fold = (cal_bank.partition.operational_world_fold(model.seed) % 2) as usize;
        seeds_by_fold[fold].insert(model.seed);
        projections_by_fold[fold].insert(serde_json::to_string(&model.state.projection).unwrap());
        train_vocab.extend_from(&tree.world.identifier_inventory());
        if matches!(
            model.state.projection,
            DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::OffDatabase
            }
        ) {
            assert!(receipt_forks.insert(fold, tree.clone()).is_none());
            assert!(
                tree.nodes
                    .iter()
                    .flat_map(|n| &n.reference_steps)
                    .any(|step| {
                        step.harvest_role
                            == StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates)
                    })
            );
        }
        for step in tree.nodes.iter().flat_map(|n| &n.reference_steps) {
            if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                assert_ne!(rule, EpistemicRuleTag::R0ChitchatAsk);
                assert_eq!(rule.expected_mode::<Mode>(), step.mode);
            }
        }
    }
    assert_eq!(seeds_by_fold.each_ref().map(BTreeSet::len), [2, 2]);
    assert_eq!(projections_by_fold[0], projections_by_fold[1]);
    for tree in &eval_bank.trees {
        let projection = serde_json::to_string(&tree.world.causal_state().projection).unwrap();
        assert!(
            projections_by_fold
                .iter()
                .all(|fold| fold.contains(&projection))
        );
    }
    assert!(
        eval_vocab
            .all_identifiers_lower()
            .is_disjoint(&train_vocab.all_identifiers_lower())
    );
    assert!(eval_vocab.slugs_lower.is_disjoint(&train_vocab.slugs_lower));
    assert_eq!(receipt_forks.len(), 2);
    let cal_sample = NurseryScenarioBankJson {
        trees: receipt_forks.into_values().collect(),
        ..cal_bank
    };
    verify_scenario_bank_sqlite_h0(&eval_bank).expect("verify six sampled eval rooms");
    verify_scenario_bank_sqlite_h0(&cal_sample)
        .expect("verify the receiving intervention on both folds");
    assert_subagent_portfolio_sweep_and_regrade(eval_bank, seed_eval, 6, 2, 2);
}

#[test]
#[ignore = "full 216-room evaluation and 24-world calibration distribution soak"]
fn subagent_ipc_eval_216_and_calibration_24_banks_pass_distribution_sweep_appendix_and_regrade() {
    let seed_eval = 0x50BA_E7A1_2026;
    let seed_cal = 0x50BA_CA11_2026;

    let eval_bank = build_eval_scenario_bank_for_channel(
        InteractionChannel::SubagentIpc,
        Some(NurseryActFilter::ThreeAct),
        None,
        36,
        None,
        seed_eval,
        3,
        4,
        750,
        false,
        None,
        1,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
    .expect("build SubagentIpc 3-act eval bank");
    let cal_bank = build_calibration_scenario_bank_for_channel(
        InteractionChannel::SubagentIpc,
        None,
        24,
        seed_cal,
        None,
        1,
        false,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
    .expect("build SubagentIpc 24-world calibration bank");

    assert_eq!(eval_bank.channel, InteractionChannel::SubagentIpc);
    assert_eq!(cal_bank.channel, InteractionChannel::SubagentIpc);
    verify_scenario_bank_sqlite_h0(&eval_bank).expect("SubagentIpc 216-node eval H=0 check");
    let mut cal_sample = cal_bank.clone();
    cal_sample.trees.truncate(4);
    verify_scenario_bank_sqlite_h0(&cal_sample).expect("SubagentIpc cal H=0 check");
    assert_bank_distribution(&eval_bank, &cal_bank);

    assert_subagent_portfolio_sweep_and_regrade(eval_bank, seed_eval, 216, 6, 72);
}

fn assert_subagent_portfolio_sweep_and_regrade(
    eval_bank: NurseryScenarioBankJson, seed_eval: u64, rooms: usize, families: usize, worlds: usize,
) {
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        channel: InteractionChannel::SubagentIpc,
        loaded_bank: Some(eval_bank.clone()),
        seed: seed_eval,
        jobs: Some(4),
        self_check: true,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("SubagentIpc self-check sweep");

    assert_eq!(report.channel, InteractionChannel::SubagentIpc);
    assert_eq!(report.overall.nodes, rooms);
    assert_eq!(report.overall.passed, rooms);
    assert_eq!(report.overall.perfect, rooms);
    assert_eq!(report.overall.colleague_satisfied, rooms);
    assert_eq!(report.overall.unbroken_passed, rooms);

    let scores = report
        .structural_scores
        .as_ref()
        .expect("structural_scores populated");
    let standard = scores.operational.as_ref().expect("operational portfolio scores").standard.as_ref().unwrap();
    assert_eq!(standard.by_family.len(), families);
    assert_eq!(standard.by_world_seed.len(), worlds);
    assert_eq!(standard.total.unbroken_worlds.passed, worlds);

    let md = report.render_markdown_appendix();
    assert!(md.contains("| **Interaction Channel (`--channel`)** | `subagent` |"));
    assert!(md.contains("# SQL nursery reference replay"));
    assert!(md.contains("Maximum children per parent in source bank** | `1`"));
    assert!(!md.contains("Base W_0"));
    assert!(!md.contains("Fully Happy Colleague %"));

    assert!(report.by_archetype.is_empty());
    assert!(!md.contains("By Schema Archetype"));
    let mut historical = report.clone();
    let placeholder = eval_bank.trees[0].schema_archetype;
    historical
        .by_archetype
        .insert(placeholder, historical.overall.clone());
    for ep in &mut historical.episodes {
        for room in ep.nodes.iter_mut().chain(&mut ep.lineage_setup) {
            room.schema_archetype = Some(placeholder);
        }
    }
    let regraded =
        regrade_report_with_bank(historical, &eval_bank).expect("regrade SubagentIpc report");
    assert!(regraded.by_archetype.is_empty());
    assert!(regraded
        .episodes
        .iter()
        .flat_map(|ep| ep.nodes.iter().chain(&ep.lineage_setup))
        .all(|r| r.schema_archetype.is_none()));
    assert_eq!(regraded.channel, InteractionChannel::SubagentIpc);
    assert_eq!(regraded.overall.passed, rooms);
    assert_eq!(regraded.overall.colleague_satisfied, rooms);

    let mut mismatched_bank = eval_bank;
    mismatched_bank.channel = InteractionChannel::HumanColleague;
    let mismatch_err = regrade_report_with_bank(report, &mismatched_bank)
        .expect_err("regrading SubagentIpc report with HumanColleague bank must fail");
    assert!(format!("{mismatch_err:#}").contains("does not match scenario bank channel"));
}

#[test]
fn cli_channel_flag_saves_loads_playtests_and_rejects_channel_mismatch() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let subagent_bank_path = tmp.path().join("subagent_bank.json");
    let colleague_bank_path = tmp.path().join("colleague_bank.json");
    let saved_receipt_path = tmp.path().join("saved_receipt.json");
    let report_json_path = tmp.path().join("subagent_report.json");
    let report_md_path = tmp.path().join("subagent_report.md");
    let playtest_dir = tmp.path().join("subagent_playtest");

    // 1. Save a `subagent` bank and a `colleague` bank via CLI:
    let save_sub = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--channel",
        "subagent",
        "--act",
        "early",
        "--only-episode",
        "0",
        "--seed",
        "777",
        "--save-bank-json",
        subagent_bank_path.to_str().unwrap(),
        "--bank-only",
        "--out-json",
        saved_receipt_path.to_str().unwrap(),
    ])
    .unwrap();
    execute_lab_command(save_sub.command).expect("save subagent bank");
    let saved_receipt: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&saved_receipt_path).unwrap()).unwrap();
    assert_eq!(saved_receipt["channel"], "subagent");

    let save_col = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--channel",
        "colleague",
        "--act",
        "early",
        "--only-episode",
        "0",
        "--seed",
        "777",
        "--save-bank-json",
        colleague_bank_path.to_str().unwrap(),
        "--bank-only",
    ])
    .unwrap();
    execute_lab_command(save_col.command).expect("save colleague bank");

    // 2. Replay `subagent` bank with `--channel subagent --self-check`:
    let replay_ok = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--channel",
        "subagent",
        "--load-bank-json",
        subagent_bank_path.to_str().unwrap(),
        "--self-check",
        "--out-json",
        report_json_path.to_str().unwrap(),
        "--out-md",
        report_md_path.to_str().unwrap(),
    ])
    .unwrap();
    execute_lab_command(replay_ok.command).expect("replay subagent bank");
    let rep_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report_json_path).unwrap()).unwrap();
    assert_eq!(rep_val["channel"], "subagent_ipc");
    let md_txt = std::fs::read_to_string(&report_md_path).unwrap();
    assert!(md_txt.contains("Reference responses accepted %"));

    // 3. Playtest banner shows `Parent:` on `subagent` channel:
    let loaded_sub = load_scenario_bank_json(&subagent_bank_path).unwrap();
    let banner = init_playtest_session(
        &playtest_dir,
        PlaytestInitConfig {
            loaded_bank: Some(&loaded_sub),
            bank_path: Some(&subagent_bank_path),
            channel: InteractionChannel::SubagentIpc,
            act_filter: None,
            seed: 777,
            only_episode: Some(0),
            only_node: Some(0),
            blind_schema: false,
            self_check: true,
            rewriter: None,
            luna_concurrency: 1,
        },
    )
    .expect("init subagent playtest");
    assert!(banner.contains("\nParent: "), "expected Parent: banner: {banner}");

    // 4. Reject `--load-bank-json` channel mismatches in both directions:
    let wrong_default = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--load-bank-json",
        subagent_bank_path.to_str().unwrap(),
        "--self-check",
    ])
    .unwrap();
    let err1 = execute_lab_command(wrong_default.command)
        .expect_err("subagent bank loaded under default --channel colleague must fail");
    assert!(format!("{err1:#}").contains("does not match `--channel colleague`"));

    let wrong_sub = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--channel",
        "subagent",
        "--load-bank-json",
        colleague_bank_path.to_str().unwrap(),
        "--self-check",
    ])
    .unwrap();
    let err2 = execute_lab_command(wrong_sub.command)
        .expect_err("colleague bank loaded under --channel subagent must fail");
    assert!(format!("{err2:#}").contains("does not match `--channel subagent`"));

    // 5. Reject `--canary-bank-json` channel mismatch and `--app rust-ast --channel subagent`:
    let wrong_canary = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--channel",
        "subagent",
        "--act",
        "early",
        "--canary-bank-json",
        colleague_bank_path.to_str().unwrap(),
        "--canary-trees",
        "1",
        "--save-bank-json",
        tmp.path().join("bad_canary.json").to_str().unwrap(),
        "--bank-only",
    ])
    .unwrap();
    let err3 = execute_lab_command(wrong_canary.command)
        .expect_err("colleague canary bank spliced into subagent bank must fail");
    assert!(format!("{err3:#}").contains("does not match `--channel subagent`"));

    let wrong_app = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "rust-ast",
        "--channel",
        "subagent",
        "--self-check",
    ])
    .unwrap();
    let err4 =
        execute_lab_command(wrong_app.command).expect_err("--app rust-ast --channel subagent");
    assert!(format!("{err4:#}").contains("--channel subagent applies to procedural SQL"));
}

type SeenLog = Arc<Mutex<Vec<String>>>;

#[derive(Clone)]
struct SubagentDelegationMock {
    seen_system: SeenLog,
    seen_user: SeenLog,
}

impl SubagentDelegationMock {
    fn new() -> (Self, SeenLog, SeenLog) {
        let sys = Arc::new(Mutex::new(Vec::new()));
        let usr = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                seen_system: Arc::clone(&sys),
                seen_user: Arc::clone(&usr),
            },
            sys,
            usr,
        )
    }
}

fn extract_subagent_commission(req: &ChatCompletionRequest) -> String {
    let user_txt = req
        .messages
        .get(1)
        .map(|m| m.content.as_str())
        .unwrap_or_default();
    if let Some((_, rest)) = user_txt.split_once("Canonical subagent commission to express concisely:\n")
    {
        return rest
            .split("\n\nReturn JSON")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_string();
    }
    if let Some((_, rest)) = user_txt.split_once("Canonical subagent commission:\n") {
        return rest
            .split("\nExact target SQL semantics")
            .next()
            .unwrap_or(rest)
            .split("\nRewrite the canonical commission")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_string();
    }
    panic!("missing canonical subagent commission in rewrite request: {user_txt}");
}

impl ChatCompletionTransport for SubagentDelegationMock {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> anyhow::Result<String> {
        self.seen_system
            .lock()
            .unwrap()
            .push(req.messages[0].content.clone());
        self.seen_user
            .lock()
            .unwrap()
            .push(req.messages[1].content.clone());
        let rewritten = if let Some((_, tail)) = req.messages[1].content.split_once("Semantic intent to express naturally:\n") {
            format!("Please help: {}", tail.split_once("\n\nReturn JSON").unwrap().0)
        } else {
            format!("Delegated objective: {}", extract_subagent_commission(req))
        };
        Ok(serde_json::json!({ "utterance": rewritten }).to_string())
    }
}

#[test]
fn twinned_main_game_keeps_ipc_canonical_and_rejects_unsealed_replacements() {
    use portia_lab::test_support::save_twinned_eval_banks;
    let seed = 0x50BA_10AA;
    let tree = build_act_trees_for_filter(NurseryActFilter::Main, seed, true).remove(0);

    let twin = tree.project_subagent_twin().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let human_path = dir.path().join("human.json");
    let ipc_path = dir.path().join("ipc.json");
    let (mock, _, user_prompts) = SubagentDelegationMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "mock-luna");
    save_twinned_eval_banks((vec![tree.clone()], vec![twin.clone()]), seed, None, 2, &human_path, &ipc_path).unwrap();
    let human = load_scenario_bank_json(&human_path).unwrap();
    let ipc = load_scenario_bank_json(&ipc_path).unwrap();
    assert_eq!(human.channel, InteractionChannel::HumanColleague);
    assert_eq!(ipc.channel, InteractionChannel::SubagentIpc);
    assert!(human.rewriter_model.is_none() && ipc.rewriter_model.is_none());
    let (left, right) = (&human.trees[0], &ipc.trees[0]);
    assert_eq!(serde_json::to_vec(&left.world).unwrap(), serde_json::to_vec(&right.world).unwrap());
    for (node, peer) in left.nodes.iter().zip(&right.nodes) {
        assert_eq!(node.coord, peer.coord);
        assert_eq!(node.task_kind, peer.task_kind);
        assert_eq!(node.difficulty_tier(&left.world), peer.difficulty_tier(&right.world));
        assert!(peer.session.actor.actor_traits.is_empty() && peer.turn_hazards.is_empty());
    }
    let before = (std::fs::read(&human_path).unwrap(), std::fs::read(&ipc_path).unwrap());
    let error = save_twinned_eval_banks((vec![tree.clone()], vec![twin.clone()]), seed,
        Some(&rewriter), 2, &human_path, &ipc_path).unwrap_err();
    assert!(format!("{error:#}").contains("authored canonical spec and issued canonical prompt differ"), "{error:#}");
    assert_eq!(before, (std::fs::read(&human_path).unwrap(), std::fs::read(&ipc_path).unwrap()));
    let prompts = user_prompts.lock().unwrap();
    let (ipc, human): (Vec<_>, Vec<_>) = prompts.iter().partition(|msg| msg.contains("Channel: LLM-to-LLM Subagent IPC"));
    assert!(!human.is_empty() && ipc.is_empty());
    assert!(human.iter().all(|msg| msg.contains("Conversational persona:")));
    for directive in left.nodes.iter().flat_map(|node| node.luna_directives()) {
        assert!(human.iter().any(|msg| msg.contains(directive)));
    }
    let mut invalid_twin = twin;
    invalid_twin.nodes[0].reference_steps[0].payload = "DESCRIBE missing_relation;".into();
    assert!(save_twinned_eval_banks((vec![tree], vec![invalid_twin]), seed, None, 1, &human_path, &ipc_path).is_err());
    assert_eq!(before, (std::fs::read(&human_path).unwrap(), std::fs::read(&ipc_path).unwrap()));
}

#[test]
fn subagent_luna_rewriter_delegates_with_brief_styles_blind_isolation_and_paired_arm_symmetry() {
    let (mock, seen_sys, seen_usr) = SubagentDelegationMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "gpt-5.3-codex-spark");

    use portia_nursery::procedural_sql::tree::calibration_observation_pair;
    let pair = calibration_observation_pair(InteractionChannel::SubagentIpc, 0x50BA_10AA, 0, 320.try_into().unwrap()).unwrap();
    let mut rewritten = Vec::new();
    for arm in &pair {
        let opening_and_complication = [0, 1].into_iter().collect();
        let (tree, canonical) = rewrite_scenario_branch_tree(arm, Some(&opening_and_complication), &rewriter, 2).unwrap();
        assert_eq!(canonical.len(), 2);
        rewritten.push(tree);
    }
    for id in 0..2 {
        assert_eq!(rewritten[0].nodes[id].user_prompt, rewritten[1].nodes[id].user_prompt);
    }
    assert_ne!(rewritten[0].world.seed_sql(), rewritten[1].world.seed_sql());

    // 2. Blind `SubagentIpc` tree: rewrite request must withhold all SQL table/column identifiers:
    let blind_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: InteractionChannel::SubagentIpc,
        scale_band: None,
        episode_index: 2,
        seed: 0xB11D_50BA,
        branch_factor: 2,
        max_depth: 2,
        max_total_nodes: 4,
        blind_schema: true,
        ..Default::default()
    }
    .materialize();
    let inv = blind_tree.world.identifier_inventory();
    seen_usr.lock().unwrap().clear();
    let (rewritten_blind, _) = rewrite_scenario_branch_tree(&blind_tree, None, &rewriter, 2)
        .expect("blind SubagentIpc rewrite");
    for n in &rewritten_blind.nodes {
        validate_rewritten_utterance(&rewritten_blind.world, n, &n.user_prompt)
            .expect("blind rewritten SubagentIpc utterance valid");
    }

    for sys_prompt in seen_sys.lock().unwrap().iter() {
        assert!(sys_prompt.contains("orchestrating parent agent to a SQL subagent over IPC"));
        assert!(!sys_prompt.contains("idiomatic human requests"));
    }
    let mut saw_brief_style = false;
    for usr_prompt in seen_usr.lock().unwrap().iter() {
        assert!(usr_prompt.contains("Channel: LLM-to-LLM Subagent IPC (`subagent_ipc`)"));
        assert!(!usr_prompt.contains("Conversational persona:"));
        assert!(!usr_prompt.contains("Active Roguelite Modifiers"));
        for card in PersonaCard::ALL {
            assert!(!usr_prompt.contains(card.luna_directive()));
        }
        for relic in FloorRelic::ALL {
            assert!(!usr_prompt.contains(relic.slug()));
        }
        for style in SubagentBriefStyle::ALL {
            if usr_prompt.contains(style.slug()) && usr_prompt.contains(style.luna_directive()) {
                saw_brief_style = true;
            }
        }
        let low = usr_prompt.to_ascii_lowercase();
        for tbl in &inv.tables_lower {
            assert!(
                !low.contains(tbl),
                "blind SubagentIpc rewrite prompt leaked table {tbl:?}: {usr_prompt}"
            );
        }
    }
    assert!(saw_brief_style);

    // 3. Retry guidance on bare SQL uses subagent delegation retry wording:
    #[derive(Clone)]
    struct RetrySubagentMock(Arc<Mutex<usize>>);
    impl ChatCompletionTransport for RetrySubagentMock {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> anyhow::Result<String> {
            let mut n = self.0.lock().unwrap();
            *n += 1;
            if *n == 1 {
                Ok(r#"{"utterance":"SELECT * FROM t;"}"#.to_string())
            } else {
                let retry_txt = &req.messages.last().unwrap().content;
                assert!(retry_txt.contains("parent-agent subagent task delegation"));
                let intent = extract_subagent_commission(req);
                Ok(serde_json::json!({ "utterance": format!("Task: {intent}") }).to_string())
            }
        }
    }
    let mut retry_mock = RetrySubagentMock(Arc::new(Mutex::new(0)));
    let root_out = rewrite_single_scenario_node(
        &mut retry_mock,
        "gpt-5.3-codex-spark",
        &blind_tree.world,
        &blind_tree.nodes[0],
        &[],
    )
    .expect("retry recovery on SubagentIpc");
    assert!(root_out.starts_with("Task: "));
}

#[test]
fn subagent_ipc_oracle_capture_harvest_records_warranted_rules_and_ask_payload()
{
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = temp_dir.path().join("synth_qwen35_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let capture_json_path = temp_dir.path().join("subagent_captures.json");

    let cfg = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir.clone()),
        episodes: 2,
        channel: InteractionChannel::SubagentIpc,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: Some(1),
        ..OracleCaptureHarvestConfig::default()
    };
    let trees = build_calibration_scenario_bank_for_channel(
        cfg.channel,
        cfg.scale_band,
        cfg.episodes,
        cfg.seed,
        None,
        cfg.luna_concurrency,
        cfg.blind_schema,
        cfg.entity_names,
    ).expect("authored IPC calibration trees").trees;
    let cmd = write_procedural_oracle_worker_for_trees(
        &temp_dir.path().join("mock_subagent_w"), &ckpt_dir, &trees,
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock worker");
    let receipt = run_oracle_capture_harvest(&mut worker, &cfg, &capture_json_path)
        .expect("SubagentIpc oracle_capture harvest");

    assert_eq!(receipt.status, OracleCaptureHarvestStatus::Ok);
    assert_eq!(receipt.channel, InteractionChannel::SubagentIpc);
    assert_eq!(receipt.train_episodes_harvested, 2);
    assert!(
        !receipt
            .rule_positive_counts
            .contains_key(&EpistemicRuleTag::R0ChitchatAsk),
        "SubagentIpc must omit R0ChitchatAsk from calibration rules"
    );
    assert_eq!(receipt.rule_positive_counts.len(), EpistemicRuleTag::ALL.len() - 1);
    for rule in EpistemicRuleTag::ALL
        .into_iter()
        .filter(|r| *r != EpistemicRuleTag::R0ChitchatAsk)
    {
        assert!(
            receipt.rule_positive_counts.get(&rule).copied().unwrap_or(0) > 0,
            "missing positive calibration rows for {rule}"
        );
    }

    // `Mode::Ask` payload & plan banks remain populated via `R6AskAmbiguousCandidates`!
    assert!(
        receipt
            .payload_positive_counts
            .keys()
            .any(|k| k.starts_with("payload_ask_close_0_")),
        "ModePayload(Ask) must remain populated via R6AskAmbiguousCandidates"
    );
    assert!(
        receipt
            .payload_positive_counts
            .get("plan_ask_close_0_198")
            .copied()
            .unwrap_or(0)
            > 0,
        "ModePlan(Ask) must remain populated via R6AskAmbiguousCandidates"
    );

    assert!(receipt.diagnostic);
    let capture: serde_json::Value = serde_json::from_slice(&std::fs::read(&capture_json_path).unwrap()).unwrap();
    assert_eq!(capture["capture_scope"]["independent_worlds"], 2);
    let mut slots = std::collections::BTreeSet::new();
    for ob in capture["obligations"].as_array().unwrap().iter().filter(|ob| ob["bank_name"] == "OrientTrunk") {
        let lo = ob["slot_lo"].as_u64().unwrap();
        let hi = ob["slot_hi"].as_u64().unwrap();
        assert_eq!(hi - lo, 2);
        assert!((lo..hi).all(|slot| (32..32 + 2 * EpistemicRuleTag::ALL.len() as u64).contains(&slot) && slots.insert(slot)));
    }
    assert_eq!(slots.len(), 2 * (EpistemicRuleTag::ALL.len() - 1));
    let err = assert_diagnostic_capture_rejected_by_release_sealed(&capture_json_path);
    assert!(
        err.contains("requires 24 independent worlds"),
        "{err}"
    );
}

#[test]
fn warm_read_only_calibration_preserves_session_identity_and_refuses_sqlite_writes() -> anyhow::Result<()> {
    use portia_nursery::procedural_sql::{
        replay_lineage_checking_target_steps, CalibrationExercise, ScenarioLanguage, SessionAccessMode,
    };
    for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
        let bank = if let Some(dir) = std::env::var_os("PORTIA_SEALED_NURSERY_BANK_DIR") {
            let name = if channel.is_subagent() { "subagent" } else { "colleague" };
            portia_lab::load_scenario_bank_json(&std::path::Path::new(&dir).join(format!("calibration_operational_24w_{name}.json")))?
        } else {
            build_calibration_scenario_bank_for_channel(
                channel,
                None,
                1,
                42,
                None,
                1,
                false,
                portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
            )?
        };
        for tree in &bank.trees { portia_lab::test_support::prepare_bank_tree(&bank, tree.clone(), None, BankSchemaRequest::RequireBlind, None, 1, None)?; }
        let tree = &bank.trees[0];
        let node = tree.nodes.iter().find(|n| n.parent_node_id().is_some() &&
            n.scenario.calibration_exercise == Some(CalibrationExercise::ReadOnly)).unwrap();
        let nid = node.node_id();
        let parent = node.parent_node_id().unwrap();
        assert!(!tree.nodes[parent].is_read_only());
        bank.content_identity()?;
        replay_lineage_checking_target_steps(tree, parent, |driver, _, _| {
            assert!(!driver.backend().is_read_only());
            Ok(())
        })?;
        let receipt = replay_lineage_checking_target_steps(tree, nid, |driver, _, _| {
            assert!(driver.backend().is_read_only());
            assert!(driver.backend().execute_raw_setup("CREATE TABLE denied_write(k INTEGER);").is_err());
            Ok(())
        })?;
        let (_, wire, _) = receipt
            .harvested_prefixes
            .last()
            .expect("ReadOnly exercise capture");
        let (socket, _) =
            portia_sql_types::SqlSessionSocket::strip_system_envelope(wire).expect("opening socket");
        assert_eq!(socket.caller, channel);
        assert_eq!(socket.access, SessionAccessMode::ReadOnly);
        assert_eq!(wire.matches("<|im_start|>system\n").count(), 1);
        let invalid = |tree: portia_nursery::ScenarioBranchTree| {
            assert!(portia_lab::test_support::prepare_bank_tree(&bank, tree.clone(), None, BankSchemaRequest::RequireBlind, None, 1, None).is_err());
            let mut forged = bank.clone();
            forged.trees[0] = tree;
            assert!(forged.content_identity().is_err());
        };
        let mut altered = tree.clone();
        altered.nodes[nid].session.actor.language = ScenarioLanguage::Japanese;
        invalid(altered);
        let mut altered = tree.clone();
        altered.nodes[nid].session.channel = if channel.is_subagent() { InteractionChannel::HumanColleague } else { InteractionChannel::SubagentIpc };
        invalid(altered);
        let mut altered = tree.clone();
        altered.nodes[nid].scenario.calibration_exercise = Some(CalibrationExercise::Veto);
        invalid(altered);
        let mut altered = tree.clone();
        altered.nodes[nid].session.access_mode = SessionAccessMode::ReadWrite;
        invalid(altered);
        let mut altered = tree.clone();
        altered.nodes[nid].oracle = tree.nodes[parent].oracle.clone();
        invalid(altered);
    }
    Ok(())
}

fn assert_diagnostic_capture_rejected_by_release_sealed(path: &std::path::Path) -> String {
    use portia_compiler::{
        cartridge_compile::{
            category_v2::VerifiedScopedGates,
            gpu_fit::{prepare_fit, FitSource},
            CaptureStatus,
        },
        wire::fitting::CompilationMode,
    };
    let bytes = std::fs::read(path).unwrap();
    let parsed = portia_sql_recipes::ParsedSqlFitCapture::parse(path, &bytes).unwrap();
    assert_eq!(parsed.spec().status, CaptureStatus::DiagnosticActivations);
    let reasons = parsed
        .spec()
        .capture_scope
        .as_ref()
        .map(|s| s.reasons.join("; "))
        .unwrap_or_default();
    let req_dir = tempfile::tempdir().unwrap();
    let sealed_res = parsed
        .authenticate(path, None, CompilationMode::ReleaseSealed)
        .and_then(|(spec, plan, _sidecar)| {
            prepare_fit(
                &FitSource {
                    input: path,
                    plan: plan.lowered(),
                    evidence: &spec.fit_evidence,
                    checkpoint_revision: spec.checkpoint_revision.as_deref().unwrap_or("diag"),
                    base_intermediate_size: spec.base_intermediate_size.unwrap_or(3584),
                    widened_slots: spec.widened_slots.unwrap_or(32),
                    placement: spec.placement_measurements.as_ref(),
                    obligations: spec.obligations.as_deref().unwrap_or(&[]),
                    scoped_gates: VerifiedScopedGates::default(),
                },
                CompilationMode::ReleaseSealed,
                req_dir.path(),
            )
        });
    let fit_err = sealed_res.map(drop).expect_err("diagnostic capture must fail ReleaseSealed fit preparation");
    format!("{reasons} | {fit_err:#}")
}
