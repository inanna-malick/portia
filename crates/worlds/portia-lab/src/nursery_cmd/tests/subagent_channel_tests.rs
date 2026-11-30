//! End-to-end tests for `--channel subagent` (`InteractionChannel::SubagentIpc`):
//! 1. Full 220-node 3-Act eval + 24-world calibration distribution, sweep, Markdown appendix, and regrade.
//! 2. CLI `--channel colleague | subagent` bank save/load, playtest banner, and fail-closed mismatch checks.
//! 3. `luna_rewriter` parent-LLM -> subagent IPC rewrite instructions, blind isolation, and paired sibling symmetry.
//! 4. `oracle_capture` 19-rule `OrientTrunk` + `Mode::Ask` payload/plan harvest & Clarabel SOCP bisimulation.

use super::bank_distribution::assert_bank_distribution;
use super::oracle_capture_tests::fixture::{
    write_procedural_oracle_mock_worker_cmd_for_channel, write_synthetic_oracle_checkpoint_dir,
};
use super::*;
use crate::{execute_lab_command, LabCli};
use clap::Parser;
use portia_compiler::cartridge_compile::{
    compile_cartridge_with_plan_validator, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_core::EpistemicRuleTag;
use portia_nursery::procedural_sql::{
    BranchTaskKind, BranchTreeConfig, ClarifyAskKind, FloorRelic, InteractionChannel, PersonaCard,
    SubagentBriefStyle, WarmFollowupKind, WorldPartition,
};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

#[test]
fn subagent_ipc_eval_220_and_calibration_24_banks_pass_distribution_sweep_appendix_and_regrade() {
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
    )
    .expect("build SubagentIpc 24-world calibration bank");

    assert_eq!(eval_bank.channel, InteractionChannel::SubagentIpc);
    assert_eq!(cal_bank.channel, InteractionChannel::SubagentIpc);
    verify_scenario_bank_sqlite_h0(&eval_bank).expect("SubagentIpc 220-node eval H=0 check");
    let mut cal_sample = cal_bank.clone();
    cal_sample.trees.truncate(4);
    verify_scenario_bank_sqlite_h0(&cal_sample).expect("SubagentIpc cal H=0 check");
    assert_bank_distribution(&eval_bank, &cal_bank);

    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        channel: InteractionChannel::SubagentIpc,
        loaded_bank: Some(eval_bank.clone()),
        seed: seed_eval,
        jobs: 4,
        self_check: true,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("SubagentIpc 220-node self-check sweep");

    assert_eq!(report.channel, InteractionChannel::SubagentIpc);
    assert_eq!(report.overall.nodes, 220);
    assert_eq!(report.overall.passed, 220);
    assert_eq!(report.overall.perfect, 220);
    assert_eq!(report.overall.colleague_satisfied, 220);
    assert_eq!(report.overall.unbroken_passed, 220);

    let scores = report
        .structural_scores
        .as_ref()
        .expect("structural_scores populated");
    assert!(scores.matched_cluster_pairs_cleared.available >= 3);
    assert_eq!(
        scores.matched_cluster_pairs_cleared.passed,
        scores.matched_cluster_pairs_cleared.available
    );

    let receipt_styles: BTreeSet<SubagentBriefStyle> = report
        .episodes
        .iter()
        .flat_map(|ep| &ep.nodes)
        .map(|rec| {
            rec.subagent_brief_style
                .expect("receipt must record SubagentBriefStyle")
        })
        .collect();
    assert_eq!(receipt_styles, BTreeSet::from(SubagentBriefStyle::ALL));

    let md = report.render_markdown_appendix();
    assert!(md.contains("| **Interaction Channel (`--channel`)** | `subagent` |"));
    assert!(md.contains("Fully Happy Parent Agent %"));
    assert!(!md.contains("Fully Happy Colleague %"));

    let regraded =
        regrade_report_with_bank(report.clone(), &eval_bank).expect("regrade SubagentIpc report");
    assert_eq!(regraded.channel, InteractionChannel::SubagentIpc);
    assert_eq!(regraded.overall.passed, 220);
    assert_eq!(regraded.overall.colleague_satisfied, 220);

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
    assert!(md_txt.contains("Fully Happy Parent Agent %"));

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
fn twinned_main_game_checks_both_banks_before_publishing_and_routes_both_rewrites() {
    use crate::nursery_cmd::scenario_tree::twinned_bank::{same_twin_task, save_twinned_eval_banks};
    let seed = 0x50BA_10AA;
    let tree = build_act_trees_for_filter(NurseryActFilter::Main, seed, true).into_iter()
        .find(|tree| tree.nodes.iter().all(|node| !node.task_kind.is_chitchat())
            && tree.nodes.iter().any(|node| !node.session.actor.actor_traits.is_empty())
            && tree.nodes.iter().any(|node| !node.turn_hazards.is_empty())).unwrap();
    let twin = tree.project_subagent_twin().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let human_path = dir.path().join("human.json");
    let ipc_path = dir.path().join("ipc.json");
    let (mock, _, user_prompts) = SubagentDelegationMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "mock-luna");
    for rw in [None, Some(&rewriter)] {
        save_twinned_eval_banks((vec![tree.clone()], vec![twin.clone()]), seed, rw, 2, &human_path, &ipc_path).unwrap();
        let human = load_scenario_bank_json(&human_path).unwrap();
        let ipc = load_scenario_bank_json(&ipc_path).unwrap();
        assert_eq!(human.channel, InteractionChannel::HumanColleague);
        assert_eq!(ipc.channel, InteractionChannel::SubagentIpc);
        assert_eq!(human.rewriter_model.is_some(), rw.is_some());
        assert_eq!(ipc.rewriter_model, human.rewriter_model);
        let (left, right) = (&human.trees[0], &ipc.trees[0]);
        assert_eq!(serde_json::to_vec(&left.world).unwrap(), serde_json::to_vec(&right.world).unwrap());
        for (node, peer) in left.nodes.iter().zip(&right.nodes) {
            assert_eq!(node.coord, peer.coord);
            assert!(same_twin_task(&node.task_kind, &peer.task_kind));
            assert_eq!(node.difficulty_tier(&left.world), peer.difficulty_tier(&right.world));
            assert!(peer.session.actor.actor_traits.is_empty() && peer.turn_hazards.is_empty());
        }
    }
    let prompts = user_prompts.lock().unwrap();
    let (ipc, human): (Vec<_>, Vec<_>) = prompts.iter().partition(|msg| msg.contains("Channel: LLM-to-LLM Subagent IPC"));
    assert!(!human.is_empty() && !ipc.is_empty());
    assert!(human.iter().all(|msg| msg.contains("Conversational persona:")));
    for directive in tree.nodes.iter().flat_map(|node| node.luna_directives()) {
        assert!(human.iter().any(|msg| msg.contains(directive)));
        assert!(ipc.iter().all(|msg| !msg.contains(directive)));
    }
    assert!(ipc.iter().all(|msg| msg.contains("SubagentBriefStyle:") && !msg.contains("Active Roguelite Modifiers")));

    let before = (std::fs::read(&human_path).unwrap(), std::fs::read(&ipc_path).unwrap());
    let mut invalid_twin = twin;
    invalid_twin.nodes[0].subagent_brief_style = None;
    assert!(save_twinned_eval_banks((vec![tree], vec![invalid_twin]), seed, None, 1, &human_path, &ipc_path).is_err());
    assert_eq!(before, (std::fs::read(&human_path).unwrap(), std::fs::read(&ipc_path).unwrap()));
}

#[test]
fn subagent_luna_rewriter_delegates_with_brief_styles_blind_isolation_and_paired_arm_symmetry() {
    let (mock, seen_sys, seen_usr) = SubagentDelegationMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "gpt-5.3-codex-spark");

    // 1. Named `MainGame` suite containing paired `ResolveClusterUpdate -> AnaphoricUpdate` arms:
    let main_trees = build_act_trees_for_filter_and_channel(
        InteractionChannel::SubagentIpc,
        NurseryActFilter::Main,
        0x50BA_10AA,
        false,
    );
    let paired_tree = main_trees
        .into_iter()
        .find(|t| {
            t.nodes
                .iter()
                .filter(|n| {
                    matches!(
                        n.task_kind,
                        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    )
                })
                .count()
                >= 2
        })
        .expect("MainGame SubagentIpc suite must contain paired cluster tree");

    let (rewritten_paired, canon_map) =
        rewrite_scenario_branch_tree(&paired_tree, None, &rewriter, 4)
            .expect("SubagentIpc paired tree rewrite");
    assert!(!canon_map.is_empty());

    // Paired `ResolveClusterUpdate` and `AnaphoricUpdate` sibling arms must share exact rewritten prompts:
    let cluster_arms: Vec<&portia_nursery::procedural_sql::ScenarioBranchNode> = rewritten_paired
        .nodes
        .iter()
        .filter(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            )
        })
        .collect();
    assert!(cluster_arms.len() >= 2);
    assert_eq!(cluster_arms[0].user_prompt, cluster_arms[1].user_prompt);

    let anaphoric_arms: Vec<&portia_nursery::procedural_sql::ScenarioBranchNode> = rewritten_paired
        .nodes
        .iter()
        .filter(|n| {
            n.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
                && n.parent_node_id().is_some_and(|pid| {
                    matches!(
                        rewritten_paired.nodes[pid].task_kind,
                        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    )
                })
        })
        .collect();
    assert!(anaphoric_arms.len() >= 2);
    assert_eq!(anaphoric_arms[0].user_prompt, anaphoric_arms[1].user_prompt);

    let rewritten_bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.to_string(),
        partition: WorldPartition::HeldOutEval,
        channel: InteractionChannel::SubagentIpc,
        seed: 0x50BA_10AA,
        rewriter_model: Some("gpt-5.3-codex-spark".to_string()),
        trees: vec![rewritten_paired],
        canonical_intents_by_tree: std::collections::BTreeMap::new(),
    };
    verify_scenario_bank_sqlite_h0(&rewritten_bank)
        .expect("rewritten SubagentIpc bank must pass H=0 verification");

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
fn subagent_ipc_oracle_capture_harvest_compiles_19_rule_orient_trunk_and_ask_payload_with_bisimulation()
{
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = temp_dir.path().join("synth_qwen35_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let cmd = write_procedural_oracle_mock_worker_cmd_for_channel(
        InteractionChannel::SubagentIpc,
        &temp_dir.path().join("mock_subagent_w"),
        2,
        DEFAULT_ORACLE_CAPTURE_SEED,
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock worker");

    let capture_json_path = temp_dir.path().join("subagent_captures.json");
    let compiled_cartridge_path = temp_dir.path().join("subagent_cartridge.json");

    let cfg = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir),
        episodes: 2,
        channel: InteractionChannel::SubagentIpc,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: 1,
        ..OracleCaptureHarvestConfig::default()
    };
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
    assert_eq!(receipt.rule_positive_counts.len(), 19);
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

    let (compiled_bundle, provenance) = compile_cartridge_with_plan_validator(
        &capture_json_path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &compiled_cartridge_path,
        portia_sql::recipes::validate_sql_plan,
    )
    .expect("compile_cartridge must succeed on 19-rule SubagentIpc capture bundle");

    assert!(
        provenance.bisim.bisimulation_holds(),
        "SubagentIpc compiled cartridge must pass bisimulation: {provenance:?}"
    );
    let orient_entries = &compiled_bundle.banks
        [&portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk)][&LayerIndex::new(22)];
    assert_eq!(orient_entries.len(), 19);
    let orient_slots: usize = orient_entries
        .iter()
        .map(|e| e.slot_hi.saturating_sub(e.slot_lo))
        .sum();
    assert_eq!(orient_slots, 38);
    assert!(orient_entries
        .iter()
        .all(|e| e.slot_lo >= 32 && e.slot_hi <= 72));
    let ask_payload_key =
        portia_core::WireBankKey(portia_core::CartridgeBank::ModePayload(Mode::Ask));
    assert!(!compiled_bundle.banks[&ask_payload_key][&LayerIndex::new(22)].is_empty());
}
