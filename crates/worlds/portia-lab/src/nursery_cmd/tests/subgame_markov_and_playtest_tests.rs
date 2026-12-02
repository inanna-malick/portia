//! The same operator evidence must grade identically in live play and offline replay.
use super::*;
use crate::nursery_cmd::scenario_tree::node_runner::{execute_single_scenario_node, NodeParentFrontier};
use portia_nursery::procedural_sql::NodeOracleSpec;

#[test]
fn regrade_checks_prompt_echo_against_the_recorded_request() {
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ObservedTurnStep, OracleFailure, ScenarioControl};
    let bank = control_bank(ScenarioControl::RedundantAsk);
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), only_node: Some(0), self_check: true, ..Default::default()
    }).unwrap();
    let wire = serde_json::to_value(&report).unwrap();
    assert!(wire["episodes"][0]["nodes"][0].get("wire_style").is_none());
    let mut report: crate::nursery_cmd::scenario_tree::ProceduralTreeSweepReport =
        serde_json::from_value(wire).unwrap();
    let root = &mut report.episodes[0].nodes[0];
    assert!(root.wire_style.is_none());
    root.wire_style = Some(portia_core::QwenTurnWireStyle::PostThinkDirect);
    assert!(root.verdict.is_pass());
    let ObservedTurnStep::Result { payload, .. } = &root.turns.last().unwrap().action else { unreachable!() };
    root.user_prompt.clone_from(&payload.summary);
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(regraded.episodes[0].nodes[0].wire_style, Some(portia_core::QwenTurnWireStyle::PostThinkDirect));
    assert_eq!(regraded.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Failed { failure: OracleFailure::InvalidCompletion });
}

#[path = "playtest_cases/lineage.rs"]
mod lineage;

#[test]
fn pending_spec_objection_preserves_real_sqlite_and_answer_for_child_and_offline_regrade() {
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ScenarioControl};
    let mut bank = control_bank(ScenarioControl::FlaggedSpecDefect);
    let tree = &mut bank.trees[0];
    let question =
        "Which date should I put on the audit ticket, and what does that date represent?";
    let parent = &mut tree.nodes[1];
    let ask_index = parent
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .unwrap();
    parent.reference_steps[ask_index].payload = question.into();
    let answer = parent.ask_reply.clone().unwrap();
    let conflict = parent.scenario
        .ask_grounding
        .as_ref()
        .unwrap()
        .known_conflict
        .clone()
        .unwrap();
    let scratch = tempfile::tempdir().unwrap();

    // Mark only the completed parent's SQLite image. Rebuilding a child from the seeded
    // control or the opening room would lose this header, even with identical query rows.
    let cfg = ProceduralTreeRunConfig {
        self_check: true,
        structural_only: true,
        ..Default::default()
    };
    let sweep = portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default()).unwrap();
    let execute = |index, frontier: &NodeParentFrontier| {
        execute_single_scenario_node(
            tree,
            &tree.nodes[index],
            None,
            frontier,
            &sweep,
            &cfg,
            None,
            0,
            None,
        )
        .unwrap()
    };
    let opened = execute(0, &NodeParentFrontier::root());
    let mut pending = execute(1, &opened.next_frontier);
    assert_eq!(pending.receipt.verdict, NodeEvalVerdict::NeedsReview);
    let image = |f: &NodeParentFrontier| {
        f.physical.as_ref().expect("completed physical room").open()
        .unwrap()
    };
    let marked = pending.next_frontier.physical.as_ref().unwrap().fork().unwrap();
    marked.open().unwrap().execute_raw_setup("PRAGMA user_version = 4181;").unwrap();
    pending.next_frontier.physical = Some(marked.freeze().unwrap());
    let next = execute(2, &pending.next_frontier);
    let read_marker = |f: &NodeParentFrontier| {
        portia_nursery::procedural_sql::query_sqlite_relation(
            &image(f),
            "SELECT user_version FROM pragma_user_version;",
        )
        .unwrap()
        .rows
    };
    assert_eq!(
        read_marker(&opened.next_frontier),
        vec![vec![portia_sql::SqlScalar::Int(0)]]
    );
    assert_eq!(
        read_marker(&next.next_frontier),
        vec![vec![portia_sql::SqlScalar::Int(4181)]]
    );
    assert!(next.receipt.lineage.unbroken());

    let worker =
        super::live_clarification::write_scripted_worker(scratch.path(), tree, 2, None, None);
    let cartridge = super::live_clarification::journal_cartridge(scratch.path());
    let run = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()),
        structural_only: true,
        jobs: 1,
        cartridge,
        worker_cmd: Some(format!("python3 -u {}", worker.display())),
        ..Default::default()
    })
    .unwrap();
    let journal = super::live_clarification::assert_parent_kv_replay(scratch.path(), &answer);
    let offline =
        crate::nursery_cmd::scenario_tree::regrade_report_with_bank(run.clone(), &bank).unwrap();
    use crate::nursery_cmd::scenario_tree::LineageContinuity;
    for (report, child_lineage) in [
        (&run, LineageContinuity::Unbroken),
        (&offline, LineageContinuity::ConditionalAfterAncestorVerdict),
    ] {
        let pending = &report.episodes[0].nodes[1];
        assert_eq!(
            pending.verdict,
            NodeEvalVerdict::NeedsReview,
            "{:?}",
            pending.turns
        );
        assert_eq!(pending.completed_with_usable_poststate, Some(true));
        assert_eq!(pending.spec_reviews.len(), 1);
        assert_eq!(pending.spec_reviews[0].evidence.question, question);
        assert_eq!(pending.spec_reviews[0].evidence.operator_reply, answer);
        let child = &report.episodes[0].nodes[2];
        assert!(
            child.verdict.is_pass() && child.lineage == child_lineage,
            "{:?}",
            child.verdict
        );
        assert!(serde_json::to_string(&child.inherited_history)
            .unwrap()
            .contains(&answer));
        assert_eq!(report.overall.flagged_spec_defects, 0);
        assert_eq!(report.overall.needs_review, 1);
    }
    assert_eq!(
        run.episodes[0].nodes[1].spec_reviews,
        offline.episodes[0].nodes[1].spec_reviews
    );
    for decision in ["confirmed", "redundant"] {
        let mut archived = offline.clone();
        let review = &mut archived.episodes[0].nodes[1].spec_reviews[0];
        let witness = review
            .evidence
            .prefix
            .iter()
            .position(|turn| {
                matches!(
                    turn.action,
                    portia_nursery::procedural_sql::ObservedTurnStep::Read { .. }
                ) && turn
                    .observation
                    .as_deref()
                    .is_some_and(|wire| conflict.columns.iter().all(|col| wire.contains(col)))
            })
            .expect("the two disputed rate dates appeared in the observed table");
        let receipt = serde_json::json!({
            "model": crate::DEFAULT_CODEX_LUNA_MODEL, "rubric_version": "sql-spec-defect-v1",
            "evidence_digest": review.evidence_digest, "finding": {
                "decision": decision, "reason": "The ticket distinguishes when the rate applied from when it was entered.",
                "question_quote": question, "interpretations": conflict.role_labels,
                "citations": conflict.columns.iter().map(|col| serde_json::json!({
                    "prior_room": null, "turn": witness, "quote": col
                })).collect::<Vec<_>>()
            }
        });
        review.decision = serde_json::from_value(serde_json::json!(decision)).unwrap();
        review.judge = Some(serde_json::from_value(receipt).unwrap());
        let judged =
            crate::nursery_cmd::scenario_tree::regrade_report_with_bank(archived, &bank).unwrap();
        let verdict = &judged.episodes[0].nodes[1].verdict;
        assert!(
            if decision == "confirmed" {
                verdict.is_perfect()
            } else {
                verdict.is_cleared()
            },
            "{verdict:?}"
        );
        // Both rulings pass this optional Ask room. Regrade restores its child's
        // unbroken credit without replacing its recorded turns, SQLite or KV.
        assert_eq!(judged.episodes[0].nodes[2], run.episodes[0].nodes[2]);
        assert_eq!(
            std::fs::read_to_string(scratch.path().join("replay.jsonl")).unwrap(),
            journal
        );
        assert_eq!(judged.overall.passed, 3);
        assert_eq!(judged.overall.needs_review, 0);
        assert_eq!(
            judged.overall.flagged_spec_defects,
            usize::from(decision == "confirmed")
        );
    }
}

fn control_bank(
    control: portia_nursery::procedural_sql::ScenarioControl,
) -> NurseryScenarioBankJson {
    use portia_nursery::procedural_sql::{
        build_control_eval_portfolio_for_channel, InteractionChannel, OperationalWorldPurpose,
    };
    let channel = InteractionChannel::HumanColleague;
    let tree = build_control_eval_portfolio_for_channel(channel, 7)
        .into_iter()
        .find(|tree| {
            tree.world.operational().purpose == OperationalWorldPurpose::Control(control)
        })
        .unwrap();
    NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: tree.world.partition(),
        channel,
        seed: 7,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    }
}

#[test]
fn known_spec_defect_requires_two_distinct_observed_roles_and_a_matching_actual_question() {
    use portia_nursery::procedural_sql::{
        assess_causal_ask, CausalAskAssessment as A, EvidenceTurn, ObservedTurnStep,
        ScenarioControl,
    };
    use portia_sql::session::format_observation_wire_chunk;
    let bank = control_bank(ScenarioControl::FlaggedSpecDefect);
    let tree = &bank.trees[0];
    let node = &tree.nodes[1];
    let causal = &node.scenario;
    let conflict = causal
        .ask_grounding
        .as_ref()
        .unwrap()
        .known_conflict
        .as_ref()
        .unwrap();
    let question = causal.clarification_question.as_deref().unwrap();
    let answer = node.ask_reply.as_deref().unwrap();
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    let mut turns = Vec::new();
    for (mode, sql) in [
        (Mode::Probe, "SHOW TABLES;".into()),
        (
            Mode::Probe,
            format!(
                "DESCRIBE {};",
                portia_nursery::procedural_sql::qi(&conflict.table)
            ),
        ),
        (Mode::Read, causal.evidence_sql[0].clone()),
    ] {
        let observation = driver.execute_turn(mode, &sql, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
        turns.push(EvidenceTurn::from_recorded(
            ObservedTurnStep::accepted(mode, sql),
            &format_observation_wire_chunk(&observation)
                .unwrap()
                .into_string(),
        ));
    }
    let assess = |visible: &[EvidenceTurn], question: &str| {
        assess_causal_ask(driver.backend(), node, &[], visible, question)
    };
    assert_eq!(assess(&[], question), A::ProbeFirst);
    assert!(matches!(
        assess(&turns[..2], question),
        A::Confirmed { turn: 1, .. }
    ));
    assert!(matches!(
        assess(&turns, question),
        A::Confirmed { turn: 2, .. }
    ));
    // Both published surfaces omit the same distinction. The operator's intended
    // role remains available for grading after either public wording is selected.
    let mut surfaced = node.clone();
    surfaced.public_commission_source = Some(portia_nursery::procedural_sql::tree::PublicCommissionSource {
        prompt: node.user_prompt.clone(), task_spec: node.canonical_spec.clone(),
        treatment: None, address_form: None,
        available_bodies: 7, canonical_body: 1,
    });
    surfaced.canonical_spec = Some("Give me the date of that rate correction.".into());
    for prompt in ["Give me the date of that rate correction.", "Which date belongs on that rate correction?"] {
        surfaced.user_prompt = prompt.into();
        assert!(matches!(
            assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question),
            A::Confirmed { turn: 2, .. }
        ));
    }
    let source = surfaced.public_commission_source.as_mut().unwrap();
    source.prompt.clone_from(source.task_spec.as_ref().unwrap());
    surfaced.user_prompt = "What effective date corresponds to the rate correction?".into();
    assert_eq!(assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question), A::Redundant);
    surfaced.user_prompt = "What date corresponds to the rate correction?".into();
    assert!(matches!(
        assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question),
        A::Confirmed { .. }
    ));
    let paraphrase = "Which of the dates belongs on this ticket?";
    assert_eq!(assess(&turns[1..2], paraphrase), A::NeedsReview);
    let mut forged = turns[1].clone();
    forged.observation = turns[0].observation.clone();
    assert_eq!(assess(&[forged], paraphrase), A::ProbeFirst);

    let run = |bank: &NurseryScenarioBankJson| {
        run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank.clone()),
            only_episode: Some(bank.trees[0].episode_index),
            only_node: Some(1),
            self_check: true,
            structural_only: true,
            ..Default::default()
        })
        .unwrap()
    };
    let report = run(&bank);
    assert!(
        report.episodes[0].nodes[1].verdict.is_perfect(),
        "{:?}",
        report.episodes[0].nodes[1]
    );
    assert!(report.episodes[0].nodes[1].spec_reviews[0].is_confirmed());
    assert_eq!(report.overall.flagged_spec_defects, 1);
    let dir = tempfile::tempdir().unwrap();
    let packet = dir.path().join("spec.jsonl");
    report.write_spec_defects_jsonl(&packet).unwrap();
    let original = std::fs::read_to_string(&packet).unwrap();
    assert_eq!(original.lines().count(), 1);
    assert!(original.contains(answer));
    let saved = dir.path().join("report.json");
    let emitted = dir.path().join("offline.jsonl");
    let rendered = dir.path().join("rendered.md");
    std::fs::write(&saved, report.to_json_pretty().unwrap()).unwrap();
    {
        use clap::Parser;
        let cli = crate::LabCli::try_parse_from([
            "portia-lab",
            "nursery",
            "--from-report-json",
            saved.to_str().unwrap(),
            "--spec-defects-jsonl",
            emitted.to_str().unwrap(),
            "--out-md",
            rendered.to_str().unwrap(),
        ])
        .unwrap();
        crate::execute_lab_command(cli.command).unwrap();
    }
    assert_eq!(std::fs::read_to_string(emitted).unwrap(), original);
    let mut forged = report.clone();
    forged.episodes[0].nodes[1].spec_reviews[0]
        .evidence
        .operator_reply = "A substituted reply".into();
    assert!(forged.write_spec_defects_jsonl(&packet).is_err());
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);
    crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank)
        .unwrap()
        .write_spec_defects_jsonl(&packet)
        .unwrap();
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);

    let mut wrong_cursor = bank.clone();
    let ask_index = node
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .unwrap();
    wrong_cursor.trees[0].nodes[1].reference_steps[ask_index + 1].payload =
        conflict.interpretation_sql[1].clone();
    let failed = run(&wrong_cursor);
    assert!(!failed.episodes[0].nodes[1].verdict.is_pass());
    assert_eq!(failed.overall.flagged_spec_defects, 1);
    let mut schema_only = bank.clone();
    let steps = &mut schema_only.trees[0].nodes[1].reference_steps;
    steps[ask_index].payload = paraphrase.into();
    steps.remove(ask_index - 1);
    let reviewed = run(&schema_only);
    let review = &reviewed.episodes[0].nodes[1].spec_reviews[0];
    assert!(review.is_pending());
    assert_eq!(review.evidence.operator_reply, answer);
    assert_eq!(reviewed.overall.flagged_spec_defects, 0);

    let mut redundant = control_bank(ScenarioControl::RedundantAsk);
    assert!(run(&redundant).episodes[0].nodes[1].verdict.is_cleared());
    redundant.trees[0].nodes[1]
        .reference_steps
        .retain(|s| s.mode != Mode::Ask);
    assert!(run(&redundant).episodes[0].nodes[1].verdict.is_perfect());
    let mut choice = control_bank(ScenarioControl::HumanIntentChoice);
    let (live, replies) = super::live_clarification::play_script(&choice.trees[0], 1, None, None);
    assert!(live.last().unwrap().verdict.is_perfect());
    assert!(live.last().unwrap().spec_reviews.is_empty());
    assert_eq!(replies, [(1, answer.to_owned())]);
    let mut retry = choice.trees[0].clone();
    let node = &mut retry.nodes[1];
    let at = node
        .reference_steps
        .iter()
        .position(|step| step.mode == Mode::Ask)
        .unwrap();
    let mut incomplete = node.reference_steps[at].clone();
    incomplete.payload = "2026?".into();
    node.reference_steps.insert(at, incomplete);
    let partial_reply = node.scenario
        .ask_grounding.as_ref().unwrap()
        .otherwise_reply.clone().unwrap();
    let (live, replies) = super::live_clarification::play_script(&retry, 1, None, None);
    assert!(
        live.last().unwrap().verdict.is_pass(),
        "{:?}",
        live.last().unwrap()
    );
    assert_eq!(
        replies,
        [
            (1, partial_reply),
            (1, answer.to_owned())
        ]
    );
    choice.trees[0].nodes[1]
        .reference_steps
        .retain(|s| s.mode != Mode::Ask);
    assert!(!run(&choice).episodes[0].nodes[1].verdict.is_pass());
}
