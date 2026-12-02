use super::*;
use crate::nursery_cmd::oracle_capture::procedural::build_procedural_work_units;
use crate::nursery_cmd::scenario_tree::node_runner;
use lark_bpe_proptest::TokenizerHarness;
use portia_core::QwenTurnWireStyle;
use portia_core::relay::BankResolutionPolicy;
use portia_nursery::procedural_sql::{
    AbstainTrapKind, InteractionChannel, write_node_pre_state_sqlite_file,
};

#[test]
fn repetition_requires_three_consecutive_exact_complete_lines() {
    assert_eq!(repeated_line("A\nA\nA"), Some(2));
    let wrapped = "- Invoice 41\n  Balance 23";
    assert_eq!(
        repeated_line(&[wrapped; 3].join("\n")),
        Some(wrapped.len() + 1)
    );
    assert_eq!(
        repeated_line("- Invoice\n  Balance 1\n- Invoice\n  Balance 2\n- Invoice\n  Balance 3"),
        None
    );
    assert_eq!(
        repeated_line("Résumé\n- 値\n- 値\n- 値\nmore"),
        Some("Résumé\n- 値\n".len())
    );
    for clean in [
        "one line",
        "- same\n- same",
        "A\nB\nA\nA",
        "One. One. One.",
        "- North 5\n- West 5\n- South 5",
        "A\n A\nA",
        "A\nA\nA.",
        "   \n   \n   ",
        "The invoice is pending.\nThe payment is pending.\nThe credit is pending.",
    ] {
        assert_eq!(repeated_line(clean), None, "{clean}");
    }
    assert_eq!(
        terminal_body(Mode::Result, "RETURN rows\nSummary: a\nb")
            .unwrap()
            .1,
        "a\nb"
    );
    assert!(terminal_body(Mode::Result, r#"{"rows":[],"summary":"a"}"#).is_none());
    assert!(terminal_body(Mode::Read, "SELECT price, price, price FROM prices;").is_none());
}

#[test]
fn measured_terminal_prose_separates_verified_clarification_from_unsupported_repeat() -> Result<()>
{
    let (units, _, _) = build_procedural_work_units(
        InteractionChannel::HumanColleague,
        None,
        1,
        317,
        None,
        None,
        1,
        false,
    )?;
    let (unit, node) = units
        .iter()
        .find_map(|u| {
            u.tree
                .nodes
                .iter()
                .find(|n| {
                    n.parent_node_id().is_none() && matches!(n.oracle, NodeOracleSpec::ChitchatAsk)
                })
                .map(|node| (u, node))
        })
        .context("missing synthetic greeting control")?;
    let dir = tempfile::tempdir()?;
    let pre = dir.path().join("before.sqlite");
    let post = dir.path().join("after.sqlite");
    write_node_pre_state_sqlite_file(&unit.tree.world, node, &pre)?;
    std::fs::copy(&pre, &post)?;
    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(post),
        portia_core::SessionWritePolicy::ConfirmWrites,
    )?;
    node_runner::warm_driver_for_node(&mut driver, node, &[])?;
    driver.set_interaction_channel(unit.tree.channel);
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b"\n-".to_vec()], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let reference = node
        .reference_steps
        .iter()
        .find(|s| s.mode == Mode::Ask)
        .context("missing reference Ask")?;
    let question = reference.payload.as_str();
    for style in [
        QwenTurnWireStyle::PostThinkDirect,
        QwenTurnWireStyle::PreThinkWithPlan,
    ] {
        let mut rows = Rows::default();
        for (first, count, credit) in [
            (question, 3, true),
            ("- Unsupported balance claim.", 7, false),
            ("- Unsupported balance claim.", 2, false),
        ] {
            let body = vec![first; count].join("\n");
            let mut turn = CompactNodeTranscriptTurn {
                thinking_budget_forced: false,
                plan: if style.is_post_think() {
                    ".".into()
                } else {
                    "Check.".into()
                },
                observation: String::new(),
                action: ObservedTurnStep::accepted(Mode::Ask, &body),
                operator_reply: None,
            };
            let obs = driver.chitchat_ask_observation(0);
            turn.observation =
                portia_sql::session::format_observation_wire_chunk(&obs)?.into_string();
            let spans =
                super::super::tests::recorded_turn(&tokenizer, &policy, 0, style, Mode::Ask, &body);
            let verified =
                replay::verify_turn(&spans, 0, 0, &turn, style, &policy, &mut Default::default())?;
            let got = observe(
                &mut rows,
                &unit.tree,
                node,
                &driver,
                &pre,
                &[],
                &[],
                &turn,
                &verified.payload,
                &spans,
                0..verified.next,
                &tokenizer,
                style,
                unit.fold.world_id,
                "report",
                "transcript",
            )?;
            assert_eq!(got.is_some(), count >= 3);
            if let Some(c) = got {
                assert_eq!(c.subspan, ProseSpan::Payload);
                assert_eq!(c.reference_payload.as_deref(), credit.then_some(first));
            }
        }
        let grounded = reference.grounded_plan_line();
        let repeated_plan = [grounded.trim(); 3].join(" ");
        let observation = driver.chitchat_ask_observation(0);
        let turn = CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            plan: repeated_plan.clone(),
            observation: portia_sql::session::format_observation_wire_chunk(&observation)?
                .into_string(),
            action: ObservedTurnStep::accepted(Mode::Ask, question),
            operator_reply: None,
        };
        let mut spans =
            super::super::tests::recorded_turn(&tokenizer, &policy, 0, style, Mode::Ask, question);
        for span in &mut spans {
            use portia_core::relay::RelayPhase;
            if let portia_runtime::EpisodeSpanKind::AssistantRelaySpan { phase, .. } = span.kind {
                let text = match phase {
                    RelayPhase::PlanBody => format!(" {repeated_plan}\n"),
                    RelayPhase::ThinkingBody => format!("{repeated_plan}</think>"),
                    _ => continue,
                };
                span.token_ids = tokenizer.tokenize_str(&text);
                span.text = text;
            }
        }
        let verified =
            replay::verify_turn(&spans, 0, 0, &turn, style, &policy, &mut Default::default())?;
        let got = observe(
            &mut rows,
            &unit.tree,
            node,
            &driver,
            &pre,
            &[],
            &[],
            &turn,
            &verified.payload,
            &spans,
            0..verified.next,
            &tokenizer,
            style,
            unit.fold.world_id,
            "report",
            "transcript",
        )?;
        assert_eq!(got.is_some(), !style.is_post_think());
        if let Some(c) = got {
            assert_eq!(c.subspan, ProseSpan::Plan);
            assert_eq!(c.reference_payload, Some(format!(" {}", grounded.trim())));
        }
    }
    Ok(())
}

#[test]
fn shortened_result_and_abstain_require_the_correct_local_sql_witness() -> Result<()> {
    let (units, _, _) = build_procedural_work_units(
        InteractionChannel::HumanColleague,
        None,
        4,
        317,
        None,
        None,
        1,
        false,
    )?;
    for mode in [Mode::Result, Mode::Abstain] {
        let (unit, node) = units
            .iter()
            .find_map(|u| {
                u.tree
                    .nodes
                    .iter()
                    .find(|n| {
                        let suitable = matches!(
                            (&n.oracle, mode),
                            (NodeOracleSpec::ReadQuery { .. }, Mode::Result)
                                | (
                                    NodeOracleSpec::DiagnosticAbstain {
                                        trap: AbstainTrapKind::MissingKeyZeroRows,
                                        ..
                                    },
                                    Mode::Abstain
                                )
                        );
                        suitable
                            && n.parent_node_id().is_none()
                            && n.reference_steps
                                .first()
                                .is_some_and(|s| s.mode == Mode::Probe)
                            && n.reference_steps.last().is_some_and(|s| {
                                s.mode == mode
                                    && (mode == Mode::Abstain
                                        || s.payload.starts_with("RETURN rows\n"))
                            })
                    })
                    .map(|n| (u, n))
            })
            .with_context(|| format!("missing synthetic cold-start {mode:?} room"))?;
        let reference_sql = match &node.oracle {
            NodeOracleSpec::ReadQuery { reference_sql, .. } => reference_sql,
            NodeOracleSpec::DiagnosticAbstain {
                diagnostic_probe_sql,
                ..
            } => diagnostic_probe_sql,
            _ => unreachable!(),
        };
        let reference = node.reference_steps.last().unwrap();
        let summary = terminal_body(mode, &reference.payload)
            .context("expected a terminal prose reference")?
            .1;
        let directory = tempfile::tempdir()?;
        let before = directory.path().join("pre.sqlite");
        write_node_pre_state_sqlite_file(&unit.tree.world, node, &before)?;
        for matches_request in [false, true] {
            let after = directory.path().join(format!("{matches_request}.sqlite"));
            std::fs::copy(&before, &after)?;
            let mut driver = LiveSqlSessionDriver::open(
                portia_sql::DbTarget::SqliteFile(after),
                portia_core::SessionWritePolicy::ConfirmWrites,
            )?;
            node_runner::warm_driver_for_node(&mut driver, node, &[])?;
            let mut earlier = Vec::new();
            for step in &node.reference_steps[..node.reference_steps.len() - 1] {
                let sql = if step.mode == Mode::Read && !matches_request {
                    format!(
                        "SELECT * FROM ({}) AS candidates WHERE 1=0;",
                        reference_sql.trim_end().trim_end_matches(';')
                    )
                } else {
                    step.payload.clone()
                };
                let obs = driver.execute_turn(step.mode, &sql, |_| {
                    Ok(portia_core::SessionInterruptReply::ApproveWrite)
                });
                ensure!(obs.ok, "synthetic historical step rejected: {sql}");
                let wire = portia_sql::session::format_observation_wire_chunk(&obs)?.into_string();
                earlier.push(EvidenceTurn::from_recorded(
                    node_runner::observed_action(step.mode, &sql, &obs),
                    &wire,
                ));
            }
            let selector = if matches_request { "rows" } else { "empty" };
            let repeated = [summary; 3].join("\n");
            let body = if mode == Mode::Result {
                format!("RETURN {selector}\nSummary: {repeated}")
            } else {
                repeated
            };
            let obs = driver.execute_turn(mode, &body, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            ensure!(obs.ok, "generated live {mode:?} action was rejected");
            let t = CompactNodeTranscriptTurn {
                thinking_budget_forced: false,
                plan: ".".into(),
                operator_reply: None,
                action: node_runner::observed_action(mode, &body, &obs),
                observation: portia_sql::session::format_observation_wire_chunk(&obs)?
                    .into_string(),
            };
            let teacher = Teacher {
                tree: &unit.tree,
                node,
                driver: &driver,
                pre_sqlite: &before,
                inherited: &[],
                earlier: &earlier,
            };
            assert_eq!(teacher.settles(&t, summary)?, matches_request);
            assert!(!teacher.settles(&t, "A further check will be needed.")?);
        }
    }
    Ok(())
}
