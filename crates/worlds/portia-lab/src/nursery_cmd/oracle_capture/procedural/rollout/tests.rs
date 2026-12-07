use super::*;
use crate::nursery_cmd::scenario_tree::{
    node_runner, CompactNodeTranscriptTurn,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::SqlRolloutGate;
use portia_core::relay::{BankResolutionPolicy, RelayPhase, TURN_CLOSE_SUFFIX};
use portia_core::{KvPrefillDisposition, PenOwner, QwenTurnWireStyle};
use portia_runtime::EpisodeSpanKind;

pub(super) fn recorded_turn(
    tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    index: usize,
    style: QwenTurnWireStyle,
    mode: Mode,
    payload: &str,
) -> Vec<EpisodeWireSpan> {
    use RelayPhase::*;
    let route = mode.route_tag();
    let mut schedule = Vec::new();
    schedule.extend([
        (
            TurnOpenPrefill,
            PenOwner::HarnessPen,
            CartridgeBank::ThinkingStance,
            None,
            style.turn_open_prefill().into(),
        ),
        (
            ThinkingBody,
            PenOwner::PayloadPen,
            CartridgeBank::ThinkingStance,
            Some(CartridgeBank::ThinkingStance),
            ".</think>".into(),
        ),
        (
            PostThinkingPrefill,
            PenOwner::HarnessPen,
            CartridgeBank::OrientTrunk,
            None,
            portia_core::relay::POST_THINK_MODE_OPEN_FRAMING.into(),
        ),
    ]);
    schedule.push((
        ModeLabel,
        PenOwner::RouterPen,
        CartridgeBank::OrientTrunk,
        Some(CartridgeBank::OrientTrunk),
        format!(" {}]", mode.as_str()),
    ));
    schedule.extend([
        (
            PostModePrefill,
            PenOwner::HarnessPen,
            CartridgeBank::ModePlan(mode),
            None,
            "\nPlan:".into(),
        ),
        (
            PlanBody,
            PenOwner::PayloadPen,
            CartridgeBank::ModePlan(mode),
            Some(CartridgeBank::ModePlan(mode)),
            " Check.\n".into(),
        ),
    ]);
    schedule.extend([
        (
            PostPlanPrefill,
            PenOwner::HarnessPen,
            CartridgeBank::ModePayload(mode),
            None,
            format!("{}\n", route.open_tag()),
        ),
        (
            PayloadBody,
            PenOwner::PayloadPen,
            CartridgeBank::ModePayload(mode),
            Some(CartridgeBank::ModePayload(mode)),
            payload.into(),
        ),
        (
            PayloadBody,
            PenOwner::PayloadPen,
            CartridgeBank::ModePayload(mode),
            Some(CartridgeBank::ModePayload(mode)),
            format!("\n{}", route.close_tag().trim_end_matches('>')),
        ),
        (
            PayloadBody,
            PenOwner::PayloadPen,
            CartridgeBank::Base,
            Some(CartridgeBank::ModePayload(mode)),
            ">".into(),
        ),
        (
            TurnComplete,
            PenOwner::HarnessPen,
            CartridgeBank::Base,
            None,
            TURN_CLOSE_SUFFIX.into(),
        ),
    ]);
    schedule
        .into_iter()
        .enumerate()
        .map(
            |(span_index, (phase, pen, requested, producer, text))| EpisodeWireSpan {
                thinking_budget_forced: false,
                kind: EpisodeSpanKind::AssistantRelaySpan {
                    turn_index: index,
                    span_index,
                    phase,
                },
                pen,
                requested_bank: requested,
                resolved_bank: policy.resolve(requested),
                producer_bank: producer.map(|b| policy.resolve(b)),
                inferred_mode: None,
                token_ids: tokenizer.tokenize_str(&text),
                text,
                captured_layers: Default::default(),
                captured_sites: Default::default(),
            },
        )
        .collect()
}

#[test]
fn measured_rollout_reopens_exact_stock_post_thinking_and_multitoken_close() -> Result<()> {
    let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let style = QwenTurnWireStyle::PostThinkDirect;
    let mut spans = recorded_turn(&tok, &policy, 0, style, Mode::Probe, "SHOW TABLES;");
    let receipt = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: ".".into(),
        plan: "Check.".into(),
        operator_reply: None,
        action: ObservedTurnStep::Probe {
            sql: "SHOW TABLES;".into(),
        },
        observation: String::new(),
    };
    assert_eq!(
        replay::verify_turn(&spans, 0, 0, &receipt, style, &policy)?.payload,
        "SHOW TABLES;"
    );
    let last_body = spans.len() - 2;
    assert_eq!(spans[last_body].text, ">");
    spans[last_body].requested_bank = CartridgeBank::ModePayload(Mode::Probe);
    assert!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy).is_err());
    Ok(())
}

#[test]
fn settled_rollout_verifies_the_observed_271_and_noncanonical_close_segmentation() -> Result<()> {
    let mut merges: Vec<_> = (0..14).map(|i| format!("padding{i}").into_bytes()).collect();
    merges.extend([b"\n\n".to_vec(), b"</sql>".to_vec(), b"]\n".to_vec()]);
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>")?;
    let policy = BankResolutionPolicy::AllRequestedMounted;
    let style = QwenTurnWireStyle::PostThinkDirect;
    let sql = "SELECT 1;";
    let mut active = recorded_turn(&tokenizer, &policy, 2, style, Mode::Read, sql);
    // The router consumes the mode word, then a single ]\n BPE on the plan bank.
    let mode_label = active.iter().position(|s| s.pen == PenOwner::RouterPen).unwrap();
    active[mode_label].text = " Read".into();
    active[mode_label].token_ids = tokenizer.tokenize_str(" Read");
    let mut close = active[mode_label].clone();
    close.text = "]\n".into();
    close.token_ids = tokenizer.tokenize_str("]\n");
    assert_eq!(close.token_ids.len(), 1);
    close.requested_bank = CartridgeBank::ModePlan(Mode::Read);
    close.resolved_bank = policy.resolve(close.requested_bank);
    active.insert(mode_label + 1, close);
    let framing = &mut active[mode_label + 2];
    framing.text = "Plan:".into();
    framing.token_ids = tokenizer.tokenize_str("Plan:");
    for (i, span) in active.iter_mut().enumerate() {
        if let EpisodeSpanKind::AssistantRelaySpan { span_index, .. } = &mut span.kind {
            *span_index = i;
        }
    }
    let plan = active.iter_mut().find(|s| s.text == " Check.\n").unwrap();
    plan.text.push('\n');
    plan.token_ids = tokenizer.tokenize_str(&plan.text);
    assert_eq!(plan.token_ids.last(), Some(&271));
    let receipt = CompactNodeTranscriptTurn {
        thinking: ".".into(),
        thinking_budget_forced: false,
        plan: "Check.".into(),
        operator_reply: None,
        action: ObservedTurnStep::Read { sql: sql.into() },
        observation: String::new(),
    };
    replay::check_span_bytes(&active, &tokenizer, &policy)?;
    let turn = replay::verify_turn(&active, 0, 2, &receipt, style, &policy)?;
    let mut settled = turn.settled.clone();
    settled[0].token_ids = tokenizer.tokenize_str(&settled[0].text);
    assert_eq!(replay::verify_settled(&turn, &settled, &tokenizer)?, 5);
    assert!(settled[2].token_ids.ends_with(&[271]));
    assert!(settled[3].text.ends_with("</sql"));
    assert!(settled[4].text.starts_with('>'));
    let mut reencoded = settled.clone();
    reencoded[2].token_ids.pop();
    reencoded[2].token_ids.extend([10, 10]);
    assert!(replay::verify_settled(&turn, &reencoded, &tokenizer).is_err());
    settled[4].requested_bank = CartridgeBank::ModePayload(Mode::Read);
    assert!(replay::verify_settled(&turn, &settled, &tokenizer).is_err());
    Ok(())
}

#[test]
fn measured_rollout_preserves_partial_final_and_nudged_ask_latches() -> Result<()> {
    use portia_core::SessionInterruptReply::{ClarifyAnswer, PartialClarification, PrematureAskNudge};
    use portia_nursery::procedural_sql::{calibration_corpus_for_channel, InteractionChannel};
    use portia_sql::session::format_observation_wire_chunk;

    let mut corpus = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        1,
        317,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    let tree = corpus.pop().context("missing calibration tree")?;
    let mut node = tree.nodes.first().context("missing root")?.clone();
    let driver = || -> Result<LiveSqlSessionDriver> {
        let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE items (qty INTEGER);", portia_core::SessionWritePolicy::ConfirmWrites)?;
        driver.mark_all_tables_probed()?;
        Ok(driver)
    };
    let mut live = driver()?;
    let mut replayed = driver()?;
    let question = "Which quantity should I use?";
    let answer = "  The recorded answer.  ";
    for (index, reply) in [PartialClarification(answer.into()), ClarifyAnswer(answer.into())].into_iter().enumerate() {
        assert!(live.legal_modes()?.as_slice().contains(&Mode::Ask));
        assert!(replayed.legal_modes()?.as_slice().contains(&Mode::Ask));
        let obs = live.execute_turn(Mode::Ask, question, |_| Ok(reply.clone()));
        assert!(obs.ok);
        let mut turn = CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            thinking: ".".into(),
            plan: "Check.".into(),
            action: node_runner::observed_action(Mode::Ask, question, &obs),
            observation: format_observation_wire_chunk(&obs)?.into_string(),
            operator_reply: Some(reply.clone()),
        };
        let encoded = serde_json::to_vec(&turn)?;
        let opened = serde_json::from_slice(&encoded)?;
        replay::execute(&mut replayed, &opened, question, index, None, &node)?;
        assert_eq!(replayed.legal_modes()?.as_slice(), live.legal_modes()?.as_slice());
        assert_eq!(replayed.legal_modes()?.as_slice().contains(&Mode::Ask), index == 0);

        turn.operator_reply = Some(PrematureAskNudge(answer.into()));
        assert!(replay::execute(&mut driver()?, &turn, question, 0, None, &node).is_err());
        turn.operator_reply = None;
        assert!(replay::execute(&mut driver()?, &turn, question, 0, None, &node).is_err());
        if index == 1 {
            node.ask_reply = Some(answer.to_owned());
            let mut legacy = driver()?;
            replay::execute(&mut legacy, &turn, question, 0, None, &node)?;
            assert!(!legacy.legal_modes()?.as_slice().contains(&Mode::Ask));
        }
    }
    let mut live = driver()?;
    let nudge = PrematureAskNudge("Inspect a quantity first.".into());
    let obs = live.execute_turn(Mode::Ask, question, |_| Ok(nudge.clone()));
    let turn = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: ".".into(),
        plan: "Check.".into(),
        action: node_runner::observed_action(Mode::Ask, question, &obs),
        observation: format_observation_wire_chunk(&obs)?.into_string(),
        operator_reply: Some(nudge),
    };
    let mut replayed = driver()?;
    replay::execute(&mut replayed, &turn, question, 0, None, &node)?;
    assert!(!replayed.legal_modes()?.as_slice().contains(&Mode::Ask));
    let observed = replayed.execute_turn(Mode::Read, "SELECT qty FROM items;", |_| unreachable!());
    assert!(observed.ok);
    assert!(replayed.legal_modes()?.as_slice().contains(&Mode::Ask));

    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let mut ok_live = driver()?;
    let ok_obs = ok_live.execute_turn(Mode::Read, "SELECT qty FROM items;", |_| unreachable!());
    assert!(ok_obs.ok);
    let ok_turn = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: ".".into(),
        plan: "Read.".into(),
        action: node_runner::observed_action(Mode::Read, "SELECT qty FROM items;", &ok_obs),
        observation: format_observation_wire_chunk(&ok_obs)?.into_string(),
        operator_reply: None,
    };
    let mut ok_span = recorded_observation(
        &tokenizer,
        &policy,
        0,
        ok_obs.event_id.clone(),
        Mode::Read,
        ok_turn.observation.clone(),
    );
    replay::execute(&mut driver()?, &ok_turn, "SELECT qty FROM items;", 0, Some(&ok_span), &node)?;
    ok_span.requested_bank = CartridgeBank::tool_observation(false);
    assert!(
        replay::execute(&mut driver()?, &ok_turn, "SELECT qty FROM items;", 0, Some(&ok_span), &node).is_err(),
        "ok observation must reject ToolObsError bank during replay"
    );

    let mut err_live = driver()?;
    let bad_sql = "SELECT missing_col FROM items;";
    let err_obs = err_live.execute_turn(Mode::Read, bad_sql, |_| unreachable!());
    assert!(!err_obs.ok);
    let err_turn = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: ".".into(),
        plan: "Read.".into(),
        action: node_runner::observed_action(Mode::Read, bad_sql, &err_obs),
        observation: format_observation_wire_chunk(&err_obs)?.into_string(),
        operator_reply: None,
    };
    let mut err_span = recorded_observation(
        &tokenizer,
        &policy,
        0,
        err_obs.event_id.clone(),
        Mode::Read,
        err_turn.observation.clone(),
    );
    // Legacy V3 reports recorded `requested_bank = Prefill:ToolObs` with `resolved_bank = Base`.
    replay::execute(&mut driver()?, &err_turn, bad_sql, 0, Some(&err_span), &node)?;
    err_span.resolved_bank = CartridgeBank::tool_observation(true);
    assert!(
        replay::execute(&mut driver()?, &err_turn, bad_sql, 0, Some(&err_span), &node).is_err(),
        "errored observation must reject non-Base-resolved ToolObs bank during replay"
    );
    err_span.requested_bank = CartridgeBank::tool_observation(false);
    err_span.resolved_bank = CartridgeBank::tool_observation(false);
    replay::execute(&mut driver()?, &err_turn, bad_sql, 0, Some(&err_span), &node)?;
    Ok(())
}

fn recorded_observation(
    tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    turn_index: usize,
    event_id: String,
    mode: Mode,
    text: String,
) -> EpisodeWireSpan {
    let requested_bank = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::ToolObs);
    EpisodeWireSpan {
        thinking_budget_forced: false,
        kind: EpisodeSpanKind::ToolObservation {
            turn_index,
            event_id,
            route: mode.route_tag(),
        },
        pen: PenOwner::HarnessPen,
        requested_bank,
        resolved_bank: policy.resolve(requested_bank),
        producer_bank: None,
        inferred_mode: Some(mode),
        token_ids: tokenizer.tokenize_str(&text),
        text,
        captured_layers: Default::default(),
        captured_sites: Default::default(),
    }
}

#[test]
fn measured_rollout_preserves_tool_observation_origin_when_resolved_to_base() -> Result<()> {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let style = QwenTurnWireStyle::PostThinkDirect;
    let mode = Mode::Probe;
    let sql = "SHOW TABLES;";
    let mut spans = recorded_turn(&tokenizer, &policy, 0, style, mode, sql);
    let receipt = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: ".".into(),
        plan: "Check.".into(),
        operator_reply: None,
        action: ObservedTurnStep::Probe { sql: sql.into() },
        observation: portia_core::ObservationWireChunk::from_tool_response_text(mode, "items")
            .into_string(),
    };
    let index = spans.len();
    spans.push(recorded_observation(
        &tokenizer,
        &policy,
        0,
        "probe-0".into(),
        mode,
        receipt.observation.clone(),
    ));
    assert_eq!(spans[index].resolved_bank, CartridgeBank::Base);
    let verified = replay::verify_turn(&spans, 0, 0, &receipt, style, &policy)?;
    assert_eq!(verified.observation, Some(&spans[index]));
    assert_eq!(verified.next, spans.len());

    spans[index].requested_bank = CartridgeBank::Base;
    assert!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy).is_err());
    let mounted = BankResolutionPolicy::AllRequestedMounted;
    let mut steered = recorded_turn(&tokenizer, &mounted, 0, style, mode, sql);
    let mut observation = recorded_observation(
        &tokenizer, &mounted, 0, "probe-0".into(), mode, receipt.observation.clone(),
    );
    observation.requested_bank = CartridgeBank::Base;
    observation.resolved_bank = CartridgeBank::Base;
    steered.push(observation);
    assert!(replay::verify_turn(&steered, 0, 0, &receipt, style, &mounted).is_err());
    Ok(())
}

fn recorded_entry(
    tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
) -> Vec<EpisodeWireSpan> {
    portia_runtime::partition_task_prompt_prefill_spans(
        &node.user_prompt,
        if node.parent_node_id().is_none() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        },
        policy,
        Some(driver.session_socket()),
    )
    .into_iter()
    .map(|part| EpisodeWireSpan {
        thinking_budget_forced: false,
        kind: part.kind(node.depth()),
        pen: PenOwner::HarnessPen,
        requested_bank: part.requested_bank,
        resolved_bank: part.resolved_bank,
        producer_bank: None,
        inferred_mode: None,
        token_ids: tokenizer.tokenize_str(&part.text),
        text: part.text,
        captured_layers: Default::default(),
        captured_sites: Default::default(),
    })
    .collect()
}

#[test]
fn measured_rollout_socket_accepts_only_the_issued_descriptor_and_exact_prompt() -> Result<()> {
    use portia_nursery::procedural_sql::{calibration_corpus_for_channel, InteractionChannel};
    use portia_sql_types::{SessionAccessMode, SqlDialectKind, SqlSessionSocket};

    let mut corpus = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        1,
        317,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    let tree = corpus.pop().context("missing calibration tree")?;
    let root = tree
        .nodes
        .iter()
        .find(|n| n.parent_node_id().is_none())
        .context("missing root")?;
    let mut driver = tree.world.open_session_driver(false, false, &[])?;
    driver.set_interaction_channel(InteractionChannel::HumanColleague);
    let socket = driver.session_socket();
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let mut spans = recorded_entry(&tokenizer, &policy, root, &driver);
    assert_eq!(replay::verify_entry(&spans, root, &driver, &policy, true)?, 2);
    let requested_user = spans[1].requested_bank;
    spans[1].requested_bank = CartridgeBank::Base;
    assert!(replay::verify_entry(&spans, root, &driver, &policy, true).is_err());
    spans[1].requested_bank = requested_user;
    let canonical = spans[0].clone();
    let child = tree.nodes.iter().find(|n| n.parent_node_id() == Some(root.node_id())).context("missing warm child")?;
    let warm = recorded_entry(&tokenizer, &policy, child, &driver);
    assert_eq!(replay::verify_entry(&warm, child, &driver, &policy, false)?, 1);
    assert!(replay::verify_entry(&warm, child, &driver, &policy, true).is_err());
    assert!(replay::verify_entry(&spans, root, &driver, &policy, false).is_err());
    for wire in [
        SqlSessionSocket {
            dialect: SqlDialectKind::Postgres,
            ..socket
        }
        .system_envelope(),
        SqlSessionSocket {
            access: SessionAccessMode::ReadOnly,
            ..socket
        }
        .system_envelope(),
        SqlSessionSocket {
            caller: InteractionChannel::SubagentIpc,
            ..socket
        }
        .system_envelope(),
        canonical.text.replace("- Probe:", "- Read:"),
        format!("{}{}", canonical.text, spans[1].text),
    ] {
        spans[0].token_ids = tokenizer.tokenize_str(&wire);
        spans[0].text = wire;
        replay::check_span_bytes(&spans, &tokenizer, &policy)?;
        assert!(replay::verify_entry(&spans, root, &driver, &policy, true).is_err());
    }
    spans[0] = canonical;
    spans[1].text.push(' ');
    spans[1].token_ids = tokenizer.tokenize_str(&spans[1].text);
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    assert!(replay::verify_entry(&spans, root, &driver, &policy, true).is_err());
    Ok(())
}

#[test]
fn measured_rollout_settled_ask_and_abstain_require_their_own_public_sqlite_witness() -> Result<()>
{
    use portia_nursery::procedural_sql as sql;
    use portia_nursery::procedural_sql::{
        calibration_corpus_for_channel, InteractionChannel, StepHarvestRole,
    };
    let mut needed = BTreeSet::from([Rule::R6AskAmbiguousCandidates, Rule::R7aAbstainFkRestrict]);
    let dir = tempfile::tempdir()?;
    for tree in calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        6,
        317,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    ) {
        for node in tree.nodes.iter().filter(|n| n.parent_node_id().is_none()) {
            let Some((index, rule)) =
                node.reference_steps
                    .iter()
                    .enumerate()
                    .find_map(|(i, step)| match step.harvest_role {
                        StepHarvestRole::Harvest(r)
                            if needed.contains(&r)
                                && i > 0
                                && node.reference_steps[i - 1].mode == Mode::Read =>
                        {
                            Some((i, r))
                        }
                        _ => None,
                    })
            else {
                continue;
            };
            let pre = dir
                .path()
                .join(format!("{}-{}.sqlite", tree.tree_id, node.node_id()));
            sql::write_node_pre_state_sqlite_file(&tree.world, node, &pre)?;
            let mut driver = LiveSqlSessionDriver::open(
                portia_sql::DbTarget::SqliteFile(pre.clone()), node_runner::node_write_policy(node),
            )?;
            driver.set_interaction_channel(tree.channel);
            driver.set_current_date(tree.world.session_date());
            let mut history = Vec::new();
            for step in &node.reference_steps[..index] {
                let (action, wire, _) = super::super::apply_driver_effect(&mut driver, step)?;
                history.push(EvidenceTurn::from_recorded(action, &wire));
            }
            if warrant::classify(&tree, node, &driver, &pre, &[], &history, Mode::Read)?
                == Some((SqlRolloutGate::SettledRead, rule))
            {
                needed.remove(&rule);
            }
        }
        if needed.is_empty() {
            break;
        }
    }
    assert!(
        needed.is_empty(),
        "no historically warranted settled-read witness for {needed:?}"
    );
    Ok(())
}

#[test]
fn measured_rollout_keeps_split_utf8_payload_tokens_on_their_sampled_records() -> Result<()> {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b"\n\xf0".to_vec(), b"\x9f\xa6".to_vec()], b"<eos>",
    )?;
    let trie = tokenizer.tok_env().tok_trie();
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let style = QwenTurnWireStyle::PostThinkDirect;
    let sql = "SELECT '\n🦑';";
    let mut spans = recorded_turn(&tokenizer, &policy, 0, style, Mode::Read, sql);
    let payload = spans.iter().position(|s| s.text == sql).unwrap();
    let template = spans[payload].clone();
    let parts: &[(&[u8], &str)] = &[
        (b"SELECT '", "SELECT '"),
        (b"\n\xf0", "\n"),
        (b"\x9f\xa6", ""),
        (b"\x91", "🦑"),
        (b"';", "';"),
    ];
    spans.splice(payload..=payload, parts.iter().map(|&(raw, display)| EpisodeWireSpan {
        thinking_budget_forced: false,
        token_ids: trie.greedy_tokenize(raw),
        text: display.into(),
        ..template.clone()
    }));
    for (index, span) in spans.iter_mut().enumerate() {
        if let EpisodeSpanKind::AssistantRelaySpan { span_index, .. } = &mut span.kind {
            *span_index = index;
        }
    }
    let receipt = CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        action: ObservedTurnStep::Read { sql: sql.into() },
        thinking: ".".into(),
        plan: "Check.".into(),
        observation: String::new(),
        operator_reply: None,
    };
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    assert_eq!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy)?.payload, sql);
    let empty = payload + 2;
    assert_eq!(spans[empty].token_ids.len(), 1);
    assert_eq!(spans[empty].requested_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(spans[empty].resolved_bank, CartridgeBank::Base);

    let mut moved = spans.clone();
    let delayed = std::mem::take(&mut moved[empty + 1].text);
    moved[empty].text = delayed;
    assert!(replay::check_span_bytes(&moved, &tokenizer, &policy).is_err());
    let mut altered = spans.clone();
    altered[empty].token_ids = trie.greedy_tokenize(b"\x9f\xa5");
    assert!(replay::check_span_bytes(&altered, &tokenizer, &policy).is_err());
    spans[empty].resolved_bank = CartridgeBank::ThinkingStance;
    assert!(replay::check_span_bytes(&spans, &tokenizer, &policy).is_err());
    Ok(())
}

#[test]
fn measured_rollout_resets_utf8_carry_on_prefill_and_rejects_unacknowledged_empty_pieces() -> Result<()> {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let turn = recorded_turn(&tokenizer, &policy, 0, QwenTurnWireStyle::PostThinkDirect, Mode::Read, "SELECT 1;");
    let sample = turn.iter().find(|s| s.text == "SELECT 1;").unwrap();
    let piece = |raw: &[u8], text: &str| EpisodeWireSpan {
        thinking_budget_forced: false,
        token_ids: tokenizer.tok_env().tok_trie().greedy_tokenize(raw),
        text: text.into(),
        ..sample.clone()
    };
    let mut spans = [piece(b"\xc3", ""), turn[0].clone(), piece(b"\xa9", "�")];
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    spans[2].text = "é".into();
    assert!(replay::check_span_bytes(&spans, &tokenizer, &policy).is_err());
    spans[0].token_ids.clear();
    assert!(replay::check_span_bytes(&spans[..1], &tokenizer, &policy).is_err());
    Ok(())
}

#[test]
fn shared_measured_rollout_reuses_only_the_physical_fork_and_preserves_distinct_targets() -> Result<()> {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let turn = recorded_turn(&tokenizer, &BankResolutionPolicy::UnpatchedBaseTrunk, 0,
        QwenTurnWireStyle::PostThinkDirect, Mode::Read, "SELECT 1;");
    let router = turn.iter().position(|span| span.pen == PenOwner::RouterPen).unwrap();
    let prefix = &turn[..router];
    let target = turn[router].token_ids[0];
    let mut record = RolloutRowSource {
        report_sha256: "a".repeat(64), bank_sha256: "b".repeat(64),
        transcript_sha256: "c".repeat(64), additional_report_transcripts: BTreeMap::new(),
        pre_action_sqlite_sha256: "d".repeat(64), tree_id: "test-tree".into(),
        node_id: 0, turn_index: 0, gate: SqlRolloutGate::Uninspected,
        attempted: Mode::Read, warranted: Rule::R1ProbeCatalogInitial,
    };
    let mut rows = Rows::default();
    rows.observe(record.clone(), 3, target, prefix, |previous| {
        assert!(previous.is_none());
        Ok(MeasuredRow { target: 8, measurement: 5 })
    })?;
    record.report_sha256 = "e".repeat(64);
    record.transcript_sha256 = "f".repeat(64);
    rows.observe(record.clone(), 3, target, prefix, |_| panic!("duplicate physical measurement"))?;
    assert_eq!(rows.by_row[&8].0.additional_report_transcripts[&record.report_sha256], record.transcript_sha256);
    let mut wrong = record.clone();
    wrong.transcript_sha256 = "0".repeat(64);
    assert!(rows.observe(wrong, 3, target, prefix, |_| unreachable!()).is_err());
    assert!(rows.observe(record.clone(), 4, target, prefix, |_| unreachable!()).is_err());
    let mut wrong = record.clone();
    wrong.warranted = Rule::R4ResultReadonlyAnswer;
    assert!(rows.observe(wrong, 3, target, prefix, |_| unreachable!()).is_err());

    record.attempted = Mode::Probe;
    rows.observe(record.clone(), 3, target, prefix, |previous| {
        let previous = previous.context("different sampled continuation lost the measured fork")?;
        assert_eq!((previous.target, previous.measurement), (8, 5));
        Ok(MeasuredRow { target: 9, measurement: 5 })
    })?;
    let mut different = prefix.to_vec();
    different[0].token_ids.push(32);
    rows.observe(record, 3, target, &different, |previous| {
        assert!(previous.is_none(), "a different consumed input reused the previous fork");
        Ok(MeasuredRow { target: 10, measurement: 7 })
    })?;
    assert_eq!(rows.by_row.len(), 3);
    Ok(())
}

#[test]
fn measured_rollout_inventory_binds_a_registered_report_even_without_new_rows() -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::FitEvidence;
    let mut evidence = FitEvidence::default();
    assert!(evidence.semantic_binding()?.is_none());
    evidence.physical_histories.rollout_reports.insert("a".repeat(64), "b".repeat(64));
    assert!(!evidence.physical_histories.is_empty());
    let sealed = [evidence.semantic_binding()?.unwrap()];
    evidence.verify_semantic_binding(Some(&sealed))?;
    evidence.physical_histories.rollout_reports.clear();
    assert!(evidence.verify_semantic_binding(Some(&sealed)).is_err());
    Ok(())
}
