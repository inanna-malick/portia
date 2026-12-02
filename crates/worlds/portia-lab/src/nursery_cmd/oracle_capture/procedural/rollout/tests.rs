use super::*;
use crate::nursery_cmd::scenario_tree::{
    node_runner, CompactNodeTranscriptTurn, ProceduralTreeRunConfig, RecordedSqlRoom,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::{EvidenceRole, SqlRolloutGate};
use portia_core::relay::{BankResolutionPolicy, RelayPhase, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL};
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
    if style.is_post_think() {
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
    } else {
        schedule.push((
            TurnOpenPrefill,
            PenOwner::HarnessPen,
            CartridgeBank::OrientTrunk,
            None,
            TURN_OPEN_PREFILL.into(),
        ));
    }
    schedule.push((
        ModeLabel,
        PenOwner::RouterPen,
        CartridgeBank::OrientTrunk,
        Some(CartridgeBank::OrientTrunk),
        format!(" {}]", mode.as_str()),
    ));
    if !style.is_post_think() {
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
    }
    let after = if style.is_post_think() {
        "\n"
    } else {
        "</think>\n"
    };
    schedule.extend([
        (
            PostPlanPrefill,
            PenOwner::HarnessPen,
            CartridgeBank::ModePayload(mode),
            None,
            format!("{after}{}\n", route.open_tag()),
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
        plan: ".".into(),
        operator_reply: None,
        action: ObservedTurnStep::Probe {
            sql: "SHOW TABLES;".into(),
        },
        observation: String::new(),
    };
    assert_eq!(
        replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut Default::default())?.payload,
        "SHOW TABLES;"
    );
    let last_body = spans.len() - 2;
    assert_eq!(spans[last_body].text, ">");
    spans[last_body].requested_bank = CartridgeBank::ModePayload(Mode::Probe);
    assert!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut Default::default()).is_err());
    Ok(())
}

#[test]
fn measured_rollout_preserves_partial_final_and_nudged_ask_latches() -> Result<()> {
    use portia_core::SessionInterruptReply::{ClarifyAnswer, PartialClarification, PrematureAskNudge};
    use portia_nursery::procedural_sql::{calibration_corpus_for_channel, InteractionChannel};
    use portia_sql::session::format_observation_wire_chunk;

    let mut corpus = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 317, None);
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
            plan: ".".into(),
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
        plan: ".".into(),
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
        plan: ".".into(),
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
    let mut requests = replay::PrefillRequests::Logical;
    let verified = replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut requests)?;
    assert_eq!(verified.observation, Some(&spans[index]));
    assert_eq!(verified.next, spans.len());

    spans[index].requested_bank = CartridgeBank::Base;
    assert!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut requests).is_err());
    let mut historical = replay::PrefillRequests::HistoricalUndetermined;
    replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut historical)?;
    assert_eq!(historical, replay::PrefillRequests::HistoricalResolved);
    spans[index].requested_bank = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::ToolObs);
    assert!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut historical).is_err());
    let mounted = BankResolutionPolicy::AllRequestedMounted;
    let mut steered = recorded_turn(&tokenizer, &mounted, 0, style, mode, sql);
    let mut observation = recorded_observation(
        &tokenizer, &mounted, 0, "probe-0".into(), mode, receipt.observation.clone(),
    );
    observation.requested_bank = CartridgeBank::Base;
    observation.resolved_bank = CartridgeBank::Base;
    steered.push(observation);
    assert!(replay::verify_turn(&steered, 0, 0, &receipt, style, &mounted, &mut historical).is_err());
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
        None,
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

    let mut corpus =
        calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 317, None);
    let tree = corpus.pop().context("missing calibration tree")?;
    let root = tree
        .nodes
        .iter()
        .find(|n| n.parent_node_id().is_none())
        .context("missing root")?;
    let mut driver = tree.world.open_session_driver(false, false, &[])?;
    driver.set_read_only(false)?;
    driver.set_interaction_channel(InteractionChannel::HumanColleague);
    let socket = driver.session_socket();
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?;
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let mut spans = recorded_entry(&tokenizer, &policy, root, &driver);
    let mut requests = replay::PrefillRequests::Logical;
    assert_eq!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests)?, 2);
    let requested_user = spans[1].requested_bank;
    spans[1].requested_bank = CartridgeBank::Base;
    assert!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests).is_err());
    spans[1].requested_bank = requested_user;
    let historical = spans[0].text.replace(
        " (<sql> tool connected, schema undisclosed)",
        " (schema undisclosed)",
    );
    assert_ne!(historical, spans[0].text);
    spans[0].text = historical.clone();
    spans[0].token_ids = tokenizer.tokenize_str(&historical);
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    assert_eq!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests)?, 2);
    assert_eq!(requests, replay::PrefillRequests::Logical);
    spans[1].requested_bank = CartridgeBank::Base;
    assert_eq!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests)?, 2);
    let mut inherited = requests;
    assert_eq!(inherited, replay::PrefillRequests::HistoricalResolved);
    assert!(replay::verify_entry(
        &spans, root, &driver, &BankResolutionPolicy::AllRequestedMounted, None, &mut requests
    ).is_err());
    let child = tree.nodes.iter().find(|n| n.parent_node_id() == Some(root.node_id())).context("missing warm child")?;
    let mut warm = recorded_entry(&tokenizer, &policy, child, &driver);
    assert!(replay::verify_entry(&warm, child, &driver, &policy, None, &mut inherited).is_err());
    warm[0].requested_bank = CartridgeBank::Base;
    assert_eq!(replay::verify_entry(&warm, child, &driver, &policy, None, &mut inherited)?, 1);
    spans[1].requested_bank = requested_user;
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
        historical.replace("schema undisclosed", "schema available"),
        format!("{historical}{}", spans[1].text),
    ] {
        spans[0].token_ids = tokenizer.tokenize_str(&wire);
        spans[0].text = wire;
        replay::check_span_bytes(&spans, &tokenizer, &policy)?;
        assert!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests).is_err());
    }
    spans[0].token_ids = tokenizer.tokenize_str(&historical);
    spans[0].text = historical;
    spans[1].text.push(' ');
    spans[1].token_ids = tokenizer.tokenize_str(&spans[1].text);
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    assert!(replay::verify_entry(&spans, root, &driver, &policy, None, &mut requests).is_err());
    Ok(())
}

mod payload;

fn recurrent_worker(dir: &Path) -> Result<portia_runtime::StdioQwenWorkerClient> {
    let source = dir.join("forward.py");
    // One numerical recurrent cell driven exclusively by the exact replay token sequence.
    // Its two output hooks exercise production RPCs; the report supplies no activations.
    std::fs::write(
        &source,
        r#"import json, sys
state=0
plan_pos=0
slots={}
for line in sys.stdin:
    q=json.loads(line)
    op=q["op"]
    if op=="clone_kv_slot":
        src=q.get("src_kv_slot") or "default"
        dst=q.get("dst_kv_slot") or "default"
        if src=="default": slots[dst]=state
        if dst=="default": state=slots[src]
        reply={"status":"kv_slot_cloned","src_kv_slot":src,"dst_kv_slot":dst,"existed":True}
    elif op in ("drop_kv_slot","reset_session"):
        if op=="reset_session": state=0
        reply={"status":"kv_slot_dropped","kv_slot":q.get("kv_slot") or "default","existed":True} if op=="drop_kv_slot" else {"status":"prefilled","token_ids":[]}
    elif op=="sample_token":
        assert q["phase"]=="PlanBody",q
        piece=" Check.\n"[plan_pos]
        plan_pos=(plan_pos+1)%8
        reply={"status":"sampled_token","token_id":ord(piece),"token_piece":piece,"top_token_ids":[ord(piece)]}
    else:
        assert op in ("prefill","prefill_untraced","consume_token"),q
        if q.get("reset_kv"): state=0
        if q.get("text")=="\nPlan:": plan_pos=0
        ids=[q["token_id"]] if op=="consume_token" else ([t for b in q.get("token_batches",[]) for t in b] or list(q["text"].encode()))
        for t in ids: state=(257*state+t+1)%65521
        layers={str(l):{"pre_mlp":[state/65521,1],"residual":[state/65521,2]} for l in q.get("capture_layers",[])}
        reply={"status":"consumed_token" if op=="consume_token" else "prefilled","token_ids":ids,"captured_layers":layers,"top_token_ids":[80]}
    print(json.dumps(reply),flush=True)
"#,
    )?;
    let mut worker = portia_runtime::StdioQwenWorkerClient::spawn_shell(&format!(
        "python3 -u {}",
        source.display()
    ))?;
    worker.load_manifest_from_cartridge_path(None)?;
    Ok(worker)
}

#[test]
fn measured_rollout_merges_prospective_spin_and_rejection_into_separate_router_groups() -> Result<()>
{
    use portia_nursery::procedural_sql::{InteractionChannel, NodeOracleSpec, StepHarvestRole};
    let (units, _, _) = super::super::build_procedural_work_units(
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
                    n.parent_node_id().is_none()
                        && matches!(n.oracle, NodeOracleSpec::ReadQuery { .. })
                        && n.reference_steps.iter().any(|s| {
                            s.harvest_role == StepHarvestRole::Harvest(Rule::R4ResultReadonlyAnswer)
                        })
                        && n.reference_steps.first().is_some_and(|s| {
                            s.harvest_role == StepHarvestRole::Harvest(Rule::R1ProbeCatalogInitial)
                        })
                })
                .map(|n| (u, n))
        })
        .context("missing cold read calibration room")?;
    let scratch = tempfile::tempdir()?;
    let mut worker = recurrent_worker(scratch.path())?;
    let policy = worker.bank_resolution_policy();
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[
            b" Ins".to_vec(),
            b"(schema".to_vec(),
            b"(schema undisclosed)".to_vec(),
        ],
        b"<eos>",
    )?;
    let mut h =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 2, 10);
    h.active_trajectory_id = unit.fold.world_id;
    let mut driver = unit.tree.world.open_session_driver(false, false, &[])?;
    portia_nursery::procedural_sql::apply_turn_world_events(&mut driver, node)?;
    driver.set_read_only(node.is_read_only())?;
    driver.set_interaction_channel(unit.tree.channel);
    let mut spans = recorded_entry(&tokenizer, &policy, node, &driver);
    spans[1].requested_bank = CartridgeBank::Base;
    let socket = &mut spans[0];
    socket.text = socket.text.replace(
        " (<sql> tool connected, schema undisclosed)",
        " (schema undisclosed)",
    );
    let split = socket
        .text
        .find(" undisclosed)")
        .context("missing historical socket notice")?;
    let (before, after) = socket.text.split_at(split);
    let mut recorded_socket_ids = tokenizer.tokenize_str(before);
    recorded_socket_ids.extend(tokenizer.tokenize_str(after));
    assert_ne!(recorded_socket_ids, tokenizer.tokenize_str(&socket.text));
    assert!(recorded_socket_ids.iter().any(|&id| id > 256));
    socket.token_ids.clone_from(&recorded_socket_ids);
    let mut turns = Vec::new();
    let mut record = |mode, sql: &str| -> Result<()> {
        let index = turns.len();
        let obs = driver.execute_turn(mode, sql, |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        });
        let wire = portia_sql::session::format_observation_wire_chunk(&obs)?.into_string();
        let action = node_runner::observed_action(mode, sql, &obs);
        turns.push(CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            plan: "Check.".into(),
            operator_reply: None,
            action,
            observation: wire.clone(),
        });
        spans.extend(recorded_turn(
            &tokenizer,
            &policy,
            index,
            QwenTurnWireStyle::PreThinkWithPlan,
            mode,
            sql,
        ));
        let mut observation = recorded_observation(
            &tokenizer,
            &policy,
            index,
            obs.event_id.clone(),
            mode,
            wire,
        );
        if observation.resolved_bank == CartridgeBank::Base {
            observation.requested_bank = CartridgeBank::Base;
        }
        spans.push(observation);
        Ok(())
    };
    for s in node
        .reference_steps
        .iter()
        .take_while(|s| s.mode == Mode::Probe)
    {
        record(Mode::Probe, &s.payload)?;
    }
    record(Mode::Read, "SELECT nonexistent FROM absent;")?;
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
        unreachable!()
    };
    let wrong = format!(
        "SELECT * FROM ({}) AS candidates WHERE 1 = 0;",
        reference_sql.trim_end_matches(';')
    );
    record(Mode::Read, &wrong)?;
    record(Mode::Read, reference_sql)?;
    record(Mode::Read, reference_sql)?;
    let sweep = portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default())?;
    let mut receipt = node_runner::execute_single_scenario_node(
        &unit.tree,
        node,
        None,
        &node_runner::NodeParentFrontier::root(),
        &sweep,
        &ProceduralTreeRunConfig {
            self_check: true,
            structural_only: true,
            ..Default::default()
        },
        None,
        0,
        None,
    )?
    .receipt;
    assert!(
        turns
            .iter()
            .any(|t| matches!(&t.action,ObservedTurnStep::Read{sql} if sql == &wrong)),
        "counterexample must serve a genuine, complete but insufficient cursor"
    );
    receipt.wire_style = Some(QwenTurnWireStyle::PreThinkWithPlan);
    receipt.turns = turns;
    receipt.turns_executed = receipt.turns.len();
    receipt.rollout = Some(RecordedSqlRoom {
        provenance_sha256: "a".repeat(64),
        transcript_sha256: "b".repeat(64),
        spans,
    });
    // Exercise immutable registration on the same observed room used below.
    let bank_sha = "d".repeat(64);
    let mut document = serde_json::json!({
        "schema_version": ReportSchemaVersion::V3, "bank_partition": WorldPartition::CalibrationTrain,
        "bank_content_sha256": bank_sha, "bank_inventory": {
            (unit.tree.tree_id.clone()): { "episode_index": unit.tree.episode_index,
                "domain_slug":unit.tree.world.domain_slug(), "nodes":[&node.coord] }
        },
        "model_id":"fixture", "seed":317, "jobs":1, "branch_factor":1, "max_depth":1,
        "self_check":false, "elapsed_sec":0, "total_episodes":1, "overall":scenario_tree::BucketStats::default(),
        "by_schema_trait":{}, "by_task_kind":{}, "by_language":{}, "by_depth":{}, "retained_failures":[],
        "episodes":[{"episode_index":unit.tree.episode_index, "tree_id":unit.tree.tree_id,
            "domain_slug":unit.tree.world.domain_slug(), "schema_trait":unit.tree.world.schema_trait_slug(),
            "table_count":unit.tree.world.table_count(), "columns_per_table":unit.tree.world.columns_per_table(),
            "explored_nodes":1, "passed_nodes":0, "failed_nodes":1, "nodes":[&receipt]}]
    });
    let a = scratch.path().join("report-a.json");
    let copy = scratch.path().join("report-a-copy.json");
    let b = scratch.path().join("report-b.json");
    let bytes_a = serde_json::to_vec(&document)?;
    let sha_a = format!("{:x}", Sha256::digest(&bytes_a));
    std::fs::write(&a, &bytes_a)?;
    std::fs::write(&copy, &bytes_a)?;
    document["elapsed_sec"] = 1.into();
    let bytes_b = serde_json::to_vec(&document)?;
    let sha_b = format!("{:x}", Sha256::digest(&bytes_b));
    std::fs::write(&b, &bytes_b)?;
    let registered = |p: &Path| (p.to_owned(), bank_sha.clone());
    assert!(RegisteredReports::new(&[])?.reports.is_empty());
    assert_eq!(RegisteredReports::new(&[registered(&a)])?.reports.len(), 1);
    let frozen = RegisteredReports::new(&[registered(&b), registered(&copy), registered(&a), registered(&a)])?;
    assert_eq!(frozen.reports.keys().cloned().collect::<BTreeSet<_>>(), BTreeSet::from([sha_a.clone(), sha_b.clone()]));
    assert!(RegisteredReports::new(&[(b.clone(), "0".repeat(64))]).is_err());
    std::fs::write(&a, b"broken after registration")?;
    assert_eq!(frozen.reports[&sha_a].report.elapsed_sec, 0);
    assert_eq!(frozen.reports[&sha_b].report.elapsed_sec, 1);
    assert!(RegisteredReports::new(&[registered(&a)]).is_err());
    super::super::harvest_single_procedural_node(&mut h, &unit.tree, node.node_id())?;
    let reference_rows = h.row_trajectory_ids.len();
    assert!(reference_rows > 0);
    let mut rows = Rows::default();
    process_room(
        &mut h,
        &tokenizer,
        &unit.tree,
        node,
        &receipt,
        None,
        scratch.path(),
        &sha_a,
        &bank_sha,
        None,
        &mut rows,
    )?;
    let acquired = h.pre_rows.len();
    let duplicate = tempfile::tempdir()?;
    process_room(
        &mut h, &tokenizer, &unit.tree, node, &receipt, None, duplicate.path(),
        &sha_b, &bank_sha, None, &mut rows,
    )?;
    assert_eq!(h.pre_rows.len(), acquired);
    assert!(rows.by_row.values().all(|(record, _)| {
        record.additional_report_transcripts.get(&sha_b) == Some(&record.transcript_sha256)
    }));
    let gates = rows.by_row
        .values()
        .map(|(s, _)| (s.gate, s.warranted))
        .collect::<Vec<_>>();
    assert_eq!(
        gates,
        [
            (SqlRolloutGate::Uninspected, Rule::R1ProbeCatalogInitial),
            (SqlRolloutGate::Uninspected, Rule::R2aProbeAfterCatalog),
            (
                SqlRolloutGate::SqlRejection,
                Rule::R3cReadRepairAfterSqlError
            ),
            (SqlRolloutGate::SettledRead, Rule::R4ResultReadonlyAnswer)
        ]
    );
    for (&row, (_, spans)) in &rows.by_row {
        assert!(spans[0].token_ids.starts_with(&recorded_socket_ids));
        let state = spans
            .iter()
            .flat_map(|s| &s.token_ids)
            .fold(0u64, |s, &id| (257 * s + u64::from(id) + 1) % 65521) as f64
            / 65521.;
        assert_eq!(h.pre_rows.row(row)?.to_vec(), [state, 1.]);
        assert_eq!(h.res_rows.row(row)?.to_vec(), [state, 2.]);
    }
    let style = QwenTurnWireStyle::PreThinkWithPlan;
    let plan = crate::nursery_cmd::oracle_capture::contract_tests::test_plan(
        "Qwen/Qwen3.5-0.8B-Base",
        23,
        style,
    );
    let assembled = crate::nursery_cmd::oracle_capture::obligations::assemble_oracle_obligations(
        &h,
        unit.tree.channel,
        2,
        128,
        256,
        &plan,
        &tokenizer,
    )?;
    let obligations = assembled.obligations;
    let orient_slot = |rule: Rule| {
        obligations
            .iter()
            .find(|o| o.obligation_id == rule.as_str())
            .unwrap()
            .slots
    };
    assert_ne!(
        orient_slot(Rule::R1ProbeCatalogInitial),
        orient_slot(Rule::R4ResultReadonlyAnswer)
    );
    let evidence = super::super::fit_evidence(
        &units,
        &h,
        &obligations,
        &plan,
        &Default::default(),
        Vec::new(),
        &rows,
    )?;
    let mut distinct_historical_positives = 0;
    for (&i, (row, prefix)) in &rows.by_row {
        let name = row.warranted.as_str();
        assert!(i >= reference_rows);
        assert_eq!(evidence.physical_histories.rollout_rows[&i], *row);
        if let Some(ordinal) = evidence.stages[name]
            .iter()
            .position(|r| r.row == i && r.role == EvidenceRole::Positive)
        {
            let tape = evidence.physical_histories.rows[name][ordinal].unwrap();
            assert_eq!(&evidence.physical_histories.tapes[tape].spans, prefix);
            distinct_historical_positives += 1;
        } else {
            // A byte-identical cold router cursor can already be present in the reference path.
            assert_eq!(row.gate, SqlRolloutGate::Uninspected);
        }
    }
    assert!(distinct_historical_positives >= 2);
    assert!(evidence.stages[Rule::R4ResultReadonlyAnswer.as_str()]
        .iter()
        .any(|r| r.row < reference_rows && r.role == EvidenceRole::Positive));
    let sealed = vec![evidence.semantic_binding()?.unwrap()];
    let mut changed = evidence;
    changed
        .physical_histories
        .rollout_rows
        .get_mut(rows.by_row.keys().next().unwrap())
        .unwrap()
        .pre_action_sqlite_sha256 = "f".repeat(64);
    assert!(changed.verify_semantic_binding(Some(&sealed)).is_err());
    let mut changed = receipt;
    changed.turns[1].observation = changed.turns[0].observation.clone();
    let dir = tempfile::tempdir()?;
    assert!(process_room(
        &mut h,
        &tokenizer,
        &unit.tree,
        node,
        &changed,
        None,
        dir.path(),
        "x",
        "y",
        None,
        &mut Rows::default()
    )
    .is_err());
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
    for tree in
        calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 6, 317, None)
    {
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
            let mut driver = tree.world.open_session_driver(false, false, &[])?;
            sql::apply_turn_world_events(&mut driver, node)?;
            driver.set_interaction_channel(tree.channel);
            driver.set_read_only(node.is_read_only())?;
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
        plan: ".".into(),
        observation: String::new(),
        operator_reply: None,
    };
    replay::check_span_bytes(&spans, &tokenizer, &policy)?;
    assert_eq!(replay::verify_turn(&spans, 0, 0, &receipt, style, &policy, &mut Default::default())?.payload, sql);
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
        Ok(MeasuredRow { target: 8, auxiliary: Some(5) })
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
        assert_eq!((previous.target, previous.auxiliary), (8, Some(5)));
        Ok(MeasuredRow { target: 9, auxiliary: Some(6) })
    })?;
    let mut different = prefix.to_vec();
    different[0].token_ids.push(32);
    rows.observe(record, 3, target, &different, |previous| {
        assert!(previous.is_none(), "a different consumed input reused the previous fork");
        Ok(MeasuredRow { target: 10, auxiliary: Some(7) })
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
