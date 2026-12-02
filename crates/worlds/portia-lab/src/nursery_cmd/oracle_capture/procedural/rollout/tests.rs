use super::*;
use crate::nursery_cmd::scenario_tree::{
    node_runner, CompactNodeTranscriptTurn, ProceduralTreeRunConfig, RecordedSqlRoom,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::{EvidenceRole, SqlRolloutGate};
use portia_core::relay::{BankResolutionPolicy, RelayPhase, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL};
use portia_core::{KvPrefillDisposition, PenOwner, QwenTurnWireStyle};
use portia_runtime::EpisodeSpanKind;

fn recorded_turn(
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
        plan: ".".into(),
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
        plan: ".".into(),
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
    Ok(())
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
    let source = scratch.path().join("forward.py");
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
    let policy = worker.bank_resolution_policy();
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b" Ins".to_vec()], b"<eos>")?;
    let mut h =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 2, 10);
    h.active_trajectory_id = unit.fold.world_id;
    let mut driver = unit.tree.world.open_session_driver(false, false, &[])?;
    portia_nursery::procedural_sql::apply_turn_world_events(&mut driver, node)?;
    driver.set_read_only(node.is_read_only())?;
    driver.set_interaction_channel(unit.tree.channel);
    let parts = portia_runtime::partition_task_prompt_prefill_spans(
        &node.user_prompt,
        KvPrefillDisposition::ResetSessionKv,
        &policy,
        Some(driver.session_socket()),
        None,
    );
    let mut spans: Vec<_> = parts
        .iter()
        .map(|part| EpisodeWireSpan {
            kind: part.kind(0),
            pen: PenOwner::HarnessPen,
            requested_bank: part.requested_bank,
            resolved_bank: part.resolved_bank,
            producer_bank: None,
            inferred_mode: None,
            text: part.text.clone(),
            token_ids: tokenizer.tokenize_str(&part.text),
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        })
        .collect();
    let mut turns = Vec::new();
    let mut record = |mode, sql: &str| -> Result<()> {
        let index = turns.len();
        let obs = driver.execute_turn(mode, sql, |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        });
        let wire = portia_sql::session::format_observation_wire_chunk(&obs)?.into_string();
        let action = node_runner::observed_action(mode, sql, &obs);
        turns.push(CompactNodeTranscriptTurn {
            plan: "Check.".into(),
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
        spans.push(recorded_observation(
            &tokenizer,
            &policy,
            index,
            obs.event_id.clone(),
            mode,
            wire,
        ));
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
    let receipt_dir = tempfile::tempdir()?;
    let mut receipt = node_runner::execute_single_scenario_node(
        &unit.tree,
        node,
        None,
        &node_runner::NodeParentFrontier::root(),
        receipt_dir.path(),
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
    super::super::harvest_single_procedural_node(&mut h, &unit.tree, node.node_id())?;
    let reference_rows = h.row_trajectory_ids.len();
    assert!(reference_rows > 0);
    let mut rows = Rows::new();
    process_room(
        &mut h,
        &tokenizer,
        &unit.tree,
        node,
        &receipt,
        None,
        scratch.path(),
        &"c".repeat(64),
        &"d".repeat(64),
        &mut rows,
    )?;
    let gates = rows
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
    for (&row, (_, spans)) in &rows {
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
    for (&i, (row, prefix)) in &rows {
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
        .get_mut(rows.keys().next().unwrap())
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
        &mut Rows::new()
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
