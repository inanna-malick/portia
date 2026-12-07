//! Reopen recorded prefixes on the exact recurrent worker and measure fit evidence.
use anyhow::{Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::{EvidenceRole, SqlRolloutGate};
use portia_core::relay::{BankResolutionPolicy, RelayPhase, TURN_CLOSE_SUFFIX, POST_THINK_TURN_OPEN_PREFILL};
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner, QwenTurnWireStyle};
use portia_lab::nursery_cmd::scenario_tree::{
    self, CompactNodeTranscriptTurn, ProceduralTreeRunConfig, RecordedSqlRoom, ReportSchemaVersion,
};
use portia_lab::test_support::{
    assemble_oracle_obligations, build_procedural_work_units, fit_evidence,
    harvest_single_procedural_node, process_room, synthetic_router_tokenizer,
    OnPolicyOracleHarvester, RegisteredReports, Rows,
};
use portia_lab::test_support::{execute_single_scenario_node, node_write_policy, observed_action, NodeParentFrontier};
use portia_nursery::procedural_sql::{ObservedTurnStep, ScenarioBranchNode, WorldPartition};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql_types::EpistemicRuleTag as Rule;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

fn recorded_turn(
    tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    index: usize,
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
                POST_THINK_TURN_OPEN_PREFILL.into(),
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

fn settled_fixture(spans: &[EpisodeWireSpan], turns: &[CompactNodeTranscriptTurn], tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy) -> Result<Vec<EpisodeWireSpan>> {
    let mut settled = Vec::new();
    let mut records = Vec::new();
    for span in spans {
        if let EpisodeSpanKind::AssistantRelaySpan { turn_index, span_index, phase } = span.kind {
            records.push(portia_core::relay::PenSpanRecord {
                thinking_budget_forced: span.thinking_budget_forced,
                step_index: span_index, phase, pen: span.pen, producer_bank: span.producer_bank,
                consumer_bank: span.resolved_bank, text: span.text.clone(), token_ids: span.token_ids.clone(),
            });
            if phase == RelayPhase::TurnComplete {
                let mut folded = portia_runtime::fold_settled_turn_from_recorded_spans(
                    turn_index, turns[turn_index].action.mode(), &records, policy)?;
                folded[0].token_ids = tokenizer.tokenize_str(&folded[0].text);
                settled.extend(folded);
                records.clear();
            }
        } else {
            settled.push(span.clone());
        }
    }
    Ok(settled)
}

fn recorded_observation(
    tokenizer: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    turn_index: usize,
    event_id: String,
    mode: Mode,
    text: String,
) -> EpisodeWireSpan {
    let is_ok = !matches!(
        portia_sql::session::parse_sql_tool_response_wire(&text),
        Ok(portia_sql::session::ParsedSqlToolResponse::Error { .. })
    );
    let requested_bank = CartridgeBank::tool_observation(is_ok);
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

fn test_plan(family: &str, target: usize, style: portia_core::QwenTurnWireStyle) -> portia_sql_recipes::LoweredSqlCircuitPlan {
    use portia_core::{CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind};
    let topology = portia_compiler::ir::PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(family, &"1".repeat(64), &"2".repeat(64), ComputeDtype::Float32, None).unwrap(),
        layer_attention_kinds: (0..(target + 1)).map(|i| if i % 4 == 3 { LayerAttentionKind::FullGqa } else { LayerAttentionKind::GatedDeltaNet }).collect(),
        tie_word_embeddings: false, passthrough_rotary_dim: 4,
        rmsnorm_convention: Default::default(), query_layout: Default::default(),
    };
    let tokenizer = portia_sql_recipes::load_sql_tokenizer(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/portia-sql-recipes/tests/fixtures/sql_recipe_tokenizer.json"),
    ).unwrap();
    portia_sql_recipes::elaborate_sql_scale_circuit_plan(&tokenizer, &topology, portia_sql_recipes::SqlRecipeHardware{d_model:1024,gqa:portia_arch::qwen_config::GroupedQueryHeads::try_new(4,2),head_dim:128}, None, target, None, style).unwrap()
}
#[path = "rollout_live/payload.rs"]
mod payload;

fn recurrent_worker(dir: &Path) -> Result<portia_runtime::StdioQwenWorkerClient> {
    let source = dir.join("forward.py");
    // One numerical recurrent cell driven exclusively by the exact replay token sequence.
    // Its two output hooks exercise production RPCs; the report supplies no activations.
    std::fs::write(
        &source,
        r#"import json, sys
slots={"default":0}
pending={}
for line in sys.stdin:
    q=json.loads(line)
    op=q["op"]
    slot=q.get("kv_slot") or "default"
    if op=="clone_kv_slot":
        src=q.get("src_kv_slot") or "default"
        dst=q.get("dst_kv_slot") or "default"
        existed=src in slots
        if existed:
            slots[dst]=slots[src]
            pending[dst]=pending.get(src,"")
        reply={"status":"kv_slot_cloned","src_kv_slot":src,"dst_kv_slot":dst,"existed":existed}
    elif op in ("drop_kv_slot","reset_session"):
        pending.pop(slot,None)
        if op=="reset_session":
            slots[slot]=0
            reply={"status":"prefilled","token_ids":[]}
        else:
            existed=slots.pop(slot,None) is not None
            reply={"status":"kv_slot_dropped","kv_slot":slot,"existed":existed}
    elif op=="generate_raw_tokens":
        text=".</think>"
        ids=list(text.encode())
        for t in ids: slots[slot]=(257*slots[slot]+t+1)%65521
        reply=dict(status="generated_raw_tokens", emitted_token_ids=ids, text=text,
                   stop_reason={"kind":"stop_delimiter"})
    elif op=="sample_token":
        grammar=q.get("grammar_spec")
        if q["phase"]=="ModeLabel":
            if grammar:
                assert grammar["kind"]=="literal_set",q
                labels=[s for s in grammar["spec"] if s.endswith("]")]
                pending[slot]=labels[slots[slot]%len(labels)]
        else:
            assert q["phase"]=="PlanBody",q
            if grammar: pending[slot]=" Check.\n"
        piece=pending[slot][0]
        pending[slot]=pending[slot][1:]
        reply={"status":"sampled_token","token_id":ord(piece),"token_piece":piece,"top_token_ids":[ord(piece)]}
    else:
        assert op in ("prefill","prefill_untraced","consume_token"),q
        if q.get("reset_kv"): slots[slot]=0
        ids=[q["token_id"]] if op=="consume_token" else ([t for b in q.get("token_batches",[]) for t in b] or list(q["text"].encode()))
        for t in ids: slots[slot]=(257*slots[slot]+t+1)%65521
        state=slots[slot]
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
    let (units, _, _) = build_procedural_work_units(
        InteractionChannel::HumanColleague,
        None,
        1,
        317,
        None,
        None,
        1,
        false,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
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
    let tokenizer = synthetic_router_tokenizer(&[
        b"\n\n[MODE:".to_vec(),
        b" Ins".to_vec(),
        b"schema".to_vec(),
        b"schema undisclosed".to_vec(),
    ])?;
    let mut h =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 2, 10)?;
    h.active_trajectory_id = unit.fold.world_id;
    let mut driver = LiveSqlSessionDriver::from_backend(
        portia_nursery::procedural_sql::open_node_pre_state_backend(&unit.tree.world, node)?,
        node_write_policy(node),
    )?;
    driver.set_interaction_channel(unit.tree.channel);
    driver.set_current_date(unit.tree.world.session_date());
    let mut spans = recorded_entry(&tokenizer, &policy, node, &driver);
    let socket = &mut spans[0];
    let split = socket.text.find(" undisclosed)").context("missing socket descriptor")?;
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
        let action = observed_action(mode, sql, &obs);
        turns.push(CompactNodeTranscriptTurn {
            thinking: ".".into(),
            thinking_budget_forced: false,
            plan: "Check.".into(),
            operator_reply: None,
            action,
            observation: wire.clone(),
        });
        let mut active = recorded_turn(
            &tokenizer,
            &policy,
            index,
            mode,
            sql,
        );
        let router_open = active.iter_mut().find(|s| matches!(s.kind,
            EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::PostThinkingPrefill, .. })).unwrap();
        let mut split_ids = tokenizer.tokenize_str("\n");
        split_ids.extend(tokenizer.tokenize_str("\n[MODE:"));
        assert_ne!(split_ids, tokenizer.tokenize_str(&router_open.text));
        router_open.token_ids = split_ids;
        spans.extend(active);
        let observation = recorded_observation(
            &tokenizer,
            &policy,
            index,
            obs.event_id.clone(),
            mode,
            wire,
        );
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
    let mut receipt = execute_single_scenario_node(
        &unit.tree,
        node,
        None,
        &NodeParentFrontier::root(),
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
    receipt.kv_entry = Some(scenario_tree::ParentKvEntry::Cold);
    receipt.wire_style = Some(QwenTurnWireStyle::PostThinkDirect);
    receipt.turns = turns;
    receipt.turns_executed = receipt.turns.len();
    receipt.rollout = Some(RecordedSqlRoom {
        provenance_sha256: "a".repeat(64),
        settled_spans: settled_fixture(&spans, &receipt.turns, &tokenizer, &policy)?,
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
    harvest_single_procedural_node(&mut h, &unit.tree, node.node_id())?;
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
    let room = receipt.rollout.as_ref().unwrap();
    for (&row, (source, spans)) in &rows.by_row {
        let current = source.turn_index;
        let history = room.settled_spans.iter().take_while(|s| !matches!(s.kind,
            EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. } if turn_index == current));
        let thinking = room.spans.iter().skip_while(|s| !matches!(s.kind,
            EpisodeSpanKind::AssistantRelaySpan { turn_index, .. } if turn_index == current))
            .take_while(|s| !matches!(s.kind,
                EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::ModeLabel, .. }));
        let expected = history.chain(thinking).flat_map(|s|
            s.token_ids.iter().map(move |&id| (s.requested_bank, s.resolved_bank, id)));
        let imported = spans.iter().flat_map(|s|
            s.token_ids.iter().map(move |&id| (s.requested_bank, s.bank, id)));
        assert!(expected.eq(imported), "router row {row} replayed a different prefix at turn {current}");
        assert!(spans[0].token_ids.starts_with(&recorded_socket_ids));
        let state = spans
            .iter()
            .flat_map(|s| &s.token_ids)
            .fold(0u64, |s, &id| (257 * s + u64::from(id) + 1) % 65521) as f64
            / 65521.;
        assert_eq!(h.pre_rows.row(row)?.to_vec(), [state, 1.]);
        assert_eq!(h.res_rows.row(row)?.to_vec(), [state, 2.]);
    }
    let style = QwenTurnWireStyle::PostThinkDirect;
    let plan = test_plan(
        "Qwen/Qwen3.5-0.8B-Base",
        23,
        style,
    );
    let assembled = assemble_oracle_obligations(
        &h,
        &rows,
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
    let evidence = fit_evidence(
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
