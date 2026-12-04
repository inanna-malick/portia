//! The recorded cursor returned by SQLite determines the duty of this completed Read.
use super::*;
use portia_nursery::procedural_sql::{
    tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
    NodeOracleSpec, ProceduralSqlWorld,
};

fn single_token_payload_records(
    tok: &TokenizerHarness,
    policy: &BankResolutionPolicy,
    index: usize,
    mode: Mode,
    body: &str,
) -> Vec<EpisodeWireSpan> {
    let mut records = Vec::new();
    for s in recorded_turn(
        tok,
        policy,
        index,
        QwenTurnWireStyle::PreThinkWithPlan,
        mode,
        body,
    ) {
        if matches!(
            s.kind,
            EpisodeSpanKind::AssistantRelaySpan {
                phase: RelayPhase::PayloadBody,
                ..
            }
        ) {
            for id in &s.token_ids {
                let mut step = s.clone();
                step.text = String::from_utf8(tok.tok_env().tok_trie().decode(&[*id])).unwrap();
                step.token_ids = vec![*id];
                records.push(step);
            }
        } else {
            records.push(s);
        }
    }
    for (i, record) in records.iter_mut().enumerate() {
        if let EpisodeSpanKind::AssistantRelaySpan { span_index, .. } = &mut record.kind {
            *span_index = i;
        }
    }
    records
}

#[test]
fn committed_read_fork_measures_pre_token_state_and_restores_exact_pair_in_fit_evidence(
) -> Result<()> {
    let tree = try_operational_tree(
        ProceduralSqlWorld::from_causal(
            WorldPartition::CalibrationTrain,
            77,
            CausalWorldState {
                projection: DbProjectionOp::Rollup {
                    retry_fanout: false,
                    period_closed: false,
                },
                operational_rows: 24.try_into()?,
                disturbances: Default::default(),
            },
        ),
        InteractionChannel::HumanColleague,
        0,
    )?;
    let (units, _, _) = super::super::super::build_procedural_work_units(
        tree.channel,
        None,
        1,
        77,
        Some(std::slice::from_ref(&tree)),
        None,
        1,
        false,
    )?;
    let node = &tree.nodes[0];
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
        unreachable!()
    };
    let wrong = format!("{} LIMIT 1;", reference_sql.trim_end_matches(';'));
    let dir = tempfile::tempdir()?;
    let mut worker = recurrent_worker(dir.path())?;
    let policy = worker.bank_resolution_policy();
    let tokenizer = crate::nursery_cmd::oracle_capture::checkpoint::synthetic_router_tokenizer(
        &[b" LIMIT 1".to_vec(), b";\n</sql>".to_vec()],
    )?;
    let mut driver = LiveSqlSessionDriver::from_backend(
        portia_nursery::procedural_sql::open_node_pre_state_backend(&tree.world, node)?,
        node_runner::node_write_policy(node),
    )?;
    driver.set_interaction_channel(tree.channel);
    let mut spans = recorded_entry(&tokenizer, &policy, node, &driver);
    let mut turns = Vec::new();
    for step in &node.reference_steps {
        let payload = if step.mode == Mode::Read && step.payload == *reference_sql {
            wrong.as_str()
        } else {
            &step.payload
        };
        let obs = driver.execute_turn(step.mode, payload, |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        });
        assert!(obs.ok, "{:?}", obs.error);
        let i = turns.len();
        let observation = portia_sql::session::format_observation_wire_chunk(&obs)?.into_string();
        turns.push(CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            plan: "Check.".into(),
            operator_reply: None,
            action: node_runner::observed_action(step.mode, payload, &obs),
            observation: observation.clone(),
        });
        spans.extend(single_token_payload_records(
            &tokenizer, &policy, i, step.mode, payload,
        ));
        spans.push(recorded_observation(
            &tokenizer,
            &policy,
            i,
            obs.event_id,
            step.mode,
            observation,
        ));
    }
    let mut receipt = node_runner::execute_single_scenario_node(
        &tree,
        node,
        None,
        &node_runner::NodeParentFrontier::root(),
        &portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default())?,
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
    receipt.kv_entry = Some(scenario_tree::ParentKvEntry::Cold);
    receipt.wire_style = Some(QwenTurnWireStyle::PreThinkWithPlan);
    receipt.turns_executed = turns.len();
    receipt.turns = turns;
    receipt.rollout = Some(RecordedSqlRoom {
        provenance_sha256: "1".repeat(64),
        transcript_sha256: "3".repeat(64),
        spans,
    });
    let mut h =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 2, 10)?;
    h.active_trajectory_id = units[0].fold.world_id;
    super::super::super::harvest_single_procedural_node(&mut h, &tree, node.node_id())?;
    let mut rows = Rows::default();
    for sha in ["a".repeat(64), "b".repeat(64)] {
        let replay = tempfile::tempdir()?;
        let bank = "c".repeat(64);
        process_room(
            &mut h,
            &tokenizer,
            &tree,
            node,
            &receipt,
            None,
            replay.path(),
            &sha,
            &bank,
            None,
            &mut rows,
        )?;
        rows.reports.insert(sha, bank);
    }
    let plan = crate::nursery_cmd::oracle_capture::contract_tests::test_plan(
        "Qwen/Qwen3.5-0.8B-Base",
        23,
        QwenTurnWireStyle::PreThinkWithPlan,
    );
    let evidence = super::super::super::fit_evidence(
        &units,
        &h,
        &[],
        &plan,
        &Default::default(),
        Vec::new(),
        &rows,
    )?;
    let key = portia_compiler::cartridge_compile::gpu_fit::PayloadCorrectionDuty::Read.leaf_name();
    let measured = &evidence.physical_histories.payload_readouts[key];
    assert_eq!(measured.len(), 1);
    let (&id, pairs) = measured.first_key_value().unwrap();
    let pair = pairs.first().unwrap();
    assert_eq!(pair.preferred.get(), tokenizer.tokenize_str(";\n</sql>")[0]);
    assert_eq!(pair.sampled.get(), tokenizer.tokenize_str(" LIMIT 1")[0]);
    let source = &evidence.physical_histories.payload_forks[&id];
    assert_eq!(source.len(), 2);
    assert!(source.iter().all(|w| w.payload_byte_offset
        == reference_sql.trim_end_matches(';').len()
        && w.allowed_tokens >= 2));
    let labels = &evidence.stages[key];
    assert!(labels.iter().any(|r| r.role == EvidenceRole::Negative));
    let pos = labels
        .iter()
        .find(|r| r.role == EvidenceRole::Positive)
        .unwrap();
    let tape = &evidence.physical_histories.tapes[id];
    assert_eq!(
        tape.spans.last().unwrap().requested_bank,
        CartridgeBank::ModePayload(Mode::Read)
    );
    let state = tape
        .spans
        .iter()
        .flat_map(|s| &s.token_ids)
        .fold(0u64, |x, &id| (257 * x + u64::from(id) + 1) % 65521) as f64
        / 65521.;
    assert_eq!(h.pre_rows.row(pos.row)?.to_vec(), [state, 1.]);
    assert_eq!(h.res_rows.row(pos.row)?.to_vec(), [state, 2.]);
    Ok(())
}
