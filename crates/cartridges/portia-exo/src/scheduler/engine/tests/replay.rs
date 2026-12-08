use super::*;

#[tokio::test]
async fn resume_persisted_root_hardens_cold_fallback_drift_transport_err_dangling_children_and_ui_turns(
) {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let sb0 = attach_test_sandbox(&tmp).await;
    let mut boot_worker = ResumeProbeWorker::default();
    boot_worker
        .scripted_turns
        .push(build_read_span_output(enc.as_ref()));

    let mut cfg = ActorSchedulerConfig::default();
    cfg.resource_profile.breakpoints.pause_every_turns = 1;

    let mut sched0 = ActorScheduler::boot_root(
        &mut boot_worker,
        sb0,
        "Inspect src/lib.rs",
        TmlReasoningEffort::XHigh099,
        cfg.clone(),
        42,
        Arc::clone(&enc),
    )
    .await
    .unwrap();
    let r0 = sched0.run_until_root_done(&mut boot_worker).await.unwrap();
    assert_eq!(r0.total_turns_executed, 1);

    let mut persisted = sched0.node(&ActorNodeId::root()).unwrap().episode.clone();
    // Stamp a snapshot on the tree so we can verify cold fallback clears stale snapshots:
    stamp_tail_post_replay_snapshot(&mut persisted.context_tree, SnapshotId::new("stale_snap"));

    // (d) Dangling live child actors (`active_children > 0` or `has_suspended_children`) fail closed:
    let mut dangling_active = persisted.clone();
    dangling_active.epistemic.active_children = 2;
    let sb_d1 = attach_test_sandbox(&tmp).await;
    let err_active = ActorScheduler::resume_persisted_root(
        &mut boot_worker,
        sb_d1,
        dangling_active,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("active_children > 0 must fail closed");
    assert!(matches!(
        err_active,
        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
    ));

    let mut dangling_susp = persisted.clone();
    dangling_susp.epistemic.has_suspended_children = true;
    let sb_d2 = attach_test_sandbox(&tmp).await;
    let err_susp = ActorScheduler::resume_persisted_root(
        &mut boot_worker,
        sb_d2,
        dangling_susp,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("has_suspended_children must fail closed");
    assert!(matches!(
        err_susp,
        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
    ));

    // (c) Transport `Err` from `clone_kv_slot_with_role` propagates fail-closed (`?`):
    let mut failing_worker = ResumeProbeWorker {
        fail_clone_probe: true,
        ..ResumeProbeWorker::default()
    };
    let sb_err = attach_test_sandbox(&tmp).await;
    let err_transport = ActorScheduler::resume_persisted_root(
        &mut failing_worker,
        sb_err,
        persisted.clone(),
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .err()
    .expect("transport error must not be swallowed");
    assert!(matches!(err_transport, SchedulerError::Runtime(_)));

    // (a) `!probe.existed` on `warm_kv_already_live == true` falls back cleanly to cold prefill:
    let expected_tokens = flatten_token_tape(&persisted.context_tree).total_tokens;
    let mut restarted_worker = ResumeProbeWorker::default();
    let sb_cold = attach_test_sandbox(&tmp).await;
    let mut legacy_state = persisted.clone();
    legacy_state.epistemic.posture = WorktreePosture::VerifiedDiff;
    let sched_restarted = ActorScheduler::resume_persisted_root(
        &mut restarted_worker,
        sb_cold,
        legacy_state,
        1,
        cfg.clone(),
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .expect("missing KV slot must fall back to cold prefill");
    assert_eq!(
        sched_restarted
            .node(&ActorNodeId::root())
            .unwrap()
            .episode
            .epistemic
            .posture,
        WorktreePosture::Clean,
        "a legacy verified flag has no receipt for the resumed tree"
    );
    assert_eq!(restarted_worker.reset_calls, 1);
    assert_eq!(restarted_worker.slot_tokens["root"].len(), expected_tokens);
    assert!(
        crate::dom::snapshot_cursor::linearize_dom_tree(
            &sched_restarted
                .node(&ActorNodeId::root())
                .unwrap()
                .episode
                .context_tree
        )
        .checkpoints
        .is_empty(),
        "stale worker snapshots must be cleared on cold fallback"
    );

    // (b) `probe.seq_len > tape.total_tokens` resets & cold-replays cleanly, plus nested
    //     `RoseTree` `TurnRecord` (`TurnId(9)`) & `replay_root_on_cpu` `base_ui_turn_index`:
    let mut nested_state = persisted.clone();
    if let Some(turn_tree) = nested_state.context_tree.children.pop() {
        if let ContextNode::TurnRecord(mut rec) = turn_tree.label {
            rec.turn_id = TurnId(9);
            let hdr = enc.encode_plain("folded").unwrap();
            let body = enc.encode_plain("nested container").unwrap();
            let toks = FramedWireTokens::frame_exo_role_obs(ExoRoleEnvelope::Tool, &hdr, &body);
            nested_state.context_tree.children.push(RoseTree {
                label: ContextNode::FoldedSection {
                    title: "nested".to_string(),
                    markdown_body: "nested container".to_string(),
                    wire_text: "nested container".to_string(),
                    tokens: toks,
                    post_node_snapshot: None,
                },
                children: vec![RoseTree {
                    label: ContextNode::TurnRecord(rec),
                    children: Vec::new(),
                }],
            });
        }
    }
    assert_eq!(max_next_turn_id_in_tree(&nested_state.context_tree), 10);
    let nested_expected_tokens = flatten_token_tape(&nested_state.context_tree).total_tokens;

    let mut drifted_worker = ResumeProbeWorker::default();
    drifted_worker
        .slot_tokens
        .insert("root".to_string(), vec![7u32; nested_expected_tokens + 64]);
    drifted_worker
        .scripted_turns
        .push(build_read_span_output(enc.as_ref()));

    let sb_drift = attach_test_sandbox(&tmp).await;
    let mut sched_drift = ActorScheduler::resume_persisted_root(
        &mut drifted_worker,
        sb_drift,
        nested_state,
        10,
        cfg,
        42,
        Arc::clone(&enc),
        true,
    )
    .await
    .expect("drifted seq_len > total_tokens must reset and cold-replay");
    assert_eq!(drifted_worker.reset_calls, 1);
    assert_eq!(
        drifted_worker.slot_tokens["root"].len(),
        nested_expected_tokens
    );

    let r_resumed = sched_drift
        .run_until_root_done(&mut drifted_worker)
        .await
        .unwrap();
    assert_eq!(r_resumed.turn_records.len(), 1);
    assert_eq!(r_resumed.turn_records[0].turn_id, TurnId(10));

    let (_final_env, _summary, wire_spans) = r_resumed
        .replay_root_on_cpu(BankResolutionPolicy::AllRequestedMounted)
        .expect("replay_root_on_cpu on resumed receipt");
    let root_tape = &r_resumed.episode_replay_tapes[r_resumed.root_id.actor_id()];
    let serialized = serde_json::to_value(root_tape).unwrap();
    let index = root_tape.0.iter().position(|entry| matches!(entry,
        RecordedEffectReply::ExecAction { witness: Some(_), .. })).expect("witnessed scheduler action");
    let replay = |value| replay_episode_tape_on_cpu(
        &r_resumed.initial_root_episode_state,
        &serde_json::from_value(value).unwrap(),
        BankResolutionPolicy::AllRequestedMounted,
    );
    for field in ["mode", "action"] {
        let mut changed = serialized.clone();
        changed[index]["reply"]["witness"][field] = serde_json::json!("different demand");
        assert!(replay(changed).unwrap_err().to_string().contains("exec_action demand mismatch"));
    }
    let mut legacy = serialized;
    legacy[index]["reply"].as_object_mut().unwrap().remove("witness");
    assert_eq!(replay(legacy).unwrap().2, wire_spans);
    let assistant_ui_turns: Vec<usize> = wire_spans
        .iter()
        .filter_map(|sp| match sp.kind {
            portia_runtime::EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. }
            | portia_runtime::EpisodeSpanKind::AssistantRelaySpan { turn_index, .. } => {
                Some(turn_index)
            }
            portia_runtime::EpisodeSpanKind::EnvironmentSocket { .. } => {
                panic!("Exo replay emitted a SQL session descriptor")
            }
            portia_runtime::EpisodeSpanKind::UserPromptSegment { .. }
            | portia_runtime::EpisodeSpanKind::ToolObservation { .. } => None,
        })
        .collect();
    assert!(
        !assistant_ui_turns.is_empty() && assistant_ui_turns.iter().all(|&idx| idx == 10),
        "expected monotonic base_ui_turn_index == 10 on resumed replay, got {assistant_ui_turns:?}"
    );
    let _ = Mode::Read;
}

pub(in crate::scheduler::engine) fn test_intervention() -> ExoDeflatedTurnInterventionSpec {
    use portia_core::relay::protocol::inkling_exo_isa::compute_lane_basis_sha256;
    let basis = vec![vec![1.0, 0.0]];
    ExoDeflatedTurnInterventionSpec {
        arm: InklingDiscoveryArm::Deflated,
        lane_index: 1,
        effective_seed: 43,
        gamma: 0.75,
        active_token_windows: vec![(2, 4)],
        lane_basis_sha256: compute_lane_basis_sha256(&basis),
        lane_basis_vectors: basis,
        whitener_spec: None,
    }
}

async fn warm_intervened_history(
    second_turn: Option<ExoIsaTurnOutput>,
) -> (
    ResumeProbeWorker,
    crate::dom::ContextTree,
    PersistedSchedulerState,
) {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let encoder: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut warm = ResumeProbeWorker::default();
    let mut turn = build_read_span_output(encoder.as_ref());
    turn.deflated_intervention = Some(test_intervention());
    warm.scripted_turns.push(turn);
    warm.scripted_turns.extend(second_turn);
    let mut config = ActorSchedulerConfig::default();
    config.resource_profile.breakpoints.pause_every_turns =
        u32::try_from(warm.scripted_turns.len()).unwrap();
    let mut scheduler = ActorScheduler::boot_root(
        &mut warm,
        attach_test_sandbox(&tmp).await,
        &"Inspect src/lib.rs. ".repeat(64),
        TmlReasoningEffort::HIGH,
        config,
        42,
        encoder,
    )
    .await
    .unwrap();
    scheduler.run_until_root_done(&mut warm).await.unwrap();
    let tree = scheduler
        .node(&ActorNodeId::root())
        .unwrap()
        .episode
        .context_tree
        .clone();
    (warm, tree, scheduler.export_persisted_state())
}

#[tokio::test]
async fn cold_rebuild_matches_warm_intervention_at_the_next_turn_boundary() {
    let (warm, tree, _) = warm_intervened_history(None).await;
    assert_eq!(warm.interventions.len(), 1);
    let mut cold = ResumeProbeWorker::default();
    cold.select_kv_slot("fork_or_xray");
    let length = cold_replay_context_tree_on_selected_slot(&mut cold, &tree).unwrap();
    assert_eq!(length, warm.slot_tokens[&warm.active_slot].len());
    assert_eq!(
        cold.slot_tokens[&cold.active_slot],
        warm.slot_tokens[&warm.active_slot]
    );
    assert_eq!(
        coalesce_replay_spans(&cold.slot_spans[&cold.active_slot]),
        coalesce_replay_spans(&warm.slot_spans[&warm.active_slot])
    );
    assert_eq!(cold.interventions, warm.interventions);
    cold.unsupported_token_batches = true;
    assert!(matches!(
        cold_replay_context_tree_on_selected_slot(&mut cold, &tree),
        Err(SchedulerError::Runtime(RuntimeError::WorkerFatal(
            WorkerFatalError::UnsupportedTokenBatchReplay
        )))
    ));
    assert!(cold.slot_tokens[&cold.active_slot].is_empty());
}

#[tokio::test]
async fn nested_deflation_replays_at_warm_offset_and_preserves_descendant_observation() {
    let next = build_read_span_output(&BytePlusOneBpeEncoder);
    let (warm, mut tree, _) = warm_intervened_history(Some(next)).await;
    let descendant = tree.children.pop().unwrap();
    let mut intervened = tree.children.pop().unwrap();
    let ContextNode::TurnRecord(last) = &descendant.label else {
        panic!("expected second turn")
    };
    let obs = last.obs_tokens.clone();
    assert!(!obs.is_empty());
    intervened.children.push(descendant);
    let section = tree.children.last_mut().unwrap();
    let ContextNode::UserGoal {
        tokens, wire_text, ..
    } = &section.label
    else {
        panic!("expected goal")
    };
    section.label = ContextNode::FoldedSection {
        title: "Nested history".into(),
        markdown_body: wire_text.clone(),
        wire_text: wire_text.clone(),
        tokens: tokens.clone(),
        post_node_snapshot: None,
    };
    section.children.push(intervened);
    let mut cold = ResumeProbeWorker::default();
    cold.select_kv_slot("nested");
    let count = cold_replay_context_tree_on_selected_slot(&mut cold, &tree).unwrap();
    assert_eq!(count, warm.slot_tokens[&warm.active_slot].len());
    let tokens = &cold.slot_tokens[&cold.active_slot];
    assert_eq!(tokens, &warm.slot_tokens[&warm.active_slot]);
    assert!(tokens.ends_with(obs.as_slice()));
    assert_eq!(
        cold_replay::coalesce_plain_spans_by_resolved_bank(
            &cold.slot_spans[&cold.active_slot],
            &cold.bank_resolution_policy(),
        ),
        cold_replay::coalesce_plain_spans_by_resolved_bank(
            &warm.slot_spans[&warm.active_slot],
            &warm.bank_resolution_policy(),
        )
    );
    assert_eq!(
        crate::dom::compute_resolved_spans_prefix_sha256(
            &cold.slot_spans[&cold.active_slot],
            &cold.bank_resolution_policy(),
            count,
        ),
        crate::dom::compute_resolved_spans_prefix_sha256(
            &warm.slot_spans[&warm.active_slot],
            &warm.bank_resolution_policy(),
            count,
        )
    );
    assert_eq!(warm.interventions.len(), 1);
    assert_eq!(cold.interventions, warm.interventions);
}

#[tokio::test]
async fn fold_refuses_retained_interventions_but_allows_their_removal() {
    let fold = build_span_output(
        &BytePlusOneBpeEncoder,
        ExoChannel::Fold,
        r#"ctx.keep_goal().h2("Notes", "retained").keep_last_turns(1).build()"#,
    );
    let (worker, mut tree, _) = warm_intervened_history(Some(fold)).await;
    let rejected = tree.children.pop().unwrap();
    let ContextNode::TurnRecord(record) = rejected.label else {
        panic!("expected Fold outcome")
    };
    assert!(
        matches!(record.outcome, ExoToolOutcome::ModelError { channel: ExoChannel::Fold, error: ModelVisibleToolError::InvalidFoldScript { detail } } if detail.contains("deflation intervention"))
    );
    assert_eq!(worker.interventions.len(), 1);
    assert!(cold_replay::plan_fold_splice(&tree, &tree).is_err());
    let mut pruned = tree.clone();
    pruned.children.pop().unwrap();
    assert!(cold_replay::plan_fold_splice(&tree, &pruned).is_ok());
}

#[tokio::test]
async fn persisted_resume_rebuilds_token_identical_plain_kv_at_action_end() {
    let (warm, tree, persisted) = warm_intervened_history(None).await;
    let ContextNode::TurnRecord(record) = &tree.children.last().unwrap().label else {
        panic!("missing turn");
    };
    let action_end = flatten_token_tape(&tree).total_tokens - record.obs_tokens.len();
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    for use_tree in [false, true] {
        let mut worker = ResumeProbeWorker::default();
        worker.select_kv_slot("root");
        let mut left = action_end;
        for mut span in flatten_token_tape(&tree).spans {
            span.token_ids.truncate(left);
            left -= span.token_ids.len();
            prefill_replay_span(&mut worker, &span, KvPrefillDisposition::AppendIntraTurnKv)
                .unwrap();
        }
        let probe = worker
            .clone_kv_slot_with_role("root", "root", None, vec![])
            .unwrap();
        assert_eq!(probe.seq_len, action_end);
        assert_eq!(
            probe.prefix_sha256,
            Some(compute_resolved_token_tape_prefix_sha256(
                &tree,
                &worker.bank_resolution_policy(),
                action_end
            ))
        );
        assert!(worker.interventions.is_empty());
        worker.fail_clone_probe = true;
        let sandbox = attach_test_sandbox(&tmp).await;
        let config = ActorSchedulerConfig::default();
        let encoder = Arc::new(BytePlusOneBpeEncoder);
        if use_tree {
            ActorScheduler::resume_persisted_tree(
                &mut worker,
                sandbox,
                persisted.clone(),
                config,
                42,
                encoder,
                true,
            )
            .await
            .unwrap();
        } else {
            ActorScheduler::resume_persisted_root(
                &mut worker,
                sandbox,
                persisted.nodes[&persisted.root_id].episode.clone(),
                1,
                config,
                42,
                encoder,
                true,
            )
            .await
            .unwrap();
        }
        assert_eq!(worker.reset_calls, 1);
        assert_eq!(worker.interventions, warm.interventions);
        assert_eq!(
            worker.slot_tokens["root"],
            warm.slot_tokens[&warm.active_slot]
        );
    }
}

#[tokio::test]
async fn replay_validates_sealed_tokens_then_worker_cursor_before_observation() {
    let (_, mut tree, _) = warm_intervened_history(None).await;
    let mut worker = ResumeProbeWorker::default();
    let ContextNode::TurnRecord(record) = &mut tree.children.last_mut().unwrap().label else {
        panic!("missing turn");
    };
    let original = record.action_spans[0].token_ids[0];
    record.action_spans[0].token_ids[0] ^= 1;
    let error = cold_replay_context_tree_on_selected_slot(&mut worker, &tree).unwrap_err();
    assert!(error.to_string().contains("action_spans"));
    assert_eq!(worker.reset_calls, 0);
    let ContextNode::TurnRecord(record) = &mut tree.children.last_mut().unwrap().label else {
        unreachable!()
    };
    record.action_spans[0].token_ids[0] = original;
    let obs_len = record.obs_tokens.len();
    assert!(obs_len > 0);
    let boundary = flatten_token_tape(&tree).total_tokens - obs_len;
    worker.reported_deflated_cursor = Some(1024);
    assert!(boundary > 1024);
    let error = cold_replay_context_tree_on_selected_slot(&mut worker, &tree)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("t0") && error.contains(&boundary.to_string()) && error.contains("1024"),
        "{error}"
    );
    assert_eq!(worker.slot_tokens[&worker.active_slot].len(), boundary);
}

#[tokio::test]
async fn named_checkpoint_restores_intervened_turn_with_its_observation() {
    let (warm, mut tree, _) =
        warm_intervened_history(Some(build_read_span_output(&BytePlusOneBpeEncoder))).await;
    let next = tree.children.pop().unwrap();
    let id = SnapshotId::new("post_intervened_with_obs");
    let ContextNode::TurnRecord(record) = &mut tree.children.last_mut().unwrap().label else {
        panic!("missing turn");
    };
    assert!(!record.obs_tokens.is_empty());
    record.post_turn_snapshot = Some(id.clone());
    let prefix = flatten_token_tape(&tree);
    let cut = prefix.total_tokens.checked_sub(1024).unwrap();
    let expected_window = warm.slot_tokens[&warm.active_slot][cut..prefix.total_tokens].to_vec();
    assert!(warm.interventions[0].0 > cut);
    tree.children.push(next);
    let mut worker = ResumeProbeWorker::default();
    let end = cold_replay_context_tree_on_selected_slot(&mut worker, &tree).unwrap();
    assert!(end > prefix.total_tokens);
    assert!(worker
        .snapshots
        .contains_key(&(worker.active_slot.clone(), id.clone())));
    let sha = crate::dom::compute_spans_prefix_sha256(&prefix.spans, prefix.total_tokens);
    worker.interventions.clear();
    let restored = worker
        .replay_from_snapshot_with_sha(id, prefix.total_tokens, Some(sha), vec![], None)
        .unwrap();
    assert_eq!(restored.seq_len_after, prefix.total_tokens);
    assert_eq!(
        coalesce_replay_spans(&worker.slot_spans[&worker.active_slot]),
        coalesce_replay_spans(&prefix.spans)
    );
    assert_eq!(
        &worker.slot_tokens[&worker.active_slot][cut..],
        expected_window
    );
    assert_eq!(worker.interventions, warm.interventions);
}

#[tokio::test]
async fn cold_replay_coalesces_plain_spans_by_resolved_bank_and_preserves_prefix_sha256() {
    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let encoder: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut warm = ResumeProbeWorker::default();
    warm.scripted_turns
        .push(build_read_span_output(encoder.as_ref()));
    warm.scripted_turns
        .push(build_read_span_output(encoder.as_ref()));
    let mut config = ActorSchedulerConfig::default();
    config.resource_profile.breakpoints.pause_every_turns = 2;
    let mut scheduler = ActorScheduler::boot_root(
        &mut warm,
        attach_test_sandbox(&tmp).await,
        "Inspect src/lib.rs across two turns.",
        TmlReasoningEffort::HIGH,
        config,
        42,
        encoder,
    )
    .await
    .unwrap();
    scheduler.run_until_root_done(&mut warm).await.unwrap();
    let tree = scheduler
        .node(&ActorNodeId::root())
        .unwrap()
        .episode
        .context_tree
        .clone();
    let raw_coalesced =
        coalesce_replay_spans(&crate::dom::snapshot_cursor::linearize_dom_tree(&tree).segments);
    assert!(
        raw_coalesced.len() >= 10,
        "expected >= 10 uncoalesced pen/bank spans across 2 plain turns, got {}",
        raw_coalesced.len()
    );

    // 1. `UnpatchedBaseTrunk` (`--cartridge none`) resolves every span to `Base`, collapsing all
    //    plain spans across `PenOwner` transitions into a single `prefill_token_batches` call
    //    with identical `compute_resolved_token_tape_prefix_sha256`:
    let mut unpatched_cold = ResumeProbeWorker {
        bank_policy_override: Some(BankResolutionPolicy::UnpatchedBaseTrunk),
        ..ResumeProbeWorker::default()
    };
    unpatched_cold.select_kv_slot("unpatched_root");
    let total = cold_replay_context_tree_on_selected_slot(&mut unpatched_cold, &tree).unwrap();
    assert_eq!(total, warm.slot_tokens[&warm.active_slot].len());
    assert_eq!(
        unpatched_cold.slot_tokens["unpatched_root"],
        warm.slot_tokens[&warm.active_slot]
    );
    assert_eq!(
        unpatched_cold.slot_spans["unpatched_root"].len(),
        1,
        "UnpatchedBaseTrunk must coalesce all plain spans into 1 prefill_token_batches call"
    );
    assert_eq!(
        unpatched_cold.slot_spans["unpatched_root"][0].bank,
        CartridgeBank::Base
    );
    assert_eq!(
        crate::dom::compute_resolved_spans_prefix_sha256(
            &unpatched_cold.slot_spans["unpatched_root"],
            &unpatched_cold.bank_resolution_policy(),
            total,
        ),
        compute_resolved_token_tape_prefix_sha256(
            &tree,
            &unpatched_cold.bank_resolution_policy(),
            total,
        )
    );

    // 2. Partial `ManifestMounted` coalesces adjacent runs sharing a resolved bank while splitting
    //    across distinct resolved banks, preserving `compute_resolved_token_tape_prefix_sha256`:
    let mounted = std::collections::BTreeSet::from([
        CartridgeBank::ExoRole(ExoRoleStance::Coordinator),
        CartridgeBank::ExoPayload(ExoChannel::Read),
    ]);
    let mut partial_cold = ResumeProbeWorker {
        bank_policy_override: Some(BankResolutionPolicy::ManifestMounted(mounted)),
        ..ResumeProbeWorker::default()
    };
    partial_cold.select_kv_slot("partial_root");
    let partial_total =
        cold_replay_context_tree_on_selected_slot(&mut partial_cold, &tree).unwrap();
    assert_eq!(partial_total, total);
    let partial_spans = &partial_cold.slot_spans["partial_root"];
    assert!(
        partial_spans.len() > 1 && partial_spans.len() < raw_coalesced.len(),
        "expected partial manifest coalescing between 2 and {}, got {}",
        raw_coalesced.len() - 1,
        partial_spans.len()
    );
    assert!(
        partial_spans.windows(2).all(|w| w[0].bank != w[1].bank),
        "adjacent cold-replay prefill calls must have strictly distinct resolved banks"
    );
    assert_eq!(
        crate::dom::compute_resolved_spans_prefix_sha256(
            partial_spans,
            &partial_cold.bank_resolution_policy(),
            partial_total,
        ),
        compute_resolved_token_tape_prefix_sha256(
            &tree,
            &partial_cold.bank_resolution_policy(),
            partial_total,
        )
    );
}
