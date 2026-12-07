use super::*;
use worker::MockInklingWorker;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct MockInklingObs {
    event_id: String,
    channel: ExoChannel,
    ok: bool,
    rows_affected: usize,
    chat_continuation: bool,
    wire_body: String,
}

impl EpisodeObservation<InklingExoIsaProtocol> for MockInklingObs {
    fn event_id(&self) -> &str {
        &self.event_id
    }

    fn mode(&self) -> ExoChannel {
        self.channel
    }

    fn is_ok(&self) -> bool {
        self.ok
    }

    fn error_message(&self) -> Option<&str> {
        (!self.ok).then_some("mock_tool_error")
    }

    fn rows_affected(&self) -> usize {
        self.rows_affected
    }

    fn has_ask_reply(&self) -> bool {
        false
    }

    fn is_chat_continuation(&self) -> bool {
        self.chat_continuation
    }

    fn format_wire_chunk(&self) -> std::result::Result<ObservationWireChunk, BoxedEnvError> {
        Ok(ObservationWireChunk::from_tool_response_json(
            Mode::Read,
            &self.wire_body,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct MockInklingEnv {
    turns_elapsed: u64,
    files_edited: u32,
    checks_green: bool,
    folds_completed: u32,
    effort: TmlReasoningEffort,
    capture_sites: Vec<portia_core::LoopSiteCoord>,
    pending_splice: Option<SpliceKvSlotDemand>,
    pending_replay: Option<portia_core::ReplayFromSnapshotDemand>,
}

impl MockInklingEnv {
    fn exec_action(
        mut self,
        req: &ExecActionDemand<InklingExoIsaProtocol>,
    ) -> Result<(Self, MockInklingObs)> {
        self.turns_elapsed += 1;
        let ch = req.completed_turn.mode;
        let name = ch.as_str();
        let mut rows_affected = 0usize;
        let mut chat_continuation = false;
        let wire_body = match ch {
            ExoChannel::Edit => {
                self.files_edited += 1;
                self.checks_green = false;
                rows_affected = 1;
                serde_json::json!({"tool": name, "edited": self.files_edited}).to_string()
            }
            ExoChannel::Commit => {
                self.checks_green = true;
                rows_affected = 1;
                serde_json::json!({"tool": name, "committed": true}).to_string()
            }
            ExoChannel::Bash | ExoChannel::Python => {
                self.checks_green = true;
                serde_json::json!({"tool": name, "exit_code": 0}).to_string()
            }
            ExoChannel::Fold => {
                self.folds_completed += 1;
                let collar = INKLING_COLLAR_TOKENS;
                self.pending_splice = Some(SpliceKvSlotDemand {
                    splice: Collar4SpliceWireSpec {
                        regime: ExoSpliceRegime::InteriorCollaredSplice,
                        prefix_unchanged_tokens: 32,
                        old_suffix_start_token: 64,
                        new_suffix_start_token: 40,
                        collar_tokens: collar,
                    },
                    replacement_spans: vec![ReplaySuffixSpan {
                        bank: CartridgeBank::Base,
                        pen: PenOwner::HarnessPen,
                        token_ids: vec![
                            TOK_MESSAGE_TOOL,
                            TOK_CONTENT_TEXT,
                            777,
                            TOK_END_MESSAGE,
                            TOK_MESSAGE_USER,
                            TOK_CONTENT_TEXT,
                            778,
                            TOK_END_MESSAGE,
                        ],
                    }],
                    save_post_splice_snapshot: Some(SnapshotId::new(format!(
                        "snap-post-splice-{}",
                        req.turn_index
                    ))),
                });
                serde_json::json!({"tool": name, "compacted": true}).to_string()
            }
            ExoChannel::Rewind => {
                self.folds_completed += 1;
                self.pending_replay = Some(portia_core::ReplayFromSnapshotDemand {
                    snapshot_id: SnapshotId::new(format!("snap-t{}", req.turn_index)),
                    prefix_unchanged_tokens: 32,
                    expected_prefix_sha256: None,
                    suffix_spans: vec![ReplaySuffixSpan {
                        bank: CartridgeBank::Base,
                        pen: PenOwner::HarnessPen,
                        token_ids: vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 777, TOK_END_MESSAGE],
                    }],
                    save_post_replay_snapshot: Some(SnapshotId::new(format!(
                        "snap-post-{}",
                        req.turn_index
                    ))),
                });
                serde_json::json!({"tool": name, "compacted": true}).to_string()
            }
            ExoChannel::Respond => {
                chat_continuation = true;
                serde_json::json!({"tool": name, "submitted": true}).to_string()
            }
            ExoChannel::Fork
            | ExoChannel::MsgSubagent
            | ExoChannel::MsgParent
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Escalate => serde_json::json!({"tool": name, "ok": true}).to_string(),
        };

        let obs = MockInklingObs {
            event_id: format!("exo-{:03}", self.turns_elapsed),
            channel: ch,
            ok: true,
            rows_affected,
            chat_continuation,
            wire_body,
        };
        Ok((self, obs))
    }
}

impl CoalgebraDomainEnv<InklingExoIsaProtocol> for MockInklingEnv {
    type Observation = MockInklingObs;

    fn state_version(&self) -> u64 {
        self.turns_elapsed
    }

    fn open_turn_spec(
        &self,
        turn_index: usize,
    ) -> std::result::Result<ExoIsaTurnRequestSpec, BoxedEnvError> {
        let mut branches = Vec::new();
        for ch in [
            ExoChannel::Read,
            ExoChannel::Rg,
            ExoChannel::Edit,
            ExoChannel::Fold,
            ExoChannel::Rewind,
            ExoChannel::Bash,
            ExoChannel::Python,
            ExoChannel::Commit,
            ExoChannel::Respond,
        ] {
            let plan_gear_shift = matches!(ch, ExoChannel::Fold | ExoChannel::Rewind).then(|| {
                ExoPlanGearShiftSpec {
                    plan_bank: CartridgeBank::ExoPlan(ch),
                    section_header_markdown: if ch == ExoChannel::Fold {
                        "## Fold Plan\n".to_string()
                    } else {
                        "## Rewind Plan\n".to_string()
                    },
                    max_plan_tokens: 128,
                    arm_visit41_deflator: ch == ExoChannel::Rewind,
                }
            });
            branches.push(ExoIsaBranchSpec {
                channel: ch,
                plan_gear_shift,
                payload_bank: CartridgeBank::ExoPayload(ch),
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 256,
                prefill_hud_text: None,
            });
        }

        Ok(ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            thinking_budget_policy: portia_core::ThinkingBudgetPolicy::ForceCloseAtBudget,
            wire_profile: portia_core::exo::ExoWireProfile::LegacyJson,
            effort: self.effort,
            max_orient_thinking_tokens: DEFAULT_EXO_MAX_TURN_TOKENS,
            branches,
            visit41_deflator: None,
            sampling: ExoSamplingParams {
                temperature: 1.0,
                min_p: 0.02,
                seed: Some(100 + turn_index as u64),
            },
            kv_slot: None,
            save_pre_turn_snapshot: Some(SnapshotId::new(format!("pre-t{turn_index}"))),
            save_post_turn_snapshot: Some(SnapshotId::new(format!("post-t{turn_index}"))),
            capture_sites: self.capture_sites.clone(),
            capture_residual: true,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
            turn_actuation: None,
        })
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        if completed.mode == ExoChannel::Respond {
            TurnStepDisposition::YieldToPrompt
        } else {
            TurnStepDisposition::AutoContinueDb
        }
    }

    fn take_pending_kv_splice(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        self.pending_splice.take()
    }

    fn take_pending_snapshot_replay(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<portia_core::ReplayFromSnapshotDemand> {
        self.pending_replay.take()
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_inkling_exo_isa_executes_in_1_generate_span_per_turn_and_replays_tape_under_2ms(
        include_fold in any::<bool>(),
        include_python in any::<bool>(),
        site_coord in arb_loop_site_coord(),
        hostile_str in arb_hostile_json_string(),
        cot_tids in proptest::collection::vec(10u32..5_000u32, 1..6),
        body_tids in proptest::collection::vec(5_001u32..10_000u32, 1..6),
    ) {
        let mut captured_sites = SiteMap::new();
        captured_sites.insert(
            site_coord,
            CapturedLayerState {
                pre_mlp: vec![0.25, -0.5, 1.0, 0.75],
                residual: Some(vec![0.1, 0.2, 0.3, 0.4]),
            },
        );

        let mut worker = MockInklingWorker::new();
        worker.push_tool_turn(
            ExoChannel::Read,
            serde_json::json!({"path": "src/lib.rs", "lo": 1, "hi": 40}),
            cot_tids.clone(),
            body_tids.clone(),
            captured_sites,
        );
        worker.push_tool_turn(
            ExoChannel::Edit,
            serde_json::json!({"path": "src/lib.rs", "old": "bug", "new": hostile_str}),
            cot_tids.clone(),
            body_tids.clone(),
            SiteMap::new(),
        );
        if include_fold {
            worker.push_tool_turn(
                ExoChannel::Fold,
                serde_json::json!({"section": "explore", "summary": "keep goal"}),
                cot_tids.clone(),
                body_tids.clone(),
                SiteMap::new(),
            );
            worker.push_tool_turn(
                ExoChannel::Rewind,
                serde_json::json!({"to_turn": "t0", "lesson": "avoid dead-end"}),
                cot_tids.clone(),
                body_tids.clone(),
                SiteMap::new(),
            );
        }
        if include_python {
            worker.push_python_turn("print(1 + 1)", cot_tids.clone(), body_tids.clone());
        }
        worker.push_tool_turn(
            ExoChannel::Commit,
            serde_json::json!({"verify_cmd": ["pytest", "-q"], "message": "fix"}),
            cot_tids.clone(),
            body_tids.clone(),
            SiteMap::new(),
        );
        worker.push_tool_turn(
            ExoChannel::Respond,
            serde_json::json!({"summary": "Verified patch applied cleanly."}),
            cot_tids,
            body_tids,
            SiteMap::new(),
        );

        let boot_framed = FramedWireTokens::try_from_validated(vec![
            TOK_MESSAGE_SYSTEM,
            TOK_CONTENT_TEXT,
            401,
            TOK_END_MESSAGE,
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            402,
            TOK_END_MESSAGE,
        ]).expect("valid boot framed wire");

        let init_prefill = PrefillDemand {
            requested_bank: CartridgeBank::Base,
            resolved_bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            chunk: NormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: vec![boot_framed.into_vec()],
            kv_disposition: KvPrefillDisposition::ResetSessionKv,
        };
        let env0 = MockInklingEnv {
            turns_elapsed: 0,
            files_edited: 0,
            checks_green: false,
            folds_completed: 0,
            effort: TmlReasoningEffort::XHigh099,
            capture_sites: vec![site_coord],
            pending_splice: None,
            pending_replay: None,
        };
        let cfg = EpisodeConfig {
            max_turns: 10,
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(512),
            ..EpisodeConfig::default()
        };

        let initial_step = EpisodeStep::<InklingExoIsaProtocol, MockInklingObs, MockInklingEnv>::begin(
            env0,
            init_prefill,
            cfg,
        ).expect("begin Inkling episode");

        let mut tape = EpisodeReplayTape::default();
        let (live_env, live_receipt, live_spans) = drive_episode_sync(
            initial_step.clone(),
            &mut worker,
            |env, req| env.exec_action(req),
            |_, _| Err(RuntimeError::invalid_transition("unexpected ask")),
            Some(&mut tape),
        ).expect("Inkling episode succeeds");

        let expected_turns = 4 + 2 * usize::from(include_fold) + usize::from(include_python);
        prop_assert_eq!(live_receipt.status, SessionOutcomeStatus::Completed);
        prop_assert_eq!(live_receipt.turns_executed, expected_turns);
        prop_assert_eq!(live_receipt.writes_attempted, 2);
        prop_assert_eq!(live_receipt.writes_committed, 2);

        // ADR-01 / ADR-08: Strictly 1 GenerateSpan call per turn, 0 SampleToken / ConsumeToken calls,
        // `SpliceKvSlot` emitted on `Fold`, and `ReplayFromSnapshot` emitted on `Rewind`!
        prop_assert_eq!(worker.generate_span_calls, expected_turns);
        prop_assert_eq!(worker.sample_token_calls, 0);
        prop_assert_eq!(worker.consume_token_calls, 0);
        prop_assert_eq!(worker.splice_kv_slot_calls, usize::from(include_fold));
        prop_assert_eq!(worker.replay_from_snapshot_calls, usize::from(include_fold));
        let recorded_splices = tape
            .0
            .iter()
            .filter(|e| matches!(e, RecordedEffectReply::SpliceKvSlot(_)))
            .count();
        prop_assert_eq!(recorded_splices, usize::from(include_fold));

        // ADR-08: Verify the wire trace retains sampled thinking.
        let has_thinking_wire = live_spans.iter().any(|s| {
            matches!(
                s.kind,
                EpisodeSpanKind::AssistantRelaySpan {
                    phase: RelayPhase::ThinkingBody,
                    ..
                }
            )
        });
        prop_assert!(has_thinking_wire);

        // ADR-03: Verify 48-visit SiteMap capture survived lossless on EpisodeWireSpan JSON!
        let saw_captured_site = live_spans
            .iter()
            .any(|s| s.captured_sites.contains_key(&site_coord));
        prop_assert!(saw_captured_site);

        // ADR-11: Serialize/deserialize EpisodeReplayTape JSON and verify < 2 ms pure-CPU replay!
        let tape_json = serde_json::to_string(&tape).expect("serialize EpisodeReplayTape");
        let decoded_tape: EpisodeReplayTape<MockInklingObs, MockInklingEnv> =
            serde_json::from_str(&tape_json).expect("deserialize EpisodeReplayTape");
        prop_assert_eq!(&decoded_tape, &tape);

        let t0 = Instant::now();
        let (replayed_env, replayed_receipt, replayed_spans) =
            replay_episode_from_tape(initial_step.clone(), &decoded_tape)
                .expect("CPU replay from JSON tape");
        let replay_elapsed = t0.elapsed();

        prop_assert!(
            replay_elapsed < Duration::from_millis(1),
            "replay_episode_from_tape took {:?} (>= 1ms)",
            replay_elapsed
        );
        prop_assert_eq!(&replayed_env, &live_env);
        prop_assert_eq!(&replayed_receipt, &live_receipt);
        prop_assert_eq!(&replayed_spans, &live_spans);

        // Option A offline span replay (`drive_episode_replay`) also reproduces identical state & receipt!
        let (span_env, span_receipt) = drive_episode_replay(
            initial_step,
            &live_spans,
            &live_receipt.provenance,
            |env, req| env.exec_action(req),
            |_, _| Err(RuntimeError::invalid_transition("unexpected ask")),
        ).expect("offline span replay on Inkling");
        prop_assert_eq!(&span_env, &live_env);
        prop_assert_eq!(&span_receipt, &live_receipt);
    }
}

#[test]
fn coalgebra_enforces_token_and_turn_budgets_and_replays_repeated_exo_actions() {
    let body = InklingPlainBpeTokens::try_new(vec![401, 402]).expect("plain");
    let boot = FramedWireTokens::frame_role_text(portia_core::ExoRoleEnvelope::User, &body);
    let init_prefill = PrefillDemand {
        requested_bank: CartridgeBank::Base,
        resolved_bank: CartridgeBank::Base,
        pen: PenOwner::HarnessPen,
        chunk: NormalizedWireChunk::from_user_prompt_envelope(""),
        token_batches: vec![boot.into_vec()],
        kv_disposition: KvPrefillDisposition::ResetSessionKv,
    };
    let base_env = MockInklingEnv {
        turns_elapsed: 0,
        files_edited: 0,
        checks_green: false,
        folds_completed: 0,
        effort: TmlReasoningEffort::MEDIUM,
        capture_sites: Vec::new(),
        pending_splice: None,
        pending_replay: None,
    };

    // 1. TokenBudgetExceeded on Inkling GenerateSpan.
    let mut w_budget = MockInklingWorker::new();
    w_budget.push_tool_turn(
        ExoChannel::Read,
        serde_json::json!({"path": "a.py"}),
        vec![10, 11, 12, 13],
        vec![20, 21, 22],
        SiteMap::new(),
    );
    let step_budget = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
        base_env.clone(),
        init_prefill.clone(),
        EpisodeConfig {
            max_turns: 4,
            decode_policy: portia_runtime::TurnDecodePolicy { max_thinking_tokens: 3, max_payload_tokens: 5, ..Default::default() },
            ..EpisodeConfig::default()
        },
    )
    .expect("begin");
    let budget_err = drive_episode_sync(
        step_budget,
        &mut w_budget,
        |env, req| env.exec_action(req),
        |_, _| Err(RuntimeError::invalid_transition("no ask")),
        None,
    )
    .expect_err("must exceed token budget");
    assert!(matches!(
        budget_err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::TokenBudgetExceeded { token_budget: 3, .. })
    ));

    // Identical tools may run repeatedly in an unchanged Exo workspace.
    for (channel, payload) in [
        (ExoChannel::Bash, serde_json::json!({"cmd": "pytest"})),
        (ExoChannel::Read, serde_json::json!({"path": "same.py"})),
    ] {
        let mut worker = MockInklingWorker::new();
        for _ in 0..3 {
            worker.push_tool_turn(channel, payload.clone(), vec![10], vec![20], SiteMap::new());
        }
        let step = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
            base_env.clone(),
            init_prefill.clone(),
            EpisodeConfig {
                max_turns: 3,
                decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(64),
                ..EpisodeConfig::default()
            },
        )
        .expect("begin");
        let mut tape = EpisodeReplayTape::default();
        let live = drive_episode_sync(
            step.clone(),
            &mut worker,
            |env, req| {
                let epoch = env.turns_elapsed;
                let (mut next, obs) = env.exec_action(req)?;
                next.turns_elapsed = epoch;
                Ok((next, obs))
            },
            |_, _| Err(RuntimeError::invalid_transition("no ask")),
            Some(&mut tape),
        )
        .expect("three identical Exo actions should execute");
        assert_eq!(live.1.turns_executed, 3);
        assert_eq!(live.1.status, SessionOutcomeStatus::IncompleteTurnLimit);
        assert_eq!(replay_episode_from_tape(step, &tape).expect("replay"), live);
    }

    // 3. max_turns IncompleteTurnLimit + truncated/mismatched EpisodeReplayTape rejection.
    let mut w_limit = MockInklingWorker::new();
    w_limit.push_tool_turn(
        ExoChannel::Rg,
        serde_json::json!({"pat": "fn main"}),
        vec![10],
        vec![20],
        SiteMap::new(),
    );
    let step_limit = EpisodeStep::<InklingExoIsaProtocol, _, _>::begin(
        base_env,
        init_prefill,
        EpisodeConfig {
            max_turns: 1,
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(64),
            ..EpisodeConfig::default()
        },
    )
    .expect("begin");
    let mut tape = EpisodeReplayTape::default();
    let (_, limit_receipt, _) = drive_episode_sync(
        step_limit.clone(),
        &mut w_limit,
        |env, req| env.exec_action(req),
        |_, _| Err(RuntimeError::invalid_transition("no ask")),
        Some(&mut tape),
    )
    .expect("clean turn limit");
    assert_eq!(limit_receipt.status, SessionOutcomeStatus::IncompleteTurnLimit);
    assert_eq!(limit_receipt.turns_executed, 1);

    // Truncated tape fails closed.
    let mut truncated = tape.clone();
    truncated.0.pop();
    assert!(replay_episode_from_tape(step_limit.clone(), &truncated).is_err());

    // Extra trailing entry fails closed.
    let mut trailing = tape.clone();
    trailing.0.push(tape.0[0].clone());
    assert!(replay_episode_from_tape(step_limit.clone(), &trailing).is_err());

    // Mismatched variant fails closed.
    let mut mismatched = tape;
    mismatched.0[0] = portia_runtime::RecordedEffectReply::Interrupt(
        SessionInterruptReply::ApproveWrite,
    );
    assert!(replay_episode_from_tape(step_limit, &mismatched).is_err());
}
