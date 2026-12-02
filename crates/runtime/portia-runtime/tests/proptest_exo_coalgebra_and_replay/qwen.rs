use super::*;

#[derive(Debug, Clone, PartialEq)]
struct QwenCoalgebraEnv {
    socket: Option<portia_sql_types::SqlSessionSocket>,
    last_access: Option<portia_sql_types::SessionAccessMode>,
    version: u64,
    catalog_probed: bool,
    row_read: bool,
    write_confirm: WriteConfirmState,
    yolo: bool,
    write_committed_in_task: bool,
    verified_after_write: bool,
    next_seq: usize,
    fail_result_before_verify: bool,
}

impl From<&MockDomainEnv> for QwenCoalgebraEnv {
    fn from(m: &MockDomainEnv) -> Self {
        Self {
            socket: m.socket,
            last_access: m.last_access,
            version: m.version,
            catalog_probed: m.catalog_probed,
            row_read: m.row_read,
            write_confirm: m.write_confirm,
            yolo: m.yolo,
            write_committed_in_task: m.write_committed_in_task,
            verified_after_write: m.verified_after_write,
            next_seq: m.next_seq,
            fail_result_before_verify: m.fail_result_before_verify,
        }
    }
}

impl QwenCoalgebraEnv {
    fn to_mock(&self) -> MockDomainEnv {
        MockDomainEnv {
            socket: self.socket,
            last_access: self.last_access,
            version: self.version,
            catalog_probed: self.catalog_probed,
            row_read: self.row_read,
            write_confirm: self.write_confirm,
            yolo: self.yolo,
            write_committed_in_task: self.write_committed_in_task,
            verified_after_write: self.verified_after_write,
            next_seq: self.next_seq,
            fail_result_before_verify: self.fail_result_before_verify,
            return_read_for_write: false,
        }
    }

    fn prepare_for_session(self, reset_policy: SessionResetPolicy) -> Self {
        let mut m = self.to_mock();
        match reset_policy {
            SessionResetPolicy::ResetModelAndEnvSession => {
                m.begin_new_task();
                m.reset_epistemic_session();
            }
            SessionResetPolicy::ResetKvPreserveDbSession
            | SessionResetPolicy::PreserveWarmSessionKv => {
                m.begin_new_task();
            }
        }
        Self::from(&m)
    }

    fn exec_step(
        self,
        req: &ExecActionDemand<QwenChatMlProtocol>,
    ) -> Result<(Self, MockObs)> {
        let mut m = self.to_mock();
        let reply_opt = req.interrupt_reply.clone();
        let obs = m.execute_action(&req.completed_turn.action, &mut |_q| {
            reply_opt
                .clone()
                .ok_or_else(|| -> BoxedEnvError { "unexpected Ask callback".into() })
        });
        Ok((Self::from(&m), obs))
    }
}

impl CoalgebraDomainEnv<QwenChatMlProtocol> for QwenCoalgebraEnv {
    type Observation = MockObs;

    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        self.socket
    }

    fn last_disclosed_access(&self) -> Option<portia_sql_types::SessionAccessMode> {
        self.last_access
    }

    fn record_disclosed_access(&mut self, access: portia_sql_types::SessionAccessMode) {
        self.last_access = Some(access);
    }

    fn state_version(&self) -> u64 {
        self.version
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.write_confirm
    }

    fn open_turn_spec(&self, _turn_index: usize) -> std::result::Result<QwenTurnGrammarSpec, BoxedEnvError> {
        let m = self.to_mock();
        let legal_modes = m.legal_modes()?;
        let mut payload_grammars = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            payload_grammars.insert(mode, m.payload_grammar_spec(mode)?);
        }
        Ok(QwenTurnGrammarSpec::try_new(legal_modes, payload_grammars)?)
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<QwenChatMlProtocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        self.to_mock()
            .classify_step_disposition(completed.mode, &completed.payload)
    }

    fn chitchat_turn_observation(&self, ui_turn_index: usize) -> Option<Self::Observation> {
        Some(self.to_mock().chitchat_ask_observation(ui_turn_index))
    }
}

fn arb_qwen_bank_policy() -> impl Strategy<Value = BankResolutionPolicy> {
    prop_oneof![
        Just(BankResolutionPolicy::UnpatchedBaseTrunk),
        Just(BankResolutionPolicy::AllRequestedMounted),
        proptest::collection::vec(0usize..14, 0..10).prop_map(|indices| {
            let candidates = [
                CartridgeBank::OrientTrunk,
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
                CartridgeBank::ModePlan(Mode::Probe),
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePlan(Mode::Ask),
                CartridgeBank::ModePlan(Mode::Write),
                CartridgeBank::ModePlan(Mode::Result),
                CartridgeBank::ModePayload(Mode::Probe),
                CartridgeBank::ModePayload(Mode::Read),
                CartridgeBank::ModePayload(Mode::Ask),
                CartridgeBank::ModePayload(Mode::Write),
                CartridgeBank::ModePayload(Mode::Result),
                CartridgeBank::ModePayload(Mode::Abstain),
            ];
            let set: BTreeSet<CartridgeBank> = indices.into_iter().map(|i| candidates[i]).collect();
            BankResolutionPolicy::ManifestMounted(set)
        }),
    ]
}

fn build_initial_qwen_prefill(
    prompt: &str,
    reset_policy: SessionResetPolicy,
    bank_policy: &BankResolutionPolicy,
) -> PrefillDemand {
    let mut parts = partition_user_prompt_prefill_spans(
        prompt,
        reset_policy.initial_kv_disposition(),
        bank_policy,
    );
    let seg = parts.remove(0);
    PrefillDemand {
        requested_bank: seg.requested_bank,
        resolved_bank: seg.resolved_bank,
        pen: PenOwner::HarnessPen,
        chunk: seg.chunk,
        token_batches: Vec::new(),
        kv_disposition: seg.kv_disposition,
    }
}

#[test]
fn postthink_cold_and_warm_openers_match_live_sync_async_and_tape() {
    use portia_core::bpe::{QWEN3_THINK_CLOSE, TOKEN_THINK_CLOSE};
    use portia_core::relay::POST_THINK_TURN_OPEN_PREFILL;
    use portia_sql_types::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket};

    let policy = BankResolutionPolicy::AllRequestedMounted;
    let prompt = "Inspect accounts.";
    let socket = SqlSessionSocket {
        dialect: SqlDialectKind::Sqlite,
        access: SessionAccessMode::ReadOnly,
        caller: InteractionChannel::SubagentIpc,
    };
    for (model, close_id) in [
        ("Qwen/Qwen3.5-4B", TOKEN_THINK_CLOSE),
        ("Qwen/Qwen3-4B", QWEN3_THINK_CLOSE),
    ] {
        let family: portia_core::ModelFamily = model.parse().unwrap();
        for (reset_policy, prior_kv_has_tool_obs, previous) in [
            (SessionResetPolicy::ResetModelAndEnvSession, true, SessionAccessMode::ReadWrite),
            (SessionResetPolicy::ResetKvPreserveDbSession, true, SessionAccessMode::ReadWrite),
            (SessionResetPolicy::PreserveWarmSessionKv, false, SessionAccessMode::ReadOnly),
            (SessionResetPolicy::PreserveWarmSessionKv, true, SessionAccessMode::ReadWrite),
        ] {
            let config = EpisodeConfig { reset_policy, prior_kv_has_tool_obs, max_turns: 2, ..Default::default() };
            let worker = || {
                let mut worker = ScriptedWorker::new(policy.clone());
                worker.provenance.resolved_model_family = Some(family.clone());
                for (mode, payload) in [(Mode::Probe, "SHOW TABLES;"), (Mode::Read, "SELECT id FROM accounts;")] {
                    worker.samples.push_back((close_id, "</think>".into(), vec![]));
                    let header = match (family.is_qwen3(), mode) {
                        (true, Mode::Probe) => vec![(5308, " PRO"), (11594, "BE"), (60, "]")],
                        (true, Mode::Read) => vec![(18666, " READ"), (60, "]")],
                        _ => super::common::mode_tokens(mode),
                    };
                    for (id, piece) in header {
                        worker.samples.push_back((id, piece.to_owned(), vec![]));
                    }
                    worker.samples.push_back((700, format!("{payload}\n</sql>"), vec![]));
                }
                worker
            };
            let mut live_env = MockDomainEnv {
                socket: Some(socket),
                last_access: Some(previous),
                ..MockDomainEnv::default()
            };
            let env = QwenCoalgebraEnv::from(&live_env).prepare_for_session(reset_policy);
            let initial = EpisodeStep::begin_with_bank_resolution(
                env, build_initial_qwen_prefill(prompt, reset_policy, &policy), config.clone(), policy.clone(),
            ).unwrap();
            let (_, _, live) = drive_episode_with_worker(
                &mut live_env, &mut worker(), prompt, config, None, |_, _| unreachable!(), |_| {},
            ).unwrap();
            let openings: Vec<_> = live.iter().filter(|span| matches!(
                span.kind, EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::TurnOpenPrefill, .. }
            )).map(|span| span.text.as_str()).collect();
            assert_eq!(openings, [POST_THINK_TURN_OPEN_PREFILL; 2]);
            let (before_thinking, _) = live.split_at(live.iter().position(|span| matches!(
                span.kind, EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::TurnOpenPrefill, .. }
            )).unwrap());
            let actual: String = before_thinking.iter().map(|span| span.text.as_str()).collect();
            let expected = if reset_policy.resets_kv() {
                socket.system_envelope() + "<|im_start|>user\nInspect accounts.<|im_end|>\n"
            } else if previous == SessionAccessMode::ReadWrite {
                "<|im_start|>user\nenv: access changed to read-only.\nInspect accounts.<|im_end|>\n".into()
            } else {
                "<|im_start|>user\nInspect accounts.<|im_end|>\n".into()
            };
            assert_eq!(actual, expected);
            let mut tape = EpisodeReplayTape::default();
            let (sync_env, sync_receipt, sync) = drive_episode_sync(
                initial.clone(), &mut worker(), |env, req| env.exec_step(req), |_, _| unreachable!(), Some(&mut tape),
            ).unwrap();
            let (_, _, asynchronous) = block_on_ready(drive_episode_async(
                initial.clone(), &mut worker(), |env, req| std::future::ready(env.exec_step(req)),
                |_, _| async { unreachable!() }, None,
            )).unwrap();
            let (span_env, span_receipt) = drive_episode_replay(
                initial.clone(), &sync, Some(&family), |env, req| env.exec_step(req),
                |_, _| unreachable!(),
            ).unwrap();
            assert_eq!(span_env, sync_env);
            assert_eq!(span_receipt, sync_receipt);
            let (_, _, replay) = replay_episode_from_tape(initial, &tape).unwrap();
            assert_eq!(sync, live);
            assert_eq!(asynchronous, live);
            assert_eq!(replay, live);
        }
    }
}

#[test]
fn soft_post_budget_preserves_the_last_sample_and_one_harness_consume_in_all_drivers() {
    use portia_core::bpe::TOKEN_THINK_CLOSE;
    use portia_core::relay::{GenerateRawTokensReply, GenerationStopReason};
    let family: portia_core::ModelFamily = "Qwen/Qwen3.5-4B".parse().unwrap();
    let policy = BankResolutionPolicy::UnpatchedBaseTrunk;
    let prompt = "Inspect accounts.";
    for budget in [0, 1, 3] {
        let config = EpisodeConfig {
            max_turns: 1,
            decode_policy: portia_runtime::TurnDecodePolicy { max_thinking_tokens: budget, ..Default::default() },
            ..Default::default()
        };
        let ids: Vec<_> = (0..budget as u32).map(|n| 300 + n).collect();
        let make_worker = |raw| {
            let mut worker = ScriptedWorker::new(policy.clone());
            worker.provenance.resolved_model_family = Some(family.clone());
            if raw && budget > 0 {
                worker.raw_reply = Some(GenerateRawTokensReply {
                    emitted_token_ids: ids.clone(), text: "x".repeat(budget),
                    stop_reason: GenerationStopReason::LengthCapCensored, seq_len_after: 20 + budget,
                    final_mux_state: None, tensor_vm_any_active: None,
                });
            } else {
                worker.samples.extend(ids.iter().map(|id| (*id, "x".into(), vec![])));
            }
            for (id, text) in super::common::mode_tokens(Mode::Probe) {
                worker.samples.push_back((id, text.into(), vec![]));
            }
            worker.samples.push_back((700, "SHOW TABLES;\n</sql>".into(), vec![]));
            worker
        };
        let env = QwenCoalgebraEnv::from(&MockDomainEnv::default()).prepare_for_session(config.reset_policy);
        let init = EpisodeStep::begin_with_bank_resolution(env,
            build_initial_qwen_prefill(prompt, config.reset_policy, &policy), config.clone(), policy.clone()).unwrap();
        let mut tape = EpisodeReplayTape::default();
        let sync = drive_episode_sync(init.clone(), &mut make_worker(false), |env, req| env.exec_step(req),
            |_, _| unreachable!(), Some(&mut tape)).unwrap();
        let asynchronous = block_on_ready(drive_episode_async(init.clone(), &mut make_worker(false),
            |env, req| std::future::ready(env.exec_step(req)), |_, _| std::future::ready(Ok(SessionInterruptReply::ApproveWrite)), None)).unwrap();
        assert_eq!(sync, asynchronous);
        assert_eq!(sync, replay_episode_from_tape(init.clone(), &tape).unwrap());
        for raw in [true, false] {
            let (_, _, spans) = drive_episode_with_worker(&mut MockDomainEnv::default(), &mut make_worker(raw),
                prompt, config.clone(), None, |_, _| unreachable!(), |_| {}).unwrap();
            if !raw { assert_eq!(sync.2, spans); }
            let thinking: Vec<_> = spans.iter().filter(|s| matches!(s.kind, EpisodeSpanKind::AssistantRelaySpan {
                phase: RelayPhase::ThinkingBody, .. })).collect();
            let (close, body) = thinking.split_last().unwrap();
            assert!(body.iter().all(|s| !s.thinking_budget_forced && s.pen == PenOwner::PayloadPen));
            assert_eq!(body.iter().flat_map(|s| s.token_ids.iter().copied()).collect::<Vec<_>>(), ids);
            assert!(close.thinking_budget_forced);
            assert_eq!((close.pen, close.producer_bank, close.requested_bank, close.resolved_bank),
                (PenOwner::HarnessPen, None, CartridgeBank::ThinkingStance, CartridgeBank::Base));
            assert_eq!(close.token_ids, [TOKEN_THINK_CLOSE]);
            let replay = |spans: &[_]| drive_episode_replay(init.clone(), spans, Some(&family),
                |env, req| env.exec_step(req), |_, _| unreachable!());
            assert_eq!(replay(&spans).unwrap().0, sync.0);
            let mut tampered = spans.clone();
            tampered.iter_mut().find(|s| s.thinking_budget_forced).unwrap().thinking_budget_forced = false;
            assert!(replay(&tampered).is_err());
        }
    }
}

#[test]
fn postthink_raw_batch_replays_exact_ids_and_enforces_the_thinking_budget() {
    use portia_core::bpe::{TOKEN_IM_END, TOKEN_THINK_CLOSE};
    use portia_core::relay::{GenerateRawTokensReply, GenerationStopReason};

    let family: portia_core::ModelFamily = "Qwen/Qwen3.5-4B".parse().unwrap();
    let prompt = "Inspect accounts.";
    let policy = BankResolutionPolicy::AllRequestedMounted;
    let atomic = GenerationStopReason::StopToken { token_id: TOKEN_THINK_CLOSE };
    for (body_ids, text, stop) in [
        (vec![], "", atomic),
        (vec![301], "Inspect.", atomic),
        (vec![301, 302], "Inspect first.", atomic),
        (vec![301, 302, 303], "Inspect first.</think>", GenerationStopReason::LengthCapCensored),
    ] {
        let mut expected_ids = body_ids.clone();
        expected_ids.extend(stop.token_id());
        let config = EpisodeConfig {
            max_turns: 1,
            decode_policy: portia_runtime::TurnDecodePolicy {
                max_thinking_tokens: expected_ids.len(),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut live_env = MockDomainEnv::default();
        let env = QwenCoalgebraEnv::from(&live_env).prepare_for_session(config.reset_policy);
        let mut worker = ScriptedWorker::new(policy.clone());
        worker.provenance.resolved_model_family = Some(family.clone());
        worker.raw_reply = Some(GenerateRawTokensReply {
            emitted_token_ids: body_ids,
            text: text.to_owned(),
            stop_reason: stop,
            seq_len_after: 12,
            final_mux_state: None,
            tensor_vm_any_active: None,
        });
        for (id, piece) in super::common::mode_tokens(Mode::Probe) {
            worker.samples.push_back((id, piece.to_owned(), vec![]));
        }
        worker.samples.push_back((700, "SHOW TABLES;\n</sql>".into(), vec![]));
        let (_, receipt, wire) = drive_episode_with_worker(
            &mut live_env, &mut worker, prompt, config.clone(), None, |_, _| unreachable!(), |_| {},
        ).unwrap();
        assert!(worker.raw_reply.is_none());
        let idx = wire.iter().position(|span| matches!(
            span.kind, EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::ThinkingBody, .. }
        )).unwrap();
        assert_eq!(wire[idx].token_ids, expected_ids);

        let replay = |config: EpisodeConfig, spans: &[portia_runtime::EpisodeWireSpan]| {
            let initial = EpisodeStep::begin_with_bank_resolution(
                env.clone(), build_initial_qwen_prefill(prompt, config.reset_policy, &policy),
                config, policy.clone(),
            ).unwrap();
            drive_episode_replay(initial, spans, Some(&family), |env, req| env.exec_step(req), |_, _| unreachable!())
        };
        assert_eq!(receipt.provenance, worker.provenance);
        // A span tape carries the checkpoint family for the relay, while the live runner
        // adds its worker handshake to the summary after the shared episode completes.
        let replay_receipt = portia_runtime::SessionSummaryReceipt {
            provenance: RuntimeProvenance::default(),
            ..receipt
        };
        assert_eq!(replay(config.clone(), &wire).unwrap(), (QwenCoalgebraEnv::from(&live_env), replay_receipt));
        let mut short = config.clone();
        short.decode_policy.thinking_budget_policy = portia_runtime::ThinkingBudgetPolicy::AbortOnBudget;
        short.decode_policy.max_thinking_tokens -= 1;
        let short_limit = short.decode_policy.max_thinking_tokens;
        assert!(matches!(
            replay(short, &wire),
            Err(RuntimeError::SessionRun(SessionRunError::TokenBudgetExceeded { tokens_generated, token_budget, .. }))
                if token_budget == short_limit
                    && tokens_generated == if short_limit == 0 { 0 } else { expected_ids.len() }
        ));
        let mut invalid = wire;
        invalid[idx].token_ids[0] = TOKEN_IM_END;
        assert!(replay(config, &invalid).is_err());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_qwen_coalgebra_bisimulates_legacy_episode_machine_across_sync_async_tape_and_replay(
        policy in arb_qwen_bank_policy(),
        yolo_mode in any::<bool>(),
        write_decision in 0u8..3u8,
        double_nl_flags in proptest::collection::vec(any::<bool>(), 7),
        capture_on in any::<bool>(),
        plan_line in "[A-Za-z0-9_ ,.=]{4,28}",
    ) {
        let prompt = "Inspect accounts table and update row 7.";
        let write_reply = match write_decision {
            0 => SessionInterruptReply::ApproveWrite,
            1 => SessionInterruptReply::VetoWrite,
            _ => SessionInterruptReply::ReviseWrite {
                operator_note: "Update row 7 with v = 3 instead.".to_string(),
            },
        };

        let build_script = |w: &mut ScriptedWorker| {
            w.provenance = RuntimeProvenance::default();
            w.push_turn(Mode::Probe, &plan_line, "SHOW TABLES;", double_nl_flags[0]);
            w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[1]);
            w.push_turn(Mode::Write, &plan_line, "UPDATE accounts SET v = 2 WHERE id = 7;", double_nl_flags[2]);
            if yolo_mode || write_decision == 0 {
                w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[3]);
                w.push_turn(Mode::Result, &plan_line, r#"{"rows":[],"summary":"updated"}"#, double_nl_flags[4]);
            } else if write_decision == 1 {
                w.push_turn(Mode::Abstain, &plan_line, r#"{"reason":"vetoed"}"#, double_nl_flags[3]);
            } else {
                // ReviseWrite -> second Write approved -> verification Read -> Result.
                w.push_turn(Mode::Write, &plan_line, "UPDATE accounts SET v = 3 WHERE id = 7;", double_nl_flags[3]);
                w.push_turn(Mode::Read, &plan_line, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[4]);
                w.push_turn(Mode::Result, &plan_line, r#"{"rows":[],"summary":"revised and updated"}"#, double_nl_flags[5]);
            }
        };

        let cfg = EpisodeConfig {
            model_family: None,
            prior_kv_has_tool_obs: false,
            max_turns: 10,
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(128),
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: if capture_on {
                CaptureRequest::pre_mlp_and_residual([18])
            } else {
                CaptureRequest::none()
            },
        };

        // 1. Legacy imperative `EpisodeMachine` (`drive_episode_with_worker`).
        let mut legacy_env = MockDomainEnv { yolo: yolo_mode, ..MockDomainEnv::default() };
        let mut w_legacy = ScriptedWorker::new(policy.clone());
        build_script(&mut w_legacy);
        let mut legacy_ask_count = 0usize;
        let (_legacy_events, legacy_receipt, legacy_spans) = drive_episode_with_worker(
            &mut legacy_env,
            &mut w_legacy,
            prompt,
            cfg.clone(),
            None,
            |_, _| {
                let r = if legacy_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                legacy_ask_count += 1;
                Ok(r)
            },
            |_| {},
        ).expect("legacy episode succeeds");

        // 2. Pure `EpisodeStep` coalgebra driven via `drive_episode_sync` + `EpisodeReplayTape`.
        let base_coalgebra_env = QwenCoalgebraEnv::from(&MockDomainEnv {
            yolo: yolo_mode,
            ..MockDomainEnv::default()
        }).prepare_for_session(cfg.reset_policy);
        let init_prefill = build_initial_qwen_prefill(prompt, cfg.reset_policy, &policy);
        let initial_step = EpisodeStep::<QwenChatMlProtocol, MockObs, QwenCoalgebraEnv>::begin_with_bank_resolution(
            base_coalgebra_env,
            init_prefill,
            cfg,
            policy.clone(),
        ).expect("begin coalgebra");

        let mut w_sync = ScriptedWorker::new(policy.clone());
        build_script(&mut w_sync);
        let mut tape = EpisodeReplayTape::default();
        let mut sync_ask_count = 0usize;
        let (sync_env, sync_receipt, sync_spans) = drive_episode_sync(
            initial_step.clone(),
            &mut w_sync,
            |env, req| env.exec_step(req),
            |_, _| {
                let r = if sync_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                sync_ask_count += 1;
                Ok(r)
            },
            Some(&mut tape),
        ).expect("sync coalgebra succeeds");

        prop_assert_eq!(&sync_env, &QwenCoalgebraEnv::from(&legacy_env));
        prop_assert_eq!(&sync_receipt, &legacy_receipt);
        prop_assert_eq!(&sync_spans, &legacy_spans);
        prop_assert_eq!(&w_sync.ops, &w_legacy.ops);

        // 3. `drive_episode_async` produces identical output.
        let mut w_async = ScriptedWorker::new(policy);
        build_script(&mut w_async);
        let mut async_ask_count = 0usize;
        let (async_env, async_receipt, async_spans) = block_on_ready(drive_episode_async(
            initial_step.clone(),
            &mut w_async,
            |env, req| {
                let res = env.exec_step(req);
                std::future::ready(res)
            },
            |_, _| {
                let r = if async_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                async_ask_count += 1;
                std::future::ready(Ok(r))
            },
            None,
        )).expect("async coalgebra succeeds");
        prop_assert_eq!(&async_env, &sync_env);
        prop_assert_eq!(&async_receipt, &sync_receipt);
        prop_assert_eq!(&async_spans, &sync_spans);

        // 4. `replay_episode_from_tape` and `drive_episode_replay` (`0` worker calls!).
        let t0 = Instant::now();
        let (tape_env, tape_receipt, tape_spans) =
            replay_episode_from_tape(initial_step.clone(), &tape).expect("tape replay");
        let replay_elapsed = t0.elapsed();
        prop_assert!(replay_elapsed < Duration::from_millis(2), "Qwen replay took {:?}", replay_elapsed);
        prop_assert_eq!(&tape_env, &sync_env);
        prop_assert_eq!(&tape_receipt, &sync_receipt);
        prop_assert_eq!(&tape_spans, &sync_spans);

        let mut replay_ask_count = 0usize;
        let (span_env, span_receipt) = drive_episode_replay(
            initial_step,
            &sync_spans,
            sync_receipt.provenance.protocol_family().as_ref(),
            |env, req| env.exec_step(req),
            |_, _| {
                let r = if replay_ask_count == 0 {
                    write_reply.clone()
                } else {
                    SessionInterruptReply::ApproveWrite
                };
                replay_ask_count += 1;
                Ok(r)
            },
        ).expect("offline span replay");
        prop_assert_eq!(&span_env, &sync_env);
        prop_assert_eq!(&span_receipt, &sync_receipt);
    }

}
