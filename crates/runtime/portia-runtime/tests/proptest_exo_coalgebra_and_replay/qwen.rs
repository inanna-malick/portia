use super::*;

#[derive(Debug, Clone, PartialEq)]
struct QwenCoalgebraEnv {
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

    fn prepare_for_session(mut self, reset_policy: SessionResetPolicy) -> Self {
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
        self = Self::from(&m);
        self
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
            prior_kv_has_tool_obs: false,
            max_turns: 10,
            max_tokens_per_turn: 128,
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
        prop_assert!(t0.elapsed() < Duration::from_millis(2));
        prop_assert_eq!(&tape_env, &sync_env);
        prop_assert_eq!(&tape_receipt, &sync_receipt);
        prop_assert_eq!(&tape_spans, &sync_spans);

        let mut replay_ask_count = 0usize;
        let (span_env, span_receipt) = drive_episode_replay(
            initial_step,
            &sync_spans,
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
