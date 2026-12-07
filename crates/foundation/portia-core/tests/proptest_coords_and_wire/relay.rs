use super::*;
use portia_core::relay::protocol::inkling_exo_isa::OptionCSpanEndings;

#[test]
fn qwen_literal_constraints_must_not_contain_empty_alternatives() {
    for (items, valid) in [(vec![""], false), (vec!["x", ""], false), (vec![" "], true)] {
        let literals = portia_core::NonEmptyLiterals::try_new(items.into_iter().map(str::to_owned).collect()).unwrap();
        let grammars = BTreeMap::from([(Mode::Read, GrammarCartridgeSpec::LiteralSet(literals))]);
        let modes = LegalModeSet(vec![Mode::Read]);
        let wire = serde_json::json!({"legal_modes": modes, "payload_grammars": grammars});
        assert_eq!(QwenTurnGrammarSpec::try_new(modes, grammars).is_ok(), valid);
        assert_eq!(serde_json::from_value::<QwenTurnGrammarSpec>(wire).is_ok(), valid);
    }
}

#[test]
fn repeated_payload_grammar_keys_cannot_replace_a_constraint() {
    for second_key in ["Read", "READ"] {
        let wire = format!(r#"{{"legal_modes":["Read"],"payload_grammars":{{"Read":{{"kind":"literal_set","spec":["x"]}},"{second_key}":{{"kind":"unconstrained"}}}}}}"#);
        let error = serde_json::from_str::<QwenTurnGrammarSpec>(&wire).unwrap_err();
        if second_key == "Read" {
            assert!(error.to_string().contains("duplicate payload grammar for Read"), "{error}");
        } else {
            assert!(error.to_string().contains("unknown variant"), "{error}");
        }
    }
}

#[test]
fn qwen_grammar_requires_exact_coverage_at_both_boundaries() {
    use portia_core::PayloadGrammarAutomaton;
    for (legal, mapped, valid) in [
        (vec![], vec![], false),
        (vec![Mode::Ask], vec![], false),
        (vec![Mode::Ask], vec![Mode::Read], false),
        (vec![Mode::Ask], vec![Mode::Ask, Mode::Read], false),
        (vec![Mode::Ask, Mode::Ask], vec![Mode::Ask], false),
        (vec![Mode::Ask], vec![Mode::Ask], true),
    ] {
        let legal = LegalModeSet(legal);
        let map: BTreeMap<_, _> = mapped.into_iter()
            .map(|mode| (mode, GrammarCartridgeSpec::Unconstrained)).collect();
        let wire = serde_json::json!({"legal_modes": legal, "payload_grammars": map});
        let spec = QwenTurnGrammarSpec::try_new(legal, map);
        assert_eq!(spec.is_ok(), valid);
        let decoded = serde_json::from_value::<QwenTurnGrammarSpec>(wire.clone());
        assert_eq!(decoded.is_ok(), valid);
        if let Ok(spec) = spec {
            assert_eq!(spec, decoded.unwrap());
            assert_eq!(serde_json::to_value(&spec).unwrap(), wire);
            assert_eq!(spec.grammar_cartridge_spec(Mode::Ask), GrammarCartridgeSpec::Unconstrained);
            assert!(matches!(spec.grammar_cartridge_spec(Mode::Read), GrammarCartridgeSpec::LiteralSet(_)));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_inkling_exo_isa_coalgebra_and_pen_schedule_enforce_option_c_detach_and_token_hygiene(
        use_gear_shift in any::<bool>(),
        split_payload in any::<bool>(),
        use_text_channel in any::<bool>(),
        cot_tokens in proptest::collection::vec(10u32..5_000u32, 1..8),
        plan_tokens in proptest::collection::vec(2_000u32..4_000u32, 1..6),
        body_tokens in proptest::collection::vec(5_001u32..10_000u32, 1..8),
        hostile_val in arb_hostile_wire_string_test(),
    ) {
        let rg_gear = use_gear_shift.then(|| ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Rg),
            section_header_markdown: "\n\n## Rg Plan\n".to_string(),
            max_plan_tokens: 64,
            arm_visit41_deflator: false,
        });
        let fold_gear = use_gear_shift.then(|| ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Fold),
            section_header_markdown: "\n\n## Fold Plan\n".to_string(),
            max_plan_tokens: 64,
            arm_visit41_deflator: false,
        });

        let spec = ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            thinking_budget_policy: portia_core::ThinkingBudgetPolicy::ForceCloseAtBudget,
            wire_profile: portia_core::exo::ExoWireProfile::LegacyJson,
            effort: TmlReasoningEffort::XHigh099,
            max_orient_thinking_tokens: 128,
            branches: vec![
                ExoIsaBranchSpec {
                    channel: ExoChannel::Rg,
                    plan_gear_shift: rg_gear,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 128,
                    prefill_hud_text: None,
                },
                ExoIsaBranchSpec {
                    channel: ExoChannel::Fold,
                    plan_gear_shift: fold_gear,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Fold),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 128,
                    prefill_hud_text: None,
                },
            ],
            visit41_deflator: None,
            sampling: ExoSamplingParams::default(),
            kv_slot: None,
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
            turn_actuation: None,
        };

        let step = InklingExoIsaProtocol::begin_turn_coalgebra(
            BankResolutionPolicy::AllRequestedMounted,
            &spec,
            None, ()
        );
        let TurnCoalgebraStep::GenerateSpan { cont, .. } = step else {
            panic!("InklingExoIsaProtocol must open with GenerateSpan");
        };

        let (selected_channel, prod_bank, payload_text) = if use_text_channel {
            let safe_script = format!("ctx.keep_goal().h2(\"Note\", {:?}).build()", hostile_val.trim());
            (
                ExoChannel::Fold,
                CartridgeBank::ExoPayload(ExoChannel::Fold),
                safe_script,
            )
        } else {
            let args_json = serde_json::json!({ "pat": hostile_val, "path": "." }).to_string();
            (
                ExoChannel::Rg,
                CartridgeBank::ExoPayload(ExoChannel::Rg),
                args_json,
            )
        };

        let mut spans = Vec::new();
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "<|message_model|><|content_thinking|>".to_string(),
            token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoRole(ExoRoleStance::Implementer)),
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "inspecting repository".to_string(),
            token_ids: cot_tokens.clone(),
        });
        if use_gear_shift {
            let pbank = CartridgeBank::ExoPlan(selected_channel);
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: pbank,
                text: "\n\n## Plan\n".to_string(),
                token_ids: vec![201, 202],
            });
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(pbank),
                consumer_bank: pbank,
                text: "execute targeted check".to_string(),
                token_ids: plan_tokens.clone(),
            });
        }
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: selected_channel.token_str().to_string(),
            token_ids: vec![selected_channel.token_id()],
        });

        if split_payload {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: prod_bank,
                text: payload_text.clone(),
                token_ids: body_tokens.clone(),
            });
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: "<|end_message|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE],
            });
        } else {
            let mut combined_body = body_tokens.clone();
            combined_body.push(TOK_END_MESSAGE);
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{payload_text}<|end_message|>"),
                token_ids: combined_body,
            });
        }

        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|content_model_end_sampling|>".to_string(),
            token_ids: vec![TOK_MODEL_END_SAMPLING],
        });

        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&spans, ()).is_ok());

        // Mutation checks: (a) failing to detach consumer_bank -> Base on 200_010, (b) injecting 200_054.
        let mut un_detached = spans.clone();
        let close_payload_idx = un_detached.len() - 2;
        un_detached[close_payload_idx].consumer_bank = prod_bank;
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&un_detached, ()).is_err());

        let mut with_img_tok = spans.clone();
        with_img_tok[1].token_ids.push(TOK_IMAGE_PLACEHOLDER);
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&with_img_tok, ()).is_err());

        let bad_thinking_reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text.clone(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: with_img_tok,
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        };
        prop_assert!(
            InklingExoIsaProtocol::finalize_span_output(
                &BankResolutionPolicy::AllRequestedMounted,
                &spec,
                bad_thinking_reply,
            )
            .is_err(),
            "finalize_span_output must reject malformed ThinkingBody"
        );

        let reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text.clone(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        };

        let TurnCoalgebraStep::Complete(completed) = cont.resume(reply).expect("valid span turn") else {
            panic!("TurnSpanCont::resume must complete InklingExoIsaProtocol turn");
        };
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&completed.spans, ()).is_ok());
        prop_assert!(completed.spans.iter().any(|s| s.phase == RelayPhase::ThinkingBody));
        prop_assert_eq!(completed.mode, selected_channel);
        prop_assert_eq!(
            completed.action,
            ExoIsaTurnAction {
                channel: selected_channel,
                plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
                raw_payload: payload_text.clone(),
                payload_truncated: false,
            }
        );

        // Verify `build_option_c_spans` across HarnessPen `[200_010, 200_006]` detach & HUD prefill!
        let hud_pair = use_text_channel.then_some(("[kv=512 turns=t0]\n", &[301u32, 302u32][..]));
        let plan_input = use_gear_shift.then_some(
            portia_core::relay::protocol::inkling_exo_isa::OptionCPlanSpanInput {
                plan_bank: CartridgeBank::ExoPlan(selected_channel),
                header_text: "\n\n## Plan\n",
                header_tokens: &[201u32, 202u32],
                body_text: "execute targeted check",
                body_tokens: plan_tokens.as_slice(),
            },
        );
        let built_spans = InklingExoIsaProtocol::build_option_c_spans(
            CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            CartridgeBank::OrientTrunk,
            selected_channel,
            prod_bank,
            "inspecting repository",
            &cot_tokens,
            plan_input,
            hud_pair,
            &payload_text,
            &body_tokens,
            OptionCSpanEndings {
                thinking_budget_forced: false,
                harness_detach_end_message: split_payload,
            },
        )
        .expect("build_option_c_spans must satisfy verify_pen_schedule");
        let built_reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text,
            injected_hud: use_text_channel.then(|| "[kv=512 turns=t0]\n".to_string()),
            thinking_truncated: false,
            payload_truncated: false,
            spans: built_spans,
            seq_len_after: 48,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        };
        let finalized_built = InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            built_reply,
        )
        .expect("finalize_span_output on build_option_c_spans");
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&finalized_built.spans, ()).is_ok());
        prop_assert!(
            finalized_built
                .full_wire_text
                .ends_with("<|end_message|><|content_model_end_sampling|>"),
            "full_wire_text must end with exact Inkling-2-Mini 200006 literal: {}",
            finalized_built.full_wire_text
        );

        let default_spec = ExoIsaTurnRequestSpec::default();
        prop_assert_eq!(default_spec.effort, TmlReasoningEffort::XHigh099);
        prop_assert_eq!(default_spec.max_orient_thinking_tokens, 16_384);
        prop_assert_eq!(default_spec.sampling.temperature, 1.0);
        prop_assert_eq!(default_spec.sampling.min_p, 0.02);
    }

    #[test]
    fn prop_qwen_turn_coalgebra_matches_relay_machine_and_mounts_grammar_once_per_phase(
        mode_idx in 0usize..6,
        use_double_nl in any::<bool>(),
    ) {
        let mode = Mode::ALL[mode_idx];
        let payload = match mode {
            Mode::Probe => "SHOW TABLES;",
            Mode::Read => "SELECT 1;",
            Mode::Ask => "Which account should be updated?",
            Mode::Write => "UPDATE t SET x = 1 WHERE id = 1;",
            Mode::Result => r#"{"rows":[],"summary":"Completed check."}"#,
            Mode::Abstain => r#"{"reason":"insufficient permissions"}"#,
        };
        let spec = QwenTurnGrammarSpec::try_new(
            LegalModeSet::all(),
            Mode::ALL.into_iter().map(|mode| {
                let grammar = if mode == Mode::Result {
                    GrammarCartridgeSpec::result_payload()
                } else {
                    GrammarCartridgeSpec::Unconstrained
                };
                (mode, grammar)
            }).collect(),
        ).unwrap();
        let policy = BankResolutionPolicy::AllRequestedMounted;

        // Drive pure TurnCoalgebraStep<QwenChatMlProtocol> and count grammar mounts per phase.
        let mut step = QwenChatMlProtocol::begin_turn_coalgebra(policy.clone(), &spec, None, portia_sql_types::lexer::sql_has_unclosed_quote);
        let mut grammar_mounts_by_phase: BTreeMap<String, usize> = BTreeMap::new();
        let mut sample_queue = vec![
            (99, "Consider the available evidence.\n".to_string()),
            (portia_core::bpe::TOKEN_THINK_CLOSE, "</think>".to_string()),
        ];
        sample_queue.push((100, format!(" {}", mode.as_str())));
        sample_queue.push((TOKEN_CLOSE_BRACKET, "]".to_string()));
        sample_queue.push((3001, " Verify schema".to_string()));
        sample_queue.push((3002, " carefully.".to_string()));
        if use_double_nl {
            sample_queue.push((TOKEN_DOUBLE_NEWLINE, "\n\n".to_string()));
        } else {
            sample_queue.push((TOKEN_NEWLINE, "\n".to_string()));
        }
        sample_queue.push((4001, payload.to_string()));
        sample_queue.push((TOKEN_NEWLINE, "\n".to_string()));
        sample_queue.push((5001, mode.route_tag().close_tag().to_string()));
        let mut cursor = 0usize;

        let coalgebra_completed = loop {
            match step {
                TurnCoalgebraStep::Prefill { req, cont } => {
                    let tids: Vec<u32> = req.chunk.as_str().bytes().take(4).map(u32::from).collect();
                    step = cont.resume(PrefillReply {
                        qwen_thinking_tokens: None,
                        model_family: None,
                        token_ids: tids,
                        captured_layers: BTreeMap::new(),
                        captured_sites: BTreeMap::new(),
                    }).expect("prefill resume");
                }
                TurnCoalgebraStep::SampleToken { req, cont } => {
                    if req.grammar_spec.is_some() {
                        *grammar_mounts_by_phase.entry(format!("{:?}", req.phase)).or_insert(0) += 1;
                    }
                    let (tid, piece) = sample_queue[cursor].clone();
                    cursor += 1;
                    step = cont.resume(SampleTokenReply {
                        token_id: tid,
                        token_piece: piece,
                        token_ids: vec![tid],
                    }).expect("sample resume");
                }
                TurnCoalgebraStep::ConsumeToken { req, cont } => {
                    step = cont.resume(ConsumeTokenReply {
                        token_ids: vec![req.token_id],
                        captured_layers: BTreeMap::new(),
                        captured_sites: BTreeMap::new(),
                    }).expect("consume resume");
                }
                TurnCoalgebraStep::GenerateSpan { .. } => panic!("Qwen never emits GenerateSpan"),
                TurnCoalgebraStep::Complete(done) => break done,
            }
        };

        // Grammar must be mounted ONCE on ModeLabel, ONCE on PlanBody, ONCE on PayloadBody!
        prop_assert_eq!(grammar_mounts_by_phase.get("ThinkingBody"), Some(&1));
        prop_assert_eq!(grammar_mounts_by_phase.get("ModeLabel"), Some(&1));
        prop_assert_eq!(grammar_mounts_by_phase.get("PlanBody"), Some(&1));
        prop_assert_eq!(grammar_mounts_by_phase.get("PayloadBody"), Some(&1));

        // Drive imperative RelayMachine over the identical tokens and assert 100% CompletedRelayTurn parity!
        let mut machine = RelayMachine::with_bank_resolution(policy, portia_sql_types::lexer::sql_has_unclosed_quote);
        machine.bind_legal_modes(&spec);
        let mut idx = 0usize;
        while machine.phase() != RelayPhase::TurnComplete {
            if machine.active_pen() == PenOwner::HarnessPen {
                let sel = machine.selected_mode();
                machine.flush_harness_prefill(|txt| {
                    let norm = portia_core::NormalizedWireChunk::normalize(txt, sel);
                    norm.as_str().bytes().take(4).map(u32::from).collect()
                }).expect("machine prefill");
            } else {
                let (tid, ref piece) = sample_queue[idx];
                idx += 1;
                machine.step_trunk_token(tid, piece).expect("machine step");
            }
        }
        let imperative_completed = machine.into_completed_turn(|txt| {
            let norm = portia_core::NormalizedWireChunk::normalize(txt, Some(mode));
            norm.as_str().bytes().take(4).map(u32::from).collect()
        }).expect("machine complete");

        prop_assert_eq!(coalgebra_completed.thinking.as_str(), "Consider the available evidence.\n");
        prop_assert_eq!(coalgebra_completed.plan.as_str(), "Verify schema carefully.");
        prop_assert_eq!(coalgebra_completed, imperative_completed);
        prop_assert!(
            INKLING_UNPADDED_VOCAB_SIZE > INKLING_NATURAL_VOCAB_LIMIT as usize
        );
    }

}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn retained_thinking_ends_at_the_active_phase_budget(
        orient_ids in proptest::collection::vec(0..INKLING_NATURAL_VOCAB_LIMIT, 1..8),
        plan_ids in proptest::collection::vec(0..INKLING_NATURAL_VOCAB_LIMIT, 1..8),
        effort in 1u16..1000,
        with_plan in any::<bool>(),
    ) {
        use portia_core::exo::ExoWireProfile;
        use portia_core::relay::protocol::inkling_exo_isa::OptionCPlanSpanInput;
        use portia_core::ThinkingBudgetPolicy::{AbortOnBudget, ForceCloseAtBudget};

        // The stock mount physically consumes every token on Base. An OrientTrunk
        // close here would change the KV prefix even though it has identical IDs.
        let bank = CartridgeBank::Base;
        let mount = BankResolutionPolicy::UnpatchedBaseTrunk;
        let channel = ExoChannel::Fork;
        let plan = with_plan.then_some(OptionCPlanSpanInput {
            plan_bank: bank, header_text: "## Fork Plan", header_tokens: &[31],
            body_text: "plan", body_tokens: &plan_ids,
        });
        for profile in [ExoWireProfile::LegacyJson, ExoWireProfile::NativeSympathetic] {
            for forced in [false, true] {
                // A natural stop consumes the final draw, which contributes no plain ID.
                // Entering plan also required a natural stop in the orient phase.
                let spec = ExoIsaTurnRequestSpec {
                    wire_profile: profile,
                    effort: TmlReasoningEffort::from_milli(effort).unwrap(),
                    thinking_budget_policy: ForceCloseAtBudget,
                    max_orient_thinking_tokens: orient_ids.len() + usize::from(with_plan || !forced),
                    branches: vec![ExoIsaBranchSpec {
                        channel,
                        plan_gear_shift: with_plan.then_some(ExoPlanGearShiftSpec {
                            plan_bank: CartridgeBank::ExoPlan(channel),
                            section_header_markdown: "## Fork Plan".into(),
                            max_plan_tokens: plan_ids.len() + usize::from(!forced),
                            arm_visit41_deflator: false,
                        }),
                        payload_bank: CartridgeBank::ExoPayload(channel),
                        prefill_hud_text: None,
                        payload_grammar: GrammarCartridgeSpec::Unconstrained,
                        max_payload_tokens: 8,
                    }],
                    ..Default::default()
                };
                let spans = InklingExoIsaProtocol::build_option_c_spans(
                    bank, bank, channel, bank, "orient", &orient_ids, plan, None, "x", &[42],
                    OptionCSpanEndings {
                        thinking_budget_forced: forced,
                        harness_detach_end_message: false,
                    },
                ).unwrap();
                let output = ExoIsaTurnOutput {
                    channel,
                    spans,
                    orient_thinking_md: "orient".into(),
                    plan_section_md: with_plan.then(|| "plan".into()),
                    raw_payload: "x".into(),
                    thinking_budget_forced: forced,
                    thinking_truncated: forced,
                    ..Default::default()
                };
                let check = |request: &ExoIsaTurnRequestSpec, reply: &ExoIsaTurnOutput| {
                    InklingExoIsaProtocol::finalize_span_output(&mount, request, reply.clone())
                };
                let turn = check(&spec, &output).unwrap();
                prop_assert_eq!(turn.thinking_budget_forced(), forced);
                let close = turn.spans.iter().position(|span| span.phase == RelayPhase::PostThinkingPrefill).unwrap();
                prop_assert_eq!(&turn.spans[close].token_ids, &[TOK_END_MESSAGE, TOK_MESSAGE_MODEL]);
                prop_assert_eq!(turn.spans[close].pen, PenOwner::HarnessPen);
                prop_assert_eq!(turn.spans[close].consumer_bank, bank);
                prop_assert_eq!(turn.spans.iter().filter(|span| span.thinking_budget_forced).count(), usize::from(forced));

                let mut changed = output.clone();
                changed.spans[close].thinking_budget_forced = !forced;
                prop_assert!(check(&spec, &changed).is_err(), "span and turn receipts must agree");
                changed.thinking_budget_forced = !forced;
                changed.thinking_truncated = !forced;
                prop_assert!(check(&spec, &changed).is_err(), "the active budget determines the truthful receipt");
                let abort = ExoIsaTurnRequestSpec { thinking_budget_policy: AbortOnBudget, ..spec.clone() };
                prop_assert_eq!(check(&abort, &output).is_ok(), !forced);

                if forced {
                    let mut misplaced = output.clone();
                    misplaced.spans[close].thinking_budget_forced = false;
                    misplaced.spans[close - 1].thinking_budget_forced = true;
                    prop_assert!(check(&spec, &misplaced).is_err());
                    let mut malformed_close = output.clone();
                    malformed_close.spans[close].token_ids.pop();
                    prop_assert!(check(&spec, &malformed_close).is_err());
                    let mut wrong_owner = output.clone();
                    wrong_owner.spans[close].pen = PenOwner::PayloadPen;
                    prop_assert!(check(&spec, &wrong_owner).is_err());
                }
                let mut wrong_bank = output.clone();
                wrong_bank.spans[close].consumer_bank = CartridgeBank::OrientTrunk;
                prop_assert!(check(&spec, &wrong_bank).is_err(), "thinking close must use the resolved orient bank");
                let muted = ExoIsaTurnRequestSpec { effort: TmlReasoningEffort::NONE, ..spec.clone() };
                prop_assert!(check(&muted, &output).is_err(), "effort zero disables the thinking envelope");
                let zero_orient = ExoIsaTurnRequestSpec { max_orient_thinking_tokens: 0, ..spec.clone() };
                prop_assert!(check(&zero_orient, &output).is_err(), "zero orient draws cannot produce plain IDs");
                if with_plan {
                    let mut missing_header = output.clone();
                    missing_header.spans.retain(|s| s.phase != RelayPhase::PostModePrefill);
                    for (index, span) in missing_header.spans.iter_mut().enumerate() {
                        span.step_index = index;
                    }
                    prop_assert!(check(&spec, &missing_header).is_err(), "plan body needs its configured header");
                    let mut no_header = spec.clone();
                    no_header.branches[0].plan_gear_shift.as_mut().unwrap().section_header_markdown.clear();
                    prop_assert!(check(&no_header, &missing_header).is_ok(), "an explicitly empty header emits no span");
                    no_header.max_orient_thinking_tokens = orient_ids.len();
                    prop_assert!(check(&no_header, &missing_header).is_err(), "headerless plan also requires a natural orient stop");
                    let mut zero_plan = spec.clone();
                    zero_plan.branches[0].plan_gear_shift.as_mut().unwrap().max_plan_tokens = 0;
                    prop_assert!(check(&zero_plan, &output).is_err(), "zero plan draws cannot produce plain IDs");
                    let already_exhausted = ExoIsaTurnRequestSpec {
                        max_orient_thinking_tokens: orient_ids.len(), ..spec
                    };
                    prop_assert!(check(&already_exhausted, &output).is_err(), "orient exhaustion cannot enter plan");
                }
            }
        }
    }
}

#[test]
fn exo_turn_request_requires_explicit_effort_and_defaults_legacy_policy() {
    use portia_core::{exo::ExoWireProfile, ThinkingBudgetPolicy};
    let mut wire = serde_json::to_value(ExoIsaTurnRequestSpec::default()).unwrap();
    let fields = wire.as_object_mut().unwrap();
    fields.remove("wire_profile");
    fields.remove("thinking_budget_policy");
    let legacy: ExoIsaTurnRequestSpec = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(legacy.wire_profile, ExoWireProfile::LegacyJson);
    assert_eq!(legacy.thinking_budget_policy, ThinkingBudgetPolicy::AbortOnBudget);
    wire.as_object_mut().unwrap().remove("effort");
    assert!(serde_json::from_value::<ExoIsaTurnRequestSpec>(wire).is_err());
}

#[test]
fn finalize_span_output_preserves_edit_to_read_pivot_and_accepts_truncated_payload() {
    use portia_core::exo::{ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec};
    use portia_core::relay::protocol::inkling_exo_isa::{
        ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol, OptionCPlanSpanInput,
    };
    use portia_core::relay::BankResolutionPolicy;
    use portia_core::{CartridgeBank, ExoRoleStance, GrammarCartridgeSpec};

    let spec = ExoIsaTurnRequestSpec {
        role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        orient_bank: CartridgeBank::OrientTrunk,
        branches: vec![
            ExoIsaBranchSpec {
                channel: ExoChannel::Edit,
                plan_gear_shift: Some(ExoPlanGearShiftSpec {
                    plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
                    section_header_markdown: "\n\n## Edit Plan\n".to_string(),
                    max_plan_tokens: 128,
                    arm_visit41_deflator: false,
                }),
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                prefill_hud_text: None,
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
            },
            ExoIsaBranchSpec {
                channel: ExoChannel::Read,
                plan_gear_shift: None,
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                prefill_hud_text: None,
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
            },
        ],
        ..ExoIsaTurnRequestSpec::default()
    };

    let pivot_spans = InklingExoIsaProtocol::build_option_c_spans(
        CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        CartridgeBank::OrientTrunk,
        ExoChannel::Read,
        CartridgeBank::ExoPayload(ExoChannel::Read),
        "orienting on target file",
        &[101, 102],
        Some(OptionCPlanSpanInput {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            header_text: "\n\n## Edit Plan\n",
            header_tokens: &[201, 202],
            body_text: "need to inspect lines 1..40 before editing",
            body_tokens: &[203, 204],
        }),
        None,
        r#"{"path":"src/lib.rs","lo":1,"hi":40}"#,
        &[301, 302],
        OptionCSpanEndings::default(),
    )
    .expect("build pivot spans");

    // 1. Without pre_plan_channel, Read (`plan_gear_shift == None`) rejects Edit's PlanBody spans.
    let missing_pivot = ExoIsaTurnOutput {
        channel: ExoChannel::Read,
        pre_plan_channel: None,
        orient_thinking_md: "orienting on target file".to_string(),
        plan_section_md: Some("need to inspect lines 1..40 before editing".to_string()),
        raw_payload: r#"{"path":"src/lib.rs","lo":1,"hi":40}"#.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans: pivot_spans.clone(),
        seq_len_after: 42,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
        ..ExoIsaTurnOutput::default()
    };
    assert!(
        InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            missing_pivot
        )
        .is_err(),
        "Read without pre_plan_channel must reject PostModePrefill/PlanBody spans"
    );

    // 2. With pre_plan_channel: Some(Edit), Edit -> Read pivot validates cleanly.
    let valid_pivot = ExoIsaTurnOutput {
        pre_plan_channel: Some(ExoChannel::Edit),
        ..ExoIsaTurnOutput {
            channel: ExoChannel::Read,
            pre_plan_channel: None,
            orient_thinking_md: "orienting on target file".to_string(),
            plan_section_md: Some("need to inspect lines 1..40 before editing".to_string()),
            raw_payload: r#"{"path":"src/lib.rs","lo":1,"hi":40}"#.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: pivot_spans.clone(),
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        }
    };
    let done_pivot = InklingExoIsaProtocol::finalize_span_output(
        &BankResolutionPolicy::AllRequestedMounted,
        &spec,
        valid_pivot,
    )
    .expect("Edit -> Read post-plan pivot must succeed");
    assert_eq!(done_pivot.action.channel, ExoChannel::Read);
    assert!(!done_pivot.action.payload_truncated);

    assert_eq!(done_pivot.spans, pivot_spans);

    // 3. payload_truncated: true allows incomplete JSON through finalize_span_output so scheduler
    //    can emit recoverable ModelVisibleToolError::PayloadTruncated.
    let truncated_spans = InklingExoIsaProtocol::build_option_c_spans(
        CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        CartridgeBank::OrientTrunk,
        ExoChannel::Edit,
        CartridgeBank::ExoPayload(ExoChannel::Edit),
        "applying large edit",
        &[101],
        Some(OptionCPlanSpanInput {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            header_text: "\n\n## Edit Plan\n",
            header_tokens: &[201],
            body_text: "patch file",
            body_tokens: &[202],
        }),
        None,
        r#"{"path":"src/lib.rs","old":"unterminated"#,
        &[301, 302, 303],
        OptionCSpanEndings::default(),
    )
    .expect("build truncated spans");
    let unflagged_trunc = ExoIsaTurnOutput {
        channel: ExoChannel::Edit,
        pre_plan_channel: None,
        orient_thinking_md: "applying large edit".to_string(),
        plan_section_md: Some("patch file".to_string()),
        raw_payload: r#"{"path":"src/lib.rs","old":"unterminated"#.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans: truncated_spans.clone(),
        seq_len_after: 20,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
        ..ExoIsaTurnOutput::default()
    };
    assert!(
        InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            unflagged_trunc
        )
        .is_ok(),
        "a framed malformed payload must reach the active profile decoder"
    );

    let flagged_trunc = ExoIsaTurnOutput {
        payload_truncated: true,
        spans: truncated_spans,
        ..ExoIsaTurnOutput {
            channel: ExoChannel::Edit,
            pre_plan_channel: None,
            orient_thinking_md: "applying large edit".to_string(),
            plan_section_md: Some("patch file".to_string()),
            raw_payload: r#"{"path":"src/lib.rs","old":"unterminated"#.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: Vec::new(),
            seq_len_after: 20,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        }
    };
    let done_trunc = InklingExoIsaProtocol::finalize_span_output(
        &BankResolutionPolicy::AllRequestedMounted,
        &spec,
        flagged_trunc,
    )
    .expect("flagged payload_truncated must pass finalize_span_output");
    assert!(done_trunc.action.payload_truncated);
}
