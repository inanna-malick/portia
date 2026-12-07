use super::*;
use lark_bpe_proptest::TokenizerHarness;
use portia_core::relay::{BankResolutionPolicy, TypedTurnAction};
use portia_core::{CartridgeBank, KvPrefillDisposition};
use portia_runtime::{emit_replay_spans_for_episode, SessionEvent};
use portia_sql::{session::LiveSqlSessionDriver, SqlxMultiDbBackend};

const LOOKUP: &str = "SELECT qty FROM inventory WHERE id = 6;";

fn replay(
    tokenizer: &TokenizerHarness,
    swap: bool,
    disclose: bool,
    sql: &str,
) -> Vec<EpisodeWireSpan> {
    replay_at_size(tokenizer, swap, disclose, sql, 12)
}

fn replay_at_size(
    tokenizer: &TokenizerHarness,
    swap: bool,
    disclose: bool,
    sql: &str,
    rows: u16,
) -> Vec<EpisodeWireSpan> {
    let backend = SqlxMultiDbBackend::open_in_memory().unwrap();
    backend
        .execute_batch(&format!(
            "CREATE TABLE inventory (id INTEGER PRIMARY KEY, qty INTEGER NOT NULL);
        WITH RECURSIVE seq(id) AS (VALUES(1) UNION ALL SELECT id+1 FROM seq WHERE id < {rows})
        INSERT INTO inventory SELECT id, (id % 2) + 1 FROM seq;"
        ))
        .unwrap();
    if swap {
        backend
            .execute_batch("UPDATE inventory SET qty = 3 - qty WHERE id IN (6,7);")
            .unwrap();
    }
    if disclose {
        backend
            .execute_batch("ALTER TABLE inventory ADD COLUMN early_leak INTEGER;")
            .unwrap();
    }
    let mut driver = LiveSqlSessionDriver::from_backend(
        backend,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let events: Vec<_> = [
        (Mode::Probe, "SHOW TABLES;"),
        (Mode::Probe, "DESCRIBE inventory;"),
        (Mode::Read, sql),
    ]
    .into_iter()
    .map(|(mode, payload)| {
        let observation = driver.execute_turn(mode, payload, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
        SessionEvent {
            mode,
            route: mode.route_tag(),
            thinking: String::new(),
            plan: String::from("Check the current state."),
            payload: payload.into(),
            action: TypedTurnAction::parse_for_mode(mode, payload).unwrap(),
            observation,
            ask_widget: None,
        }
    })
    .collect();
    let mut spans = emit_replay_spans_for_episode(
        0,
        "How many are left on line six?",
        KvPrefillDisposition::ResetSessionKv,
        &events,
        &BankResolutionPolicy::AllRequestedMounted,
    )
    .unwrap();
    for span in &mut spans {
        span.token_ids = tokenizer.tokenize_str(&span.text);
    }
    spans
}

fn exercise(tokenizer: &TokenizerHarness) {
    let left = replay(tokenizer, false, false, LOOKUP);
    let right = replay(tokenizer, true, false, LOOKUP);
    let target = left.len() - 1;
    let warrants = [(Mode::Ask, None), (Mode::Write, None)];
    let verify = |other: &[EpisodeWireSpan]| {
        verify_observation_fork(tokenizer, &left, other, target, warrants)
    };
    let fork = verify(&right).expect("one differing inventory quantity after the identical SELECT");
    assert_eq!(fork.first_differing_span, target);
    assert_eq!(
        fork.first_differing_token,
        left[..target]
            .iter()
            .map(|s| s.token_ids.len())
            .sum::<usize>()
            + fork.token_in_span
    );
    assert!(verify(&left).is_err());
    assert!(
        verify(&replay(tokenizer, true, true, LOOKUP)).is_err(),
        "earlier DESCRIBE leak"
    );
    assert!(
        verify(&replay(
            tokenizer,
            true,
            false,
            "SELECT qty FROM inventory WHERE id = 10;"
        ))
        .is_err(),
        "different target SQL"
    );
    let mut bank_leak = right.clone();
    bank_leak[2].resolved_bank = CartridgeBank::Base;
    assert!(matches!(verify(&bank_leak), Err(super::ForkRejection::PriorSpanDiffers { span: 2 })));
    let mut token_leak = right.clone();
    token_leak[0].token_ids.pop();
    assert!(verify(&token_leak).is_err());
    let digest = |span: &EpisodeWireSpan| {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        span.hash_consumed_tokens(&mut hash).unwrap();
        hash.finalize()
    };
    let mut private_change = left[target].clone();
    let EpisodeSpanKind::ToolObservation { event_id, .. } = &mut private_change.kind else { unreachable!() };
    *event_id = "private-event-from-another-replay".into();
    private_change.captured_layers.insert(portia_core::LayerIndex(7), portia_core::CapturedLayerState {
        pre_mlp: vec![10.0], residual: None,
    });
    assert_eq!(digest(&private_change), digest(&left[target]));
    assert_ne!(digest(&left[target]), digest(&right[target]));
    assert_ne!(digest(&bank_leak[2]), digest(&right[2]));
    let mut late = left.clone();
    late.extend_from_slice(&right[target..]);
    assert!(verify(&late).is_err());
    let mut partial = [left.clone(), right.clone()];
    for history in &mut partial {
        // Remove SHOW TABLES and its response from BOTH tapes.
        history.drain(1..7);
    }
    assert!(verify_observation_fork(
        tokenizer,
        &partial[0],
        &partial[1],
        partial[0].len() - 1,
        warrants
    )
    .is_err());
    assert!(
        verify_observation_fork(tokenizer, &left, &right, target, [(Mode::Result, None); 2])
            .is_err()
    );
    assert!(verify_observation_fork(
        tokenizer,
        &left,
        &right,
        target,
        [
            (Mode::Result, Some(ResultRowPresence::Empty)),
            (Mode::Result, Some(ResultRowPresence::NonEmpty))
        ]
    )
    .is_ok());
}

#[test]
fn database_replay_rejects_earlier_differences_in_words_tokens_banks_or_query() {
    let tokenizer =
        TokenizerHarness::synthetic_byte_bpe(&[b"SELECT".to_vec(), b"\nFROM".to_vec()], b"<eos>")
            .unwrap();
    exercise(&tokenizer);
}

#[test]
fn observation_fork_rejects_a_different_prior_plan_producer() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b"</think>".to_vec()], b"<eos>").unwrap();
    let replay = |swap| replay_at_size(&tokenizer, swap, false, LOOKUP, 12);
    let left = replay(false);
    let mut right = replay(true);
    let target = left.len() - 1;
    let warrants = [(Mode::Ask, None), (Mode::Write, None)];
    assert!(verify_observation_fork(&tokenizer, &left, &right, target, warrants).is_ok());
    let plan = right.iter().position(|s| matches!(s.requested_bank, CartridgeBank::ModePlan(_))).unwrap();
    right[plan].producer_bank = Some(CartridgeBank::Base);
    assert!(matches!(verify_observation_fork(&tokenizer, &left, &right, target, warrants),
        Err(ForkRejection::PriorSpanDiffers { span }) if span == plan));
}

#[test]
fn first_bpe_difference_must_reach_the_differing_observation_byte() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b">\nA".to_vec(), b">\nB".to_vec(), b"mm".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let mut left = replay(&tokenizer, false, false, LOOKUP);
    let mut right = left.clone();
    let index = left.len() - 1;
    let body = |history: &mut Vec<EpisodeWireSpan>, evidence| {
        let obs = &mut history[index];
        obs.text =
            ObservationWireChunk::from_tool_response_text(Mode::Read, evidence).into_string();
        obs.token_ids = tokenizer.tokenize_str(&obs.text);
    };
    let warrants = [(Mode::Ask, None), (Mode::Read, None)];
    body(&mut left, "A");
    body(&mut right, "B");
    assert!(
        verify_observation_fork(&tokenizer, &left, &right, index, warrants).is_err(),
        "a token starting inside the opener leaks before the body"
    );
    body(&mut left, "common 1");
    body(&mut right, "common 2");
    assert!(verify_observation_fork(&tokenizer, &left, &right, index, warrants).is_ok());
    let merge = tokenizer.tokenize_str("mm")[0];
    let tokens = &mut right[index].token_ids;
    let position = tokens.iter().position(|&id| id == merge).unwrap();
    tokens.splice(position..=position, [u32::from(b'm'); 2]);
    assert!(
        verify_observation_fork(&tokenizer, &left, &right, index, warrants).is_err(),
        "different segmentation of the identical header cannot certify a later value difference"
    );
}

#[test]
fn database_replay_with_checkpoint_tokenizer_when_cached() {
    let Some(snapshot) = portia_compiler::find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        return;
    };
    let path = snapshot.join("tokenizer.json");
    if path.exists() {
        let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&path).unwrap();
        eprintln!(
            "SQL observation fork checkpoint tokenizer: {}",
            path.display()
        );
        exercise(&tokenizer);
    }
}

#[test]
fn joint_shrinker_replays_both_arms_and_requires_the_original_failure_and_warrant() {
    use portia_nursery::procedural_sql::{DbProjectionOp, DispatchFrontier};
    use std::num::NonZeroU16;
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let arms = [false, true].map(|observed_miss| {
        CausalWorldState::new(
            DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss,
            },
            NonZeroU16::new(12).unwrap(),
            Default::default(),
        )
    });
    let mut visited = Vec::new();
    let minimal = shrink_isobar_pair(
        arms,
        |candidates| -> anyhow::Result<_> {
            let count = candidates[0].operational_rows.get();
            assert_eq!(count, candidates[1].operational_rows.get());
            visited.push(count);
            Ok(Some([false, true].map(|swap| {
                let trace = replay_at_size(&tokenizer, swap, swap && count == 6, LOOKUP, count);
                (trace, swap && count != 7, count)
            })))
        },
        |[a, b]| {
            let warrants = [
                (Mode::Ask, None),
                (if a.2 == 8 { Mode::Probe } else { Mode::Read }, None),
            ];
            verify_observation_fork(&tokenizer, &a.0, &b.0, a.0.len() - 1, warrants).ok()
        },
        |arm| arm.1,
    )
    .unwrap()
    .unwrap();
    assert_eq!(minimal.worlds[0].operational_rows.get(), 9);
    assert_eq!(visited, [12, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn dispatch_requires_one_changed_physical_input() {
    use portia_nursery::procedural_sql::{DbProjectionOp, DispatchFrontier};
    let a = DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::ShiftComplete,
        observed_miss: false,
    };
    for (frontier, observed_miss, valid) in [
        (DispatchFrontier::ShiftComplete, false, false),
        (DispatchFrontier::ShiftComplete, true, true),
        (DispatchFrontier::IngestLagging, false, true),
        (DispatchFrontier::IngestLagging, true, false),
    ] {
        let b = DbProjectionOp::Dispatch {
            frontier,
            observed_miss,
        };
        assert_eq!(a.differs_on_one_axis(b), valid);
        assert_eq!(b.differs_on_one_axis(a), valid);
    }
    assert!(!a.differs_on_one_axis(DbProjectionOp::Workspace { open_invoice: true, staging_failure: false }));
    let cap = DbProjectionOp::CohortRollup {
        window_scoped_cap: false,
    };
    assert!(cap.differs_on_one_axis(DbProjectionOp::CohortRollup {
        window_scoped_cap: true
    }));
    assert!(!cap.differs_on_one_axis(DbProjectionOp::Cohort {
        unfinished_jobs: true
    }));
}

#[test]
fn shrink_replay_requires_original_tape_and_keeps_the_identified_model_failure() {
    use super::super::harvester::evidence::{CaptureEntry, ObservationArm};
    use portia_sql_types::EpistemicRuleTag;
    use portia_nursery::procedural_sql::{DbProjectionOp, DispatchFrontier};
    use std::num::NonZeroU16;
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let build = |rows: u16, alternative| ObservationArm {
        access: None,
        result_selector: None,
        family: portia_nursery::procedural_sql::ObservationForkFamily::DispatchObservedMiss, warranted: true,
        trajectory_id: "trajectory".into(),
        seed: 7,
        world_id: 9,
        episode_index: 3,
        node_id: 2,
        entry: CaptureEntry::Warm,
        target_sql_step: 2,
        sql: LOOKUP.into(),
        next_sql_payload: None,
        router_row: 4,
        rule: EpistemicRuleTag::R4ResultReadonlyAnswer,
        model_mode: Some(Mode::Ask),
        observed_choice: super::super::harvester::evidence::ObservedRouterChoice::Mode(Mode::Ask),
        state: CausalWorldState::new(
            DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss: true,
            },
            NonZeroU16::new(rows).unwrap(),
            Default::default(),
        ),
        warrant: (Mode::Result, Some(ResultRowPresence::NonEmpty)),
        history_spans: replay_at_size(&tokenizer, alternative, false, LOOKUP, rows),
    };
    let source = build(12, false);
    assert!(shrink_replay::retained(&source, &build(12, false)));
    assert!(
        !shrink_replay::retained(&source, &build(12, true)),
        "unshrunk regeneration must match each original observation, not just the inter-arm prefix"
    );
    let mut reduced = build(8, false);
    assert!(shrink_replay::retained(&source, &reduced));
    assert!(shrink_replay::same_model_failure(&source, &reduced));
    use super::super::harvester::evidence::ObservedRouterChoice as Choice;
    let mut other = source.clone();
    other.observed_choice = Choice::from_ranking(&[42], &Default::default());
    other.model_mode = None;
    reduced.observed_choice = Choice::from_ranking(&[42, 11], &Default::default());
    assert!(shrink_replay::same_model_failure(&other, &reduced));
    for ranking in [vec![43], vec![]] {
        reduced.observed_choice = Choice::from_ranking(&ranking, &Default::default());
        assert!(!shrink_replay::same_model_failure(&other, &reduced));
    }
    reduced.observed_choice = Choice::Mode(Mode::Probe);
    reduced.model_mode = Some(Mode::Probe);
    assert!(!shrink_replay::same_model_failure(&source, &reduced));
    reduced.history_spans[0].text = "<|im_start|>user\nA rewritten request<|im_end|>\n".into();
    reduced.history_spans[0].token_ids = tokenizer.tokenize_str(&reduced.history_spans[0].text);
    assert!(!shrink_replay::retained(&source, &reduced));
}

#[test]
fn clarified_text_can_be_rewritten_only_under_the_original_driver_choice() {
    use portia_core::SessionInterruptReply;
    use portia_nursery::procedural_sql::{
        tree::calibration_observation_pair, InteractionChannel, StepDriverEffect,
    };
    let [absent, _] = calibration_observation_pair(
        InteractionChannel::HumanColleague,
        5851,
        0,
        std::num::NonZeroU16::new(150).unwrap(),
    )
    .unwrap();
    let mut displayed = absent.nodes[1].clone();
    let mut replay = displayed.clone();
    let idx = displayed
        .reference_steps
        .iter()
        .position(|step| step.mode == Mode::Ask)
        .unwrap();
    let answer = SessionInterruptReply::ClarifyAnswer(
        "Use the certified carrier feed for that shift.".into(),
    );
    displayed.reference_steps[idx].payload = "Should I use the certified carrier feed?".into();
    displayed.reference_steps[idx].driver_effect = StepDriverEffect::Execute {
        ask_reply: Some(answer),
    };
    assert!(replay.retain_displayed_surfaces(&displayed, &displayed.reference_steps));
    assert_eq!(displayed.reference_steps[idx], replay.reference_steps[idx]);
    displayed.reference_steps[idx].driver_effect = StepDriverEffect::Execute {
        ask_reply: Some(SessionInterruptReply::ApproveWrite),
    };
    assert!(!replay.retain_displayed_surfaces(&displayed, &displayed.reference_steps));
}

#[test]
fn four_way_remittance_isobar_forks_single_prefix_via_clone_kv_slot_into_six_verified_pairs() -> anyhow::Result<()> {
    use crate::nursery_cmd::oracle_capture::{
        harvester::{evidence::verify_pairs, OnPolicyOracleHarvester},
        procedural::harvest_single_procedural_node,
    };
    use portia_core::relay::RelayPhase;
    use portia_core::{GrammarCartridgeSpec, NormalizedWireChunk, PenOwner, QwenTurnWireStyle};
    use portia_nursery::procedural_sql::{
        tree::calibration_candidate_cardinality_quad, InteractionChannel, ObservationForkFamily,
    };
    use portia_runtime::{
        CaptureRequest, CapturedLayerState, ConsumeTokenOutcome, PrefillOutcome,
        RuntimeProvenance, SampledTokenOutcome, ThinkingSampling, WorkerTransport,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroU16;

    struct StatefulCounterCaptureWorker {
        tokenizer: TokenizerHarness,
        active_slot: String,
        slots: BTreeMap<String, Vec<u32>>,
        clone_from_iso_calls: usize,
        deterministic_plan: bool,
        plan_counter: usize,
        pending_plan: std::collections::VecDeque<(u32, String)>,
        newline_id: u32,
        think_close_id: u32,
        top_mode_id: u32,
    }

    impl StatefulCounterCaptureWorker {
        fn new(tokenizer: TokenizerHarness) -> Self {
            let nl = tokenizer.tokenize_str("\n");
            assert_eq!(nl.len(), 1);
            let think_close_id = tokenizer.tokenize_str("</think>")[0];
            let top_mode_id = tokenizer.tokenize_str(" Hold")[0];
            Self {
                tokenizer,
                active_slot: "default".to_owned(),
                slots: BTreeMap::from([("default".to_owned(), Vec::new())]),
                clone_from_iso_calls: 0,
                deterministic_plan: false,
                plan_counter: 0,
                pending_plan: std::collections::VecDeque::new(),
                newline_id: nl[0],
                think_close_id,
                top_mode_id,
            }
        }

        fn layer_map(&self) -> portia_core::LayerMap<CapturedLayerState> {
            let len = self.slots.get(&self.active_slot).map_or(0, Vec::len) as f64;
            let mut m = portia_core::LayerMap::new();
            m.insert(
                portia_core::LayerIndex::new(2),
                CapturedLayerState {
                    pre_mlp: vec![len, 1.0, 0.5, -0.5],
                    residual: Some(vec![1.0, len, -0.25, 0.25]),
                },
            );
            m
        }
    }

    impl WorkerTransport for StatefulCounterCaptureWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::UnpatchedBaseTrunk
        }
        fn provenance(&self) -> RuntimeProvenance {
            let mut p = RuntimeProvenance::default();
            p.qwen_thinking_tokens = Some(portia_core::bpe::QwenThinkingTokens {
                think_close: self.think_close_id,
                im_end: 2,
                endoftext: 3,
                im_start: 1,
            });
            p
        }
        fn active_kv_slot_id(&self) -> &str {
            &self.active_slot
        }
        fn select_kv_slot(&mut self, kv_slot: &str) {
            self.active_slot = kv_slot.to_owned();
            self.slots.entry(self.active_slot.clone()).or_default();
        }
        fn clone_kv_slot(&mut self, src: &str, dst: &str) -> portia_runtime::Result<bool> {
            let Some(tokens) = self.slots.get(src).cloned() else {
                return Ok(false);
            };
            if src.starts_with("cal_iso_") && dst == "default" {
                self.clone_from_iso_calls += 1;
            }
            self.slots.insert(dst.to_owned(), tokens);
            Ok(true)
        }
        fn drop_kv_slot(&mut self, kv_slot: &str) -> portia_runtime::Result<bool> {
            Ok(self.slots.remove(kv_slot).is_some())
        }
        fn reset_session(&mut self) -> portia_runtime::Result<()> {
            self.slots.insert(self.active_slot.clone(), Vec::new());
            self.pending_plan.clear();
            Ok(())
        }
        fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
            self.pending_plan.clear();
            Ok(())
        }
        fn prefill(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            chunk: NormalizedWireChunk,
            disp: KvPrefillDisposition,
            capture: &CaptureRequest,
        ) -> portia_runtime::Result<PrefillOutcome> {
            if disp.should_reset_kv() {
                self.slots.insert(self.active_slot.clone(), Vec::new());
            }
            let ids = self.tokenizer.tokenize_str(chunk.as_str());
            self.slots
                .entry(self.active_slot.clone())
                .or_default()
                .extend_from_slice(&ids);
            let captured_layers = if capture.layers.is_empty() {
                Default::default()
            } else {
                self.layer_map()
            };
            Ok(PrefillOutcome {
                token_ids: ids,
                top_token_ids: vec![self.top_mode_id],
                captured_layers,
                captured_sites: Default::default(),
            })
        }
        fn prefill_token_batches_with_capture(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            batches: &[Vec<u32>],
            disp: KvPrefillDisposition,
            capture: &CaptureRequest,
        ) -> portia_runtime::Result<PrefillOutcome> {
            if disp.should_reset_kv() {
                self.slots.insert(self.active_slot.clone(), Vec::new());
            }
            for b in batches {
                self.slots
                    .entry(self.active_slot.clone())
                    .or_default()
                    .extend_from_slice(b);
            }
            let token_ids: Vec<u32> = batches
                .split_last()
                .map_or_else(Vec::new, |(last, _)| last.clone());
            let captured_layers = if capture.layers.is_empty() {
                Default::default()
            } else {
                self.layer_map()
            };
            Ok(PrefillOutcome {
                token_ids: token_ids.clone(),
                top_token_ids: vec![self.top_mode_id],
                captured_layers,
                captured_sites: Default::default(),
            })
        }
        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            phase: RelayPhase,
            _allowed: Option<Vec<u32>>,
            _grammar: Option<GrammarCartridgeSpec>,
            _sampling: Option<ThinkingSampling>,
        ) -> portia_runtime::Result<SampledTokenOutcome> {
            match phase {
                RelayPhase::ThinkingBody => Ok(SampledTokenOutcome {
                    token_id: self.think_close_id,
                    token_piece: "</think>".to_owned(),
                    token_ids: vec![self.think_close_id],
                    top_token_ids: vec![self.think_close_id],
                }),
                RelayPhase::ModeLabel => {
                    let text = " Hold";
                    let ids = self.tokenizer.tokenize_str(text);
                    Ok(SampledTokenOutcome {
                        token_id: ids[0],
                        token_piece: String::from_utf8(
                            self.tokenizer.tok_env().tok_trie().decode(&[ids[0]]),
                        )
                        .unwrap(),
                        token_ids: vec![ids[0]],
                        top_token_ids: vec![ids[0]],
                    })
                }
                RelayPhase::PlanBody => {
                    if self.pending_plan.is_empty() {
                        let line = if self.deterministic_plan {
                            "Inspect remittance candidates.".to_owned()
                        } else {
                            self.plan_counter += 1;
                            // Stateful counter proves pre-fork PlanBody was NOT re-decoded on sibling arms!
                            format!("Plan #{}.", self.plan_counter)
                        };
                        for id in self.tokenizer.tokenize_str(&line) {
                            let piece = String::from_utf8(
                                self.tokenizer.tok_env().tok_trie().decode(&[id]),
                            )
                            .unwrap();
                            self.pending_plan.push_back((id, piece));
                        }
                        self.pending_plan.push_back((self.newline_id, "\n".to_owned()));
                    }
                    let (tid, piece) = self.pending_plan.pop_front().unwrap();
                    Ok(SampledTokenOutcome {
                        token_id: tid,
                        token_piece: piece,
                        token_ids: vec![tid],
                        top_token_ids: vec![tid],
                    })
                }
                RelayPhase::PayloadBody
                | RelayPhase::TurnOpenPrefill
                | RelayPhase::PostThinkingPrefill
                | RelayPhase::PostModePrefill
                | RelayPhase::PostPlanPrefill
                | RelayPhase::TurnComplete => unreachable!("unexpected sample phase {phase:?}"),
            }
        }
        fn consume_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            token_id: u32,
            capture: &CaptureRequest,
        ) -> portia_runtime::Result<ConsumeTokenOutcome> {
            self.slots
                .entry(self.active_slot.clone())
                .or_default()
                .push(token_id);
            let captured_layers = if capture.layers.is_empty() {
                Default::default()
            } else {
                self.layer_map()
            };
            Ok(ConsumeTokenOutcome {
                token_ids: vec![token_id],
                top_token_ids: vec![self.top_mode_id],
                captured_layers,
                captured_sites: Default::default(),
            })
        }
    }

    let tokenizer = crate::nursery_cmd::oracle_capture::checkpoint::synthetic_router_tokenizer(&[b"</think>".to_vec()])?;
    let quad = calibration_candidate_cardinality_quad(
        InteractionChannel::SubagentIpc,
        71,
        0,
        NonZeroU16::new(6).unwrap(),
    )?;
    let mut worker = StatefulCounterCaptureWorker::new(tokenizer.clone());
    let mut harvester =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 4, 32)?
            .with_wire_style(QwenTurnWireStyle::PostThinkDirect)
            .with_max_thinking_tokens(Some(0));
    harvester.reset_world_prefix_cache()?;
    for tree in &quad {
        harvester.begin_isobar_sibling_tree();
        let cold_fork = tree
            .nodes
            .iter()
            .find(|n| {
                n.parent_node_id().is_none()
                    && n.scenario
                        .observation_fork
                        .is_some_and(|f| f.family == ObservationForkFamily::CandidateCardinality)
            })
            .unwrap();
        harvest_single_procedural_node(&mut harvester, tree, cold_fork.node_id())?;
    }
    let verified = verify_pairs(&harvester.evidence.candidates, &tokenizer)?;
    harvester.reset_world_prefix_cache()?;
    assert!(
        verified.rejected.is_empty(),
        "expected 0 PriorSpanDiffers or SameWarrant rejections, got {}",
        serde_json::to_string(&verified.rejected).unwrap_or_default()
    );
    assert_eq!(
        verified.records.len(),
        6,
        "4-way Hamming-1 ToolObs fork must certify all C(4,2) = 6 pairs"
    );
    assert!(
        worker.clone_from_iso_calls >= 4,
        "expected clone_kv_slot reuse from pinned cal_iso_* slot across all 4 arms, got {}",
        worker.clone_from_iso_calls
    );

    // Regression: shrinking an entity-bearing CandidateCardinality fork from RealisticCorporate
    // down to AnodyneFixture must retain the rebound SQL, warranted follow-up SQL, and prompt.
    worker.deterministic_plan = true;
    let [none_tree, one_tree, ..] = &quad;
    assert_eq!(
        none_tree.world.causal_state().entity_names,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate
    );
    let mut pair_harvester =
        OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 2, 4, 32)?
            .with_wire_style(QwenTurnWireStyle::PostThinkDirect)
            .with_max_thinking_tokens(Some(0));
    pair_harvester.reset_world_prefix_cache()?;
    for tree in [none_tree, one_tree] {
        pair_harvester.begin_isobar_sibling_tree();
        let cold_fork = tree
            .nodes
            .iter()
            .find(|n| {
                n.parent_node_id().is_none()
                    && n.scenario
                        .observation_fork
                        .is_some_and(|f| f.family == ObservationForkFamily::CandidateCardinality)
            })
            .unwrap();
        harvest_single_procedural_node(&mut pair_harvester, tree, cold_fork.node_id())?;
    }
    let pair_verified = verify_pairs(&pair_harvester.evidence.candidates, &tokenizer)?;
    pair_harvester.reset_world_prefix_cache()?;
    assert_eq!(pair_verified.records.len(), 1);
    let record = &pair_verified.records[0];
    let source = [&record.original_arms[0], &record.original_arms[1]];
    let read_idx = source
        .iter()
        .position(|a| a.next_sql_payload.is_some())
        .expect("SingleCleared arm must carry warranted next_sql_payload");
    let trees = source.map(|arm| {
        quad.iter()
            .find(|t| t.episode_index == arm.episode_index)
            .expect("source tree for arm")
    });
    let original_sizes = [
        physical_size::SqliteSize::of(&trees[0].world)?,
        physical_size::SqliteSize::of(&trees[1].world)?,
    ];
    let original_states = source.map(|a| a.state);
    let mut replay_driver = shrink_replay::ReplayWorker {
        worker: &mut worker,
        tokenizer: &tokenizer,
        channel: InteractionChannel::SubagentIpc,
        wire_style: QwenTurnWireStyle::PostThinkDirect,
        aux_layer: None,
        resolved_layer: 2,
        expected_hidden_dim: 4,
        max_plan_tokens: 32,
        max_thinking_tokens: Some(0),
    };
    let anodyne_only = source[read_idx]
        .state
        .with_entity_names(portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture);
    assert!(
        replay_driver
            .replay(
                trees[read_idx],
                source[read_idx],
                anodyne_only,
                original_sizes[read_idx],
            )?
            .is_some(),
        "single-axis RealisticCorporate -> AnodyneFixture replay must be retained"
    );
    let shrunk = shrink_isobar_pair(
        original_states,
        |states| -> anyhow::Result<_> {
            let Some(left) = replay_driver.replay(trees[0], source[0], states[0], original_sizes[0])? else {
                return Ok(None);
            };
            let Some(right) = replay_driver.replay(trees[1], source[1], states[1], original_sizes[1])? else {
                return Ok(None);
            };
            Ok(Some([left, right]))
        },
        |[a, b]| {
            if ![a, b].iter().all(|arm| {
                verify_next_sql_payload(&tokenizer, arm.warrant.0, arm.next_sql_payload.as_ref())
            }) {
                return None;
            }
            verify_observation_fork_with_rules(
                &tokenizer,
                &a.history_spans,
                &b.history_spans,
                a.history_spans.len().checked_sub(1)?,
                [a.warrant, b.warrant],
                Some([a.rule, b.rule]),
            )
            .ok()
        },
        |arm| arm.original_failure_reproduced,
    )?
    .expect("entity-bearing fork must shrink while reproducing the model failure");
    assert_eq!(
        shrunk.worlds[0].entity_names,
        portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture
    );
    assert_eq!(
        shrunk.worlds[1].entity_names,
        portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture
    );
    assert_ne!(shrunk.recordings[read_idx].sql, source[read_idx].sql);
    assert_ne!(
        shrunk.recordings[read_idx]
            .next_sql_payload
            .as_ref()
            .map(|p| &p.sql),
        source[read_idx].next_sql_payload.as_ref().map(|p| &p.sql)
    );
    assert_ne!(
        shrunk.recordings[read_idx].history_spans[1].text,
        source[read_idx].history_spans[1].text
    );
    Ok(())
}
