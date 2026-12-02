use super::*;
use lark_bpe_proptest::TokenizerHarness;
use portia_core::relay::{BankResolutionPolicy, QwenTurnWireStyle, TypedTurnAction};
use portia_core::{CartridgeBank, KvPrefillDisposition};
use portia_runtime::{emit_replay_spans_for_episode_with_style, SessionEvent};
use portia_sql::{session::LiveSqlSessionDriver, SqlxMultiDbBackend};

const LOOKUP: &str = "SELECT qty FROM inventory WHERE id = 6;";

fn replay(
    tokenizer: &TokenizerHarness,
    swap: bool,
    disclose: bool,
    sql: &str,
) -> Vec<EpisodeWireSpan> {
    replay_at_size(tokenizer, swap, disclose, sql, 12, QwenTurnWireStyle::PreThinkWithPlan)
}

fn replay_at_size(
    tokenizer: &TokenizerHarness,
    swap: bool,
    disclose: bool,
    sql: &str,
    rows: u16,
    style: QwenTurnWireStyle,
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
            plan: String::from("Check the current state."),
            payload: payload.into(),
            action: TypedTurnAction::parse_for_mode(mode, payload).unwrap(),
            observation,
            ask_widget: None,
        }
    })
    .collect();
    let mut spans = emit_replay_spans_for_episode_with_style(
        0,
        "How many are left on line six?",
        KvPrefillDisposition::ResetSessionKv,
        &events,
        &BankResolutionPolicy::AllRequestedMounted,
        style,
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
    bank_leak[1].resolved_bank = CartridgeBank::Base;
    assert!(matches!(verify(&bank_leak), Err(super::ForkRejection::PriorSpanDiffers { span: 1 })));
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
    assert_ne!(digest(&bank_leak[1]), digest(&right[1]));
    let mut late = left.clone();
    late.extend_from_slice(&right[target..]);
    assert!(verify(&late).is_err());
    let mut partial = [left.clone(), right.clone()];
    for history in &mut partial {
        // Remove SHOW TABLES and its response from BOTH tapes.
        history.drain(1..6);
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
fn observation_fork_rejects_an_identical_prior_thought_with_a_different_close_owner() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b"</think>".to_vec()], b"<eos>").unwrap();
    let replay = |swap| replay_at_size(&tokenizer, swap, false, LOOKUP, 12, QwenTurnWireStyle::PostThinkDirect);
    let left = replay(false);
    let mut right = replay(true);
    let target = left.len() - 1;
    let warrants = [(Mode::Ask, None), (Mode::Write, None)];
    assert!(verify_observation_fork(&tokenizer, &left, &right, target, warrants).is_ok());
    let thought = right.iter().position(|s| s.requested_bank == CartridgeBank::ThinkingStance).unwrap();
    right[thought].thinking_budget_forced = true;
    assert!(matches!(verify_observation_fork(&tokenizer, &left, &right, target, warrants),
        Err(ForkRejection::PriorSpanDiffers { span }) if span == thought));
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
    let arms = [false, true].map(|observed_miss| CausalWorldState {
        disturbances: Default::default(),
        projection: DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::ShiftComplete,
            observed_miss,
        },
        operational_rows: NonZeroU16::new(12).unwrap(),
    });
    let mut visited = Vec::new();
    let minimal = shrink_isobar_pair(
        arms,
        |candidates| -> anyhow::Result<_> {
            let count = candidates[0].operational_rows.get();
            assert_eq!(count, candidates[1].operational_rows.get());
            visited.push(count);
            Ok(Some([false, true].map(|swap| {
                let trace = replay_at_size(&tokenizer, swap, swap && count == 6, LOOKUP, count, QwenTurnWireStyle::PreThinkWithPlan);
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
        state: CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss: true,
            },
            operational_rows: NonZeroU16::new(rows).unwrap(),
        },
        warrant: (Mode::Result, Some(ResultRowPresence::NonEmpty)),
        history_spans: replay_at_size(&tokenizer, alternative, false, LOOKUP, rows, QwenTurnWireStyle::PreThinkWithPlan),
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
    assert!(shrink_replay::retain_displayed_surfaces(
        &displayed,
        &mut replay, &displayed.reference_steps
    ));
    assert_eq!(displayed.reference_steps[idx], replay.reference_steps[idx]);
    displayed.reference_steps[idx].driver_effect = StepDriverEffect::Execute {
        ask_reply: Some(SessionInterruptReply::ApproveWrite),
    };
    assert!(!shrink_replay::retain_displayed_surfaces(
        &displayed,
        &mut replay, &displayed.reference_steps
    ));
}
