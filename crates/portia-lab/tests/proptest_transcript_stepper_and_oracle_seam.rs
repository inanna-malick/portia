//! 256-case property test suite verifying [`portia_lab::nursery_cmd::NurseryTranscriptStepper`],
//! [`portia_lab::nursery_cmd::WorkerTurnDecisionSource`] incremental delta framing,
//! [`portia_runtime::validate_alternating_chatml_roles`], and fail-closed observation wire
//! serialization (`0` mid-UTF-8 panics, `0` `<tool_response>` 36-byte truncations, `0` forged `"OK"`).

use portia_core::{Mode, StewardAuthState};
use portia_lab::nursery_cmd::{
    format_completed_assistant_turn_chunk, format_observation_wire_or_ok, NurseryTranscriptStepper,
    FALLBACK_ERROR_OBSERVATION_WIRE, TURN_OPEN_SUFFIX,
};
use portia_runtime::validate_alternating_chatml_roles;
use portia_sql::session::{DriverObservation, ObservationOperation, ReadPurpose};
use proptest::prelude::*;
use std::collections::BTreeMap;

fn arb_safe_multilingual_text() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop_oneof![
            Just("alpha".to_string()),
            Just("日本語レコード確認".to_string()),
            Just("проверка_баланса_узла".to_string()),
            Just("تحديث_السجل_المالي".to_string()),
            Just("🦀🌊⚡🔍".to_string()),
            Just("éàüö_ß_ñ".to_string()),
            "[A-Za-z0-9_ ,.:;=+-]{1,24}".prop_map(|s| s),
        ],
        1..6,
    )
    .prop_map(|parts| parts.join(" "))
}

fn arb_non_terminal_mode() -> impl Strategy<Value = Mode> {
    prop_oneof![
        Just(Mode::Probe),
        Just(Mode::Read),
        Just(Mode::Write),
        Just(Mode::Ask),
    ]
}

fn build_observation_for_mode(
    turn_idx: usize,
    mode: Mode,
    cell_text: &str,
    ok: bool,
) -> DriverObservation {
    let event_id = format!("ev_{turn_idx}");
    let versions = BTreeMap::new();
    if !ok {
        return DriverObservation::domain_err(
            event_id,
            mode,
            turn_idx as u64,
            versions,
            format!("domain error: {cell_text}"),
            None,
            StewardAuthState::NotRequired,
        );
    }
    match mode {
        Mode::Probe => DriverObservation::ok_probe(
            event_id,
            turn_idx as u64,
            versions,
            vec!["column_name".to_string(), "note".to_string()],
            vec![vec![
                serde_json::json!("balance_credits"),
                serde_json::json!(cell_text),
            ]],
            StewardAuthState::NotRequired,
        ),
        Mode::Read => DriverObservation::ok_read(
            event_id,
            turn_idx as u64,
            versions,
            vec!["record_id".to_string(), "label".to_string()],
            vec![vec![serde_json::json!(101), serde_json::json!(cell_text)]],
            Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)),
            StewardAuthState::NotRequired,
        ),
        Mode::Write => DriverObservation::ok_write(
            event_id,
            (turn_idx + 1) as u64,
            versions,
            1,
            None,
            StewardAuthState::NotRequired,
        ),
        Mode::Ask => DriverObservation::ok_ask(
            event_id,
            turn_idx as u64,
            versions,
            Vec::new(),
            Vec::new(),
            0,
            Some(format!("CLARIFIED: {cell_text}")),
            None,
            StewardAuthState::NotRequired,
        ),
        Mode::Result | Mode::Abstain => DriverObservation::ok_terminal(
            event_id,
            mode,
            turn_idx as u64,
            versions,
            Some(cell_text.to_string()),
            StewardAuthState::NotRequired,
        ),
    }
}

#[test]
fn fallback_error_observation_wire_fails_closed_and_preserves_alternating_chatml() {
    assert!(FALLBACK_ERROR_OBSERVATION_WIRE.contains("\"status\":\"ERROR\""));
    assert!(!FALLBACK_ERROR_OBSERVATION_WIRE.contains("\"status\":\"OK\""));
    let mut stepper =
        NurseryTranscriptStepper::new("<|im_start|>user\nInspect ledger.<|im_end|>\n".to_string());
    stepper.append_assistant_turn(Mode::Read, "Read row.", "SELECT 1;");
    stepper.transcript.push_str(FALLBACK_ERROR_OBSERVATION_WIRE);
    validate_alternating_chatml_roles(&stepper.transcript)
        .expect("fallback error wire must form valid user ChatML block after assistant turn");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_transcript_stepper_preserves_alternating_chatml_roles_and_exact_utf8_deltas(
        opening_body in arb_safe_multilingual_text(),
        steps in prop::collection::vec(
            (
                arb_non_terminal_mode(),
                arb_safe_multilingual_text(),
                arb_safe_multilingual_text(),
                arb_safe_multilingual_text(),
                any::<bool>(),
            ),
            1..6,
        ),
        terminal_abstain in any::<bool>(),
        terminal_plan in arb_safe_multilingual_text(),
        terminal_payload in arb_safe_multilingual_text(),
    ) {
        let initial_user_wire = format!("<|im_start|>user\n{opening_body}<|im_end|>\n");
        validate_alternating_chatml_roles(&initial_user_wire)
            .expect("initial user block must validate");

        let mut stepper = NurseryTranscriptStepper::new(initial_user_wire.clone());
        let mut simulated_prefilled_bytes = 0usize;
        let mut reconstructed_worker_kv = String::new();

        for (turn_idx, (mode, plan, payload, obs_cell, ok)) in steps.iter().enumerate() {
            let (prompt_prefix, decided_mode, decided_plan, decided_payload) = stepper
                .step_decision(turn_idx, &mut |_idx: usize, prefix: &str, _legal: &[Mode]| {
                    let without_open = prefix
                        .strip_suffix(TURN_OPEN_SUFFIX)
                        .expect("step_decision prompt_prefix must end with TURN_OPEN_SUFFIX");
                    validate_alternating_chatml_roles(without_open)
                        .expect("prefix before TURN_OPEN_SUFFIX must have alternating ChatML roles");
                    let delta = without_open
                        .get(simulated_prefilled_bytes..)
                        .expect("incremental worker delta must align on a valid UTF-8 boundary");
                    if turn_idx > 0 {
                        assert!(
                            delta.starts_with("<|im_start|>user\n<tool_response>\n"),
                            "turn {turn_idx} delta truncated <tool_response> header: {delta:?}"
                        );
                    }
                    reconstructed_worker_kv.push_str(delta);
                    reconstructed_worker_kv.push_str(TURN_OPEN_SUFFIX);
                    let assistant_chunk =
                        format_completed_assistant_turn_chunk(*mode, plan, payload);
                    reconstructed_worker_kv.push_str(&assistant_chunk);
                    simulated_prefilled_bytes =
                        without_open.len() + TURN_OPEN_SUFFIX.len() + assistant_chunk.len();
                    (*mode, plan.clone(), payload.clone())
                })
                .expect("step_decision must succeed");

            prop_assert!(prompt_prefix.ends_with(TURN_OPEN_SUFFIX));
            let obs = build_observation_for_mode(turn_idx, decided_mode, obs_cell, *ok);
            let expected_obs_wire = format_observation_wire_or_ok(&obs);
            stepper.append_assistant_and_observation(
                decided_mode,
                &decided_plan,
                &decided_payload,
                &obs,
            );

            prop_assert_eq!(
                stepper.transcript.len(),
                simulated_prefilled_bytes + expected_obs_wire.len()
            );
            validate_alternating_chatml_roles(&stepper.transcript)
                .expect("transcript after assistant + observation must have alternating ChatML roles");
        }

        let term_mode = if terminal_abstain { Mode::Abstain } else { Mode::Result };
        let term_turn = steps.len();
        let (_prefix, mode, plan, payload) = stepper
            .step_decision(term_turn, &mut |_idx: usize, prefix: &str, _legal: &[Mode]| {
                let without_open = prefix.strip_suffix(TURN_OPEN_SUFFIX).unwrap();
                validate_alternating_chatml_roles(without_open).unwrap();
                let delta = without_open
                    .get(simulated_prefilled_bytes..)
                    .expect("terminal turn delta must slice cleanly on UTF-8 boundary");
                reconstructed_worker_kv.push_str(delta);
                reconstructed_worker_kv.push_str(TURN_OPEN_SUFFIX);
                reconstructed_worker_kv.push_str(&format_completed_assistant_turn_chunk(
                    term_mode,
                    &terminal_plan,
                    &terminal_payload,
                ));
                (term_mode, terminal_plan.clone(), terminal_payload.clone())
            })
            .unwrap();
        stepper.append_assistant_turn(mode, &plan, &payload);

        prop_assert_eq!(&stepper.transcript, &reconstructed_worker_kv);
        prop_assert_eq!(stepper.completed_turns, steps.len() + 1);
    }
}
