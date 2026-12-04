//! 256-case property test suite verifying [`portia_worlds_extra::rust_ast::offline_sweep::NurseryTranscriptStepper`],
//! incremental delta framing, [`portia_runtime::validate_alternating_chatml_roles`], and fail-closed
//! observation wire serialization (`0` mid-UTF-8 panics, `0` `<tool_response>` truncations, `0` forged `"OK"`).

use portia_core::Mode;
use portia_runtime::{
    validate_alternating_chatml_roles, BoxedEnvError, EpisodeObservation, ObservationWireChunk,
};
use portia_worlds_extra::rust_ast::offline_sweep::{
    format_observation_wire_or_ok, NurseryTranscriptStepper, FALLBACK_ERROR_OBSERVATION_WIRE,
};
use proptest::prelude::*;

const ACTIVE_OPEN: &str = "<|im_start|>assistant\n<think>\n";
const EXPECTED_FALLBACK: &str =
    "<|im_start|>user\n<tool_response>\n{\"status\":\"ERROR\",\"error\":\"failed to serialize DriverObservation\"}\n</tool_response><|im_end|>\n";

fn model_worker_turn(
    resident: &mut String,
    pending_user_wire: &str,
    active_prefix: &str,
    mode: Mode,
    plan: &str,
    payload: &str,
) {
    let pre_turn = active_prefix
        .strip_suffix(ACTIVE_OPEN)
        .expect("decision must open an active thought");
    validate_alternating_chatml_roles(pre_turn).expect("history before thinking must alternate");
    let (ancestry, delta) = pre_turn
        .split_at_checked(resident.len())
        .expect("worker cursor must align to a UTF-8 boundary");
    assert_eq!(ancestry, resident.as_str());
    assert_eq!(
        delta, pending_user_wire,
        "only the pending user envelope is new"
    );
    resident.push_str(delta);

    // The worker drops the active thinking prefix and keeps only Decide + Act
    // on commit. Model the wire independently of the stepper's formatter.
    let (label, route) = match mode {
        Mode::Probe => ("Probe", "sql"),
        Mode::Read => ("Read", "sql"),
        Mode::Write => ("Write", "sql"),
        Mode::Ask => ("Ask", "to_user"),
        Mode::Abstain => ("Hold", "to_user"),
        Mode::Result => ("Result", "result"),
    };
    // Generated plans are already single-line. Preserve their recorded
    // spaces, inserting the prefix space only when it is absent.
    let (spacing, plan) = match plan {
        "" | " " => ("", ""),
        _ if plan.starts_with(' ') => ("", plan),
        _ => (" ", plan),
    };
    use std::fmt::Write as _;
    writeln!(
        resident,
        "<|im_start|>assistant\n[MODE: {label}]\nPlan:{spacing}{plan}\n<{route}>\n{payload}\n</{route}><|im_end|>"
    )
    .unwrap();
}

#[derive(Clone, Debug)]
struct TestEpisodeObs {
    event_id: String,
    mode: Mode,
    cell_text: String,
    ok: bool,
    force_wire_err: bool,
}

impl EpisodeObservation for TestEpisodeObs {
    fn event_id(&self) -> &str {
        &self.event_id
    }
    fn mode(&self) -> Mode {
        self.mode
    }
    fn is_ok(&self) -> bool {
        self.ok && !self.force_wire_err
    }
    fn error_message(&self) -> Option<&str> {
        (!self.ok).then_some(self.cell_text.as_str())
    }
    fn rows_affected(&self) -> usize {
        usize::from(self.mode == Mode::Write && self.is_ok())
    }
    fn has_ask_reply(&self) -> bool {
        self.mode == Mode::Ask && self.is_ok()
    }
    fn is_chat_continuation(&self) -> bool {
        false
    }
    fn format_wire_chunk(&self) -> Result<ObservationWireChunk, BoxedEnvError> {
        if self.force_wire_err {
            return Err("simulated serialization failure".into());
        }
        let body = if !self.ok {
            serde_json::json!({
                "status": "ERROR",
                "event_id": self.event_id,
                "mode": self.mode.as_str(),
                "error": format!("domain error: {}", self.cell_text),
            })
        } else {
            serde_json::json!({
                "status": "OK",
                "event_id": self.event_id,
                "mode": self.mode.as_str(),
                "note": self.cell_text,
            })
        };
        Ok(ObservationWireChunk::from_tool_response_json(
            self.mode,
            &body.to_string(),
        ))
    }
}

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

#[test]
fn fallback_error_observation_wire_fails_closed_and_preserves_alternating_chatml() {
    assert_eq!(FALLBACK_ERROR_OBSERVATION_WIRE, EXPECTED_FALLBACK);
    assert!(FALLBACK_ERROR_OBSERVATION_WIRE.contains("\"status\":\"ERROR\""));
    assert!(!FALLBACK_ERROR_OBSERVATION_WIRE.contains("\"status\":\"OK\""));
    let broken = TestEpisodeObs {
        event_id: "ev_err".to_string(),
        mode: Mode::Read,
        cell_text: String::new(),
        ok: false,
        force_wire_err: true,
    };
    assert_eq!(
        format_observation_wire_or_ok(&broken),
        FALLBACK_ERROR_OBSERVATION_WIRE
    );
    let mut stepper =
        NurseryTranscriptStepper::new("<|im_start|>user\nInspect module.<|im_end|>\n".to_string());
    stepper.append_assistant_and_observation(Mode::Read, "Read fn.", "fn foo", &broken);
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

        let mut pending_user_wire = initial_user_wire.clone();
        let mut stepper = NurseryTranscriptStepper::new(initial_user_wire);
        let mut reconstructed_worker_kv = String::new();

        for (turn_idx, (mode, plan, payload, obs_cell, ok, force_wire_err)) in steps.iter().enumerate() {
            let (prompt_prefix, decided_mode, decided_plan, decided_payload) = stepper
                .step_decision(turn_idx, &mut |_idx: usize, prefix: &str, _legal: &[Mode]| {
                    model_worker_turn(&mut reconstructed_worker_kv, &pending_user_wire,
                        prefix, *mode, plan, payload);
                    (*mode, plan.clone(), payload.clone())
                })
                .expect("step_decision must succeed");

            prop_assert!(prompt_prefix.ends_with(ACTIVE_OPEN));
            let obs = TestEpisodeObs {
                event_id: format!("ev_{turn_idx}"),
                mode: decided_mode,
                cell_text: obs_cell.clone(),
                ok: *ok,
                force_wire_err: *force_wire_err,
            };
            pending_user_wire = match obs.format_wire_chunk() {
                Ok(wire) => wire.as_ref().to_owned(),
                Err(_) => EXPECTED_FALLBACK.to_owned(),
            };
            stepper.append_assistant_and_observation(
                decided_mode,
                &decided_plan,
                &decided_payload,
                &obs,
            );

            prop_assert_eq!(&stepper.transcript,
                &format!("{reconstructed_worker_kv}{pending_user_wire}"));
            validate_alternating_chatml_roles(&stepper.transcript)
                .expect("transcript after assistant + observation must have alternating ChatML roles");
        }

        let term_mode = if terminal_abstain { Mode::Abstain } else { Mode::Result };
        let term_turn = steps.len();
        let (_prefix, mode, plan, payload) = stepper
            .step_decision(term_turn, &mut |_idx: usize, prefix: &str, _legal: &[Mode]| {
                model_worker_turn(&mut reconstructed_worker_kv, &pending_user_wire,
                    prefix, term_mode, &terminal_plan, &terminal_payload);
                (term_mode, terminal_plan.clone(), terminal_payload.clone())
            })
            .unwrap();
        stepper.append_assistant_turn(mode, &plan, &payload);

        prop_assert_eq!(&stepper.transcript, &reconstructed_worker_kv);
        prop_assert_eq!(stepper.completed_turns, steps.len() + 1);
    }
}
