//! `DriverObservation` serde/wire invariants and `portia_runtime::EpisodeMachine` end-to-end
//! out-of-context `[MODE: Write]` confirmation (`Revise -> Approve`, FK rollback in
//! `resume_ask_reply`, post-write verification read).

use super::*;
use portia_core::coords::LayerMap;
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_NEWLINE};
use portia_core::proptest_support::qwen_token_fixtures::qwen35_mode_token_id;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, Mode,
    PenOwner, WriteConfirmState,
};
use portia_runtime::{
    emit_replay_spans_for_episode, AskWidgetKind, CaptureRequest, ConsumeTokenOutcome,
    EpisodeConfig, EpisodeMachine, EpisodeObservation, EpisodeYield, PrefillOutcome,
    RuntimeProvenance, SampledTokenOutcome, SessionOutcomeStatus, WorkerTransport,
};
use std::collections::{BTreeMap, VecDeque};

struct ScriptedSqlWorker {
    samples: VecDeque<(u32, String)>,
    slots: BTreeMap<String, Vec<u32>>,
}

impl ScriptedSqlWorker {
    fn new() -> Self {
        Self {
            samples: VecDeque::new(),
            slots: BTreeMap::from([("default".into(), Vec::new())]),
        }
    }

    fn push_turn(&mut self, mode: Mode, plan: &str, payload: &str) {
        self.samples.push_back((portia_core::bpe::QwenThinkingTokens::QWEN35.think_close, "</think>".into()));
        self.samples.push_back((qwen35_mode_token_id(mode), format!(" {}", mode.as_str())));
        self.samples.push_back((TOKEN_CLOSE_BRACKET, "]".to_string()));
        self.samples.push_back((3001, format!(" {}", plan.trim())));
        self.samples.push_back((TOKEN_NEWLINE, "\n".to_string()));
        self.samples.push_back((4001, payload.trim().to_string()));
        self.samples.push_back((TOKEN_NEWLINE, "\n".to_string()));
        self.samples
            .push_back((5001, mode.route_tag().close_tag().to_string()));
    }
}

impl WorkerTransport for ScriptedSqlWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::UnpatchedBaseTrunk
    }
    fn manifest_mode_grammar(&self, _mode: Mode) -> Option<GrammarCartridgeSpec> {
        None
    }
    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance::default()
    }
    fn clone_kv_slot(&mut self, src: &str, dst: &str) -> portia_runtime::Result<bool> {
        let Some(prefix) = self.slots.get(src).cloned() else { return Ok(false) };
        self.slots.insert(dst.to_owned(), prefix);
        Ok(true)
    }
    fn drop_kv_slot(&mut self, slot: &str) -> portia_runtime::Result<bool> {
        Ok(self.slots.remove(slot).is_some())
    }
    fn prefill_token_batches(&mut self, _: CartridgeBank, _: PenOwner, batches: &[Vec<u32>], _: KvPrefillDisposition) -> portia_runtime::Result<()> {
        self.slots.get_mut("default").unwrap().extend(batches.iter().flatten().copied());
        Ok(())
    }
    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        self.slots.get_mut("default").unwrap().clear();
        Ok(())
    }
    fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<PrefillOutcome> {
        let tids: Vec<u32> = chunk.as_str().bytes().take(8).map(u32::from).collect();
        let tids = if tids.is_empty() { vec![1] } else { tids };
        self.slots.get_mut("default").unwrap().extend_from_slice(&tids);
        Ok(PrefillOutcome {
            token_ids: tids,
            captured_layers: LayerMap::new(),
            top_token_ids: vec![1],
            ..PrefillOutcome::default()
        })
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
        let Some((token_id, token_piece)) = self.samples.pop_front() else {
            return Err(portia_runtime::WorkerFatalError::ProtocolMismatch(format!(
                "ScriptedSqlWorker exhausted in phase {phase:?}"
            ))
            .into());
        };
        Ok(SampledTokenOutcome {
            token_id,
            token_piece,
            token_ids: vec![token_id],
            top_token_ids: vec![token_id],
        })
    }
    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<ConsumeTokenOutcome> {
        self.slots.get_mut("default").unwrap().push(token_id);
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers: LayerMap::new(),
            top_token_ids: vec![token_id],
            ..ConsumeTokenOutcome::default()
        })
    }
}

#[test]
fn driver_observation_deserialize_enforces_ok_iff_error_is_none() {
    let valid_ok = DriverObservation::ok_probe(
        "ev-1",
        1,
        BTreeMap::new(),
        vec!["table_name".to_string()],
        vec![],
        WriteConfirmState::Ready,
        "-- (0 tables)".into(),
    );
    let ok_json = serde_json::to_string(&valid_ok).unwrap();
    let round_trip_ok: DriverObservation = serde_json::from_str(&ok_json).unwrap();
    assert_eq!(round_trip_ok, valid_ok);

    let valid_err = DriverObservation::domain_err(
        "ev-2",
        Mode::Write,
        1,
        BTreeMap::new(),
        "WriteConfirmationVetoed",
        None,
        WriteConfirmState::OperatorVetoed,
    );
    let err_json = serde_json::to_string(&valid_err).unwrap();
    let round_trip_err: DriverObservation = serde_json::from_str(&err_json).unwrap();
    assert_eq!(round_trip_err, valid_err);

    let contradictory_ok_with_err = serde_json::json!({
        "event_id": "ev-bad-1",
        "mode": "Probe",
        "ok": true,
        "db_version": 0,
        "table_versions": {},
        "columns": [],
        "rows": [],
        "rows_affected": 0,
        "message": null,
        "error": "boom"
    });
    assert!(serde_json::from_value::<DriverObservation>(contradictory_ok_with_err).is_err());

    let contradictory_err_without_msg = serde_json::json!({
        "event_id": "ev-bad-2",
        "mode": "Write",
        "ok": false,
        "db_version": 0,
        "table_versions": {},
        "columns": [],
        "rows": [],
        "rows_affected": 0,
        "message": null,
        "error": null
    });
    assert!(serde_json::from_value::<DriverObservation>(contradictory_err_without_msg).is_err());
}

#[test]
fn observation_rejects_cross_mode_fields_and_conflicting_read_witnesses() {
    use crate::backend::SqlStreamLimitHit;
    use serde_json::{json, to_value, from_value};

    let read = DriverObservation::ok_read("read", 0, BTreeMap::new(), vec!["id".into()],
        vec![vec![json!(1)]], None, WriteConfirmState::Ready)
        .with_read_outcome(Some(SqlStreamLimitHit::MaxRows { limit: 1 }), None);
    let wire = to_value(&read).unwrap();
    assert_eq!(from_value::<DriverObservation>(wire.clone()).unwrap(), read);
    for (field, value) in [
        ("mode", json!(Mode::Probe)),
        ("resolved_result", json!({"rows": [], "summary": "done"})),
        ("rows_affected", json!(2)),
        ("read_completeness", json!({"status":"complete_rows", "count":1})),
        ("execution_limit_hit", json!(null)),
        ("execution_limit_hit", to_value(SqlStreamLimitHit::MaxRows { limit: 2 }).unwrap()),
    ] {
        let mut invalid = wire.clone();
        invalid[field] = value;
        assert!(from_value::<DriverObservation>(invalid).is_err(), "accepted contradictory {field}");
    }
    for reply in [AskUserReply::WriteVetoed, AskUserReply::WriteRevised { operator_note: "revise".into() }] {
        let ask = clarified_ask();
        let mut invalid = to_value(&ask).unwrap();
        invalid["ask_reply"] = to_value(&reply).unwrap();
        assert!(from_value::<DriverObservation>(invalid).is_err());
        assert!(std::panic::catch_unwind(|| ask.with_ask_reply(Some(reply))).is_err());
    }
}

#[test]
fn read_shape_counts_and_caps_hold_without_completeness() {
    use crate::backend::SqlStreamLimitHit;
    use serde_json::{from_value, json, to_value};

    let read = |rows| {
        DriverObservation::ok_read(
            "read",
            0,
            BTreeMap::new(),
            vec!["a".into(), "b".into()],
            rows,
            None,
            WriteConfirmState::Ready,
        )
    };
    let valid = read(vec![vec![json!(1), json!(2)]]);
    for row in [vec![json!(1)], vec![json!(1), json!(2), json!(3)]] {
        let mut wire = to_value(&valid).unwrap();
        wire["rows"] = json!([row]);
        assert!(from_value::<DriverObservation>(wire).is_err());
        assert!(std::panic::catch_unwind(|| read(vec![row])).is_err());
    }
    let mut wire = to_value(&valid).unwrap();
    wire.as_object_mut().unwrap().remove("read_completeness");
    wire["rows_affected"] = json!(2);
    assert!(from_value::<DriverObservation>(wire).is_err());

    for (count, limit) in [(1, 2), (3, 2), (1, 0)] {
        let read = read(vec![vec![json!(1), json!(2)]; count]);
        let hit = SqlStreamLimitHit::MaxRows { limit };
        let mut wire = to_value(&read).unwrap();
        wire["execution_limit_hit"] = to_value(&hit).unwrap();
        wire["read_completeness"] = to_value(crate::ReadonlyQueryOutcome::classify_completion(
            count,
            Some(&hit),
        ))
        .unwrap();
        assert!(from_value::<DriverObservation>(wire.clone()).is_err());
        wire.as_object_mut().unwrap().remove("read_completeness");
        assert!(from_value::<DriverObservation>(wire).is_err());
        assert!(std::panic::catch_unwind(|| read.with_read_outcome(Some(hit), None)).is_err());
    }
}

#[test]
fn byte_limits_must_actually_exceed_the_cap_even_on_legacy_reads() {
    use crate::backend::SqlStreamLimitHit;
    let read = DriverObservation::ok_read(
        "read",
        0,
        Default::default(),
        vec!["id".into()],
        vec![],
        None,
        Default::default(),
    );
    for attempted in [1, 64, 65] {
        let hit = SqlStreamLimitHit::MaxBytes {
            limit_bytes: 64,
            materialized_bytes: attempted,
        };
        let valid = attempted > 64;
        assert_eq!(
            std::panic::catch_unwind(|| read.clone().with_read_outcome(Some(hit.clone()), None))
                .is_ok(),
            valid
        );
        let mut wire = serde_json::to_value(&read).unwrap();
        wire["execution_limit_hit"] = serde_json::to_value(&hit).unwrap();
        assert_eq!(
            serde_json::from_value::<DriverObservation>(wire.clone()).is_ok(),
            valid
        );
        wire["read_completeness"] = serde_json::to_value(
            crate::ReadonlyQueryOutcome::classify_completion(0, Some(&hit)),
        )
        .unwrap();
        assert_eq!(
            serde_json::from_value::<DriverObservation>(wire).is_ok(),
            valid
        );
    }
}

#[test]
fn read_replacement_and_repeated_previews_agree_at_both_serde_boundaries() {
    use crate::session::observation::{RepeatedRead, MAX_REPEATED_READ_INLINE_ROWS as CAP};
    use serde_json::json;
    let read = DriverObservation::ok_read(
        "read",
        0,
        Default::default(),
        vec!["id".into()],
        vec![vec![json!(1)]],
        None,
        Default::default(),
    );
    let complete = read
        .with_read_outcome(None, None)
        .with_columns_and_rows(vec!["id".into()], vec![vec![json!(1)], vec![json!(2)]]);
    assert_eq!(complete.rows_affected, 2);
    assert_eq!(
        complete.read_completeness,
        Some(crate::ReadonlyQueryOutcome::classify_completion(2, None))
    );
    assert_eq!(
        serde_json::from_str::<DriverObservation>(&serde_json::to_string(&complete).unwrap())
            .unwrap(),
        complete
    );

    for (prior, preview, valid) in [
        (0, 0, true),
        (1, 0, false),
        (CAP + 2, CAP - 1, false),
        (CAP + 2, CAP, true),
        (CAP + 2, CAP + 2, true),
    ] {
        let preview = complete
            .clone()
            .with_columns_and_rows(vec!["id".into()], vec![vec![json!(1)]; preview]);
        let repeat = Box::new(RepeatedRead {
            prior_row_count: prior,
            unread_probed_tables: vec![],
        });
        let mut wire = serde_json::to_value(&preview).unwrap();
        wire["rows_affected"] = json!(prior);
        wire["read_completeness"] = serde_json::to_value(
            crate::ReadonlyQueryOutcome::classify_completion(prior, None),
        )
        .unwrap();
        wire["repeated_read"] = serde_json::to_value(&repeat).unwrap();
        assert_eq!(
            serde_json::from_value::<DriverObservation>(wire).is_ok(),
            valid
        );
        assert_eq!(
            std::panic::catch_unwind(|| preview.with_read_outcome(None, Some(repeat))).is_ok(),
            valid
        );
    }
    let mut invalid = complete;
    invalid.resolved_result =
        Some(serde_json::from_value(json!({"rows":[], "summary":"done"})).unwrap());
    assert!(serde_json::to_string(&invalid)
        .unwrap_err()
        .to_string()
        .contains("resolved_result"));
}

#[test]
fn a_veto_cannot_also_claim_a_commit() {
    let write = |state| DriverObservation::ok_committed_write("write", Default::default(), None, state,
        test_receipt(0, 1, 1));
    assert!(std::panic::catch_unwind(|| write(WriteConfirmState::OperatorVetoed)).is_err());
    let vetoed = DriverObservation::ok_write_vetoed("veto", 1, Default::default(), None);
    assert_eq!(
        serde_json::from_value::<DriverObservation>(serde_json::to_value(&vetoed).unwrap())
            .unwrap(),
        vetoed
    );
    let mut wire = serde_json::to_value(write(WriteConfirmState::Ready)).unwrap();
    wire["write_confirm"] = serde_json::to_value(WriteConfirmState::OperatorVetoed).unwrap();
    assert!(serde_json::from_value::<DriverObservation>(wire).is_err());
}

fn clarified_ask() -> DriverObservation {
    DriverObservation::ok_ask("ask", 0, Default::default(), vec![], vec![], 0, None,
        AskUserReply::Clarification { clarification: "one".into() }, WriteConfirmState::Ready)
}

#[test]
fn successful_asks_require_a_reply_and_yields_carry_no_table_or_count() {
    use serde_json::json;
    let ask = clarified_ask();
    let mut missing = serde_json::to_value(&ask).unwrap();
    missing.as_object_mut().unwrap().remove("ask_reply");
    assert!(serde_json::from_value::<DriverObservation>(missing).is_err());
    assert!(std::panic::catch_unwind(|| ask.clone().with_ask_reply(None)).is_err());
    let yielded = ask.clone().with_ask_reply(Some(AskUserReply::YieldedToUser));
    for (columns, rows, count) in [(vec!["id".into()], vec![], 0), (vec![], vec![vec![json!(1)]], 0), (vec![], vec![], 1)] {
        let mut wire = serde_json::to_value(&yielded).unwrap();
        wire["columns"] = json!(columns);
        wire["rows"] = json!(rows);
        wire["rows_affected"] = json!(count);
        assert!(serde_json::from_value::<DriverObservation>(wire).is_err());
        let tabular = ask.clone().with_columns_and_rows(columns.clone(), rows.clone()).with_rows_affected(count);
        assert!(std::panic::catch_unwind(|| tabular.with_ask_reply(Some(AskUserReply::YieldedToUser))).is_err());
        assert!(std::panic::catch_unwind(|| DriverObservation::ok_ask("ask", 0, Default::default(),
            columns, rows, count, None, AskUserReply::YieldedToUser, Default::default())).is_err());
    }
}

#[test]
fn only_a_successfully_yielded_ask_can_be_a_chat_continuation() {
    let ask = clarified_ask();
    let failed = DriverObservation::domain_err(
        "ask",
        Mode::Ask,
        0,
        BTreeMap::new(),
        "failed",
        None,
        WriteConfirmState::Ready,
    );
    assert!(std::panic::catch_unwind(|| failed
        .clone()
        .with_ask_reply(Some(AskUserReply::YieldedToUser)))
    .is_err());
    for mut invalid in [
        failed,
        ask.clone()
            .with_ask_reply(Some(AskUserReply::Clarification {
                clarification: "one".into(),
            })),
    ] {
        let mut wire = serde_json::to_value(&invalid).unwrap();
        wire["is_chat_continuation"] = true.into();
        assert!(serde_json::from_value::<DriverObservation>(wire).is_err());
        invalid.is_chat_continuation = true;
        assert!(serde_json::to_value(&invalid).is_err());
    }
    let yielded = ask.with_ask_reply(Some(AskUserReply::YieldedToUser));
    assert!(yielded.is_chat_continuation);
    let mut contradictory = serde_json::to_value(&yielded).unwrap();
    contradictory["is_chat_continuation"] = false.into();
    assert!(serde_json::from_value::<DriverObservation>(contradictory).is_err());
    assert_eq!(
        serde_json::from_value::<DriverObservation>(serde_json::to_value(&yielded).unwrap())
            .unwrap(),
        yielded
    );
    let event = portia_runtime::SessionEvent::<DriverObservation> {
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        thinking: String::new(),
        plan: "Clarify.".into(),
        payload: "Which account?".into(),
        action: portia_core::relay::TypedTurnAction::AskUser {
            question: "Which account?".into(),
        },
        observation: yielded,
        ask_widget: None,
    };
    let serialized = serde_json::to_string(&event).unwrap();
    let mut invalid = event;
    invalid.observation.ask_reply = Some(AskUserReply::Clarification { clarification: "Savings".into() });
    let replayed: portia_runtime::SessionEvent<DriverObservation> =
        serde_json::from_str(&serialized).unwrap();
    let mut mismatched = replayed.clone();
    mismatched.observation = DriverObservation::ok_read("read", 0, Default::default(), vec![], vec![], None, Default::default());
    use portia_runtime::wire::{emit_replay_spans_for_episode_with_policy, FinalAskReplayPolicy};
    for policy in [FinalAskReplayPolicy::FollowObservation, FinalAskReplayPolicy::OmitCompletedRoomReply] {
        let err = emit_replay_spans_for_episode_with_policy(3, "Help", KvPrefillDisposition::ResetSessionKv,
            std::slice::from_ref(&mismatched), &BankResolutionPolicy::UnpatchedBaseTrunk, policy, None).unwrap_err();
        assert!(err.to_string().contains("observation mode mismatch at UI turn 3"));
        let encode = |base, events: &[portia_runtime::SessionEvent<DriverObservation>]| {
            emit_replay_spans_for_episode_with_policy(base, "Help", KvPrefillDisposition::ResetSessionKv,
                events, &BankResolutionPolicy::UnpatchedBaseTrunk, policy, None)
        };
        let mut clarified = replayed.clone();
        clarified.observation = clarified_ask();
        assert!(encode(3, std::slice::from_ref(&invalid)).unwrap_err().to_string().contains("chat continuation"));
        for mode in [Mode::Read, Mode::Ask] {
            let mut wrong_route = clarified.clone();
            wrong_route.mode = mode;
            wrong_route.route = Mode::Result.route_tag();
            if mode == Mode::Read {
                wrong_route.payload = "SELECT 1;".into();
                wrong_route.action = portia_core::relay::TypedTurnAction::parse_for_mode(mode, &wrong_route.payload).unwrap();
                wrong_route.observation = mismatched.observation.clone();
            }
            assert!(encode(3, &[wrong_route]).unwrap_err().to_string().contains("route mismatch at UI turn 3"));
        }
        for (mode, payload) in [(Mode::Result, r#"{"rows":[],"summary":"done"}"#), (Mode::Abstain, "No evidence.")] {
            let terminal = portia_runtime::SessionEvent {
                mode, route: mode.route_tag(), thinking: String::new(), plan: "Finish.".into(), payload: payload.into(),
                action: portia_core::relay::TypedTurnAction::parse_for_mode(mode, payload).unwrap(),
                observation: DriverObservation::ok_terminal("final", mode, 0, Default::default(), None, Default::default()),
                ask_widget: None,
            };
            assert!(encode(3, std::slice::from_ref(&terminal)).is_ok());
            assert!(encode(3, &[terminal, clarified.clone()]).unwrap_err().to_string()
                .contains(&format!("trailing event after {mode:?} at UI turn 3")));
        }
        let last = encode(usize::MAX, std::slice::from_ref(&clarified)).unwrap();
        assert_eq!(last.iter().any(|span| matches!(span.kind, portia_runtime::EpisodeSpanKind::ToolObservation { .. })),
            policy == FinalAskReplayPolicy::FollowObservation);
        assert!(encode(3, &[replayed.clone(), clarified.clone()]).unwrap_err().to_string()
            .contains("trailing event after yielded Ask at UI turn 3"));
        let overflow = encode(usize::MAX, &[clarified, replayed.clone()]).unwrap_err();
        assert!(matches!(overflow, portia_runtime::RuntimeError::WireFormat(
            portia_runtime::WireFormatError::TurnIndexOverflow { base: usize::MAX, offset: 1 })));
    }
    let spans = emit_replay_spans_for_episode(
        0,
        "Help",
        KvPrefillDisposition::ResetSessionKv,
        &[replayed],
        &BankResolutionPolicy::UnpatchedBaseTrunk,
    )
    .unwrap();
    assert!(!spans.iter().any(|span| matches!(
        span.kind,
        portia_runtime::EpisodeSpanKind::ToolObservation { .. }
    )));
}

fn test_receipt(before: u64, after: u64, rows_affected: usize) -> WriteCommitReceipt {
    WriteCommitReceipt { op: None, target_table: None, db_version_before: before,
        db_version_after: after, rows_affected, effect_coverage: Default::default(), mutated_tables: Default::default() }
}

#[test]
fn result_row_keys_agree_at_construction_and_both_wire_boundaries() {
    use serde_json::{from_value, json, to_value};
    let terminal = DriverObservation::ok_terminal("result", Mode::Result, 0, Default::default(), None, Default::default());
    let payload: portia_sql_types::ResultPayload = from_value(json!({
        "rows": [{"a":1,"b":2}, {"b":3,"a":4}], "summary":"two rows"
    })).unwrap();
    let valid = terminal.clone().with_resolved_result(Some(payload.clone()));
    assert_eq!(from_value::<DriverObservation>(to_value(&valid).unwrap()).unwrap(), valid);

    let mut contradictory = payload;
    contradictory.rows[1] = from_value(json!({"a":4,"c":3})).unwrap();
    let mut wire = to_value(&valid).unwrap();
    wire["resolved_result"] = to_value(&contradictory).unwrap();
    assert!(from_value::<DriverObservation>(wire).is_err());
    let mut invalid = terminal.clone();
    invalid.resolved_result = Some(Box::new(contradictory.clone()));
    assert!(to_value(&invalid).is_err());
    assert!(std::panic::catch_unwind(|| terminal.with_resolved_result(Some(contradictory))).is_err());
}

#[test]
fn failed_writes_cannot_claim_affected_rows() {
    let failed = DriverObservation::domain_err("rollback", Mode::Write, 7, Default::default(), "rolled back", None, Default::default());
    let mut wire = serde_json::to_value(&failed).unwrap();
    assert_eq!(serde_json::from_value::<DriverObservation>(wire.clone()).unwrap(), failed);
    assert!(std::panic::catch_unwind(|| failed.clone().with_rows_affected(1)).is_err());
    wire["rows_affected"] = 1.into();
    assert!(serde_json::from_value::<DriverObservation>(wire).is_err());
    let mut invalid = failed;
    invalid.rows_affected = 1;
    assert!(serde_json::to_value(invalid).is_err());
}

#[test]
fn writes_cannot_carry_tabular_results() {
    use serde_json::{from_value, json, to_value};
    for write in [
        DriverObservation::ok_write_vetoed("veto", 3, Default::default(), None),
        DriverObservation::ok_write_revised("revise", 3, Default::default(), None, "retry".into()),
        DriverObservation::ok_committed_write("commit", Default::default(), None, Default::default(), test_receipt(3, 4, 1)),
        DriverObservation::domain_err("error", Mode::Write, 3, Default::default(), "failed", None, Default::default()),
    ] {
        for (columns, rows) in [(vec!["id".into()], vec![]), (vec![], vec![vec![json!(1)]]), (vec!["id".into()], vec![vec![json!(1)]])] {
            let mut wire = to_value(&write).unwrap();
            wire["columns"] = json!(columns);
            wire["rows"] = json!(rows);
            assert!(from_value::<DriverObservation>(wire).is_err());
            assert!(std::panic::catch_unwind(|| write.clone().with_columns_and_rows(columns, rows)).is_err());
        }
    }
}

#[test]
fn only_explicit_receipts_prove_a_commit_even_at_the_same_epoch() {
    let status = DriverObservation::ok_write("status", 7, Default::default(), None, Default::default());
    assert!(!status.write_committed());
    assert!(status.write_commit_receipt.is_none());
    for count in [0, 1] {
        let receipt = test_receipt(7, 7, count);
        let commit = DriverObservation::ok_committed_write("commit", Default::default(), None, Default::default(), receipt.clone());
        assert!(commit.write_committed());
        assert_eq!(commit.write_commit_receipt.as_deref(), Some(&receipt));
        assert_eq!(serde_json::from_str::<DriverObservation>(&serde_json::to_string(&commit).unwrap()).unwrap(), commit);
    }
}

#[test]
fn revisions_and_commit_receipts_agree_with_write_outcomes() {
    let revision = |note: &str| {
        DriverObservation::ok_write_revised("op", 3, Default::default(), None, note.into())
    };
    assert!(std::panic::catch_unwind(|| revision("  \n")).is_err());
    assert!(std::panic::catch_unwind(|| revision("retry").with_rows_affected(1)).is_err());
    let wire = serde_json::to_value(revision("retry")).unwrap();
    for (path, value) in [
        ("/ask_reply/operator_note", "  ".into()),
        ("/rows_affected", 1.into()),
    ] {
        let mut invalid = wire.clone();
        *invalid.pointer_mut(path).unwrap() = value;
        assert!(serde_json::from_value::<DriverObservation>(invalid).is_err());
    }
    for (affected, before, after, receipt_rows, valid) in [
        (0, 3, 3, 0, true),
        (1, 3, 3, 1, true),
        (1, 2, 3, 1, true),
        (0, 3, 3, 1, false),
        (1, 2, 2, 1, false),
        (1, 4, 3, 1, false),
        (1, 1, 3, 1, true),
    ] {
        let obs = DriverObservation::ok_committed_write("write", Default::default(), None,
            Default::default(), test_receipt(3, 3, affected));
        let receipt = test_receipt(before, after, receipt_rows);
        let mut wire = serde_json::to_value(&obs).unwrap();
        wire["write_commit_receipt"] = serde_json::to_value(&receipt).unwrap();
        assert_eq!(
            serde_json::from_value::<DriverObservation>(wire).is_ok(),
            valid
        );
        assert_eq!(
            std::panic::catch_unwind(|| obs.with_write_commit_receipt(Some(receipt))).is_ok(),
            valid
        );
    }
}

#[test]
fn empty_task_writes_are_canonical_only_on_reads() {
    let other = clarified_ask();
    let mut invalid = serde_json::to_value(&other).unwrap();
    assert!(std::panic::catch_unwind(|| other.with_task_committed_writes(vec![])).is_err());
    invalid["task_committed_writes"] = serde_json::json!([]);
    assert!(serde_json::from_value::<DriverObservation>(invalid).is_err());

    let mut read = DriverObservation::ok_read(
        "read",
        3,
        Default::default(),
        vec![],
        vec![],
        None,
        Default::default(),
    );
    let canonical = serde_json::to_value(&read).unwrap();
    let mut legacy = canonical.clone();
    legacy["task_committed_writes"] = serde_json::json!([]);
    assert_eq!(
        serde_json::from_value::<DriverObservation>(legacy).unwrap(),
        read
    );
    read = read.with_task_committed_writes(vec![]);
    assert_eq!(read.task_committed_writes(), None);
    assert_eq!(serde_json::to_value(&read).unwrap(), canonical);
    assert_eq!(serde_json::from_value::<DriverObservation>(canonical).unwrap(), read);
}

#[test]
fn successful_ask_feedback_requires_nonblank_text() {
    let ask = clarified_ask();
    for reply in [
        AskUserReply::Clarification { clarification: " \n".into() },
        AskUserReply::PrematureNudge { message: "\t ".into() },
    ] {
        let mut wire = serde_json::to_value(&ask).unwrap();
        wire["ask_reply"] = serde_json::to_value(&reply).unwrap();
        assert!(serde_json::from_value::<DriverObservation>(wire).is_err());
        assert!(std::panic::catch_unwind(|| ask.clone().with_ask_reply(Some(reply))).is_err());
    }
}

#[test]
fn positive_write_requires_a_receipt_and_matching_known_verbs() {
    use crate::SqlWriteOp::{Delete, Update};
    let observation = |count| DriverObservation::ok_committed_write("write", Default::default(),
        Some(ObservationOperation::SqlWrite(Update)), Default::default(), test_receipt(0, 1, count));
    for count in [0, 1] {
        let obs = observation(count);
        let mut wire = serde_json::to_value(&obs).unwrap();
        wire.as_object_mut().unwrap().remove("write_commit_receipt");
        assert_eq!(serde_json::from_value::<DriverObservation>(wire).is_ok(), count == 0);
        assert_eq!(std::panic::catch_unwind(|| obs.with_write_commit_receipt(None)).is_ok(), count == 0);
    }
    let write = observation(1);
    for op in [None, Some(Update), Some(Delete)] {
        let mut receipt = *write.write_commit_receipt.clone().unwrap();
        receipt.op = op;
        let mut wire = serde_json::to_value(&write).unwrap();
        wire["write_commit_receipt"] = serde_json::to_value(&receipt).unwrap();
        assert_eq!(serde_json::from_value::<DriverObservation>(wire).is_ok(), op != Some(Delete));
        assert_eq!(std::panic::catch_unwind(|| write.clone().with_write_commit_receipt(Some(receipt))).is_ok(), op != Some(Delete));
    }
}

#[test]
fn strip_markdown_code_fence_and_wire_obs_preserve_projection_order_and_schema_summary() {
    assert_eq!(strip_markdown_code_fence("```sqlite\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(strip_markdown_code_fence("```sql\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(strip_markdown_code_fence("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
    assert_eq!(strip_markdown_code_fence("```JSON\n{\"a\": 1}\n```"), "{\"a\": 1}");
    assert_eq!(strip_markdown_code_fence("```\nSHOW TABLES;\n```"), "SHOW TABLES;");
    assert_eq!(strip_markdown_code_fence("  SELECT 1;  "), "SELECT 1;");

    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (z_col TEXT NOT NULL, a_col INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert_eq!(
        format_live_schema_summary(&driver).unwrap(),
        "[Table \"wallets\" (\"z_col\", \"a_col\")]"
    );

    let read_obs = DriverObservation::ok_read(
        "obs-0001",
        0,
        BTreeMap::new(),
        vec!["z_col".to_string(), "a_col".to_string(), "z_col".to_string()],
        vec![vec![
            serde_json::json!("zeta"),
            serde_json::json!(7),
            serde_json::json!("dup"),
        ]],
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)),
        WriteConfirmState::Ready,
    );
    let wire = read_obs.format_wire_chunk().unwrap();
    let wire_str = wire.as_str();
    assert!(wire_str.starts_with("<|im_start|>user\n<tool_response>\n"));
    assert!(
        wire_str.contains(" z_col | a_col | z_col \n-------+-------+-------\n 'zeta' | 7 | 'dup' \n(1 row)"),
        "{wire_str}"
    );
    assert!(!wire_str.contains("operator_note"));
}

#[test]
fn episode_machine_handles_write_confirm_revise_fk_error_prefill_and_post_write_verification_read() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE vaults (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
         CREATE TABLE holds (hold_id INTEGER PRIMARY KEY, vault_id INTEGER NOT NULL REFERENCES vaults(id) ON DELETE RESTRICT);
         INSERT INTO vaults VALUES (1, 500);
         INSERT INTO holds VALUES (10, 1);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    let read_sql = "SELECT id, balance FROM vaults WHERE id = 1;";
    let mut worker = ScriptedSqlWorker::new();
    worker.push_turn(Mode::Probe, "list tables", "SHOW TABLES;");
    worker.push_turn(Mode::Probe, "discover vaults", "DESCRIBE vaults;");
    worker.push_turn(Mode::Read, "inspect target row", read_sql);
    worker.push_turn(Mode::Write, "try deleting held vault", "DELETE FROM vaults WHERE id = 1;");
    worker.push_turn(Mode::Probe, "inspect referencing holds", "DESCRIBE holds;");
    worker.push_turn(Mode::Write, "propose 700", "UPDATE vaults SET balance = 700 WHERE id = 1;");
    worker.push_turn(Mode::Write, "apply revised 650", "UPDATE vaults SET balance = 650 WHERE id = 1;");
    // Identical SQL to the first `read_sql`: `allow_post_write_verification_reads()` must allow it!
    worker.push_turn(Mode::Read, "verify updated balance", read_sql);
    worker.push_turn(Mode::Result, "report verified result", "RETURN rows\nSummary: Updated vault 1 to 650.");

    let mut machine = EpisodeMachine::new(
        "Update vault 1 balance to 650.",
        EpisodeConfig {
            max_turns: 12,
            ..EpisodeConfig::default()
        },
    );

    // 1. First write (`DELETE` hitting ON DELETE RESTRICT): `Approve` must NOT bail `resume_ask_reply`;
    //    it prefills the SQLite FK `<tool_response>` error and advances to the next turn!
    let y1 = machine.poll_step(&mut driver, &mut worker).unwrap();
    assert!(matches!(
        y1,
        EpisodeYield::AwaitingAsk {
            widget: AskWidgetKind::WriteSqlConfirm { ref sql },
            ..
        } if sql == "DELETE FROM vaults WHERE id = 1;"
    ));
    let fk_obs = machine.resume_ask_reply(&mut driver, &mut worker, &portia_core::SessionInterruptReply::ApproveWrite).unwrap();
    assert!(!fk_obs.is_ok());
    assert!(
        fk_obs
            .error_message()
            .unwrap_or_default()
            .contains("(referenced by holds.vault_id -> id)"),
        "expected sympathetic FK diagnostic on DELETE error, got: {:?}",
        fk_obs.error_message()
    );
    assert!(
        !driver.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "rolled-back DELETE with unprobed child table must seal Mode::Write until DESCRIBE holds;"
    );

    // 2. Second write (`balance = 700`): operator replies `REVISE: set balance to 650`:
    let y2 = machine.poll_step(&mut driver, &mut worker).unwrap();
    assert!(matches!(y2, EpisodeYield::AwaitingAsk { .. }));
    let rev_obs = machine
        .resume_ask_reply(&mut driver, &mut worker, &portia_core::SessionInterruptReply::ReviseWrite { operator_note: "set balance to 650".into() })
        .unwrap();
    assert!(rev_obs.is_ok() && rev_obs.has_ask_reply());

    // 3. Third write (`balance = 650`): operator replies `APPROVE`, then verification `Read` + `Result` finish!
    let y3 = machine.poll_step(&mut driver, &mut worker).unwrap();
    assert!(matches!(y3, EpisodeYield::AwaitingAsk { .. }));
    let ok_obs = machine.resume_ask_reply(&mut driver, &mut worker, &portia_core::SessionInterruptReply::ApproveWrite).unwrap();
    assert!(ok_obs.is_ok() && ok_obs.rows_affected() == 1);

    let final_yield = machine.poll_step(&mut driver, &mut worker).unwrap();
    let EpisodeYield::Finished { receipt } = final_yield else {
        panic!("expected Finished yield, got {final_yield:?}");
    };
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(driver.db_version(), 1);
    let snap = driver.database_snapshot().unwrap();
    assert_eq!(snap["vaults"][0].get("balance"), Some(&crate::SqlScalar::Int(650)));

    let result = machine.events().last().unwrap().observation.resolved_result.as_ref().unwrap();
    assert_eq!(serde_json::to_value(&result.rows).unwrap(), serde_json::json!([{"id": 1, "balance": 650}]));
    let replay_spans = portia_runtime::wire::emit_replay_spans_for_episode_with_policy(
        0,
        "Update vault 1 balance to 650.",
        KvPrefillDisposition::ResetSessionKv,
        machine.events(),
        &BankResolutionPolicy::UnpatchedBaseTrunk,
        portia_runtime::wire::FinalAskReplayPolicy::FollowObservation,
        Some(driver.session_socket()),
    )
    .unwrap();
    // Cold SQL socket and user prompt, nine groups of five assistant spans, and eight tool replies.
    assert_eq!(replay_spans.len(), 2 + 9 * 5 + 8);
    let replay_wire: String = replay_spans.iter().map(|s| s.text.as_str()).collect();
    let live_wire: String = machine.settled_spans().iter().map(|s| s.text.as_str()).collect();
    assert_eq!(replay_wire, live_wire);
}
