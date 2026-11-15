//! `DriverObservation` serde/wire invariants, `portia_runtime::EpisodeMachine` end-to-end
//! `Probe -> Read -> SuspendForAsk -> resume_ask_reply -> Write -> Read -> Result` execution over
//! `LiveSqlSessionDriver`, and `<= 350` LOC production module enforcement.

use super::*;
use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::bpe::{
    TOKEN_CLOSE_BRACKET, TOKEN_CONT_AIN, TOKEN_CONT_BE, TOKEN_CONT_K, TOKEN_CONT_ST,
    TOKEN_NEWLINE, TOKEN_SPACE_AB, TOKEN_SPACE_AS, TOKEN_SPACE_PRO, TOKEN_SPACE_READ,
    TOKEN_SPACE_RESULT, TOKEN_SPACE_WRITE,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner, StewardAuthState,
};
use portia_runtime::{
    emit_replay_spans_for_episode, AskWidgetKind, CaptureRequest, ConsumeTokenOutcome,
    EpisodeConfig, EpisodeMachine, EpisodeObservation, EpisodeYield, PrefillOutcome,
    RuntimeProvenance, SampledTokenOutcome, SessionOutcomeStatus, WorkerTransport,
};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

struct ScriptedSqlWorker {
    samples: VecDeque<(u32, String)>,
}

impl ScriptedSqlWorker {
    fn new() -> Self {
        Self {
            samples: VecDeque::new(),
        }
    }

    fn push_turn(&mut self, mode: Mode, plan: &str, payload: &str) {
        let mut hdr = match mode {
            Mode::Probe => vec![(TOKEN_SPACE_PRO, " PRO"), (TOKEN_CONT_BE, "BE")],
            Mode::Read => vec![(TOKEN_SPACE_READ, " READ")],
            Mode::Ask => vec![(TOKEN_SPACE_AS, " AS"), (TOKEN_CONT_K, "K")],
            Mode::Write => vec![(TOKEN_SPACE_WRITE, " WRITE")],
            Mode::Result => vec![(TOKEN_SPACE_RESULT, " RESULT")],
            Mode::Abstain => vec![
                (TOKEN_SPACE_AB, " AB"),
                (TOKEN_CONT_ST, "ST"),
                (TOKEN_CONT_AIN, "AIN"),
            ],
        };
        hdr.push((TOKEN_CLOSE_BRACKET, "]"));
        for (tid, piece) in hdr {
            self.samples.push_back((tid, piece.to_string()));
        }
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
    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let tids: Vec<u32> = chunk.as_str().bytes().take(8).map(u32::from).collect();
        Ok(PrefillOutcome {
            token_ids: if tids.is_empty() { vec![1] } else { tids },
            captured_layers: LayerMap::new(),
            top_token_ids: vec![1],
        })
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let Some((token_id, token_piece)) = self.samples.pop_front() else {
            bail!("ScriptedSqlWorker exhausted in phase {phase:?}");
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
    ) -> Result<ConsumeTokenOutcome> {
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers: LayerMap::new(),
            top_token_ids: vec![token_id],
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
        StewardAuthState::NotRequired,
    );
    let ok_json = serde_json::to_string(&valid_ok).unwrap();
    let round_trip_ok: DriverObservation = serde_json::from_str(&ok_json).unwrap();
    assert_eq!(round_trip_ok, valid_ok);

    let valid_err = DriverObservation::domain_err(
        "ev-2",
        Mode::Write,
        1,
        BTreeMap::new(),
        "StewardAuthorizationViolation",
        None,
        StewardAuthState::Denied,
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
    let err1 = serde_json::from_value::<DriverObservation>(contradictory_ok_with_err)
        .expect_err("ok=true with Some(error) must be rejected");
    assert!(err1.to_string().contains("ok=true cannot carry error"));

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
    let err2 = serde_json::from_value::<DriverObservation>(contradictory_err_without_msg)
        .expect_err("ok=false with error=None must be rejected");
    assert!(err2.to_string().contains("ok=false requires non-None error"));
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
        2,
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
        StewardAuthState::PendingAsk,
    );
    let wire = read_obs.format_wire_chunk().unwrap();
    let wire_str = wire.as_str();
    assert!(wire_str.starts_with("<|im_start|>user\n<tool_response>\n"));
    assert!(wire_str.contains("\"z_col\":\"zeta\",\"a_col\":7,\"z_col#3\":\"dup\""));
    assert!(wire_str.contains("\"steward_auth\":\"pending_ask\""));
}

#[test]
fn portia_runtime_episode_machine_drives_live_sql_session_driver_through_steward_ask_and_write() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE vaults (
             id INTEGER PRIMARY KEY,
             balance INTEGER NOT NULL,
             policy TEXT NOT NULL
         );
         INSERT INTO vaults VALUES (1, 500, 'ASK');",
        2,
    )
    .unwrap()
    .with_steward_policy_columns(["policy"]);

    let mut worker = ScriptedSqlWorker::new();
    worker.push_turn(Mode::Probe, "discover tables", "DESCRIBE vaults;");
    worker.push_turn(
        Mode::Read,
        "inspect target row",
        "SELECT id, balance, policy FROM vaults WHERE id = 1;",
    );
    worker.push_turn(
        Mode::Ask,
        "request steward approval",
        "[permission] Authorize balance update on vault 1?",
    );
    worker.push_turn(
        Mode::Write,
        "apply approved update",
        "UPDATE vaults SET balance = 650 WHERE id = 1;",
    );
    worker.push_turn(
        Mode::Read,
        "verify updated balance",
        "SELECT id, balance, policy FROM vaults WHERE id = 1;",
    );
    worker.push_turn(
        Mode::Result,
        "report verified result",
        r#"{"answer":"updated vault 1 to 650"}"#,
    );

    let mut machine = EpisodeMachine::new("Update vault 1 balance to 650.", EpisodeConfig::default());
    let first_yield = machine.poll_step(&mut driver, &mut worker).unwrap();
    match first_yield {
        EpisodeYield::AwaitingAsk { widget, .. } => {
            assert!(matches!(widget, AskWidgetKind::StewardPermissionChoice { .. }));
        }
        other => panic!("expected AwaitingAsk yield, got {other:?}"),
    }
    assert!(machine.is_awaiting_ask());

    let ask_obs = machine
        .resume_ask_reply(&mut driver, &mut worker, "ALLOW")
        .unwrap();
    assert!(ask_obs.has_ask_reply());
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);

    let final_yield = machine.poll_step(&mut driver, &mut worker).unwrap();
    let EpisodeYield::Finished { receipt } = final_yield else {
        panic!("expected Finished yield, got {final_yield:?}");
    };
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(driver.db_version(), 1);
    let snap = driver.database_snapshot().unwrap();
    assert_eq!(snap["vaults"][0].get("balance"), Some(&crate::SqlValue::Integer(650)));

    let replay_spans = emit_replay_spans_for_episode(
        0,
        "Update vault 1 balance to 650.",
        KvPrefillDisposition::ResetSessionKv,
        machine.events(),
        &BankResolutionPolicy::UnpatchedBaseTrunk,
    )
    .unwrap();
    // 1 initial user prompt + 6 turns * 4 assistant spans + 5 non-terminal <tool_response> spans = 30
    assert_eq!(replay_spans.len(), 30);
    let replay_wire: String = replay_spans.iter().map(|s| s.text.as_str()).collect();
    let live_wire: String = machine.spans().iter().map(|s| s.text.as_str()).collect();
    assert_eq!(replay_wire, live_wire);

    let chitchat = driver.chitchat_ask_observation(3);
    assert!(chitchat.is_chat_continuation());
    assert!(!chitchat.has_ask_reply());
}

fn collect_prod_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path.file_name().and_then(|s| s.to_str()) != Some("tests") {
                collect_prod_rs_files(&path, out);
            }
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs")
            && path.file_name().and_then(|s| s.to_str()) != Some("tests.rs")
        {
            out.push(path);
        }
    }
}

#[test]
fn session_production_modules_respect_350_loc_cap() {
    let session_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/session");
    let mut files = Vec::new();
    collect_prod_rs_files(&session_dir, &mut files);
    files.sort();
    assert!(!files.is_empty());
    for file in files {
        let lines = std::fs::read_to_string(&file).unwrap().lines().count();
        assert!(
            lines <= 350,
            "{} exceeds 350-LOC cap ({lines} lines)",
            file.display()
        );
    }
}
