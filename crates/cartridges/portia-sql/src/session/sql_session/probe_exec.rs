//! Step-disposition classification, typed turn dispatch, and `Mode::Probe`
//! (`SHOW TABLES;` / `DESCRIBE <table>;`) execution for [`LiveSqlSessionDriver`].

use super::LiveSqlSessionDriver;
use crate::engine::NormalizedProbeCommand;
use crate::session::ask_protocol::{AskInteractionMode, CoroutineStepEffect};
use crate::session::observation::{strip_markdown_code_fence, DriverObservation};
use crate::{
    format_describe_table_rows, format_show_tables_rows,
    parse_normalized_probe_command_typed_for_dialect,
};
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, SessionWritePolicy};

impl LiveSqlSessionDriver {
    #[must_use]
    pub fn ask_interaction_mode(&self, _question: &str) -> AskInteractionMode {
        AskInteractionMode::ConversationalClarify
    }

    #[must_use]
    pub fn classify_coroutine_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read => CoroutineStepEffect::AutoContinueDb,
            Mode::Write => match self.write_policy {
                SessionWritePolicy::ConfirmWrites => {
                    CoroutineStepEffect::SuspendForGuiChoice {
                        lead_in_prose: String::new(),
                        gui_mode: AskInteractionMode::WriteSqlConfirm {
                            sql: strip_markdown_code_fence(payload).trim().to_string(),
                        },
                    }
                }
                SessionWritePolicy::ReadOnly | SessionWritePolicy::YoloWrites => {
                    CoroutineStepEffect::AutoContinueDb
                }
            },
            Mode::Ask | Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
        }
    }

    pub fn execute_typed_action(
        &mut self,
        action: &TypedTurnAction,
        mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        match action {
            TypedTurnAction::ProbeSchema { sql } => {
                let event_id = self.next_event_id();
                self.execute_probe(event_id, sql)
            }
            TypedTurnAction::ReadQuery { sql } => {
                let event_id = self.next_event_id();
                self.execute_read(event_id, sql)
            }
            TypedTurnAction::WriteMutation { sql } => {
                let event_id = self.next_event_id();
                self.exec_write(event_id, sql, &mut ask_callback)
            }
            TypedTurnAction::AskUser { question } => {
                self.execute_turn(Mode::Ask, question, ask_callback)
            }
            TypedTurnAction::SubmitResult { payload } => {
                self.execute_turn(Mode::Result, &serde_json::json!(payload).to_string(), ask_callback)
            }
            TypedTurnAction::AbstainTask { abstain_json } => {
                self.execute_turn(Mode::Abstain, &abstain_json.to_string(), ask_callback)
            }
        }
    }

    pub fn execute_turn(
        &mut self,
        mode: Mode,
        payload: &str,
        mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        self.sync_external_mutations();
        let event_id = self.next_event_id();
        match mode {
            Mode::Probe => self.execute_probe(event_id, payload),
            Mode::Read => self.execute_read(event_id, payload),
            Mode::Write => self.exec_write(event_id, payload, &mut ask_callback),
            Mode::Ask => self.execute_ask_turn(event_id, payload, &mut ask_callback),
            Mode::Result => {
                let phase = self.task_epistemic_phase();
                if phase.write_confirm.is_vetoed() {
                    if !phase.has_committed_write {
                        return self.fail_obs(
                            event_id,
                            Mode::Result,
                            "WriteConfirmationVetoed: operator vetoed [MODE: WRITE]; Mode::Result is sealed".to_string(),
                            None,
                        );
                    }
                    if phase.unverified_committed_write {
                        return self.fail_obs(
                            event_id,
                            Mode::Result,
                            "Unverified committed write requires verification via Mode::Read before Result".to_string(),
                            None,
                        );
                    }
                } else if phase.pending_write != crate::PendingWriteObligation::None {
                    return self.fail_obs(event_id, mode, "Pending write must be resolved before Result".into(), None);
                } else if !phase.has_committed_write
                    && phase.prior_read.is_only_aborted_before_first_row()
                {
                    return self.fail_obs(
                        event_id,
                        Mode::Result,
                        "IncompleteReadBeforeFirstRow: prior Mode::Read aborted before returning row 0; Mode::Result is sealed".to_string(),
                        None,
                    );
                }
                let result = match portia_sql_types::ResultPayload::parse_wire(payload) {
                    Ok(result) => result,
                    Err(error) => return self.fail_obs(event_id, mode, error.to_string(), None),
                };
                if phase.unverified_committed_write && !result.rows.is_empty() {
                    return self.fail_obs(event_id, mode, "Unverified write requires empty Result rows".into(), None);
                }
                DriverObservation::ok_terminal(
                    event_id,
                    Mode::Result,
                    self.db_version,
                    self.table_versions.clone(),
                    Some(payload.trim().to_string()),
                    self.task.write_confirm,
                )
            }
            Mode::Abstain => DriverObservation::ok_terminal(
                event_id,
                Mode::Abstain,
                self.db_version,
                self.table_versions.clone(),
                Some(payload.trim().to_string()),
                self.task.write_confirm,
            ),
        }
    }

    /// Execute a dialect-agnostic normalized schema discovery command (`SHOW TABLES;` or `DESCRIBE <table>;`).
    pub fn execute_probe(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        match parse_normalized_probe_command_typed_for_dialect(sql, dialect) {
            Err(probe_err) => self.fail_obs(event_id, Mode::Probe, probe_err.to_string(), None),
            Ok(None) => self.fail_obs(
                event_id,
                Mode::Probe,
                "InvalidProbeSQL: Mode::Probe requires SHOW TABLES; or DESCRIBE <table>;"
                    .to_string(),
                None,
            ),
            Ok(Some(NormalizedProbeCommand::ShowTables)) => {
                let schemas = match self.inspect_schema_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        );
                    }
                };
                self.catalog_discovered = true;
                self.task.task_probes_executed += 1;
                self.task.ask_nudged_since_last_db_step = false;
                let (columns, rows) = format_show_tables_rows(&schemas);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.write_confirm,
                )
            }
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl))) => {
                let schemas = match self.inspect_schema_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        );
                    }
                };
                let target_key = self.dialect_table_name(&tbl);
                let schema_opt = schemas
                    .iter()
                    .find(|s| self.dialect_table_name(&s.table_name) == target_key);
                let Some(schema) = schema_opt else {
                    return self.fail_obs(
                        event_id,
                        Mode::Probe,
                        format!("GrammarTrieValidationError: Unknown table `{tbl}` in DESCRIBE"),
                        None,
                    );
                };
                self.catalog_discovered = true;
                let probed_tbl = self.dialect_table_name(schema.table_name.clone());
                if self.probed_table_names.insert(probed_tbl) {
                    self.task.rejected_writes_at_version = None;
                    self.task.nonverify_reads_at_version = None;
                }
                self.task.task_probes_executed += 1;
                self.task.ask_nudged_since_last_db_step = false;
                let (columns, rows) = format_describe_table_rows(schema);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.write_confirm,
                )
                .with_probed_schema_metadata(schema)
            }
        }
    }
}
