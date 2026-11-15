//! Interactive `Ask` classification, typed turn dispatch, and `Mode::Probe`
//! (`SHOW TABLES;` / `DESCRIBE <table>;`) execution for [`LiveSqlSessionDriver`].

use super::{DenialSource, LiveSqlSessionDriver};
use crate::engine::NormalizedProbeCommand;
use crate::session::ask_protocol::{
    resolve_ask_interaction_mode, AskInteractionMode, AskObservationState, CoroutineStepEffect,
    ReadObservation,
};
use crate::session::observation::{strip_markdown_code_fence, DriverObservation};
use crate::{
    format_describe_table_rows, format_show_tables_rows, parse_normalized_probe_command_for_dialect,
};
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::Mode;

impl LiveSqlSessionDriver {
    #[must_use]
    pub fn ask_interaction_mode(&self, question: &str) -> AskInteractionMode {
        let (choices, read): (&[String], ReadObservation<'_>) =
            if self.candidate_disambiguation_enabled {
                let read = if self.task.db_reads_executed > 0 {
                    let rows = self
                        .task
                        .last_read
                        .as_ref()
                        .filter(|s| !s.rows.is_empty())
                        .or(self.session_last_read.as_ref())
                        .map_or(&[][..], |s| s.rows.as_slice());
                    ReadObservation::ReadRowsObserved { rows }
                } else {
                    ReadObservation::NoReadYet
                };
                (self.task_candidate_choices(), read)
            } else {
                (&[], ReadObservation::NoReadYet)
            };
        resolve_ask_interaction_mode(
            &AskObservationState {
                steward_ask_row_seen: self.task.steward_auth.requires_ask(),
                candidate_choices: choices,
                read,
            },
            question,
        )
    }

    #[must_use]
    pub fn classify_coroutine_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => CoroutineStepEffect::AutoContinueDb,
            Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
            Mode::Ask => {
                let gui_mode = self.ask_interaction_mode(payload);
                match gui_mode {
                    AskInteractionMode::StewardPermissionChoice { .. }
                    | AskInteractionMode::MultiSelect { .. } => {
                        CoroutineStepEffect::SuspendForGuiChoice {
                            lead_in_prose: payload.trim().to_string(),
                            gui_mode,
                        }
                    }
                    AskInteractionMode::ConversationalClarify => CoroutineStepEffect::YieldToPrompt,
                }
            }
        }
    }

    pub fn execute_typed_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: impl FnMut(&str) -> Result<String>,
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
                self.exec_write(event_id, sql)
            }
            TypedTurnAction::AskSteward { question } => {
                self.execute_turn(Mode::Ask, question, ask_callback)
            }
            TypedTurnAction::SubmitResult { report_json } => {
                self.execute_turn(Mode::Result, &report_json.to_string(), ask_callback)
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
        mut ask_callback: impl FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.sync_external_mutations();
        let event_id = self.next_event_id();
        match mode {
            Mode::Probe => self.execute_probe(event_id, payload),
            Mode::Read => self.execute_read(event_id, payload),
            Mode::Write => self.exec_write(event_id, payload),
            Mode::Ask => self.execute_ask_turn(event_id, payload, &mut ask_callback),
            Mode::Result => {
                if self.task.denial_source == DenialSource::OperatorVeto {
                    return self.fail_obs(
                        event_id,
                        Mode::Result,
                        "StewardAuthorizationViolation: Operator DENY recorded on [MODE: ASK]; Mode::Result is sealed (use Mode::Abstain)".to_string(),
                        None,
                    );
                }
                if !self.is_read_only()
                    && self.task.steward_auth.is_granted()
                    && !self.task.writes.has_committed_write()
                {
                    return self.fail_obs(
                        event_id,
                        Mode::Result,
                        "StewardAuthorizationViolation: granted Steward ALLOW requires a committed Mode::Write before Mode::Result".to_string(),
                        None,
                    );
                }
                DriverObservation::ok_terminal(
                    event_id,
                    Mode::Result,
                    self.db_version,
                    self.table_versions.clone(),
                    Some(payload.trim().to_string()),
                    self.task.steward_auth,
                )
            }
            Mode::Abstain => DriverObservation::ok_terminal(
                event_id,
                Mode::Abstain,
                self.db_version,
                self.table_versions.clone(),
                Some(payload.trim().to_string()),
                self.task.steward_auth,
            ),
        }
    }

    /// Execute a dialect-agnostic normalized schema discovery command (`SHOW TABLES;` or `DESCRIBE <table>;`).
    pub fn execute_probe(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        match parse_normalized_probe_command_for_dialect(sql, dialect) {
            Err(probe_err) => self.fail_obs(event_id, Mode::Probe, probe_err, None),
            Ok(None) => self.fail_obs(
                event_id,
                Mode::Probe,
                "InvalidProbeSQL: Mode::Probe requires SHOW TABLES; or DESCRIBE <table>;"
                    .to_string(),
                None,
            ),
            Ok(Some(NormalizedProbeCommand::ShowTables)) => {
                let schemas = match self.backend.discover_schemas_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        )
                    }
                };
                self.catalog_discovered = true;
                self.task.db_reads_executed += 1;
                let (columns, rows) = format_show_tables_rows(&schemas);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.steward_auth,
                )
            }
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl))) => {
                let schemas = match self.backend.discover_schemas_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        )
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
                self.probed_table_names.insert(probed_tbl);
                self.task.db_reads_executed += 1;
                let (columns, rows) = format_describe_table_rows(schema);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.steward_auth,
                )
            }
        }
    }
}
