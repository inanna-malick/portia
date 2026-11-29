//! Step-disposition classification, typed turn dispatch, and `Mode::Probe`
//! (`SHOW TABLES;` / `DESCRIBE <table>;`) execution for [`LiveSqlSessionDriver`].

use super::LiveSqlSessionDriver;
use crate::engine::NormalizedProbeCommand;
use crate::session::ask_protocol::{AskInteractionMode, CoroutineStepEffect};
use crate::session::observation::{
    allocate_unique_json_column_keys, render_describe_tables_ddl_sketch,
    render_show_tables_catalog_sql_paged, strip_markdown_code_fence, DriverObservation,
    DESCRIBE_BODY_BYTES, format_ddl_ident,
};
use crate::{
    format_describe_table_rows, format_show_tables_rows,
    parse_normalized_probe_command_typed_for_dialect,
};
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, ResultWireCommit, SessionWritePolicy};
use std::collections::BTreeSet;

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
            TypedTurnAction::SubmitResult {
                payload,
                row_source,
            } => {
                let wire = match row_source {
                    portia_core::ResultRowSource::ReturnEmpty => format!("RETURN empty\nSummary: {}", payload.summary),
                    portia_core::ResultRowSource::LastReadCursor => format!("RETURN rows\nSummary: {}", payload.summary),
                    portia_core::ResultRowSource::ExplicitRows => serde_json::json!({
                        "rows": payload.rows, "summary": payload.summary,
                    }).to_string(),
                };
                self.execute_turn(Mode::Result, &wire, ask_callback)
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
                let commit = portia_sql_types::ResultPayload::parse_wire_commit(payload);
                if matches!(commit, Ok(ResultWireCommit::ReturnEmpty { .. } | ResultWireCommit::ReturnRows { .. })) {
                    if let Err(error) = self.payload_grammar_spec(mode) {
                        return self.fail_obs(event_id, mode, error.to_string(), None);
                    }
                } else if phase.write_confirm.is_vetoed() {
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
                let (min_rows, max_rows) = phase.result_row_bounds();
                let result = match commit {
                    Ok(ResultWireCommit::Explicit(res)) => res,
                    Ok(ResultWireCommit::ReturnEmpty { summary }) => {
                        if min_rows > 0 {
                            return self.fail_obs(event_id, mode, "Non-empty read requires RETURN rows".into(), None);
                        }
                        portia_sql_types::ResultPayload {
                            verified_sql: self.task.last_read.as_ref().and_then(|read| read.sql.clone()),
                            rows: Vec::new(),
                            summary,
                        }
                    }
                    Ok(ResultWireCommit::ReturnRows { summary }) => {
                        if max_rows == Some(0) {
                            return self.fail_obs(
                                event_id,
                                mode,
                                "RETURN rows requires a prior completed non-empty Mode::Read and no unverified write".into(),
                                None,
                            );
                        }
                        let Some(snapshot) = self
                            .task
                            .last_read
                            .as_ref()
                            .filter(|s| !s.completeness.is_aborted_before_first_row() && !s.rows.is_empty())
                        else {
                            return self.fail_obs(
                                event_id,
                                mode,
                                "RETURN rows requires a prior completed Mode::Read in the current task"
                                    .into(),
                                None,
                            );
                        };
                        let unique_keys = allocate_unique_json_column_keys(&snapshot.columns);
                        let mut materialized = Vec::with_capacity(snapshot.rows.len());
                        for raw_row in &snapshot.rows {
                            let mut cells = Vec::with_capacity(unique_keys.len());
                            for (key, val) in unique_keys.iter().zip(raw_row.iter()) {
                                let scalar =
                                    match portia_sql_types::SqlScalar::try_from(val.clone()) {
                                        Ok(s) => s,
                                        Err(e) => {
                                            return self.fail_obs(
                                                event_id,
                                                mode,
                                                e.to_string(),
                                                None,
                                            )
                                        }
                                    };
                                cells.push((key.clone(), scalar));
                            }
                            match portia_sql_types::ResultRowObject::try_from(cells) {
                                Ok(obj) => materialized.push(obj),
                                Err(e) => {
                                    return self.fail_obs(event_id, mode, e.to_string(), None)
                                }
                            }
                        }
                        portia_sql_types::ResultPayload {
                            verified_sql: snapshot.sql.clone(),
                            rows: materialized,
                            summary,
                        }
                    }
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
                .with_resolved_result(Some(result))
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
        if self.task.write_confirm.is_vetoed() && !self.with_epistemic_cartridge(|cart| cart.probe_available()).unwrap_or(false) {
            return self.fail_obs(event_id, Mode::Probe, "Mode::Probe is sealed by operator veto".into(), None);
        }
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        let observation = match parse_normalized_probe_command_typed_for_dialect(sql, dialect) {
            Err(probe_err) => self.fail_obs(event_id, Mode::Probe, probe_err.to_string(), None),
            Ok(None) => self.fail_obs(
                event_id,
                Mode::Probe,
                "InvalidProbeSQL: Mode::Probe requires SHOW TABLES; or DESCRIBE <table>;"
                    .to_string(),
                None,
            ),
            Ok(Some(NormalizedProbeCommand::ShowTables { like_pattern, limit, offset })) => {
                let schemas = match self.inspect_schema() {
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
                let (catalog_sql, names, _) = match render_show_tables_catalog_sql_paged(&schemas, like_pattern.as_deref(), limit, offset) {
                    Ok(page) => page,
                    Err(message) => return self.fail_obs(event_id, Mode::Probe, message.into(), None),
                };
                self.catalog_discovered = true;
                self.task.task_probes_executed += 1;
                self.task.ask_nudged_since_last_db_step = false;
                self.surfaced_table_names.extend(names.iter().map(|name| crate::TableName::for_dialect(name, dialect)));
                let (columns, rows) = format_show_tables_rows(names);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.write_confirm,
                )
                .with_probe_wire_sql(Some(catalog_sql))
            }
            Ok(Some(NormalizedProbeCommand::DescribeTables(tbls))) => {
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
                let mut seen_keys = BTreeSet::new();
                let mut target_schemas = Vec::with_capacity(tbls.len());
                for tbl in &tbls {
                    let target_key = self.dialect_table_name(tbl);
                    let Some(schema) = schemas
                        .iter()
                        .find(|s| self.dialect_table_name(&s.table_name) == target_key)
                    else {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("GrammarTrieValidationError: Unknown table `{tbl}` in DESCRIBE"),
                            None,
                        );
                    };
                    if seen_keys.insert(target_key) {
                        target_schemas.push(schema);
                    }
                }
                let (ddl_sql, emitted) = render_describe_tables_ddl_sketch(
                    Some(&self.backend), &target_schemas, DESCRIBE_BODY_BYTES,
                );
                if emitted == 0 {
                    let name = format_ddl_ident(&target_schemas[0].table_name);
                    let label: String = name.chars().take(128).collect();
                    let suffix = if label.len() < name.len() { "…" } else { "" };
                    return self.fail_obs(event_id, Mode::Probe, format!("DESCRIBE {label}{suffix} exceeds the batch wire byte budget"), None);
                }
                target_schemas.truncate(emitted);
                self.catalog_discovered = true;
                let mut any_newly_probed = false;
                for schema in &target_schemas {
                    let probed_tbl = self.dialect_table_name(schema.table_name.clone());
                    self.surfaced_table_names.insert(probed_tbl.clone());
                    if self.probed_table_names.insert(probed_tbl) {
                        any_newly_probed = true;
                    }
                }
                if any_newly_probed {
                    self.task.rejected_writes_at_version = None;
                    self.task.nonverify_reads_at_version = None;
                }
                self.task.task_probes_executed += 1;
                self.task.ask_nudged_since_last_db_step = false;
                if target_schemas.len() == 1 {
                    let schema = target_schemas[0];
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
                    .with_probe_wire_sql(Some(ddl_sql))
                } else {
                    let mut all_rows = Vec::new();
                    let mut merged = crate::schema::TableSchema::new(
                        target_schemas[0].table_name.clone(),
                        Vec::new(),
                    );
                    for schema in &target_schemas {
                        let (_cols, rows) = format_describe_table_rows(schema);
                        for mut r in rows {
                            r.insert(
                                0,
                                serde_json::Value::String(schema.table_name.clone()),
                            );
                            all_rows.push(r);
                        }
                        merged.foreign_keys.extend(schema.foreign_keys.iter().cloned());
                        merged.referenced_by.extend(schema.referenced_by.iter().cloned());
                        merged.check_constraints.extend(schema.check_constraints.iter().cloned());
                        merged.unique_constraints.extend(schema.unique_constraints.iter().cloned());
                        merged.triggers.extend(schema.triggers.iter().cloned());
                    }
                    let cols = vec![
                        "table_name".into(),
                        "cid".into(),
                        "name".into(),
                        "type".into(),
                        "notnull".into(),
                        "pk".into(),
                        "has_default".into(),
                    ];
                    DriverObservation::ok_probe(
                        event_id,
                        self.db_version,
                        self.table_versions.clone(),
                        cols,
                        all_rows,
                        self.task.write_confirm,
                    )
                    .with_probed_schema_metadata(&merged)
                    .with_probe_wire_sql(Some(ddl_sql))
                }
            }
        };
        self.with_session_facts(observation)
    }
}
