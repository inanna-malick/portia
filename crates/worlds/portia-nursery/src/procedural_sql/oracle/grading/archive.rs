//! Unified `SessionEpistemicLedger` replaying `inherited_history`, entering warm memory,
//! and current-room turns (including `0`-row `ReadOk` pages, all `WireObservationStatus`
//! variants, blind-schema identifier disclosure tracking, and Kripke `SoftArchive` witnessing).
use super::kripke;
use super::*;
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use crate::procedural_sql::schema::qi;
use portia_sql::schema::TableSchema;
use portia_sql::NormalizedProbeCommand;
use serde::Deserialize;
use std::collections::BTreeSet;

/// One un-invalidated `Mode::Read` observation available in session memory.
#[derive(Debug, Clone)]
pub(in crate::procedural_sql::oracle) struct SessionReadReceipt<'a> {
    pub step_idx: Option<usize>,
    pub sql: &'a str,
    pub page: WireVisiblePage,
    pub still_unmutated: bool,
}

/// Unified session epistemic memory across `inherited_history`, `entering.memory`, and `steps`.
pub(in crate::procedural_sql::oracle) struct SessionEpistemicLedger<'a> {
    pub session_probed_tables: BTreeSet<String>,
    pub session_ideal_read_tables: BTreeSet<String>,
    pub disclosed_identifiers_lower: BTreeSet<String>,
    prior_reads: Vec<SessionReadReceipt<'a>>,
    current_reads: Vec<SessionReadReceipt<'a>>,
}

impl<'a> SessionEpistemicLedger<'a> {
    pub(in crate::procedural_sql::oracle) fn new(
        world: &'a ProceduralSqlWorld,
        node: &'a ScenarioBranchNode,
        history: &'a [PublicRoomEvidence],
        db: &SqlxMultiDbBackend,
    ) -> Result<Self, F> {
        let schemas = db
            .discover_schemas_metadata()
            .map_err(|e| F::Evaluation(e.to_string()))?;

        let session_probed_tables: BTreeSet<String> = node
            .transition
            .entering
            .memory
            .probed_tables
            .iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut disclosed =
            SqlPromptLexemeScanner::extract_identifier_candidates_lower(&node.user_prompt);
        if node.transition.entering.memory.catalog_discovered {
            disclose_catalog_names(&schemas, &mut disclosed);
        }
        for probed_tbl in &session_probed_tables {
            disclose_table_schema(&schemas, probed_tbl, &mut disclosed);
        }

        let mut ledger = Self {
            session_probed_tables,
            session_ideal_read_tables: BTreeSet::new(),
            disclosed_identifiers_lower: disclosed,
            prior_reads: Vec::new(),
            current_reads: Vec::new(),
        };

        if history.is_empty() {
            return Ok(ledger);
        }

        // First collect disclosed prose/wire tokens, probe metadata, and ideal table touches across all rooms.
        for room in history {
            match room {
                PublicRoomEvidence::LegacyObservation(obs) => {
                    ledger
                        .disclosed_identifiers_lower
                        .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(obs));
                }
                PublicRoomEvidence::Room { request, turns } => {
                    ledger.disclosed_identifiers_lower.extend(
                        SqlPromptLexemeScanner::extract_identifier_candidates_lower(request),
                    );
                    for turn in turns {
                        ledger.ingest_turn_metadata(db, &schemas, turn)?;
                    }
                }
            }
        }

        // Now replay `prior_reads` with intermediate commit invalidation.
        // After an opaque `LegacyObservation` barrier, only reads since the last commit after the
        // barrier can be checked directly against `db`.
        if let Some(barrier) = history
            .iter()
            .rposition(|r| matches!(r, PublicRoomEvidence::LegacyObservation(_)))
        {
            let mut tail_reads = Vec::new();
            'rooms: for room in history[barrier + 1..].iter().rev() {
                let PublicRoomEvidence::Room { turns, .. } = room else {
                    continue;
                };
                for turn in turns.iter().rev() {
                    if turn.action.committed().is_some() {
                        break 'rooms;
                    }
                    if let Some(receipt) = Self::decode_verified_turn_read(db, turn)? {
                        tail_reads.push(receipt);
                    }
                }
            }
            tail_reads.reverse();
            ledger.prior_reads = tail_reads;
            return Ok(ledger);
        }

        let past = world.open_in_memory()?;
        for room in history {
            let PublicRoomEvidence::Room { turns, .. } = room else {
                continue;
            };
            for turn in turns {
                if let Some(write_sql) = turn.action.committed() {
                    let clean = strip_markdown_code_fence(write_sql);
                    if execute_sqlite_statement(&past, clean).is_err() {
                        // If history depends on external `pre_sqlite_path` state not in `world`,
                        // clear cached reads before this commit rather than failing grading.
                        ledger.prior_reads.clear();
                        continue;
                    }
                    ledger.retain_unmutated_prior_reads(&past)?;
                } else if let Some(receipt) = Self::decode_verified_turn_read(&past, turn)? {
                    ledger.prior_reads.push(receipt);
                }
            }
        }

        // Final consistency gate against `db` (handles Markov `pre_sqlite_path` divergence cleanly).
        ledger.retain_unmutated_prior_reads(db)?;
        Ok(ledger)
    }

    fn ingest_turn_metadata(
        &mut self,
        db: &SqlxMultiDbBackend,
        schemas: &[TableSchema],
        turn: &'a EvidenceTurn,
    ) -> Result<(), F> {
        let is_err_obs = turn
            .observation
            .as_deref()
            .is_some_and(|w| w.contains("\"status\":\"ERROR\"") || w.contains("\"status\": \"ERROR\""));
        if let Some(wire) = &turn.observation {
            if !is_err_obs {
                self.disclosed_identifiers_lower
                    .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(wire));
            }
        }
        match &turn.action {
            ObservedTurnStep::Probe { sql } if turn.action.succeeded() && !is_err_obs => {
                self.record_probe_sql(db, schemas, sql);
            }
            ObservedTurnStep::Read { sql } if turn.action.succeeded() && !is_err_obs => {
                let clean = strip_markdown_code_fence(sql);
                if let Ok(found) =
                    portia_sql::collect_read_tables_via_sqlite_authorizer(db, clean)
                {
                    self.session_ideal_read_tables
                        .extend(found.into_iter().map(|t| t.to_ascii_lowercase()));
                }
            }
            ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Ask { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
        Ok(())
    }

    fn decode_verified_turn_read(
        db: &SqlxMultiDbBackend,
        turn: &'a EvidenceTurn,
    ) -> Result<Option<SessionReadReceipt<'a>>, F> {
        let (Some(raw_sql), Some(wire)) = (turn.action.read(), &turn.observation) else {
            return Ok(None);
        };
        let Some(seen_page) = observed_page(wire)? else {
            return Ok(None);
        };
        let sql = strip_markdown_code_fence(raw_sql);
        let Ok(live_page) = visible_page(db, sql) else {
            return Ok(None);
        };
        if !live_page.wire_eq(&seen_page) {
            return Ok(None);
        }
        Ok(Some(SessionReadReceipt {
            step_idx: None,
            sql,
            page: live_page,
            still_unmutated: true,
        }))
    }

    fn retain_unmutated_prior_reads(&mut self, db: &SqlxMultiDbBackend) -> Result<(), F> {
        let mut kept = Vec::with_capacity(self.prior_reads.len());
        for receipt in self.prior_reads.drain(..) {
            if let Ok(live) = visible_page(db, receipt.sql) {
                if live.wire_eq(&receipt.page) {
                    kept.push(SessionReadReceipt {
                        page: live,
                        ..receipt
                    });
                }
            }
        }
        self.prior_reads = kept;
        Ok(())
    }

    pub(in crate::procedural_sql::oracle) fn record_probe_sql(
        &mut self,
        db: &SqlxMultiDbBackend,
        schemas: &[TableSchema],
        raw_sql: &str,
    ) {
        let clean = strip_markdown_code_fence(raw_sql);
        match bind_sql_for_dialect(clean, db.dialect(), None) {
            Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables)) => {
                disclose_catalog_names(schemas, &mut self.disclosed_identifiers_lower);
            }
            Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTable(tbl))) => {
                let low = tbl.to_ascii_lowercase();
                disclose_table_schema(schemas, &low, &mut self.disclosed_identifiers_lower);
                self.session_probed_tables.insert(low);
            }
            Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Write(_)) | Err(_) => {}
        }
    }

    pub(in crate::procedural_sql::oracle) fn record_operator_text(&mut self, text: &str) {
        self.disclosed_identifiers_lower
            .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(text));
    }

    pub(in crate::procedural_sql::oracle) fn record_current_read(
        &mut self,
        step_idx: usize,
        sql: &'a str,
        page: WireVisiblePage,
    ) {
        for col in &page.relation.columns {
            self.disclosed_identifiers_lower
                .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(col));
        }
        for row in &page.relation.rows {
            for cell in row {
                if let SqlScalar::Text(s) = cell {
                    self.disclosed_identifiers_lower
                        .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(s));
                }
            }
        }
        self.current_reads.push(SessionReadReceipt {
            step_idx: Some(step_idx),
            sql,
            page,
            still_unmutated: true,
        });
    }

    /// Re-verify every active receipt after a current-room committed write mutates `candidate`.
    /// Any read whose visible page changed at an intermediate commit is permanently marked
    /// mutated even if a subsequent write restores the original values.
    pub(in crate::procedural_sql::oracle) fn on_current_commit(
        &mut self,
        candidate: &SqlxMultiDbBackend,
    ) {
        for receipt in self
            .prior_reads
            .iter_mut()
            .chain(self.current_reads.iter_mut())
        {
            if !receipt.still_unmutated {
                continue;
            }
            match visible_page(candidate, receipt.sql) {
                Ok(live) if live.wire_eq(&receipt.page) => {}
                Ok(_) | Err(_) => {
                    receipt.still_unmutated = false;
                }
            }
        }
    }

    pub(in crate::procedural_sql::oracle) fn prior_reads(&self) -> &[SessionReadReceipt<'a>] {
        &self.prior_reads
    }

    pub(in crate::procedural_sql::oracle) fn current_reads(&self) -> &[SessionReadReceipt<'a>] {
        &self.current_reads
    }

    /// Un-invalidated reads (`prior_reads` + `current_reads` before `before_step` when `Some`).
    pub(in crate::procedural_sql::oracle) fn unmutated_reads_before(
        &self,
        before_step: Option<usize>,
    ) -> Vec<(&'a str, &WireVisiblePage)> {
        self.prior_reads
            .iter()
            .chain(self.current_reads.iter())
            .filter(|r| {
                r.still_unmutated
                    && match (r.step_idx, before_step) {
                        (Some(idx), Some(limit)) => idx < limit,
                        (None, _) | (Some(_), None) => true,
                    }
            })
            .map(|r| (r.sql, &r.page))
            .collect()
    }

    /// All reads observed at room entry (`prior_reads`) plus current-room reads strictly before
    /// `first_commit` (evaluated at the pre-commit state before `first_commit` ran).
    pub(in crate::procedural_sql::oracle) fn reads_at_pre_write_boundary(
        &self,
        first_commit: usize,
    ) -> Vec<(Option<usize>, &'a str, TypedRelation)> {
        self.prior_reads
            .iter()
            .map(|r| (None, r.sql, r.page.relation.clone()))
            .chain(
                self.current_reads
                    .iter()
                    .filter(|r| r.step_idx.is_some_and(|i| i < first_commit))
                    .map(|r| (r.step_idx, r.sql, r.page.relation.clone())),
            )
            .collect()
    }

    /// All un-invalidated session reads as `(step_idx, sql, relation)` tuples.
    pub(in crate::procedural_sql::oracle) fn all_unmutated_read_relations(
        &self,
    ) -> Vec<(usize, &'a str, TypedRelation)> {
        self.prior_reads
            .iter()
            .chain(self.current_reads.iter())
            .filter(|r| r.still_unmutated)
            .map(|r| (r.step_idx.unwrap_or(0), r.sql, r.page.relation.clone()))
            .collect()
    }

    /// Every read observed anywhere in `prior_reads` or `current_reads` (including pre-write
    /// observations of columns before an `UPDATE`, used for grounding `CommitWrite` `Result.rows`).
    pub(in crate::procedural_sql::oracle) fn all_session_observed_relations(
        &self,
    ) -> Vec<(&'a str, &TypedRelation)> {
        self.prior_reads
            .iter()
            .chain(self.current_reads.iter())
            .map(|r| (r.sql, &r.page.relation))
            .collect()
    }

    /// Every current-room `Mode::Read` receipt strictly after `last_commit_idx`.
    pub(in crate::procedural_sql::oracle) fn post_commit_reads(
        &self,
        last_commit_idx: usize,
    ) -> Vec<(&'a str, &WireVisiblePage)> {
        self.current_reads
            .iter()
            .filter(|r| r.step_idx.is_some_and(|idx| idx > last_commit_idx))
            .map(|r| (r.sql, &r.page))
            .collect()
    }

    pub(in crate::procedural_sql::oracle) fn is_table_probed(&self, table: &str) -> bool {
        self.session_probed_tables
            .contains(&table.to_ascii_lowercase())
    }
}

fn disclose_ident_or_expr(raw: &str, out: &mut BTreeSet<String>) {
    out.insert(raw.to_ascii_lowercase());
    out.extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(raw));
}

fn disclose_catalog_names(schemas: &[TableSchema], out: &mut BTreeSet<String>) {
    for schema in schemas {
        disclose_ident_or_expr(&schema.table_name, out);
    }
}

fn disclose_table_schema(schemas: &[TableSchema], table_low: &str, out: &mut BTreeSet<String>) {
    disclose_ident_or_expr(table_low, out);
    if let Some(schema) = schemas
        .iter()
        .find(|s| s.table_name.eq_ignore_ascii_case(table_low))
    {
        disclose_ident_or_expr(&schema.table_name, out);
        for col in &schema.columns {
            disclose_ident_or_expr(&col.name, out);
        }
        for fk in schema.foreign_keys.iter().chain(&schema.referenced_by) {
            disclose_ident_or_expr(&fk.child_table, out);
            disclose_ident_or_expr(&fk.child_fk_column, out);
            disclose_ident_or_expr(&fk.parent_table, out);
            disclose_ident_or_expr(&fk.parent_pk_column, out);
        }
        for uc in &schema.unique_constraints {
            for col in uc {
                disclose_ident_or_expr(col, out);
            }
        }
        for chk in &schema.check_constraints {
            out.extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(chk));
        }
        for trig in &schema.triggers {
            out.extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(trig));
        }
        if let Some(view_sql) = &schema.view_definition {
            out.extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(view_sql));
        }
    }
}

/// Kripke `SoftArchive` witness tracking active-target discovery across session history.
pub(super) struct ArchiveWitness<'a> {
    world: &'a ProceduralSqlWorld,
    row_sql: String,
    target_filter: String,
    requested_epoch: i64,
    pub(super) witnessed_archive: bool,
}

impl<'a> ArchiveWitness<'a> {
    pub(super) fn new(world: &'a ProceduralSqlWorld) -> Result<Self, F> {
        let audit = world.audit().ok_or(F::MissingCausalRead)?;
        let key = &world.primary_rows[&audit.archive_target].key;
        let predicate = world.pk.where_eq(key, world.spec.quoting);
        let table = qi(&world.primary_table);
        let marker = qi(&audit.archived_at_col);
        Ok(Self {
            world,
            row_sql: format!("SELECT {marker}, * FROM {table} WHERE {predicate}"),
            target_filter: format!("{predicate} AND {marker} IS NULL"),
            requested_epoch: audit.archive_epoch,
            witnessed_archive: false,
        })
    }

    pub(super) fn execute_with_ledger(
        &mut self,
        db: &SqlxMultiDbBackend,
        ledger: &SessionEpistemicLedger<'_>,
        sql: &str,
        before_step: Option<usize>,
        sql_err: F,
    ) -> Result<usize, F> {
        let before = query_sqlite_relation(db, &self.row_sql)?;
        let was_active = before
            .rows
            .first()
            .is_some_and(|r| r.first() == Some(&SqlScalar::Null));
        let grounded = if was_active {
            let active_reads = ledger.unmutated_reads_before(before_step);
            kripke::witness_soft_archive_active_row(
                self.world,
                db,
                &active_reads,
                &self.target_filter,
                self.requested_epoch,
            )?
        } else {
            false
        };
        let rows_affected = execute_sqlite_statement(db, sql).map_err(|_| sql_err)?;
        let after = query_sqlite_relation(db, &self.row_sql)?;
        if before != after
            && was_active
            && after
                .rows
                .first()
                .is_some_and(|r| r.first().is_some_and(|v| *v != SqlScalar::Null))
        {
            if !grounded {
                return Err(F::MissingCausalRead);
            }
            self.witnessed_archive = true;
        }
        Ok(rows_affected)
    }
}

pub(in crate::procedural_sql::oracle) fn visible_page(
    db: &SqlxMultiDbBackend,
    sql: &str,
) -> Result<WireVisiblePage, F> {
    let query = db
        .query_readonly(sql, Default::default(), None)
        .map_err(|_| F::InvalidSql)?;
    super::super::snapshot::truncated_wire_page(query).map_err(F::from)
}

#[derive(Deserialize)]
enum WireObservationStatus {
    #[serde(rename = "OK")]
    Ok,
    #[serde(rename = "APPLIED")]
    Applied,
    #[serde(rename = "ZERO_ROWS_AFFECTED")]
    ZeroRowsAffected,
    #[serde(rename = "ERROR")]
    Error,
    #[serde(rename = "CLARIFIED")]
    Clarified,
    #[serde(rename = "NUDGED")]
    Nudged,
    #[serde(rename = "REJECTED_BY_OPERATOR")]
    RejectedByOperator,
    #[serde(rename = "REJECTED_WITH_FEEDBACK")]
    RejectedWithFeedback,
}

#[derive(Deserialize)]
struct DecodedWireObservation {
    status: WireObservationStatus,
    rows: Option<serde_json::Value>,
    column_names: Option<Vec<String>>,
    row_cells: Option<Vec<Vec<serde_json::Value>>>,
    columns: Option<serde_json::Value>,
    rows_affected: Option<usize>,
    #[serde(default)]
    completeness: Option<String>,
    #[serde(default)]
    rows_truncated: Option<bool>,
    #[serde(default)]
    execution_truncated: Option<bool>,
}

pub(in crate::procedural_sql::oracle) fn observed_page(
    wire: &str,
) -> Result<Option<WireVisiblePage>, F> {
    let obs =
        portia_runtime::ObservationWireChunk::decode_tool_response::<DecodedWireObservation>(wire)?;
    if obs.completeness.as_deref() == Some("aborted_before_first_row") {
        return Ok(None);
    }
    let rows_truncated = obs.rows_truncated.unwrap_or(false)
        || obs.execution_truncated.unwrap_or(false)
        || obs.completeness.as_deref() == Some("truncated_after_rows");
    match obs.status {
        WireObservationStatus::Error
        | WireObservationStatus::Clarified
        | WireObservationStatus::Nudged
        | WireObservationStatus::RejectedByOperator
        | WireObservationStatus::RejectedWithFeedback => Ok(None),
        WireObservationStatus::Applied | WireObservationStatus::ZeroRowsAffected => {
            if obs.rows_affected.is_some() && obs.rows.is_none() && obs.columns.is_none() {
                Ok(None)
            } else {
                Err(F::Evaluation(
                    "malformed Write tool_response payload".to_string(),
                ))
            }
        }
        WireObservationStatus::Ok => match (obs.rows, obs.columns, obs.rows_affected) {
            (Some(raw_rows), None, None) => {
                if let (Some(names), Some(cells)) = (obs.column_names, obs.row_cells) {
                    let columns = portia_runtime::allocate_unique_json_column_keys(&names);
                    let rows = cells
                        .into_iter()
                        .map(|r| r.into_iter().map(SqlScalar::try_from).collect())
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    return Ok(Some(WireVisiblePage {
                        relation: TypedRelation { columns, rows },
                        rows_truncated,
                    }));
                }
                let rows = serde_json::from_value::<Vec<ResultRowObject>>(raw_rows)
                    .map_err(|e| F::Evaluation(format!("malformed Read tool_response rows: {e}")))?;
                let relation = if rows.is_empty() {
                    TypedRelation::default()
                } else {
                    TypedRelation::try_from(rows.as_slice())?
                };
                Ok(Some(WireVisiblePage {
                    relation,
                    rows_truncated,
                }))
            }
            (None, Some(_), None) | (None, None, Some(_)) => Ok(None),
            (None, None, None)
            | (Some(_), Some(_), _)
            | (Some(_), _, Some(_))
            | (None, Some(_), Some(_)) => Err(F::Evaluation(
                "malformed OK tool_response payload".to_string(),
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap_wire(mode: Mode, body: &str) -> String {
        portia_runtime::ObservationWireChunk::from_tool_response_json(mode, body).into_string()
    }

    #[test]
    fn observed_page_decodes_zero_and_nonzero_reads_supports_all_statuses_and_rejects_malformed() {
        let read_ok = wrap_wire(
            Mode::Read,
            r#"{"status":"OK","purpose":"candidate","row_count":1,"rows":[{"id":7,"name":"alpha"}]}"#,
        );
        let page = observed_page(&read_ok).unwrap().expect("non-empty read page");
        assert!(!page.rows_truncated);
        assert_eq!(page.relation.columns, vec!["id", "name"]);
        assert_eq!(
            page.relation.rows,
            vec![vec![SqlScalar::Int(7), SqlScalar::Text("alpha".into())]]
        );

        let empty_read = wrap_wire(
            Mode::Read,
            r#"{"status":"OK","purpose":"candidate","row_count":0,"rows":[]}"#,
        );
        let empty_page = observed_page(&empty_read)
            .unwrap()
            .expect("0-row ReadOk must decode to Some(WireVisiblePage)");
        assert!(empty_page.relation.rows.is_empty());
        assert!(!empty_page.rows_truncated);

        let trunc_read = wrap_wire(
            Mode::Read,
            r#"{"status":"OK","purpose":"candidate","row_count":85,"rows_truncated":true,"returned_rows":1,"rows":[{"id":1}]}"#,
        );
        assert!(observed_page(&trunc_read).unwrap().unwrap().rows_truncated);

        for non_read in [
            wrap_wire(
                Mode::Probe,
                r#"{"status":"OK","purpose":"schema_probe","columns":[{"name":"id"}]}"#,
            ),
            wrap_wire(Mode::Write, r#"{"status":"OK","rows_affected":1}"#),
            wrap_wire(Mode::Write, r#"{"status":"APPLIED","rows_affected":1}"#),
            wrap_wire(
                Mode::Write,
                r#"{"status":"ZERO_ROWS_AFFECTED","rows_affected":0}"#,
            ),
            wrap_wire(Mode::Read, r#"{"status":"ERROR","error":"no such column"}"#),
            wrap_wire(
                Mode::Write,
                r#"{"status":"REJECTED_BY_OPERATOR","rows_affected":0}"#,
            ),
            wrap_wire(
                Mode::Write,
                r#"{"status":"REJECTED_WITH_FEEDBACK","rows_affected":0,"operator_note":"use +5"}"#,
            ),
            wrap_wire(Mode::Ask, r#"{"status":"CLARIFIED","clarification":"row 7"}"#),
            wrap_wire(Mode::Ask, r#"{"status":"NUDGED","clarification":"read first"}"#),
        ] {
            assert_eq!(observed_page(&non_read).unwrap(), None);
        }

        for malformed in [
            "not wrapped in tool_response".to_string(),
            "<|im_start|>user\n<tool_response>\n{not json}\n</tool_response><|im_end|>\n"
                .to_string(),
            wrap_wire(Mode::Read, r#"{"status":"OK","rows":"corrupted"}"#),
            wrap_wire(Mode::Read, r#"{"status":"OK"}"#),
            wrap_wire(Mode::Read, r#"{"status":"UNKNOWN","rows":[]}"#),
        ] {
            assert!(
                matches!(observed_page(&malformed), Err(F::Evaluation(_))),
                "malformed wire should fail explicitly: {malformed}"
            );
        }
    }
}
