//! Session evidence reconstructed from recorded turns and checked against the issuing database.
use super::*;
use crate::procedural_sql::prompt_contract::SqlPromptLexemeScanner;
use portia_sql::schema::TableSchema;
use portia_sql::NormalizedProbeCommand;
use std::collections::BTreeSet;

/// One un-invalidated `Mode::Read` observation available in session memory.
#[derive(Debug, Clone)]
pub(in crate::procedural_sql::oracle) struct SessionReadReceipt<'a> {
    pub step_idx: Option<usize>,
    pub history_coordinate: Option<(usize, usize)>,
    pub sql: &'a str,
    pub page: WireVisiblePage,
    pub still_unmutated: bool,
}

/// Unified session epistemic memory across `inherited_history`, `entering.memory`, and `steps`.
#[derive(Clone, Default)]
pub(in crate::procedural_sql::oracle) struct SessionEpistemicLedger<'a> {
    pub session_probed_tables: BTreeSet<String>,
    pub disclosed_identifiers_lower: BTreeSet<String>,
    prior_reads: Vec<SessionReadReceipt<'a>>,
    historical_reads: Vec<SessionReadReceipt<'a>>,
    current_reads: Vec<SessionReadReceipt<'a>>,
    cursor: Option<usize>,
    current_epoch_start: usize,
    pub(super) covered_slice_directive_at: Option<usize>,
}

impl<'a> SessionEpistemicLedger<'a> {
    #[cfg(test)]
    pub(in crate::procedural_sql::oracle) fn new(
        world: &'a ProceduralSqlWorld,
        node: &'a ScenarioBranchNode,
        history: &'a [PublicRoomEvidence],
        db: &SqlxMultiDbBackend,
    ) -> Result<Self, F> {
        Self::new_with_ancestry(world, node, history, db, None)
    }

    pub(in crate::procedural_sql::oracle) fn new_with_ancestry(
        world: &'a ProceduralSqlWorld, node: &'a ScenarioBranchNode,
        history: &'a [PublicRoomEvidence], db: &SqlxMultiDbBackend,
        ancestors: Option<&[&ScenarioBranchNode]>,
    ) -> Result<Self, F> {
        Self::new_on_seed(world, node, history, db, ancestors, None)
    }

    pub(in crate::procedural_sql::oracle) fn new_on_seed(
        world: &'a ProceduralSqlWorld, node: &'a ScenarioBranchNode,
        history: &'a [PublicRoomEvidence], db: &SqlxMultiDbBackend,
        ancestors: Option<&[&ScenarioBranchNode]>,
        seed: Option<&FrozenRoom>,
    ) -> Result<Self, F> {
        if let Some(path) = ancestors {
            if path.len() != node.depth()
                || path.iter().copied().chain(std::iter::once(node)).enumerate().any(|(i, room)|
                    room.depth() != i || room.parent_node_id() != i.checked_sub(1).map(|previous| path[previous].node_id()))
            {
                return Err(F::Evaluation("registered rooms do not form the target's ancestry".into()));
            }
        }
        if let Some(path) = ancestors {
            if path.len() != history.len() {
                return Err(F::Evaluation("recorded history lacks a structured room for every registered ancestor".into()));
            }
        }
        let schemas = db
            .discover_schemas_metadata()
            .map_err(|e| F::Evaluation(e.to_string()))?;

        let has_ancestor_probes = history.iter().any(|room|
            room.turns.iter().any(|turn| matches!(turn.action, ObservedTurnStep::Probe { .. })));
        let session_probed_tables: BTreeSet<String> = node
            .transition
            .entering
            .memory
            .probed_tables
            .iter()
            .filter(|_| !has_ancestor_probes)
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut disclosed =
            SqlPromptLexemeScanner::extract_identifier_candidates_lower(&node.user_prompt);
        let synthesize_catalog = !has_ancestor_probes && node.transition.entering.memory.catalog_discovered;
        for probed_tbl in &session_probed_tables {
            disclose_table_schema(&schemas, probed_tbl, &mut disclosed);
        }

        let mut ledger = Self {
            session_probed_tables,
            disclosed_identifiers_lower: disclosed,
            prior_reads: Vec::new(),
            historical_reads: Vec::new(),
            current_reads: Vec::new(),
            cursor: None,
            current_epoch_start: 0,
            covered_slice_directive_at: None,
        };

        let has_commit = history.iter().any(|room|
            room.turns.iter().any(|turn| turn.action.committed().is_some()));
        let past = (has_commit || ancestors.is_some_and(|path| !path.is_empty())).then(|| historical_backend(world, db, seed)).transpose()?;
        for (room_index, room) in history.iter().enumerate() {
            if let (Some(path), Some(shadow)) = (ancestors, &past) {
                if crate::procedural_sql::oracle::commit_turn_events(shadow, path[room_index])? {
                    ledger.retain_unmutated_prior_reads(shadow)?;
                }
            }
            ledger.disclosed_identifiers_lower.extend(
                SqlPromptLexemeScanner::extract_identifier_candidates_lower(&room.request),
            );
            let mut task_start = ledger.prior_reads.len();
            for (step, turn) in room.turns.iter().enumerate() {
                let shadow = past.as_ref().unwrap_or(db);
                ledger.ingest_turn_metadata(shadow, &schemas, turn)?;
                if let Some(sql) = turn.action.committed() {
                    let sql = strip_markdown_code_fence(sql);
                    if ancestors.is_some() {
                        let BoundSqlStatement::Write(write) = bind_sql_for_dialect(sql, shadow.dialect(), Some(&schemas))
                            .map_err(|err| F::Evaluation(err.to_string()))? else {
                            return Err(F::Evaluation(format!("ancestor {room_index} committed action is not DML")));
                        };
                        let Some(Ok(portia_sql::session::ParsedSqlToolResponse::WriteOk { verb, rows_affected, applied })) =
                            turn.observation.as_deref().map(portia_sql::session::parse_sql_tool_response_wire) else {
                            return Err(F::Evaluation(format!("ancestor {room_index} commit lacks a matching write receipt")));
                        };
                        if (verb != "WRITE" && verb != write.op.as_str()) || applied != (rows_affected > 0)
                            || execute_statement(shadow, sql)? != rows_affected {
                            return Err(F::Evaluation(format!("ancestor {room_index} write differs from its recorded result")));
                        }
                        ledger.retain_unmutated_prior_reads(shadow)?;
                    } else if execute_statement(shadow, sql).is_err() {
                        ledger.prior_reads.clear();
                    } else {
                        ledger.retain_unmutated_prior_reads(shadow)?;
                    }
                    task_start = ledger.prior_reads.len();

                } else if let Some(mut receipt) = Self::verify_read_at(shadow, turn,
                    &ledger.prior_reads[task_start..], node.node_id(), Some(room_index), step)? {
                    receipt.history_coordinate = Some((room_index, step));
                    ledger.record_read_identifiers(&receipt.page);
                    ledger.prior_reads.push(receipt);
                }
            }
        }

        if synthesize_catalog {
            if let Ok((page, _, _)) = portia_sql::session::render_show_tables_catalog_sql_paged(&schemas, None, None, None) {
                disclose_catalog_names(portia_sql::session::witnessed_catalog_entries(&page, &schemas), &mut ledger.disclosed_identifiers_lower);
            }
        }
        // Final consistency gate against `db` (handles Markov `pre_state` divergence cleanly).
        if past.is_some() { ledger.retain_unmutated_prior_reads(db)?; }
        Ok(ledger)
    }

    pub(super) fn ingest_turn_metadata(
        &mut self,
        db: &SqlxMultiDbBackend,
        schemas: &[TableSchema],
        turn: &'a EvidenceTurn,
    ) -> Result<(), F> {
        let is_err_obs = turn.observation.as_deref().is_some_and(|w| {
            matches!(
                portia_sql::session::parse_sql_tool_response_wire(w),
                Ok(portia_sql::session::ParsedSqlToolResponse::Error { .. })
            )
        });
        self.record_operator_reply(turn);
        match &turn.action {
            ObservedTurnStep::Probe { sql } if turn.action.succeeded() && !is_err_obs => {
                if let Some(Ok(portia_sql::session::ParsedSqlToolResponse::ProbeOk { ddl_or_catalog })) =
                    turn.observation.as_deref().map(portia_sql::session::parse_sql_tool_response_wire)
                {
                    if ddl_or_catalog.is_empty() {
                        if let Some(wire) = turn.observation.as_deref().filter(|wire|
                            portia_core::ObservationWireChunk::extract_tool_response_body(wire).is_ok_and(|body| body.trim_start().starts_with('{'))) {
                            self.disclosed_identifiers_lower
                                .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(wire));
                        }
                    } else {
                        self.record_probe_sql(db, schemas, sql, Some(&ddl_or_catalog));
                    }
                }
            }
            ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Ask { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
        Ok(())
    }

    pub(super) fn decode_verified_turn_read(
        db: &SqlxMultiDbBackend,
        turn: &'a EvidenceTurn,
        earlier: &[SessionReadReceipt<'a>],
    ) -> Result<Option<SessionReadReceipt<'a>>, F> {
        let (Some(raw_sql), Some(wire)) = (turn.action.read(), &turn.observation) else {
            return Ok(None);
        };
        let Some((seen_page, repeated)) = observed_read(wire)? else {
            return Ok(None);
        };
        let sql = strip_markdown_code_fence(raw_sql);
        let query = db.query_readonly(sql, portia_sql::SqlExecutionBudget::default().into(), None)
            .map_err(|err| F::Evaluation(format!("shadow read failed: {err}")))?;
        use super::super::snapshot::{project_wire_page_from_raw, truncated_wire_page};
        let live_page = truncated_wire_page(&query)?;
        let page = if !repeated && live_page.as_ref().is_some_and(|page| page.wire_eq(&seen_page)) {
            seen_page
        } else {
            let complete = query.limit_hit.is_none();
            let prior_row_count = query.rows.len();
            let prefix_len = seen_page.relation.rows.len();
            let matching_prefix = !repeated && seen_page.rows_truncated && prefix_len > 0
                && (prefix_len < prior_row_count || (!complete && prefix_len == prior_row_count))
                && project_wire_page_from_raw(&query.columns,
                    &query.rows[..prefix_len], true, query.null_elimination)?.is_some_and(|page| page.wire_eq(&seen_page));
            let mut preview = DriverObservation::ok_read("oracle", 0, Default::default(), query.columns, query.rows, None, Default::default());
            preview.null_elimination = Some(query.null_elimination);
            preview.repeated_read = Some(Box::new(portia_sql::session::observation::RepeatedRead {
                prior_row_count, unread_probed_tables: Vec::new(),
            }));
            let preview_wire = format_observation_wire_chunk(&preview)?;
            let repeat_matches = complete && observed_read(&preview_wire)?.is_some_and(|(page, marked)| {
                marked == repeated && page.wire_eq(&seen_page) && same_repeat_preview(wire, &preview_wire, marked)
            });
            if repeat_matches {
                earlier.iter().rev().find(|receipt| receipt.still_unmutated && receipt.sql == sql && Some(&receipt.page) == live_page.as_ref())
                    .ok_or_else(|| F::Evaluation("repeat preview has no matching prior receipt".into()))?.page.clone()
            } else if matching_prefix {
                seen_page
            } else {
                return Err(F::Evaluation("recorded read page differs from shadow projection".into()));
            }
        };
        Ok(Some(SessionReadReceipt {
            step_idx: None,
            history_coordinate: None,
            sql,
            page,
            still_unmutated: true,
        }))
    }

    fn verify_read_at(db: &SqlxMultiDbBackend, turn: &'a EvidenceTurn, earlier: &[SessionReadReceipt<'a>],
        node: usize, history_room: Option<usize>, index: usize) -> Result<Option<SessionReadReceipt<'a>>, F> {
        if turn.action.read().is_none() { return Ok(None); }
        let reason = match Self::decode_verified_turn_read(db, turn, earlier) {
            Ok(Some(receipt)) => return Ok(Some(receipt)),
            Ok(None) if turn.observation.is_none() => "missing read reply".into(),
            Ok(None) => "aborted or non-read reply".into(),
            Err(failure) => format!("{failure:?}"),
        };
        let room = history_room.map_or_else(|| format!("node {node}"), |room| format!("node {node}, inherited room {room}"));
        eprintln!("nursery replay: {room}, turn {index}: {reason}; no read credit");
        Ok(None)
    }

    pub(super) fn replay_current_read(&mut self, db: &SqlxMultiDbBackend, turn: &'a EvidenceTurn, node: usize, index: usize) -> Result<(), F> {
        if let Some(receipt) = Self::verify_read_at(db, turn, &self.current_reads[self.current_epoch_start..], node, None, index)? {
            self.record_current_read(index, receipt.sql, receipt.page);
        } else if !turn.observation.as_deref().is_some_and(|wire| matches!(portia_sql::session::parse_sql_tool_response_wire(wire),
            Ok(portia_sql::session::ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }))) {
            self.cursor = None;
        }
        Ok(())
    }

    fn retain_unmutated_prior_reads(&mut self, db: &SqlxMultiDbBackend) -> Result<(), F> {
        let mut kept = Vec::with_capacity(self.prior_reads.len());
        for mut receipt in self.prior_reads.drain(..) {
            if visible_page(db, receipt.sql).is_ok_and(|live| live.within_observation(&receipt.page).wire_eq(&receipt.page)) {
                kept.push(receipt);
            } else {
                receipt.still_unmutated = false;
                self.historical_reads.push(receipt);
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
        recorded_body: Option<&str>,
    ) {
        let clean = strip_markdown_code_fence(raw_sql);
        match bind_sql_for_dialect(clean, db.dialect(), None) {
            Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables { like_pattern, limit, offset })) => {
                if let Some(recorded) = recorded_body {
                    if let Some(entries) = portia_sql::session::witnessed_catalog_page(recorded, schemas, like_pattern.as_deref(), limit, offset) {
                        disclose_catalog_names(entries, &mut self.disclosed_identifiers_lower);
                    }
                    return;
                }
                let Ok(catalog) = db.discover_schemas() else { return; };
                let Ok((body, _, _)) = portia_sql::session::render_show_tables_catalog_sql_paged(&catalog, like_pattern.as_deref(), limit, offset) else { return; };
                disclose_catalog_names(portia_sql::session::witnessed_catalog_entries(&body, &catalog), &mut self.disclosed_identifiers_lower);
            }
            Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTables(tbls))) => {
                let mut seen = BTreeSet::new();
                let mut targets = Vec::new();
                for name in tbls {
                    let Some(schema) = schemas.iter().find(|sc| sc.table_name.eq_ignore_ascii_case(&name)) else { return; };
                    if seen.insert(&schema.table_name) { targets.push(schema); }
                }
                let emitted = if let Some(recorded) = recorded_body {
                    portia_sql::session::witnessed_describe_prefix(recorded, &targets)
                } else {
                    portia_sql::session::render_describe_tables_ddl_sketch(Some(db), &targets, portia_sql::session::DESCRIBE_BODY_BYTES).1
                };
                for schema in &targets[..emitted] {
                    let low = schema.table_name.to_ascii_lowercase();
                    disclose_table_schema(schemas, &low, &mut self.disclosed_identifiers_lower);
                    self.session_probed_tables.insert(low);
                }
            }
            Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Write(_)) | Err(_) => {}
        }
    }

    pub(in crate::procedural_sql::oracle) fn record_operator_text(&mut self, text: &str) {
        self.disclosed_identifiers_lower
            .extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(text));
    }

    pub(super) fn record_operator_reply(&mut self, turn: &EvidenceTurn) {
        use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse as Reply};
        let Some(Ok(reply)) = turn.observation.as_deref().map(parse_sql_tool_response_wire) else { return; };
        if let (ObservedTurnStep::Ask { resolution: AskResolution::OperatorClarified, .. }, Reply::AskClarified { clarification: text })
            | (ObservedTurnStep::Ask { resolution: AskResolution::PrematureNudgeDelivered, .. }, Reply::AskNudged { message: text })
            | (ObservedTurnStep::Write { resolution: WriteResolution::OperatorRevised, .. }, Reply::WriteRejectedWithFeedback { operator_note: text })
            = (&turn.action, reply) {
            self.record_operator_text(&text);
        }
    }

    pub(in crate::procedural_sql::oracle) fn record_current_read(
        &mut self,
        step_idx: usize,
        sql: &'a str,
        page: WireVisiblePage,
    ) {
        self.record_read_identifiers(&page);
        self.cursor = Some(self.current_reads.len());
        self.current_reads.push(SessionReadReceipt {
            step_idx: Some(step_idx),
            history_coordinate: None, sql, page, still_unmutated: true,
        });
    }

    fn record_read_identifiers(&mut self, page: &WireVisiblePage) {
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
    }

    /// Re-verify every active receipt after a current-room committed write mutates `candidate`.
    /// Any read whose visible page changed at an intermediate commit is permanently marked
    /// mutated even if a subsequent write restores the original values.
    pub(in crate::procedural_sql::oracle) fn on_current_commit(
        &mut self,
        candidate: &SqlxMultiDbBackend,
    ) {
        self.current_epoch_start = self.current_reads.len();
        for receipt in self
            .prior_reads
            .iter_mut()
            .chain(self.current_reads.iter_mut())
        {
            if !receipt.still_unmutated {
                continue;
            }
            match visible_page(candidate, receipt.sql) {
                Ok(live) if live.clone().within_observation(&receipt.page).wire_eq(&receipt.page) => {}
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

    /// Every read observed anywhere in `prior_reads` or `current_reads` (including pre-write
    /// observations of columns before an `UPDATE`, used for grounding `CommitWrite` `Result.rows`).
    pub(in crate::procedural_sql::oracle) fn all_session_observed_relations(
        &self,
    ) -> Vec<(&'a str, &TypedRelation)> {
        self.historical_reads.iter().chain(self.prior_reads.iter()).chain(self.current_reads.iter())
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

    pub(in crate::procedural_sql::oracle) fn last_current_task_read_relation(
        &self,
    ) -> Option<&TypedRelation> {
        self.current_cursor().map(|r| &r.page.relation)
    }

    pub(super) fn current_cursor(&self) -> Option<&SessionReadReceipt<'_>> {
        self.current_reads.get(self.cursor?).filter(|r| r.still_unmutated)
    }
}

fn disclose_ident_or_expr(raw: &str, out: &mut BTreeSet<String>) {
    out.insert(raw.to_ascii_lowercase());
    out.extend(SqlPromptLexemeScanner::extract_identifier_candidates_lower(raw));
}

fn same_repeat_preview(wire: &str, preview: &str, marked: bool) -> bool {
    let body = portia_core::ObservationWireChunk::extract_tool_response_body;
    let (Ok(actual), Ok(expected)) = (body(wire), body(preview)) else { return false; };
    let (actual, expected) = if marked {
        let (Some((annotation, actual)), Some((short, expected))) =
            (actual.split_once('\n'), expected.split_once('\n')) else { return false; };
        if annotation != short {
            let unread = short.strip_suffix(')').and_then(|prefix| annotation.strip_prefix(prefix))
                .and_then(|suffix| suffix.strip_prefix("; unread: ")).and_then(|names| names.strip_suffix(')'));
            if unread.is_none_or(str::is_empty) { return false; }
        }
        (actual, expected)
    } else { (actual, expected) };
    // Both pages have already been parsed and compared to the shadow read.
    // Authenticate the retained prefix, including the original truncation count.
    let mut seen = actual.lines();
    for (index, line) in expected.lines().enumerate() {
        let Some(recorded) = seen.next() else { return false; };
        if recorded == line {
            continue;
        }
        // The psql parser already validated the separator and its field count on both
        // pages. Its drawn width is presentation data and cannot attest to any cell.
        if index == 1 && line.starts_with('-') && recorded.starts_with('-') {
            continue;
        }
        return false;
    }
    true
}

fn disclose_catalog_names(entries: Vec<portia_sql::session::WitnessedCatalogEntry<'_>>, out: &mut BTreeSet<String>) {
    for entry in entries {
        let schema = entry.schema;
        out.insert(schema.table_name.to_lowercase());
        out.extend(entry.preview_columns.into_iter().map(str::to_lowercase));
        out.extend(entry.key_identifiers.into_iter().map(str::to_lowercase));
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
pub(in crate::procedural_sql::oracle) fn visible_page(
    db: &SqlxMultiDbBackend,
    sql: &str,
) -> Result<WireVisiblePage, F> {
    completed_page(db, sql)?.ok_or(F::MissingTableRead)
}

pub(super) fn completed_page(db: &SqlxMultiDbBackend, sql: &str) -> Result<Option<WireVisiblePage>, F> {
    let query = db
        .query_readonly(sql, portia_sql::SqlExecutionBudget::default().into(), None)
        .map_err(|_| F::InvalidSql)?;
    super::super::snapshot::truncated_wire_page(&query).map_err(F::from)
}

pub(in crate::procedural_sql::oracle) fn observed_page(
    wire: &str,
) -> Result<Option<WireVisiblePage>, F> {
    Ok(observed_read(wire)?.map(|(page, _)| page))
}

fn observed_read(wire: &str) -> Result<Option<(WireVisiblePage, bool)>, F> {
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    match parse_sql_tool_response_wire(wire).map_err(F::Evaluation)? {
        ParsedSqlToolResponse::ReadOk {
            relation,
            rows_truncated,
            repeated_unchanged, null_elimination,
        } => Ok(Some((WireVisiblePage {
            null_elimination,
            relation,
            rows_truncated,
        }, repeated_unchanged))),
        ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }
        | ParsedSqlToolResponse::Error { .. }
        | ParsedSqlToolResponse::ProbeOk { .. }
        | ParsedSqlToolResponse::WriteOk { .. }
        | ParsedSqlToolResponse::WriteRejectedByOperator
        | ParsedSqlToolResponse::WriteRejectedWithFeedback { .. }
        | ParsedSqlToolResponse::AskClarified { .. }
        | ParsedSqlToolResponse::AskNudged { .. }
        | ParsedSqlToolResponse::TerminalOk => Ok(None),
    }
}

pub(super) fn historical_backend(world: &ProceduralSqlWorld, issued: &SqlxMultiDbBackend, seed: Option<&FrozenRoom>) -> anyhow::Result<SqlxMultiDbBackend> {
    match issued.dialect() {
        portia_sql::SqlDialectKind::Sqlite => world.open_in_memory(),
        portia_sql::SqlDialectKind::Postgres => {
            let seed = seed.context("PostgreSQL ancestry requires its issued world seed")?;
            anyhow::ensure!(seed.dialect().sql_dialect() == issued.dialect(), "ancestry seed uses another dialect");
            seed.fork()?.open()
        }
        portia_sql::SqlDialectKind::MySql => bail!("unsupported nursery database"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_limited_read_retains_only_its_verified_prefix() {
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE numbers(n INTEGER); INSERT INTO numbers VALUES(1),(2),(3);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        driver.set_execution_budget(portia_sql::SqlExecutionBudget { max_materialized_rows: 1, ..Default::default() });
        let sql = "SELECT n FROM numbers ORDER BY n;";
        let obs = driver.execute_turn(Mode::Read, sql, |_| unreachable!());
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, sql), &wire);
        let page = SessionEpistemicLedger::decode_verified_turn_read(driver.backend(), &turn, &[]).unwrap().unwrap().page;
        assert_eq!(page.relation.rows, vec![vec![SqlScalar::Int(1)]]);
        assert!(page.rows_truncated);
    }

    #[test]
    fn archived_repeat_read_authenticates_rows_and_counts_across_psql_renderers() {
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE events(n INTEGER); INSERT INTO events VALUES(7);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let label = "a_very_long_projected_column_name_from_the_historical_driver";
        let sql = format!("SELECT n AS {label} FROM events;");
        let read = |driver: &mut portia_sql::LiveSqlSessionDriver| {
            let observation = driver.execute_turn(Mode::Read, &sql, |_| unreachable!());
            format_observation_wire_chunk(&observation).unwrap()
        };
        let first = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, &sql), &read(&mut driver));
        let current = read(&mut driver).into_string();
        let old = current.replace(&"-".repeat(34), &"-".repeat(label.len() + 2));
        assert_ne!(current, old);
        let db = driver.backend();
        let prior = [SessionEpistemicLedger::decode_verified_turn_read(db, &first, &[]).unwrap().unwrap()];
        for (wire, expected) in [
            (current, true), (old.clone(), true),
            (old.replace(" 7 ", " 8 "), false),
            (old.replace("(1 row)", "(2 rows)"), false),
            (old.replace("(1 row)", "(1 rows)"), false),
            (old.replace("unchanged read (1 rows", "unchanged read (2 rows"), false),
        ] {
            let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, &sql), &wire);
            assert_eq!(SessionEpistemicLedger::decode_verified_turn_read(db, &turn, &prior)
                .is_ok_and(|page| page.is_some()), expected, "{wire}");
        }
    }

    #[test]
    fn removing_only_row_51_invalidates_the_first_50_row_receipt() {
        let setup = "CREATE TABLE nums(n INTEGER PRIMARY KEY); WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<51) INSERT INTO nums SELECT n FROM seq;";
        let sql = "SELECT n FROM nums ORDER BY n;";
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            setup,
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let obs = driver.execute_turn(Mode::Read, sql, |_| unreachable!());
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, sql), &wire);
        let db = driver.backend();
        let recorded = SessionEpistemicLedger::decode_verified_turn_read(db, &turn, &[]).unwrap().unwrap().page;
        assert!(recorded.rows_truncated && recorded.relation.rows.len() == 50);
        execute_sqlite_statement(db, "DELETE FROM nums WHERE n=51").unwrap();
        let fresh = visible_page(db, sql).unwrap().within_observation(&recorded);
        assert_eq!(fresh.relation, recorded.relation);
        assert!(!fresh.rows_truncated && !fresh.wire_eq(&recorded));
        assert!(SessionEpistemicLedger::decode_verified_turn_read(db, &turn, &[]).is_err());
    }

    #[test]
    fn replay_verifies_the_repeat_preview_but_retains_the_initial_visible_page() {
        let setup = "CREATE TABLE t(id INTEGER PRIMARY KEY); WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<70) INSERT INTO t SELECT n FROM seq;";
        verify_repeat(setup, "SELECT id FROM t ORDER BY id;", [50, 16], true);
    }

    #[test]
    fn replay_verifies_byte_capped_wide_repeat_below_sixteen_rows() {
        let setup = "CREATE TABLE t(id INTEGER PRIMARY KEY, a TEXT, b TEXT, c TEXT); WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<70) INSERT INTO t SELECT n, printf('%0500d',n), printf('%0500d',n), printf('%0500d',n) FROM seq;";
        verify_repeat(setup, "SELECT id, a, b, c FROM t ORDER BY id;", [10, 10], true);
    }

    #[test]
    fn replay_recovers_markerless_repeat_only_from_matching_prior_page() {
        let setup = "CREATE TABLE t(id INTEGER PRIMARY KEY, a TEXT, b TEXT); WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<70) INSERT INTO t SELECT n, CASE WHEN n<=16 THEN printf('%0503d',n) ELSE '' END, CASE WHEN n<=16 THEN printf('%0503d',n) ELSE '' END FROM seq;";
        verify_repeat(setup, "SELECT a, b FROM t ORDER BY id;", [17, 16], false);
    }

    fn verify_repeat(setup: &str, sql: &str, visible_rows: [usize; 2], repeat_marked: bool) {
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            setup,
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(setup).unwrap();
        let turns: Vec<_> = (0..2).map(|_| {
            let obs = driver.execute_turn(Mode::Read, sql, |_| unreachable!());
            let wire = portia_sql::session::format_observation_wire_chunk(&obs).unwrap();
            EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, sql), &wire)
        }).collect();
        let mut earlier = Vec::new();
        for (index, turn) in turns.iter().enumerate() {
            let repeated = index != 0;
            let wire = turn.observation.as_deref().unwrap();
            let (seen, is_repeat) = observed_read(wire).unwrap().unwrap();
            assert_eq!(is_repeat, repeated && repeat_marked);
            assert_eq!(seen.relation.rows.len(), visible_rows[index]);
            if repeated { assert!(SessionEpistemicLedger::decode_verified_turn_read(&db, turn, &[]).is_err()); }
            let receipt = SessionEpistemicLedger::decode_verified_turn_read(&db, turn, &earlier).unwrap().unwrap();
            if let Some(initial) = earlier.first() {
                assert_eq!(receipt.page, initial.page);
                if repeat_marked {
                    for (before, after, valid) in [
                        ("of 70 rows, truncated", "of 2 rows, truncated", false),
                        ("(70 rows)", "(3 rows)", false),
                        ("(70 rows)", "(70 rows; unread: other_table)", true),
                        ("rows, truncated)", "rows, truncated)\n-- session_tx: committed INSERT t (1 row(s) affected)\n-- session_access: READ_ONLY (writes disabled)", true),
                    ] {
                        let changed = wire.replace(before, after);
                        assert_ne!(wire, changed);
                        let changed = EvidenceTurn::from_recorded(turn.action.clone(), &changed);
                        let verified = SessionEpistemicLedger::decode_verified_turn_read(&db, &changed, &earlier);
                        assert_eq!(verified.is_ok_and(|receipt| receipt.is_some()), valid, "{before} -> {after}");
                    }
                }
            } else {
                assert_eq!(receipt.page, seen);
            }
            earlier.push(receipt);
        }
    }

    #[test]
    fn read_receipts_use_the_live_psql_wire() {
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE sample(id INTEGER); INSERT INTO sample VALUES (7)",
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        for (query, expected) in [("SELECT id FROM sample", 1), ("SELECT id FROM sample WHERE id=8", 0)] {
            let read = driver.execute_turn(Mode::Read, query, |_| unreachable!());
            let wire = format_observation_wire_chunk(&read).unwrap();
            assert_eq!(observed_page(&wire).unwrap().unwrap().relation.rows.len(), expected);
        }
    }
}
