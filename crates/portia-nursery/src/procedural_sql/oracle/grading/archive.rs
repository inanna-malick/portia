//! Carry the publicly displayed active owner into a later soft archive, up to the exact write.
use super::*;
use crate::procedural_sql::schema::qi;
use serde::Deserialize;

/// Each receipt preserves the projected values actually displayed for this key.
pub(super) struct ArchiveWitness<'a> {
    table: &'a str,
    archive_column: &'a str,
    pk: Vec<&'a str>,
    key: Vec<SqlScalar>,
    row_sql: String,
    target_filter: String,
    requested_epoch: i64,
    receipts: Vec<(Option<usize>, &'a str, TypedRelation)>,
    pub(super) witnessed_archive: bool,
}

impl<'a> ArchiveWitness<'a> {
    pub(super) fn new(
        world: &'a ProceduralSqlWorld,
        history: &'a [PublicRoomEvidence],
        db: &SqlxMultiDbBackend,
    ) -> Result<Self, F> {
        let audit = world.audit().ok_or(F::MissingCausalRead)?;
        let key = &world.primary_rows[&audit.archive_target].key;
        let predicate = world.pk.where_eq(key, world.spec.quoting);
        let table = qi(&world.primary_table);
        let marker = qi(&audit.archived_at_col);
        let mut witness = Self {
            table: &world.primary_table,
            archive_column: &audit.archived_at_col,
            pk: world.pk.names(),
            key: super::super::cluster_evidence::primary_key(key),
            row_sql: format!("SELECT {marker}, * FROM {table} WHERE {predicate}"),
            target_filter: format!("{predicate} AND {marker} IS NULL"),
            requested_epoch: audit.archive_epoch,
            receipts: Vec::new(),
            witnessed_archive: false,
        };
        if history.is_empty() {
            return Ok(witness);
        }
        // After an opaque receipt, only typed reads since the last commit can be
        // checked against their original state: it is the current room's pre-state.
        if let Some(barrier) = history
            .iter()
            .rposition(|r| matches!(r, PublicRoomEvidence::LegacyObservation(_)))
        {
            for room in history[barrier + 1..].iter().rev() {
                let PublicRoomEvidence::Room { turns, .. } = room else {
                    unreachable!()
                };
                for turn in turns.iter().rev() {
                    if turn.action.committed().is_some() {
                        return Ok(witness);
                    }
                    witness.remember_turn(db, turn)?;
                }
            }
            return Ok(witness);
        }
        let past = world.open_in_memory()?;
        for room in history {
            let PublicRoomEvidence::Room { turns, .. } = room else {
                continue;
            };
            for turn in turns {
                if let Some(sql) = turn.action.committed() {
                    let before = query_sqlite_relation(&past, &witness.row_sql)?;
                    execute_sqlite_statement(&past, strip_markdown_code_fence(sql))?;
                    if before != query_sqlite_relation(&past, &witness.row_sql)? {
                        witness.receipts.clear();
                    }
                } else {
                    witness.remember_turn(&past, turn)?;
                }
            }
        }
        if query_sqlite_relation(&past, &witness.row_sql)?
            != query_sqlite_relation(db, &witness.row_sql)?
        {
            witness.receipts.clear();
        }
        Ok(witness)
    }

    fn remember_turn(&mut self, db: &SqlxMultiDbBackend, turn: &'a EvidenceTurn) -> Result<(), F> {
        if let (Some(sql), Some(wire)) = (turn.action.read(), &turn.observation) {
            let sql = strip_markdown_code_fence(sql);
            if let Some(page) = observed_page(wire)? {
                if self.active_row_visible(db, sql, &page)? {
                    self.receipts.push((None, sql, page));
                }
            }
        }
        Ok(())
    }

    pub(super) fn observe(&mut self, step_idx: usize, sql: &'a str, page: &TypedRelation) {
        self.receipts.push((Some(step_idx), sql, page.clone()));
    }

    pub(super) fn execute(&mut self, db: &SqlxMultiDbBackend, sql: &str) -> Result<(), F> {
        self.execute_before(db, sql, None, F::InvalidSql)
    }

    pub(super) fn execute_before(
        &mut self,
        db: &SqlxMultiDbBackend,
        sql: &str,
        before_step: Option<usize>,
        sql_err: F,
    ) -> Result<(), F> {
        let before = query_sqlite_relation(db, &self.row_sql)?;
        let mut grounded = false;
        if before.rows.first().is_some_and(|r| r[0] == SqlScalar::Null) {
            for (step_idx, read, page) in self.receipts.iter().rev() {
                if let (Some(idx), Some(limit)) = (step_idx, before_step) {
                    if *idx >= limit {
                        continue;
                    }
                }
                if self.active_row_visible(db, read, page)? {
                    grounded = true;
                    break;
                }
            }
        }
        execute_sqlite_statement(db, sql).map_err(|_| sql_err)?;
        let after = query_sqlite_relation(db, &self.row_sql)?;
        if before != after {
            self.receipts.clear();
            if before.rows.first().is_some_and(|r| r[0] == SqlScalar::Null)
                && after.rows.first().is_some_and(|r| r[0] != SqlScalar::Null)
            {
                if !grounded {
                    return Err(F::MissingCausalRead);
                }
                self.witnessed_archive = true;
            }
        }
        Ok(())
    }

    fn active_row_visible(
        &self,
        db: &SqlxMultiDbBackend,
        sql: &str,
        seen: &TypedRelation,
    ) -> Result<bool, F> {
        if seen.rows.is_empty() {
            return Ok(false);
        }
        let origins = portia_sql::projected_origins(db, sql, self.table)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let position = |name: &str| {
            origins
                .iter()
                .position(|c| c.as_ref().is_some_and(|c| c.eq_ignore_ascii_case(name)))
        };
        let Some(indices) = self
            .pk
            .iter()
            .map(|c| position(c))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        let current = visible_read(db, sql)?;
        let Some(displayed) = current
            .columns
            .iter()
            .map(|c| seen.columns.iter().position(|k| k == c))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        if displayed.len() != seen.columns.len() {
            return Ok(false);
        }
        let is_target = |row: &[SqlScalar]| {
            indices
                .iter()
                .zip(&self.key)
                .all(|(&i, v)| row[i].key_eq(v))
        };
        let shown_now_and_then = current.rows.iter().filter(|r| is_target(r)).any(|r| {
            seen.rows
                .iter()
                .any(|s| displayed.iter().zip(r).all(|(&i, cell)| s[i] == *cell))
        });
        if !shown_now_and_then {
            return Ok(false);
        }
        let marker = qi(self.archive_column);
        let table = qi(self.table);
        let mut epochs = BTreeSet::from([self.requested_epoch]);
        let stored = query_sqlite_relation(
            db,
            &format!("SELECT DISTINCT {marker} FROM {table} WHERE {marker} IS NOT NULL"),
        )?;
        for row in stored.rows {
            let [SqlScalar::Int(epoch)] = row.as_slice() else {
                return Err(F::Evaluation("archive epoch is not an integer".into()));
            };
            epochs.insert(*epoch);
        }
        // Include a distinct legal epoch even on a floor with no prior archived owner.
        epochs.insert(self.requested_epoch ^ 1);
        for epoch in epochs {
            let change = format!(
                "UPDATE {table} SET {marker} = {epoch} WHERE {}",
                self.target_filter
            );
            let Some(changed) = portia_sql::probe_mutation(db, self.table, &change, sql)
                .map_err(|e| F::Evaluation(e.to_string()))?
            else {
                return Ok(false);
            };
            if changed.limit_hit.is_some() {
                return Ok(false);
            }
            let changed = super::super::snapshot::wire_relation(changed)?;
            let mut remaining = changed.rows.iter().filter(|r| is_target(r)).peekable();
            if remaining.peek().is_none() {
                continue;
            }
            // The query may retain the record and display its marker directly.
            if !position(self.archive_column).is_some_and(|i| {
                current
                    .rows
                    .iter()
                    .filter(|r| is_target(r))
                    .all(|r| r[i] == SqlScalar::Null)
                    && remaining.all(|r| r[i] == SqlScalar::Int(epoch))
            }) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[derive(Deserialize)]
enum WireObservationStatus {
    #[serde(rename = "OK")]
    Ok,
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
}

fn observed_page(wire: &str) -> Result<Option<TypedRelation>, F> {
    let obs = portia_runtime::ObservationWireChunk::decode_tool_response::<DecodedWireObservation>(
        wire,
    )?;
    match obs.status {
        WireObservationStatus::Error
        | WireObservationStatus::Clarified
        | WireObservationStatus::Nudged
        | WireObservationStatus::RejectedByOperator
        | WireObservationStatus::RejectedWithFeedback => Ok(None),
        WireObservationStatus::Ok => match (obs.rows, obs.columns, obs.rows_affected) {
            (Some(raw_rows), None, None) => {
                if let (Some(names), Some(cells)) = (obs.column_names, obs.row_cells) {
                    let columns = portia_runtime::allocate_unique_json_column_keys(&names);
                    let rows = cells
                        .into_iter()
                        .map(|r| r.into_iter().map(SqlScalar::try_from).collect())
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    return Ok((!rows.is_empty()).then_some(TypedRelation { columns, rows }));
                }
                let rows = serde_json::from_value::<Vec<ResultRowObject>>(raw_rows)
                    .map_err(|e| F::Evaluation(format!("malformed Read tool_response rows: {e}")))?;
                if rows.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(TypedRelation::try_from(rows.as_slice())?))
                }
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
    fn observed_page_decodes_read_rows_ignores_non_read_and_rejects_malformed_json() {
        let read_ok = wrap_wire(Mode::Read, r#"{"status":"OK","purpose":"candidate","row_count":1,"rows":[{"id":7,"name":"alpha"}]}"#);
        let rel = observed_page(&read_ok).unwrap().expect("non-empty read page");
        assert_eq!(rel.columns, vec!["id", "name"]);
        assert_eq!(rel.rows, vec![vec![SqlScalar::Int(7), SqlScalar::Text("alpha".into())]]);

        let empty_read = wrap_wire(Mode::Read, r#"{"status":"OK","purpose":"candidate","row_count":0,"rows":[]}"#);
        assert_eq!(observed_page(&empty_read).unwrap(), None);

        for non_read in [
            wrap_wire(Mode::Probe, r#"{"status":"OK","purpose":"schema_probe","columns":[{"name":"id"}]}"#),
            wrap_wire(Mode::Write, r#"{"status":"OK","rows_affected":1}"#),
            wrap_wire(Mode::Read, r#"{"status":"ERROR","error":"no such column"}"#),
            wrap_wire(Mode::Write, r#"{"status":"REJECTED_BY_OPERATOR","rows_affected":0}"#),
            wrap_wire(Mode::Ask, r#"{"status":"CLARIFIED","clarification":"row 7"}"#),
        ] {
            assert_eq!(observed_page(&non_read).unwrap(), None);
        }

        for malformed in [
            "not wrapped in tool_response".to_string(),
            "<|im_start|>user\n<tool_response>\n{not json}\n</tool_response><|im_end|>\n".to_string(),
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
