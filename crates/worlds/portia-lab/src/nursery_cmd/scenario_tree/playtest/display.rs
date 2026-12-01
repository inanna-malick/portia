//! Player presentation of the bounded tool response that was actually recorded.
use std::fmt::Write;

use anyhow::{Context, Result};
use portia_core::Mode;
use portia_sql::schema::ForeignKeyEdge;
use serde::Deserialize;
use serde_json::{Map, Value};

pub(super) fn visible_observation(wire: &str) -> Result<Map<String, Value>> {
    Ok(portia_runtime::ObservationWireChunk::decode_tool_response(wire)?)
}

// Match only complete metadata shapes so that a new or extended probe retains every field.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Column {
    cid: usize,
    name: String,
    #[serde(rename = "type")]
    kind: String,
    notnull: u8,
    pk: u8,
    has_default: u8,
}

fn schema_rows(out: &mut String, rows: Vec<Value>) -> Result<()> {
    if rows.iter().all(|r| {
        r.as_object()
            .is_some_and(|r| r.len() == 1 && r.get("table_name").is_some_and(Value::is_string))
    }) {
        writeln!(out, "Relations ({})", rows.len())?;
        for row in rows {
            writeln!(out, "  {}", row["table_name"])?;
        }
    } else {
        writeln!(out, "Columns")?;
        for row in rows {
            if let Ok(col) = serde_json::from_value::<Column>(row.clone()) {
                write!(
                    out,
                    "  {:>2}  {}  {}",
                    col.cid,
                    serde_json::to_string(&col.name)?,
                    col.kind
                )?;
                if col.pk > 0 {
                    write!(out, "  PK")?;
                }
                if col.notnull > 0 {
                    write!(out, "  NOT NULL")?;
                }
                if col.has_default > 0 {
                    write!(out, "  DEFAULT")?;
                }
                writeln!(out)?;
            } else {
                writeln!(out, "  {row}")?;
            }
        }
    }
    Ok(())
}

pub(super) fn render(mode: Mode, wire: &str) -> Result<String> {
    if let Ok(body) = portia_runtime::ObservationWireChunk::extract_tool_response_body(wire) {
        if !body.trim_start().starts_with('{') {
            let mut out = String::new();
            writeln!(out, "{mode:?}")?;
            writeln!(out, "{}", body.trim_end())?;
            if let Ok(portia_sql::session::ParsedSqlToolResponse::ReadOk {
                rows_truncated: true,
                ..
            }) = portia_sql::session::parse_sql_tool_response_wire(wire)
            {
                writeln!(out, "rows_truncated: true")?;
            }
            return Ok(out.trim_end().to_owned());
        }
    }
    let mut fields = visible_observation(wire)?;
    let mut out = String::new();
    write!(out, "{mode:?}")?;
    if let Some(Value::String(status)) = fields.get("status") {
        write!(out, "  {status}")?;
        fields.remove("status");
    }
    if matches!(mode, Mode::Probe | Mode::Read) {
        if let Some(purpose) = fields.remove("purpose") {
            write!(out, "  {}", purpose.as_str().unwrap_or_default())?;
        }
    }
    writeln!(out)?;
    if mode == Mode::Probe {
        if let Some(kind) = fields.remove("relation_kind") {
            writeln!(out, "Relation kind: {kind}")?;
        }
        if let Some(Value::Array(rows)) = fields.remove("columns") {
            schema_rows(&mut out, rows)?;
        }
        if let Some(edges) = fields.remove("foreign_keys") {
            writeln!(out, "Foreign keys")?;
            let mut previous = None;
            for edge in serde_json::from_value::<Vec<ForeignKeyEdge>>(edges)? {
                let tables = (edge.child_table, edge.parent_table);
                if previous.as_ref() != Some(&tables) {
                    writeln!(
                        out,
                        "  {} → {}",
                        serde_json::to_string(&tables.0)?,
                        serde_json::to_string(&tables.1)?
                    )?;
                    previous = Some(tables);
                }
                writeln!(
                    out,
                    "    {} → {}  {}",
                    serde_json::to_string(&edge.child_fk_column)?,
                    serde_json::to_string(&edge.parent_pk_column)?,
                    edge.on_delete.as_sql_str()
                )?;
            }
        }
        if let Some(Value::Array(checks)) = fields.remove("check_constraints") {
            writeln!(out, "Checks")?;
            for check in checks {
                writeln!(
                    out,
                    "  {}",
                    check.as_str().context("invalid check constraint")?
                )?;
            }
        }
    }
    if mode == Mode::Read {
        if let Some(rows) = fields.remove("rows") {
            writeln!(out, "Rows\n[")?;
            let rows = rows.as_array().context("invalid observation rows")?;
            for (i, row) in rows.iter().enumerate() {
                writeln!(out, "  {row}{}", if i + 1 == rows.len() { "" } else { "," })?;
            }
            writeln!(out, "]")?;
        }
    }
    if mode == Mode::Write {
        if let Some(changes) = fields.remove("rows_affected") {
            writeln!(
                out,
                "Total row changes (includes trigger effects): {changes}"
            )?;
        }
    }
    for (key, value) in fields {
        writeln!(out, "{key}: {value}")?;
    }
    Ok(out.trim_end().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_runtime::ObservationWireChunk;
    use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};

    #[test]
    fn copy_uses_only_the_displayed_read_page_and_disambiguated_columns() {
        let setup = format!(
            "CREATE TABLE samples (item INTEGER PRIMARY KEY, note TEXT);
             WITH RECURSIVE series(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM series WHERE i<75)
             INSERT INTO samples SELECT i, '{}' FROM series;",
            "東京".repeat(300)
        );
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            &setup,
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        assert!(super::super::copy_last_read(&driver, "No read yet.").is_err());
        driver.mark_all_tables_probed().unwrap();
        let query = "SELECT item AS duplicate, note AS duplicate FROM samples ORDER BY item;";
        let read = driver.execute_turn(Mode::Read, query, |_| unreachable!());
        assert!(read.ok, "{:?}", read.error);
        let wire = format_observation_wire_chunk(&read).unwrap();
        let output = render(Mode::Read, wire.as_str()).unwrap();
        assert!(!output.contains("<tool_response>"));
        assert!(output.contains("rows_truncated: true"));

        let submitted = super::super::copy_last_read(&driver, "Visible records.").unwrap();
        let returned = driver.execute_turn(Mode::Result, &submitted, |_| unreachable!());
        let result = returned.resolved_result.unwrap();
        assert_eq!(result.summary, "Visible records.");
        assert_eq!(result.verified_sql.as_deref(), Some(query));
        assert!(!result.rows.is_empty() && result.rows.len() < 50);
        let first = serde_json::to_value(&result.rows[0]).unwrap();
        assert_eq!(first["duplicate"], 1);
        assert!(first["duplicate#2"].as_str().unwrap().contains("truncated"));
    }

    #[test]
    fn copy_empty_binds_its_query_and_rejects_stale_or_prior_task_cursors() {
        let db = tempfile::NamedTempFile::new().unwrap();
        let external = portia_sql::SqlxMultiDbBackend::open_with_mode(
            portia_sql::DbTarget::SqliteFile(db.path().into()), false,
        ).unwrap();
        external.execute_raw_setup(
            "CREATE TABLE samples (id INTEGER PRIMARY KEY); INSERT INTO samples VALUES (1);",
        ).unwrap();
        let mut driver = LiveSqlSessionDriver::open(
            portia_sql::DbTarget::SqliteFile(db.path().into()),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let query = "SELECT id FROM samples WHERE id=2;";
        assert!(driver.execute_turn(Mode::Read, query, |_| unreachable!()).ok);
        let submitted = super::super::copy_last_read(&driver, "There are no matches.").unwrap();
        let returned = driver.execute_turn(Mode::Result, &submitted, |_| unreachable!());
        let result = returned.resolved_result.unwrap();
        assert!(result.rows.is_empty());
        assert_eq!(result.summary, "There are no matches.");
        assert_eq!(result.verified_sql.as_deref(), Some(query));
        external.execute_raw_setup("INSERT INTO samples VALUES (2);").unwrap();
        assert!(super::super::copy_last_read(&driver, "Stale empty result.").is_err());
        assert!(driver.execute_turn(Mode::Read, query, |_| unreachable!()).ok);
        driver.begin_new_task();
        assert!(super::super::copy_last_read(&driver, "Previous task.").is_err());
    }

    #[test]
    fn schema_keeps_composite_keys_fk_columns_checks_and_unknown_metadata() {
        let json = serde_json::json!({
            "status":"OK", "purpose":"schema_probe", "relation_kind":"base_table",
            "columns":[{"cid":0,"name":"owner","type":"TEXT","notnull":1,"pk":1,"has_default":0},
                       {"cid":1,"name":"zone","type":"TEXT","notnull":1,"pk":1,"has_default":1}],
            "foreign_keys":[{"child_table":"long_membership_table","child_fk_column":"owner","parent_table":"long_owner_table","parent_pk_column":"id","on_delete":"Restrict"},
                            {"child_table":"long_membership_table","child_fk_column":"zone","parent_table":"long_owner_table","parent_pk_column":"zone","on_delete":"Restrict"}],
            "check_constraints":["length(zone) > 0"], "extra_metadata":3
        });
        let wire = ObservationWireChunk::from_tool_response_json(Mode::Probe, &json.to_string());
        let text = render(Mode::Probe, wire.as_str()).unwrap();
        assert_eq!(text.matches("long_membership_table").count(), 1);
        assert_eq!(text.matches("PK").count(), 2);
        for part in [
            "DEFAULT",
            "CHECK",
            "extra_metadata: 3",
            "ON DELETE RESTRICT",
            r#""owner" → "id""#,
        ] {
            assert!(text.to_uppercase().contains(&part.to_uppercase()), "{text}");
        }
    }
}
