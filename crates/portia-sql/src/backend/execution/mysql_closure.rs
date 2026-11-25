//! MySQL transactional write-reachability closure (`T_reach`), pre-execution `InnoDB` engine
//! enforcement, fail-closed `Innodb_rows_*` counter parsing, and pure-`SELECT` child-table
//! mutation digests (`0` implicit commits).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use sqlparser::ast::{
    Delete, FromTable, ObjectName, Statement, TableFactor, TableWithJoins, Visit, Visitor,
};
use sqlparser::dialect::MySqlDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer, Word};
use sqlx::MySqlConnection;

use super::write_error::GuardedWriteError;
use crate::backend::SqlDialectKind;
use crate::engine::QualifiedTableRef;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlCascadingFkEdge {
    pub parent_schema: String,
    pub parent_table: String,
    pub child_schema: String,
    pub child_table: String,
    pub update_rule: String,
    pub delete_rule: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTriggerDef {
    pub event_schema: String,
    pub event_table: String,
    pub action_statement: String,
}

fn is_cascading_fk_rule(rule: &str) -> bool {
    matches!(
        rule.trim().to_ascii_uppercase().as_str(),
        "CASCADE" | "SET NULL" | "SET DEFAULT"
    )
}

fn resolve_mysql_obj_name(
    default_schema: &str,
    name: &ObjectName,
) -> Result<(String, String), GuardedWriteError> {
    let qref = QualifiedTableRef::from_object_name_checked(name, SqlDialectKind::MySql)?;
    let schema = qref
        .schema
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_schema.to_string());
    Ok((schema, qref.table))
}

fn collect_tables_from_factor(
    default_schema: &str,
    factor: &TableFactor,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    match factor {
        TableFactor::Table { name, .. } => {
            out.push(resolve_mysql_obj_name(default_schema, name)?);
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => {
            collect_tables_from_twj(default_schema, table_with_joins, out)?;
        }
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            collect_tables_from_factor(default_schema, table, out)?;
        }
        TableFactor::Derived { .. }
        | TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {}
    }
    Ok(())
}

fn collect_tables_from_twj(
    default_schema: &str,
    twj: &TableWithJoins,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    collect_tables_from_factor(default_schema, &twj.relation, out)?;
    for join in &twj.joins {
        collect_tables_from_factor(default_schema, &join.relation, out)?;
    }
    Ok(())
}

struct TriggerDmlVisitor<'a> {
    default_schema: &'a str,
    targets: Vec<(String, String)>,
}

impl Visitor for TriggerDmlVisitor<'_> {
    type Break = GuardedWriteError;

    fn pre_visit_statement(&mut self, stmt: &Statement) -> ControlFlow<Self::Break> {
        let res: Result<(), GuardedWriteError> = (|| {
            match stmt {
                Statement::Insert(ins) => {
                    self.targets
                        .push(resolve_mysql_obj_name(self.default_schema, &ins.table_name)?);
                }
                Statement::Update { table, .. } => {
                    collect_tables_from_twj(self.default_schema, table, &mut self.targets)?;
                }
                Statement::Delete(Delete { tables, from, .. }) => {
                    if !tables.is_empty() {
                        for obj in tables {
                            self.targets
                                .push(resolve_mysql_obj_name(self.default_schema, obj)?);
                        }
                    } else {
                        let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) =
                            from;
                        for twj in list {
                            collect_tables_from_twj(self.default_schema, twj, &mut self.targets)?;
                        }
                    }
                }
                Statement::Call(_) => {
                    return Err(GuardedWriteError::InvalidWriteSql(
                        "MySQL trigger invokes CALL stored procedure; cannot verify transactional InnoDB write closure"
                            .to_string(),
                    ));
                }
                _ => {}
            }
            Ok(())
        })();
        match res {
            Ok(()) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

/// Extract all `(schema, table)` DML write targets from a MySQL trigger `ACTION_STATEMENT`,
/// supporting both single-statement triggers and `BEGIN ... END` compound procedural blocks.
pub(crate) fn extract_mysql_trigger_write_targets(
    default_schema: &str,
    action_statement: &str,
) -> Result<Vec<(String, String)>, GuardedWriteError> {
    let trimmed = action_statement.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let dialect = MySqlDialect {};
    if let Ok(stmts) = Parser::parse_sql(&dialect, trimmed) {
        let mut visitor = TriggerDmlVisitor {
            default_schema,
            targets: Vec::new(),
        };
        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
            return Err(err);
        }
        return Ok(visitor.targets);
    }

    let tokens = Tokenizer::new(&dialect, trimmed)
        .tokenize()
        .map_err(|e| GuardedWriteError::InvalidWriteSql(format!("unparseable MySQL trigger SQL: {e}")))?;
    let significant: Vec<&Token> = tokens
        .iter()
        .filter(|tok| !matches!(tok, Token::Whitespace(_)))
        .collect();

    let mut targets = Vec::new();
    let mut at_stmt_head = true;
    let mut idx = 0usize;
    while idx < significant.len() {
        let tok = significant[idx];
        match tok {
            Token::SemiColon => {
                at_stmt_head = true;
                idx += 1;
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) if at_stmt_head => {
                let kw = value.to_ascii_uppercase();
                match kw.as_str() {
                    "BEGIN" | "THEN" | "ELSE" | "DO" | "REPEAT" => {
                        at_stmt_head = true;
                        idx += 1;
                    }
                    "CALL" | "EXECUTE" | "PREPARE" => {
                        return Err(GuardedWriteError::InvalidWriteSql(format!(
                            "MySQL trigger contains `{kw}` statement; cannot verify transactional InnoDB write closure"
                        )));
                    }
                    "INSERT" | "REPLACE" | "UPDATE" | "DELETE" => {
                        let start = idx;
                        while idx < significant.len() && !matches!(significant[idx], Token::SemiColon)
                        {
                            idx += 1;
                        }
                        let sub_sql = significant[start..idx]
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(" ");
                        let stmts = Parser::parse_sql(&dialect, &sub_sql).map_err(|e| {
                            GuardedWriteError::InvalidWriteSql(format!(
                                "failed to parse DML statement inside MySQL trigger (`{sub_sql}`): {e}"
                            ))
                        })?;
                        let mut visitor = TriggerDmlVisitor {
                            default_schema,
                            targets: Vec::new(),
                        };
                        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
                            return Err(err);
                        }
                        targets.extend(visitor.targets);
                        at_stmt_head = true;
                    }
                    _ => {
                        at_stmt_head = false;
                        idx += 1;
                    }
                }
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) => {
                if matches!(
                    value.to_ascii_uppercase().as_str(),
                    "THEN" | "ELSE" | "DO" | "BEGIN" | "REPEAT"
                ) {
                    at_stmt_head = true;
                }
                idx += 1;
            }
            _ => {
                at_stmt_head = false;
                idx += 1;
            }
        }
    }
    Ok(targets)
}

/// Pure transitive write-reachability BFS over cascading FKs and triggers starting at `root`.
pub(crate) fn compute_mysql_write_reachability_closure(
    active_schema: &str,
    root: &QualifiedTableRef,
    fks: &[MySqlCascadingFkEdge],
    triggers: &[MySqlTriggerDef],
) -> Result<BTreeSet<(String, String)>, GuardedWriteError> {
    let root_schema = root
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(active_schema)
        .to_string();
    let root_pair = (root_schema, root.table.clone());

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root_pair.clone());
    queue.push_back(root_pair);

    while let Some((sch, tbl)) = queue.pop_front() {
        for fk in fks {
            if fk.parent_schema == sch
                && fk.parent_table == tbl
                && (is_cascading_fk_rule(&fk.update_rule) || is_cascading_fk_rule(&fk.delete_rule))
            {
                let next = (fk.child_schema.clone(), fk.child_table.clone());
                if visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
        }
        for trig in triggers {
            if trig.event_schema == sch && trig.event_table == tbl {
                for next in
                    extract_mysql_trigger_write_targets(&trig.event_schema, &trig.action_statement)?
                {
                    if visited.insert(next.clone()) {
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    Ok(visited)
}

/// Verify fail-closed that every non-view table in `closure` uses `ENGINE == 'InnoDB'`.
pub(crate) fn verify_mysql_closure_engines(
    active_schema: &str,
    closure: &BTreeSet<(String, String)>,
    table_meta: &BTreeMap<(String, String), (String, Option<String>)>,
) -> Result<(), GuardedWriteError> {
    for (sch, tbl) in closure {
        let Some((table_type, engine_opt)) = table_meta.get(&(sch.clone(), tbl.clone())) else {
            continue;
        };
        if table_type.eq_ignore_ascii_case("VIEW") {
            continue;
        }
        let engine = engine_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("UNKNOWN");
        if !engine.eq_ignore_ascii_case("InnoDB") {
            let wire_table = if sch == active_schema {
                tbl.clone()
            } else {
                format!("{sch}.{tbl}")
            };
            return Err(GuardedWriteError::NonTransactionalEngine {
                table: wire_table,
                engine: engine.to_string(),
            });
        }
    }
    Ok(())
}

/// Parse all 3 `Innodb_rows_{inserted,updated,deleted}` counters fail-closed from `SHOW SESSION STATUS`.
pub(crate) fn parse_mysql_innodb_row_counters(
    rows: &[(String, String)],
) -> Result<u64, GuardedWriteError> {
    let mut ins: Option<u64> = None;
    let mut upd: Option<u64> = None;
    let mut del: Option<u64> = None;

    for (name, raw_val) in rows {
        let parsed = raw_val.trim().parse::<u64>().map_err(|e| {
            GuardedWriteError::Internal(format!(
                "invalid MySQL InnoDB counter `{name}`={raw_val:?}: {e}"
            ))
        })?;
        match name.as_str() {
            "Innodb_rows_inserted" => ins = Some(parsed),
            "Innodb_rows_updated" => upd = Some(parsed),
            "Innodb_rows_deleted" => del = Some(parsed),
            _ => {}
        }
    }

    match (ins, upd, del) {
        (Some(i), Some(u), Some(d)) => Ok(i.saturating_add(u).saturating_add(d)),
        _ => Err(GuardedWriteError::Internal(format!(
            "incomplete MySQL SHOW SESSION STATUS InnoDB row counters: got {} of 3 rows",
            rows.len()
        ))),
    }
}

pub(crate) async fn query_mysql_innodb_row_counter_sum(
    conn: &mut MySqlConnection,
) -> Result<u64, GuardedWriteError> {
    let rows: Vec<(String, String)> = sqlx::query_as(
        "SHOW SESSION STATUS WHERE Variable_name IN ('Innodb_rows_inserted', 'Innodb_rows_updated', 'Innodb_rows_deleted')",
    )
    .fetch_all(&mut *conn)
    .await?;
    parse_mysql_innodb_row_counters(&rows)
}

pub(crate) async fn discover_and_verify_mysql_write_closure(
    conn: &mut MySqlConnection,
    active_schema: &str,
    resolved: &QualifiedTableRef,
) -> Result<BTreeSet<(String, String)>, GuardedWriteError> {
    let fk_rows: Vec<(String, String, String, String, String, String)> = sqlx::query_as(
        "SELECT UNIQUE_CONSTRAINT_SCHEMA, REFERENCED_TABLE_NAME, CONSTRAINT_SCHEMA, TABLE_NAME, UPDATE_RULE, DELETE_RULE \
         FROM information_schema.REFERENTIAL_CONSTRAINTS \
         WHERE UNIQUE_CONSTRAINT_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')",
    )
    .fetch_all(&mut *conn)
    .await?;
    let fks: Vec<MySqlCascadingFkEdge> = fk_rows
        .into_iter()
        .map(
            |(parent_schema, parent_table, child_schema, child_table, update_rule, delete_rule)| {
                MySqlCascadingFkEdge {
                    parent_schema,
                    parent_table,
                    child_schema,
                    child_table,
                    update_rule,
                    delete_rule,
                }
            },
        )
        .collect();

    let trig_rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT EVENT_OBJECT_SCHEMA, EVENT_OBJECT_TABLE, ACTION_STATEMENT \
         FROM information_schema.TRIGGERS \
         WHERE EVENT_OBJECT_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')",
    )
    .fetch_all(&mut *conn)
    .await?;
    let triggers: Vec<MySqlTriggerDef> = trig_rows
        .into_iter()
        .map(|(event_schema, event_table, action_statement)| MySqlTriggerDef {
            event_schema,
            event_table,
            action_statement,
        })
        .collect();

    let closure = compute_mysql_write_reachability_closure(active_schema, resolved, &fks, &triggers)?;
    let schemas_in_closure: BTreeSet<&str> = closure.iter().map(|(s, _)| s.as_str()).collect();
    let mut table_meta: BTreeMap<(String, String), (String, Option<String>)> = BTreeMap::new();
    for sch in schemas_in_closure {
        let rows: Vec<(String, String, Option<String>)> = sqlx::query_as(
            "SELECT TABLE_NAME, TABLE_TYPE, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA = ?",
        )
        .bind(sch)
        .fetch_all(&mut *conn)
        .await?;
        for (tbl, ttype, eng) in rows {
            table_meta.insert((sch.to_string(), tbl), (ttype, eng));
        }
    }

    verify_mysql_closure_engines(active_schema, &closure, &table_meta)?;
    Ok(closure)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTableMultisetDigest {
    count: i64,
    xor_hi: String,
    sum_lo: String,
}

fn is_mysql_binary_data_type(data_type: &str) -> bool {
    matches!(
        data_type.trim().to_ascii_lowercase().as_str(),
        "binary"
            | "varbinary"
            | "tinyblob"
            | "blob"
            | "mediumblob"
            | "longblob"
            | "bit"
            | "geometry"
            | "point"
            | "linestring"
            | "polygon"
            | "multipoint"
            | "multilinestring"
            | "multipolygon"
            | "geomcollection"
            | "geometrycollection"
    )
}

pub(crate) async fn snapshot_mysql_secondary_closure_digests(
    conn: &mut MySqlConnection,
    root_pair: &(String, String),
    closure: &BTreeSet<(String, String)>,
) -> Result<BTreeMap<(String, String), MySqlTableMultisetDigest>, GuardedWriteError> {
    let mut out = BTreeMap::new();
    for pair in closure {
        if pair == root_pair {
            continue;
        }
        let cols: Vec<(String, String)> = sqlx::query_as(
            "SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS \
             WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION",
        )
        .bind(&pair.0)
        .bind(&pair.1)
        .fetch_all(&mut *conn)
        .await?;
        if cols.is_empty() {
            continue;
        }
        let col_exprs: Vec<String> = cols
            .into_iter()
            .map(|(cname, dtype)| {
                let qc = SqlDialectKind::MySql.quote_ident(&cname);
                if is_mysql_binary_data_type(&dtype) {
                    format!("HEX({qc})")
                } else {
                    qc
                }
            })
            .collect();
        let row_sha = format!(
            "SHA2(CAST(JSON_ARRAY({}) AS BINARY), 256)",
            col_exprs.join(", ")
        );
        let q_sch = SqlDialectKind::MySql.quote_ident(&pair.0);
        let q_tbl = SqlDialectKind::MySql.quote_ident(&pair.1);
        let digest_sql = format!(
            "SELECT CAST(COUNT(*) AS SIGNED), \
                    CAST(COALESCE(BIT_XOR(CONV(SUBSTRING({row_sha}, 1, 16), 16, 10)), 0) AS CHAR), \
                    CAST(COALESCE(SUM(CONV(SUBSTRING({row_sha}, 17, 15), 16, 10)), 0) AS CHAR) \
             FROM {q_sch}.{q_tbl}"
        );
        let (count, xor_hi, sum_lo): (i64, String, String) =
            sqlx::query_as(&digest_sql).fetch_one(&mut *conn).await?;
        out.insert(
            pair.clone(),
            MySqlTableMultisetDigest {
                count,
                xor_hi,
                sum_lo,
            },
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mysql_write_closure_walks_cascading_fks_and_compound_triggers_and_rejects_myisam() {
        let root = QualifiedTableRef {
            schema: None,
            table: "orders".to_string(),
        };
        let fks = vec![
            MySqlCascadingFkEdge {
                parent_schema: "app".into(),
                parent_table: "orders".into(),
                child_schema: "app".into(),
                child_table: "order_items".into(),
                update_rule: "RESTRICT".into(),
                delete_rule: "CASCADE".into(),
            },
            MySqlCascadingFkEdge {
                parent_schema: "app".into(),
                parent_table: "orders".into(),
                child_schema: "app".into(),
                child_table: "invoices_restrict".into(),
                update_rule: "NO ACTION".into(),
                delete_rule: "RESTRICT".into(),
            },
        ];
        let triggers = vec![MySqlTriggerDef {
            event_schema: "app".into(),
            event_table: "order_items".into(),
            action_statement:
                "BEGIN IF OLD.qty > 0 THEN INSERT INTO audit_db.item_events(id) VALUES (OLD.id); UPDATE stock_summary SET n = n - 1 WHERE sku = OLD.sku; END IF; END"
                    .into(),
        }];

        let closure =
            compute_mysql_write_reachability_closure("app", &root, &fks, &triggers).unwrap();
        assert_eq!(
            closure,
            BTreeSet::from([
                ("app".to_string(), "orders".to_string()),
                ("app".to_string(), "order_items".to_string()),
                ("app".to_string(), "stock_summary".to_string()),
                ("audit_db".to_string(), "item_events".to_string()),
            ])
        );

        let mut engines = BTreeMap::new();
        engines.insert(("app".into(), "orders".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("app".into(), "order_items".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("app".into(), "stock_summary".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("audit_db".into(), "item_events".into()), ("BASE TABLE".into(), Some("MyISAM".into())));

        let err = verify_mysql_closure_engines("app", &closure, &engines).unwrap_err();
        assert!(matches!(
            err,
            GuardedWriteError::NonTransactionalEngine { ref table, ref engine }
                if table == "audit_db.item_events" && engine == "MyISAM"
        ));
    }

    #[test]
    fn mysql_innodb_counter_parser_fails_closed_on_missing_or_corrupt_rows() {
        let ok_rows = vec![
            ("Innodb_rows_inserted".to_string(), "10".to_string()),
            ("Innodb_rows_updated".to_string(), "25".to_string()),
            ("Innodb_rows_deleted".to_string(), "7".to_string()),
        ];
        assert_eq!(parse_mysql_innodb_row_counters(&ok_rows).unwrap(), 42);
        assert!(parse_mysql_innodb_row_counters(&ok_rows[..2]).is_err());
        assert!(parse_mysql_innodb_row_counters(&[
            ("Innodb_rows_inserted".to_string(), "10".to_string()),
            ("Innodb_rows_updated".to_string(), "nan".to_string()),
            ("Innodb_rows_deleted".to_string(), "7".to_string()),
        ])
        .is_err());
    }

    mod proptests {
        use super::*;
        use proptest::prelude::*;

        const TABLE_UNIVERSE: [(&str, &str); 6] = [
            ("app", "t0"),
            ("app", "t1"),
            ("app", "t2"),
            ("app", "t3"),
            ("audit", "t4"),
            ("audit", "t5"),
        ];

        #[derive(Debug, Clone)]
        enum EdgeSpec {
            Fk {
                from: usize,
                to: usize,
                cascading: bool,
            },
            Trigger {
                from: usize,
                to: usize,
                compound: bool,
            },
        }

        fn arb_edge() -> impl Strategy<Value = EdgeSpec> {
            prop_oneof![
                (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, cascading)| {
                    EdgeSpec::Fk {
                        from,
                        to,
                        cascading,
                    }
                }),
                (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, compound)| {
                    EdgeSpec::Trigger { from, to, compound }
                }),
            ]
        }

        proptest! {
            #[test]
            fn mysql_closure_matches_boolean_matrix_reachability_and_fails_closed_on_non_innodb(
                root_idx in 0usize..6,
                edges in proptest::collection::vec(arb_edge(), 0..14),
                non_innodb_mask in 0u8..64,
            ) {
                let mut adj = [[false; 6]; 6];
                for (i, row) in adj.iter_mut().enumerate() {
                    row[i] = true;
                }
                let mut fks = Vec::new();
                let mut triggers = Vec::new();

                for edge in edges {
                    match edge {
                        EdgeSpec::Fk { from, to, cascading } => {
                            let (ps, pt) = TABLE_UNIVERSE[from];
                            let (cs, ct) = TABLE_UNIVERSE[to];
                            let rule = if cascading { "CASCADE" } else { "RESTRICT" };
                            if cascading {
                                adj[from][to] = true;
                            }
                            fks.push(MySqlCascadingFkEdge {
                                parent_schema: ps.into(),
                                parent_table: pt.into(),
                                child_schema: cs.into(),
                                child_table: ct.into(),
                                update_rule: "NO ACTION".into(),
                                delete_rule: rule.into(),
                            });
                        }
                        EdgeSpec::Trigger { from, to, compound } => {
                            adj[from][to] = true;
                            let (es, et) = TABLE_UNIVERSE[from];
                            let (ts, tt) = TABLE_UNIVERSE[to];
                            let stmt = if compound {
                                format!("BEGIN IF 1 = 1 THEN INSERT INTO `{ts}`.`{tt}` (id) VALUES (1); END IF; END")
                            } else {
                                format!("UPDATE `{ts}`.`{tt}` SET v = v + 1 WHERE id = NEW.id")
                            };
                            triggers.push(MySqlTriggerDef {
                                event_schema: es.into(),
                                event_table: et.into(),
                                action_statement: stmt,
                            });
                        }
                    }
                }

                // Independent Floyd-Warshall boolean reachability oracle:
                for k in 0..6 {
                    for i in 0..6 {
                        for j in 0..6 {
                            if adj[i][k] && adj[k][j] {
                                adj[i][j] = true;
                            }
                        }
                    }
                }
                let expected_closure: BTreeSet<(String, String)> = (0..6)
                    .filter(|&j| adj[root_idx][j])
                    .map(|j| (TABLE_UNIVERSE[j].0.to_string(), TABLE_UNIVERSE[j].1.to_string()))
                    .collect();

                let (rs, rt) = TABLE_UNIVERSE[root_idx];
                let root_ref = QualifiedTableRef {
                    schema: (rs != "app").then(|| rs.to_string()),
                    table: rt.to_string(),
                };
                let actual_closure =
                    compute_mysql_write_reachability_closure("app", &root_ref, &fks, &triggers)
                        .unwrap();
                prop_assert_eq!(&actual_closure, &expected_closure);

                let mut meta = BTreeMap::new();
                let mut any_reachable_bad = false;
                for (idx, &(s, t)) in TABLE_UNIVERSE.iter().enumerate() {
                    let is_bad = (non_innodb_mask & (1 << idx)) != 0;
                    if is_bad && adj[root_idx][idx] {
                        any_reachable_bad = true;
                    }
                    let eng = if is_bad { "MEMORY" } else { "InnoDB" };
                    meta.insert(
                        (s.to_string(), t.to_string()),
                        ("BASE TABLE".to_string(), Some(eng.to_string())),
                    );
                }

                let gate = verify_mysql_closure_engines("app", &actual_closure, &meta);
                if any_reachable_bad {
                    let is_memory_err = matches!(
                        gate,
                        Err(GuardedWriteError::NonTransactionalEngine { ref engine, .. })
                            if engine == "MEMORY"
                    );
                    prop_assert!(is_memory_err, "unexpected closure engine result: {:?}", gate);
                } else {
                    prop_assert!(gate.is_ok());
                }
            }

            #[test]
            fn mysql_innodb_counters_sum_saturating_and_reject_partial_sets(
                ins in 0u64..1_000_000,
                upd in 0u64..1_000_000,
                del in 0u64..1_000_000,
            ) {
                let rows = vec![
                    ("Innodb_rows_inserted".to_string(), ins.to_string()),
                    ("Innodb_rows_updated".to_string(), upd.to_string()),
                    ("Innodb_rows_deleted".to_string(), del.to_string()),
                ];
                prop_assert_eq!(parse_mysql_innodb_row_counters(&rows).unwrap(), ins + upd + del);
                prop_assert!(parse_mysql_innodb_row_counters(&rows[..2]).is_err());
            }
        }

        #[test]
        fn mysql_trigger_with_call_fails_closed_before_execution() {
            let root = QualifiedTableRef {
                schema: None,
                table: "orders".to_string(),
            };
            let triggers = vec![MySqlTriggerDef {
                event_schema: "app".into(),
                event_table: "orders".into(),
                action_statement: "BEGIN CALL sync_legacy_myisam(NEW.id); END".into(),
            }];
            let err =
                compute_mysql_write_reachability_closure("app", &root, &[], &triggers).unwrap_err();
            assert!(matches!(err, GuardedWriteError::InvalidWriteSql(_)));
        }
    }
}
