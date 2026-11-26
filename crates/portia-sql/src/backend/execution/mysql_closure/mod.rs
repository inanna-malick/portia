//! MySQL transactional write-reachability closure (`T_reach`), `SHOW GRANTS` metadata-visibility
//! proof, fail-closed `VIEW` -> base-table expansion, pre-execution `InnoDB` engine enforcement,
//! and session-isolated in-transaction secondary row-hash multiset delta computation
//! (`0` server-global `Innodb_rows_*` counters, `0` fail-open `continue` skips).

mod grants;
mod views;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use sqlparser::ast::{
    Delete, FromTable, ObjectName, Statement, TableFactor, TableWithJoins, Visit, Visitor,
};
use sqlparser::dialect::MySqlDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer, Word};
use sqlx::MySqlConnection;

pub(crate) use grants::{parse_mysql_show_grants, MySqlSessionGrants};
pub(crate) use views::{extract_mysql_view_backing_tables, wire_mysql_table_name};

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
    pub trigger_name: String,
    /// `None` when MariaDB/MySQL redacts `ACTION_STATEMENT` due to missing `TRIGGER` privilege.
    pub action_statement: Option<String>,
}

fn is_cascading_fk_rule(rule: &str) -> bool {
    matches!(
        rule.trim().to_ascii_uppercase().as_str(),
        "CASCADE" | "SET NULL" | "SET DEFAULT"
    )
}

pub(crate) fn resolve_mysql_obj_name(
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlVerifiedWriteClosure {
    /// Reflexive-transitive write-reachability base-table closure $R^*(root)$ (every table verified `InnoDB`).
    pub reachable: BTreeSet<(String, String)>,
    /// Non-empty-walk cascade/trigger/view-expanded base-table targets $R^+(root)$.
    pub cascade_or_trigger_targets: BTreeSet<(String, String)>,
}

/// Pure fail-closed verification and view-expanding BFS over `grants`, `table_meta`, `view_defs`,
/// `fks`, and `triggers`:
/// 1. Every visited base table requires schema-wide `SELECT + TRIGGER` (`ON sch.*` or `ON *.*`)
///    AND table-level `SELECT + TRIGGER` so neither `information_schema.TRIGGERS` nor incoming
///    child FKs in `information_schema.REFERENTIAL_CONSTRAINTS` can be filtered out by privileges.
/// 2. Missing `(sch, tbl)` in `table_meta` fails closed with [`GuardedWriteError::UnverifiableWriteClosure`]
///    (`0` `continue` skips).
/// 3. Reachable `VIEW` targets require `SHOW VIEW + SELECT` and non-empty `VIEW_DEFINITION`,
///    resolving all underlying relations into the BFS so their `InnoDB` engines, triggers, FKs,
///    and row-hash deltas are verified.
/// 4. Every resolved base table must use `ENGINE == 'InnoDB'`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_and_expand_mysql_write_closure(
    active_schema: &str,
    root: &QualifiedTableRef,
    grants: &MySqlSessionGrants,
    fks: &[MySqlCascadingFkEdge],
    triggers: &[MySqlTriggerDef],
    table_meta: &BTreeMap<(String, String), (String, Option<String>)>,
    view_defs: &BTreeMap<(String, String), Option<String>>,
) -> Result<MySqlVerifiedWriteClosure, GuardedWriteError> {
    let root_schema = root
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(active_schema)
        .to_string();
    let root_pair = (root_schema, root.table.clone());

    let mut reachable_base = BTreeSet::new();
    let mut cascade_or_trigger_targets = BTreeSet::new();
    let mut visited_relations = BTreeSet::new();
    let mut queue: VecDeque<((String, String), bool)> = VecDeque::new();
    queue.push_back((root_pair, false));

    while let Some(((sch, tbl), is_secondary)) = queue.pop_front() {
        let wire_tbl = wire_mysql_table_name(active_schema, &sch, &tbl);
        let Some((table_type, engine_opt)) = table_meta.get(&(sch.clone(), tbl.clone())) else {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_tbl,
                detail: "relation missing from information_schema.TABLES (non-existent or hidden by insufficient privileges)"
                    .to_string(),
            });
        };

        if table_type.eq_ignore_ascii_case("VIEW") {
            if !grants.has_show_view_and_select(&sch, &tbl) {
                return Err(GuardedWriteError::UnverifiableWriteClosure {
                    table: wire_tbl,
                    detail: "session user lacks SHOW VIEW + SELECT privileges required to resolve view backing tables"
                        .to_string(),
                });
            }
            let view_sql = view_defs
                .get(&(sch.clone(), tbl.clone()))
                .and_then(|v| v.as_deref())
                .unwrap_or("");
            let backing = extract_mysql_view_backing_tables(active_schema, &sch, &tbl, view_sql)?;
            if visited_relations.insert((sch.clone(), tbl.clone())) {
                for next in backing {
                    queue.push_back((next, true));
                }
            }
            continue;
        }

        if !table_type.eq_ignore_ascii_case("BASE TABLE") {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_tbl,
                detail: format!(
                    "unsupported MySQL relation TABLE_TYPE `{table_type}` in write closure"
                ),
            });
        }

        if !grants.has_table_select_and_trigger(&sch, &tbl) {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_tbl,
                detail: format!(
                    "session user lacks provable SELECT + TRIGGER privileges on `{sch}`.`{tbl}`"
                ),
            });
        }
        if !grants.has_schema_select_and_trigger(&sch) {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_tbl,
                detail: format!(
                    "session user lacks schema-wide SELECT + TRIGGER privileges on `{sch}`.* required to verify incoming foreign-key cascades and triggers"
                ),
            });
        }

        let engine = engine_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("UNKNOWN");
        if !engine.eq_ignore_ascii_case("InnoDB") {
            return Err(GuardedWriteError::NonTransactionalEngine {
                table: wire_tbl,
                engine: engine.to_string(),
            });
        }

        if is_secondary {
            cascade_or_trigger_targets.insert((sch.clone(), tbl.clone()));
        }
        reachable_base.insert((sch.clone(), tbl.clone()));
        if !visited_relations.insert((sch.clone(), tbl.clone())) {
            continue;
        }

        for fk in fks {
            if fk.parent_schema == sch
                && fk.parent_table == tbl
                && (is_cascading_fk_rule(&fk.update_rule) || is_cascading_fk_rule(&fk.delete_rule))
            {
                let next = (fk.child_schema.clone(), fk.child_table.clone());
                queue.push_back((next, true));
            }
        }
        for trig in triggers {
            if trig.event_schema == sch && trig.event_table == tbl {
                let Some(ref action_sql) = trig.action_statement else {
                    return Err(GuardedWriteError::UnverifiableWriteClosure {
                        table: wire_tbl,
                        detail: format!(
                            "information_schema.TRIGGERS returned NULL ACTION_STATEMENT for trigger `{}`",
                            trig.trigger_name
                        ),
                    });
                };
                if action_sql.trim().is_empty() {
                    return Err(GuardedWriteError::UnverifiableWriteClosure {
                        table: wire_tbl,
                        detail: format!(
                            "information_schema.TRIGGERS returned empty ACTION_STATEMENT for trigger `{}`",
                            trig.trigger_name
                        ),
                    });
                }
                for next in extract_mysql_trigger_write_targets(&trig.event_schema, action_sql)? {
                    queue.push_back((next, true));
                }
            }
        }
    }

    Ok(MySqlVerifiedWriteClosure {
        reachable: reachable_base,
        cascade_or_trigger_targets,
    })
}

pub(crate) const MYSQL_SECONDARY_HASH_MIN_CAP: usize = 16_384;
pub(crate) const MYSQL_SECONDARY_HASH_MAX_CAP: usize = 65_536;

pub(crate) fn mysql_secondary_hash_cap(max_write_rows: usize) -> usize {
    max_write_rows
        .saturating_mul(4)
        .clamp(MYSQL_SECONDARY_HASH_MIN_CAP, MYSQL_SECONDARY_HASH_MAX_CAP)
}

pub(crate) async fn query_mysql_session_grants(
    conn: &mut MySqlConnection,
    active_schema: &str,
) -> Result<MySqlSessionGrants, GuardedWriteError> {
    let rows: Vec<(String,)> = sqlx::query_as("SHOW GRANTS")
        .fetch_all(&mut *conn)
        .await?;
    let grant_lines: Vec<String> = rows.into_iter().map(|(line,)| line).collect();
    Ok(parse_mysql_show_grants(active_schema, &grant_lines))
}

pub(crate) async fn discover_and_verify_mysql_write_closure(
    conn: &mut MySqlConnection,
    active_schema: &str,
    resolved: &QualifiedTableRef,
    grants: &MySqlSessionGrants,
) -> Result<MySqlVerifiedWriteClosure, GuardedWriteError> {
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

    let trig_rows: Vec<(String, String, String, Option<String>)> = sqlx::query_as(
        "SELECT EVENT_OBJECT_SCHEMA, EVENT_OBJECT_TABLE, TRIGGER_NAME, ACTION_STATEMENT \
         FROM information_schema.TRIGGERS \
         WHERE EVENT_OBJECT_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')",
    )
    .fetch_all(&mut *conn)
    .await?;
    let triggers: Vec<MySqlTriggerDef> = trig_rows
        .into_iter()
        .map(
            |(event_schema, event_table, trigger_name, action_statement)| MySqlTriggerDef {
                event_schema,
                event_table,
                trigger_name,
                action_statement,
            },
        )
        .collect();

    // Collect metadata for all candidate schemas referenced by `root`, FKs, or trigger bodies,
    // plus iterative discovery if a view in schema S1 points to a base table in schema S2:
    let root_schema = resolved
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(active_schema)
        .to_string();
    let mut loaded_schemas = BTreeSet::new();
    let mut pending_schemas = VecDeque::from([root_schema]);
    for fk in &fks {
        pending_schemas.push_back(fk.parent_schema.clone());
        pending_schemas.push_back(fk.child_schema.clone());
    }
    for trig in &triggers {
        pending_schemas.push_back(trig.event_schema.clone());
        if let Some(ref sql) = trig.action_statement {
            if let Ok(targets) = extract_mysql_trigger_write_targets(&trig.event_schema, sql) {
                for (s, _) in targets {
                    pending_schemas.push_back(s);
                }
            }
        }
    }

    let mut table_meta: BTreeMap<(String, String), (String, Option<String>)> = BTreeMap::new();
    let mut view_defs: BTreeMap<(String, String), Option<String>> = BTreeMap::new();

    while let Some(sch) = pending_schemas.pop_front() {
        if sch.is_empty() || !loaded_schemas.insert(sch.clone()) {
            continue;
        }
        let rows: Vec<(String, String, Option<String>)> = sqlx::query_as(
            "SELECT TABLE_NAME, TABLE_TYPE, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA = ?",
        )
        .bind(&sch)
        .fetch_all(&mut *conn)
        .await?;
        let mut has_view = false;
        for (tbl, ttype, eng) in rows {
            if ttype.eq_ignore_ascii_case("VIEW") {
                has_view = true;
            }
            table_meta.insert((sch.clone(), tbl), (ttype, eng));
        }
        if has_view {
            let vrows: Vec<(String, Option<String>)> = sqlx::query_as(
                "SELECT TABLE_NAME, VIEW_DEFINITION FROM information_schema.VIEWS WHERE TABLE_SCHEMA = ?",
            )
            .bind(&sch)
            .fetch_all(&mut *conn)
            .await?;
            for (vtbl, vdef) in vrows {
                if let Some(ref def_sql) = vdef {
                    if let Ok(backing) =
                        extract_mysql_view_backing_tables(active_schema, &sch, &vtbl, def_sql)
                    {
                        for (bs, _) in backing {
                            if !loaded_schemas.contains(&bs) {
                                pending_schemas.push_back(bs);
                            }
                        }
                    }
                }
                view_defs.insert((sch.clone(), vtbl), vdef);
            }
        }
    }

    verify_and_expand_mysql_write_closure(
        active_schema,
        resolved,
        grants,
        &fks,
        &triggers,
        &table_meta,
        &view_defs,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTableMultisetDigest {
    pub count: i64,
    pub xor_hi: String,
    pub sum_lo: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTableSnapshot {
    pub digest: MySqlTableMultisetDigest,
    /// Exact per-row SHA-256 multiplicity map (`rh -> count`) when `digest.count <= hash_cap`,
    /// or `None` when table cardinality exceeds `hash_cap`.
    pub row_hashes: Option<BTreeMap<String, u64>>,
}

#[derive(Debug, Clone)]
pub(crate) struct MySqlPreWriteTableProbe {
    pub pair: (String, String),
    pub q_sch_tbl: String,
    pub row_sha_expr: String,
    pub pre: MySqlTableSnapshot,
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

/// Compute exact changed-row count transforming row-hash multiset `pre` into `post`.
pub(crate) fn compute_mysql_multiset_changed_rows(
    pre: &BTreeMap<String, u64>,
    post: &BTreeMap<String, u64>,
) -> usize {
    let mut removed: u64 = 0;
    let mut added: u64 = 0;
    for (h, &c_pre) in pre {
        let c_post = post.get(h).copied().unwrap_or(0);
        if c_pre > c_post {
            removed = removed.saturating_add(c_pre - c_post);
        }
    }
    for (h, &c_post) in post {
        let c_pre = pre.get(h).copied().unwrap_or(0);
        if c_post > c_pre {
            added = added.saturating_add(c_post - c_pre);
        }
    }
    let l1_sym_diff = removed.saturating_add(added);
    let net_count_diff = removed.abs_diff(added);
    debug_assert_eq!(
        l1_sym_diff.saturating_add(net_count_diff) / 2,
        removed.max(added)
    );
    usize::try_from(removed.max(added)).unwrap_or(usize::MAX)
}

pub(crate) fn evaluate_mysql_snapshot_delta(
    pair: &(String, String),
    pre: &MySqlTableSnapshot,
    post_digest: &MySqlTableMultisetDigest,
    post_hashes: Option<&BTreeMap<String, u64>>,
    max_write_rows: usize,
    prior_affected: usize,
) -> Result<usize, GuardedWriteError> {
    if pre.digest == *post_digest {
        return Ok(0);
    }
    let pre_n = u64::try_from(pre.digest.count.max(0)).unwrap_or(0);
    let post_n = u64::try_from(post_digest.count.max(0)).unwrap_or(0);
    let count_diff = usize::try_from(pre_n.abs_diff(post_n)).unwrap_or(usize::MAX);
    if prior_affected.saturating_add(count_diff) > max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded {
            affected: prior_affected.saturating_add(count_diff),
            max_write_rows,
        });
    }
    if pre_n == 0 {
        return Ok(usize::try_from(post_n).unwrap_or(usize::MAX));
    }
    if post_n == 0 {
        return Ok(usize::try_from(pre_n).unwrap_or(usize::MAX));
    }
    match (pre.row_hashes.as_ref(), post_hashes) {
        (Some(pre_map), Some(post_map)) => Ok(compute_mysql_multiset_changed_rows(pre_map, post_map).max(1)),
        _ => {
            let max_possible = usize::try_from(pre_n.max(post_n)).unwrap_or(usize::MAX);
            if prior_affected.saturating_add(max_possible) <= max_write_rows {
                Ok(max_possible.max(1))
            } else {
                Err(GuardedWriteError::Internal(format!(
                    "MySQL secondary table `{}.{}` mutated ({pre_n} -> {post_n} rows) above in-transaction row-hash snapshot cap; cannot verify max_write_rows={max_write_rows}",
                    pair.0, pair.1
                )))
            }
        }
    }
}

async fn query_mysql_table_digest(
    conn: &mut MySqlConnection,
    q_sch_tbl: &str,
    row_sha_expr: &str,
) -> Result<MySqlTableMultisetDigest, GuardedWriteError> {
    let digest_sql = format!(
        "SELECT CAST(COUNT(*) AS SIGNED), \
                CAST(COALESCE(BIT_XOR(CONV(SUBSTRING({row_sha_expr}, 1, 16), 16, 10)), 0) AS CHAR), \
                CAST(COALESCE(SUM(CONV(SUBSTRING({row_sha_expr}, 17, 15), 16, 10)), 0) AS CHAR) \
         FROM {q_sch_tbl}"
    );
    let (count, xor_hi, sum_lo): (i64, String, String) =
        sqlx::query_as(&digest_sql).fetch_one(&mut *conn).await?;
    Ok(MySqlTableMultisetDigest {
        count,
        xor_hi,
        sum_lo,
    })
}

async fn query_mysql_table_row_hashes(
    conn: &mut MySqlConnection,
    q_sch_tbl: &str,
    row_sha_expr: &str,
    hash_cap: usize,
) -> Result<Option<BTreeMap<String, u64>>, GuardedWriteError> {
    let limit = i64::try_from(hash_cap)
        .unwrap_or(i64::MAX - 1)
        .saturating_add(1);
    let hash_sql = format!(
        "SELECT CAST({row_sha_expr} AS CHAR CHARACTER SET ascii) COLLATE ascii_bin AS rh, \
                CAST(COUNT(*) AS SIGNED) AS cnt \
         FROM {q_sch_tbl} \
         GROUP BY rh \
         LIMIT ?"
    );
    // `COLLATE ascii_bin` sets `ColumnFlags::BINARY` in the MySQL/MariaDB wire protocol, so
    // `sqlx-mysql` types column 0 as binary (`Vec<u8>`) rather than text (`String`).
    let rows: Vec<(Vec<u8>, i64)> = sqlx::query_as(&hash_sql)
        .bind(limit)
        .fetch_all(&mut *conn)
        .await?;
    if rows.len() > hash_cap {
        return Ok(None);
    }
    let mut map = BTreeMap::new();
    for (rh, cnt) in rows {
        if cnt > 0 {
            map.insert(String::from_utf8_lossy(&rh).into_owned(), cnt as u64);
        }
    }
    Ok(Some(map))
}

pub(crate) async fn snapshot_mysql_pre_write_probes(
    conn: &mut MySqlConnection,
    active_schema: &str,
    targets: &BTreeSet<(String, String)>,
    max_write_rows: usize,
) -> Result<Vec<MySqlPreWriteTableProbe>, GuardedWriteError> {
    let hash_cap = mysql_secondary_hash_cap(max_write_rows);
    let mut probes = Vec::with_capacity(targets.len());
    for pair in targets {
        let cols: Vec<(String, String)> = sqlx::query_as(
            "SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS \
             WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION",
        )
        .bind(&pair.0)
        .bind(&pair.1)
        .fetch_all(&mut *conn)
        .await?;
        if cols.is_empty() {
            return Err(GuardedWriteError::UnverifiableWriteClosure {
                table: wire_mysql_table_name(active_schema, &pair.0, &pair.1),
                detail: "information_schema.COLUMNS returned 0 visible columns for reachable table"
                    .to_string(),
            });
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
        let row_sha_expr = format!(
            "SHA2(CAST(JSON_ARRAY({}) AS BINARY), 256)",
            col_exprs.join(", ")
        );
        let q_sch_tbl = format!(
            "{}.{}",
            SqlDialectKind::MySql.quote_ident(&pair.0),
            SqlDialectKind::MySql.quote_ident(&pair.1)
        );
        let digest = query_mysql_table_digest(&mut *conn, &q_sch_tbl, &row_sha_expr).await?;
        let row_hashes = if digest.count <= 0 {
            Some(BTreeMap::new())
        } else if u64::try_from(digest.count).unwrap_or(u64::MAX) <= hash_cap as u64 {
            query_mysql_table_row_hashes(&mut *conn, &q_sch_tbl, &row_sha_expr, hash_cap).await?
        } else {
            None
        };
        probes.push(MySqlPreWriteTableProbe {
            pair: pair.clone(),
            q_sch_tbl,
            row_sha_expr,
            pre: MySqlTableSnapshot { digest, row_hashes },
        });
    }
    Ok(probes)
}

pub(crate) async fn evaluate_mysql_post_write_deltas(
    conn: &mut MySqlConnection,
    active_schema: &str,
    root_pair: &(String, String),
    drv_affected: usize,
    pre_probes: &[MySqlPreWriteTableProbe],
    max_write_rows: usize,
) -> Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let hash_cap = mysql_secondary_hash_cap(max_write_rows);
    let mut root_affected = drv_affected;
    let mut secondary_sum = 0usize;
    let mut mutated_secondary = BTreeSet::new();

    for probe in pre_probes {
        let is_root = &probe.pair == root_pair;
        let prior_affected = if is_root {
            0
        } else {
            root_affected.saturating_add(secondary_sum)
        };
        let post_digest =
            query_mysql_table_digest(&mut *conn, &probe.q_sch_tbl, &probe.row_sha_expr).await?;
        if probe.pre.digest == post_digest {
            continue;
        }
        let pre_n = u64::try_from(probe.pre.digest.count.max(0)).unwrap_or(0);
        let post_n = u64::try_from(post_digest.count.max(0)).unwrap_or(0);
        let count_diff = usize::try_from(pre_n.abs_diff(post_n)).unwrap_or(usize::MAX);
        if prior_affected.saturating_add(count_diff) > max_write_rows {
            return Err(GuardedWriteError::WriteRowCapExceeded {
                affected: prior_affected.saturating_add(count_diff),
                max_write_rows,
            });
        }
        let post_hashes = if pre_n == 0 || post_n == 0 {
            None
        } else if probe.pre.row_hashes.is_some() && post_n <= hash_cap as u64 {
            query_mysql_table_row_hashes(
                &mut *conn,
                &probe.q_sch_tbl,
                &probe.row_sha_expr,
                hash_cap,
            )
            .await?
        } else {
            None
        };
        let changed = evaluate_mysql_snapshot_delta(
            &probe.pair,
            &probe.pre,
            &post_digest,
            post_hashes.as_ref(),
            max_write_rows,
            prior_affected,
        )?;
        if is_root {
            root_affected = root_affected.max(changed);
        } else if changed > 0 {
            secondary_sum = secondary_sum.saturating_add(changed);
            mutated_secondary.insert(QualifiedTableRef {
                schema: (probe.pair.0 != active_schema).then(|| probe.pair.0.clone()),
                table: probe.pair.1.clone(),
            });
        }
    }

    Ok((root_affected.saturating_add(secondary_sum), mutated_secondary))
}
