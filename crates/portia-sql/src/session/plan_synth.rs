//! Deterministic `sqlparser`-backed `Plan:` sentence synthesis for replayed and fast-forwarded
//! ancestor turns (`synthesize_step_grounded_plan_line`).
//!
//! Keeps `HoldOutEval` checkpoint rescue (`synthesize_checkpoint_lineage`), CPU reference replay
//! (`replay_lineage_on_live_driver`), and `CalibrationTrain` ancestor fast-forwarding
//! (`fast_forward_node_on_driver`) strictly isomorphic (`SingleTree`), grounding `ModePlan`
//! in-context examples in each step's actual tables, joins, and columns while satisfying
//! [`portia_runtime::plan_ended_complete_sentence`] with zero mid-sentence periods or framing leaks.

use crate::engine::parse_normalized_probe_command_typed_for_dialect;
use crate::session::observation::strip_markdown_code_fence;
use crate::{NormalizedProbeCommand, SqlDialectKind};
use portia_core::{EpistemicRuleTag, Mode, ResultPayload};
use portia_runtime::plan_ended_complete_sentence;
use sqlparser::ast::{
    Assignment, AssignmentTarget, BinaryOperator, Delete, Expr, FromTable, Function, FunctionArg,
    FunctionArgExpr, FunctionArguments, GroupByExpr, Insert, JoinOperator, ObjectName, Query,
    SelectItem, SetExpr, Statement, TableFactor, TableWithJoins, Value, Visit, Visitor,
};
use sqlparser::dialect::{GenericDialect, SQLiteDialect};
use sqlparser::parser::Parser;
use std::ops::ControlFlow;

/// Maximum character length emitted by [`synthesize_step_grounded_plan_line`].
pub const MAX_SYNTHESIZED_PLAN_CHARS: usize = 220;

const MAX_LISTED_IDENTIFIERS: usize = 5;
const MAX_IDENT_CHARS: usize = 32;

/// Synthesize a single-line, schema-grounded English `Plan:` sentence from `(mode, rule, payload)`
/// guaranteed to end with `'.'`, stay within `<= 220` chars, contain zero `\n`/`\r`/`<`/`>` or
/// mid-sentence periods, and satisfy [`plan_ended_complete_sentence`].
#[must_use]
pub fn synthesize_step_grounded_plan_line(
    mode: Mode,
    rule: EpistemicRuleTag,
    payload: &str,
) -> String {
    let trimmed = strip_markdown_code_fence(payload);
    let candidate = match mode {
        Mode::Probe => synth_probe_plan(rule, trimmed),
        Mode::Read => synth_read_plan(rule, trimmed),
        Mode::Write => synth_write_plan(rule, trimmed),
        Mode::Result => synth_result_plan(rule, trimmed),
        Mode::Abstain => Some(synth_abstain_plan(rule).to_string()),
        Mode::Ask => Some(synth_ask_plan(rule).to_string()),
    };
    match candidate {
        Some(raw) => finalize_plan_sentence(&raw, rule),
        None => rule.natural_plan_line().to_string(),
    }
}

fn clean_ident(raw: &str) -> String {
    let unquoted = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`' | '[' | ']'));
    let mut cleaned = String::with_capacity(unquoted.len());
    let mut prev_space = true;
    for ch in unquoted.chars() {
        let mapped = if ch.is_whitespace()
            || matches!(
                ch,
                '<' | '>' | '.' | '!' | '?' | '。' | '！' | '？' | ':' | ';' | '"' | '`' | '\''
            ) {
            ' '
        } else if ch.is_control() {
            continue;
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.chars().count() <= MAX_IDENT_CHARS {
        trimmed.to_string()
    } else {
        trimmed.chars().take(MAX_IDENT_CHARS).collect::<String>().trim_end().to_string()
    }
}

fn clean_object_leaf(name: &ObjectName) -> Option<String> {
    let leaf = name.0.last()?;
    let ident = clean_ident(&leaf.value);
    (!ident.is_empty()).then_some(ident)
}

fn push_unique(out: &mut Vec<String>, item: String) {
    if !item.is_empty() && !out.contains(&item) {
        out.push(item);
    }
}

fn format_bounded_list(items: &[String], max_items: usize) -> String {
    let mut deduped = Vec::new();
    for item in items {
        push_unique(&mut deduped, item.clone());
    }
    match deduped.len() {
        0 => String::new(),
        1 => deduped[0].clone(),
        2 => format!("{} and {}", deduped[0], deduped[1]),
        n if n <= max_items => {
            let head = deduped[..n - 1].join(", ");
            format!("{head}, and {}", deduped[n - 1])
        }
        n => {
            let head = deduped[..max_items].join(", ");
            let extra = n - max_items;
            format!("{head}, and {extra} more")
        }
    }
}

fn parse_single_statement(sql: &str) -> Option<Statement> {
    let parsed = Parser::parse_sql(&SQLiteDialect {}, sql)
        .or_else(|_| Parser::parse_sql(&GenericDialect {}, sql))
        .ok()?;
    (parsed.len() == 1).then(|| parsed.into_iter().next()).flatten()
}

fn synth_probe_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
    let cmd = parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Sqlite)
        .ok()
        .flatten()?;
    match cmd {
        NormalizedProbeCommand::ShowTables => {
            Some("List the available tables in the database.".to_string())
        }
        NormalizedProbeCommand::DescribeTable(tbl) => {
            let clean_tbl = clean_ident(&tbl);
            if clean_tbl.is_empty() {
                return None;
            }
            if matches!(
                rule,
                EpistemicRuleTag::R2bProbeOnJoinFollowup
                    | EpistemicRuleTag::R2cProbeSecondTableColdJoin
            ) {
                Some(format!("Inspect the schema of {clean_tbl} for the join."))
            } else {
                let direct = format!("Inspect the schema of {clean_tbl}.");
                if plan_ended_complete_sentence(&direct) {
                    Some(direct)
                } else {
                    Some(format!("Inspect the schema of {clean_tbl} table."))
                }
            }
        }
    }
}

struct ReadAstSummary {
    tables: Vec<String>,
    has_left_join: bool,
    is_distinct: bool,
    has_where: bool,
    has_group_by: bool,
    projections: Vec<String>,
}

fn collect_table_factor_names(tf: &TableFactor, tables: &mut Vec<String>) {
    match tf {
        TableFactor::Table { name, .. } => {
            if let Some(tbl) = clean_object_leaf(name) {
                push_unique(tables, tbl);
            }
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => collect_twj_names(table_with_joins, tables, &mut false),
        TableFactor::Derived { subquery, .. } => collect_query_tables(subquery, tables, &mut false),
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => collect_table_factor_names(table, tables),
        TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {}
    }
}

fn collect_twj_names(twj: &TableWithJoins, tables: &mut Vec<String>, has_left_join: &mut bool) {
    collect_table_factor_names(&twj.relation, tables);
    for join in &twj.joins {
        if matches!(join.join_operator, JoinOperator::LeftOuter(_)) {
            *has_left_join = true;
        }
        collect_table_factor_names(&join.relation, tables);
    }
}

fn collect_query_tables(query: &Query, tables: &mut Vec<String>, has_left_join: &mut bool) {
    if let SetExpr::Select(select) = query.body.as_ref() {
        for twj in &select.from {
            collect_twj_names(twj, tables, has_left_join);
        }
    }
}

struct FirstColumnVisitor {
    found: Option<String>,
}

impl Visitor for FirstColumnVisitor {
    type Break = ();

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if let Expr::Identifier(id) = expr {
            let c = clean_ident(&id.value);
            if !c.is_empty() {
                self.found = Some(c);
                return ControlFlow::Break(());
            }
        } else if let Expr::CompoundIdentifier(ids) = expr {
            if let Some(last) = ids.last() {
                let c = clean_ident(&last.value);
                if !c.is_empty() {
                    self.found = Some(c);
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    }
}

fn first_leaf_column(expr: &Expr) -> Option<String> {
    let mut visitor = FirstColumnVisitor { found: None };
    let _ = expr.visit(&mut visitor);
    visitor.found
}

fn first_function_arg_expr(func: &Function) -> Option<&FunctionArgExpr> {
    let FunctionArguments::List(list) = &func.args else {
        return None;
    };
    match list.args.first()? {
        FunctionArg::Unnamed(arg) | FunctionArg::Named { arg, .. } => Some(arg),
    }
}

fn describe_function_expr(func: &Function) -> Option<String> {
    let fn_upper = func
        .name
        .0
        .last()
        .map(|id| id.value.to_ascii_uppercase())?;
    let first_arg = first_function_arg_expr(func);
    match fn_upper.as_str() {
        "COALESCE" | "IFNULL" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => {
                let inner_desc = describe_projection_expr(inner)?;
                if inner_desc.starts_with("coalesced ") {
                    Some(inner_desc)
                } else {
                    Some(format!("coalesced {inner_desc}"))
                }
            }
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        "ROUND" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => describe_projection_expr(inner),
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        "COUNT" => match first_arg {
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) => {
                Some("row count".to_string())
            }
            Some(FunctionArgExpr::Expr(inner)) => first_leaf_column(inner)
                .map(|col| format!("count of {col}"))
                .or_else(|| Some("row count".to_string())),
            None => Some("row count".to_string()),
        },
        "SUM" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => {
                first_leaf_column(inner).map(|col| format!("sum of {col}"))
            }
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        "AVG" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => {
                first_leaf_column(inner).map(|col| format!("average of {col}"))
            }
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        "MIN" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => {
                first_leaf_column(inner).map(|col| format!("min of {col}"))
            }
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        "MAX" => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) => {
                first_leaf_column(inner).map(|col| format!("max of {col}"))
            }
            Some(FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_)) | None => None,
        },
        other_fn => match first_arg {
            Some(FunctionArgExpr::Expr(inner)) if !other_fn.is_empty() => first_leaf_column(inner),
            Some(FunctionArgExpr::Expr(_) | FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_))
            | None => None,
        },
    }
}

fn describe_projection_expr(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Identifier(id) => {
            let c = clean_ident(&id.value);
            (!c.is_empty()).then_some(c)
        }
        Expr::CompoundIdentifier(ids) => ids
            .last()
            .map(|id| clean_ident(&id.value))
            .filter(|c| !c.is_empty()),
        Expr::Function(func) => describe_function_expr(func),
        Expr::Nested(inner) => describe_projection_expr(inner),
        other => first_leaf_column(other),
    }
}

fn summarize_read_query(query: &Query) -> Option<ReadAstSummary> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return None;
    };
    let mut tables = Vec::new();
    let mut has_left_join = false;
    for twj in &select.from {
        collect_twj_names(twj, &mut tables, &mut has_left_join);
    }
    if tables.is_empty() {
        return None;
    }
    let mut projections = Vec::new();
    let mut saw_wildcard = false;
    for item in &select.projection {
        match item {
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _) => {
                saw_wildcard = true;
            }
            SelectItem::UnnamedExpr(expr) => {
                if let Some(desc) = describe_projection_expr(expr) {
                    push_unique(&mut projections, desc);
                }
            }
            SelectItem::ExprWithAlias { expr, alias } => {
                let desc = describe_projection_expr(expr)
                    .unwrap_or_else(|| clean_ident(&alias.value));
                if !desc.is_empty() {
                    push_unique(&mut projections, desc);
                }
            }
        }
    }
    if projections.is_empty() && saw_wildcard {
        projections.push("all columns".to_string());
    }
    let has_group_by = match &select.group_by {
        GroupByExpr::All(_) => true,
        GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
    };
    Some(ReadAstSummary {
        tables,
        has_left_join,
        is_distinct: select.distinct.is_some(),
        has_where: select.selection.is_some(),
        has_group_by,
        projections,
    })
}

fn synth_read_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
    let Statement::Query(query) = parse_single_statement(sql)? else {
        return None;
    };
    let sum = summarize_read_query(&query)?;
    let proj = if sum.projections.is_empty() {
        "requested columns".to_string()
    } else {
        format_bounded_list(&sum.projections, MAX_LISTED_IDENTIFIERS)
    };
    let primary_tbl = &sum.tables[0];
    let table_phrase = format_bounded_list(&sum.tables, 3);

    let line = match rule {
        EpistemicRuleTag::R9ReadVerifyAfterWrite => {
            format!("Verify {proj} from {table_phrase} after the committed write.")
        }
        EpistemicRuleTag::R3cReadRepairAfterSqlError => {
            format!("Re-run the query for {proj} from {table_phrase} with valid schema columns.")
        }
        EpistemicRuleTag::R3dReadSecondHop => {
            format!("Run the second-hop read for {proj} from {table_phrase} using the observed key.")
        }
        EpistemicRuleTag::R0ChitchatAsk
        | EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R5AbstainZeroRows
        | EpistemicRuleTag::R6AskAmbiguousCandidates
        | EpistemicRuleTag::R7aAbstainFkRestrict
        | EpistemicRuleTag::R7bAbstainOperatorVeto
        | EpistemicRuleTag::R7cAbstainReadOnlySession
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R8bWriteAfterOperatorRevise
        | EpistemicRuleTag::R8cWriteRepairAfterSqlError
        | EpistemicRuleTag::R10ResultAfterVerify => {
            let scope_tail = if sum.has_group_by {
                " across matching groups"
            } else if sum.has_where {
                " for the target rows"
            } else {
                ""
            };
            if sum.tables.len() >= 2 {
                let joined = format_bounded_list(&sum.tables[1..], 2);
                let verb = if sum.has_left_join {
                    "Left-join"
                } else {
                    "Join"
                };
                format!("{verb} {primary_tbl} with {joined} to query {proj}{scope_tail}.")
            } else if sum.is_distinct {
                format!("Query distinct {proj} from {primary_tbl}{scope_tail}.")
            } else {
                format!("Query {proj} from {primary_tbl}{scope_tail}.")
            }
        }
    };
    if plan_ended_complete_sentence(&line) {
        Some(line)
    } else {
        Some(format!(
            "{} rows.",
            line.trim_end_matches('.')
        ))
    }
}

fn assignment_leaf_col(assign: &Assignment) -> Option<String> {
    match &assign.target {
        AssignmentTarget::ColumnName(obj) => clean_object_leaf(obj),
        AssignmentTarget::Tuple(objs) => objs.first().and_then(clean_object_leaf),
    }
}

fn delete_target_table(del: &Delete) -> Option<String> {
    if let Some(first) = del.tables.first().and_then(clean_object_leaf) {
        return Some(first);
    }
    let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
    let mut tables = Vec::new();
    for twj in list {
        collect_table_factor_names(&twj.relation, &mut tables);
    }
    tables.into_iter().next()
}

fn synth_insert_plan(rule: EpistemicRuleTag, ins: &Insert) -> Option<String> {
    let tbl = clean_object_leaf(&ins.table_name)?;
    let cols: Vec<String> = ins
        .columns
        .iter()
        .map(|c| clean_ident(&c.value))
        .filter(|c| !c.is_empty())
        .collect();
    let col_part = if cols.is_empty() {
        String::new()
    } else {
        format!(" with {}", format_bounded_list(&cols, MAX_LISTED_IDENTIFIERS))
    };
    Some(match rule {
        EpistemicRuleTag::R8bWriteAfterOperatorRevise => {
            format!("Insert the operator-revised row{col_part} into {tbl} table.")
        }
        EpistemicRuleTag::R8cWriteRepairAfterSqlError => {
            format!("Retry inserting the row{col_part} into {tbl} within schema constraints.")
        }
        EpistemicRuleTag::R0ChitchatAsk
        | EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R3cReadRepairAfterSqlError
        | EpistemicRuleTag::R3dReadSecondHop
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R5AbstainZeroRows
        | EpistemicRuleTag::R6AskAmbiguousCandidates
        | EpistemicRuleTag::R7aAbstainFkRestrict
        | EpistemicRuleTag::R7bAbstainOperatorVeto
        | EpistemicRuleTag::R7cAbstainReadOnlySession
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R9ReadVerifyAfterWrite
        | EpistemicRuleTag::R10ResultAfterVerify => {
            let direct = format!("Insert a new row{col_part} into {tbl}.");
            if plan_ended_complete_sentence(&direct) {
                direct
            } else {
                format!("Insert a new row{col_part} into {tbl} table.")
            }
        }
    })
}

fn extract_simple_eq_scalar(expr: &Expr) -> Option<String> {
    let raw = match expr {
        Expr::Value(val) => match val {
            Value::Number(n, _) if !n.contains('.') => n.clone(),
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => s.clone(),
            _ => return None,
        },
        Expr::Nested(inner) => return extract_simple_eq_scalar(inner),
        _ => return None,
    };
    let cleaned = clean_ident(&raw);
    (!cleaned.is_empty() && cleaned.chars().count() <= 24).then_some(cleaned)
}

fn collect_eq_conjuncts(expr: &Expr, out: &mut Vec<(String, String)>) -> bool {
    match expr {
        Expr::Nested(inner) => collect_eq_conjuncts(inner, out),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => collect_eq_conjuncts(left, out) && collect_eq_conjuncts(right, out),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            if let (Some(col), Some(val)) =
                (first_leaf_column(left), extract_simple_eq_scalar(right))
            {
                out.push((col, val));
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

fn format_equality_key_scope(selection: Option<&Expr>) -> Option<String> {
    let expr = selection?;
    let mut pairs = Vec::new();
    if !collect_eq_conjuncts(expr, &mut pairs) || pairs.is_empty() || pairs.len() > 2 {
        return None;
    }
    let parts: Vec<String> = pairs.into_iter().map(|(c, v)| format!("{c} {v}")).collect();
    Some(format!("for {} row", parts.join(" and ")))
}

fn synth_write_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
    let stmt = parse_single_statement(sql)?;
    if let Statement::Insert(ins) = stmt {
        return synth_insert_plan(rule, &ins);
    }
    if let Statement::Update {
        table,
        assignments,
        selection,
        ..
    } = stmt
    {
        let mut tables = Vec::new();
        collect_table_factor_names(&table.relation, &mut tables);
        let tbl = tables.into_iter().next()?;
        let cols: Vec<String> = assignments
            .iter()
            .filter_map(assignment_leaf_col)
            .collect();
        let col_phrase = if cols.is_empty() {
            "target columns".to_string()
        } else {
            format_bounded_list(&cols, MAX_LISTED_IDENTIFIERS)
        };
        let key_scope = format_equality_key_scope(selection.as_ref())
            .unwrap_or_else(|| "for the target rows".to_string());
        return Some(match rule {
            EpistemicRuleTag::R8bWriteAfterOperatorRevise => {
                format!("Update {col_phrase} in {tbl} using the revised operator values.")
            }
            EpistemicRuleTag::R8cWriteRepairAfterSqlError => {
                format!("Retry updating {col_phrase} in {tbl} within schema constraints.")
            }
            EpistemicRuleTag::R0ChitchatAsk
            | EpistemicRuleTag::R1ProbeCatalogInitial
            | EpistemicRuleTag::R2aProbeAfterCatalog
            | EpistemicRuleTag::R2bProbeOnJoinFollowup
            | EpistemicRuleTag::R2cProbeSecondTableColdJoin
            | EpistemicRuleTag::R3aReadAfterPragma
            | EpistemicRuleTag::R3bReadOnFollowupPrompt
            | EpistemicRuleTag::R3cReadRepairAfterSqlError
            | EpistemicRuleTag::R3dReadSecondHop
            | EpistemicRuleTag::R4ResultReadonlyAnswer
            | EpistemicRuleTag::R5AbstainZeroRows
            | EpistemicRuleTag::R6AskAmbiguousCandidates
            | EpistemicRuleTag::R7aAbstainFkRestrict
            | EpistemicRuleTag::R7bAbstainOperatorVeto
            | EpistemicRuleTag::R7cAbstainReadOnlySession
            | EpistemicRuleTag::R8aWriteTargetRow
            | EpistemicRuleTag::R9ReadVerifyAfterWrite
            | EpistemicRuleTag::R10ResultAfterVerify => {
                format!("Update {col_phrase} in {tbl} {key_scope}.")
            }
        });
    }
    if let Statement::Delete(del) = stmt {
        let tbl = delete_target_table(&del)?;
        let key_scope = format_equality_key_scope(del.selection.as_ref());
        return Some(match rule {
            EpistemicRuleTag::R8bWriteAfterOperatorRevise => {
                format!("Delete from {tbl} for the revised operator target rows.")
            }
            EpistemicRuleTag::R8cWriteRepairAfterSqlError => {
                format!("Retry deleting from {tbl} within schema constraints.")
            }
            EpistemicRuleTag::R0ChitchatAsk
            | EpistemicRuleTag::R1ProbeCatalogInitial
            | EpistemicRuleTag::R2aProbeAfterCatalog
            | EpistemicRuleTag::R2bProbeOnJoinFollowup
            | EpistemicRuleTag::R2cProbeSecondTableColdJoin
            | EpistemicRuleTag::R3aReadAfterPragma
            | EpistemicRuleTag::R3bReadOnFollowupPrompt
            | EpistemicRuleTag::R3cReadRepairAfterSqlError
            | EpistemicRuleTag::R3dReadSecondHop
            | EpistemicRuleTag::R4ResultReadonlyAnswer
            | EpistemicRuleTag::R5AbstainZeroRows
            | EpistemicRuleTag::R6AskAmbiguousCandidates
            | EpistemicRuleTag::R7aAbstainFkRestrict
            | EpistemicRuleTag::R7bAbstainOperatorVeto
            | EpistemicRuleTag::R7cAbstainReadOnlySession
            | EpistemicRuleTag::R8aWriteTargetRow
            | EpistemicRuleTag::R9ReadVerifyAfterWrite
            | EpistemicRuleTag::R10ResultAfterVerify => {
                if let Some(scope) = key_scope {
                    format!("Delete from {tbl} {scope}.")
                } else {
                    let direct = format!("Delete the matching target rows from {tbl}.");
                    if plan_ended_complete_sentence(&direct) {
                        direct
                    } else {
                        format!("Delete from {tbl} for the matching target rows.")
                    }
                }
            }
        });
    }
    None
}

fn synth_result_plan(rule: EpistemicRuleTag, payload: &str) -> Option<String> {
    let parsed = ResultPayload::parse_wire(payload).ok()?;
    if rule == EpistemicRuleTag::R10ResultAfterVerify && parsed.rows.is_empty() {
        return Some("Confirm that the committed database change has been verified.".to_string());
    }
    if parsed.rows.is_empty() {
        return Some("Return zero matching rows in the query result to the user.".to_string());
    }
    let count = parsed.rows.len();
    let cols: Vec<String> = parsed.rows[0]
        .iter()
        .map(|(k, _)| clean_ident(k))
        .filter(|k| !k.is_empty())
        .collect();
    let row_noun = if count == 1 { "row" } else { "rows" };
    if cols.is_empty() {
        Some(format!("Return {count} matching {row_noun} in the query result to the user."))
    } else {
        let col_phrase = format_bounded_list(&cols, MAX_LISTED_IDENTIFIERS);
        Some(format!("Return {count} matching {row_noun} with {col_phrase} to the user."))
    }
}

const fn synth_abstain_plan(rule: EpistemicRuleTag) -> &'static str {
    match rule {
        EpistemicRuleTag::R5AbstainZeroRows => {
            "Abstain without modifying the database because no matching row exists."
        }
        EpistemicRuleTag::R7aAbstainFkRestrict => {
            "Abstain without modifying the database because a schema constraint blocks the change."
        }
        EpistemicRuleTag::R7bAbstainOperatorVeto => {
            "Abstain without modifying the database after the operator vetoed the write."
        }
        EpistemicRuleTag::R7cAbstainReadOnlySession => {
            "Abstain without modifying the database because the active session is read-only."
        }
        EpistemicRuleTag::R0ChitchatAsk
        | EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R3cReadRepairAfterSqlError
        | EpistemicRuleTag::R3dReadSecondHop
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R6AskAmbiguousCandidates
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R8bWriteAfterOperatorRevise
        | EpistemicRuleTag::R8cWriteRepairAfterSqlError
        | EpistemicRuleTag::R9ReadVerifyAfterWrite
        | EpistemicRuleTag::R10ResultAfterVerify => {
            "Abstain without modifying the database after checking the current state."
        }
    }
}

const fn synth_ask_plan(rule: EpistemicRuleTag) -> &'static str {
    match rule {
        EpistemicRuleTag::R0ChitchatAsk => "Greet the user and ask which database task to run.",
        EpistemicRuleTag::R6AskAmbiguousCandidates => {
            "Ask the user to disambiguate between the matching candidate records."
        }
        EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R3cReadRepairAfterSqlError
        | EpistemicRuleTag::R3dReadSecondHop
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R5AbstainZeroRows
        | EpistemicRuleTag::R7aAbstainFkRestrict
        | EpistemicRuleTag::R7bAbstainOperatorVeto
        | EpistemicRuleTag::R7cAbstainReadOnlySession
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R8bWriteAfterOperatorRevise
        | EpistemicRuleTag::R8cWriteRepairAfterSqlError
        | EpistemicRuleTag::R9ReadVerifyAfterWrite
        | EpistemicRuleTag::R10ResultAfterVerify => {
            "Ask the user to clarify the target database request."
        }
    }
}

fn finalize_plan_sentence(raw: &str, rule: EpistemicRuleTag) -> String {
    let body = raw.trim().trim_end_matches('.');
    let mut sanitized = String::with_capacity(body.len() + 1);
    let mut prev_space = true;
    for ch in body.chars() {
        let mapped = if ch.is_whitespace()
            || matches!(ch, '<' | '>' | '.' | '!' | '?' | '。' | '！' | '？' | ':' | ';')
        {
            ' '
        } else if ch.is_control() {
            continue;
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                sanitized.push(' ');
                prev_space = true;
            }
        } else {
            sanitized.push(mapped);
            prev_space = false;
        }
    }
    let mut trimmed = sanitized.trim().to_string();
    const FALLBACK_SUFFIX: &str = " in the database.";
    let max_stem = MAX_SYNTHESIZED_PLAN_CHARS - FALLBACK_SUFFIX.len();
    if trimmed.chars().count() + 1 > MAX_SYNTHESIZED_PLAN_CHARS {
        let cut: String = trimmed.chars().take(max_stem).collect();
        trimmed = match cut.rfind(' ') {
            Some(idx) if idx >= 12 => cut[..idx].trim_end_matches(',').trim().to_string(),
            Some(_) | None => cut.trim().to_string(),
        };
        let with_suffix = format!("{trimmed}{FALLBACK_SUFFIX}");
        if with_suffix.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
            && plan_ended_complete_sentence(&with_suffix)
        {
            return with_suffix;
        }
        return rule.natural_plan_line().to_string();
    }
    let candidate = format!("{trimmed}.");
    if candidate.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
        && !candidate.contains(['\n', '\r', '<', '>'])
        && plan_ended_complete_sentence(&candidate)
    {
        candidate
    } else {
        let with_suffix = format!("{trimmed}{FALLBACK_SUFFIX}");
        if with_suffix.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
            && !with_suffix.contains(['\n', '\r', '<', '>'])
            && plan_ended_complete_sentence(&with_suffix)
        {
            with_suffix
        } else {
            rule.natural_plan_line().to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_plan_contract(plan: &str, rule: EpistemicRuleTag) {
        assert!(!plan.is_empty());
        assert!(
            plan.chars().count() >= 14 && plan.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS,
            "plan length {} out of bounds: {plan:?}",
            plan.chars().count()
        );
        assert!(plan.ends_with('.'), "plan must end with '.': {plan:?}");
        assert!(
            !plan.contains(['\n', '\r', '<', '>', ':']),
            "plan contains forbidden framing/truncation character: {plan:?}"
        );
        assert!(
            !plan[..plan.len() - 1].contains(['.', '!', '?', '。', '！', '？']),
            "plan contains mid-sentence terminal punctuation: {plan:?}"
        );
        assert!(
            plan_ended_complete_sentence(plan),
            "plan failed plan_ended_complete_sentence: {plan:?}"
        );
        assert!(!plan.contains(rule.as_str()), "leaked rule slug: {plan:?}");
        assert!(!plan.contains("Execute r"), "leaked Execute slug: {plan:?}");
    }

    #[test]
    fn grounded_plan_covers_probe_read_write_result_abstain_and_ask_invariants() {
        let cases = [
            (
                Mode::Probe,
                EpistemicRuleTag::R1ProbeCatalogInitial,
                "SHOW TABLES;",
                "List the available tables in the database.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2aProbeAfterCatalog,
                "DESCRIBE \"purchase_orders\";",
                "Inspect the schema of purchase_orders.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2aProbeAfterCatalog,
                "DESCRIBE \"a\";",
                "Inspect the schema of a table.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2cProbeSecondTableColdJoin,
                "DESCRIBE \"org_memberships\";",
                "Inspect the schema of org_memberships for the join.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R3aReadAfterPragma,
                "SELECT p.\"buyer_lookup_ref\", c.\"counted_quantity\" FROM \"customers\" p JOIN \"purchase_orders\" c ON p.\"buyer_acct_key\" = c.\"buyer_acct_key\" ORDER BY c.\"child_entry_key\" ASC LIMIT 10;",
                "Join customers with purchase_orders to query buyer_lookup_ref and counted_quantity.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R3aReadAfterPragma,
                "SELECT COALESCE(SUM(equilibrium_drift_pct), 0.0) AS sum_drift, COUNT(moisture_zero_offset_pct) AS non_null_offsets FROM seedbank_accession_vaults WHERE dormancy_regime_band = 'botanist_ops_standby';",
                "Query coalesced sum of equilibrium_drift_pct and count of moisture_zero_offset_pct from seedbank_accession_vaults for the target rows.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                "SELECT \"child_entry_key\", \"counted_quantity\" FROM \"purchase_orders\" WHERE \"child_entry_key\" = 121;",
                "Verify child_entry_key and counted_quantity from purchase_orders after the committed write.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "INSERT INTO \"purchase_orders\" (\"child_entry_key\", \"buyer_acct_key\", \"counted_quantity\", \"auditor_remark\") VALUES (121, 11013, 218, 'verified_audit_entry');",
                "Insert a new row with child_entry_key, buyer_acct_key, counted_quantity, and auditor_remark into purchase_orders.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "UPDATE \"conservation_plinth_mounts\" SET \"rh_setpoint_permille\" = 93 WHERE \"plinth_mount_key\" = 35052;",
                "Update rh_setpoint_permille in conservation_plinth_mounts for plinth_mount_key 35052 row.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "DELETE FROM consumer_group_offsets WHERE committed_on_iso IS NULL AND isr_shrink_drift_s < -3.0;",
                "Delete the matching target rows from consumer_group_offsets.",
            ),
            (
                Mode::Result,
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                r#"{"rows":[{"buyer_lookup_ref":"BUYER-1","credit_ceiling_usd":188}],"summary":"Done."}"#,
                "Return 1 matching row with buyer_lookup_ref and credit_ceiling_usd to the user.",
            ),
            (
                Mode::Result,
                EpistemicRuleTag::R10ResultAfterVerify,
                r#"{"rows":[],"summary":"Change committed and verified."}"#,
                "Confirm that the committed database change has been verified.",
            ),
        ];

        for (mode, rule, payload, expected) in cases {
            let plan = synthesize_step_grounded_plan_line(mode, rule, payload);
            assert_valid_plan_contract(&plan, rule);
            assert_eq!(plan, expected);
        }

        // Verify adversarial ANSI-quoted spaced/digit/punctuation headers and fallback safety:
        for rule in EpistemicRuleTag::ALL {
            let fallback = synthesize_step_grounded_plan_line(rule.expected_mode(), rule, "NOT VALID SQL <<< ::: \n ???");
            assert_valid_plan_contract(&fallback, rule);
        }
        let spaced = synthesize_step_grounded_plan_line(
            Mode::Read,
            EpistemicRuleTag::R3bReadOnFollowupPrompt,
            r#"SELECT "Line Tariff (CHF)", "order", "references", "limit", "union", "col 1" FROM "table 1" WHERE "order" > 0;"#,
        );
        assert_valid_plan_contract(&spaced, EpistemicRuleTag::R3bReadOnFollowupPrompt);
        assert!(spaced.contains("Line Tariff (CHF)") && spaced.contains("and 1 more"));
    }
}
