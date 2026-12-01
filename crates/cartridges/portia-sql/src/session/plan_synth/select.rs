//! `SELECT` / `JOIN` AST inspection and `Plan:` sentence synthesis (`synth_read_plan`).

use super::{
    clean_ident, collect_table_factor_names, first_leaf_column, format_bounded_list,
    parse_single_statement, push_unique, MAX_LISTED_IDENTIFIERS,
};
use portia_sql_types::EpistemicRuleTag;
use portia_runtime::plan_ended_complete_sentence;
use sqlparser::ast::{
    Expr, Function, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, JoinOperator,
    Query, SelectItem, SetExpr, Statement, TableWithJoins,
};

struct ReadAstSummary {
    tables: Vec<String>,
    has_left_join: bool,
    is_distinct: bool,
    has_where: bool,
    has_group_by: bool,
    projections: Vec<String>,
}

pub(super) fn collect_twj_names(
    twj: &TableWithJoins,
    tables: &mut Vec<String>,
    has_left_join: &mut bool,
) {
    collect_table_factor_names(&twj.relation, tables);
    for join in &twj.joins {
        if matches!(join.join_operator, JoinOperator::LeftOuter(_)) {
            *has_left_join = true;
        }
        collect_table_factor_names(&join.relation, tables);
    }
}

pub(super) fn collect_query_tables(
    query: &Query,
    tables: &mut Vec<String>,
    has_left_join: &mut bool,
) {
    if let SetExpr::Select(select) = query.body.as_ref() {
        for twj in &select.from {
            collect_twj_names(twj, tables, has_left_join);
        }
    }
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
            Some(
                FunctionArgExpr::Expr(_)
                | FunctionArgExpr::Wildcard
                | FunctionArgExpr::QualifiedWildcard(_),
            )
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

pub(super) fn synth_read_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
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
        | EpistemicRuleTag::R7dAbstainPolicyHold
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
        Some(format!("{} rows.", line.trim_end_matches('.')))
    }
}
