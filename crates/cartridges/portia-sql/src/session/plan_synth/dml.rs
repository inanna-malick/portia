//! `INSERT` / `UPDATE` / `DELETE` AST inspection and `Plan:` sentence synthesis (`synth_write_plan`).

use super::{
    clean_ident, clean_object_leaf, collect_table_factor_names, first_leaf_column,
    format_bounded_list, parse_single_statement, MAX_LISTED_IDENTIFIERS,
};
use portia_sql_types::EpistemicRuleTag;
use portia_runtime::plan_ended_complete_sentence;
use sqlparser::ast::{
    Assignment, AssignmentTarget, BinaryOperator, Delete, Expr, FromTable, Insert, Statement, Value,
};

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
        | EpistemicRuleTag::R7dAbstainPolicyHold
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

pub(super) fn synth_write_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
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
        let cols: Vec<String> = assignments.iter().filter_map(assignment_leaf_col).collect();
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
            | EpistemicRuleTag::R7dAbstainPolicyHold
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
            | EpistemicRuleTag::R7dAbstainPolicyHold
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
