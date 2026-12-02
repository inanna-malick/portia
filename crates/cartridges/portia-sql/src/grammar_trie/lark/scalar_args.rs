//! Remaining scalar-call budgets inside a function or CAST, scoped to its operand columns.

use std::fmt::Write as _;

use super::select_scoping::{ScopedColumnTyping, SubqueryBudget};
use crate::backend::SqlDialectKind;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    None,
    Scoped,
    Catalog,
}

pub(super) fn emit_scalar_args(
    out: &mut String,
    scope: &str,
    typing: &ScopedColumnTyping,
    allow_aggregate: bool,
    allow_dialect_calls: bool,
) {
    let projection = if scope == "sc_" || (scope.ends_with("_sc_") && typing.physical_scope == Some(super::select_scoping::PhysicalScope::WideFrame)) { Projection::Scoped } else { Projection::None };
    emit_args(out, scope, typing, allow_aggregate, allow_dialect_calls, 1, projection);
}

/// A physical projection starts at the outermost scalar call, one level above
/// operands inside another function. It shares the established typed argument
/// grammar and the nonliteral projection entry used by ordinary SELECTs.
pub(super) fn emit_projection_args(
    out: &mut String,
    scope: &str,
    typing: &ScopedColumnTyping,
    catalog: bool,
) {
    let projection = if catalog { Projection::Catalog } else { Projection::Scoped };
    emit_args(out, scope, typing, false, true, 2, projection);
}

fn emit_args(
    out: &mut String,
    scope: &str,
    typing: &ScopedColumnTyping,
    allow_aggregate: bool,
    allow_dialect_calls: bool,
    max_depth: usize,
    mode: Projection,
) {
    let projection = mode != Projection::None;
    let strict = typing.dialect == SqlDialectKind::Postgres;
    let physical_sqlite = max_depth == 2 && typing.dialect == SqlDialectKind::Sqlite;
    let text_leaf = if typing.text_col_ref_rhs.is_some() {
        format!("STRING_LITERAL | {scope}text_col_ref")
    } else {
        "STRING_LITERAL".to_owned()
    };
    for depth in 0..=max_depth {
        let arg = format!("{scope}arg{depth}_");
        let mut measures = vec![if strict {
            "pg_non_bool_literal"
        } else {
            "non_str_literal"
        }
        .to_owned()];
        if typing.num_col_ref_rhs.is_some() || typing.non_num_col_ref_rhs.is_some() {
            measures.push(format!("{scope}col_ref"));
        }
        if allow_aggregate {
            let scalar = format!("{scope}sc_arg{depth}_");
            let operand = if strict { "num" } else { "value" };
            measures.push(format!("count_open ( \"*\" | K_DISTINCT? {scalar}value ) \")\" | agg_open K_DISTINCT? {scalar}{operand} \")\""));
        }
        let mut dates = String::from("pg_temporal_literal");
        if typing.non_num_col_ref_rhs.is_some() {
            let _ = write!(dates, " | {scope}non_num_col_ref");
        }
        if depth == 0 {
            let _ = writeln!(out, "{arg}text: {text_leaf}");
        }
        if depth > 0 {
            let inner = format!("{scope}arg{}_", depth - 1);
            let cast = if strict {
                "PG_NON_BOOL_CAST"
            } else {
                "type_name"
            };
            let generic = if strict { "num" } else { "value" };
            let physical_projection = projection && max_depth > 1;
            let sqlite_binary = typing.dialect == SqlDialectKind::Sqlite;
            let nullif = if physical_projection && sqlite_binary {
                "( NULLIF_OPEN | sqlite_binary_open )"
            } else {
                "NULLIF_OPEN"
            };
            let _ = writeln!(out, "{arg}num_call: NUM_FUNC1_OPEN {inner}num \")\" | ROUND_OPEN {inner}num ( \",\" {inner}num )? \")\" | CAST_OPEN {inner}value K_AS {cast} \")\" | coalesce_open {inner}{generic} ( \",\" {inner}{generic} )+ \")\" | {nullif} {inner}{generic} \",\" {inner}{generic} \")\"");
            measures.push(format!("{arg}num_call"));
            let text_input = if depth == 1 { text_leaf.clone() } else { format!("{inner}text") };
            let multi = format!("SUBSTR_OPEN {arg}text_leaf \",\" {inner}num ( \",\" {inner}num )? \")\" | REPLACE_OPEN {arg}text_leaf \",\" {arg}text_leaf \",\" {arg}text_leaf \")\"");
            let _ = writeln!(out, "{arg}text_leaf: {text_input}");
            if physical_projection {
                let _ = writeln!(out, "{arg}text_call: STR_FUNC1_OPEN {arg}text_leaf \")\" | {arg}text_multi\n{arg}text_multi: {multi}");
                measures.push(format!("( STR_FUNC1_OPEN | LENGTH_OPEN ) {arg}text_leaf \")\" | {arg}text_multi"));
            } else {
                let _ = writeln!(out, "{arg}text_call: STR_FUNC1_OPEN {arg}text_leaf \")\" | {multi}");
                measures.push(format!("{arg}text_call | LENGTH_OPEN {arg}text_leaf \")\""));
            }
            let _ = writeln!(out, "{arg}text: {arg}text_leaf | {arg}text_call | CAST_OPEN {inner}value K_AS text_cast_type \")\" | coalesce_open {arg}text_leaf ( \",\" {arg}text_leaf )+ \")\"");
            if sqlite_binary {
                if !physical_projection {
                    measures.push(format!("sqlite_binary_open {inner}value \",\" {inner}value \")\""));
                }
                measures.push(format!("sqlite_iif_open {inner}value \",\" {inner}value \",\" {inner}value \")\""));
            }
            if allow_dialect_calls {
                let date_input = if strict { "date" } else { "value" };
                let _ = write!(dates, " | temporal_prefix {inner}{date_input} temporal_end");
                measures.push(format!("temporal_prefix {inner}{date_input} temporal_end | json_open {inner}{generic} \",\" json_key \")\""));
            }
            dates.push_str(&format!(
                " | CAST_OPEN {inner}value K_AS PG_TEMPORAL_CAST \")\""
            ));
        }
        let _ = writeln!(
            out,
            "{arg}date: {dates} | \"(\" {arg}date \")\" | {arg}date_case"
        );
        let _ = writeln!(out, "{arg}num: ADD_OP? {arg}num_atom ( arg_arith_op {arg}num_atom )*\n{arg}num_atom: {} | \"(\" {arg}num \")\" | {arg}num_case", measures.join(" | "));
        let mut values = measures;
        let budget = SubqueryBudget::for_remaining_calls(depth);
        let query_prefix = budget.prefix();
        let exists = typing.nested_query_at_depth(
            &format!("{query_prefix}exists_subquery_stmt"),
            "exists",
            budget,
        );
        let scalar = typing.nested_query_at_depth(
            &format!("{query_prefix}subquery_stmt"),
            "scalar",
            budget,
        );
        let query_atoms = format!("EXISTS_OPEN {exists} \")\" | \"(\" {scalar} \")\"");
        if max_depth < 2 {
            values.push(query_atoms.clone());
        }
        if typing.bool_col_ref_rhs.is_some() {
            values.push(format!("{scope}bool_col_ref"));
            let calls = if depth > 0 {
                let inner = format!("{scope}arg{}_", depth - 1);
                format!(" | CAST_OPEN {inner}value K_AS \"BOOLEAN\"i \")\" | coalesce_open {inner}bool ( \",\" {inner}bool )+ \")\"")
            } else {
                String::new()
            };
            let _ = writeln!(out, "{arg}bool: K_NOT? ( K_TRUE | K_FALSE | K_NULL | {scope}bool_col_ref ( ( \"=\" | \"!=\" | \"<>\" ) {arg}bool | IS_PRED )? | \"(\" {arg}bool \")\"{calls} )");
        }
        if strict && depth > 0 {
            let inner = format!("{scope}arg{}_", depth - 1);
            values.push(format!("CAST_OPEN {inner}value K_AS \"BOOLEAN\"i \")\" | coalesce_open {inner}value ( \",\" {inner}value )+ \")\" | NULLIF_OPEN {inner}value \",\" {inner}value \")\""));
        }
        let leaf = if max_depth == 2 {
            // A correlated subquery depends on the visible table set. Several source
            // frames can have that same set with different coalesced USING columns.
            // Let the grammar interner share these atoms, keeping typed columns local.
            format!("( literal_value | {query_atoms} )")
        } else {
            "literal_value".to_owned()
        };
        let atoms = std::iter::once(leaf.as_str())
            .chain(values[1..].iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join(" | ");
        if max_depth == 2 {
            values.push(query_atoms);
        }
        let nonliteral = values[1..].join(" | ");
        // At a punctuation boundary the tokenizer speculates through several operators and
        // opening parentheses. A complete numeric lexeme keeps those prefixes in the lexer.
        // It takes the same typed continuation as the ordinary numeric atom.
        let physical_numbers = physical_sqlite && depth > 0;
        let arithmetic_tail = if physical_numbers {
            format!("( arg_arith_op {arg}atom | PHYSICAL_ARITH_NUMBER )*")
        } else {
            format!("( arg_arith_op {arg}atom )*")
        };
        let predicate = format!("K_NOT? {arg}arith {arg}cmp_tail?");
        let (conjunctions, disjunctions) = if depth == 2 && projection {
            // The physical field cursor often holds all candidate FROM frames.
            // Delay the second and third boolean operators until the first is read.
            for (name, term) in [
                ("conjunction", format!("K_AND {predicate}")),
                ("disjunction", format!("K_OR {arg}and")),
            ] {
                let _ = writeln!(out, "{arg}{name}: {term}\n{arg}{name}s: ( {arg}{name} ( {arg}{name} {arg}{name}? )? )?");
            }
            (format!("{arg}conjunctions"), format!("{arg}disjunctions"))
        } else {
            (
                format!("( K_AND {predicate} ){{0,3}}"),
                format!("( K_OR {arg}and ){{0,3}}"),
            )
        };
        let value_tail = format!("{arithmetic_tail} {arg}cmp_tail? {conjunctions} {disjunctions}");
        let mut comparison = format!("cmp_op {arg}arith");
        let mut parenthesized = format!(r#""(" {arg}value ")""#);
        // The catalog projection competes with table-scoped CTE fields until
        // FROM. Both must consume a comparison and its right operand on the
        // same lexical boundaries for a singleton source to remain possible.
        if physical_numbers && mode == Projection::Scoped {
            let _ = write!(comparison, " | PHYSICAL_CMP_NUMBER {arithmetic_tail}");
        }
        if physical_numbers {
            let _ = write!(
                parenthesized,
                r#" | PHYSICAL_PAREN_NUMBER {value_tail} ")""#
            );
        }
        // Share the NOT/sign transition across speculative FROM frames. The
        // explicit optional keeps the unsigned operand visible during prefix factoring.
        let value_prefix = if physical_sqlite {
            "physical_unary_prefix?"
        } else {
            "K_NOT? ADD_OP?"
        };
        let _ = writeln!(out, "{arg}value: {value_prefix} {arg}atom {value_tail}\n{arg}and: {predicate} {conjunctions}");
        let _ = writeln!(out, "{arg}cmp_tail: {comparison} | IS_PRED | BETWEEN_OP {arg}arith K_AND {arg}arith | LIKE_OP {arg}arith ( K_ESCAPE {arg}arith )? | IN_OP ( {scalar} | {arg}value ( \",\" {arg}value )* ) \")\"\n{arg}arith: ADD_OP? {arg}atom {arithmetic_tail}\n{arg}atom: {atoms} | {parenthesized} | {arg}value_case");
        if projection && (max_depth == 1 || depth == max_depth) {
            let _ = writeln!(out, "{arg}projection: K_NOT? ADD_OP? ( {nonliteral} | \"(\" {arg}projection \")\" | {arg}value_case ) {value_tail}");
            if mode == Projection::Catalog && depth == max_depth {
                // A direct field is consumed by the owner-tracking list. A
                // computed field may use disclosed columns across several sources.
                let direct = [format!("{scope}col_ref"), format!("{scope}bool_col_ref")];
                let (columns, computed): (Vec<_>, Vec<_>) = values[1..]
                    .iter()
                    .map(String::as_str)
                    .partition(|arm| direct.iter().any(|column| column == arm));
                let complex = computed.join(" | ");
                let columns = columns.join(" | ");
                // Consuming a leading column commits to an operator here.
                // Parentheses and unary signs without additional operands are
                // also valid computed expressions and use the catalog binder.
                let nonempty = format!("arg_arith_op {arg}atom {value_tail} | {arg}cmp_tail {conjunctions} {disjunctions} | {arg}conjunction ( {arg}conjunction {arg}conjunction? )? {disjunctions} | {arg}disjunction ( {arg}disjunction {arg}disjunction? )?");
                let _ = writeln!(out, "{arg}computed: K_NOT? ADD_OP? ( {complex} | \"(\" {arg}projection \")\" | {arg}value_case ) {value_tail} | ( {columns} ) ( {nonempty} ) | ( K_NOT ADD_OP? | ADD_OP ) ( {columns} ) {value_tail}");
            }
            super::select_scoping::emit_window(
                out,
                &arg,
                &format!("{arg}value"),
                &format!("{arg}{}", if strict { "num" } else { "value" }),
                &format!("{arg}arith"),
            );
        }
        for result in ["num", "date", "value"] {
            let _ = writeln!(out, "{arg}{result}_case: K_CASE ( WHEN_HEAD | {arg}value K_WHEN ) {arg}value K_THEN {arg}{result} ( K_WHEN {arg}value K_THEN {arg}{result} )* ( K_ELSE {arg}{result} )? K_END");
        }
    }
}

/// SQL dialect aggregates usable inside the same scalar/aggregate operand budget.
pub(super) fn dialect_aggregates(dialect: SqlDialectKind, value: &str, text: &str) -> String {
    match dialect {
        SqlDialectKind::Sqlite => format!(r#" | group_concat_open ( K_DISTINCT {value} | {value} ( "," {value} )? ) ")""#),
        SqlDialectKind::Postgres => format!(r#" | pg_string_agg_open K_DISTINCT? {text} "," {text} ")""#),
        SqlDialectKind::MySql => format!(r#" | group_concat_open K_DISTINCT? {value} ( "," {value} )* ( K_SEPARATOR STRING_LITERAL )? ")""#),
    }
}

pub(super) fn emit_aggregate_args(out: &mut String, scope: &str, scalar: &str, dialect: SqlDialectKind) {
    let strict = dialect == SqlDialectKind::Postgres;
    for depth in 0..=1 {
        let arg = format!("{scope}d{depth}_agg_");
        let operand = format!("{scalar}arg{depth}_");
        let measure = if strict { "num" } else { "value" };
        let mut core = format!("count_open ( \"*\" | K_DISTINCT? {operand}value ) \")\" | agg_open K_DISTINCT? {operand}{measure} \")\"");
        core.push_str(&dialect_aggregates(dialect, &format!("{operand}value"), &format!("{operand}text")));
        if depth == 1 {
            let inner = format!("{scope}d0_agg_");
            let cast = if strict {
                "PG_NON_BOOL_CAST"
            } else {
                "type_name"
            };
            let _ = write!(core, " | NUM_FUNC1_OPEN {inner}measure \")\" | ROUND_OPEN {inner}measure ( \",\" {scalar}arg0_num )? \")\" | CAST_OPEN {inner}inner K_AS {cast} \")\" | NULLIF_OPEN {inner}inner \",\" {inner}arg \")\" | coalesce_open {inner}inner ( \",\" {inner}arg )+ \")\"");
        }
        let _ = writeln!(out, "{arg}core: {core} | \"(\" {arg}measure \")\" | K_CASE WHEN_HEAD {arg}predicate K_THEN {arg}number ( K_WHEN {arg}predicate K_THEN {arg}number )* ( K_ELSE {arg}number )? K_END");
        let comparison = format!("K_NOT? {arg}arg ( cmp_op {arg}arg | IS_PRED | BETWEEN_OP {arg}arg K_AND {arg}arg )?");
        let _ = writeln!(out, "{arg}predicate: {arg}and ( K_OR {arg}and ){{0,2}}\n{arg}and: {comparison} ( K_AND {comparison} ){{0,3}}");
        let _ = writeln!(out, "{arg}measure: ADD_OP? ( NUMERIC_LITERAL arg_arith_op )? {arg}core ( arg_arith_op {arg}num_atom )*\n{arg}num_atom: {arg}core | pg_non_bool_literal | \"(\" {arg}number \")\"\n{arg}number: {arg}num_atom ( arg_arith_op {arg}num_atom )*\n{arg}inner: {arg}measure ( cmp_op {arg}arg | IS_PRED | BETWEEN_OP {arg}arg K_AND {arg}arg )?\n{arg}arg: ADD_OP? {arg}atom ( arg_arith_op {arg}atom )*\n{arg}atom: literal_value | {arg}core | \"(\" {arg}arg \")\"");
    }
}
