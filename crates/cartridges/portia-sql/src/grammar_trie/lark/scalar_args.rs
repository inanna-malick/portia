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
    let projection = if scope == "sc_" || (scope.ends_with("_sc_") && matches!(typing.physical_scope, Some(super::select_scoping::PhysicalScope::WideFrame(_)))) { Projection::Scoped } else { Projection::None };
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
                measures.push(format!("temporal_prefix {inner}{date_input} temporal_end | json_open {inner}{generic} \",\" json_key \")\""));
            }
        }
        // Only PostgreSQL has a separate typed temporal operand. SQLite and
        // MySQL temporal functions consume the ordinary value at the same depth.
        if strict {
            let mut dates = String::from("pg_temporal_literal");
            if typing.non_num_col_ref_rhs.is_some() {
                let _ = write!(dates, " | {scope}non_num_col_ref");
            }
            if depth > 0 {
                let inner = format!("{scope}arg{}_", depth - 1);
                if allow_dialect_calls {
                    let _ = write!(dates, " | temporal_prefix {inner}date temporal_end");
                }
                let _ = write!(dates, " | CAST_OPEN {inner}value K_AS PG_TEMPORAL_CAST \")\"");
            }
            let _ = writeln!(out, "{arg}date_leaf: {dates} | {arg}date_case\n{arg}date: {arg}date_leaf | \"(\" {arg}date_leaf \")\" | \"(\" \"(\" {arg}date_leaf \")\" \")\"");
        }
        let _ = writeln!(out, "{arg}num: ADD_OP? {arg}num_atom ( arg_arith_op {arg}num_atom )*\n{arg}num_leaf: {} | {arg}num_case\n{arg}num_inside: {arg}num_leaf | \"(\" ADD_OP? {arg}num_leaf ( arg_arith_op {arg}num_leaf )* \")\"\n{arg}num_atom: {arg}num_leaf | \"(\" ADD_OP? {arg}num_inside ( arg_arith_op {arg}num_inside )* \")\"", measures.join(" | "));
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
            let _ = writeln!(out, "{arg}bool: K_NOT? ( {arg}bool_leaf | \"(\" {arg}bool_leaf \")\" | \"(\" \"(\" {arg}bool_leaf \")\" \")\" )\n{arg}bool_leaf: ( K_TRUE | K_FALSE | K_NULL | {scope}bool_col_ref ( ( \"=\" | \"!=\" | \"<>\" ) {arg}bool | IS_PRED )?{calls} )");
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
            values.push(query_atoms.clone());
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
        let value_tail = format!("{arithmetic_tail} {arg}cmp_tail? {arg}value_after");
        let mut comparison = format!("cmp_op {arg}arith");
        let number_tail = if physical_numbers { " | PHYSICAL_ARITH_NUMBER" } else { "" };
        for (suffix, operand) in [("flat", "leaf"), ("inside", "inside_atom")] {
            let _ = writeln!(out, "{arg}{suffix}: ADD_OP? {arg}{operand} ( arg_arith_op {arg}{operand}{number_tail} )*");
        }
        let fused_flat = if physical_numbers { format!(r#" | PHYSICAL_PAREN_NUMBER ( arg_arith_op {arg}leaf | PHYSICAL_ARITH_NUMBER )* ")""#) } else { String::new() };
        let _ = writeln!(out, r#"{arg}leaf: {atoms} | {arg}value_case
{arg}inside_atom: {arg}leaf | "(" {arg}flat ")"{fused_flat}"#);
        let mut parenthesized = format!(r#""(" {arg}inside ")""#);
        // The catalog projection competes with table-scoped CTE fields until
        // FROM. Both must consume a comparison and its right operand on the
        // same lexical boundaries for a singleton source to remain possible.
        if physical_numbers && mode == Projection::Scoped {
            let _ = write!(comparison, " | PHYSICAL_CMP_NUMBER {arithmetic_tail}");
        }
        if physical_numbers {
            let _ = write!(
                parenthesized,
                r#" | PHYSICAL_PAREN_NUMBER ( arg_arith_op {arg}inside_atom | PHYSICAL_ARITH_NUMBER )* ")""#
            );
        }
        let predicate = format!("{arg}arith {arg}cmp_tail?");
        let test = format!("{arg}arith {arg}cmp_tail | K_TRUE | K_FALSE | {query_atoms}");
        super::select_scoping::emit_scoped_predicate(out, &format!("{arg}value"), &predicate, &test, typing);
        let _ = writeln!(out, "{arg}cmp_tail: {comparison} | IS_PRED | BETWEEN_OP {arg}arith K_AND {arg}arith | LIKE_OP {arg}arith ( K_ESCAPE {arg}arith )? | IN_OP ( {scalar} | {arg}value ( \",\" {arg}value )* ) \")\"\n{arg}arith: ADD_OP? {arg}atom {arithmetic_tail}\n{arg}atom: {arg}leaf | {parenthesized}");
        if projection && (max_depth == 1 || depth == max_depth) {
            let unary = if physical_sqlite { "physical_unary_prefix?" } else { "K_NOT? ADD_OP?" };
            let _ = writeln!(out, r#"{arg}proj_leaf: {nonliteral} | {arg}value_case
{arg}proj_inside: {arg}proj_leaf | "(" ADD_OP? {arg}proj_leaf ( arg_arith_op {arg}leaf{number_tail} )* ")"
{arg}proj_paren: "(" ADD_OP? {arg}proj_inside ( arg_arith_op {arg}inside_atom{number_tail} )* ")"
{arg}proj_atom: {arg}proj_leaf | {arg}proj_paren
{arg}proj_group: "(" ( K_NOT? ADD_OP? {arg}proj_atom {arithmetic_tail} {arg}cmp_tail? {arg}value_group_connect | ( K_NOT ADD_OP? {arg}proj_atom {arithmetic_tail} {arg}cmp_tail? | ADD_OP? {arg}proj_atom {arithmetic_tail} {arg}cmp_tail ) ")" {arg}value_after )
{arg}projection: {unary} {arg}proj_atom {value_tail} | K_NOT? {arg}proj_group"#);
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
                let nonempty = format!("arg_arith_op {arg}atom {value_tail} | {arg}cmp_tail {arg}value_after | K_AND {arg}value_and | K_OR {arg}value_or");
                let _ = writeln!(out, "{arg}computed: K_NOT? ADD_OP? ( {complex} | {arg}proj_paren | {arg}value_case ) {value_tail} | K_NOT? {arg}proj_group | ( {columns} ) ( {nonempty} ) | ( K_NOT ADD_OP? | ADD_OP ) ( {columns} ) {value_tail}");
            }
            super::select_scoping::emit_window(
                out,
                &arg,
                &format!("{arg}value"),
                &format!("{arg}{}", if strict { "num" } else { "value" }),
                &format!("{arg}arith"),
            );
        }
        let case_types: &[&str] = if strict { &["num", "date", "value"] } else { &["num", "value"] };
        for result in case_types {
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

pub(super) fn emit_aggregate_args(out: &mut String, scope: &str, scalar: &str, typing: &ScopedColumnTyping) {
    let dialect = typing.dialect;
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
        let _ = writeln!(out, "{arg}core_leaf: {core} | K_CASE WHEN_HEAD {arg}predicate K_THEN {arg}number ( K_WHEN {arg}predicate K_THEN {arg}number )* ( K_ELSE {arg}number )? K_END");
        let _ = writeln!(out, "{arg}cmp_tail: cmp_op {arg}arg | IS_PRED | BETWEEN_OP {arg}arg K_AND {arg}arg");
        let comparison = format!("{arg}arg {arg}cmp_tail?");
        let test = format!("{arg}arg {arg}cmp_tail | K_TRUE | K_FALSE");
        super::select_scoping::emit_scoped_predicate(out, &format!("{arg}predicate"), &comparison, &test, typing);
        for (level, inner) in [("flat_", None), ("inside_", Some("flat_")), ("", Some("inside_"))] {
            let r = format!("{arg}{level}");
            let (measure_group, number_group, arg_group) = inner.map_or_else(
                || (String::new(), String::new(), String::new()),
                |previous| {
                    let inner = format!("{arg}{previous}");
                    (format!(r#" | "(" {inner}measure ")""#), format!(r#" | "(" {inner}number ")""#), format!(r#" | "(" {inner}arg ")""#))
                },
            );
            let _ = writeln!(out, r#"{r}core: {arg}core_leaf{measure_group}
{r}measure: ADD_OP? ( NUMERIC_LITERAL arg_arith_op )? {r}core ( arg_arith_op {r}num_atom )*
{r}num_atom: {r}core | pg_non_bool_literal{number_group}
{r}number: {r}num_atom ( arg_arith_op {r}num_atom )*
{r}arg: ADD_OP? {r}atom ( arg_arith_op {r}atom )*
{r}atom: literal_value | {r}core{arg_group}"#);
        }
        let _ = writeln!(out, "{arg}inner: {arg}measure ( cmp_op {arg}arg | IS_PRED | BETWEEN_OP {arg}arg K_AND {arg}arg )?");
    }
}
