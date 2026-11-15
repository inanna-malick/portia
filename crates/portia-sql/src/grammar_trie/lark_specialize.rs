//! Portable ANSI SQL DML Lark specialization (`grammars/portable_sql_dml.lark`),
//! 3-dialect reserved keyword tables, and schema-parameterized `llguidance` lowering.

use std::collections::BTreeSet;

use portia_core::TableSchema;

/// Dialect-invariant ANSI SQL DML Lark EBNF grammar (`grammars/portable_sql_dml.lark`)
/// spoken identically across SQLite, PostgreSQL, and MySQL (`ANSI_QUOTES`).
pub const PORTABLE_SQL_DML_LARK_GRAMMAR: &str =
    include_str!("../../../../grammars/portable_sql_dml.lark");

/// Compatibility alias for [`PORTABLE_SQL_DML_LARK_GRAMMAR`].
pub const UPSTREAM_SQLITE_LARK_GRAMMAR: &str = PORTABLE_SQL_DML_LARK_GRAMMAR;

/// Portable ANSI SQL scalar & aggregate function regex shared across SQLite, PostgreSQL, and MySQL.
pub const PORTABLE_ANSI_FUNC_RULE: &str = "function_name\t: /(?i-u:(?:abs|avg|coalesce|count|length|lower|ltrim|max|min|nullif|replace|round|rtrim|sign|substr|substring|sum|trim|upper))/";

/// Sorted list of the 58 SQLite reserved keywords rejected unquoted in identifier positions by
/// SQLite's parser (`SELECT order FROM ...`).
pub const SQLITE_RESERVED_KEYWORDS: &[&str] = &[
    "add", "all", "alter", "and", "as", "autoincrement", "between", "case", "cast", "check",
    "collate", "commit", "constraint", "create", "default", "deferrable", "delete", "distinct",
    "drop", "else", "escape", "except", "exists", "foreign", "from", "group", "having", "in",
    "index", "insert", "intersect", "into", "is", "isnull", "join", "limit", "not", "notnull",
    "null", "on", "or", "order", "primary", "raise", "references", "select", "set", "table",
    "then", "to", "transaction", "union", "unique", "update", "using", "values", "when", "where",
];

/// Sorted union of ANSI SQL, SQLite, PostgreSQL, and MySQL reserved keywords (`"order"`, `"group"`,
/// `"select"`, `"where"`, `"user"`, `"check"`, `"table"`, `"index"`, `"key"`, `"lag"`, `"true"`,
/// `"false"`, etc.) that MUST be double-quoted (`"..."`) in model-emitted portable ANSI SQL.
pub const PORTABLE_SQL_RESERVED_KEYWORDS: &[&str] = &[
    "add", "all", "alter", "analyze", "and", "as", "asc", "autoincrement", "between", "both",
    "by", "case", "cast", "check", "collate", "column", "commit", "constraint", "create", "cross",
    "current_date", "current_time", "current_timestamp", "current_user", "database", "default",
    "deferrable", "delete", "dense_rank", "desc", "describe", "distinct", "div", "drop", "else",
    "end", "escape", "except", "exists", "explain", "false", "fetch", "for", "foreign", "from",
    "full", "grant", "group", "having", "if", "ignore", "in", "index", "inner", "insert",
    "intersect", "interval", "into", "is", "isnull", "join", "key", "lag", "lead", "leading",
    "left", "like", "limit", "localtime", "localtimestamp", "mod", "natural", "not", "notnull",
    "null", "offset", "on", "only", "or", "order", "outer", "over", "partition", "placing",
    "primary", "raise", "rank", "recursive", "references", "regexp", "release", "rename",
    "replace", "restrict", "returning", "revoke", "right", "rlike", "rollback", "row_number",
    "savepoint", "select", "session_user", "set", "show", "some", "symmetric", "table", "then",
    "to", "trailing", "transaction", "trigger", "true", "union", "unique", "unlock", "update",
    "user", "using", "values", "variadic", "when", "where", "window", "with", "xor",
];

/// Non-reserved `K_*` keyword terminals in `portable_sql_dml.lark` (empty because all 55 `K_*`
/// terminals in `portable_sql_dml.lark` belong to [`PORTABLE_SQL_RESERVED_KEYWORDS`]).
pub(crate) const PORTABLE_LARK_NONRESERVED_KEYWORDS: &[&str] = &[];

/// Compatibility alias for [`PORTABLE_LARK_NONRESERVED_KEYWORDS`].
#[allow(dead_code)]
pub(crate) const SQLITE_LARK_NONRESERVED_KEYWORDS: &[&str] = PORTABLE_LARK_NONRESERVED_KEYWORDS;

/// Return `true` if `ident` (unquoted) is a SQLite reserved keyword.
#[inline]
pub fn is_sqlite_reserved_keyword(ident: &str) -> bool {
    let low = ident.trim().to_ascii_lowercase();
    SQLITE_RESERVED_KEYWORDS.binary_search(&low.as_str()).is_ok()
}

/// Return `true` if `ident` (unquoted) is reserved across ANSI SQL, SQLite, PostgreSQL, or MySQL
/// and therefore requires ANSI `"..."` double-quoting in portable SQL.
#[inline]
pub fn is_portable_sql_reserved_keyword(ident: &str) -> bool {
    let low = ident.trim().to_ascii_lowercase();
    PORTABLE_SQL_RESERVED_KEYWORDS
        .binary_search(&low.as_str())
        .is_ok()
}

#[inline]
fn is_portable_lark_nonreserved_keyword(ident_lower: &str) -> bool {
    PORTABLE_LARK_NONRESERVED_KEYWORDS
        .binary_search(&ident_lower)
        .is_ok()
}

#[inline]
fn is_simple_ascii_sql_ident(ident: &str) -> bool {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Quote `ident` with portable ANSI double quotes (`"..."`, doubling internal `"`) iff `ident`
/// is empty, contains non-simple-ASCII characters (`"user-id"`, `"first name"`), or collides with
/// [`PORTABLE_SQL_RESERVED_KEYWORDS`] (`"order"`, `"group"`, `"user"`, `"key"`, `"index"`, etc.).
#[inline]
pub(crate) fn quote_sqlite_ident_if_needed(ident: &str) -> String {
    if is_simple_ascii_sql_ident(ident) && !is_portable_sql_reserved_keyword(ident) {
        ident.to_string()
    } else {
        format!("\"{}\"", ident.replace('"', "\"\""))
    }
}

fn escape_lark_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '\\' | '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
            | '/' => {
                out.push('\\');
                out.push(ch);
            }
            '"' => {
                out.push_str("\\\"");
            }
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

/// Compile a deduplicated list of schema identifiers into `(rule_rhs, optional_terminal_def)`:
/// - Every identifier (including reserved keywords and special-character names) is accepted in
///   ANSI `"..."` (`""` escaped) inside `terminal_name` (**zero** MySQL backticks emitted).
/// - Simple ASCII identifiers absent from [`PORTABLE_SQL_RESERVED_KEYWORDS`] are also accepted
///   unquoted; reserved keywords across SQLite/PostgreSQL/MySQL require `"..."` double-quoting.
pub(super) fn compile_schema_ident_lark_rule_and_terminal<'a, I>(
    idents: I,
    terminal_name: &str,
) -> Option<(String, Option<String>)>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut seen = BTreeSet::new();
    let mut unquoted_branches = Vec::new();
    let mut double_quoted_branches = Vec::new();
    let mut nonreserved_kw_literals = Vec::new();

    for raw in idents {
        let ident = raw.trim();
        if ident.is_empty() {
            continue;
        }
        let low = ident.to_ascii_lowercase();
        if !seen.insert(low.clone()) {
            continue;
        }
        let dq_escaped = escape_lark_regex_literal(&ident.replace('"', "\"\""));
        double_quoted_branches.push(dq_escaped);

        if is_simple_ascii_sql_ident(ident) && !is_portable_sql_reserved_keyword(ident) {
            if is_portable_lark_nonreserved_keyword(&low) {
                let lit_esc = ident.replace('\\', "\\\\").replace('"', "\\\"");
                nonreserved_kw_literals.push(format!("\"{lit_esc}\"i"));
            } else {
                unquoted_branches.push(escape_lark_regex_literal(ident));
            }
        }
    }

    if seen.is_empty() {
        return None;
    }

    let mut top_groups = Vec::with_capacity(2);
    if !unquoted_branches.is_empty() {
        top_groups.push(format!("(?:{})", unquoted_branches.join("|")));
    }
    if !double_quoted_branches.is_empty() {
        top_groups.push(format!("\\\"(?:{})\\\"", double_quoted_branches.join("|")));
    }

    let mut rhs_parts = Vec::with_capacity(1 + nonreserved_kw_literals.len());
    let terminal_def = if !top_groups.is_empty() {
        rhs_parts.push(terminal_name.to_string());
        Some(format!(
            "{terminal_name}: /(?i-u:(?:{}))/",
            top_groups.join("|")
        ))
    } else {
        None
    };
    rhs_parts.extend(nonreserved_kw_literals);

    Some((rhs_parts.join(" | "), terminal_def))
}

pub(super) fn specialize_portable_lark_for_schemas(
    schemas: &[TableSchema],
    start_rule: &str,
    empty_fallback_mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    let Some((table_rhs, table_term_def)) = compile_schema_ident_lark_rule_and_terminal(
        schemas.iter().map(|sc| sc.table_name.as_str()),
        "SCHEMA_TABLE_IDENT",
    ) else {
        return super::epistemic_cartridge::sealed_mode_empty_payload_spec(empty_fallback_mode);
    };

    let col_compiled = compile_schema_ident_lark_rule_and_terminal(
        schemas
            .iter()
            .flat_map(|sc| sc.columns.iter().map(|c| c.name.as_str())),
        "SCHEMA_COLUMN_IDENT",
    );

    let table_rule = format!("table_name\t: {table_rhs}");
    let (column_rule, col_term_def) = match col_compiled {
        Some((col_rhs, term_def)) => (format!("column_name\t: {col_rhs}"), term_def),
        None => ("column_name\t: any_name".to_string(), None),
    };

    let mut lark = PORTABLE_SQL_DML_LARK_GRAMMAR
        .replacen(
            "start\t\t: ( select_stmt | update_stmt | insert_stmt | delete_stmt ) \";\"?",
            start_rule,
            1,
        )
        .replacen("function_name\t: any_name", PORTABLE_ANSI_FUNC_RULE, 1)
        .replacen("table_name\t: any_name", &table_rule, 1)
        .replacen("column_name\t: any_name", &column_rule, 1);

    if let Some(t_def) = table_term_def {
        lark.push('\n');
        lark.push_str(&t_def);
    }
    if let Some(c_def) = col_term_def {
        lark.push('\n');
        lark.push_str(&c_def);
    }
    lark.push('\n');

    portia_core::GrammarCartridgeSpec::LarkGrammar(lark)
}

/// Compile a mode- and schema-specialized `llguidance` Lark grammar from
/// [`PORTABLE_SQL_DML_LARK_GRAMMAR`] and the exact `schemas` slice passed by the caller.
///
/// When `schemas.is_empty()` on `Mode::Read | Mode::Write`, fails closed by returning
/// [`super::epistemic_cartridge::sealed_mode_empty_payload_spec`] rather than `Unconstrained`.
pub fn compile_portable_lark_grammar_for_schemas(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    match mode {
        portia_core::Mode::Probe => {
            if schemas.is_empty() {
                return portia_core::GrammarCartridgeSpec::LarkGrammar(
                    "start: \"SHOW TABLES\"i \";\"?\n".to_string(),
                );
            }
            specialize_portable_lark_for_schemas(
                schemas,
                "start: (\"SHOW TABLES\"i | \"DESCRIBE \"i table_name) \";\"?",
                mode,
            )
        }
        portia_core::Mode::Read => {
            if schemas.is_empty() {
                return super::epistemic_cartridge::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(schemas, "start: select_stmt \";\"?", mode)
        }
        portia_core::Mode::Write => {
            if schemas.is_empty() {
                return super::epistemic_cartridge::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(
                schemas,
                "start: (update_stmt | insert_stmt | delete_stmt) \";\"?",
                mode,
            )
        }
        portia_core::Mode::Result | portia_core::Mode::Ask | portia_core::Mode::Abstain => {
            portia_core::GrammarCartridgeSpec::Unconstrained
        }
    }
}

/// Compatibility alias for [`compile_portable_lark_grammar_for_schemas`].
#[inline]
pub fn compile_sqlite_lark_grammar_for_schemas(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    compile_portable_lark_grammar_for_schemas(schemas, mode)
}
