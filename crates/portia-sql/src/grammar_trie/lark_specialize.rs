//! Portable ANSI SQL DML Lark specialization (`grammars/portable_sql_dml.lark`),
//! 3-dialect reserved keyword tables, and schema-parameterized `llguidance` lowering.

use std::collections::BTreeSet;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;

/// Dialect-invariant ANSI SQL DML Lark EBNF grammar (`grammars/portable_sql_dml.lark`)
/// spoken identically across SQLite, PostgreSQL, and MySQL (`ANSI_QUOTES`).
pub const PORTABLE_SQL_DML_LARK_GRAMMAR: &str =
    include_str!("../../../../grammars/portable_sql_dml.lark");

/// Compatibility alias for [`PORTABLE_SQL_DML_LARK_GRAMMAR`].
pub const UPSTREAM_SQLITE_LARK_GRAMMAR: &str = PORTABLE_SQL_DML_LARK_GRAMMAR;

/// Stratified portable ANSI SQL scalar & aggregate function arity rule shared across SQLite,
/// PostgreSQL, and MySQL.
pub const PORTABLE_ANSI_FUNC_RULE: &str = concat!(
    "function_call\t: \"COUNT\"i \"(\" ( \"*\" | K_DISTINCT? expr ) \")\"\n",
    "                | ( \"SUM\"i | \"AVG\"i | \"MIN\"i | \"MAX\"i ) \"(\" K_DISTINCT? expr \")\"\n",
    "                | ( \"ABS\"i | \"LENGTH\"i | \"LOWER\"i | \"UPPER\"i | \"SIGN\"i | \"TRIM\"i | \"LTRIM\"i | \"RTRIM\"i ) \"(\" expr \")\"\n",
    "                | \"ROUND\"i \"(\" expr ( \",\" expr )? \")\"\n",
    "                | \"NULLIF\"i \"(\" expr \",\" expr \")\"\n",
    "                | ( \"SUBSTR\"i | \"SUBSTRING\"i ) \"(\" expr \",\" expr ( \",\" expr )? \")\"\n",
    "                | \"REPLACE\"i \"(\" expr \",\" expr \",\" expr \")\"\n",
    "                | \"COALESCE\"i \"(\" expr ( \",\" expr )+ \")\"",
);

const SQLITE_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:BIGINT|BLOB|BOOLEAN|CHAR(?:\\([0-9]+\\))?|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE(?:[ \\t]+PRECISION)?|FLOAT|INT|INTEGER|NUMERIC(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|REAL|SMALLINT|TEXT|VARCHAR(?:\\([0-9]+\\))?))/";
const POSTGRES_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:BIGINT|BOOLEAN|CHAR(?:\\([0-9]+\\))?|DATE|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE[ \\t]+PRECISION|INT|INTEGER|NUMERIC(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|REAL|SMALLINT|TEXT|TIME|TIMESTAMP|VARCHAR(?:\\([0-9]+\\))?))/";
const MYSQL_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:CHAR(?:\\([0-9]+\\))?|DATE|DATETIME|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE|FLOAT|JSON|SIGNED|TIME|UNSIGNED))/";
const DEFAULT_PORTABLE_CAST_TYPE_LINE: &str = "CAST_TYPE\t\t: /(?i-u:(?:BIGINT|BLOB|BOOLEAN|CHAR(?:\\([0-9]+\\))?|DATE|DATETIME|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE(?:[ \\t]+PRECISION)?|FLOAT|INT|INTEGER|JSON|NUMERIC(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|REAL|SIGNED|SMALLINT|TEXT|TIME|TIMESTAMP|UNSIGNED|VARCHAR(?:\\([0-9]+\\))?))/";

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

/// Sorted union of ANSI SQL, SQLite (including 3.25+ window/upsert/returning & literal keywords),
/// PostgreSQL, and MySQL reserved keywords (`"order"`, `"group"`, `"select"`, `"where"`, `"user"`,
/// `"check"`, `"table"`, `"index"`, `"key"`, `"match"`, `"view"`, `"true"`, `"false"`, etc.) that
/// MUST be double-quoted (`"..."`) in model-emitted portable ANSI SQL and [`crate::SqlIdent`].
pub const PORTABLE_SQL_RESERVED_KEYWORDS: &[&str] = &[
    "abort", "action", "add", "after", "all", "alter", "always", "analyze", "and", "as", "asc",
    "attach", "autoincrement", "before", "begin", "between", "both", "by", "cascade", "case",
    "cast", "check", "collate", "column", "commit", "conflict", "constraint", "create", "cross",
    "current", "current_date", "current_time", "current_timestamp", "current_user", "database",
    "default", "deferrable", "deferred", "delete", "dense_rank", "desc", "describe", "detach",
    "distinct", "div", "do", "drop", "each", "else", "end", "escape", "except", "exclude",
    "exclusive", "exists", "explain", "fail", "false", "fetch", "filter", "first", "following",
    "for", "foreign", "from", "full", "generated", "glob", "grant", "group", "groups", "having",
    "if", "ignore", "immediate", "in", "index", "indexed", "initially", "inner", "insert",
    "instead", "intersect", "interval", "into", "is", "isnull", "join", "key", "lag", "last",
    "lead", "leading", "left", "like", "limit", "localtime", "localtimestamp", "match",
    "materialized", "mod", "natural", "no", "not", "nothing", "notnull", "null", "nulls", "of",
    "offset", "on", "only", "or", "order", "others", "outer", "over", "partition", "placing",
    "plan", "pragma", "preceding", "primary", "query", "raise", "range", "rank", "recursive",
    "references", "regexp", "reindex", "release", "rename", "replace", "restrict", "returning",
    "revoke", "right", "rlike", "rollback", "row", "row_number", "rows", "savepoint", "select",
    "session_user", "set", "show", "some", "symmetric", "table", "temp", "temporary", "then",
    "ties", "to", "trailing", "transaction", "trigger", "true", "unbounded", "union", "unique",
    "unlock", "update", "user", "using", "vacuum", "values", "variadic", "view", "virtual",
    "when", "where", "window", "with", "within", "without", "xor",
];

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

fn cast_type_rule_for_dialect(dialect: SqlDialectKind) -> &'static str {
    match dialect {
        SqlDialectKind::Sqlite => SQLITE_CAST_TYPE_RULE,
        SqlDialectKind::Postgres => POSTGRES_CAST_TYPE_RULE,
        SqlDialectKind::MySql => MYSQL_CAST_TYPE_RULE,
    }
}

/// Compile a deduplicated list of schema identifiers into `(rule_rhs, optional_terminal_def)`
/// under `dialect`:
/// - Every identifier (including reserved keywords and special-character names) is accepted in
///   ANSI `"..."` (`""` escaped) inside `terminal_name` (**zero** MySQL backticks emitted).
/// - On `Sqlite | Postgres`, simple lowercase ASCII identifiers absent from
///   [`PORTABLE_SQL_RESERVED_KEYWORDS`] are also accepted unquoted via `(?i:...)` (uppercase
///   catalog identifiers require `"..."` because unquoted tokens fold lowercase on Postgres).
/// - On `MySql` (`lower_case_table_names = 0`), simple ASCII identifiers absent from
///   [`PORTABLE_SQL_RESERVED_KEYWORDS`] are accepted unquoted in **exact** schema case `(?:...)`
///   (never `(?i:...)`, which would permit `USERS` for `users` and fail on Linux MySQL!).
pub(super) fn compile_schema_ident_lark_rule_and_terminal<'a, I>(
    idents: I,
    terminal_name: &str,
    dialect: SqlDialectKind,
) -> Option<(String, Option<String>)>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut seen_exact = BTreeSet::new();
    let mut seen_unquoted = BTreeSet::new();
    let mut unquoted_branches = Vec::new();
    let mut double_quoted_branches = Vec::new();

    for raw in idents {
        let ident = raw.trim();
        if ident.is_empty() || !seen_exact.insert(ident) {
            continue;
        }
        let dq_escaped = escape_lark_regex_literal(&ident.replace('"', "\"\""));
        double_quoted_branches.push(dq_escaped);

        let allow_unquoted = match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => {
                is_simple_ascii_sql_ident(ident)
                    && !ident.bytes().any(|b| b.is_ascii_uppercase())
                    && !is_portable_sql_reserved_keyword(ident)
            }
            SqlDialectKind::MySql => {
                is_simple_ascii_sql_ident(ident) && !is_portable_sql_reserved_keyword(ident)
            }
        };
        if allow_unquoted && seen_unquoted.insert(ident) {
            unquoted_branches.push(escape_lark_regex_literal(ident));
        }
    }

    if seen_exact.is_empty() {
        return None;
    }

    let mut top_groups = Vec::with_capacity(2);
    if !unquoted_branches.is_empty() {
        let joined = unquoted_branches.join("|");
        match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => {
                top_groups.push(format!("(?i:{joined})"));
            }
            SqlDialectKind::MySql => {
                top_groups.push(format!("(?:{joined})"));
            }
        }
    }
    if !double_quoted_branches.is_empty() {
        top_groups.push(format!("\\\"(?:{})\\\"", double_quoted_branches.join("|")));
    }

    let terminal_def = (!top_groups.is_empty()).then(|| {
        format!(
            "{terminal_name}: /(?-u:(?:{}))/",
            top_groups.join("|")
        )
    });

    Some((terminal_name.to_string(), terminal_def))
}

pub(super) fn specialize_portable_lark_for_schemas(
    schemas: &[TableSchema],
    start_rule: &str,
    empty_fallback_mode: portia_core::Mode,
    dialect: SqlDialectKind,
) -> portia_core::GrammarCartridgeSpec {
    let Some((table_rhs, table_term_def)) = compile_schema_ident_lark_rule_and_terminal(
        schemas.iter().map(|sc| sc.table_name.as_str()),
        "SCHEMA_TABLE_IDENT",
        dialect,
    ) else {
        return super::epistemic_cartridge::sealed_mode_empty_payload_spec(empty_fallback_mode);
    };

    let col_compiled = compile_schema_ident_lark_rule_and_terminal(
        schemas
            .iter()
            .flat_map(|sc| sc.columns.iter().map(|c| c.name.as_str())),
        "SCHEMA_COLUMN_IDENT",
        dialect,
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
        .replacen("table_name\t: any_name", &table_rule, 1)
        .replacen("column_name\t: any_name", &column_rule, 1)
        .replacen(
            DEFAULT_PORTABLE_CAST_TYPE_LINE,
            cast_type_rule_for_dialect(dialect),
            1,
        );

    if let Some(t_def) = table_term_def {
        lark.push('\n');
        lark.push_str(&t_def);
    }
    if let Some(c_def) = col_term_def {
        lark.push('\n');
        lark.push_str(&c_def);
    }
    let partition = super::lark_numeric::classify_typed_column_partition(schemas, dialect);
    let mut lark = super::lark_numeric::apply_typed_column_partition(lark, &partition);
    lark.push('\n');

    portia_core::GrammarCartridgeSpec::LarkGrammar(lark)
}

/// Compile a dialect-, mode-, and schema-specialized `llguidance` Lark grammar from
/// [`PORTABLE_SQL_DML_LARK_GRAMMAR`] and `schemas`.
pub fn compile_portable_lark_grammar_for_schemas_for_dialect(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
    dialect: SqlDialectKind,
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
                dialect,
            )
        }
        portia_core::Mode::Read => {
            if schemas.is_empty() {
                return super::epistemic_cartridge::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(schemas, "start: select_stmt \";\"?", mode, dialect)
        }
        portia_core::Mode::Write => {
            if schemas.is_empty() {
                return super::epistemic_cartridge::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(
                schemas,
                "start: (update_stmt | insert_stmt | delete_stmt) \";\"?",
                mode,
                dialect,
            )
        }
        portia_core::Mode::Result | portia_core::Mode::Ask | portia_core::Mode::Abstain => {
            portia_core::GrammarCartridgeSpec::Unconstrained
        }
    }
}

/// Compile a mode- and schema-specialized `llguidance` Lark grammar under [`SqlDialectKind::Sqlite`].
///
/// When `schemas.is_empty()` on `Mode::Read | Mode::Write`, fails closed by returning
/// [`super::epistemic_cartridge::sealed_mode_empty_payload_spec`] rather than `Unconstrained`.
pub fn compile_portable_lark_grammar_for_schemas(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    compile_portable_lark_grammar_for_schemas_for_dialect(schemas, mode, SqlDialectKind::Sqlite)
}

/// Compatibility alias for [`compile_portable_lark_grammar_for_schemas`].
#[inline]
pub fn compile_sqlite_lark_grammar_for_schemas(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    compile_portable_lark_grammar_for_schemas(schemas, mode)
}
