//! Portable ANSI SQL Lark specialization (`grammars/portable_sql_expr_core.lark`),
//! 3-dialect reserved keyword tables, and programmatic schema-parameterized `llguidance` lowering.

use std::collections::BTreeSet;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;

/// Shared dialect-invariant ANSI SQL expression, subquery, and keyword core
/// (`grammars/portable_sql_expr_core.lark`) spoken identically across SQLite, PostgreSQL, and MySQL.
pub const PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR: &str =
    include_str!("../../../../../../grammars/portable_sql_expr_core.lark");

const SQLITE_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:BIGINT|BLOB|BOOLEAN|CHAR(?:\\([0-9]+\\))?|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE(?:[ \\t]+PRECISION)?|FLOAT|INT|INTEGER|NUMERIC(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|REAL|SMALLINT|TEXT|VARCHAR(?:\\([0-9]+\\))?))/";
const POSTGRES_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:BIGINT|BOOLEAN|CHAR(?:\\([0-9]+\\))?|DATE|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE[ \\t]+PRECISION|INT|INTEGER|NUMERIC(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|REAL|SMALLINT|TEXT|TIME|TIMESTAMP|VARCHAR(?:\\([0-9]+\\))?))/";
const MYSQL_CAST_TYPE_RULE: &str = "CAST_TYPE\t\t: /(?i-u:(?:CHAR(?:\\([0-9]+\\))?|DATE|DATETIME|DECIMAL(?:\\([0-9]+(?:,[ \\t]*[0-9]+)?\\))?|DOUBLE|FLOAT|JSON|SIGNED|TIME|UNSIGNED))/";

/// Sorted list of the 58 SQLite reserved keywords rejected unquoted in identifier positions by
/// SQLite's parser (`SELECT order FROM ...`).
pub const SQLITE_RESERVED_KEYWORDS: &[&str] = &[
    "add",
    "all",
    "alter",
    "and",
    "as",
    "autoincrement",
    "between",
    "case",
    "cast",
    "check",
    "collate",
    "commit",
    "constraint",
    "create",
    "default",
    "deferrable",
    "delete",
    "distinct",
    "drop",
    "else",
    "escape",
    "except",
    "exists",
    "foreign",
    "from",
    "group",
    "having",
    "in",
    "index",
    "insert",
    "intersect",
    "into",
    "is",
    "isnull",
    "join",
    "limit",
    "not",
    "notnull",
    "null",
    "on",
    "or",
    "order",
    "primary",
    "raise",
    "references",
    "select",
    "set",
    "table",
    "then",
    "to",
    "transaction",
    "union",
    "unique",
    "update",
    "using",
    "values",
    "when",
    "where",
];

/// Sorted union of ANSI SQL, SQLite (including 3.25+ window/upsert/returning & literal keywords),
/// PostgreSQL, and MySQL reserved keywords (`"order"`, `"group"`, `"select"`, `"where"`, `"user"`,
/// `"check"`, `"table"`, `"index"`, `"key"`, `"match"`, `"view"`, `"true"`, `"false"`, etc.) that
/// MUST be double-quoted (`"..."`) in model-emitted portable ANSI SQL and [`crate::SqlIdent`].
pub const PORTABLE_SQL_RESERVED_KEYWORDS: &[&str] = &[
    "abort",
    "action",
    "add",
    "after",
    "all",
    "alter",
    "always",
    "analyze",
    "and",
    "as",
    "asc",
    "attach",
    "autoincrement",
    "before",
    "begin",
    "between",
    "both",
    "by",
    "cascade",
    "case",
    "cast",
    "check",
    "collate",
    "column",
    "commit",
    "conflict",
    "constraint",
    "create",
    "cross",
    "current",
    "current_date",
    "current_time",
    "current_timestamp",
    "current_user",
    "database",
    "default",
    "deferrable",
    "deferred",
    "delete",
    "dense_rank",
    "desc",
    "describe",
    "detach",
    "distinct",
    "div",
    "do",
    "drop",
    "each",
    "else",
    "end",
    "escape",
    "except",
    "exclude",
    "exclusive",
    "exists",
    "explain",
    "fail",
    "false",
    "fetch",
    "filter",
    "first",
    "following",
    "for",
    "foreign",
    "from",
    "full",
    "generated",
    "glob",
    "grant",
    "group",
    "groups",
    "having",
    "if",
    "ignore",
    "immediate",
    "in",
    "index",
    "indexed",
    "initially",
    "inner",
    "insert",
    "instead",
    "intersect",
    "interval",
    "into",
    "is",
    "isnull",
    "join",
    "key",
    "lag",
    "last",
    "lead",
    "leading",
    "left",
    "like",
    "limit",
    "localtime",
    "localtimestamp",
    "match",
    "materialized",
    "mod",
    "natural",
    "no",
    "not",
    "nothing",
    "notnull",
    "null",
    "nulls",
    "of",
    "offset",
    "on",
    "only",
    "or",
    "order",
    "others",
    "outer",
    "over",
    "partition",
    "placing",
    "plan",
    "pragma",
    "preceding",
    "primary",
    "query",
    "raise",
    "range",
    "rank",
    "recursive",
    "references",
    "regexp",
    "reindex",
    "release",
    "rename",
    "replace",
    "restrict",
    "returning",
    "revoke",
    "right",
    "rlike",
    "rollback",
    "row",
    "row_number",
    "rows",
    "savepoint",
    "select",
    "session_user",
    "set",
    "show",
    "some",
    "symmetric",
    "table",
    "temp",
    "temporary",
    "then",
    "ties",
    "to",
    "trailing",
    "transaction",
    "trigger",
    "true",
    "unbounded",
    "union",
    "unique",
    "unlock",
    "update",
    "user",
    "using",
    "vacuum",
    "values",
    "variadic",
    "view",
    "virtual",
    "when",
    "where",
    "window",
    "with",
    "within",
    "without",
    "xor",
];

/// Return `true` if `ident` (unquoted) is a SQLite reserved keyword.
#[inline]
pub fn is_sqlite_reserved_keyword(ident: &str) -> bool {
    let low = ident.trim().to_ascii_lowercase();
    SQLITE_RESERVED_KEYWORDS
        .binary_search(&low.as_str())
        .is_ok()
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
            '"' => out.push_str("\\\""),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

pub(super) const fn cast_type_rule_for_dialect(dialect: SqlDialectKind) -> &'static str {
    match dialect {
        SqlDialectKind::Sqlite => SQLITE_CAST_TYPE_RULE,
        SqlDialectKind::Postgres => POSTGRES_CAST_TYPE_RULE,
        SqlDialectKind::MySql => MYSQL_CAST_TYPE_RULE,
    }
}

/// Emit bounded ASCII `IDENTIFIER` (63 bytes on PostgreSQL, 64 otherwise) for aliases and 0-column
/// untyped table fallbacks, excluding every unquoted keyword in [`PORTABLE_SQL_RESERVED_KEYWORDS`]
/// plus glued clause keywords (`ORDERBY`, `GROUPBY`, `LEFTJOIN`, etc.).
pub(super) fn compile_non_reserved_identifier_terminal(dialect: SqlDialectKind) -> String {
    use std::fmt::Write as _;
    let tail = if dialect == SqlDialectKind::Postgres {
        62
    } else {
        63
    };
    let kw_union = PORTABLE_SQL_RESERVED_KEYWORDS.join("|");
    const IDENT_UPPER_KW_GLUE: &str = "CROSSJOIN|DELETE|DENSE_RANK|EXCEPT|GROUPBY|HAVING|INNERJOIN|INSERT|INTERSECT|JOIN|LEFTJOIN|LIMIT|NATURALJOIN|OFFSET|ORDERBY|RIGHTJOIN|ROW_NUMBER|SELECT|SET|UNION|UPDATE|VALUES|WHERE";
    let mut terminals = format!(
        "IDENTIFIER\t\t: /[a-zA-Z_][a-zA-Z0-9_]{{0,{tail}}}/ & ~/(?i:(?:{kw_union}|tables|columns|updat|inser|delet|selec|orderby|groupby|leftjoin|rightjoin|innerjoin|crossjoin|naturaljoin))/ & ~/(?:{IDENT_UPPER_KW_GLUE})[a-zA-Z0-9_]*/"
    );
    if dialect != SqlDialectKind::Postgres {
        terminals.push_str("\nQUOTED_IDENT: /\"(?:[^\"\\r\\n]|\"\")+\"/");
        return terminals;
    }
    terminals.push_str(concat!(
        "\nPG_CHAR1: /[\\x01-\\x09\\x0B-\\x0C\\x0E-\\x21\\x23-\\x7F]|\"\"/\n",
        "PG_CHAR2: /[\\x{80}-\\x{7FF}]/\n",
        "PG_CHAR3: /[\\x{800}-\\x{FFFF}]/\n",
        "PG_CHAR4: /[\\x{10000}-\\x{10FFFF}]/\n",
    ));
    for budget in 1usize..=63 {
        let _ = write!(terminals, "PG_IDENT{budget}: ");
        for width in 1..=budget.min(4) {
            if width > 1 {
                terminals.push_str(" | ");
            }
            let _ = write!(terminals, "PG_CHAR{width}");
            if width < budget {
                let _ = write!(terminals, " PG_IDENT{}?", budget - width);
            }
        }
        terminals.push('\n');
    }
    terminals.push_str(r#"QUOTED_IDENT: /"/ PG_IDENT63 /"/"#);
    terminals
}

/// Compile a deduplicated list of schema identifiers into a terminal definition under `dialect`
/// (`None` iff `idents` yields zero non-empty identifiers):
/// - Every identifier (including reserved keywords and special-character names) is accepted in
///   ANSI `"..."` (`""` escaped) inside `terminal_name` (**zero** MySQL backticks emitted).
/// - On `Sqlite | Postgres`, simple lowercase ASCII identifiers absent from
///   [`PORTABLE_SQL_RESERVED_KEYWORDS`] are also accepted unquoted via `(?i:...)`.
/// - On `MySql` (`lower_case_table_names = 0`), simple ASCII identifiers absent from
///   [`PORTABLE_SQL_RESERVED_KEYWORDS`] are accepted unquoted in **exact** schema case `(?:...)`.
pub(super) fn compile_schema_ident_terminal<'a, I>(
    idents: I,
    terminal_name: &str,
    dialect: SqlDialectKind,
) -> Option<String>
where
    I: IntoIterator<Item = &'a str>,
{
    schema_ident_terminal(idents, terminal_name, dialect, false)
}

fn schema_ident_terminal<'a>(
    idents: impl IntoIterator<Item = &'a str>, terminal_name: &str, dialect: SqlDialectKind,
    probe: bool,
) -> Option<String>
{
    let mut seen_exact = BTreeSet::new();
    let mut seen_unquoted = BTreeSet::new();
    let mut unquoted_branches = Vec::new();
    let mut double_quoted_branches = Vec::new();
    let mut escaped_branches = Vec::new();

    for raw in idents {
        let ident = if raw.trim().is_empty() { "" } else { raw };
        if ident.is_empty() || !seen_exact.insert(ident) {
            continue;
        }
        if probe {
            if let Some(escaped) = crate::TableName::escaped_probe_ident(ident) {
                escaped_branches.push(escape_lark_regex_literal(&escaped));
                continue;
            }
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
        match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => {
                // Accept canonical lowercase or canonical ALL-CAPS without permitting mixed-case
                // SpongeBob tokenizations (`DEsCriBe BoloMeter_Peak_TiCkeTS`).
                let mut canonical_cases = Vec::with_capacity(unquoted_branches.len() * 2);
                for b in &unquoted_branches {
                    canonical_cases.push(b.clone());
                    let up = b.to_ascii_uppercase();
                    if up != *b {
                        canonical_cases.push(up);
                    }
                }
                top_groups.push(format!("(?:{})", canonical_cases.join("|")));
            }
            SqlDialectKind::MySql => {
                top_groups.push(format!("(?:{})", unquoted_branches.join("|")));
            }
        }
    }
    if !double_quoted_branches.is_empty() {
        top_groups.push(format!("\\\"(?:{})\\\"", double_quoted_branches.join("|")));
    }
    top_groups.extend(escaped_branches);

    Some(format!(
        "{terminal_name}: /(?-u:(?:{}))/",
        top_groups.join("|")
    ))
}

/// Compatibility helper returning `(terminal_name, Some(terminal_def))` for callers in
/// `epistemic_cartridge`.
pub(in crate::grammar_trie) fn compile_schema_ident_lark_rule_and_terminal<'a, I>(
    idents: I,
    terminal_name: &str,
    dialect: SqlDialectKind,
) -> Option<(String, Option<String>)>
where
    I: IntoIterator<Item = &'a str>,
{
    let term_def = schema_ident_terminal(idents, terminal_name, dialect, true)?;
    Some((terminal_name.to_string(), Some(term_def)))
}

pub(in crate::grammar_trie) fn specialize_portable_lark_for_schemas(
    schemas: &[TableSchema],
    start_rule: &str,
    empty_fallback_mode: portia_core::Mode,
    dialect: SqlDialectKind,
    executed_epoch_reads: &[String],
    required_unread_tables: Option<&std::collections::BTreeSet<crate::TableName>>,
) -> portia_core::GrammarCartridgeSpec {
    specialize_portable_lark_for_schemas_with_tier(
        schemas,
        start_rule,
        empty_fallback_mode,
        dialect,
        executed_epoch_reads,
        required_unread_tables,
        super::ReadGrammarTier::StrictContextFree,
    )
}

/// Specialize a trusted start rule with the same mode, dialect and replay restrictions as
/// the live cartridge. The analytical tier requires schema binding before execution.
pub fn specialize_portable_lark_for_schemas_with_tier(
    schemas: &[TableSchema],
    start_rule: &str,
    mode: portia_core::Mode,
    dialect: SqlDialectKind,
    executed_epoch_reads: &[String],
    required_unread_tables: Option<&std::collections::BTreeSet<crate::TableName>>,
    tier: super::ReadGrammarTier,
) -> portia_core::GrammarCartridgeSpec {
    super::dml_builder::assemble_specialized_portable_lark(
        schemas, start_rule, mode, dialect, executed_epoch_reads, required_unread_tables, tier,
    )
}

/// Compile a dialect-, mode-, and schema-specialized `llguidance` Lark grammar from `schemas`.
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
                &[],
                None,
            )
        }
        portia_core::Mode::Read => {
            if schemas.is_empty() {
                return crate::grammar_trie::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(
                schemas,
                "start: select_stmt \";\"?",
                mode,
                dialect,
                &[],
                None,
            )
        }
        portia_core::Mode::Write => {
            if schemas.is_empty() {
                return crate::grammar_trie::sealed_mode_empty_payload_spec(mode);
            }
            specialize_portable_lark_for_schemas(
                schemas,
                "start: (update_stmt | insert_stmt | delete_stmt) \";\"?",
                mode,
                dialect,
                &[],
                None,
            )
        }
        portia_core::Mode::Result | portia_core::Mode::Ask | portia_core::Mode::Abstain => {
            portia_core::GrammarCartridgeSpec::Unconstrained
        }
    }
}

/// Compile a mode- and schema-specialized `llguidance` Lark grammar under [`SqlDialectKind::Sqlite`].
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
