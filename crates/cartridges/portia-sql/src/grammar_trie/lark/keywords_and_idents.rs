//! Portable ANSI SQL Lark specialization (`grammars/portable_sql_expr_core.lark`),
//! 3-dialect reserved keyword tables, and programmatic schema-parameterized `llguidance` lowering.

use std::collections::BTreeSet;
use std::fmt::Write as _;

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
    "separator",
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

/// Emit cyclic `O(1)` Kleene-`*` ASCII `IDENTIFIER` and `QUOTED_IDENT` terminals for aliases and
/// 0-column untyped table fallbacks, excluding every unquoted keyword in
/// [`PORTABLE_SQL_RESERVED_KEYWORDS`] plus glued clause keywords (`ORDERBY`, `GROUPBY`, etc.).
/// Dialect byte-width limits (such as PostgreSQL `NAMEDATALEN` 63-byte identifiers) are enforced
/// post-parse in `bound_sql::scope_cols::check_identifier_widths` rather than unrolling DFA states.
pub(super) fn compile_non_reserved_identifier_terminal(_dialect: SqlDialectKind) -> String {
    let kw_union = PORTABLE_SQL_RESERVED_KEYWORDS.join("|");
    const IDENT_UPPER_KW_GLUE: &str = "CROSS_?JOIN|FULL_?JOIN|GROUP_?BY|INNER_?JOIN|LEFT_?(?:OUTER_?)?JOIN|NATURAL_?JOIN|ORDER_?BY|OUTER_?JOIN|RIGHT_?(?:OUTER_?)?JOIN|ON_|USING_|WHERE_|HAVING_|LIMIT_|OFFSET_";
    const IDENT_SINGLE_UPPER_KW_GLUE: &str = "DELETE|DENSE_RANK|EXCEPT|HAVING|INSERT|INTERSECT|JOIN|LIMIT|OFFSET|ROW_NUMBER|SELECT|SET|UNION|UPDATE|VALUES|WHERE";
    let kw_excl = format!(
        "(?i-u:(?:{kw_union}|tables|columns|updat|inser|delet|selec))"
    );
    format!(
        concat!(
            "IDENTIFIER\t\t: /(?-u:[a-zA-Z_][a-zA-Z0-9_]*)/ & ~/{kw_excl}/ & ~/(?i-u:(?:{glue})[a-zA-Z0-9_]*)/ & ~/(?-u:(?:{single_glue})[a-zA-Z0-9_]*)/\n",
            "QUOTED_IDENT: /\"(?:[^\"\\r\\n]|\"\")+\"/\n",
        ),
        kw_excl = kw_excl,
        glue = IDENT_UPPER_KW_GLUE,
        single_glue = IDENT_SINGLE_UPPER_KW_GLUE,
    )
}

/// Compile a deduplicated list of schema identifiers into a terminal definition under `dialect`
/// (`None` iff `idents` yields zero non-empty identifiers):
/// - Every identifier (including reserved keywords and special-character names) is accepted in
///   ANSI `"..."` (`""` escaped) inside `terminal_name` (**zero** MySQL backticks emitted).
/// - SQLite folds ASCII letters in physical names, including inside quoted identifiers.
/// - On PostgreSQL, simple lowercase ASCII identifiers absent from
///   [`PORTABLE_SQL_RESERVED_KEYWORDS`] are also accepted unquoted in lowercase or uppercase.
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

/// An open correlation name cannot act as a second route to a disclosed
/// physical table. PostgreSQL folds all unquoted case variants, including
/// mixed-case spellings outside our canonical table-name grammar.
pub(super) fn open_qualifier_terminal(schemas: &[&crate::schema::TableSchema], dialect: SqlDialectKind) -> String {
    let mut rule = String::from("OPEN_QUALIFIER_IDENT: (IDENTIFIER | QUOTED_IDENT) & ~SCHEMA_TABLE_IDENT");
    if dialect == SqlDialectKind::Postgres {
        let names: Vec<_> = schemas.iter().map(|schema| schema.table_name.as_str())
            .filter(|name| is_simple_ascii_sql_ident(name) && !name.bytes().any(|b| b.is_ascii_uppercase()))
            .map(escape_lark_regex_literal)
            .collect();
        if !names.is_empty() {
            rule.push_str(&format!(" & ~/(?i-u:{})/", names.join("|")));
        }
    }
    rule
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
            SqlDialectKind::Postgres => {
                is_simple_ascii_sql_ident(ident)
                    && !ident.bytes().any(|b| b.is_ascii_uppercase())
                    && !is_portable_sql_reserved_keyword(ident)
            }
            SqlDialectKind::Sqlite | SqlDialectKind::MySql => {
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
            SqlDialectKind::Sqlite => {
                top_groups.push(format!("(?i-u:{})", unquoted_branches.join("|")));
            }
            SqlDialectKind::Postgres => {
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
        let alternatives = double_quoted_branches.join("|");
        let flags = if dialect == SqlDialectKind::Sqlite { "i-u" } else { "-u" };
        top_groups.push(format!("\\\"(?{flags}:{alternatives})\\\""));
    }
    top_groups.extend(escaped_branches);

    Some(format!(
        "{terminal_name}: /(?-u:(?:{}))/",
        top_groups.join("|")
    ))
}

/// A path through the batch remembers the physical identities of its previous
/// targets. With four targets only three indices need to cross a separator.
pub(in crate::grammar_trie) fn compile_describe_batch<'a>(
    idents: impl IntoIterator<Item = &'a str>,
    dialect: SqlDialectKind,
) -> anyhow::Result<Option<String>> {
    use crate::bound_sql::MAX_DESCRIBE_TABLES;

    const FIELD_BITS: usize = u64::BITS as usize / (MAX_DESCRIBE_TABLES - 1);
    let tables: BTreeSet<_> = idents.into_iter()
        .filter(|name| !name.trim().is_empty())
        .map(|name| crate::TableName::for_dialect(name, dialect))
        .collect();
    if tables.is_empty() {
        return Ok(None);
    }
    anyhow::ensure!(tables.len() <= 1 << FIELD_BITS, "too many distinct DESCRIBE targets for the native batch grammar");
    let mut rules = String::from("\nprobe_next: \", \" | \",\" | /;[ \\t\\r\\n]{0,4}(DESCRIBE|describe)[ \\t\\r\\n]{1,4}/\n");
    for (index, table) in tables.iter().enumerate() {
        let terminal = format!("PROBE_TABLE_{index}");
        if let Some(def) = schema_ident_terminal([table.as_str()], &terminal, dialect, true) {
            let _ = writeln!(rules, "{def}");
        }
    }
    let depth = tables.len().min(MAX_DESCRIBE_TABLES);
    for position in 0..depth {
        let parameter = if position == 0 { "" } else { "::_" };
        let _ = write!(rules, "probe_at_{position}{parameter}: ");
        for index in 0..tables.len() {
            if index > 0 {
                rules.push_str(" | ");
            }
            let _ = write!(rules, "( PROBE_TABLE_{index}");
            if position + 1 < depth {
                let next = position + 1;
                if position == 0 {
                    let _ = write!(rules, " probe_more_{next}::{index}");
                } else {
                    let with_index = (index as u64) << (position * FIELD_BITS);
                    let _ = write!(rules, " probe_more_{next}::bit_or({with_index:#x})");
                }
            }
            rules.push_str(" )");
            if let Some(guard) = (0..position).map(|previous| {
                let start = previous * FIELD_BITS;
                format!("ne([{start}:{}], {index})", start + FIELD_BITS)
            }).reduce(|left, right| format!("and({left}, {right})")) {
                let _ = write!(rules, " %if {guard}");
            }
        }
        rules.push('\n');
        if position > 0 {
            // EBNF applies inside the rule, after the previous index has been stored.
            let _ = writeln!(rules, "probe_more_{position}::_: (probe_next probe_at_{position}::_)? %if le(_, 0xffffffffffffffff)");
        }
    }
    Ok(Some(rules))
}

/// Loop-free open-identifier `DESCRIBE` batch (`1..=4` targets) accepting any non-reserved
/// ASCII identifier, ANSI double-quoted identifier, or escaped multiline catalog identifier.
#[must_use]
pub(in crate::grammar_trie) fn compile_open_describe_batch(dialect: SqlDialectKind) -> String {
    let ident_terms = compile_non_reserved_identifier_terminal(dialect);
    format!(
        concat!(
            "\nprobe_next: \", \" | \",\" | /;[ \\t\\r\\n]{{0,4}}(DESCRIBE|describe)[ \\t\\r\\n]{{1,4}}/\n",
            "ESCAPED_PROBE_IDENT: /E\"(?:[^\"\\\\\\r\\n]|\"\"|\\\\\\\\)*(?:\\\\[rn])(?:[^\"\\\\\\r\\n]|\"\"|\\\\\\\\|\\\\[rn])*\"/\n",
            "{ident_terms}\n",
            "any_name: IDENTIFIER | QUOTED_IDENT\n",
            "probe_target: any_name | ESCAPED_PROBE_IDENT\n",
            "probe_at_0: probe_target probe_more_1?\n",
            "probe_more_1: probe_next probe_target probe_more_2?\n",
            "probe_more_2: probe_next probe_target probe_more_3?\n",
            "probe_more_3: probe_next probe_target\n",
        ),
        ident_terms = ident_terms.trim_end_matches('\n'),
    )
}

fn specialize_portable_lark_for_schemas(
    schemas: &[TableSchema],
    start_rule: &str,
    empty_fallback_mode: portia_core::Mode,
    dialect: SqlDialectKind,
    executed_epoch_reads: &[String],
    required_unread_tables: Option<&std::collections::BTreeSet<crate::TableName>>,
) -> portia_core::GrammarCartridgeSpec {
    super::dml_builder::assemble_specialized_portable_lark(
        schemas,
        start_rule,
        empty_fallback_mode,
        dialect,
        &super::EpochReadScope::new(executed_epoch_reads, dialect, required_unread_tables.cloned()),
        &[],
        super::ReadGrammarTier::AnalyticalWithCteAndAliases,
        true,
    )
}

/// Specialize a trusted start rule over a closed disclosed catalog (`allow_open_relations`
/// is `true` only when `schemas.is_empty()`, matching post-`SHOW TABLES` catalog closure
/// and isolated catalog-only checks; use [`compile_portable_lark_grammar_for_schemas_for_dialect`]
/// for Turn-0 partial schemas before `SHOW TABLES`). The analytical tier requires schema binding
/// before execution.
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
        schemas,
        start_rule,
        mode,
        dialect,
        &super::EpochReadScope::new(executed_epoch_reads, dialect, required_unread_tables.cloned()),
        &[],
        tier,
        schemas.is_empty(),
    )
}

/// Compile a dialect-, mode-, and schema-specialized `llguidance` Lark grammar from `schemas`,
/// keeping open dialect-valid relations enabled (`allow_open_relations = true`) so partial
/// `schemas` match Turn-0 `DESCRIBE`-before-`SHOW TABLES` specialization.
pub fn compile_portable_lark_grammar_for_schemas_for_dialect(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
    dialect: SqlDialectKind,
) -> portia_core::GrammarCartridgeSpec {
    match mode {
        portia_core::Mode::Probe => {
            let describe_rules = compile_open_describe_batch(dialect);
            portia_core::GrammarCartridgeSpec::lark(format!(
                "start: ((\"SHOW TABLES\" | \"show tables\") | ((\"DESCRIBE\" | \"describe\") /[ \\t\\r\\n]{{1,4}}/ probe_at_0)) \";\"?{describe_rules}"
            ))
        }
        portia_core::Mode::Read => specialize_portable_lark_for_schemas(
            schemas,
            "start: select_stmt \";\"?",
            mode,
            dialect,
            &[],
            None,
        ),
        portia_core::Mode::Write => specialize_portable_lark_for_schemas(
            schemas,
            "start: (update_stmt | insert_stmt | delete_stmt) \";\"?",
            mode,
            dialect,
            &[],
            None,
        ),
        portia_core::Mode::Result | portia_core::Mode::Ask | portia_core::Mode::Abstain => {
            portia_core::GrammarCartridgeSpec::Unconstrained
        }
    }
}
