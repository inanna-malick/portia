//! Upstream `sqlite.lark` specialization, SQLite keyword tables, and schema-parameterized `llguidance` lowering.

use std::collections::BTreeSet;

use portia_core::TableSchema;

/// Upstream SQLite Lark EBNF grammar (`grammars/upstream/sqlite.lark` from `ligurio/lark-grammars`),
/// with full `expr` productions enabled and standard Lark `STRING_LITERAL` / `IDENTIFIER` / `%ignore` rules.
pub const UPSTREAM_SQLITE_LARK_GRAMMAR: &str =
    include_str!("../../../../grammars/upstream/sqlite.lark");

/// Sorted list of the 58 SQLite reserved keywords rejected unquoted in identifier positions by
/// SQLite's C parser (`SELECT order FROM ...`, `PRAGMA table_info(order);`), which MUST be quoted
/// as `"kw"` or `` `kw` `` when used as a table or column name.
pub const SQLITE_RESERVED_KEYWORDS: &[&str] = &[
    "add", "all", "alter", "and", "as", "autoincrement", "between", "case", "cast", "check",
    "collate", "commit", "constraint", "create", "default", "deferrable", "delete", "distinct",
    "drop", "else", "escape", "except", "exists", "foreign", "from", "group", "having", "in",
    "index", "insert", "intersect", "into", "is", "isnull", "join", "limit", "not", "notnull",
    "null", "on", "or", "order", "primary", "raise", "references", "select", "set", "table",
    "then", "to", "transaction", "union", "unique", "update", "using", "values", "when", "where",
];

/// Sorted list of the 66 non-reserved `K_*` keyword terminals defined in `grammars/upstream/sqlite.lark`
/// (`key`, `view`, `row`, `plan`, `query`, `action`, `temp`, `trigger`, etc.) that SQLite accepts BOTH
/// unquoted and quoted as identifiers, and which therefore require a rule-level `"kw"i` literal alongside
/// the uppercase DFA terminal so `K_*` lexer priority in `sqlite.lark` does not shadow bare `kw`.
pub(crate) const SQLITE_LARK_NONRESERVED_KEYWORDS: &[&str] = &[
    "abort", "action", "after", "analyze", "asc", "attach", "before", "begin", "by", "cascade",
    "column", "conflict", "cross", "current_date", "current_time", "current_timestamp", "database",
    "deferred", "desc", "detach", "each", "end", "exclusive", "explain", "fail", "for", "full",
    "glob", "if", "ignore", "immediate", "indexed", "initially", "inner", "instead", "key", "left",
    "like", "match", "natural", "no", "of", "offset", "outer", "plan", "pragma", "query",
    "recursive", "regexp", "reindex", "release", "rename", "replace", "restrict", "right",
    "rollback", "row", "savepoint", "temp", "temporary", "trigger", "vacuum", "view", "virtual",
    "with", "without",
];

/// Return `true` if `ident` (unquoted) is a SQLite reserved keyword that SQLite rejects in
/// bare identifier positions unless quoted (`"..."` or `` `...` ``).
#[inline]
pub fn is_sqlite_reserved_keyword(ident: &str) -> bool {
    let low = ident.trim().to_ascii_lowercase();
    SQLITE_RESERVED_KEYWORDS
        .binary_search(&low.as_str())
        .is_ok()
}

#[inline]
fn is_sqlite_lark_nonreserved_keyword(ident_lower: &str) -> bool {
    SQLITE_LARK_NONRESERVED_KEYWORDS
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

/// Quote `ident` with standard SQLite double quotes (`"..."`, doubling internal `"`) iff `ident`
/// is empty, contains non-simple-ASCII characters (`"user-id"`, `"first name"`), or collides with
/// one of [`SQLITE_RESERVED_KEYWORDS`] (`"order"`, `"group"`, `"index"`, `"table"`, etc.).
#[inline]
pub(crate) fn quote_sqlite_ident_if_needed(ident: &str) -> String {
    if is_simple_ascii_sql_ident(ident) && !is_sqlite_reserved_keyword(ident) {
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
///   `"..."` (`""` escaped) and `` `...` `` (`` `` `` escaped) inside `terminal_name`.
/// - Simple ASCII non-reserved identifiers are also accepted unquoted (or as `"kw"i` literals for
///   `sqlite.lark`'s 66 non-reserved `K_*` tokens); SQLite's 58 reserved keywords require quotes.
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
    let mut backtick_quoted_branches = Vec::new();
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
        let bq_escaped = escape_lark_regex_literal(&ident.replace('`', "``"));
        double_quoted_branches.push(dq_escaped);
        backtick_quoted_branches.push(bq_escaped);

        if is_simple_ascii_sql_ident(ident) && !is_sqlite_reserved_keyword(ident) {
            if is_sqlite_lark_nonreserved_keyword(&low) {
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

    let mut top_groups = Vec::with_capacity(3);
    if !unquoted_branches.is_empty() {
        top_groups.push(format!("(?:{})", unquoted_branches.join("|")));
    }
    if !double_quoted_branches.is_empty() {
        top_groups.push(format!("\\\"(?:{})\\\"", double_quoted_branches.join("|")));
    }
    if !backtick_quoted_branches.is_empty() {
        top_groups.push(format!("`(?:{})`", backtick_quoted_branches.join("|")));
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

pub(super) fn specialize_sqlite_lark_for_schemas(
    schemas: &[TableSchema],
    start_rule: &str,
) -> portia_core::GrammarCartridgeSpec {
    let Some((table_rhs, table_term_def)) = compile_schema_ident_lark_rule_and_terminal(
        schemas.iter().map(|sc| sc.table_name.as_str()),
        "SCHEMA_TABLE_IDENT",
    ) else {
        return portia_core::GrammarCartridgeSpec::Unconstrained;
    };

    let col_compiled = compile_schema_ident_lark_rule_and_terminal(
        schemas
            .iter()
            .flat_map(|sc| sc.columns.iter().map(|c| c.name.as_str())),
        "SCHEMA_COLUMN_IDENT",
    );

    let table_rule = format!("table_name\t\t: {table_rhs}");
    let (column_rule, col_term_def) = match col_compiled {
        Some((col_rhs, term_def)) => (format!("column_name\t\t: {col_rhs}"), term_def),
        None => ("column_name\t\t: any_name".to_string(), None),
    };

    // Intentional left-to-right CFG invariant: in SQL (`SELECT q.col FROM tbl AS q`), the qualifier
    // `q` appears BEFORE `FROM tbl AS q` binds any alias. Because Earley CFGs are context-free,
    // loosening `q` to `IDENTIFIER` would let the model commit to `SELECT hallucinated_tbl.col` at
    // token 1; binding `table_name` strictly to discovered `SCHEMA_TABLE_IDENT` keeps every
    // qualified column reference (`Accounts_Ledger_2.record_id`) causally sound left-to-right.
    const SQLITE_BUILTIN_FUNC_RULE: &str = "function_name\t\t: /(?i-u:(?:abs|avg|coalesce|count|date|datetime|group_concat|hex|ifnull|iif|instr|json_extract|julianday|length|lower|ltrim|max|min|nullif|printf|quote|replace|round|rtrim|sign|strftime|substr|substring|sum|time|total|trim|typeof|unicode|upper|zeroblob))/";
    // Prefix-disjoint non-literal projection grammar banning degenerate bare-literal `SELECT 1`,
    // `SELECT 'ok'`, `SELECT NULL`, `SELECT -1`, `SELECT (1)`, and `SELECT 1 + 2` projections while
    // preserving `*`, `t.*`, columns, functions/aggregates, `CASE`, `CAST`, subqueries, `(col + 1)`,
    // `col + 1`, and `1 + col` with zero Earley ambiguity.
    const NON_LITERAL_RESULT_COLUMN_RULE: &str = concat!(
        "result_column : \"*\" | table_name \".\" \"*\" | proj_expr ( K_AS? column_alias )?\n",
        "proj_expr : proj_or_expr | proj_lit_lhs ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" | \"||\" | \"<<\" | \">>\" | \"&\" | \"|\" ) proj_expr\n",
        "proj_lit_lhs : ( \"-\" | \"+\" | \"~\" )* ( literal_value | BIND_PARAMETER )\n",
        "proj_or_expr : proj_and_expr ( K_OR and_expr )*\n",
        "proj_and_expr : proj_not_expr ( K_AND not_expr )*\n",
        "proj_not_expr : K_NOT proj_not_expr | proj_cmp_expr\n",
        "proj_cmp_expr : proj_add_expr ( ( \"=\" | \"==\" | \"!=\" | \"<>\" | \"<\" | \"<=\" | \">\" | \">=\" ) add_expr | K_IS K_NOT? add_expr | ( K_ISNULL | K_NOTNULL | K_NOT K_NULL ) | K_NOT? ( K_LIKE | K_GLOB | K_REGEXP | K_MATCH ) add_expr ( K_ESCAPE add_expr )? | K_NOT? K_BETWEEN add_expr K_AND add_expr | K_NOT? K_IN ( \"(\" ( select_stmt | expr ( \",\" expr )* )? \")\" | ( database_name \".\" )? table_name ) )?\n",
        "proj_add_expr : proj_mul_expr ( ( \"+\" | \"-\" | \"||\" | \"<<\" | \">>\" | \"&\" | \"|\" ) mul_expr )*\n",
        "proj_mul_expr : proj_unary_expr ( ( \"*\" | \"/\" | \"%\" ) unary_expr )*\n",
        "proj_unary_expr : ( \"-\" | \"+\" | \"~\" ) proj_unary_expr | proj_atom ( K_COLLATE collation_name )*\n",
        "proj_atom : function_name \"(\" ( K_DISTINCT? expr ( \",\" expr )* | \"*\" )? \")\" | ( ( database_name \".\" )? table_name \".\" )? column_name | \"(\" proj_expr \")\" | K_CAST \"(\" expr K_AS type_name \")\" | ( K_NOT? K_EXISTS )? \"(\" select_stmt \")\" | K_CASE expr? ( K_WHEN expr K_THEN expr )+ ( K_ELSE expr )? K_END | raise_function"
    );

    let mut lark = UPSTREAM_SQLITE_LARK_GRAMMAR
        .replacen("start\t\t: parse", start_rule, 1)
        .replacen(
            "database_name\t\t: any_name",
            "database_name\t\t: \"main\"i | \"temp\"i",
            1,
        )
        .replacen("function_name\t\t: any_name", SQLITE_BUILTIN_FUNC_RULE, 1)
        .replacen(
            "result_column : \"*\" | table_name \".\" \"*\" | expr ( K_AS? column_alias )?",
            NON_LITERAL_RESULT_COLUMN_RULE,
            1,
        )
        .replacen(
            "STRING_LITERAL \t: /('([^']|'')*')/",
            "STRING_LITERAL \t: /'(?:[^'\\r\\n]|''){0,120}'/",
            1,
        )
        .replacen(
            "pragma_value : signed_number | name | STRING_LITERAL",
            "pragma_value : table_name",
            1,
        )
        .replacen("table_name\t\t: any_name", &table_rule, 1)
        .replacen("column_name\t\t: any_name", &column_rule, 1);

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

/// Compile a mode- and schema-specialized `llguidance` Lark grammar from [`UPSTREAM_SQLITE_LARK_GRAMMAR`]
/// and the exact `schemas` slice passed by the caller (`0` implicit decoy column filtering; callers
/// that explicitly want decoys stripped may call [`TableSchema::without_quarantined_decoys`]).
pub fn compile_sqlite_lark_grammar_for_schemas(
    schemas: &[TableSchema],
    mode: portia_core::Mode,
) -> portia_core::GrammarCartridgeSpec {
    if schemas.is_empty() {
        return portia_core::GrammarCartridgeSpec::Unconstrained;
    }
    let start_rule = match mode {
        portia_core::Mode::Probe => "start: (\"SHOW TABLES\"i | \"DESCRIBE \"i table_name) \";\"?",
        portia_core::Mode::Read => {
            "start: (select_stmt | compound_select_stmt | simple_select_stmt) \";\"?"
        }
        portia_core::Mode::Write => "start: (update_stmt | insert_stmt | delete_stmt) \";\"?",
        portia_core::Mode::Result | portia_core::Mode::Ask | portia_core::Mode::Abstain => {
            return portia_core::GrammarCartridgeSpec::Unconstrained;
        }
    };
    specialize_sqlite_lark_for_schemas(schemas, start_rule)
}
