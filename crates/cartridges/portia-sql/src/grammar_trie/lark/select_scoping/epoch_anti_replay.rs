//! Relation & epoch read-scope compilation (`EpochReadScope`, `CompiledReadRelationSpec`,
//! `QualifiedColumnRules`) plus `sqlparser`-backed detection of already-executed unscoped
//! wildcard reads (`SELECT * FROM <tbl>` / `SELECT <tbl>.* FROM <tbl>`) at the active
//! `db_version` so repeat wildcard reads require `WHERE` or `GROUP BY` without deadlocking.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::schema::{ColumnSchema, TableSchema};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::super::keywords_and_idents::compile_schema_ident_terminal;
use super::super::numeric_exprs::{column_homonym_key, partition_columns_by_homonym};
use super::ScopedColumnTyping;

/// Effective read-history restrictions consumed by the grammar. Equivalent SQL histories
/// therefore share a compiled read grammar after the automaton authorizes the current turn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpochReadScope {
    unscoped_wildcard_tables: BTreeSet<TableName>,
    pub(super) required_unread_tables: Option<BTreeSet<TableName>>,
}

impl EpochReadScope {
    pub(crate) fn new(
        reads: &[String],
        dialect: SqlDialectKind,
        required_unread_tables: Option<BTreeSet<TableName>>,
    ) -> Self {
        Self {
            unscoped_wildcard_tables: reads
                .iter()
                .filter_map(|sql| extract_unscoped_wildcard_read_table(sql, dialect))
                .collect(),
            required_unread_tables,
        }
    }
}

#[derive(Clone)]
pub(super) struct CompiledReadRelationSpec {
    pub schema_idx: usize,
    pub tbl_term_name: String,
    pub num_term_name: Option<String>,
    pub non_num_term_name: Option<String>,
    pub text_term_name: Option<String>,
    pub bool_term_name: Option<String>,
    pub col_keys: BTreeSet<String>,
    pub untyped_any: bool,
    pub has_self_fk: bool,
    pub unscoped_wildcard_seen: bool,
    pub allowed_single: bool,
}

impl CompiledReadRelationSpec {
    pub(super) fn scoped_typing(&self, dialect: SqlDialectKind) -> ScopedColumnTyping {
        let qual_prefix = format!("( {} \".\" )?", self.tbl_term_name);
        if self.untyped_any
            || (self.num_term_name.is_none()
                && self.non_num_term_name.is_none()
                && self.bool_term_name.is_none())
        {
            let rhs = format!("{qual_prefix} any_name");
            return ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(rhs.clone()),
                text_col_ref_rhs: Some(rhs),
                bool_col_ref_rhs: None,
            };
        }
        ScopedColumnTyping {
            dialect,
            physical_scope: None,
            num_col_ref_rhs: self
                .num_term_name
                .as_ref()
                .map(|n| format!("{qual_prefix} {n}")),
            non_num_col_ref_rhs: self
                .non_num_term_name
                .as_ref()
                .map(|nn| format!("{qual_prefix} {nn}")),
            text_col_ref_rhs: self
                .text_term_name
                .as_ref()
                .map(|tx| format!("{qual_prefix} {tx}")),
            bool_col_ref_rhs: self
                .bool_term_name
                .as_ref()
                .map(|b| format!("{qual_prefix} {b}")),
        }
    }

    #[inline]
    pub(super) fn has_any_col_key(&self, keys: &BTreeSet<String>) -> bool {
        self.untyped_any || keys.iter().any(|k| self.col_keys.contains(k))
    }

    #[inline]
    pub(super) fn has_all_col_keys(&self, keys: &BTreeSet<String>) -> bool {
        !self.untyped_any && !keys.is_empty() && keys.iter().all(|k| self.col_keys.contains(k))
    }
}

pub(in crate::grammar_trie::lark) struct QualifiedColumnRules {
    pub has_qual_num: bool,
    pub has_qual_non_num: bool,
    pub has_qual_text: bool,
    pub has_qual_bool: bool,
    pub has_qual_any: bool,
}

fn extract_unscoped_wildcard_read_table(sql: &str, dialect: SqlDialectKind) -> Option<TableName> {
    use sqlparser::ast::{GroupByExpr, SelectItem, SetExpr, Statement, TableFactor};
    use sqlparser::parser::Parser as SqlParser;

    let mut stmts = SqlParser::parse_sql(dialect.sqlparser_dialect(), sql).ok()?;
    if stmts.len() != 1 {
        return None;
    }
    let Statement::Query(query) = stmts.pop()? else {
        return None;
    };
    if query.with.is_some()
        || query.order_by.is_some()
        || query.limit.is_some()
        || query.offset.is_some()
        || query.fetch.is_some()
    {
        return None;
    }
    let SetExpr::Select(sel) = query.body.as_ref() else {
        return None;
    };
    if sel.distinct.is_some() || sel.selection.is_some() || sel.having.is_some() {
        return None;
    }
    match &sel.group_by {
        GroupByExpr::Expressions(exprs, _) if exprs.is_empty() => {}
        GroupByExpr::Expressions(_, _) | GroupByExpr::All(_) => return None,
    }
    if sel.from.len() != 1 || !sel.from[0].joins.is_empty() {
        return None;
    }
    let TableFactor::Table {
        name, alias, ..
    } = &sel.from[0].relation
    else {
        return None;
    };
    let tbl_name = TableName::from_object_name_leaf(name, dialect);
    let qual_name = alias
        .as_ref()
        .map_or_else(|| tbl_name.clone(), |a| TableName::from_ast_ident(&a.name, dialect));
    if sel.projection.is_empty()
        || !sel.projection.iter().all(|item| match item {
            SelectItem::Wildcard(_) => true,
            SelectItem::QualifiedWildcard(qname, _) => {
                TableName::from_object_name_leaf(qname, dialect) == qual_name
            }
            SelectItem::UnnamedExpr(_) | SelectItem::ExprWithAlias { .. } => false,
        })
    {
        return None;
    }
    Some(tbl_name)
}

pub(super) fn lexical_qualifiers(dedup_schemas: &[&TableSchema], dialect: SqlDialectKind) -> bool {
    dedup_schemas.len() > super::MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS && {
        let names: BTreeSet<_> = dedup_schemas
            .iter()
            .map(|schema| column_homonym_key(schema.table_name.trim(), dialect))
            .collect();
        dedup_schemas.iter().all(|schema| {
            !schema.columns.is_empty()
                && schema.columns.iter().all(|col| !names.contains(&column_homonym_key(col.name.trim(), dialect)))
        })
    }
}

pub(super) fn compile_read_relation_specs(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    dialect: SqlDialectKind,
    emit_full_select_scoping: bool,
    epoch_scope: &EpochReadScope,
) -> (Vec<CompiledReadRelationSpec>, QualifiedColumnRules) {
    let mut rel_specs = Vec::with_capacity(dedup_schemas.len());
    let mut qual_num_branches = Vec::new();
    let mut qual_non_num_branches = Vec::new();
    let mut qual_text_branches = Vec::new();
    let mut qual_bool_branches = Vec::new();
    let mut qual_any_branches = Vec::new();

    let lexical_qualifiers = lexical_qualifiers(dedup_schemas, dialect);
    let dot = if lexical_qualifiers {
        r"/[ \n]?\.[ \n]?/"
    } else {
        r#"".""#
    };
    let unknown = if lexical_qualifiers {
        "( IDENTIFIER | QUOTED_IDENT )"
    } else {
        "any_name"
    };
    for (idx, sc) in dedup_schemas.iter().enumerate() {
        let tbl_term_name = format!("READ_TBL_{idx}_IDENT");
        let Some(tbl_term_def) = compile_schema_ident_terminal(
            std::iter::once(sc.table_name.as_str()),
            &tbl_term_name,
            dialect,
        ) else {
            continue;
        };
        terminal_defs.push(tbl_term_def);

        let self_tbl_key = TableName::for_dialect(&sc.table_name, dialect);
        let unscoped_wildcard_seen = emit_full_select_scoping && epoch_scope.unscoped_wildcard_tables.contains(&self_tbl_key);
        let allowed_single = epoch_scope
            .required_unread_tables.as_ref()
            .is_none_or(|u| u.contains(&self_tbl_key));
        let has_self_fk = sc
            .foreign_keys
            .iter()
            .any(|fk| TableName::for_dialect(&fk.parent_table, dialect) == self_tbl_key);

        let valid_cols: Vec<&ColumnSchema> = sc
            .columns
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .collect();
        if valid_cols.is_empty() {
            qual_any_branches.push(format!("{tbl_term_name} {dot} {unknown}"));
            qual_non_num_branches.push(format!("{tbl_term_name} {dot} {unknown}"));
            qual_text_branches.push(format!("{tbl_term_name} {dot} {unknown}"));
            rel_specs.push(CompiledReadRelationSpec {
                schema_idx: idx,
                tbl_term_name,
                num_term_name: None,
                non_num_term_name: None,
                text_term_name: None,
                bool_term_name: None,
                col_keys: BTreeSet::new(),
                untyped_any: true,
                has_self_fk,
                unscoped_wildcard_seen,
                allowed_single,
            });
            continue;
        }

        let col_keys: BTreeSet<String> = valid_cols
            .iter()
            .map(|c| column_homonym_key(c.name.trim(), dialect))
            .collect();
        let col_sets = partition_columns_by_homonym(valid_cols.iter().copied(), dialect);
        let non_num_names = col_sets
            .strictly_non_numeric
            .into_iter()
            .chain(col_sets.homonym_mixed);

        let push_col_term = |defs: &mut Vec<String>, names: Vec<&str>, cand: String| {
            compile_schema_ident_terminal(names, &cand, dialect).map(|d| {
                defs.push(d);
                cand
            })
        };
        let num_term_name = push_col_term(
            terminal_defs,
            col_sets.strictly_numeric,
            format!("READ_T{idx}_NUM_COL_IDENT"),
        );
        let non_num_term_name = push_col_term(
            terminal_defs,
            non_num_names.collect(),
            format!("READ_T{idx}_NON_NUM_COL_IDENT"),
        );
        let text_term_name = push_col_term(
            terminal_defs,
            col_sets.strictly_text,
            format!("READ_T{idx}_STR_COL_IDENT"),
        );
        let bool_term_name = push_col_term(
            terminal_defs,
            col_sets.strictly_boolean,
            format!("READ_T{idx}_BOOL_COL_IDENT"),
        );

        for (opt, branches) in [
            (&num_term_name, &mut qual_num_branches),
            (&non_num_term_name, &mut qual_non_num_branches),
            (&text_term_name, &mut qual_text_branches),
            (&bool_term_name, &mut qual_bool_branches),
        ] {
            if let Some(ref term) = opt {
                branches.push(format!("{tbl_term_name} {dot} {term}"));
            }
        }
        let any_terms: Vec<&str> = [&num_term_name, &non_num_term_name, &bool_term_name]
            .into_iter()
            .filter_map(|t| t.as_deref())
            .collect();
        match any_terms.as_slice() {
            [] => qual_any_branches.push(format!("{tbl_term_name} {dot} {unknown}")),
            [single] => qual_any_branches.push(format!("{tbl_term_name} {dot} {single}")),
            many => {
                qual_any_branches.push(format!("{tbl_term_name} {dot} ( {} )", many.join(" | ")))
            }
        }

        rel_specs.push(CompiledReadRelationSpec {
            schema_idx: idx,
            tbl_term_name,
            num_term_name,
            non_num_term_name,
            text_term_name,
            bool_term_name,
            col_keys,
            untyped_any: false,
            has_self_fk,
            unscoped_wildcard_seen,
            allowed_single,
        });
    }

    let qual_rules = QualifiedColumnRules {
        has_qual_num: !qual_num_branches.is_empty(),
        has_qual_non_num: !qual_non_num_branches.is_empty(),
        has_qual_text: !qual_text_branches.is_empty(),
        has_qual_bool: !qual_bool_branches.is_empty(),
        has_qual_any: !qual_any_branches.is_empty(),
    };
    for (rule, branches) in [
        ("qual_num_col", &qual_num_branches),
        ("qual_non_num_col", &qual_non_num_branches),
        ("qual_text_col", &qual_text_branches),
        ("qual_bool_col", &qual_bool_branches),
        ("qual_any_col", &qual_any_branches),
    ] {
        if !branches.is_empty() {
            if lexical_qualifiers {
                let terminal = rule.to_ascii_uppercase();
                let _ = writeln!(out, "{rule}: {terminal}");
                let _ = writeln!(out, "{terminal}: {}", branches.join(" | "));
            } else {
                let _ = writeln!(out, "{rule} : {}", branches.join(" | "));
            }
        }
    }

    (rel_specs, qual_rules)
}
