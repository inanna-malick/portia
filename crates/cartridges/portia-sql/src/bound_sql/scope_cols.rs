//! Algebraic relation column scope (`BoundRelationCols`) and dialect-aware identifier/column
//! case & reserved-keyword validators (`bound_sql::scope_cols`).

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::TableSchema;
use sqlparser::ast::{Ident, ObjectName};

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword};
use crate::TableName;

use super::{ExprResultType, SqlBindError};

pub(super) type ColumnOrigin = (TableName, Option<String>);
/// Ordered output names and their physical origins (multiple arms for a compound query).
pub(super) type OutputOrigins = Vec<(String, ColumnOutput)>;

#[derive(Debug, Clone)]
pub(super) struct ColumnOutput {
    pub(super) origins: BTreeSet<ColumnOrigin>,
    pub(super) result_type: ExprResultType,
}

/// Algebraic column provenance of an in-scope relation (`FROM` table, CTE, or derived subquery).
#[derive(Debug, Clone)]
pub(super) enum BoundRelationCols<'a> {
    /// Physical catalog table whose [`TableSchema`] columns are completely known.
    Physical(&'a TableSchema),
    /// CTE or derived subquery with explicitly bound output column names (already dialect-normalized).
    DerivedCols(BTreeSet<String>, OutputOrigins),
    /// Derived subquery, CTE, system catalog (`sqlite_*`), or TVF with opaque output columns.
    OpaqueDerived,
}

impl<'a> BoundRelationCols<'a> {
    pub(super) fn output_origins(
        &self,
        dialect: SqlDialectKind,
    ) -> impl Iterator<Item = (String, BTreeSet<ColumnOrigin>)> {
        self.outputs(dialect)
            .into_iter()
            .map(|(name, output)| (name, output.origins))
    }

    pub(super) fn outputs(&self, dialect: SqlDialectKind) -> OutputOrigins {
        match self {
            Self::Physical(sc) => sc
                .columns
                .iter()
                .map(|c| {
                    let name = normalize_schema_column_name(&c.name, dialect);
                    (
                        name.clone(),
                        ColumnOutput {
                            origins: BTreeSet::from([(
                                TableName::for_dialect(&sc.table_name, dialect),
                                Some(name),
                            )]),
                            result_type: ExprResultType::Known(c.col_type),
                        },
                    )
                })
                .collect(),
            Self::DerivedCols(_, origins) => origins.clone(),
            Self::OpaqueDerived => Vec::new(),
        }
    }
    pub(super) fn matches_column(&self, col_ident: &Ident, dialect: SqlDialectKind) -> bool {
        match self {
            Self::Physical(sc) => schema_has_column_ident(sc, col_ident, dialect),
            Self::DerivedCols(cols, _) => {
                cols.contains(&normalize_column_ident(col_ident, dialect))
            }
            Self::OpaqueDerived => true,
        }
    }

    pub(super) const fn physical_schema(&self) -> Option<&'a TableSchema> {
        match self {
            Self::Physical(sc) => Some(sc),
            Self::DerivedCols(..) | Self::OpaqueDerived => None,
        }
    }

    pub(super) fn append_known_cols_and_arity(
        &self,
        dialect: SqlDialectKind,
        cols: &mut Option<BTreeSet<String>>,
        arity: &mut Option<usize>,
    ) {
        match self {
            Self::Physical(sc) => {
                if let Some(c) = cols {
                    c.extend(
                        sc.columns
                            .iter()
                            .map(|col| normalize_schema_column_name(&col.name, dialect)),
                    );
                }
                *arity = arity.and_then(|n| n.checked_add(sc.columns.len()));
            }
            Self::DerivedCols(dcols, _) => {
                if let Some(c) = cols {
                    c.extend(dcols.iter().cloned());
                }
                *arity = None;
            }
            Self::OpaqueDerived => {
                *cols = None;
                *arity = None;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ScopeEnv<'a, 'b> {
    pub(super) ctes: &'b BTreeMap<TableName, usize>,
    pub(super) outer_scope: &'b [ColumnFrame<'a>],
}

pub(super) type ColScopeCheck<'a, 'b> = (&'b [ColumnFrame<'a>], Option<&'b BTreeSet<String>>);

/// Normalize a column [`Ident`] according to `dialect` case semantics:
/// - `Postgres`: unquoted column identifiers fold to ASCII lowercase; quoted identifiers preserve exact case.
/// - `Sqlite | MySql`: column names are case-insensitive, so normalize to ASCII lowercase.
pub(super) fn normalize_column_ident(ident: &Ident, dialect: SqlDialectKind) -> String {
    match dialect {
        SqlDialectKind::Postgres if ident.quote_style.is_some() => ident.value.clone(),
        SqlDialectKind::Postgres | SqlDialectKind::Sqlite | SqlDialectKind::MySql => {
            ident.value.to_ascii_lowercase()
        }
    }
}

/// Normalize a catalog schema column name for comparison under `dialect`.
pub(super) fn normalize_schema_column_name(col_name: &str, dialect: SqlDialectKind) -> String {
    match dialect {
        SqlDialectKind::Postgres => col_name.to_string(),
        SqlDialectKind::Sqlite | SqlDialectKind::MySql => col_name.to_ascii_lowercase(),
    }
}

pub(super) fn schema_has_column_ident(
    sc: &TableSchema,
    col_ident: &Ident,
    dialect: SqlDialectKind,
) -> bool {
    let target = normalize_column_ident(col_ident, dialect);
    match dialect {
        SqlDialectKind::Postgres => sc.columns.iter().any(|c| c.name == target),
        SqlDialectKind::Sqlite | SqlDialectKind::MySql => sc
            .columns
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(&target)),
    }
}

pub(super) fn is_reserved_unquoted_for_dialect(value: &str, dialect: SqlDialectKind) -> bool {
    match dialect {
        SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(value),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => is_portable_sql_reserved_keyword(value),
    }
}

pub(super) fn ensure_ident_not_unquoted_reserved(
    ident: &Ident,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    if ident.quote_style.is_none() && is_reserved_unquoted_for_dialect(&ident.value, dialect) {
        return Err(SqlBindError::Schema(format!(
            "Reserved SQL keyword `{}` must be quoted in {ctx}",
            ident.value
        )));
    }
    Ok(())
}

pub(super) fn ensure_object_name_not_unquoted_reserved(
    name: &ObjectName,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    for ident in &name.0 {
        ensure_ident_not_unquoted_reserved(ident, dialect, ctx)?;
    }
    Ok(())
}

pub(super) fn ast_object_name_leaf_ident(name: &ObjectName) -> Option<&Ident> {
    name.0.last()
}

pub(super) fn find_table_schema<'a>(
    schemas: &'a [TableSchema],
    target: &TableName,
    dialect: SqlDialectKind,
) -> Option<&'a TableSchema> {
    schemas
        .iter()
        .find(|sc| &TableName::for_dialect(sc.table_name.trim(), dialect) == target)
}

pub(super) fn is_ignored_sqlite_system_table(name: &str, dialect: SqlDialectKind) -> bool {
    dialect == SqlDialectKind::Sqlite && name.to_ascii_lowercase().starts_with("sqlite_")
}

#[derive(Clone, Default)]
pub(super) struct ColumnFrame<'a> {
    pub(super) relations: Vec<(TableName, BoundRelationCols<'a>)>,
    merged: BTreeMap<String, BTreeMap<usize, usize>>,
}

impl ColumnFrame<'_> {
    pub(super) fn visible(&self, column: &str, index: usize) -> bool {
        !self
            .merged
            .get(column)
            .is_some_and(|edges| edges.contains_key(&index))
    }

    fn lookup(
        &self,
        range: std::ops::Range<usize>,
        qualifier: Option<&TableName>,
        column: &Ident,
        dialect: SqlDialectKind,
        clause: &str,
    ) -> Result<Option<(usize, ColumnOutput)>, SqlBindError> {
        let name = normalize_column_ident(column, dialect);
        let mut result: Option<(usize, ColumnOutput)> = None;
        for index in range {
            let (alias, relation) = &self.relations[index];
            if qualifier.is_some_and(|qual| alias != qual) {
                continue;
            }
            if !relation.matches_column(column, dialect) {
                if qualifier.is_some() {
                    return Err(SqlBindError::Schema(format!(
                        "Hallucinated column `{name}` in {clause} clause for `{alias}`"
                    )));
                }
                continue;
            }
            let mut representative = index;
            if qualifier.is_none() {
                if let Some(edges) = self.merged.get(&name) {
                    while let Some(&left) = edges.get(&representative) {
                        representative = left;
                    }
                }
            }
            let mut output = relation.column_output(&name, dialect, clause)?;
            if let Some((first, previous)) = &mut result {
                if *first != representative {
                    return Err(SqlBindError::Schema(format!(
                        "Ambiguous column `{name}` in {clause}"
                    )));
                }
                previous.origins.append(&mut output.origins);
            } else {
                result = Some((representative, output));
            }
        }
        Ok(result)
    }

    pub(super) fn merge_using(
        &mut self,
        column: &Ident,
        start: usize,
        right_start: usize,
        dialect: SqlDialectKind,
    ) -> Result<BTreeSet<ColumnOrigin>, SqlBindError> {
        let side = |range| {
            self.lookup(range, None, column, dialect, "JOIN USING")?
                .ok_or_else(|| {
                    SqlBindError::Schema(format!(
                        "Missing column `{column}` on one side of JOIN USING"
                    ))
                })
        };
        let (left, mut output) = side(start..right_start)?;
        let (right, other) = side(right_start..self.relations.len())?;
        if left != right {
            self.merged
                .entry(normalize_column_ident(column, dialect))
                .or_default()
                .insert(right, left);
        }
        output.origins.extend(other.origins);
        Ok(output.origins)
    }
}

impl BoundRelationCols<'_> {
    fn column_output(
        &self,
        name: &str,
        dialect: SqlDialectKind,
        clause: &str,
    ) -> Result<ColumnOutput, SqlBindError> {
        let unknown = ColumnOutput {
            origins: BTreeSet::new(),
            result_type: ExprResultType::Unknown,
        };
        match self {
            Self::Physical(schema) => Ok(schema
                .columns
                .iter()
                .find(|col| normalize_schema_column_name(&col.name, dialect) == name)
                .map_or(unknown, |col| ColumnOutput {
                    origins: BTreeSet::from([(
                        TableName::for_dialect(&schema.table_name, dialect),
                        Some(name.into()),
                    )]),
                    result_type: ExprResultType::Known(col.col_type),
                })),
            Self::DerivedCols(_, outputs) => {
                let mut matches = outputs.iter().filter(|(col, _)| col == name);
                let found = matches.next();
                if matches.next().is_some() {
                    return Err(SqlBindError::Schema(format!(
                        "Ambiguous output column `{name}` in {clause}"
                    )));
                }
                Ok(found.map_or(unknown, |(_, output)| output.clone()))
            }
            Self::OpaqueDerived => Ok(unknown),
        }
    }
}

pub(super) fn resolve_column(
    qualifier: Option<&TableName>,
    column: &Ident,
    dialect: SqlDialectKind,
    scope: &[ColumnFrame<'_>],
    clause: &str,
) -> Result<ColumnOutput, SqlBindError> {
    for frame in scope {
        if let Some((_, output)) =
            frame.lookup(0..frame.relations.len(), qualifier, column, dialect, clause)?
        {
            return Ok(output);
        }
    }
    Err(SqlBindError::Schema(match qualifier {
        Some(qual) => {
            format!("Unknown table or alias qualifier `{qual}` for column `{column}` in {clause}")
        }
        None => format!("Hallucinated column `{column}` in {clause} clause"),
    }))
}
