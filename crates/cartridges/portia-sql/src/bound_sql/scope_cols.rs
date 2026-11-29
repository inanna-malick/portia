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

    pub(super) const fn is_opaque(&self) -> bool {
        matches!(self, Self::OpaqueDerived)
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
    pub(super) outer_scope: &'b [(TableName, BoundRelationCols<'a>)],
}

pub(super) type ColScopeCheck<'a, 'b> = (
    &'b [(TableName, BoundRelationCols<'a>)],
    Option<&'b BTreeSet<String>>,
);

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

/// Record a physical reference only when its scope identifies a single source.
pub(super) fn resolved_column(
    qualifier: Option<&TableName>,
    column: &Ident,
    dialect: SqlDialectKind,
    scope: &[(TableName, BoundRelationCols<'_>)],
) -> BTreeSet<ColumnOrigin> {
    let mut candidates = scope.iter().filter(|(name, rel)| {
        qualifier.is_none_or(|q| name == q) && rel.matches_column(column, dialect)
    });
    let Some((_, rel)) = candidates.next() else {
        return BTreeSet::new();
    };
    if candidates.next().is_some() {
        return BTreeSet::new();
    }
    let name = normalize_column_ident(column, dialect);
    if let Some(schema) = rel.physical_schema() {
        return BTreeSet::from([(
            TableName::for_dialect(&schema.table_name, dialect),
            Some(name),
        )]);
    }
    rel.output_origins(dialect)
        .filter(|(n, _)| *n == name)
        .flat_map(|(_, origins)| origins)
        .collect()
}

pub(super) fn scoped_column_type(
    idents: &[Ident],
    dialect: SqlDialectKind,
    scope: &[(TableName, BoundRelationCols<'_>)],
) -> ExprResultType {
    let Some((column, prefix)) = idents.split_last() else {
        return ExprResultType::Unknown;
    };
    let qualifier = prefix
        .last()
        .map(|ident| TableName::from_ast_ident(ident, dialect));
    let name = normalize_column_ident(column, dialect);
    let Some((_, relation)) = scope.iter().find(|(alias, rel)| {
        qualifier
            .as_ref()
            .map_or_else(|| rel.matches_column(column, dialect), |qual| qual == alias)
    }) else {
        return ExprResultType::Unknown;
    };
    match relation {
        BoundRelationCols::Physical(schema) => schema
            .columns
            .iter()
            .find(|col| normalize_schema_column_name(&col.name, dialect) == name)
            .map_or(ExprResultType::Unknown, |col| {
                ExprResultType::Known(col.col_type)
            }),
        BoundRelationCols::DerivedCols(_, outputs) => outputs
            .iter()
            .find(|(col, _)| col == &name)
            .map_or(ExprResultType::Unknown, |(_, output)| output.result_type),
        BoundRelationCols::OpaqueDerived => ExprResultType::Unknown,
    }
}

pub(super) fn validate_column_ref_in_scope(
    qual: Option<&TableName>,
    col_ident: &Ident,
    dialect: SqlDialectKind,
    in_scope: &[(TableName, BoundRelationCols<'_>)],
    clause_label: &str,
) -> Result<(), SqlBindError> {
    let col_name = &col_ident.value;
    if in_scope.is_empty() {
        return Err(SqlBindError::Schema(format!(
            "Hallucinated or out-of-scope column `{col_name}` in {clause_label} clause without an in-scope FROM table"
        )));
    }
    if let Some(q) = qual {
        let Some((_, rel_cols)) = in_scope.iter().find(|(scope_key, _)| scope_key == q) else {
            return Err(SqlBindError::Schema(format!(
                "Unknown table or alias qualifier `{q}` for column `{col_name}` in {clause_label} clause"
            )));
        };
        if !rel_cols.matches_column(col_ident, dialect) {
            return match rel_cols {
                BoundRelationCols::Physical(sc) => {
                    let valid_cols: BTreeSet<String> = sc
                        .columns
                        .iter()
                        .map(|c| normalize_schema_column_name(&c.name, dialect))
                        .collect();
                    Err(SqlBindError::Schema(format!(
                        "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
                        sc.table_name, valid_cols
                    )))
                }
                BoundRelationCols::DerivedCols(cols, _) => Err(SqlBindError::Schema(format!(
                    "Hallucinated column `{col_name}` in {clause_label} clause for relation `{q}` (valid: {:?})",
                    cols
                ))),
                BoundRelationCols::OpaqueDerived => Ok(()),
            };
        }
        return Ok(());
    }

    if in_scope
        .iter()
        .any(|(_, rel_cols)| rel_cols.is_opaque() || rel_cols.matches_column(col_ident, dialect))
    {
        return Ok(());
    }

    if let Some((_, BoundRelationCols::Physical(primary_sc))) = in_scope
        .iter()
        .find(|(_, rel)| rel.physical_schema().is_some())
    {
        let valid_cols: BTreeSet<String> = primary_sc
            .columns
            .iter()
            .map(|c| normalize_schema_column_name(&c.name, dialect))
            .collect();
        return Err(SqlBindError::Schema(format!(
            "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
            primary_sc.table_name, valid_cols
        )));
    }
    Err(SqlBindError::Schema(format!(
        "Hallucinated column `{col_name}` in {clause_label} clause"
    )))
}
