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
    /// Unprobed physical relation whose column set has not been disclosed yet.
    UnprobedPhysical(TableName),
    /// CTE or derived subquery with explicitly bound output column names (already dialect-normalized).
    DerivedCols(BTreeSet<String>, OutputOrigins, Option<usize>),
    /// Derived subquery, CTE, system catalog (`sqlite_*`), or TVF with opaque output columns.
    OpaqueDerived,
}

impl<'a> BoundRelationCols<'a> {
    pub(super) const fn is_open(&self) -> bool {
        matches!(self, Self::UnprobedPhysical(_) | Self::OpaqueDerived)
    }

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
            Self::DerivedCols(_, origins, _) => origins.clone(),
            Self::UnprobedPhysical(_) | Self::OpaqueDerived => Vec::new(),
        }
    }
    pub(super) fn matches_column(&self, col_ident: &Ident, dialect: SqlDialectKind) -> bool {
        match self {
            Self::Physical(sc) => schema_has_column_ident(sc, col_ident, dialect),
            Self::DerivedCols(cols, ..) => {
                cols.contains(&normalize_column_ident(col_ident, dialect))
            }
            Self::UnprobedPhysical(_) | Self::OpaqueDerived => true,
        }
    }

    pub(super) const fn physical_schema(&self) -> Option<&'a TableSchema> {
        match self {
            Self::Physical(sc) => Some(sc),
            Self::UnprobedPhysical(_) | Self::DerivedCols(..) | Self::OpaqueDerived => None,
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
            Self::DerivedCols(dcols, _, count) => {
                if let Some(c) = cols {
                    c.extend(dcols.iter().cloned());
                }
                *arity = arity.and_then(|n| n.checked_add((*count)?));
            }
            Self::UnprobedPhysical(_) | Self::OpaqueDerived => {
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

pub(super) fn check_identifier_widths(
    idents: &[Ident],
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    if dialect == SqlDialectKind::Postgres && idents.iter().any(|ident| ident.value.len() > 63) {
        return Err(SqlBindError::Schema(format!(
            "PostgreSQL identifier in {ctx} exceeds 63 bytes"
        )));
    }
    Ok(())
}

pub(super) fn ensure_ident_not_unquoted_reserved(
    ident: &Ident,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    check_identifier_widths(std::slice::from_ref(ident), dialect, ctx)?;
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
    using: UsingProjection,
}

#[derive(Clone, Default)]
pub(crate) struct UsingProjection {
    merged: BTreeMap<String, BTreeMap<usize, usize>>,
    using_order: Vec<(std::ops::Range<usize>, Vec<String>)>,
}

impl UsingProjection {


    pub(crate) fn connect(&mut self, name: String, left: usize, right: usize) {
        let left = self.representative(&name, left);
        let right = self.representative(&name, right);
        if left != right {
            self.merged.entry(name).or_default().insert(right, left);
        }
    }

    pub(crate) fn expand<T>(
        &self,
        dialect: SqlDialectKind,
        relations: impl IntoIterator<Item = Vec<(String, T)>>,
        merge: impl Fn(&mut T, T),
    ) -> Vec<(String, T)> {
        if self.merged.is_empty() {
            return relations.into_iter().flatten().collect();
        }
        let mut rows = Vec::<(usize, String, T)>::new();
        let mut positions = BTreeMap::<(usize, String), usize>::new();
        for (index, columns) in relations.into_iter().enumerate() {
            for (name, output) in columns {
                let key = normalize_schema_column_name(&name, dialect);
                let root = self.representative(&key, index);
                if root != index {
                    if let Some(&slot) = positions.get(&(root, key.clone())) {
                        merge(&mut rows[slot].2, output);
                        continue;
                    }
                }
                positions.insert((root, key), rows.len());
                rows.push((index, name, output));
            }
        }
        if dialect != SqlDialectKind::Sqlite {
            for (range, keys) in &self.using_order {
                let start = rows.partition_point(|(index, ..)| *index < range.start);
                let end = rows.partition_point(|(index, ..)| *index < range.end);
                rows[start..end].sort_by_key(|(_, name, _)| {
                    keys.iter()
                        .position(|key| key == name)
                        .unwrap_or(keys.len())
                });
            }
        }
        rows.into_iter()
            .map(|(_, name, output)| (name, output))
            .collect()
    }

    fn representative(&self, name: &str, mut index: usize) -> usize {
        if let Some(edges) = self.merged.get(name) {
            while let Some(parent) = edges.get(&index) {
                index = *parent;
            }
        }
        index
    }

    fn visible(&self, column: &str, index: usize) -> bool {
        self.representative(column, index) == index
    }
}

impl ColumnFrame<'_> {
    pub(super) fn check_new_name(&self, name: &TableName) -> Result<(), SqlBindError> {
        if !name.as_str().is_empty() && self.relations.iter().any(|(bound, _)| bound == name) {
            return Err(SqlBindError::Schema(format!("Duplicate correlation name `{name}` in FROM")));
        }
        Ok(())
    }

    pub(super) fn wildcard_outputs(&self, dialect: SqlDialectKind) -> OutputOrigins {
        self.using.expand(
            dialect,
            self.relations
                .iter()
                .map(|(_, relation)| relation.outputs(dialect)),
            |left, right| left.origins.extend(right.origins),
        )
    }

    pub(super) fn visible(&self, column: &str, index: usize) -> bool {
        self.using.visible(column, index)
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
        let mut first_open: Option<usize> = None;
        for index in range {
            let (alias, relation) = &self.relations[index];
            if qualifier.is_some_and(|qual| alias != qual) {
                continue;
            }
            if qualifier.is_none() && relation.is_open() {
                first_open.get_or_insert(index);
                continue;
            }
            if !relation.matches_column(column, dialect) {
                if qualifier.is_some() {
                    let cols: Vec<_> = match relation {
                        BoundRelationCols::DerivedCols(cols, ..) => {
                            cols.iter().take(3).map(String::as_str).collect()
                        }
                        BoundRelationCols::Physical(schema) => schema
                            .columns
                            .iter()
                            .take(3)
                            .map(|col| col.name.as_str())
                            .collect(),
                        BoundRelationCols::UnprobedPhysical(_)
                        | BoundRelationCols::OpaqueDerived => Vec::new(),
                    };
                    let mut hint = String::new();
                    let qualified = SqlDialectKind::Sqlite.quote_ident(alias.as_str());
                    for column in cols {
                        let prefix = if hint.is_empty() {
                            "; available: "
                        } else {
                            ", "
                        };
                        let quoted = SqlDialectKind::Sqlite.quote_ident(column);
                        if hint.len() + prefix.len() + qualified.len() + 1 + quoted.len() <= 120 {
                            hint.push_str(prefix);
                            hint.push_str(&qualified);
                            hint.push('.');
                            hint.push_str(&quoted);
                        }
                    }
                    return Err(SqlBindError::Schema(format!(
                        "Unknown column `{name}` in {clause} clause for `{alias}`{hint}"
                    )));
                }
                continue;
            }
            let representative = if qualifier.is_none() {
                self.using.representative(&name, index)
            } else {
                index
            };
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
        if result.is_none() {
            if let Some(open_index) = first_open {
                let representative = self.using.representative(&name, open_index);
                result = Some((
                    representative,
                    ColumnOutput {
                        origins: BTreeSet::new(),
                        result_type: ExprResultType::Unknown,
                    },
                ));
            }
        }
        Ok(result)
    }

    pub(super) fn merge_using(
        &mut self,
        columns: &[Ident],
        start: usize,
        right_start: usize,
        binder: &super::query_binder::QueryBinder<'_>,
    ) -> Result<BTreeSet<ColumnOrigin>, SqlBindError> {
        let dialect = binder.dialect;
        let mut origins = BTreeSet::new();
        for column in columns {
            ensure_ident_not_unquoted_reserved(column, dialect, "JOIN USING")?;
            let edges = self.merge_using_key(column, start, right_start, dialect)
                .map_err(|err| binder.column_scope_failure(column, &self.relations[start..], err))?;
            origins.extend(edges);
        }
        self.using.using_order.push((
            start..self.relations.len(),
            columns
                .iter()
                .map(|col| normalize_column_ident(col, dialect))
                .collect(),
        ));
        Ok(origins)
    }

    fn merge_using_key(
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
        self.using
            .connect(normalize_column_ident(column, dialect), left, right);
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
            Self::DerivedCols(_, outputs, _) => {
                let mut matches = outputs.iter().filter(|(col, _)| col == name);
                let found = matches.next();
                if matches.next().is_some() {
                    return Err(SqlBindError::Schema(format!(
                        "Ambiguous output column `{name}` in {clause}"
                    )));
                }
                Ok(found.map_or(unknown, |(_, output)| output.clone()))
            }
            Self::UnprobedPhysical(_) | Self::OpaqueDerived => Ok(unknown),
        }
    }
}

impl super::query_binder::QueryBinder<'_> {
    fn column_scope_failure<'scope, 'schema: 'scope>(
        &self,
        column: &Ident,
        relations_in_scope: impl IntoIterator<Item = &'scope (TableName, BoundRelationCols<'schema>)>,
        error: SqlBindError,
    ) -> SqlBindError {
        let SqlBindError::Schema(reason) = error else { return error };
        // An inner correlation name shadows the same name in every outer frame.
        let mut visible = BTreeSet::new();
        let mut relations = Vec::new();
        for (alias, relation) in relations_in_scope {
            if alias.as_str().is_empty() || !visible.insert(alias) {
                continue;
            }
            let name = self.dialect.quote_ident(alias.as_str());
            relations.push(match relation {
                BoundRelationCols::Physical(schema)
                    if TableName::for_dialect(&schema.table_name, self.dialect) != *alias =>
                {
                    format!("{} AS {name}", self.dialect.quote_ident(&schema.table_name))
                }
                BoundRelationCols::UnprobedPhysical(tbl) if tbl != alias => {
                    format!("{} AS {name}", self.dialect.quote_ident(tbl.as_str()))
                }
                _ => name,
            });
        }
        // The session supplies only its disclosed schemas, including probed tables
        // outside this SELECT. A physical owner does not make its qualifier legal.
        let owners = self.schemas.unwrap_or_default().iter()
            .filter(|schema| schema_has_column_ident(schema, column, self.dialect))
            .map(|schema| self.dialect.quote_ident(&schema.table_name))
            .collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let list = |names: &[String]| if names.is_empty() { "(none)".into() } else { names.join(", ") };
        SqlBindError::Schema(format!(
            "FROM/JOIN scope: {}; probed owners of {}: {}. {reason}",
            list(&relations), self.dialect.quote_ident(&column.value), list(&owners),
        ))
    }

    pub(super) fn resolve_column(
        &self,
        qualifier: Option<&TableName>,
        column: &Ident,
        scope: &[ColumnFrame<'_>],
        clause: &str,
    ) -> Result<ColumnOutput, SqlBindError> {
        let failure = |error| {
            self.column_scope_failure(column, scope.iter().flat_map(|frame| &frame.relations), error)
        };
        for frame in scope {
            match frame.lookup(0..frame.relations.len(), qualifier, column, self.dialect, clause) {
                Ok(Some((_, output))) => return Ok(output),
                Ok(None) => {}
                Err(error) => return Err(failure(error)),
            }
        }
        let reason = match qualifier {
            Some(qual) => format!("Unknown table or alias qualifier `{qual}` for column `{column}` in {clause}"),
            None => format!("Unknown column `{column}` in {clause} clause"),
        };
        Err(failure(SqlBindError::Schema(reason)))
    }
}
