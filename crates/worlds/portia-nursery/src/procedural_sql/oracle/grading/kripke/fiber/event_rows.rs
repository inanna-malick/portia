//! A count, Boolean, or projection of actual scoped events can establish existence.
use super::projections::Projection;
use super::{integer, SqlScalar, TypedRelation};
use sqlparser::{ast::{Expr, SelectItem, SetExpr, Statement}, dialect::SQLiteDialect, parser::Parser};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct EventProof {
    empty: bool,
    nonempty: bool,
}

impl EventProof {
    pub(super) fn contrasted(&self) -> bool { self.empty && self.nonempty }

    pub(super) fn inspect(
        &mut self, selected: &TypedRelation, events: &TypedRelation, fields: Option<&[String]>,
    ) -> BTreeSet<Projection> {
        let count = events.rows.len();
        self.empty |= count == 0;
        self.nonempty |= count > 0;
        let mut paths = BTreeSet::new();
        if let [row] = selected.rows.as_slice() {
            for (i, cell) in row.iter().enumerate() {
                if integer(cell).is_some_and(|n| n == i64::from(count > 0) || usize::try_from(n) == Ok(count)) {
                    paths.insert(Projection::Scalar(i));
                }
            }
        }
        if let Some(fields) = fields {
            if !fields.is_empty() && selected.rows.is_empty() == events.rows.is_empty()
                && physical_rows(selected, events, fields) {
                // A key or binary field is still a row projection when its value happens
                // to equal the event count in this world.
                paths.clear();
                paths.insert(Projection::EventRows);
            }
        }
        paths
    }
}

/// An alias can rename an actual event attribute. An invented literal cannot supply one.
pub(super) fn fields(sql: &str, published_columns: &[String]) -> Option<Vec<String>> {
    let statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    let [Statement::Query(q)] = statements.as_slice() else { return None };
    let SetExpr::Select(select) = q.body.as_ref() else { return None };
    let mut out = Vec::new();
    let mut star = None;
    for item in &select.projection {
        match item {
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _) => {
                if star.replace(out.len()).is_some() { return Some(published_columns.to_vec()); }
            }
            SelectItem::ExprWithAlias { expr, .. } | SelectItem::UnnamedExpr(expr) => {
                let field = match expr {
                    Expr::Identifier(id) => id,
                    Expr::CompoundIdentifier(ids) => ids.last()?,
                    _ => return None,
                };
                out.push(field.value.clone());
            }
        }
    }
    if let Some(from) = star {
        let width = published_columns.len().checked_sub(out.len())?;
        out.splice(from..from, published_columns.get(from..from + width)?.iter().cloned());
    }
    (out.len() == published_columns.len()).then_some(out)
}

fn physical_rows(selected: &TypedRelation, events: &TypedRelation, fields: &[String]) -> bool {
    let Some(indices) = fields.iter().map(|name| {
        events.columns.iter().position(|c| c.eq_ignore_ascii_case(name))
    }).collect::<Option<Vec<_>>>() else { return false };
    let mut available: BTreeMap<Vec<&SqlScalar>, usize> = BTreeMap::new();
    for event in &events.rows {
        *available.entry(indices.iter().map(|&i| &event[i]).collect()).or_default() += 1;
    }
    selected.rows.iter().all(|row| {
        let key = row.iter().collect::<Vec<_>>();
        available.get_mut(&key).is_some_and(|n| {
            if *n == 0 { return false; }
            *n -= 1;
            true
        })
    })
}
