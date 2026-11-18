//! Relate the visible projection to its source primary rows before an operator answers.
use crate::procedural_sql::{PrimaryEntityRole};
use portia_sql::session::{strip_markdown_code_fence, truncate_wire_cell_value};
use portia_sql::{SqlExecutionBudget, SqlxMultiDbBackend};
use serde_json::Value;
use sqlparser::ast::{Expr, GroupByExpr, SelectItem, SetExpr, Statement, TableFactor};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::parser::Parser;

use super::ProceduralSqlWorld;
use crate::procedural_sql::schema::{key_sql_literals, qi};

/// Per-room evidence, indexed by physical twin identity so repeated reads cannot double count.
#[derive(Debug, Default, Clone)]
pub struct TwinEvidence {
    counted_twins: bool,
    seen: [bool; 2],
    distinguished: [bool; 2],
}

impl TwinEvidence {
    pub fn grounded(&self) -> bool {
        self.counted_twins || self.candidate_rows_seen()
    }

    pub fn candidate_rows_seen(&self) -> bool {
        self.seen == [true, true]
    }

    fn distinguished(&self) -> bool {
        self.distinguished == [true, true]
    }

    /// Attribute only the rows actually supplied to the model. Augment the original projection
    /// with two private provenance columns while retaining its filtering, order and pagination.
    pub fn observe(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
        sql: &str,
        visible_rows: &[Vec<Value>],
    ) {
        if visible_rows.is_empty() || self.distinguished() {
            return;
        }
        let dialect = SQLiteDialect {};
        let Ok(mut statements) = Parser::parse_sql(&dialect, strip_markdown_code_fence(sql)) else {
            return;
        };
        let [Statement::Query(query)] = statements.as_mut_slice() else {
            return;
        };
        if query.with.is_some() {
            return;
        }
        let SetExpr::Select(select) = query.body.as_mut() else {
            return;
        };
        let [source] = select.from.as_slice() else {
            return;
        };
        let relations =
            std::iter::once(&source.relation).chain(source.joins.iter().map(|j| &j.relation));
        let mut primary = relations.filter_map(|table| {
            let TableFactor::Table {
                name,
                alias,
                args: None,
                ..
            } = table
            else {
                return None;
            };
            let [name] = name.0.as_slice() else {
                return None;
            };
            name.value
                .eq_ignore_ascii_case(&world.primary_table)
                .then(|| alias.as_ref().map_or(&name.value, |a| &a.name.value))
        });
        let Some(binding) = primary.next() else {
            return;
        };
        if primary.next().is_some() {
            return;
        }
        let binding = binding.clone();
        let mut columns = Vec::new();
        let mut wildcard = false;
        let mut count_index = None;
        for (idx, item) in select.projection.iter().enumerate() {
            let expr = match item {
                SelectItem::QualifiedWildcard(name, _) => {
                    wildcard |=
                        matches!(name.0.as_slice(), [n] if n.value.eq_ignore_ascii_case(&binding));
                    continue;
                }
                SelectItem::Wildcard(_) => {
                    wildcard = true;
                    continue;
                }
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
            };
            match expr {
                Expr::Identifier(id) => columns.push(&id.value),
                Expr::CompoundIdentifier(ids) => {
                    if let [rel, id] = ids.as_slice() {
                        if !rel.value.eq_ignore_ascii_case(&binding) {
                            continue;
                        }
                        columns.push(&id.value);
                    }
                }
                Expr::Function(f)
                    if f.name.to_string().eq_ignore_ascii_case("count")
                        && f.over.is_none()
                        && f.filter.is_none() =>
                {
                    count_index = Some(idx)
                }
                _ => {}
            }
        }
        let has = |col: &str| wildcard || columns.iter().any(|c| c.eq_ignore_ascii_case(col));
        let has_handle = has(&world.handle_col);
        let strong = has(&world.group_col) || world.pk.names().iter().all(|c| has(c));
        if !strong && !has_handle && count_index.is_none() {
            return;
        }

        // With DISTINCT, adding identity could split two indistinguishable rows into two.
        // A visible group or full key already distinguishes the two candidate rows.
        if select.distinct.is_some() && !strong {
            return;
        }
        if count_index.is_none()
            && !matches!(&select.group_by, GroupByExpr::Expressions(cols, _) if cols.is_empty())
        {
            return;
        }
        if count_index.is_some() && wildcard {
            return;
        }

        for twin in [PrimaryEntityRole::TwinFirst, PrimaryEntityRole::TwinSecond].map(|r| &world.primary_rows[&r]) {
            let predicate = world
                .pk
                .names()
                .into_iter()
                .zip(key_sql_literals(&twin.key))
                .map(|(col, literal)| format!("{}.{} = {literal}", qi(&binding), qi(col)))
                .collect::<Vec<_>>()
                .join(" AND ");
            let marker = if count_index.is_some() {
                format!("COUNT(*) = 2 AND SUM(CASE WHEN {predicate} THEN 1 ELSE 0 END) = 1")
            } else {
                predicate
            };
            let Ok(expr) = Parser::new(&dialect)
                .try_with_sql(&marker)
                .and_then(|mut p| p.parse_expr())
            else {
                return;
            };
            select.projection.push(SelectItem::UnnamedExpr(expr));
        }
        let Ok(annotated) = db.query_readonly(
            &query.to_string(),
            SqlExecutionBudget::default().into(),
            None,
        ) else {
            return;
        };
        // Without a projected handle the query must itself isolate candidate identities.
        // Seeing familiar group labels in an unfiltered crew directory proves no association.
        if !has_handle && count_index.is_none()
            && (annotated.limit_hit.is_some() || annotated.rows.iter().any(|r|
                !matches!(r.as_slice(), [.., a, b] if a.as_i64() == Some(1) || b.as_i64() == Some(1))))
        {
            return;
        }
        for (visible, row) in visible_rows.iter().zip(&annotated.rows) {
            let [original @ .., first, second] = row.as_slice() else {
                continue;
            };
            if original.len() != visible.len()
                || !original
                    .iter()
                    .zip(visible)
                    .all(|(v, seen)| truncate_wire_cell_value(v) == *seen)
            {
                continue;
            }
            let matches = [first.as_i64() == Some(1), second.as_i64() == Some(1)];
            if let Some(idx) = count_index {
                if matches == [true, true] && visible.get(idx).and_then(Value::as_i64) == Some(2) {
                    self.counted_twins = true;
                }
            } else {
                for (i, matched) in matches.into_iter().enumerate() {
                    self.seen[i] |= matched;
                    self.distinguished[i] |= matched && strong;
                }
            }
        }
    }

    pub(super) fn clearance_note(&self) -> Option<String> {
        (!self.distinguished())
            .then(|| "observed duplicate candidates without distinguishing both rows".into())
    }
}
