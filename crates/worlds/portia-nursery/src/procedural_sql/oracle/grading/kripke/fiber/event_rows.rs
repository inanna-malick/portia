//! A count, Boolean, or projection of actual scoped events can establish existence.
use super::projections::Projection;
use super::{integer, SqlScalar, TypedRelation};
use std::collections::{BTreeMap, BTreeSet};

/// A count and a comparison of that same count are two different typed claims even
/// when a unique business key makes their returned values coincide in every world.
#[derive(Clone, Copy)]
pub(super) struct CountDecision {
    count: usize,
    decision: usize,
}

impl CountDecision {
    pub(super) fn parse(sql: &str) -> Option<Self> {
        use sqlparser::ast::{
            BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, SelectItem,
            SetExpr, Statement, Value,
        };
        use sqlparser::{dialect::SQLiteDialect, parser::Parser};
        let statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
        let [Statement::Query(q)] = statements.as_slice() else {
            return None;
        };
        let SetExpr::Select(s) = q.body.as_ref() else {
            return None;
        };
        let [a, b] = s.projection.as_slice() else {
            return None;
        };
        fn item_expr(i: &SelectItem) -> Option<&Expr> {
            match i {
                SelectItem::ExprWithAlias { expr, .. } | SelectItem::UnnamedExpr(expr) => {
                    Some(expr)
                }
                _ => None,
            }
        }
        for (count, decision, tally, answer) in [
            (0, 1, item_expr(a)?, item_expr(b)?),
            (1, 0, item_expr(b)?, item_expr(a)?),
        ] {
            let Expr::Function(f) = tally else { continue };
            if !f.name.to_string().eq_ignore_ascii_case("count")
                || f.over.is_some()
                || f.filter.is_some()
                || !matches!(&f.args,FunctionArguments::List(args) if args.duplicate_treatment.is_none() && args.clauses.is_empty() && matches!(args.args.as_slice(), [FunctionArg::Unnamed(FunctionArgExpr::Wildcard)]))
            {
                continue;
            }
            let answer = match answer {
                Expr::Cast { expr, .. } | Expr::Nested(expr) => expr,
                other => other,
            };
            let Expr::BinaryOp { left, op, right } = answer else {
                continue;
            };
            if matches!(
                op,
                BinaryOperator::Eq
                    | BinaryOperator::NotEq
                    | BinaryOperator::Gt
                    | BinaryOperator::GtEq
                    | BinaryOperator::Lt
                    | BinaryOperator::LtEq
            ) && [(left, right), (right, left)].iter().any(|(expr, n)| {
                expr.as_ref() == tally && matches!(n.as_ref(), Expr::Value(Value::Number(_, _)))
            }) {
                return Some(Self { count, decision });
            }
        }
        None
    }
}

#[derive(Default)]
pub(super) struct EventProof {
    empty: bool,
    nonempty: bool,
}

impl EventProof {
    pub(super) fn contrasted(&self) -> bool {
        self.empty && self.nonempty
    }

    pub(super) fn inspect(
        &mut self,
        selected: &TypedRelation,
        events: &TypedRelation,
        fields: Option<&[String]>,
        pair: Option<CountDecision>,
    ) -> BTreeSet<Projection> {
        let count = events.rows.len();
        self.empty |= count == 0;
        self.nonempty |= count > 0;
        if let Some(pair) = pair {
            let matches = matches!(selected.rows.as_slice(), [row] if row.len() == 2
                && integer(&row[pair.count]).and_then(|n| usize::try_from(n).ok()) == Some(count)
                && integer(&row[pair.decision]) == Some(i64::from(count > 0)));
            return if matches {
                BTreeSet::from([Projection::EventCountDecision])
            } else {
                BTreeSet::new()
            };
        }
        let mut paths = BTreeSet::new();
        if let [row] = selected.rows.as_slice() {
            for (i, cell) in row.iter().enumerate() {
                if integer(cell)
                    .is_some_and(|n| n == i64::from(count > 0) || usize::try_from(n) == Ok(count))
                {
                    paths.insert(Projection::Scalar(i));
                }
            }
        }
        if let Some(fields) = fields {
            if !fields.is_empty()
                && selected.rows.is_empty() == events.rows.is_empty()
                && physical_rows(selected, events, fields)
            {
                // A key or binary field is still a row projection when its value happens
                // to equal the event count in this world.
                paths.clear();
                paths.insert(Projection::EventRows);
            }
        }
        paths
    }
}

/// SQLite retains base-column origins through wildcard expansion, nested CTEs and aliases.
/// Expressions and unrelated tables cannot manufacture an attribute of the scoped event.
pub(super) fn fields(
    db: &portia_sql::SqlxMultiDbBackend,
    submitted: &str,
    events: &str,
) -> anyhow::Result<Option<Vec<String>>> {
    let sources = super::read_tables(db, [events]).map_err(anyhow::Error::msg)?;
    let mut origins = Vec::new();
    for table in sources {
        let fields = portia_sql::projected_origins(db, submitted, &table)?;
        if origins.is_empty() {
            origins = fields;
        } else {
            for (known, field) in origins.iter_mut().zip(fields) {
                if known.is_none() {
                    *known = field;
                }
            }
        }
    }
    Ok(origins.into_iter().collect())
}

fn physical_rows(selected: &TypedRelation, events: &TypedRelation, fields: &[String]) -> bool {
    let Some(indices) = fields
        .iter()
        .map(|name| {
            events
                .columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(name))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let mut available: BTreeMap<Vec<&SqlScalar>, usize> = BTreeMap::new();
    for event in &events.rows {
        *available
            .entry(indices.iter().map(|&i| &event[i]).collect())
            .or_default() += 1;
    }
    selected.rows.iter().all(|row| {
        let key = row.iter().collect::<Vec<_>>();
        available.get_mut(&key).is_some_and(|n| {
            if *n == 0 {
                return false;
            }
            *n -= 1;
            true
        })
    })
}
