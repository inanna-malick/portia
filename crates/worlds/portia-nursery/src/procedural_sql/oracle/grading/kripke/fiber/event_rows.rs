//! A count, Boolean, or projection of actual scoped events can establish existence.
use super::projections::Projection;
use super::{integer, SqlScalar, TypedRelation};
use std::collections::{BTreeMap, BTreeSet};

/// Multiple computed fields on an existence answer must have distinct, verified
/// roles. Direct physical result columns may supply context alongside a scalar.
#[derive(Clone, Copy, Default)]
pub(super) enum EventColumns {
    #[default]
    Ordinary,
    CountDecision {
        count: usize,
        decision: usize,
    },
    WithPossibleCoverage {
        first: usize,
        second: usize,
    },
    Unproven,
}

impl EventColumns {
    pub(super) fn inspect(
        db: &portia_sql::SqlxMultiDbBackend,
        sql: &str,
        width: usize,
        ledger: &super::SessionEpistemicLedger<'_>,
        witnesses: &[super::BoundWitness],
    ) -> anyhow::Result<Self> {
        if width < 2 {
            return Ok(Self::Ordinary);
        }
        let tables = super::read_tables(db, [sql]).map_err(anyhow::Error::msg)?;
        let guards = witnesses
            .iter()
            .filter_map(|w| match w {
                super::BoundWitness::EventRows {
                    negative_coverage: Some((sql, _, _)),
                    ..
                } => super::covered_slice::parsed(sql),
                _ => None,
            })
            .collect::<Vec<_>>();
        let frontiers = guards
            .iter()
            .filter_map(|q| super::covered_slice::frontier_field(q))
            .collect::<Vec<_>>();
        let mut physical = vec![false; width];
        for table in tables {
            for (slot, origin) in physical
                .iter_mut()
                .zip(portia_sql::projected_origins(db, sql, &table)?)
            {
                // A certified frontier is itself a claimed value. Its physical column
                // identifies its role; only a scoped counterfactual verifies its value.
                *slot |= origin.is_some_and(|column| {
                    !frontiers.iter().any(|(source, field)| {
                        source.eq_ignore_ascii_case(&table) && field.eq_ignore_ascii_case(&column)
                    })
                });
            }
        }
        if physical.iter().filter(|direct| !**direct).count() > 1 {
            super::event_context::certify_literals(db, sql, ledger, &mut physical)?;
        }
        let mut computed = (0..width).filter(|&i| !physical[i]);
        let (Some(first), Some(second)) = (computed.next(), computed.next()) else {
            return Ok(Self::Ordinary);
        };
        if computed.next().is_some() {
            return Ok(Self::Unproven);
        }
        Ok(probe_pair(db, sql, first, second)
            .unwrap_or(Self::WithPossibleCoverage { first, second }))
    }
}

/// A unique business key may keep real cardinalities in {0,1}. Vary COUNT(*)
/// as an aggregate operand, preserving empty-input row semantics. SQLite carries
/// the probe through aliases, outer SELECTs, CTEs and CASE expressions. This
/// establishes only the output roles; every real row still needs the event proof.
fn probe_pair(
    db: &portia_sql::SqlxMultiDbBackend,
    sql: &str,
    first: usize,
    second: usize,
) -> Option<EventColumns> {
    use sqlparser::ast::{
        visit_expressions_mut, BinaryOperator, Expr, FunctionArg, FunctionArgExpr,
        FunctionArguments, Statement, Value,
    };
    use sqlparser::{dialect::SQLiteDialect, parser::Parser};
    use std::ops::ControlFlow;

    let statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    let mut profiles = [[0_i64; 3]; 2];
    for n in 0..3 {
        let mut probe = query.clone();
        let mut found = false;
        let _ = visit_expressions_mut(&mut probe, |expr| {
            let Expr::Function(function) = expr else {
                return ControlFlow::<()>::Continue(());
            };
            if function.name.to_string().eq_ignore_ascii_case("count")
                && function.over.is_none()
                && function.filter.is_none()
                && matches!(&function.args, FunctionArguments::List(args)
                    if args.duplicate_treatment.is_none() && args.clauses.is_empty()
                    && matches!(args.args.as_slice(), [FunctionArg::Unnamed(
                        FunctionArgExpr::Wildcard | FunctionArgExpr::Expr(Expr::Identifier(_)
                            | Expr::CompoundIdentifier(_) | Expr::Value(Value::Number(_, _)
                            | Value::SingleQuotedString(_) | Value::Boolean(_))))]))
            {
                found = true;
                let literal = |k: usize| Expr::Value(Value::Number(k.to_string(), false));
                // Retain the aggregate, even on the empty relation.
                *expr = Expr::Nested(Box::new(Expr::BinaryOp {
                    left: Box::new(Expr::BinaryOp {
                        left: Box::new(expr.clone()),
                        op: BinaryOperator::Multiply,
                        right: Box::new(literal(0)),
                    }),
                    op: BinaryOperator::Plus,
                    right: Box::new(literal(n)),
                }));
            }
            ControlFlow::Continue(())
        });
        if !found {
            return None;
        }
        let budget = portia_sql::SqlQueryBudget {
            max_materialized_rows: 2,
            ..Default::default()
        };
        let observed = db.query_readonly(&probe.to_string(), budget, None).ok()?;
        if observed.limit_hit.is_some() {
            return None;
        }
        let [row] = observed.rows.as_slice() else {
            return None;
        };
        for (profile, index) in profiles.iter_mut().zip([first, second]) {
            profile[n] = integer(&SqlScalar::try_from(row.get(index)?.clone()).ok()?)?;
        }
    }
    match profiles {
        [[0, 1, 2], [0, 1, 1]] => Some(EventColumns::CountDecision {
            count: first,
            decision: second,
        }),
        [[0, 1, 1], [0, 1, 2]] => Some(EventColumns::CountDecision {
            count: second,
            decision: first,
        }),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct EventProof {
    empty: bool,
    nonempty: bool,
    first_guard: Option<SqlScalar>,
    changed_guard: bool,
    non_boolean_guard: bool,
}

impl EventProof {
    pub(super) fn contrasted(&self, columns: EventColumns) -> bool {
        self.empty
            && self.nonempty
            && (!matches!(columns, EventColumns::WithPossibleCoverage { .. })
                || self.changed_guard && self.non_boolean_guard)
    }

    pub(super) fn inspect(
        &mut self,
        selected: &TypedRelation,
        events: &TypedRelation,
        fields: Option<&[String]>,
        columns: EventColumns,
        guard: Option<&SqlScalar>,
    ) -> BTreeSet<Projection> {
        let count = events.rows.len();
        self.empty |= count == 0;
        self.nonempty |= count > 0;
        if let EventColumns::WithPossibleCoverage { first, second } = columns {
            let (Some(guard), [row]) = (guard, selected.rows.as_slice()) else {
                return BTreeSet::new();
            };
            self.non_boolean_guard |= integer(guard).is_some_and(|v| !matches!(v, 0 | 1));
            self.changed_guard |= !self
                .first_guard
                .get_or_insert_with(|| guard.clone())
                .key_eq(guard);
            return [(first, second), (second, first)]
                .into_iter()
                .filter_map(|(answer, coverage)| {
                    let n = integer(row.get(answer)?)?;
                    (row.get(coverage)?.key_eq(guard)
                        && (n == i64::from(count > 0) || usize::try_from(n) == Ok(count)))
                    .then_some(Projection::EventCoverage { answer, coverage })
                })
                .collect();
        }
        if matches!(columns, EventColumns::Unproven) {
            return BTreeSet::new();
        }
        if let EventColumns::CountDecision {
            count: tally,
            decision,
        } = columns
        {
            let matches = matches!(selected.rows.as_slice(), [row]
                if row.get(tally).and_then(integer).and_then(|n| usize::try_from(n).ok()) == Some(count)
                && row.get(decision).and_then(integer) == Some(i64::from(count > 0)));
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
