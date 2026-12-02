//! A result column must keep the same physical meaning on every counterfactual.
use super::{number, SqlScalar, TypedRelation};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Projection {
    Scalar(usize),
    NumericDecision(usize),
    DecisionLabel { column: usize, vocabulary: usize },
    Claim { column: usize, vocabulary: Option<usize>, lower: Option<usize>, upper: Option<usize> },
    Interval(usize, usize),
    LabelledInterval { labels: usize, values: usize },
    EventRows,
    EventCountDecision,
    EventCoverage { answer: usize, coverage: usize },
}

#[derive(Default)]
pub(super) struct Projections {
    paths: Option<BTreeSet<Projection>>,
    decision_polarities: [bool; 2],
}

impl Projections {
    pub(super) fn retain(&mut self, current: BTreeSet<Projection>) -> bool {
        let surviving = self.paths.get_or_insert_with(|| current.clone());
        surviving.retain(|path| current.contains(path));
        !surviving.is_empty()
    }

    /// A labelled decision must use one column and one Boolean vocabulary on
    /// both sides of the physical threshold. An invariant text label proves no decision.
    pub(super) fn retain_decision(&mut self, actual: &TypedRelation, value: &SqlScalar) -> bool {
        let paths = self.decision_paths(actual, value);
        self.retain(paths)
    }

    pub(super) fn decision_paths(&mut self, actual: &TypedRelation, value: &SqlScalar) -> BTreeSet<Projection> {
        let decision = match super::integer(value) {
            Some(0) => false,
            Some(1) => true,
            _ if value == &SqlScalar::Null => {
                let mut paths = numeric_columns(actual, value, Projection::NumericDecision);
                if let (Some(prior), [row]) = (&self.paths, actual.rows.as_slice()) {
                    paths.extend(prior.iter().filter(|path| matches!(path, Projection::DecisionLabel { column, .. }
                        if row.get(*column) == Some(&SqlScalar::Null))).cloned());
                }
                return paths;
            }
            _ => return BTreeSet::new(),
        };
        self.decision_polarities[usize::from(decision)] = true;
        let mut paths = numeric_columns(actual, value, Projection::NumericDecision);
        if let [row] = actual.rows.as_slice() {
            const LABELS: [[&str; 2]; 9] = [
                ["no", "yes"],
                ["false", "true"],
                ["no", "sí"],
                ["non", "oui"],
                ["nein", "ja"],
                ["нет", "да"],
                ["いいえ", "はい"],
                ["否", "是"],
                ["tidak", "ya"],
            ];
            for (column, cell) in row.iter().enumerate() {
                if let SqlScalar::Text(text) = cell {
                    let label = text.trim().to_lowercase();
                    for (vocabulary, pair) in LABELS.iter().enumerate() {
                        if label == pair[usize::from(decision)] {
                            paths.insert(Projection::DecisionLabel { column, vocabulary });
                        }
                    }
                }
            }
        }
        paths
    }

    /// Each contextual column must remain the same endpoint in every world. With just
    /// one unlabelled endpoint, use the endpoint that certifies the universal claim.
    pub(super) fn retain_claim(
        &mut self, actual: &TypedRelation, endpoints: &[Option<Endpoint>], value: &SqlScalar, lo: &SqlScalar, hi: &SqlScalar,
        cmp: super::ThresholdComparison,
    ) -> bool {
        let mut paths = BTreeSet::new();
        let [row] = actual.rows.as_slice() else { return false };
        for decision in self.decision_paths(actual, value) {
            let (column, vocabulary) = match decision {
                Projection::NumericDecision(i) => (i, None),
                Projection::DecisionLabel { column, vocabulary } => (column, Some(vocabulary)),
                _ => continue,
            };
            let context: Vec<_> = (0..row.len()).filter(|i| *i != column).collect();
            let mut record = |lower: Option<usize>, upper: Option<usize>| {
                if lower.zip(upper).is_some_and(|(i, j)| i > j
                    && endpoints.get(i).copied().flatten().is_none() && endpoints.get(j).copied().flatten().is_none()) {
                    return;
                }
                if lower.is_none_or(|i| same_number(&row[i], lo) && endpoints.get(i).copied().flatten() != Some(Endpoint::Upper))
                    && upper.is_none_or(|i| same_number(&row[i], hi) && endpoints.get(i).copied().flatten() != Some(Endpoint::Lower)) {
                    paths.insert(Projection::Claim { column, vocabulary, lower, upper });
                }
            };
            match context.as_slice() {
                [] => record(None, None),
                [i] => {
                    let increasing = matches!(cmp, super::ThresholdComparison::AtLeast | super::ThresholdComparison::GreaterThan);
                    match endpoints.get(*i).copied().flatten().unwrap_or(if increasing { Endpoint::Lower } else { Endpoint::Upper }) {
                        Endpoint::Lower => record(Some(*i), None),
                        Endpoint::Upper => record(None, Some(*i)),
                    }
                }
                [a, b] => { record(Some(*a), Some(*b)); record(Some(*b), Some(*a)); }
                _ => {}
            }
        }
        self.retain(paths)
    }

    pub(super) fn unambiguous(&self) -> bool {
        self.paths.as_ref().is_none_or(|paths| {
            (paths.len() == 1 || paths.len() == 2 && paths.contains(&Projection::NumericDecision(0)) && paths.contains(&Projection::EventCountDecision))
                && paths.iter().all(|path| {
                    !matches!(path, Projection::NumericDecision(_) | Projection::DecisionLabel { .. } | Projection::Claim { .. })
                        || self.decision_polarities == [true; 2]
                })
        })
    }
}

fn same_number(actual: &SqlScalar, wanted: &SqlScalar) -> bool {
    matches!((actual, wanted), (SqlScalar::Null, SqlScalar::Null))
        || number(wanted).is_some_and(|want| number(actual) == Some(want))
}

pub(super) fn scalar(actual: &TypedRelation, wanted: &SqlScalar) -> BTreeSet<Projection> {
    numeric_columns(actual, wanted, Projection::Scalar)
}

pub(super) fn measured_scalar(
    actual: &super::super::transaction::FiberRelation, reference: &super::super::transaction::FiberRelation,
) -> BTreeSet<Projection> {
    let ([row], [expected]) = (actual.wire.rows.as_slice(), reference.wire.rows.as_slice()) else {
        return BTreeSet::new();
    };
    let [wanted] = expected.as_slice() else { return BTreeSet::new() };
    let target = reference.number(0, wanted);
    row.iter().enumerate().filter_map(|(i, value)| {
        let matches = (wanted == &SqlScalar::Null && value == &SqlScalar::Null)
            || target.as_ref().is_some_and(|n| actual.number(i, value).as_ref() == Some(n));
        matches.then_some(Projection::Scalar(i))
    }).collect()
}

fn numeric_columns(actual: &TypedRelation, wanted: &SqlScalar, projection: fn(usize) -> Projection) -> BTreeSet<Projection> {
    let [row] = actual.rows.as_slice() else {
        return BTreeSet::new();
    };
    row.iter()
        .enumerate()
        .filter(|(_, cell)| same_number(cell, wanted))
        .map(|(i, _)| projection(i))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Endpoint {
    Lower,
    Upper,
}

/// SQL identifiers attach endpoint names to a quantity (min_visitors, alcance_max).
/// Japanese and Chinese often attach the endpoint to its noun without a separator.
struct EndpointLexicon {
    lower: &'static [&'static str],
    upper: &'static [&'static str],
    unspaced: bool,
}

const ENDPOINTS: [EndpointLexicon; 8] = [
    EndpointLexicon { lower: &["lo","floor","low","lower","min","minimum"], upper: &["hi","ceiling","high","upper","max","maximum"], unspaced: false },
    EndpointLexicon { lower: &["下限","最小值","最小"], upper: &["上限","最大值","最大"], unspaced: true },
    EndpointLexicon { lower: &["mínimo","mínima","inferior"], upper: &["máximo","máxima","superior"], unspaced: false },
    EndpointLexicon { lower: &["下限","最小値","最小"], upper: &["上限","最大値","最大"], unspaced: true },
    EndpointLexicon { lower: &["минимум","нижняя","нижний"], upper: &["максимум","верхняя","верхний"], unspaced: false },
    EndpointLexicon { lower: &["untergrenze","untere","unterer","minimum"], upper: &["obergrenze","obere","oberer","maximum"], unspaced: false },
    EndpointLexicon { lower: &["inférieure","inférieur","basse","minimum"], upper: &["supérieure","supérieur","haute","maximum"], unspaced: false },
    EndpointLexicon { lower: &["bawah","terendah","minimal","minimum"], upper: &["atas","tertinggi","maksimum","maksimal"], unspaced: false },
];

fn endpoint(label: &str) -> Option<Endpoint> {
    // MAX(x) may certify a lower bound. An unaliased SQL expression cannot name a role.
    if !label.chars().all(|c| c.is_alphanumeric() || c.is_whitespace() || matches!(c, '_' | '-')) {
        return None;
    }
    let folded = label.to_lowercase();
    let mut lower = false;
    let mut upper = false;
    for token in folded.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()) {
        for lexicon in &ENDPOINTS {
            let names = |list: &[&str]| list.iter().any(|name| *name == token ||
                lexicon.unspaced && (token.starts_with(name) || token.ends_with(name)));
            lower |= names(lexicon.lower);
            upper |= names(lexicon.upper);
        }
    }
    match (lower, upper) {
        (true, false) => Some(Endpoint::Lower),
        (false, true) => Some(Endpoint::Upper),
        _ => None,
    }
}

/// PostgreSQL gives bare expressions labels such as `max`. Only names selected by
/// the user or exposed by a source column can identify an interval endpoint.
pub(super) fn column_endpoints(db: &portia_sql::SqlxMultiDbBackend, sql: &str, columns: &[String]) -> Vec<Option<Endpoint>> {
    use sqlparser::ast::{Expr, Ident, SelectItem, SetExpr};
    use sqlx::{Column, Executor};
    let mut roles: Vec<_> = columns.iter().map(|name| endpoint(name)).collect();
    let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() else { return roles };
    if roles.iter().all(Option::is_none) { return roles; }
    let Some(mut query) = super::parsed(sql, db.dialect()) else { return roles };
    let mut body = query.body.as_mut();
    let select = loop {
        match body {
            SetExpr::Select(select) => break select,
            SetExpr::Query(query) => body = query.body.as_mut(),
            SetExpr::SetOperation { left, .. } => body = left.as_mut(),
            _ => return roles,
        }
    };
    let has_wildcard = select.projection.iter().any(|p| matches!(p, SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _)));
    let mut changed = false;
    for (i, item) in select.projection.iter_mut().enumerate() {
        if let SelectItem::UnnamedExpr(expr) = item {
            if matches!(expr, Expr::Identifier(_) | Expr::CompoundIdentifier(_)) { continue; }
            if has_wildcard {
                *item = SelectItem::ExprWithAlias { expr: expr.clone(), alias: Ident::with_quote('"', format!("({expr})")) };
            } else if let Some(role) = roles.get_mut(i) {
                *role = None;
            }
            changed = true;
        }
    }
    if changed && has_wildcard {
        // Let the native planner expand "*" alongside unnamed expressions. Prepare
        // only for field names; execute the original candidate on every physical fiber.
        query.order_by = None;
        if let Ok(shape) = db.block_on(pool.describe(&query.to_string())) {
            if shape.columns().len() == roles.len() {
                roles = shape.columns().iter().map(|column| endpoint(column.name())).collect();
            }
        }
    }
    roles
}

pub(super) fn interval(
    actual: &TypedRelation,
    endpoints: &[Option<Endpoint>],
    lo: &SqlScalar,
    hi: &SqlScalar,
) -> BTreeSet<Projection> {
    let mut paths = BTreeSet::new();
    match actual.rows.as_slice() {
        [row] => {
            for (i, a) in row.iter().enumerate() {
                if !same_number(a, lo) || endpoints.get(i).copied().flatten() == Some(Endpoint::Upper) {
                    continue;
                }
                for (j, b) in row.iter().enumerate() {
                    if i != j
                        && (i < j || endpoints.get(i).copied().flatten().is_some() || endpoints.get(j).copied().flatten().is_some())
                        && same_number(b, hi)
                        && endpoints.get(j).copied().flatten() != Some(Endpoint::Lower)
                    {
                        paths.insert(Projection::Interval(i, j));
                    }
                }
            }
        }
        [a, b] => {
            for (labels, (first, second)) in a.iter().zip(b).enumerate() {
                let (SqlScalar::Text(first), SqlScalar::Text(second)) = (first, second) else {
                    continue;
                };
                let (low, high) = match (endpoint(first), endpoint(second)) {
                    (Some(Endpoint::Lower), Some(Endpoint::Upper)) => (a, b),
                    (Some(Endpoint::Upper), Some(Endpoint::Lower)) => (b, a),
                    _ => continue,
                };
                for values in 0..low.len() {
                    if values != labels
                        && same_number(&low[values], lo)
                        && same_number(&high[values], hi)
                    {
                        paths.insert(Projection::LabelledInterval { labels, values });
                    }
                }
            }
        }
        _ => {}
    }
    paths
}

/// A SQL reference row and the submitted row at the same position carry the same
/// sort rank. Within that peer group the complete bag of projected tuples must agree.
pub(super) struct RelationWorld {
    pub actual: TypedRelation,
    pub expected: TypedRelation,
    pub ranks: Vec<i64>,
}

impl RelationWorld {
    fn matches(&self, required: &[usize], chosen: &[usize]) -> bool {
        if self.actual.rows.len() != self.expected.rows.len() {
            return false;
        }
        let bag = |relation: &TypedRelation, fields: &[usize]| {
            let mut rows: Vec<_> = relation
                .rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let values: Vec<_> = fields
                        .iter()
                        .map(|&j| {
                            let value = &row[j];
                            match value {
                                SqlScalar::UInt(_) | SqlScalar::Real(_) => super::integer(value)
                                    .map_or_else(|| value.clone(), SqlScalar::Int),
                                _ => value.clone(),
                            }
                        })
                        .collect();
                    (self.ranks.get(i).copied().unwrap_or(0), values)
                })
                .collect();
            rows.sort_unstable();
            rows
        };
        bag(&self.actual, chosen) == bag(&self.expected, &required[..chosen.len()])
    }
}

/// SQLite identifies direct physical fields even across renamed CTE outputs. Computed
/// columns have no SQLite origin and must prove their meaning on every counterfactual.
#[derive(Default)]
struct ProjectionColumn {
    origin: Option<(String, String)>,
    key: bool,
}

pub(super) struct OriginCheckedProjection {
    actual: Vec<ProjectionColumn>,
    expected: Vec<ProjectionColumn>,
}

impl OriginCheckedProjection {
    pub(super) fn inspect(
        db: &super::SqlxMultiDbBackend, submitted: &str, reference: &str, world: &RelationWorld,
        minimum_width: usize,
    ) -> Result<Self, super::F> {
        let actual_tables = super::read_tables(db, [submitted]).map_err(super::F::Evaluation)?;
        let expected_tables = super::read_tables(db, [reference]).map_err(super::F::Evaluation)?;
        let mut result = Self::empty(world);
        for table in actual_tables.union(&expected_tables) {
            if actual_tables.contains(table) {
                let schema = (world.actual.columns.len() > minimum_width && expected_tables.contains(table))
                    .then(|| db.discover_table_schema(table)).transpose()?;
                let origins = portia_sql::projected_origins(db, submitted, table).map_err(|e| super::F::Evaluation(e.to_string()))?;
                for (column, origin) in result.actual.iter_mut().zip(origins) {
                    if let Some(origin) = origin {
                        column.key = schema.as_ref().is_some_and(|schema| schema.columns.iter()
                            .any(|c| c.name.eq_ignore_ascii_case(&origin) && c.is_primary_key()));
                        column.origin = Some((table.clone(), origin));
                    }
                }
            }
            if expected_tables.contains(table) {
                let origins = portia_sql::projected_origins(db, reference, table).map_err(|e| super::F::Evaluation(e.to_string()))?;
                for (column, origin) in result.expected.iter_mut().zip(origins) {
                    if let Some(origin) = origin { column.origin = Some((table.clone(), origin)); }
                }
            }
        }
        Ok(result)
    }

    pub(super) fn empty(world: &RelationWorld) -> Self {
        let columns = |n: usize| (0..n).map(|_| ProjectionColumn::default()).collect();
        Self { actual: columns(world.actual.columns.len()), expected: columns(world.expected.columns.len()) }
    }

    pub(super) fn only_extra_keys(&self, mapping: &[usize]) -> bool {
        self.actual.iter().enumerate().all(|(i, col)| mapping.contains(&i) || col.key)
    }

    /// One injection must respect physical origins, displayed labels, and the full
    /// tuple bag in every world. Unnamed aliases retain their relative order.
    pub(super) fn mapping(&self, worlds: &[RelationWorld], required: &[usize]) -> Option<Vec<usize>> {
        let world = worlds.first()?;
        if required.len() > self.actual.len() || required.iter().any(|&i| i >= self.expected.len()) {
            return None;
        }
        let named: Vec<_> = required.iter().map(|&j| {
            let label = &world.expected.columns[j];
            let mut matching = world.actual.columns.iter().enumerate()
                .filter(|(_, name)| name.eq_ignore_ascii_case(label));
            let (i, _) = matching.next()?;
            (matching.next().is_none() && required.iter().filter(|&&k|
                world.expected.columns[k].eq_ignore_ascii_case(label)).count() == 1).then_some(i)
        }).collect();
        let mut chosen = Vec::new();
        self.search(worlds, required, &named, 0, &mut chosen).then_some(chosen)
    }

    fn search(&self, worlds: &[RelationWorld], required: &[usize], named: &[Option<usize>],
        first_alias: usize, chosen: &mut Vec<usize>) -> bool {
        let Some(&next) = required.get(chosen.len()) else { return true };
        // Keep equivalently valued key columns available as context when possible.
        for key in [false, true] {
            for (i, actual) in self.actual.iter().enumerate() {
                if actual.key != key || chosen.contains(&i)
                    || matches!((&actual.origin, &self.expected[next].origin), (Some(a), Some(b)) if a != b) {
                    continue;
                }
                let next_alias = match named[chosen.len()] {
                    Some(k) if k == i => first_alias,
                    None if i >= first_alias && !named.contains(&Some(i)) => i + 1,
                    _ => continue,
                };
                chosen.push(i);
                if worlds.iter().all(|w| w.matches(required, chosen))
                    && self.search(worlds, required, named, next_alias, chosen) {
                    return true;
                }
                chosen.pop();
            }
        }
        false
    }
}
