//! A result column must keep the same physical meaning on every counterfactual.
use super::{number, SqlScalar, TypedRelation};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Projection {
    Scalar(usize),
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
                let mut paths = scalar(actual, value);
                if let (Some(prior), [row]) = (&self.paths, actual.rows.as_slice()) {
                    paths.extend(prior.iter().filter(|path| matches!(path, Projection::DecisionLabel { column, .. }
                        if row.get(*column) == Some(&SqlScalar::Null))).cloned());
                }
                return paths;
            }
            _ => return BTreeSet::new(),
        };
        self.decision_polarities[usize::from(decision)] = true;
        let mut paths = scalar(actual, value);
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
        &mut self, actual: &TypedRelation, value: &SqlScalar, lo: &SqlScalar, hi: &SqlScalar,
        cmp: super::ThresholdComparison,
    ) -> bool {
        let mut paths = BTreeSet::new();
        let [row] = actual.rows.as_slice() else { return false };
        for decision in self.decision_paths(actual, value) {
            let (column, vocabulary) = match decision {
                Projection::Scalar(i) => (i, None),
                Projection::DecisionLabel { column, vocabulary } => (column, Some(vocabulary)),
                _ => continue,
            };
            let context: Vec<_> = (0..row.len()).filter(|i| *i != column).collect();
            let mut record = |lower: Option<usize>, upper: Option<usize>| {
                if lower.is_none_or(|i| same_number(&row[i], lo) && endpoint(&actual.columns[i]) != Some(Endpoint::Upper))
                    && upper.is_none_or(|i| same_number(&row[i], hi) && endpoint(&actual.columns[i]) != Some(Endpoint::Lower)) {
                    paths.insert(Projection::Claim { column, vocabulary, lower, upper });
                }
            };
            match context.as_slice() {
                [] => record(None, None),
                [i] => {
                    let increasing = matches!(cmp, super::ThresholdComparison::AtLeast | super::ThresholdComparison::GreaterThan);
                    match endpoint(&actual.columns[*i]).unwrap_or(if increasing { Endpoint::Lower } else { Endpoint::Upper }) {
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
            (paths.len() == 1 || paths.len() == 2 && paths.contains(&Projection::Scalar(0)) && paths.contains(&Projection::EventCountDecision))
                && paths.iter().all(|path| {
                    !matches!(path, Projection::DecisionLabel { .. } | Projection::Claim { vocabulary: Some(_), .. })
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
    let [row] = actual.rows.as_slice() else {
        return BTreeSet::new();
    };
    row.iter()
        .enumerate()
        .filter(|(_, cell)| same_number(cell, wanted))
        .map(|(i, _)| Projection::Scalar(i))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Lower,
    Upper,
}

// Labels are part of a two-row interval encoding. A pair of unlabelled scalar rows
// has no declared lower/upper role if the query reorders them on a mutant.
fn endpoint(label: &str) -> Option<Endpoint> {
    match label.trim().to_ascii_lowercase().as_str() {
        "lo" | "floor" | "low" | "lower" | "min" | "minimum" | "lower_bound" | "lower bound" => {
            Some(Endpoint::Lower)
        }
        "hi" | "ceiling" | "high" | "upper" | "max" | "maximum" | "upper_bound" | "upper bound" => {
            Some(Endpoint::Upper)
        }
        _ => None,
    }
}

pub(super) fn interval(
    actual: &TypedRelation,
    lo: &SqlScalar,
    hi: &SqlScalar,
) -> BTreeSet<Projection> {
    let mut paths = BTreeSet::new();
    match actual.rows.as_slice() {
        [row] => {
            for (i, a) in row.iter().enumerate() {
                if !same_number(a, lo) || endpoint(&actual.columns[i]) == Some(Endpoint::Upper) {
                    continue;
                }
                for (j, b) in row.iter().enumerate() {
                    if i != j
                        && same_number(b, hi)
                        && endpoint(&actual.columns[j]) != Some(Endpoint::Lower)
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

/// Search only mappings whose partial tuples survive every world. This avoids
/// choosing an arbitrary column when the base alone has coincident values.
pub(super) fn relation_mapping(
    worlds: &[RelationWorld],
    required: &[usize],
    keys: &[bool],
) -> Option<Vec<usize>> {
    fn search(
        worlds: &[RelationWorld],
        required: &[usize],
        keys: &[bool],
        chosen: &mut Vec<usize>,
    ) -> bool {
        let world = &worlds[0];
        let Some(&next) = required.get(chosen.len()) else {
            return true;
        };
        let expected = &world.expected.columns[next];
        let recognized = world
            .actual
            .columns
            .iter()
            .any(|a| a.eq_ignore_ascii_case(expected));
        // Prefer retaining context keys as extras when two projections are otherwise equivalent.
        for key in [false, true] {
            for (i, name) in world.actual.columns.iter().enumerate() {
                if keys[i] != key
                    || chosen.contains(&i)
                    || recognized && !name.eq_ignore_ascii_case(expected)
                {
                    continue;
                }
                chosen.push(i);
                if worlds.iter().all(|w| w.matches(required, chosen))
                    && search(worlds, required, keys, chosen)
                {
                    return true;
                }
                chosen.pop();
            }
        }
        false
    }
    let world = worlds.first()?;
    let mut chosen = Vec::new();
    (required.len() <= world.actual.columns.len()
        && required.iter().all(|&i| i < world.expected.columns.len())
        && search(worlds, required, keys, &mut chosen))
    .then_some(chosen)
}
