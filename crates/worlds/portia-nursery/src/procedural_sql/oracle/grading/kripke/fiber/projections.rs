//! A result column must keep the same physical meaning on every counterfactual.
use super::{number, SqlScalar, TypedRelation};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Projection {
    Scalar(usize),
    DecisionLabel { column: usize, vocabulary: usize },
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
        let decision = match super::integer(value) {
            Some(0) => false,
            Some(1) => true,
            _ => return false,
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
        self.retain(paths)
    }

    pub(super) fn unambiguous(&self) -> bool {
        self.paths.as_ref().is_none_or(|paths| {
            paths.len() == 1
                && paths.iter().all(|path| {
                    !matches!(path, Projection::DecisionLabel { .. })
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
        "lo" | "low" | "lower" | "min" | "minimum" | "lower_bound" | "lower bound" => {
            Some(Endpoint::Lower)
        }
        "hi" | "high" | "upper" | "max" | "maximum" | "upper_bound" | "upper bound" => {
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
