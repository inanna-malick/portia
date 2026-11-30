//! A result column must keep the same physical meaning on every counterfactual.
use super::{number, SqlScalar, TypedRelation};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Projection {
    Scalar(usize),
    Interval(usize, usize),
    LabelledInterval { labels: usize, values: usize },
    EventRows,
}

#[derive(Default)]
pub(super) struct Projections(Option<BTreeSet<Projection>>);

impl Projections {
    pub(super) fn retain(&mut self, current: BTreeSet<Projection>) -> bool {
        let surviving = self.0.get_or_insert_with(|| current.clone());
        surviving.retain(|path| current.contains(path));
        !surviving.is_empty()
    }

    pub(super) fn unambiguous(&self) -> bool {
        self.0.as_ref().is_none_or(|paths| paths.len() == 1)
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
