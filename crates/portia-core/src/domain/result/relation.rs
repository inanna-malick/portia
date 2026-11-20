use super::{validate_row_keys, ResultRowObject, SqlScalar};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedRelation {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<SqlScalar>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionMatch {
    /// Source column index for each expected column, in expected order.
    pub column_indices: Vec<usize>,
}

impl TryFrom<&[ResultRowObject]> for TypedRelation {
    type Error = anyhow::Error;
    fn try_from(rows: &[ResultRowObject]) -> Result<Self> {
        validate_row_keys(rows)?;
        let Some(first) = rows.first() else {
            return Ok(Self::default());
        };
        let columns: Vec<_> = first.iter().map(|(k, _)| k.to_owned()).collect();
        let rows = rows
            .iter()
            .map(|row| {
                let cells: HashMap<_, _> = row.iter().collect();
                columns
                    .iter()
                    .map(|key| cells[key.as_str()].clone())
                    .collect()
            })
            .collect();
        Ok(Self { columns, rows })
    }
}

impl TypedRelation {
    fn valid_shape(&self) -> bool {
        self.rows.iter().all(|row| row.len() == self.columns.len())
    }

    // Bind recognized names first (exact case-insensitive match, then unambiguous
    // `_`-delimited suffix/token match such as `user_id` <-> `id`). Remaining
    // aliases carry the positional order of the remaining projected expressions.
    fn recognized_columns(&self, expected: &Self) -> Vec<Option<usize>> {
        let mut used = vec![false; self.columns.len()];
        let mut recognized: Vec<Option<usize>> = expected
            .columns
            .iter()
            .map(|key| {
                let index = self
                    .columns
                    .iter()
                    .enumerate()
                    .position(|(i, col)| !used[i] && col.eq_ignore_ascii_case(key))?;
                used[index] = true;
                Some(index)
            })
            .collect();

        // Second pass: if both an expected column and an actual column remain unbound,
        // bind unambiguous `_`-token suffix/stem matches (e.g. `user_id` <-> `id`).
        for exp_idx in 0..recognized.len() {
            if recognized[exp_idx].is_some() {
                continue;
            }
            let exp_key = expected.columns[exp_idx].to_ascii_lowercase();
            if exp_key.is_empty() {
                continue;
            }
            let candidates: Vec<usize> = self
                .columns
                .iter()
                .enumerate()
                .filter(|(i, col)| {
                    if used[*i] {
                        return false;
                    }
                    let act_low = col.to_ascii_lowercase();
                    act_low
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .any(|tok| !tok.is_empty() && tok == exp_key)
                        || exp_key
                            .split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|tok| !tok.is_empty() && tok == act_low)
                })
                .map(|(i, _)| i)
                .collect();
            if let [only] = candidates.as_slice() {
                // Ensure no other unbound expected column also uniquely claims or competes for `only`.
                let competes = expected
                    .columns
                    .iter()
                    .enumerate()
                    .any(|(other_j, other_key)| {
                        other_j != exp_idx
                            && recognized[other_j].is_none()
                            && {
                                let ok = other_key.to_ascii_lowercase();
                                let act_low = self.columns[*only].to_ascii_lowercase();
                                act_low
                                    .split(|c: char| !c.is_ascii_alphanumeric())
                                    .any(|tok| !tok.is_empty() && tok == ok)
                                    || ok
                                        .split(|c: char| !c.is_ascii_alphanumeric())
                                        .any(|tok| !tok.is_empty() && tok == act_low)
                            }
                    });
                if !competes {
                    used[*only] = true;
                    recognized[exp_idx] = Some(*only);
                }
            }
        }
        recognized
    }

    pub fn cells_sequence_eq(&self, expected: &Self) -> bool {
        self.equal_width_match(expected, true)
    }

    pub fn cells_multiset_eq(&self, expected: &Self) -> bool {
        self.equal_width_match(expected, false)
    }

    fn equal_width_match(&self, expected: &Self, ordered: bool) -> bool {
        if !self.valid_shape() || !expected.valid_shape() || self.rows.len() != expected.rows.len()
        {
            return false;
        }
        if self.rows.is_empty() && (self.columns.is_empty() || expected.columns.is_empty()) {
            return true;
        }
        if self.columns.len() != expected.columns.len() {
            return false;
        }
        let known = self.recognized_columns(expected);
        let mut indices = Vec::with_capacity(expected.columns.len());
        self.find_projection(expected, ordered, &known, &mut indices, 0)
    }

    fn projected_rows_match(&self, expected: &Self, mapping: &[usize], ordered: bool) -> bool {
        let matches = |a: usize, b: usize| {
            mapping
                .iter()
                .enumerate()
                .all(|(j, &k)| self.rows[a][k].approx_eq(&expected.rows[b][j], 1e-6))
        };
        let n = self.rows.len();
        if (0..n).all(|i| matches(i, i)) {
            return true;
        }
        if ordered {
            return false;
        }

        let mut actual_order: Vec<usize> = (0..n).collect();
        let mut expected_order = actual_order.clone();
        actual_order.sort_unstable_by(|&a, &b| {
            mapping
                .iter()
                .map(|&k| &self.rows[a][k])
                .cmp(mapping.iter().map(|&k| &self.rows[b][k]))
        });
        expected_order.sort_unstable_by(|&a, &b| {
            expected.rows[a][..mapping.len()].cmp(&expected.rows[b][..mapping.len()])
        });
        if actual_order
            .into_iter()
            .zip(expected_order)
            .all(|(a, b)| matches(a, b))
        {
            return true;
        }

        // Approximate equality is non-transitive. Greedy consumption or
        // sorting alone can miss a perfect matching with overlapping ranges.
        let mut owner = vec![None::<usize>; n];
        let mut partner = vec![None::<usize>; n];
        for start in 0..n {
            let mut queue = VecDeque::from([start]);
            let mut predecessor = vec![None; n];
            let mut free = None;
            'search: while let Some(a) = queue.pop_front() {
                for b in 0..n {
                    if predecessor[b].is_some() || !matches(a, b) {
                        continue;
                    }
                    predecessor[b] = Some(a);
                    if let Some(next) = owner[b] {
                        queue.push_back(next);
                    } else {
                        free = Some(b);
                        break 'search;
                    }
                }
            }
            let Some(mut b) = free else {
                return false;
            };
            loop {
                let a = predecessor[b].unwrap();
                owner[b] = Some(a);
                let Some(previous) = partner[a].replace(b) else {
                    break;
                };
                b = previous;
            }
        }
        true
    }

    pub fn projection_subsumes(&self, expected: &Self, ordered: bool) -> Option<ProjectionMatch> {
        if self.columns.len() < expected.columns.len() {
            return None;
        }
        if !self.valid_shape() || !expected.valid_shape() || self.rows.len() != expected.rows.len()
        {
            return None;
        }
        let known = self.recognized_columns(expected);
        let mut indices = Vec::with_capacity(expected.columns.len());
        self.find_projection(expected, ordered, &known, &mut indices, 0)
            .then_some(ProjectionMatch {
                column_indices: indices,
            })
    }

    fn find_projection(
        &self,
        expected: &Self,
        ordered: bool,
        known: &[Option<usize>],
        chosen: &mut Vec<usize>,
        first_alias: usize,
    ) -> bool {
        let j = chosen.len();
        if j == known.len() {
            return true;
        }
        for i in 0..self.columns.len() {
            if chosen.contains(&i) {
                continue;
            }
            let next_alias = match known[j] {
                Some(k) if k == i => first_alias,
                None if i >= first_alias && !known.contains(&Some(i)) => i + 1,
                _ => continue,
            };
            chosen.push(i);
            if self.projected_rows_match(expected, chosen, ordered)
                && self.find_projection(expected, ordered, known, chosen, next_alias)
            {
                return true;
            }
            chosen.pop();
        }
        false
    }
}

#[cfg(test)]
mod relation_case_and_alias_tests {
    use super::*;

    fn rel(rows: &str) -> TypedRelation {
        let objs: Vec<ResultRowObject> = serde_json::from_str(rows).unwrap();
        TypedRelation::try_from(objs.as_slice()).unwrap()
    }

    #[test]
    fn case_insensitive_and_token_stemmed_columns_match_even_when_reordered() {
        let expected = rel(r#"[{"id":1,"name":"alice"},{"id":2,"name":"bob"}]"#);
        let upper_reordered = rel(r#"[{"NAME":"alice","ID":1},{"NAME":"bob","ID":2}]"#);
        assert!(upper_reordered.cells_sequence_eq(&expected));
        assert_eq!(
            upper_reordered
                .projection_subsumes(&expected, true)
                .unwrap()
                .column_indices,
            vec![1, 0]
        );

        let stemmed = rel(r#"[{"user_name":"alice","user_id":1},{"user_name":"bob","user_id":2}]"#);
        assert!(stemmed.cells_sequence_eq(&expected));
        assert_eq!(
            stemmed
                .projection_subsumes(&expected, true)
                .unwrap()
                .column_indices,
            vec![1, 0]
        );
    }
}
