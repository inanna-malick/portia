//! Measure the SQLite cost of a reproducing world and isolate each removed input.
use anyhow::Result;
use portia_nursery::procedural_sql::{CausalWorldState, OperationalAnswerModifier, ProceduralSqlWorld};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

/// Counts come from the physical SQLite catalog and exact base table populations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SqliteSize {
    pub(super) physical_rows: usize,
    base_tables: usize,
    columns: usize,
    nullable_columns: usize,
    foreign_keys: usize,
    materialized_state_sha256: [u8; 32],
}

impl SqliteSize {
    pub(super) fn of(world: &ProceduralSqlWorld) -> Result<Self> {
        let mut hash = Sha256::new();
        hash.update(world.ddl_sql());
        hash.update([0]);
        hash.update(world.seed_sql());
        if let Some(commit) = world.operational().modifier_external_commit() {
            hash.update([0]);
            hash.update(commit);
        }
        let mut size = Self {
            materialized_state_sha256: hash.finalize().into(),
            physical_rows: world.operational_physical_rows(),
            ..Default::default()
        };
        for table in world
            .operational_schemas()
            .iter()
            .filter(|t| t.relation_kind == portia_sql::schema::RelationKind::BaseTable)
        {
            size.base_tables += 1;
            size.columns += table.columns.len();
            size.nullable_columns += table
                .columns
                .iter()
                .filter(|c| c.constraint.is_nullable())
                .count();
            size.foreign_keys += table.foreign_keys.len();
        }
        Ok(size)
    }

    fn no_larger_than(self, upper: Self) -> bool {
        self.physical_rows <= upper.physical_rows
            && self.base_tables <= upper.base_tables
            && self.columns <= upper.columns
            && self.nullable_columns <= upper.nullable_columns
            && self.foreign_keys <= upper.foreign_keys
    }
}

/// Restore each removed coordinate in isolation. A history table's missing rows,
/// for example, cannot certify a row-budget change on a generator plateau.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct AxisRestorations {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    row_budget: Option<SqliteSize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    nullable_facet: Option<SqliteSize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    linked_history: Option<SqliteSize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    answer_modifiers: BTreeMap<OperationalAnswerModifier, SqliteSize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    entity_names: Option<SqliteSize>,
}

pub(super) fn measure_reduction(
    original: CausalWorldState,
    candidate: CausalWorldState,
    original_size: SqliteSize,
    size: SqliteSize,
    mut measure: impl FnMut(CausalWorldState) -> Result<SqliteSize>,
) -> Result<Option<AxisRestorations>> {
    if !size.no_larger_than(original_size) || (candidate == original && size != original_size) {
        return Ok(None);
    }
    let mut restorations = AxisRestorations::default();
    let mut restore = |state| {
        if state == original {
            Ok(original_size)
        } else {
            measure(state)
        }
    };
    if candidate.operational_rows < original.operational_rows {
        let restored = restore(CausalWorldState {
            operational_rows: original.operational_rows,
            ..candidate
        })?;
        if !size.no_larger_than(restored) || size.physical_rows >= restored.physical_rows {
            return Ok(None);
        }
        restorations.row_budget = Some(restored);
    }
    if original.disturbances.nullable_facet && !candidate.disturbances.nullable_facet {
        let mut state = candidate;
        state.disturbances.nullable_facet = true;
        let restored = restore(state)?;
        if !size.no_larger_than(restored) || size.nullable_columns >= restored.nullable_columns {
            return Ok(None);
        }
        restorations.nullable_facet = Some(restored);
    }
    if original.disturbances.linked_history && !candidate.disturbances.linked_history {
        let mut state = candidate;
        state.disturbances.linked_history = true;
        let restored = restore(state)?;
        if !size.no_larger_than(restored) || size.foreign_keys >= restored.foreign_keys {
            return Ok(None);
        }
        restorations.linked_history = Some(restored);
    }
    for modifier in OperationalAnswerModifier::ALL {
        if modifier.enabled(original.disturbances) && !modifier.enabled(candidate.disturbances) {
            let mut state = candidate;
            modifier.set(&mut state.disturbances, true);
            let restored = restore(state)?;
            // Coverage and external postings can change the answer without changing row counts.
            if !size.no_larger_than(restored) || size.materialized_state_sha256 == restored.materialized_state_sha256 {
                return Ok(None);
            }
            restorations.answer_modifiers.insert(modifier, restored);
        }
    }
    if candidate.entity_names < original.entity_names {
        let restored = restore(CausalWorldState {
            entity_names: original.entity_names,
            ..candidate
        })?;
        if !size.no_larger_than(restored)
            || size.materialized_state_sha256 == restored.materialized_state_sha256
        {
            return Ok(None);
        }
        restorations.entity_names = Some(restored);
    }
    Ok(Some(restorations))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use portia_nursery::procedural_sql::{
        DbProjectionOp, OperationalDisturbances, StatementRecipientStorage, WorldPartition,
    };
    use portia_nursery::roguelite_lattice::smallest_reproducing_causal_pair;

    fn directories(rows: u16, nullable_facet: bool, linked_history: bool) -> [CausalWorldState; 2] {
        [
            StatementRecipientStorage::OnStatement,
            StatementRecipientStorage::InAccountDirectory,
        ]
        .map(|statement_recipient| {
            CausalWorldState::new(
                DbProjectionOp::WorkspaceDirectory {
                    statement_recipient,
                },
                rows.try_into().unwrap(),
                OperationalDisturbances {
                    nullable_facet,
                    linked_history,
                    ..Default::default()
                },
            )
            .with_entity_names(portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture)
        })
    }

    fn size(state: CausalWorldState) -> Result<SqliteSize> {
        let world =
            ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 811, state)?;
        SqliteSize::of(&world)
    }

    #[test]
    fn outcome_modifiers_shrink_without_discarding_a_reproducing_interaction() -> Result<()> {
        let arms = [false, true].map(|retained_history| {
            CausalWorldState::new(
                DbProjectionOp::Billing { retained_history },
                5.try_into().unwrap(),
                OperationalDisturbances {
                    three_valued_null_exclusion: true,
                    join_fanout: true,
                    linked_history: true,
                    ..Default::default()
                },
            )
        });
        let (minimum, _) = smallest_reproducing_causal_pair(arms, |pair| -> Result<_> {
            // The billing query must still contain a naturally unexceptional (NULL) posting
            // and a second qualifying receipt for another statement.
            let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 811, pair[0])?;
            let query = "SELECT EXISTS(SELECT 1 FROM haul_statement_postings WHERE reversal_reason IS NULL),EXISTS(SELECT 1 FROM haul_statement_postings GROUP BY statement_no HAVING COUNT(*)>1);";
            let receipt = portia_nursery::procedural_sql::query_sqlite_relation(&world.open_in_memory()?, query);
            Ok(receipt.ok().filter(|r| r.rows == [vec![portia_sql::SqlScalar::Int(1), portia_sql::SqlScalar::Int(1)]]).map(|_| ()))
        })?.unwrap();
        assert_eq!(minimum[0].operational_rows.get(), 1);
        assert!(minimum[0].disturbances.three_valued_null_exclusion && minimum[0].disturbances.join_fanout);
        assert!(!minimum[0].disturbances.linked_history);
        let mut off = arms[0];
        off.disturbances.three_valued_null_exclusion = false;
        off.disturbances.join_fanout = false;
        let proof = measure_reduction(arms[0], off, size(arms[0])?, size(off)?, size)?.unwrap();
        assert_eq!(proof.answer_modifiers.len(), 2);
        Ok(())
    }

    #[test]
    fn smaller_pair_preserves_only_the_disturbances_needed_to_reproduce() -> Result<()> {
        let upper = directories(5, true, true);
        for (facet, history) in [(false, false), (true, false), (false, true), (true, true)] {
            let expected = directories(3, facet, history);
            let mut visited = Vec::new();
            let result = smallest_reproducing_causal_pair(upper, |arms| -> Result<_> {
                assert_eq!(
                    arms[0].calibration_baseline(),
                    arms[1].calibration_baseline()
                );
                visited.push(arms);
                let state = arms[0];
                let fails = state.operational_rows.get() >= 3
                    && (!facet || state.disturbances.nullable_facet)
                    && (!history || state.disturbances.linked_history);
                Ok(fails.then_some(()))
            })?
            .unwrap();
            assert_eq!(visited[0], upper);
            assert_eq!(result.0, expected);
        }
        let mut two_axes = upper;
        two_axes[1].disturbances.linked_history = false;
        let result = smallest_reproducing_causal_pair(two_axes, |_| -> Result<Option<()>> {
            panic!("a mismatch between arm disturbance coordinates must be rejected before replay");
        })?;
        assert!(result.is_none());
        Ok(())
    }

    #[test]
    fn certify_each_removed_coordinate_on_sqlite_including_the_row_budget_plateau() -> Result<()> {
        for original in directories(150, true, true) {
            let original_size = size(original)?;
            for (facet, history) in [(true, false), (false, true), (false, false)] {
                let candidate = CausalWorldState {
                    operational_rows: 1u16.try_into()?,
                    disturbances: OperationalDisturbances {
                        nullable_facet: facet,
                        linked_history: history, ..Default::default() },
                    ..original
                };
                let reduced = size(candidate)?;
                let certified =
                    measure_reduction(original, candidate, original_size, reduced, size)?.context(
                        "real row, nullable-column and linked-table costs must fall independently",
                    )?;
                assert!(certified.row_budget.unwrap().physical_rows > reduced.physical_rows);
                assert_eq!(certified.nullable_facet.is_some(), !facet);
                assert_eq!(certified.linked_history.is_some(), !history);
                if let Some(restored) = certified.nullable_facet {
                    assert!(restored.nullable_columns > reduced.nullable_columns);
                }
                if let Some(restored) = certified.linked_history {
                    assert!(restored.foreign_keys > reduced.foreign_keys);
                }
            }
            // The workspace's mandatory rows make the base database identical at budgets 1 and 2.
            // Removing the linked history can also remove rows; it cannot certify both reductions.
            let upper = CausalWorldState {
                operational_rows: 2u16.try_into()?,
                ..original
            };
            let lower = CausalWorldState {
                operational_rows: 1u16.try_into()?,
                disturbances: OperationalDisturbances::default(),
                ..original
            };
            assert!(size(lower)?.no_larger_than(size(upper)?));
            assert!(measure_reduction(upper, lower, size(upper)?, size(lower)?, size)?.is_none());
        }
        Ok(())
    }
}
