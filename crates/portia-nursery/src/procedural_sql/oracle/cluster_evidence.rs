//! Monotone, wire-visible candidate evidence collected across reads in one room.
use super::ProceduralSqlWorld;
use crate::procedural_sql::{NodeWorldState, PrimaryEntityId, PrimaryKeyValue};
use portia_core::SqlScalar;
use portia_sql::{
    candidate_removal_matches, inspect_row_provenance_with_handles, CandidateObservation,
    CandidateRemovalEffect, SqlxMultiDbBackend,
};
use std::collections::BTreeMap;

pub(super) fn primary_key(key: &PrimaryKeyValue) -> Vec<SqlScalar> {
    match key {
        PrimaryKeyValue::Single(n) => vec![SqlScalar::Int(*n)],
        PrimaryKeyValue::TextSlug(s) => vec![SqlScalar::Text(s.clone())],
        PrimaryKeyValue::Composite { k1, k2 } => {
            vec![SqlScalar::Text(k1.clone()), SqlScalar::Int(*k2)]
        }
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Multiplicity {
    #[default]
    Unknown,
    Counted,
}

#[derive(Debug, Clone)]
pub struct CandidateCluster {
    observations: BTreeMap<PrimaryEntityId, CandidateObservation>,
    multiplicity: Multiplicity,
}

impl CandidateCluster {
    pub fn new(world: &ProceduralSqlWorld, state: &NodeWorldState) -> Self {
        let observations = world
            .sorted_candidate_ids()
            .into_iter()
            .filter(|&id| state.db.is_alive(id))
            .map(|id| (id, CandidateObservation::Unseen))
            .collect();
        Self {
            observations,
            multiplicity: Multiplicity::Unknown,
        }
    }

    pub fn grounded(&self) -> bool {
        self.multiplicity == Multiplicity::Counted || self.candidate_rows_seen()
    }

    pub fn candidate_rows_seen(&self) -> bool {
        self.observations.len() > 1
            && self
                .observations
                .values()
                .all(|&level| level >= CandidateObservation::HandleSeen)
    }

    pub(super) fn distinguished(&self) -> bool {
        self.observations.len() > 1
            && self
                .observations
                .values()
                .all(|&level| level == CandidateObservation::Distinguished)
    }

    pub fn observe(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
        sql: &str,
        visible_rows: &[Vec<serde_json::Value>],
    ) -> anyhow::Result<()> {
        if visible_rows.is_empty() || self.distinguished() {
            return Ok(());
        }
        let rows = visible_rows
            .iter()
            .map(|r| r.iter().cloned().map(SqlScalar::try_from).collect())
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.observe_scalars(world, db, sql, &rows)
    }

    pub fn observe_scalars(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
        sql: &str,
        visible_rows: &[Vec<SqlScalar>],
    ) -> anyhow::Result<()> {
        if visible_rows.is_empty() || self.distinguished() {
            return Ok(());
        }
        let keys: Vec<_> = self
            .observations
            .keys()
            .map(|id| primary_key(&world.primary_rows[id].key))
            .collect();
        let schema = db.discover_table_schema(&world.primary_table)?;
        let sql = portia_sql::session::strip_markdown_code_fence(sql);
        let report = inspect_row_provenance_with_handles(
            db,
            &schema,
            sql,
            visible_rows,
            &keys,
            std::slice::from_ref(&world.group_col),
            std::slice::from_ref(&world.handle_col),
        )?;
        // A directory of unrelated people sharing these group labels does not identify
        // the candidates. Without their handle, the query must isolate the candidates.
        if !report.surfaced.is_empty()
            && !report
                .projected_columns
                .contains(&world.handle_col.to_ascii_lowercase())
            && !candidate_removal_matches(db, &schema, &keys, sql, CandidateRemovalEffect::Empty)?
        {
            return Ok(());
        }
        if report.multiplicity_counted {
            self.multiplicity = Multiplicity::Counted;
        }
        for (level, key) in self.observations.values_mut().zip(&keys) {
            if let Some(&observed) = report.surfaced.get(key) {
                *level = (*level).max(observed);
            }
        }
        Ok(())
    }
}
