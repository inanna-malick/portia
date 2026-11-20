//! Monotone, wire-visible candidate evidence collected across session reads from live SQLite.
use super::{EvidenceTurn, ProceduralSqlWorld, PublicRoomEvidence, ScenarioBranchNode};
use crate::procedural_sql::schema::{qi, sql_str};
use crate::procedural_sql::{NodeWorldState, PrimaryKeyValue};
use portia_core::SqlScalar;
use portia_sql::{
    candidate_removal_matches, inspect_row_provenance_with_handles, CandidateObservation,
    CandidateRemovalEffect, SqlxMultiDbBackend,
};
use std::collections::{BTreeMap, BTreeSet};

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
    observations: BTreeMap<Vec<SqlScalar>, CandidateObservation>,
    distinct_metrics: bool,
    synced_with_db: bool,
    multiplicity: Multiplicity,
}

impl CandidateCluster {
    pub fn new(world: &ProceduralSqlWorld, state: &NodeWorldState) -> Self {
        let observations = world
            .sorted_candidate_ids()
            .into_iter()
            .filter(|&id| state.db.is_alive(id))
            .map(|id| {
                (
                    primary_key(&world.primary_rows[&id].key),
                    CandidateObservation::Unseen,
                )
            })
            .collect();
        Self {
            observations,
            distinct_metrics: false,
            synced_with_db: false,
            multiplicity: Multiplicity::Unknown,
        }
    }

    /// Build candidate cluster directly from live `db` (`WHERE <handle_col> = <cluster_handle>`),
    /// supporting both focal and haystack candidate rows without relying on `WorldEntityGraph`.
    pub fn from_live_db(
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
    ) -> anyhow::Result<Self> {
        let mut cluster = Self {
            observations: BTreeMap::new(),
            distinct_metrics: false,
            synced_with_db: false,
            multiplicity: Multiplicity::Unknown,
        };
        cluster.ensure_synced_from_db(world, db)?;
        Ok(cluster)
    }

    /// Build candidate cluster from live `db` and pre-apply un-invalidated reads from
    /// `inherited_history` so multi-room sessions preserve ancestor candidate observations.
    pub fn from_session_history(
        world: &ProceduralSqlWorld,
        node: &ScenarioBranchNode,
        db: &SqlxMultiDbBackend,
        inherited_history: &[PublicRoomEvidence],
    ) -> anyhow::Result<Self> {
        let mut cluster = Self::from_live_db(world, db)?;
        let ledger = super::grading::archive::SessionEpistemicLedger::new(
            world,
            node,
            inherited_history,
            db,
        )
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        for read in ledger.prior_reads() {
            cluster.observe_scalars(world, db, read.sql, &read.page.relation.rows)?;
        }
        Ok(cluster)
    }

    fn ensure_synced_from_db(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
    ) -> anyhow::Result<()> {
        if self.synced_with_db {
            return Ok(());
        }
        let pk_proj = world
            .pk
            .names()
            .into_iter()
            .map(qi)
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT {pk_proj}, {} FROM {} WHERE {} = {} ORDER BY {pk_proj} ASC",
            qi(&world.metric_col),
            qi(&world.primary_table),
            qi(&world.handle_col),
            sql_str(&world.cluster_handle),
        );
        let rel = super::snapshot::query_sqlite_relation(db, &sql)?;
        let pk_width = world.pk.names().len();
        let mut fresh = BTreeMap::new();
        let mut metrics = BTreeSet::new();
        for row in rel.rows {
            let key = row[..pk_width].to_vec();
            if let Some(metric_cell) = row.get(pk_width) {
                metrics.insert(metric_cell.clone());
            }
            let prev = self
                .observations
                .get(&key)
                .copied()
                .unwrap_or(CandidateObservation::Unseen);
            fresh.insert(key, prev);
        }
        self.distinct_metrics = fresh.len() > 1 && metrics.len() == fresh.len();
        self.observations = fresh;
        self.synced_with_db = true;
        Ok(())
    }

    pub fn candidate_keys(&self) -> impl Iterator<Item = &Vec<SqlScalar>> {
        self.observations.keys()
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

    pub fn distinguished(&self) -> bool {
        self.observations.len() > 1
            && self
                .observations
                .values()
                .all(|&level| level == CandidateObservation::Distinguished)
    }

    pub fn observe_evidence_turn(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
        turn: &EvidenceTurn,
    ) -> anyhow::Result<()> {
        if let (Some(sql), Some(wire)) = (turn.action.read(), &turn.observation) {
            if let Some(page) = super::grading::archive::observed_page(wire)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?
            {
                self.observe_scalars(world, db, sql, &page.relation.rows)?;
            }
        }
        Ok(())
    }

    pub fn observe(
        &mut self,
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
        sql: &str,
        visible_rows: &[Vec<serde_json::Value>],
    ) -> anyhow::Result<()> {
        if visible_rows.is_empty() || (self.synced_with_db && self.distinguished()) {
            // Still verify `db` has `primary_table` even when `visible_rows` is non-empty;
            // on empty `visible_rows`, skip unless un-synced.
            if visible_rows.is_empty() {
                return Ok(());
            }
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
        let schema = db.discover_table_schema(&world.primary_table)?;
        self.ensure_synced_from_db(world, db)?;
        if visible_rows.is_empty() || self.distinguished() {
            return Ok(());
        }
        let keys: Vec<Vec<SqlScalar>> = self.observations.keys().cloned().collect();
        let sql = portia_sql::session::strip_markdown_code_fence(sql);
        let mut distinguishers = vec![world.group_col.clone()];
        if self.distinct_metrics {
            distinguishers.push(world.metric_col.clone());
        }
        let report = inspect_row_provenance_with_handles(
            db,
            &schema,
            sql,
            visible_rows,
            &keys,
            &distinguishers,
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
        for (key, level) in &mut self.observations {
            if let Some(&observed) = report.surfaced.get(key) {
                *level = (*level).max(observed);
            }
        }
        Ok(())
    }
}
