//! Monotone, wire-visible candidate evidence collected across session reads from live SQLite.
use super::{EvidenceTurn, ProceduralSqlWorld, PublicRoomEvidence, ScenarioBranchNode};
use crate::procedural_sql::schema::{qi, sql_str};
use crate::procedural_sql::PrimaryKeyValue;
use portia_core::SqlScalar;
use portia_sql::{
    candidate_removal_matches, clone_backend_to_temp, inspect_row_provenance_with_handles,
    CandidateObservation, CandidateRemovalEffect, LiveSqlxPool, SqlxMultiDbBackend,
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

fn clone_writable_sandbox(db: &SqlxMultiDbBackend) -> anyhow::Result<SqlxMultiDbBackend> {
    if db.is_read_only() {
        if let LiveSqlxPool::Sqlite(pool) = db.pool() {
            db.block_on(async {
                let mut conn = pool.acquire().await?;
                sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                    .execute(&mut *conn)
                    .await?;
                Ok::<(), sqlx::Error>(())
            })?;
            let cloned = clone_backend_to_temp(db).map_err(anyhow::Error::from);
            let restore_res = db.block_on(async {
                let mut conn = pool.acquire().await?;
                sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                    .execute(&mut *conn)
                    .await?;
                Ok::<(), sqlx::Error>(())
            });
            let sandbox = cloned?;
            restore_res?;
            return Ok(sandbox);
        }
    }
    clone_backend_to_temp(db).map_err(anyhow::Error::from)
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
    candidate_metrics: BTreeMap<Vec<SqlScalar>, SqlScalar>,
    distinct_metrics: bool,
    synced_with_db: bool,
    multiplicity: Multiplicity,
}

impl CandidateCluster {
    /// Build candidate cluster directly from live `db` (`WHERE <handle_col> = <cluster_handle>`
    /// and `<archived_at> IS NULL` when soft-delete is active), supporting both focal and haystack
    /// candidate rows without relying on `WorldEntityGraph`.
    pub fn from_live_db(
        world: &ProceduralSqlWorld,
        db: &SqlxMultiDbBackend,
    ) -> anyhow::Result<Self> {
        let mut cluster = Self {
            observations: BTreeMap::new(),
            candidate_metrics: BTreeMap::new(),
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
        let active_clause = match world.audit() {
            Some(audit) => format!(" AND {} IS NULL", qi(&audit.archived_at_col)),
            None => String::new(),
        };
        let sql = format!(
            "SELECT {pk_proj}, {} FROM {} WHERE {} = {}{active_clause} ORDER BY {pk_proj} ASC",
            qi(&world.metric_col),
            qi(&world.primary_table),
            qi(&world.handle_col),
            sql_str(&world.cluster_handle),
        );
        let rel = super::snapshot::query_sqlite_relation(db, &sql)?;
        let pk_width = world.pk.names().len();
        let mut fresh = BTreeMap::new();
        let mut metric_by_key = BTreeMap::new();
        let mut metrics = BTreeSet::new();
        for row in rel.rows {
            let key = row[..pk_width].to_vec();
            if let Some(metric_cell) = row.get(pk_width) {
                metrics.insert(metric_cell.clone());
                metric_by_key.insert(key.clone(), metric_cell.clone());
            }
            let prev = self
                .observations
                .get(&key)
                .copied()
                .unwrap_or(CandidateObservation::Unseen);
            fresh.insert(key, prev);
        }
        self.distinct_metrics = fresh.len() > 1 && metrics.len() == fresh.len();
        self.candidate_metrics = metric_by_key;
        self.observations = fresh;
        self.synced_with_db = true;
        Ok(())
    }

    pub fn candidate_keys(&self) -> impl Iterator<Item = &Vec<SqlScalar>> {
        self.observations.keys()
    }

    pub fn distinct_metric_scalars(&self) -> Option<impl Iterator<Item = &SqlScalar>> {
        self.distinct_metrics
            .then(|| self.candidate_metrics.values())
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
        if visible_rows.is_empty() {
            return Ok(());
        }
        let rows = visible_rows
            .iter()
            .map(|r| r.iter().cloned().map(SqlScalar::try_from).collect())
            .collect::<std::result::Result<Vec<_>, _>>()?;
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
        let sandbox = clone_writable_sandbox(db)?;
        let keys: Vec<Vec<SqlScalar>> = self.observations.keys().cloned().collect();
        let sql = portia_sql::session::strip_markdown_code_fence(sql);
        let mut distinguishers = vec![world.group_col.clone()];
        if self.distinct_metrics {
            distinguishers.push(world.metric_col.clone());
        }
        let report = inspect_row_provenance_with_handles(
            &sandbox,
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
            && !candidate_removal_matches(
                &sandbox,
                &schema,
                &keys,
                sql,
                CandidateRemovalEffect::Empty,
            )?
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        build_calibration_fanout_on_world, execute_sqlite_statement, ObservedTurnStep,
        PkStorageKind, ProceduralWorldSpec, QuotingStyle, RelationalTopology, WorldPartition,
    };
    use portia_core::Mode;
    use portia_sql::DbTarget;

    fn make_cluster_world(topology: RelationalTopology, seed: u64) -> ProceduralSqlWorld {
        let mut spec = ProceduralWorldSpec::new(
            WorldPartition::CalibrationTrain,
            2,
            topology.min_tables(),
            8,
            1,
            PkStorageKind::SingleIntegerPk,
            QuotingStyle::CleanSnakeCase,
            false,
            topology,
            seed,
        );
        spec.stress_vector.ambiguity_cluster_cardinality = 2;
        spec.haystack_row_count = 10;
        ProceduralSqlWorld::new(spec)
    }

    #[test]
    fn read_only_sqlite_file_runs_from_session_history_and_observe_scalars_cleanly() {
        let world = make_cluster_world(RelationalTopology::SoftDeleteAndAuditTrail, 404);
        let tree =
            build_calibration_fanout_on_world(world.clone(), 2, 404, "ro_cluster_test", None);
        let node = &tree.nodes[0];

        let sqlite_tmp = tempfile::NamedTempFile::new().unwrap();
        world.write_sqlite_file(sqlite_tmp.path()).unwrap();

        let count_sql = format!(
            "SELECT COUNT(*) AS n FROM {} WHERE {} = {}",
            qi(&world.primary_table),
            qi(&world.handle_col),
            sql_str(&world.cluster_handle),
        );
        let rw = SqlxMultiDbBackend::open(DbTarget::SqliteFile(sqlite_tmp.path().to_path_buf()))
            .unwrap();
        let q_cnt = rw.query_readonly(&count_sql, Default::default(), None).unwrap();
        let cnt_obs = portia_sql::DriverObservation::ok_read(
            "",
            0,
            Default::default(),
            q_cnt.columns,
            q_cnt.rows,
            None,
            Default::default(),
        );
        let history = vec![PublicRoomEvidence::Room {
            request: "Count cluster records.".into(),
            turns: vec![EvidenceTurn::from_recorded(
                ObservedTurnStep::accepted(Mode::Read, &count_sql),
                portia_sql::session::format_observation_wire_chunk(&cnt_obs)
                    .unwrap()
                    .as_str(),
            )],
        }];
        drop(rw);

        let ro_db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(sqlite_tmp.path().to_path_buf()),
            true,
        )
        .unwrap();
        assert!(ro_db.is_read_only());

        let mut cluster =
            CandidateCluster::from_session_history(&world, node, &ro_db, &history).unwrap();
        assert!(cluster.grounded());
        assert!(!cluster.distinguished());

        // Non-handle query isolating candidates exercises both `inspect_row_provenance_with_handles`
        // and `candidate_removal_matches` on the read-only backend without `(code: 8)` errors.
        let group_only_sql = format!(
            "SELECT {} FROM {} WHERE {} = {} AND {} IS NULL ORDER BY {} ASC",
            qi(&world.group_col),
            qi(&world.primary_table),
            qi(&world.handle_col),
            sql_str(&world.cluster_handle),
            qi(&world.audit().unwrap().archived_at_col),
            qi(world.pk.names()[0]),
        );
        let rel = super::super::snapshot::query_sqlite_relation(&ro_db, &group_only_sql).unwrap();
        cluster
            .observe_scalars(&world, &ro_db, &group_only_sql, &rel.rows)
            .unwrap();
        assert!(cluster.distinguished());
    }

    #[test]
    fn ensure_synced_from_db_excludes_soft_archived_cluster_rows() {
        let world = make_cluster_world(RelationalTopology::SoftDeleteAndAuditTrail, 505);
        let audit = world.audit().unwrap();
        let db = world.open_in_memory().unwrap();
        let initial = CandidateCluster::from_live_db(&world, &db).unwrap();
        let keys_before: Vec<Vec<SqlScalar>> = initial.candidate_keys().cloned().collect();
        assert_eq!(keys_before.len(), 2);

        let SqlScalar::Int(first_id) = keys_before[0][0] else {
            panic!("expected integer pk");
        };
        execute_sqlite_statement(
            &db,
            &format!(
                "UPDATE {} SET {} = {} WHERE {} = {first_id}",
                qi(&world.primary_table),
                qi(&audit.archived_at_col),
                audit.archive_epoch,
                qi(world.pk.names()[0]),
            ),
        )
        .unwrap();

        let after_archive = CandidateCluster::from_live_db(&world, &db).unwrap();
        let keys_after: Vec<Vec<SqlScalar>> = after_archive.candidate_keys().cloned().collect();
        assert_eq!(keys_after, vec![keys_before[1].clone()]);
    }
}
