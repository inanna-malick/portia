//! Single-source-of-truth live in-memory SQLite state (`LiveWorldState`) replacing
//! `WorldEntityGraph`, paired with 2-tier Rendezvous selectors (`live_state/selectors.rs`).

mod selectors;

use std::collections::{BTreeMap, BTreeSet};

use portia_core::{SqlScalar, TypedRelation};
use portia_sql::SqlxMultiDbBackend;

use crate::procedural_sql::prompts::ScenarioLanguage;
use crate::procedural_sql::schema::{
    format_real_sql, qi, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{FocusedPrimaryRecord, NodeWorldState, PrimaryEntityId};

pub(super) fn run_sqlite_sync<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| s.spawn(f).join().expect("live SQLite sync query"))
    } else {
        f()
    }
}

pub(super) fn decode_pk(pk: &PrimaryKeyColumns, cells: &[SqlScalar]) -> (PrimaryKeyValue, usize) {
    match pk {
        PrimaryKeyColumns::Single { .. } => {
            let SqlScalar::Int(v) = cells[0] else {
                panic!("expected integer PK cell");
            };
            (PrimaryKeyValue::Single(v), 1)
        }
        PrimaryKeyColumns::TextSlug { .. } => {
            let SqlScalar::Text(ref s) = cells[0] else {
                panic!("expected text PK cell");
            };
            (PrimaryKeyValue::TextSlug(s.clone()), 1)
        }
        PrimaryKeyColumns::CompositeWithoutRowid { .. } => {
            let (SqlScalar::Text(ref k1), SqlScalar::Int(k2)) = (&cells[0], &cells[1]) else {
                panic!("expected composite PK cells");
            };
            (
                PrimaryKeyValue::Composite {
                    k1: k1.clone(),
                    k2: *k2,
                },
                2,
            )
        }
    }
}

/// Live primary-table row scanned directly from in-memory SQLite in ascending primary-key order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LivePrimaryRow {
    pub scan_idx: usize,
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
    pub metric_val: i64,
    pub offset_missing: bool,
    pub archived: bool,
    pub is_focal: bool,
}

impl LivePrimaryRow {
    #[must_use]
    pub fn to_focused(&self) -> FocusedPrimaryRecord {
        FocusedPrimaryRecord {
            key: self.key.clone(),
            handle: self.handle.clone(),
            group_val: self.group_val.clone(),
        }
    }
}

/// Single-open in-memory SQLite state replaying `state.committed_dml_history` once per room/turn.
pub(crate) struct LiveWorldState {
    db: SqlxMultiDbBackend,
    pub(super) all_primary: Vec<LivePrimaryRow>,
    pub(super) handle_counts: BTreeMap<String, usize>,
}

impl LiveWorldState {
    #[must_use]
    pub fn open(world: &ProceduralSqlWorld, state: &NodeWorldState) -> Self {
        let history = &state.committed_dml_history;
        let pk_cols: Vec<String> = world.pk.names().into_iter().map(qi).collect();
        let pk_list = pk_cols.join(", ");
        let off_expr = world
            .nullable_real_cols
            .as_ref()
            .map_or_else(|| "0".to_string(), |r| format!("{} IS NULL", qi(&r.offset_col)));
        let arch_expr = world.audit().map_or_else(
            || "0".to_string(),
            |a| format!("{} IS NOT NULL", qi(&a.archived_at_col)),
        );
        let sql = format!(
            "SELECT {pk_list}, {}, {}, {}, {off_expr}, {arch_expr} FROM {} ORDER BY {pk_list} ASC;",
            qi(&world.handle_col),
            qi(&world.group_col),
            qi(&world.metric_col),
            qi(&world.primary_table),
        );

        let (db, rel) = run_sqlite_sync(|| {
            let db = world.open_in_memory().expect("open live SQLite world");
            for dml in history {
                db.execute_raw_setup(dml)
                    .expect("replay committed DML history");
            }
            let rel = crate::procedural_sql::oracle::query_sqlite_relation(&db, &sql)
                .expect("scan live primary rows");
            (db, rel)
        });

        let focal_keys: BTreeSet<&PrimaryKeyValue> =
            world.primary_rows.values().map(|r| &r.key).collect();
        let mut handle_counts = BTreeMap::new();
        let mut all_primary = Vec::with_capacity(rel.rows.len());
        for (scan_idx, cells) in rel.rows.into_iter().enumerate() {
            let (key, off) = decode_pk(&world.pk, &cells);
            let SqlScalar::Text(handle) = &cells[off] else {
                panic!("expected text handle");
            };
            let SqlScalar::Text(group_val) = &cells[off + 1] else {
                panic!("expected text group");
            };
            let SqlScalar::Int(metric_val) = cells[off + 2] else {
                panic!("expected int metric");
            };
            let SqlScalar::Int(null_flag) = cells[off + 3] else {
                panic!("expected int null flag");
            };
            let SqlScalar::Int(arch_flag) = cells[off + 4] else {
                panic!("expected int archived flag");
            };
            *handle_counts.entry(handle.clone()).or_insert(0) += 1;
            let is_focal = focal_keys.contains(&key);
            all_primary.push(LivePrimaryRow {
                scan_idx,
                key,
                handle: handle.clone(),
                group_val: group_val.clone(),
                metric_val,
                offset_missing: null_flag != 0,
                archived: arch_flag != 0,
                is_focal,
            });
        }

        Self {
            db,
            all_primary,
            handle_counts,
        }
    }

    pub(super) fn query(&self, sql: &str) -> TypedRelation {
        let db = &self.db;
        run_sqlite_sync(|| {
            crate::procedural_sql::oracle::query_sqlite_relation(db, sql)
                .unwrap_or_else(|e| panic!("live SQLite query failed on {sql}: {e}"))
        })
    }

    pub fn query_non_empty(&self, sql: &str) -> bool {
        !self.query(sql).rows.is_empty()
    }

    #[must_use]
    pub fn primary_exists(&self, key: &PrimaryKeyValue) -> bool {
        self.all_primary.iter().any(|r| &r.key == key)
    }

    #[must_use]
    pub fn primary_row(&self, key: &PrimaryKeyValue) -> Option<&LivePrimaryRow> {
        self.all_primary.iter().find(|r| &r.key == key)
    }

    #[must_use]
    pub fn is_active_primary(&self, key: &PrimaryKeyValue) -> bool {
        self.primary_row(key).is_some_and(|r| !r.archived)
    }

    #[must_use]
    pub fn has_active_primary(&self) -> bool {
        self.all_primary.iter().any(|r| !r.archived)
    }

    #[must_use]
    pub fn active_primary_rows(&self) -> Vec<LivePrimaryRow> {
        self.all_primary
            .iter()
            .filter(|r| !r.archived)
            .cloned()
            .collect()
    }

    #[must_use]
    pub fn unique_handle_active_rows(&self) -> Vec<LivePrimaryRow> {
        self.all_primary
            .iter()
            .filter(|r| !r.archived && self.handle_counts.get(&r.handle) == Some(&1))
            .cloned()
            .collect()
    }

    #[must_use]
    pub fn cluster_candidates(&self, world: &ProceduralSqlWorld) -> Vec<LivePrimaryRow> {
        self.all_primary
            .iter()
            .filter(|r| !r.archived && r.handle == world.cluster_handle)
            .cloned()
            .collect()
    }

    #[must_use]
    pub fn has_any_null_offset(&self) -> bool {
        self.all_primary.iter().any(|r| !r.archived && r.offset_missing)
    }

    #[must_use]
    pub fn has_group_null_offset(&self, group: &str) -> bool {
        self.all_primary
            .iter()
            .any(|r| !r.archived && r.group_val == group && r.offset_missing)
    }

    #[must_use]
    pub fn has_null_offset_outside_group(&self, group: &str) -> bool {
        self.all_primary
            .iter()
            .any(|r| !r.archived && r.group_val != group && r.offset_missing)
    }

    #[must_use]
    pub fn max_active_group_metric(&self, group: &str) -> Option<i64> {
        self.all_primary
            .iter()
            .filter(|r| !r.archived && r.group_val == group)
            .map(|r| r.metric_val)
            .max()
    }

    pub fn other_composite_prefix_metrics<'a>(
        &'a self,
        target_key: &'a PrimaryKeyValue,
        prefix: &'a str,
    ) -> impl Iterator<Item = i64> + 'a {
        self.all_primary.iter().filter_map(move |r| {
            let PrimaryKeyValue::Composite { k1, .. } = &r.key else {
                return None;
            };
            (&r.key != target_key && k1 == prefix).then_some(r.metric_val)
        })
    }

    #[must_use]
    pub fn alternative_key(
        &self,
        world: &ProceduralSqlWorld,
        target_key: &PrimaryKeyValue,
    ) -> PrimaryKeyValue {
        let cluster = self.cluster_candidates(world);
        if cluster.iter().any(|r| &r.key == target_key) {
            if let Some(other) = cluster.into_iter().find(|r| &r.key != target_key) {
                return other.key;
            }
        }
        for slot in [PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_BETA] {
            let k = &world.primary_rows[&slot].key;
            if k != target_key && self.primary_exists(k) {
                return k.clone();
            }
        }
        self.all_primary
            .iter()
            .find(|r| &r.key != target_key)
            .map_or_else(|| world.missing_key.clone(), |r| r.key.clone())
    }

    #[must_use]
    pub fn is_voided_zero_leaf_mid(&self, world: &ProceduralSqlWorld, mid_id: i64) -> bool {
        let Some(st) = world.star_schema() else {
            return false;
        };
        let mid_q = qi(&st.mid_table);
        let leaf_q = qi(&st.leaf_table);
        let sql = format!(
            "SELECT 1 FROM {mid_q} m WHERE m.{} = {mid_id} AND m.{} = {} AND NOT EXISTS (SELECT 1 FROM {leaf_q} l WHERE l.{} = m.{}) LIMIT 1;",
            qi(&st.mid_pk_col),
            qi(&st.mid_status_col),
            crate::procedural_sql::schema::sql_str(&st.mid_void_val),
            qi(&st.leaf_mid_fk_col),
            qi(&st.mid_pk_col),
        );
        self.query_non_empty(&sql)
    }

    #[must_use]
    pub fn star_cleanup_available(&self, world: &ProceduralSqlWorld) -> bool {
        world.star_schema().is_some() && self.is_voided_zero_leaf_mid(world, world.mid_void_id())
    }

    #[must_use]
    pub fn is_unreferenced_primary_deletable(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
    ) -> bool {
        if !self.is_active_primary(key) {
            return false;
        }
        let Some(ref_spec) = world.catalog.primary_referrer() else {
            return true;
        };
        let where_fk = ref_spec.parent_fk.where_eq(key, world.spec.quoting);
        let sql = format!("SELECT 1 FROM {} WHERE {where_fk} LIMIT 1;", qi(ref_spec.table));
        !self.query_non_empty(&sql)
    }

    #[must_use]
    pub fn unreferenced_active_rows(&self, world: &ProceduralSqlWorld) -> Vec<LivePrimaryRow> {
        let Some(ref_spec) = world.catalog.primary_referrer() else {
            return self.active_primary_rows();
        };
        let pt_q = qi(&world.primary_table);
        let dep_q = qi(ref_spec.table);
        let on = world.pk.qualified_join_on(&pt_q, &dep_q);
        let pk_list = world.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
        let mut preds = vec![format!("NOT EXISTS (SELECT 1 FROM {dep_q} WHERE {on})")];
        if let Some(a) = world.audit() {
            preds.push(format!("{pt_q}.{} IS NULL", qi(&a.archived_at_col)));
        }
        let sql = format!(
            "SELECT {pk_list} FROM {pt_q} WHERE {} ORDER BY {pk_list} ASC;",
            preds.join(" AND ")
        );
        let keys: BTreeSet<PrimaryKeyValue> = self
            .query(&sql)
            .rows
            .into_iter()
            .map(|cells| decode_pk(&world.pk, &cells).0)
            .collect();
        self.all_primary
            .iter()
            .filter(|r| !r.archived && keys.contains(&r.key))
            .cloned()
            .collect()
    }

    #[must_use]
    pub fn referenced_parent_rows(&self, world: &ProceduralSqlWorld) -> Vec<LivePrimaryRow> {
        let dep_tbl = world
            .child_schema()
            .map(|c| c.table_name.as_str())
            .or_else(|| world.star_schema().map(|s| s.mid_table.as_str()));
        let Some(dep) = dep_tbl else {
            return Vec::new();
        };
        let pt_q = qi(&world.primary_table);
        let dep_q = qi(dep);
        let on = world.pk.qualified_join_on(&pt_q, &dep_q);
        let pk_list = world.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "SELECT {pk_list} FROM {pt_q} WHERE EXISTS (SELECT 1 FROM {dep_q} WHERE {on}) ORDER BY {pk_list} ASC;"
        );
        let keys: BTreeSet<PrimaryKeyValue> = self
            .query(&sql)
            .rows
            .into_iter()
            .map(|cells| decode_pk(&world.pk, &cells).0)
            .collect();
        self.all_primary
            .iter()
            .filter(|r| !r.archived && keys.contains(&r.key))
            .cloned()
            .collect()
    }

    #[must_use]
    pub fn null_drift_delete_available(&self, world: &ProceduralSqlWorld) -> bool {
        let Some(r) = &world.nullable_real_cols else {
            return false;
        };
        let pt_q = qi(&world.primary_table);
        let off_q = qi(&r.offset_col);
        let drf_q = qi(&r.drift_col);
        let cutoff_s = format_real_sql(world.null_drift_cutoff());
        let cond = format!("{pt_q}.{off_q} IS NULL AND {pt_q}.{drf_q} < {cutoff_s}");
        if !self.query_non_empty(&format!("SELECT 1 FROM {pt_q} WHERE {cond} LIMIT 1;")) {
            return false;
        }
        if let Some(a) = world.audit() {
            let arch_sql = format!(
                "SELECT 1 FROM {pt_q} WHERE {cond} AND {pt_q}.{} IS NOT NULL LIMIT 1;",
                qi(&a.archived_at_col)
            );
            if self.query_non_empty(&arch_sql) {
                return false;
            }
        }
        if let Some(ref_spec) = world.catalog.primary_referrer() {
            let dep_q = qi(ref_spec.table);
            let on = world.pk.qualified_join_on(&pt_q, &dep_q);
            let ref_sql = format!("SELECT 1 FROM {pt_q} JOIN {dep_q} ON {on} WHERE {cond} LIMIT 1;");
            if self.query_non_empty(&ref_sql) {
                return false;
            }
        }
        true
    }

    #[must_use]
    pub fn junction_link_exists(
        &self,
        world: &ProceduralSqlWorld,
        owner_key: &PrimaryKeyValue,
        right_id: i64,
    ) -> bool {
        let Some(j) = world.junction() else {
            return false;
        };
        let sql = format!(
            "SELECT 1 FROM {} WHERE {} AND {} = {right_id} LIMIT 1;",
            qi(&j.link_table),
            j.left_fk_cols.where_eq(owner_key, world.spec.quoting),
            qi(&j.right_fk_col),
        );
        self.query_non_empty(&sql)
    }

    #[must_use]
    pub fn child_drift_reconcile_available(&self, world: &ProceduralSqlWorld) -> bool {
        let Some(ch) = world.child_schema() else {
            return false;
        };
        let drift_key = &world.primary_rows[&world.drift_parent_role()].key;
        let expected_cnt = world.drift_counted_value();
        let pt_q = qi(&world.primary_table);
        let ct_q = qi(&ch.table_name);
        let p_keys = world
            .pk
            .names()
            .into_iter()
            .map(|k| format!("{pt_q}.{}", qi(k)))
            .collect::<Vec<_>>()
            .join(", ");
        let on = world.pk.qualified_join_on(&pt_q, &ct_q);
        let row_sql = format!(
            "SELECT {p_keys}, {ct_q}.{} FROM {pt_q} JOIN {ct_q} ON {on} WHERE {ct_q}.{} > {pt_q}.{};",
            qi(&ch.counted_col),
            qi(&ch.counted_col),
            qi(&world.metric_col),
        );
        let row_rel = self.query(&row_sql);
        if row_rel.rows.len() != 1 {
            return false;
        }
        let (k_row, off) = decode_pk(&world.pk, &row_rel.rows[0]);
        if &k_row != drift_key || row_rel.rows[0][off] != SqlScalar::Int(expected_cnt) {
            return false;
        }
        let sum_sql = format!(
            "SELECT {p_keys}, SUM({ct_q}.{}) FROM {pt_q} JOIN {ct_q} ON {on} GROUP BY {p_keys}, {pt_q}.{} HAVING SUM({ct_q}.{}) > {pt_q}.{};",
            qi(&ch.counted_col),
            qi(&world.metric_col),
            qi(&ch.counted_col),
            qi(&world.metric_col),
        );
        let sum_rel = self.query(&sum_sql);
        sum_rel.rows.len() == 1
            && decode_pk(&world.pk, &sum_rel.rows[0]).0 == *drift_key
            && sum_rel.rows[0][off] == SqlScalar::Int(expected_cnt)
    }

    #[must_use]
    pub fn summary_drift_reconcile_available(&self, world: &ProceduralSqlWorld) -> bool {
        let Some(view) = world.summary_view() else {
            return false;
        };
        let drift_key = &world.primary_rows[&world.drift_parent_role()].key;
        let expected_cnt = world.drift_counted_value();
        let keys = world.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "SELECT {keys}, {} FROM {} WHERE {} < {};",
            qi(&view.aggregate_col),
            qi(&view.name),
            qi(&world.metric_col),
            qi(&view.aggregate_col),
        );
        let rel = self.query(&sql);
        if rel.rows.len() != 1 {
            return false;
        }
        let (k, off) = decode_pk(&world.pk, &rel.rows[0]);
        &k == drift_key && rel.rows[0][off] == SqlScalar::Int(expected_cnt)
    }

    #[must_use]
    pub fn read_result(&self, lang: ScenarioLanguage, sql: &str) -> String {
        let db = &self.db;
        let outcome = run_sqlite_sync(|| {
            db.query_readonly(sql, Default::default(), None)
                .expect("execute reference read")
        });
        assert!(
            outcome.limit_hit.is_none() && outcome.rows.len() <= 10,
            "unbounded reference read {sql}"
        );
        let keys = portia_runtime::allocate_unique_json_column_keys(&outcome.columns);
        let rows = outcome
            .rows
            .into_iter()
            .map(|row| {
                let cells = keys
                    .iter()
                    .cloned()
                    .zip(row)
                    .map(|(k, v)| (k, SqlScalar::try_from(v).expect("flat SQL cell")))
                    .collect::<Vec<_>>();
                portia_core::ResultRowObject::try_from(cells).expect("unique result columns")
            })
            .collect();
        let summary = [
            "Requested rows returned.",
            "已返回请求的记录。",
            "Se devolvieron las filas solicitadas.",
            "指定された行を返しました。",
            "Запрошенные строки получены.",
            "Die angeforderten Zeilen wurden abgerufen.",
            "Les lignes demandées ont été récupérées.",
            "Baris yang diminta telah diambil.",
        ][lang.index()]
        .to_owned();
        serde_json::to_string(&portia_core::ResultPayload { rows, summary })
            .expect("serialize result")
    }
}
