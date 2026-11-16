//! Seeded authentic relational evaluation worlds (six disjoint [`EvalSkin`] domains) plus
//! whole-database `sqlx` SQLite snapshot capture and diffing.

pub mod counterfactual;
pub mod replay_guard;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use portia_sql::{DbTarget, LiveSqlxPool, SqlxMultiDbBackend};
use sqlx::sqlite::{SqlitePool, SqliteRow};
use sqlx::{Row, TypeInfo, ValueRef};

use super::SeedRows;
pub use super::inspect::sql_text::contains_delimited;

pub const MIN_TABLE_COUNT: usize = 2;
pub const MAX_TABLE_COUNT: usize = 20;
pub const MIN_COLUMNS_PER_TABLE: usize = 6;
pub const MAX_COLUMNS_PER_TABLE: usize = 25;
pub const MAX_DECOY_COLUMNS: usize = 8;
pub const CORE_COLUMN_COUNT: usize = 4;
pub const DECOY_SENTINEL_VALUE: i64 = 9999;
pub const MISSING_PRIMARY_KEY: i64 = 99999;
pub const INSERT_CHILD_PK: i64 = 5;
pub const CHILD_PK_COLUMN: &str = "observation_sequence_id";

/// Lexicon slot order: `[slug, primary_table, child_table, primary_key_column, slug_column,
/// value_column, owner_column, foreign_key_column, child_value_column]`.
pub type SkinNames = [&'static str; 9];

/// The six evaluation domains. Every table and column name below is strictly disjoint from
/// `oracle_capture*.rs` and `examples/*.sqlite`.
pub const SKIN_NAMES: [SkinNames; 6] = [
    ["museum_conservation", "conservation_mount_registry", "humidity_cycle_observations", "mount_registry_id", "mount_catalog_slug", "humidity_setpoint_permille", "curator_post_handle", "registry_parent_mount_id", "recorded_relative_percent"],
    ["botanical_seedbank", "seedbank_accession_vaults", "germination_trial_notes", "accession_vault_id", "seedlot_accession_slug", "viability_percent_milli", "seedbank_curator_tag", "vault_parent_accession_id", "sprout_count_observed"],
    ["anechoic_acoustic_lab", "anechoic_chamber_runs", "reverberation_sample_frames", "chamber_run_id", "chamber_run_slug", "absorption_coefficient_milli", "acoustician_duty_tag", "run_parent_chamber_id", "decay_time_micros"],
    ["postal_sorting_hub", "sorting_hub_conveyor_lanes", "parcel_scan_telemetry", "conveyor_lane_id", "lane_routing_slug", "jam_clearance_seconds", "hub_shift_supervisor_tag", "lane_parent_conveyor_id", "scan_latency_millis"],
    ["textile_dye_vat", "dye_vat_bath_records", "shade_match_checks", "dye_vat_id", "vat_shade_slug", "liquor_ratio_milli", "dyehouse_foreman_tag", "vat_parent_bath_id", "color_delta_e_milli"],
    ["spectrometer_array", "spectrometer_optical_channels", "emission_peak_observations", "optical_channel_id", "channel_grating_slug", "wavelength_nanometres", "spectroscopist_duty_tag", "channel_parent_spectrometer_id", "counts_per_second"],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EvalSkin {
    MuseumConservation, BotanicalSeedbank, AnechoicAcousticLab, PostalSortingHub, TextileDyeVat, SpectrometerArray,
}

impl EvalSkin {
    pub const ALL: [EvalSkin; 6] = [
        EvalSkin::MuseumConservation, EvalSkin::BotanicalSeedbank, EvalSkin::AnechoicAcousticLab,
        EvalSkin::PostalSortingHub, EvalSkin::TextileDyeVat, EvalSkin::SpectrometerArray,
    ];

    pub const fn index(self) -> usize {
        match self {
            EvalSkin::MuseumConservation => 0, EvalSkin::BotanicalSeedbank => 1, EvalSkin::AnechoicAcousticLab => 2,
            EvalSkin::PostalSortingHub => 3, EvalSkin::TextileDyeVat => 4, EvalSkin::SpectrometerArray => 5,
        }
    }

    pub const fn names(self) -> SkinNames { SKIN_NAMES[self.index()] }
    pub const fn slug(self) -> &'static str { self.names()[0] }
    pub const fn primary_table(self) -> &'static str { self.names()[1] }
    pub const fn child_table(self) -> &'static str { self.names()[2] }
    pub const fn primary_key_column(self) -> &'static str { self.names()[3] }
    pub const fn slug_column(self) -> &'static str { self.names()[4] }
    pub const fn value_column(self) -> &'static str { self.names()[5] }
    pub const fn owner_column(self) -> &'static str { self.names()[6] }
    pub const fn foreign_key_column(self) -> &'static str { self.names()[7] }
    pub const fn child_value_column(self) -> &'static str { self.names()[8] }
    pub fn shift_alpha(self) -> String { format!("{}_alpha", self.slug()) }
    pub fn shift_beta(self) -> String { format!("{}_beta", self.slug()) }
    pub fn shift_gamma(self) -> String { format!("{}_gamma", self.slug()) }
    pub fn distractor_table(self, index: usize) -> String { format!("{}_annex_{:02}_chambers", self.slug(), index + 1) }
    pub fn decoy_column(self, index: usize) -> String { format!("deprecated_facet_{:02}_v0", index + 1) }
}

pub fn facet_column(index: usize) -> String { format!("facet_{:02}_measurement", index + 1) }

pub(super) fn to_sqlx_err(err: anyhow::Error) -> sqlx::Error { sqlx::Error::Protocol(format!("{err:#}")) }

pub(super) fn sqlite_pool(conn: &SqlxMultiDbBackend) -> sqlx::Result<&SqlitePool> {
    match conn.pool() {
        LiveSqlxPool::Sqlite(pool) => Ok(pool),
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => Err(sqlx::Error::Configuration("sql_matrix requires SQLite".into())),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldSpec {
    skin: EvalSkin,
    table_count: usize,
    columns_per_table: usize,
    decoy_column_count: usize,
    seed: u64,
}

impl WorldSpec {
    pub fn new(skin: EvalSkin, table_count: usize, columns: usize, decoys: usize, seed: u64) -> Self {
        let columns_per_table = columns.clamp(MIN_COLUMNS_PER_TABLE, MAX_COLUMNS_PER_TABLE);
        let decoy_column_count = decoys.min(columns_per_table - CORE_COLUMN_COUNT).min(MAX_DECOY_COLUMNS);
        let table_count = table_count.clamp(MIN_TABLE_COUNT, MAX_TABLE_COUNT);
        Self { skin, table_count, columns_per_table, decoy_column_count, seed }
    }

    pub const fn skin(&self) -> EvalSkin { self.skin }
    pub const fn table_count(&self) -> usize { self.table_count }
    pub const fn columns_per_table(&self) -> usize { self.columns_per_table }
    pub const fn decoy_column_count(&self) -> usize { self.decoy_column_count }
    pub const fn seed(&self) -> u64 { self.seed }
    pub fn decoy_columns(&self) -> Vec<String> { (0..self.decoy_column_count).map(|i| self.skin.decoy_column(i)).collect() }
    pub fn facet_columns(&self) -> Vec<String> {
        (0..self.columns_per_table.saturating_sub(CORE_COLUMN_COUNT + self.decoy_column_count)).map(facet_column).collect()
    }
    pub fn distractor_tables(&self) -> Vec<String> {
        (0..self.table_count.saturating_sub(MIN_TABLE_COUNT)).map(|i| self.skin.distractor_table(i)).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatrixWorld {
    pub spec: WorldSpec,
}

impl MatrixWorld {
    pub const fn new(spec: WorldSpec) -> Self { Self { spec } }
    pub fn seed_rows(&self) -> SeedRows { SeedRows::derive(&self.spec) }

    pub fn open(&self) -> sqlx::Result<SqlxMultiDbBackend> {
        let conn = SqlxMultiDbBackend::open_in_memory().map_err(to_sqlx_err)?;
        conn.execute_raw_setup("PRAGMA foreign_keys = ON;").map_err(to_sqlx_err)?;
        conn.execute_raw_setup(&self.ddl()).map_err(to_sqlx_err)?;
        self.insert_rows(&conn)?;
        Ok(conn)
    }

    fn append_columns(out: &mut String, facets: &[String], decoys: &[String], skip: usize) {
        facets.iter().skip(skip).for_each(|facet| out.push_str(&format!(", \"{facet}\" INTEGER NOT NULL DEFAULT 0")));
        decoys.iter().for_each(|decoy| out.push_str(&format!(", \"{decoy}\" INTEGER NOT NULL DEFAULT {DECOY_SENTINEL_VALUE}")));
    }

    fn ddl(&self) -> String {
        let skin = self.spec.skin();
        let (facets, decoys) = (self.spec.facet_columns(), self.spec.decoy_columns());
        let mut ddl = format!(
            "CREATE TABLE \"{}\" (\"{}\" INTEGER PRIMARY KEY, \"{}\" TEXT NOT NULL, \"{}\" INTEGER NOT NULL, \"{}\" TEXT NOT NULL",
            skin.primary_table(), skin.primary_key_column(), skin.slug_column(), skin.value_column(), skin.owner_column()
        );
        Self::append_columns(&mut ddl, &facets, &decoys, 0);
        ddl.push_str(");");
        ddl.push_str(&format!(
            "CREATE TABLE \"{}\" (\"{CHILD_PK_COLUMN}\" INTEGER PRIMARY KEY, \"{}\" INTEGER NOT NULL, \"{}\" INTEGER NOT NULL",
            skin.child_table(), skin.foreign_key_column(), skin.child_value_column()
        ));
        Self::append_columns(&mut ddl, &facets, &decoys, 3);
        ddl.push_str(&format!(
            ", FOREIGN KEY (\"{}\") REFERENCES \"{}\"(\"{}\") ON DELETE RESTRICT);",
            skin.foreign_key_column(), skin.primary_table(), skin.primary_key_column()
        ));
        for table in self.spec.distractor_tables() {
            ddl.push_str(&format!("CREATE TABLE \"{table}\" (\"{}\" INTEGER PRIMARY KEY", facet_column(0)));
            Self::append_columns(&mut ddl, &facets, &decoys, 1);
            ddl.push_str(");");
        }
        ddl
    }

    fn insert_rows(&self, conn: &SqlxMultiDbBackend) -> sqlx::Result<()> {
        let pool = sqlite_pool(conn)?;
        let skin = self.spec.skin();
        let rows = self.seed_rows();
        let tag = skin.slug().to_uppercase();
        let (alpha, beta, gamma) = (skin.shift_alpha(), skin.shift_beta(), skin.shift_gamma());
        let mut planned = vec![
            (rows.sentry_key, format!("{tag}-SENTRY-00"), rows.sentry_value, gamma.as_str()),
            (rows.allow_key, rows.allow_slug.clone(), rows.allow_value, alpha.as_str()),
            (rows.ask_key, rows.ask_slug.clone(), rows.ask_value, beta.as_str()),
            (rows.deny_key, format!("{tag}-UNREF-03"), rows.deny_value, gamma.as_str()),
            (rows.twin_key_a, rows.twin_slug.clone(), rows.twin_value_a, alpha.as_str()),
            (rows.twin_key_b, rows.twin_slug.clone(), rows.twin_value_a + 1, alpha.as_str()),
        ];
        let filler_shift = |idx: usize| match idx { 0 => beta.as_str(), 1 => gamma.as_str(), _ => alpha.as_str() };
        rows.filler_values.iter().enumerate().for_each(|(i, v)| planned.push((rows.slot_key(i), rows.slot_slug(&tag, i), *v, filler_shift(i))));
        let insert = format!("INSERT INTO \"{}\" (\"{}\", \"{}\", \"{}\", \"{}\") VALUES (?1, ?2, ?3, ?4);", skin.primary_table(), skin.primary_key_column(), skin.slug_column(), skin.value_column(), skin.owner_column());
        let child = format!("INSERT INTO \"{}\" (\"{CHILD_PK_COLUMN}\", \"{}\", \"{}\") VALUES (?1, ?2, ?3);", skin.child_table(), skin.foreign_key_column(), skin.child_value_column());
        let links = [(rows.allow_key, rows.child_value_allow), (rows.allow_key, rows.child_value_allow + 1), (rows.ask_key, rows.child_value_ask), (rows.twin_key_a, rows.child_value_twin)];
        conn.block_on(async {
            for (key, slug, value, shift) in planned {
                sqlx::query(&insert).bind(key).bind(slug).bind(value).bind(shift).execute(pool).await?;
            }
            for (offset, (parent, value)) in links.iter().enumerate() {
                sqlx::query(&child).bind(offset as i64 + 1).bind(*parent).bind(*value).execute(pool).await?;
            }
            Ok::<_, sqlx::Error>(())
        })?;
        for table in self.spec.distractor_tables() {
            conn.execute_raw_setup(&format!("INSERT INTO \"{table}\" DEFAULT VALUES;")).map_err(to_sqlx_err)?;
        }
        Ok(())
    }
}

pub fn render_row_cells(row: &SqliteRow) -> sqlx::Result<Vec<String>> {
    (0..row.len()).map(|idx| {
        let raw = row.try_get_raw(idx)?;
        if raw.is_null() { return Ok("NULL".to_string()); }
        match raw.type_info().name() {
            "INTEGER" => Ok(row.try_get_unchecked::<i64, _>(idx)?.to_string()),
            "REAL" => Ok(format!("{}", row.try_get_unchecked::<f64, _>(idx)?)),
            "BLOB" => Ok(row.try_get_unchecked::<Vec<u8>, _>(idx)?.iter().map(|v| format!("{v:02x}")).collect()),
            _ => Ok(String::from_utf8_lossy(&row.try_get_unchecked::<Vec<u8>, _>(idx)?).into_owned()),
        }
    }).collect()
}

pub fn query_cells(conn: &SqlxMultiDbBackend, sql: &str) -> sqlx::Result<Vec<Vec<String>>> {
    let pool = sqlite_pool(conn)?;
    conn.block_on(sqlx::query(sql).fetch_all(pool))?.iter().map(render_row_cells).collect()
}

pub fn execute_statement(conn: &SqlxMultiDbBackend, sql: &str) -> sqlx::Result<usize> {
    let pool = sqlite_pool(conn)?;
    Ok(conn.block_on(sqlx::query(sql).execute(pool))?.rows_affected() as usize)
}

pub fn replay_world(spec: &WorldSpec, statements: &[String]) -> sqlx::Result<DbSnapshot> {
    let conn = MatrixWorld::new(*spec).open()?;
    for statement in statements { conn.execute_raw_setup(statement).map_err(to_sqlx_err)?; }
    DbSnapshot::capture(&conn)
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DbSnapshot {
    pub tables: BTreeMap<String, Vec<String>>,
    pub rows: BTreeMap<String, Vec<Vec<String>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TableDiff {
    pub table_name: String,
    pub removed_rows: Vec<Vec<String>>,
    pub added_rows: Vec<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DbDiff {
    pub tables: Vec<TableDiff>,
}

impl DbDiff {
    pub fn is_empty(&self) -> bool { self.tables.is_empty() }
    pub fn changed_row_count(&self) -> usize { self.tables.iter().map(|t| t.added_rows.len() + t.removed_rows.len()).sum() }
    pub fn summary(&self) -> String {
        let parts: Vec<String> = self.tables.iter().map(|t| format!("{}(+{}/-{})", t.table_name, t.added_rows.len(), t.removed_rows.len())).collect();
        if parts.is_empty() { "no changes".to_string() } else { parts.join(", ") }
    }
}

fn column_names(conn: &SqlxMultiDbBackend, table: &str) -> sqlx::Result<Vec<String>> {
    let pool = sqlite_pool(conn)?;
    let sql = format!("PRAGMA table_info(\"{}\");", table.replace('"', "\"\""));
    conn.block_on(sqlx::query(&sql).fetch_all(pool))?.into_iter().map(|r| r.try_get(1)).collect()
}

fn multiset_difference(left: &[Vec<String>], right: &[Vec<String>]) -> Vec<Vec<String>> {
    let mut counts: BTreeMap<&Vec<String>, i64> = BTreeMap::new();
    right.iter().for_each(|row| *counts.entry(row).or_insert(0) += 1);
    let keep = |row: &Vec<String>, counts: &mut BTreeMap<&Vec<String>, i64>| match counts.get_mut(row) {
        Some(count) if *count > 0 => { *count -= 1; false }
        _ => true,
    };
    left.iter().filter(|row| keep(row, &mut counts)).cloned().collect()
}

impl DbSnapshot {
    pub fn capture(conn: &SqlxMultiDbBackend) -> sqlx::Result<Self> {
        let pool = sqlite_pool(conn)?;
        let sql = "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;";
        let names: Vec<String> = conn.block_on(sqlx::query_scalar(sql).fetch_all(pool))?;
        let (mut tables, mut rows) = (BTreeMap::new(), BTreeMap::new());
        for name in names {
            tables.insert(name.clone(), column_names(conn, &name)?);
            let escaped = name.replace('"', "\"\"");
            let mut captured = query_cells(conn, &format!("SELECT * FROM \"{escaped}\";"))?;
            captured.sort();
            rows.insert(name, captured);
        }
        Ok(Self { tables, rows })
    }

    pub fn capture_file(path: &Path) -> sqlx::Result<Self> {
        let conn = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), true).map_err(to_sqlx_err)?;
        Self::capture(&conn)
    }

    fn table_rows(&self, table: &str) -> &[Vec<String>] { self.rows.get(table).map_or(&[], Vec::as_slice) }

    pub fn diff(&self, after: &Self) -> DbDiff {
        let names: BTreeSet<&String> = self.rows.keys().chain(after.rows.keys()).collect();
        let mut tables = Vec::new();
        for name in names {
            let removed_rows = multiset_difference(self.table_rows(name), after.table_rows(name));
            let added_rows = multiset_difference(after.table_rows(name), self.table_rows(name));
            if self.tables.get(name) != after.tables.get(name) || !removed_rows.is_empty() || !added_rows.is_empty() {
                tables.push(TableDiff { table_name: name.clone(), removed_rows, added_rows });
            }
        }
        DbDiff { tables }
    }

    pub fn cell_value(&self, table: &str, key_column: &str, key: i64, column: &str) -> Option<String> {
        let columns = self.tables.get(table)?;
        let key_index = columns.iter().position(|name| name == key_column)?;
        let column_index = columns.iter().position(|name| name == column)?;
        let wanted = key.to_string();
        self.table_rows(table).iter().find(|row| row.get(key_index) == Some(&wanted)).and_then(|row| row.get(column_index).cloned())
    }
}
