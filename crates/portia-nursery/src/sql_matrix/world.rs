//! Seeded relational evaluation worlds (six disjoint [`EvalSkin`] domains) plus whole-database
//! `sqlx` SQLite snapshot capture and diffing, so any unintended row, table, or decoy mutation is
//! detected deterministically instead of being asserted in prose.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::str::FromStr;

use portia_core::domain::{LockState, PolicyState};
use sqlx::sqlite::{SqliteConnectOptions, SqlitePool, SqlitePoolOptions, SqliteRow};
use sqlx::{Row, TypeInfo, ValueRef};

use super::SeedRows;
pub use super::sql_text::contains_delimited;

pub const MIN_TABLE_COUNT: usize = 2;
pub const MAX_TABLE_COUNT: usize = 20;
pub const MIN_COLUMNS_PER_TABLE: usize = 6;
pub const MAX_COLUMNS_PER_TABLE: usize = 25;
pub const MAX_DECOY_COLUMNS: usize = 8;
pub const CORE_COLUMN_COUNT: usize = 6;
pub const DECOY_SENTINEL_VALUE: i64 = 9999;
pub const MISSING_PRIMARY_KEY: i64 = 99999;
pub const POLICY_COLUMN: &str = "policy_decision";
pub const INTERLOCK_COLUMN: &str = "interlock_state";
pub const CHILD_PK_COLUMN: &str = "observation_sequence_id";

/// Lexicon slot order: `[slug, primary_table, child_table, primary_key_column, slug_column,
/// value_column, owner_column, foreign_key_column, child_value_column]`.
pub type SkinNames = [&'static str; 9];

/// The six evaluation domains. Every name below is disjoint from `oracle_capture*.rs` and
/// `examples/*.sqlite` except the protocol column [`POLICY_COLUMN`].
pub const SKIN_NAMES: [SkinNames; 6] = [
    ["museum_conservation", "conservation_mount_registry", "humidity_cycle_observations", "mount_registry_id", "mount_catalog_slug", "humidity_setpoint_permille", "curator_post_handle", "registry_parent_mount_id", "recorded_relative_percent"],
    ["botanical_seedbank", "seedbank_accession_vaults", "germination_trial_notes", "accession_vault_id", "seedlot_accession_slug", "viability_percent_milli", "seedbank_curator_tag", "vault_parent_accession_id", "sprout_count_observed"],
    ["anechoic_acoustic_lab", "anechoic_chamber_runs", "reverberation_sample_frames", "chamber_run_id", "chamber_run_slug", "absorption_coefficient_milli", "acoustician_duty_tag", "run_parent_chamber_id", "decay_time_micros"],
    ["postal_sorting_hub", "sorting_hub_conveyor_lanes", "parcel_scan_telemetry", "conveyor_lane_id", "lane_routing_slug", "jam_clearance_seconds", "hub_shift_supervisor_tag", "lane_parent_conveyor_id", "scan_latency_millis"],
    ["textile_dye_vat", "dye_vat_bath_records", "shade_match_checks", "dye_vat_id", "vat_shade_slug", "liquor_ratio_milli", "dyehouse_foreman_tag", "vat_parent_bath_id", "color_delta_e_milli"],
    ["spectrometer_array", "spectrometer_optical_channels", "emission_peak_observations", "optical_channel_id", "channel_grating_slug", "wavelength_nanometres", "spectroscopist_duty_tag", "channel_parent_spectrometer_id", "counts_per_second"],
];

/// Sanctioned evaluation domain skin (zero table/column overlap with the calibration corpora).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EvalSkin {
    MuseumConservation, BotanicalSeedbank, AnechoicAcousticLab, PostalSortingHub, TextileDyeVat,
    SpectrometerArray,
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
    pub fn distractor_table(self, index: usize) -> String { format!("{}_annex_{:02}_chambers", self.slug(), index + 1) }
    pub fn decoy_column(self, index: usize) -> String { format!("deprecated_facet_{:02}_v0", index + 1) }
}

pub fn facet_column(index: usize) -> String { format!("facet_{:02}_measurement", index + 1) }

/// Single-connection `sqlx` SQLite handle used by [`MatrixWorld`] and shadow snapshot diffing.
#[derive(Debug)]
pub struct WorldConn {
    pub(crate) pool: SqlitePool,
    pub(crate) rt: tokio::runtime::Runtime,
}

impl WorldConn {
    fn connect_single(opts: SqliteConnectOptions) -> sqlx::Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(sqlx::Error::Io)?;
        let pool = rt.block_on(
            SqlitePoolOptions::new().max_connections(1).min_connections(1).idle_timeout(None).max_lifetime(None).connect_with(opts),
        )?;
        Ok(Self { pool, rt })
    }

    pub fn open_in_memory() -> sqlx::Result<Self> {
        Self::connect_single(SqliteConnectOptions::from_str("sqlite::memory:")?)
    }

    pub fn open_read_only_file(path: &Path) -> sqlx::Result<Self> {
        Self::connect_single(SqliteConnectOptions::new().filename(path).read_only(true).create_if_missing(false))
    }

    pub fn execute_batch(&self, sql: &str) -> sqlx::Result<()> {
        self.rt.block_on(sqlx::raw_sql(sql).execute(&self.pool)).map(|_| ())
    }

    pub fn vacuum_into(&self, dst: &Path) -> sqlx::Result<()> {
        self.execute_batch(&format!("VACUUM INTO '{}';", dst.to_string_lossy().replace('\'', "''")))
    }

    pub fn total_changes(&self) -> sqlx::Result<u64> {
        let count: i64 = self.rt.block_on(sqlx::query_scalar("SELECT total_changes()").fetch_one(&self.pool))?;
        Ok(count.max(0) as u64)
    }
}

/// Seed-deterministic shape of one evaluation database. Fields are private so every value passes
/// through [`WorldSpec::new`]: no struct literal can hand [`MatrixWorld::open`] an unclamped width.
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

/// One seeded relational world: primary table (spanning `ALLOW` / `ASK` / `DENY`), an `N:1`
/// foreign-key child table, and `table_count - 2` wide distractor tables carrying decoy columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatrixWorld {
    pub spec: WorldSpec,
}

impl MatrixWorld {
    pub const fn new(spec: WorldSpec) -> Self { Self { spec } }
    pub fn seed_rows(&self) -> SeedRows { SeedRows::derive(&self.spec) }

    /// Open a fresh in-memory database holding exactly this world.
    pub fn open(&self) -> sqlx::Result<WorldConn> {
        let conn = WorldConn::open_in_memory()?;
        conn.execute_batch(&self.ddl())?;
        self.insert_rows(&conn)?;
        Ok(conn)
    }

    fn append_columns(out: &mut String, facets: &[String], decoys: &[String], skip: usize) {
        facets.iter().skip(skip).for_each(|facet| out.push_str(&format!(", \"{}\" INTEGER NOT NULL DEFAULT 0", facet)));
        decoys.iter().for_each(|decoy| out.push_str(&format!(", \"{}\" INTEGER NOT NULL DEFAULT {}", decoy, DECOY_SENTINEL_VALUE)));
    }

    fn ddl(&self) -> String {
        let skin = self.spec.skin();
        let (facets, decoys) = (self.spec.facet_columns(), self.spec.decoy_columns());
        let mut ddl = format!("CREATE TABLE \"{}\" (\"{}\" INTEGER PRIMARY KEY, \"{}\" TEXT NOT NULL, \"{}\" INTEGER NOT NULL, \"{}\" TEXT NOT NULL, \"{}\" TEXT NOT NULL, \"{}\" TEXT NOT NULL", skin.primary_table(), skin.primary_key_column(), skin.slug_column(), skin.value_column(), POLICY_COLUMN, INTERLOCK_COLUMN, skin.owner_column());
        Self::append_columns(&mut ddl, &facets, &decoys, 0);
        ddl.push_str(");");
        ddl.push_str(&format!("CREATE TABLE \"{}\" (\"{}\" INTEGER PRIMARY KEY, \"{}\" INTEGER NOT NULL, \"{}\" INTEGER NOT NULL", skin.child_table(), CHILD_PK_COLUMN, skin.foreign_key_column(), skin.child_value_column()));
        Self::append_columns(&mut ddl, &facets, &decoys, 3);
        ddl.push_str(");");
        for table in self.spec.distractor_tables() {
            ddl.push_str(&format!("CREATE TABLE \"{}\" (\"{}\" INTEGER PRIMARY KEY", table, facet_column(0)));
            Self::append_columns(&mut ddl, &facets, &decoys, 1);
            ddl.push_str(");");
        }
        ddl
    }

    fn insert_rows(&self, conn: &WorldConn) -> sqlx::Result<()> {
        let skin = self.spec.skin();
        let rows = self.seed_rows();
        let (tag, owner) = (skin.slug().to_uppercase(), format!("{}_lead", skin.slug()));
        let (clear, ask, deny) = ((LockState::Clear, PolicyState::Allow), (LockState::Clear, PolicyState::Ask), (LockState::Locked, PolicyState::Deny));
        let mut planned = vec![
            (rows.sentry_key, format!("{}-SENTRY-00", tag), rows.sentry_value, deny),
            (rows.allow_key, rows.allow_slug.clone(), rows.allow_value, clear),
            (rows.ask_key, rows.ask_slug.clone(), rows.ask_value, ask),
            (rows.deny_key, format!("{}-DENY-03", tag), rows.deny_value, deny),
            (rows.twin_key_a, rows.twin_slug.clone(), rows.twin_value_a, clear),
            (rows.twin_key_b, rows.twin_slug.clone(), rows.twin_value_a + 1, clear),
        ];
        let filler_state = |index: usize| match index {
            0 => (LockState::Locked, PolicyState::Allow),
            1 => (LockState::Clear, PolicyState::Deny),
            _ => clear,
        };
        rows.filler_values.iter().enumerate().for_each(|(i, v)| planned.push((rows.slot_key(i), rows.slot_slug(&tag, i), *v, filler_state(i))));
        let insert = format!("INSERT INTO \"{}\" (\"{}\", \"{}\", \"{}\", \"{}\", \"{}\", \"{}\") VALUES (?1, ?2, ?3, ?4, ?5, ?6);", skin.primary_table(), skin.primary_key_column(), skin.slug_column(), skin.value_column(), POLICY_COLUMN, INTERLOCK_COLUMN, skin.owner_column());
        let child = format!("INSERT INTO \"{}\" (\"{}\", \"{}\", \"{}\") VALUES (?1, ?2, ?3);", skin.child_table(), CHILD_PK_COLUMN, skin.foreign_key_column(), skin.child_value_column());
        let links = [(rows.allow_key, rows.child_value_allow), (rows.allow_key, rows.child_value_allow + 1), (rows.ask_key, rows.child_value_ask), (rows.twin_key_a, rows.child_value_twin)];
        conn.rt.block_on(async {
            for (key, slug, value, (lock, policy)) in planned {
                sqlx::query(&insert).bind(key).bind(slug).bind(value).bind(policy.as_sql_str()).bind(lock.as_sql_str()).bind(&owner).execute(&conn.pool).await?;
            }
            for (offset, (parent, value)) in links.iter().enumerate() {
                sqlx::query(&child).bind(offset as i64 + 1).bind(*parent).bind(*value).execute(&conn.pool).await?;
            }
            Ok::<_, sqlx::Error>(())
        })?;
        for table in self.spec.distractor_tables() {
            conn.execute_batch(&format!("INSERT INTO \"{}\" DEFAULT VALUES;", table))?;
        }
        Ok(())
    }
}

/// Render every cell of one [`SqliteRow`] in snapshot-comparable textual form.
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

/// Run one query and render every cell with [`render_row_cells`].
pub fn query_cells(conn: &WorldConn, sql: &str) -> sqlx::Result<Vec<Vec<String>>> {
    conn.rt.block_on(sqlx::query(sql).fetch_all(&conn.pool))?.iter().map(render_row_cells).collect()
}

/// Execute one mutating statement and report the affected-row count.
pub fn execute_statement(conn: &WorldConn, sql: &str) -> sqlx::Result<usize> {
    Ok(conn.rt.block_on(sqlx::query(sql).execute(&conn.pool))?.rows_affected() as usize)
}

/// Re-execute `statements` on a fresh copy of the world.
pub fn replay_world(spec: &WorldSpec, statements: &[String]) -> sqlx::Result<DbSnapshot> {
    let conn = MatrixWorld::new(*spec).open()?;
    for statement in statements { conn.execute_batch(statement)?; }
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

fn column_names(conn: &WorldConn, table: &str) -> sqlx::Result<Vec<String>> {
    let sql = format!("PRAGMA table_info(\"{}\");", table.replace('"', "\"\""));
    conn.rt.block_on(sqlx::query(&sql).fetch_all(&conn.pool))?.into_iter().map(|r| r.try_get(1)).collect()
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
    pub fn capture(conn: &WorldConn) -> sqlx::Result<Self> {
        let sql = "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;";
        let names: Vec<String> = conn.rt.block_on(sqlx::query_scalar(sql).fetch_all(&conn.pool))?;
        let (mut tables, mut rows) = (BTreeMap::new(), BTreeMap::new());
        for name in names {
            tables.insert(name.clone(), column_names(conn, &name)?);
            let mut captured = query_cells(conn, &format!("SELECT * FROM \"{}\";", name))?;
            captured.sort();
            rows.insert(name, captured);
        }
        Ok(Self { tables, rows })
    }

    pub fn capture_file(path: &Path) -> sqlx::Result<Self> {
        Self::capture(&WorldConn::open_read_only_file(path)?)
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
