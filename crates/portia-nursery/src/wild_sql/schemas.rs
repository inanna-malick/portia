//! Authentic messy real-world SQLite schemas and deterministic seed fixtures for `wild_sql`:
//! 1. Composite primary key + `WITHOUT ROWID` (`warehouse_bin_allocations` + `bin_audit_tickets`).
//! 2. SQL reserved-keyword and space-separated columns (`"order"`, `"group"`, `"user"`, `"check"`, `"limit"`).
//! 3. Nullable `REAL` offsets, negative `REAL` drifts (`-3.75`), and empty subgroups (`sensor_calibrations`).
//! 4. Three-table star/chain join with `ON DELETE RESTRICT` (`customers` <- `invoices` <- `invoice_line_items`).

use portia_sql::{EngineError, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};

/// The four messy real-world SQLite schema archetypes evaluated by `wild_sql`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WildSqlSchemaKind {
    /// `warehouse_bin_allocations(..., PRIMARY KEY (aisle_code, rack_slot)) WITHOUT ROWID`
    /// paired with composite foreign-key child table `bin_audit_tickets`.
    CompositeWithoutRowid,
    /// `dispatch_queue_entries` with ANSI double-quoted reserved-keyword columns
    /// (`"order"`, `"group"`, `"user"`, `"check"`, `"limit"`) and `"Unit Cost (USD)"`.
    ReservedKeywordQuoting,
    /// `sensor_calibrations` with `NULL` offsets, negative `REAL` drifts (`-3.75`), and
    /// `0`-row filtered station subgroups requiring `COALESCE` / `IS NULL`.
    NullableRealCalibrations,
    /// 3-table `customers` <- `invoices` <- `invoice_line_items` schema with `ON DELETE RESTRICT`
    /// at both foreign-key hops, an unbilled customer, and an empty void-draft invoice.
    StarJoinRestrictInvoices,
}

impl WildSqlSchemaKind {
    pub const ALL: [WildSqlSchemaKind; 4] = [
        WildSqlSchemaKind::CompositeWithoutRowid,
        WildSqlSchemaKind::ReservedKeywordQuoting,
        WildSqlSchemaKind::NullableRealCalibrations,
        WildSqlSchemaKind::StarJoinRestrictInvoices,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            WildSqlSchemaKind::CompositeWithoutRowid => "composite_without_rowid",
            WildSqlSchemaKind::ReservedKeywordQuoting => "reserved_keyword_quoting",
            WildSqlSchemaKind::NullableRealCalibrations => "nullable_real_calibrations",
            WildSqlSchemaKind::StarJoinRestrictInvoices => "star_join_restrict_invoices",
        }
    }

    /// Canonical `CREATE TABLE` DDL statements for this messy schema archetype.
    pub const fn ddl_sql(self) -> &'static str {
        match self {
            WildSqlSchemaKind::CompositeWithoutRowid => {
                "CREATE TABLE warehouse_bin_allocations (
                    aisle_code TEXT NOT NULL,
                    rack_slot INTEGER NOT NULL,
                    sku_ref TEXT NOT NULL,
                    qty_on_hand INTEGER NOT NULL CHECK (qty_on_hand >= 0),
                    zone_temp_class TEXT NOT NULL,
                    PRIMARY KEY (aisle_code, rack_slot)
                ) WITHOUT ROWID;
                CREATE TABLE bin_audit_tickets (
                    ticket_id INTEGER PRIMARY KEY,
                    aisle_code TEXT NOT NULL,
                    rack_slot INTEGER NOT NULL,
                    counted_qty INTEGER NOT NULL,
                    FOREIGN KEY (aisle_code, rack_slot)
                        REFERENCES warehouse_bin_allocations (aisle_code, rack_slot)
                        ON DELETE RESTRICT
                );"
            }
            WildSqlSchemaKind::ReservedKeywordQuoting => {
                "CREATE TABLE dispatch_queue_entries (
                    entry_id INTEGER PRIMARY KEY,
                    \"order\" INTEGER NOT NULL,
                    \"group\" TEXT NOT NULL,
                    \"user\" TEXT NOT NULL,
                    \"check\" TEXT NOT NULL,
                    \"limit\" INTEGER NOT NULL CHECK (\"limit\" > 0),
                    \"Unit Cost (USD)\" INTEGER NOT NULL
                );"
            }
            WildSqlSchemaKind::NullableRealCalibrations => {
                "CREATE TABLE sensor_calibrations (
                    sensor_id INTEGER PRIMARY KEY,
                    station_tag TEXT NOT NULL,
                    bay_label TEXT NOT NULL,
                    zero_offset_mv REAL NULL,
                    drift_mv REAL NOT NULL,
                    last_calibrated_at TEXT NULL
                );"
            }
            WildSqlSchemaKind::StarJoinRestrictInvoices => {
                "CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    account_code TEXT NOT NULL UNIQUE,
                    tier_name TEXT NOT NULL
                );
                CREATE TABLE invoices (
                    invoice_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    invoice_status TEXT NOT NULL,
                    issued_on TEXT NOT NULL,
                    FOREIGN KEY (customer_id)
                        REFERENCES customers (customer_id)
                        ON DELETE RESTRICT
                );
                CREATE TABLE invoice_line_items (
                    line_id INTEGER PRIMARY KEY,
                    invoice_id INTEGER NOT NULL,
                    sku_code TEXT NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    unit_cents INTEGER NOT NULL CHECK (unit_cents >= 0),
                    FOREIGN KEY (invoice_id)
                        REFERENCES invoices (invoice_id)
                        ON DELETE RESTRICT
                );"
            }
        }
    }

    /// Deterministic seed `INSERT` statements populating edge cases for each schema.
    pub const fn seed_sql(self) -> &'static str {
        match self {
            WildSqlSchemaKind::CompositeWithoutRowid => {
                "INSERT INTO warehouse_bin_allocations (aisle_code, rack_slot, sku_ref, qty_on_hand, zone_temp_class) VALUES
                    ('A-01', 1, 'SKU-BOLT-M8', 120, 'AMBIENT'),
                    ('A-01', 2, 'SKU-GASKET-12', 45, 'CHILLED'),
                    ('A-01', 3, 'SKU-VALVE-90', 0, 'AMBIENT'),
                    ('B-02', 1, 'SKU-BOLT-M8', 80, 'AMBIENT'),
                    ('B-02', 2, 'SKU-SEAL-04', 15, 'FROZEN');
                INSERT INTO bin_audit_tickets (ticket_id, aisle_code, rack_slot, counted_qty) VALUES
                    (101, 'A-01', 1, 118),
                    (102, 'A-01', 2, 45),
                    (103, 'B-02', 1, 83);"
            }
            WildSqlSchemaKind::ReservedKeywordQuoting => {
                "INSERT INTO dispatch_queue_entries (entry_id, \"order\", \"group\", \"user\", \"check\", \"limit\", \"Unit Cost (USD)\") VALUES
                    (1, 30, 'batch_west', 'ops_ada', 'PASSED', 120, 15),
                    (2, 10, 'batch_west', 'ops_lin', 'PENDING', 200, 25),
                    (3, 20, 'batch_east', 'ops_ada', 'PASSED', 80, 40),
                    (4, 40, 'batch_east', 'ops_ken', 'PASSED', 150, 10),
                    (5, 15, 'batch_west', 'ops_ken', 'PASSED', 60, 30);"
            }
            WildSqlSchemaKind::NullableRealCalibrations => {
                "INSERT INTO sensor_calibrations (sensor_id, station_tag, bay_label, zero_offset_mv, drift_mv, last_calibrated_at) VALUES
                    (1, 'STATION_NORTH', 'BAY_1', 1.25, -0.5, '2026-01-10T09:00:00Z'),
                    (2, 'STATION_NORTH', 'BAY_2', NULL, -3.75, NULL),
                    (3, 'STATION_SOUTH', 'BAY_1', -0.25, -1.25, '2026-02-04T14:30:00Z'),
                    (4, 'STATION_SOUTH', 'BAY_2', NULL, 2.25, '2026-02-18T11:15:00Z'),
                    (5, 'STATION_NORTH', 'BAY_3', 0.0, 0.75, '2026-03-01T08:00:00Z');"
            }
            WildSqlSchemaKind::StarJoinRestrictInvoices => {
                "INSERT INTO customers (customer_id, account_code, tier_name) VALUES
                    (1, 'ACCT-APEX', 'ENTERPRISE'),
                    (2, 'ACCT-BEACON', 'GROWTH'),
                    (3, 'ACCT-CREST', 'ENTERPRISE'),
                    (4, 'ACCT-DELTA', 'STARTER');
                INSERT INTO invoices (invoice_id, customer_id, invoice_status, issued_on) VALUES
                    (201, 1, 'OPEN', '2026-02-01'),
                    (202, 1, 'PAID', '2026-01-15'),
                    (203, 2, 'OPEN', '2026-02-10'),
                    (204, 3, 'VOID_DRAFT', '2026-02-12');
                INSERT INTO invoice_line_items (line_id, invoice_id, sku_code, quantity, unit_cents) VALUES
                    (301, 201, 'LIC-CORE', 3, 5000),
                    (302, 201, 'SUP-24X7', 1, 2500),
                    (303, 202, 'LIC-CORE', 2, 5000),
                    (304, 203, 'LIC-EDGE', 4, 1800),
                    (305, 203, 'ONBOARD', 1, 3000);"
            }
        }
    }

    /// Materialize a fresh in-memory SQLite backend with `PRAGMA foreign_keys = ON;`, DDL, and seed rows.
    pub fn open_seeded_backend(self) -> Result<SqlxMultiDbBackend, EngineError> {
        let conn = SqlxMultiDbBackend::open_in_memory()?;
        conn.execute_raw_setup("PRAGMA foreign_keys = ON;")?;
        conn.execute_raw_setup(self.ddl_sql())?;
        conn.execute_raw_setup(self.seed_sql())?;
        Ok(conn)
    }
}
