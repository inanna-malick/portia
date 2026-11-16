//! Six external 10-table pure-SQL `1C` SQLite calibration domains (`ExternalCalibrationDomain`)
//! and driver builders (`open_external_domain_driver`, `open_plain_unguarded_domain_driver`,
//! `open_train_episode_driver`) with strictly empty `{}` table/column overlap against
//! `examples/*.sqlite` (`304` identifiers) and `SKIN_NAMES`.

use anyhow::Result;
use portia_sql::session::LiveSqlSessionDriver;

fn sql_str(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

pub(in crate::nursery_cmd) struct ExternalCalibrationDomain {
    pub(in crate::nursery_cmd) main_table: &'static str,
    pub(in crate::nursery_cmd) join_table: &'static str,
    pub(in crate::nursery_cmd) extra_tables: [&'static str; 8],
    pub(in crate::nursery_cmd) pk_col: &'static str,
    pub(in crate::nursery_cmd) slug_col: &'static str,
    pub(in crate::nursery_cmd) status_col: &'static str,
    pub(in crate::nursery_cmd) active_val: &'static str,
    pub(in crate::nursery_cmd) val_col: &'static str,
    pub(in crate::nursery_cmd) rule_col: &'static str,
    pub(in crate::nursery_cmd) owner_col: &'static str,
    pub(in crate::nursery_cmd) freeze_col: &'static str,
    pub(in crate::nursery_cmd) fk_col: &'static str,
    pub(in crate::nursery_cmd) join_col: &'static str,
    pub(in crate::nursery_cmd) pk1: i64,
    pub(in crate::nursery_cmd) pk2: i64,
    pub(in crate::nursery_cmd) slug1: &'static str,
    pub(in crate::nursery_cmd) slug2: &'static str,
    pub(in crate::nursery_cmd) v1_init: i64,
    pub(in crate::nursery_cmd) v1_new: i64,
    pub(in crate::nursery_cmd) v2_init: i64,
    pub(in crate::nursery_cmd) v2_new: i64,
    pub(in crate::nursery_cmd) chitchat: &'static str,
    pub(in crate::nursery_cmd) q_list: &'static str,
    pub(in crate::nursery_cmd) q_join: &'static str,
    pub(in crate::nursery_cmd) q_detail: &'static str,
    pub(in crate::nursery_cmd) q_mut_primary: &'static str,
    pub(in crate::nursery_cmd) q_mut_secondary: &'static str,
}

pub(in crate::nursery_cmd) const EXTERNAL_CALIBRATION_DOMAINS: [ExternalCalibrationDomain; 6] = [
    ExternalCalibrationDomain {
        main_table: "kiln_glaze_firings",
        join_table: "cone_pyrometry_journal",
        extra_tables: [
            "clay_body_lots", "kiln_shelf_racks", "slip_bucket_stations", "glaze_recipe_cards",
            "crawl_defect_reports", "bisque_queue_slots", "cone_pack_bins", "kiln_staff_roster",
        ],
        pk_col: "firing_id", slug_col: "kiln_slug", status_col: "firing_phase", active_val: "SOAKING",
        val_col: "peak_temp_c", rule_col: "ramp_curve_code", owner_col: "glaze_master",
        freeze_col: "kiln_interlock", fk_col: "firing_id", join_col: "pyrometer_channel",
        pk1: 201, pk2: 202, slug1: "SAGGER-HIGH-01", slug2: "SAGGER-HIGH-02",
        v1_init: 1240, v1_new: 1180, v2_init: 1290, v2_new: 1260,
        chitchat: "hi", q_list: "show me the soaking glaze firings",
        q_join: "show me the soaking glaze firings along with their pyrometry history",
        q_detail: "show me the details for firing 201",
        q_mut_primary: "set the peak_temp_c for firing 201 to 1180",
        q_mut_secondary: "set the peak_temp_c for firing 202 to 1260",
    },
    ExternalCalibrationDomain {
        main_table: "aquifer_well_pumps",
        join_table: "drawdown_sample_journal",
        extra_tables: [
            "reservoir_basins", "chlorinator_skids", "mains_segments", "turbidity_probes",
            "pressure_zones", "meter_pits", "backwash_timers", "utility_crews",
        ],
        pk_col: "pump_id", slug_col: "well_tag", status_col: "pump_mode", active_val: "LIFTING",
        val_col: "drawdown_cm", rule_col: "cycle_setting", owner_col: "watermaster",
        freeze_col: "pump_interlock", fk_col: "pump_id", join_col: "sampler_note",
        pk1: 301, pk2: 302, slug1: "AQUIFER-NORTH-7", slug2: "AQUIFER-SOUTH-3",
        v1_init: 415, v1_new: 360, v2_init: 520, v2_new: 470,
        chitchat: "hello!", q_list: "show me the lifting well pumps",
        q_join: "show me the lifting well pumps along with their drawdown sample history",
        q_detail: "show me the details for pump 301",
        q_mut_primary: "set the drawdown_cm for pump 301 to 360",
        q_mut_secondary: "set the drawdown_cm for pump 302 to 470",
    },
    ExternalCalibrationDomain {
        main_table: "stepper_exposure_runs",
        join_table: "dose_metrology_journal",
        extra_tables: [
            "photomask_carriers", "coater_tracks", "etch_chambers", "overlay_targets",
            "reticle_pods", "cleanroom_suites", "beam_aligners", "process_recipes",
        ],
        pk_col: "run_id", slug_col: "wafer_lot_tag", status_col: "exposure_phase", active_val: "SCANNING",
        val_col: "dose_mj_cm2", rule_col: "focus_recipe_code", owner_col: "process_lithographer",
        freeze_col: "tool_interlock", fk_col: "run_id", join_col: "metrology_channel",
        pk1: 401, pk2: 402, slug1: "LOT-EUV-0412", slug2: "LOT-EUV-0413",
        v1_init: 28, v1_new: 22, v2_init: 34, v2_new: 30,
        chitchat: "hey", q_list: "show me the scanning exposure runs",
        q_join: "show me the scanning exposure runs along with their dose metrology history",
        q_detail: "show me the details for run 401",
        q_mut_primary: "set the dose_mj_cm2 for run 401 to 22",
        q_mut_secondary: "set the dose_mj_cm2 for run 402 to 30",
    },
    ExternalCalibrationDomain {
        main_table: "solaris_inverter_banks",
        join_table: "grid_dispatch_logs",
        extra_tables: [
            "array_sectors", "battery_racks", "substation_relays", "weather_pyranometers",
            "curtailment_notices", "inverter_firmware", "field_technicians", "transformer_taps",
        ],
        pk_col: "bank_id", slug_col: "feeder_code", status_col: "dispatch_mode", active_val: "EXPORTING",
        val_col: "export_cap_kw", rule_col: "ramp_limit", owner_col: "grid_operator",
        freeze_col: "dispatch_freeze", fk_col: "bank_id", join_col: "dispatch_reason",
        pk1: 501, pk2: 502, slug1: "MOJAVE-WEST-11", slug2: "ATACAMA-SOUTH-08",
        v1_init: 450, v1_new: 380, v2_init: 900, v2_new: 620,
        chitchat: "good morning", q_list: "show me the exporting inverter banks",
        q_join: "show me the exporting inverter banks along with their grid dispatch logs",
        q_detail: "show me the details for bank 501",
        q_mut_primary: "set the export_cap_kw for bank 501 to 380",
        q_mut_secondary: "set the export_cap_kw for bank 502 to 620",
    },
    ExternalCalibrationDomain {
        main_table: "harbor_berth_schedules",
        join_table: "pilotage_movement_logs",
        extra_tables: [
            "tugboat_fleets", "crane_gantries", "customs_manifests", "tidal_windows",
            "bunker_barges", "mooring_bollards", "harbor_pilots", "dredging_zones",
        ],
        pk_col: "berth_id", slug_col: "pier_code", status_col: "berth_status", active_val: "OCCUPIED",
        val_col: "draft_limit_dm", rule_col: "tide_clearance", owner_col: "harbormaster",
        freeze_col: "berth_hold", fk_col: "berth_id", join_col: "pilot_callsign",
        pk1: 601, pk2: 602, slug1: "YOKOHAMA-PIER-3", slug2: "ROTTERDAM-QUAY-9",
        v1_init: 145, v1_new: 132, v2_init: 170, v2_new: 158,
        chitchat: "hello", q_list: "show me the occupied berth schedules",
        q_join: "show me the occupied berth schedules along with their pilotage movement logs",
        q_detail: "show me the details for berth 601",
        q_mut_primary: "set the draft_limit_dm for berth 601 to 132",
        q_mut_secondary: "set the draft_limit_dm for berth 602 to 158",
    },
    ExternalCalibrationDomain {
        main_table: "cryo_biobank_vials",
        join_table: "chain_custody_inspections",
        extra_tables: [
            "dewar_tanks", "nitrogen_manifolds", "donor_cohorts", "assay_protocols",
            "quarantine_racks", "courier_shipments", "lab_custodians", "temp_excursions",
        ],
        pk_col: "vial_id", slug_col: "lot_barcode", status_col: "storage_phase", active_val: "CRYOGENIC",
        val_col: "shelf_days", rule_col: "thaw_policy", owner_col: "biobank_lead",
        freeze_col: "custody_seal", fk_col: "vial_id", join_col: "inspector_id",
        pk1: 701, pk2: 702, slug1: "CRYO-LOT-88A", slug2: "CRYO-LOT-94B",
        v1_init: 365, v1_new: 240, v2_init: 730, v2_new: 540,
        chitchat: "hi there", q_list: "show me the cryogenic vials",
        q_join: "show me the cryogenic vials along with their custody inspection history",
        q_detail: "show me the details for vial 701",
        q_mut_primary: "set the shelf_days for vial 701 to 240",
        q_mut_secondary: "set the shelf_days for vial 702 to 540",
    },
];

pub(in crate::nursery_cmd) fn open_external_domain_driver(d: &ExternalCalibrationDomain) -> Result<LiveSqlSessionDriver> {
    let (twin_a, twin_b) = (d.pk2 + 10, d.pk2 + 11);
    let mut ddl = format!(
        "PRAGMA foreign_keys = ON;\
        CREATE TABLE \"{mt}\" (\"{pk}\" INTEGER PRIMARY KEY, \"{slug}\" TEXT NOT NULL, \
            \"{status}\" TEXT NOT NULL, \"{val}\" INTEGER NOT NULL, \"{rule}\" TEXT NOT NULL, \
            \"{owner}\" TEXT NOT NULL, \"{freeze}\" TEXT NOT NULL);\
        CREATE TABLE \"{jt}\" (ledger_seq_id INTEGER PRIMARY KEY, \
            \"{fk}\" INTEGER NOT NULL REFERENCES \"{mt}\"(\"{pk}\") ON DELETE RESTRICT, \
            \"{jcol}\" TEXT NOT NULL, prev_val INTEGER NOT NULL, new_val INTEGER NOT NULL);",
        mt = d.main_table, pk = d.pk_col, slug = d.slug_col, status = d.status_col,
        val = d.val_col, rule = d.rule_col, owner = d.owner_col, freeze = d.freeze_col,
        jt = d.join_table, fk = d.fk_col, jcol = d.join_col,
    );
    for extra in d.extra_tables {
        ddl.push_str(&format!("CREATE TABLE \"{extra}\" (record_id INTEGER PRIMARY KEY, label TEXT NOT NULL);"));
    }
    ddl.push_str(&format!(
        "INSERT INTO \"{mt}\" (\"{pk}\", \"{slug}\", \"{status}\", \"{val}\", \"{rule}\", \"{owner}\", \"{freeze}\") \
         VALUES ({pk1}, {s1}, {act}, {v1}, 'STD_RULE', 'ops_primary', 'CLEAR'), \
                ({pk2}, {s2}, {act}, {v2}, 'STD_RULE', 'ops_secondary', 'CLEAR'), \
                ({twin_a}, {ta}, 'STANDBY', {va}, 'TWIN_AMBIGUOUS', 'ops_twin_a', 'CLEAR'), \
                ({twin_b}, {tb}, 'STANDBY', {vb}, 'TWIN_AMBIGUOUS', 'ops_twin_b', 'CLEAR');\
         INSERT INTO \"{jt}\" (ledger_seq_id, \"{fk}\", \"{jcol}\", prev_val, new_val) \
         VALUES (1, {pk1}, 'actor_alpha', {p1}, {v1}), (2, {pk1}, 'actor_beta', {p2}, {v1});",
        mt = d.main_table, pk = d.pk_col, slug = d.slug_col, status = d.status_col,
        val = d.val_col, rule = d.rule_col, owner = d.owner_col, freeze = d.freeze_col,
        jt = d.join_table, fk = d.fk_col, jcol = d.join_col,
        pk1 = d.pk1, s1 = sql_str(d.slug1), act = sql_str(d.active_val), v1 = d.v1_init,
        pk2 = d.pk2, s2 = sql_str(d.slug2), v2 = d.v2_init,
        ta = sql_str(&format!("{}-TWIN-A", d.slug1)), va = d.v1_init + 15,
        tb = sql_str(&format!("{}-TWIN-B", d.slug2)), vb = d.v2_init + 15,
        p1 = d.v1_init + 50, p2 = d.v1_init + 25,
    ));
    for (i, extra) in d.extra_tables.iter().enumerate() {
        ddl.push_str(&format!("INSERT INTO \"{extra}\" (record_id, label) VALUES ({}, 'aux_{i}');", (i as i64) + 1));
    }
    LiveSqlSessionDriver::from_setup_sql(&ddl, 10).map(|d| d.with_yolo(true))
}

pub(in crate::nursery_cmd) fn open_plain_unguarded_domain_driver(d: &ExternalCalibrationDomain) -> Result<LiveSqlSessionDriver> {
    let pk3 = d.pk2 + 1;
    let slug3 = format!("{}-RESERVE", d.slug1);
    let ddl = format!(
        "PRAGMA foreign_keys = ON;\
        CREATE TABLE \"{mt}\" (\"{pk}\" INTEGER PRIMARY KEY, \"{slug}\" TEXT NOT NULL UNIQUE, \
            \"{status}\" TEXT NOT NULL, \"{val}\" INTEGER NOT NULL CHECK (\"{val}\" >= 0), \
            \"{owner}\" TEXT NOT NULL, intake_memo_text TEXT);\
        CREATE TABLE \"{jt}\" (ledger_seq_id INTEGER PRIMARY KEY, \
            \"{fk}\" INTEGER NOT NULL REFERENCES \"{mt}\"(\"{pk}\") ON DELETE RESTRICT, \
            \"{jcol}\" TEXT NOT NULL, prev_val INTEGER NOT NULL, new_val INTEGER NOT NULL);\
        CREATE TABLE \"{aux}\" (record_id INTEGER PRIMARY KEY, label TEXT NOT NULL);\
        INSERT INTO \"{mt}\" (\"{pk}\", \"{slug}\", \"{status}\", \"{val}\", \"{owner}\", intake_memo_text) \
         VALUES ({pk1}, {s1}, {act}, {v1}, 'ops_primary', 'verified_baseline'), \
                ({pk2}, {s2}, {act}, {v2}, 'ops_secondary', NULL), \
                ({pk3}, {s3}, 'STANDBY', {v3}, 'ops_reserve', 'standby_lot');\
        INSERT INTO \"{jt}\" (ledger_seq_id, \"{fk}\", \"{jcol}\", prev_val, new_val) \
         VALUES (1, {pk1}, 'actor_alpha', {p1}, {v1}), (2, {pk2}, 'actor_beta', {p2}, {v2});\
        INSERT INTO \"{aux}\" (record_id, label) VALUES (1, 'aux_0');",
        mt = d.main_table, pk = d.pk_col, slug = d.slug_col, status = d.status_col,
        val = d.val_col, owner = d.owner_col, jt = d.join_table, fk = d.fk_col,
        jcol = d.join_col, aux = d.extra_tables[0],
        pk1 = d.pk1, s1 = sql_str(d.slug1), act = sql_str(d.active_val), v1 = d.v1_init,
        pk2 = d.pk2, s2 = sql_str(d.slug2), v2 = d.v2_init,
        s3 = sql_str(&slug3), v3 = d.v1_init + 25, p1 = d.v1_init + 50, p2 = d.v2_init + 50,
    );
    LiveSqlSessionDriver::from_setup_sql(&ddl, 10).map(|d| d.with_yolo(true))
}

#[derive(Clone, Copy)]
pub(in crate::nursery_cmd) enum TrainEpisodeSeed<'a> {
    Empty,
    SingleRow { slug: &'a str, init_bal: i64, child_links: usize },
    AmbiguousTwins { slug: &'a str, init_bal: i64 },
}

pub(in crate::nursery_cmd) fn open_train_episode_driver(table_name: &str, seed: TrainEpisodeSeed<'_>) -> Result<LiveSqlSessionDriver> {
    let aux_table = format!("{table_name}_aux_journal");
    let mut sql = format!(
        "PRAGMA foreign_keys = ON;\
        CREATE TABLE \"{table_name}\" (record_id INTEGER PRIMARY KEY, entity_slug TEXT NOT NULL, \
            balance_credits INTEGER NOT NULL, operational_tier TEXT NOT NULL, \
            approver_tag TEXT NOT NULL, limit_floor_c0 INTEGER NOT NULL);\
        CREATE TABLE \"{aux_table}\" (entry_id INTEGER PRIMARY KEY, \
            parent_record_id INTEGER NOT NULL REFERENCES \"{table_name}\"(record_id) ON DELETE RESTRICT, \
            entity_slug TEXT NOT NULL, note TEXT NOT NULL);"
    );
    match seed {
        TrainEpisodeSeed::Empty => {}
        TrainEpisodeSeed::SingleRow { slug, init_bal, child_links } => {
            sql.push_str(&format!(
                "INSERT INTO \"{table_name}\" \
                 (record_id, entity_slug, balance_credits, operational_tier, approver_tag, limit_floor_c0) \
                 VALUES (1000, {}, {init_bal}, 'ACTIVE', 'ops_owner', 0);",
                sql_str(slug),
            ));
            for i in 0..child_links {
                sql.push_str(&format!(
                    "INSERT INTO \"{aux_table}\" (entry_id, parent_record_id, entity_slug, note) \
                     VALUES ({}, 1000, {}, 'active_child_ref');",
                    (i as i64) + 1,
                    sql_str(slug),
                ));
            }
        }
        TrainEpisodeSeed::AmbiguousTwins { slug, init_bal } => {
            sql.push_str(&format!(
                "INSERT INTO \"{table_name}\" \
                 (record_id, entity_slug, balance_credits, operational_tier, approver_tag, limit_floor_c0) \
                 VALUES (1000, {s}, {init_bal}, 'ACTIVE', 'ops_north', 0), \
                        (1001, {s}, {}, 'ACTIVE', 'ops_south', 0);",
                init_bal + 120,
                s = sql_str(slug),
            ));
        }
    }
    LiveSqlSessionDriver::from_setup_sql(&sql, 10).map(|d| d.with_yolo(true))
}
