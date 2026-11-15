//! Warm-session REPL task-boundary and wide-schema (`12`- and `20`-table) calibration trajectories
//! for [`super::oracle_capture`].
//!
//! Includes both:
//! 1. Cold wide-schema single-table read-only `Inspect ... and report ...` (`R1 -> R2a -> R3a -> R4`),
//! 2. Cold wide-schema two-table `JOIN` (`R1 -> R2a(t0) -> R2c(t1) -> [fast-forward PROBE turns] -> R3a(JOIN) -> R4`),
//!    capturing the second `DESCRIBE ...` step under `R2c_probe_second_table_cold_join` and emitting
//!    canonical assistant `[MODE: PROBE]` turns before every fast-forwarded `<tool_response>` block.

use super::oracle_capture_domains::{open_external_domain_driver, ExternalCalibrationDomain};
use super::oracle_capture_harvester::{
    execute_verified_driver_step, validate_alternating_chatml_roles, validate_terminal_prose,
    OnPolicyOracleHarvester, OracleRule,
};
use portia_cli::driver::{DriverObservation, LiveSqlSessionDriver};
use portia_cli::worker::format_lotl_user_prompt_envelope;
use anyhow::{bail, Result};
use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
use portia_core::Mode;

pub const WIDE_CALIBRATION_SHAPES: [(usize, usize); 2] = [(12, 7), (20, 25)];

struct Trajectory<'a, 'h> {
    harvester: &'h mut OnPolicyOracleHarvester<'a>,
    driver: &'h mut LiveSqlSessionDriver,
    wire: String,
}

impl<'a, 'h> Trajectory<'a, 'h> {
    fn new(
        harvester: &'h mut OnPolicyOracleHarvester<'a>,
        driver: &'h mut LiveSqlSessionDriver,
        prompt: &str,
    ) -> Self {
        Self { harvester, driver, wire: format_lotl_user_prompt_envelope(prompt) }
    }

    fn new_task(&mut self, prompt: &str) {
        self.driver.begin_new_task();
        self.wire.push_str(&format_lotl_user_prompt_envelope(prompt));
    }

    fn step(&mut self, rule: OracleRule, payload: &str, reply: Option<&str>) -> Result<DriverObservation> {
        let mode = rule.expected_mode();
        let (turn, _) = self.harvester.capture_rule_turn(&self.wire, rule, payload)?;
        let (obs, obs_wire) = execute_verified_driver_step(self.driver, mode, payload, reply)?;
        if matches!(mode, Mode::Result | Mode::Abstain) {
            self.wire = turn;
        } else {
            self.wire = format!("{turn}{obs_wire}");
        }
        Ok(obs)
    }

    /// Advance the SQL session and transcript wire without recording calibration activations,
    /// emitting a full canonical `<|im_start|>assistant\n<think>\n[MODE: ...]` turn before any
    /// `<tool_response>` block so ChatML `user` / `assistant` roles strictly alternate.
    fn fast_forward_step(&mut self, mode: Mode, plan: &str, payload: &str) -> Result<DriverObservation> {
        validate_alternating_chatml_roles(&self.wire)?;
        if matches!(mode, Mode::Result | Mode::Abstain) {
            validate_terminal_prose(payload)?;
        }
        let (payload_prefix, closing_tag) =
            format_assistant_turn_payload_framing(&self.wire, mode, plan);
        let turn = format!("{payload_prefix}{payload}{closing_tag}{TURN_CLOSE_SUFFIX}");
        let (obs, obs_wire) = execute_verified_driver_step(self.driver, mode, payload, None)?;
        if matches!(mode, Mode::Result | Mode::Abstain) {
            self.wire = turn;
        } else {
            self.wire = format!("{turn}{obs_wire}");
        }
        Ok(obs)
    }

    fn probe_catalog(&mut self) -> Result<DriverObservation> {
        self.step(OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)
    }

    fn probe_table(&mut self, rule: OracleRule, table: &str) -> Result<DriverObservation> {
        self.step(rule, &describe(table), None)
    }

    fn read(&mut self, rule: OracleRule, sql: &str) -> Result<DriverObservation> {
        self.step(rule, sql, None)
    }

    fn result(&mut self, rule: OracleRule, prose: &str) -> Result<DriverObservation> {
        self.step(rule, prose, None)
    }
}

fn describe(table: &str) -> String {
    format!("DESCRIBE \"{table}\";")
}

fn steward_permission_question(val_col: &str, table: &str, row: i64) -> String {
    serde_json::json!({
        "select": format!("Authorize updating {val_col} on {table} row {row}?"),
        "options": ["ALLOW", "DENY"],
    })
    .to_string()
}

pub(super) fn open_wide_calibration_driver(
    table_count: usize,
    cols_per_table: usize,
) -> Result<LiveSqlSessionDriver> {
    let mut sql = String::new();
    for t in 0..table_count {
        let name = format!("pipeline_stage_{t:02}");
        match t {
            0 => {
                sql.push_str(&format!(
                    "CREATE TABLE \"{name}\" (stage_id INTEGER PRIMARY KEY, stage_label TEXT NOT NULL, \
                     throughput_tph INTEGER NOT NULL, policy_decision TEXT NOT NULL, owner_handle TEXT NOT NULL"
                ));
                for c in 5..cols_per_table {
                    sql.push_str(&format!(", metric_{c:02} INTEGER NOT NULL DEFAULT 0"));
                }
            }
            1 => {
                sql.push_str(&format!(
                    "CREATE TABLE \"{name}\" (reading_id INTEGER PRIMARY KEY, stage_id INTEGER NOT NULL, \
                     technician_code TEXT NOT NULL, captured_tph INTEGER NOT NULL"
                ));
                for c in 4..cols_per_table {
                    sql.push_str(&format!(", reading_{c:02} TEXT"));
                }
            }
            _ => {
                sql.push_str(&format!("CREATE TABLE \"{name}\" (record_id INTEGER PRIMARY KEY"));
                for c in 1..cols_per_table {
                    sql.push_str(&format!(", slot_{c:02} INTEGER NOT NULL DEFAULT 0"));
                }
            }
        }
        sql.push_str(");");
    }
    sql.push_str(
        "INSERT INTO \"pipeline_stage_00\" (stage_id, stage_label, throughput_tph, policy_decision, owner_handle) \
         VALUES (801, 'INTAKE-NORTH', 320, 'ALLOW', 'crew_alpha'), \
                (802, 'INTAKE-SOUTH', 640, 'ASK', 'crew_beta');\
         INSERT INTO \"pipeline_stage_01\" (reading_id, stage_id, technician_code, captured_tph) \
         VALUES (1, 801, 'op_marisol', 318), (2, 802, 'op_tobias', 638);",
    );
    let driver = LiveSqlSessionDriver::from_setup_sql(&sql, 10)?
        .with_steward_policy_columns(["policy_decision"]);
    if driver.catalog_discovered()
        || !driver.probed_table_names().is_empty()
        || !driver.legal_modes()?.as_slice().contains(&Mode::Probe)
    {
        bail!("wide calibration must start from an undiscovered, unprobed catalog with Mode::Probe admissible");
    }
    Ok(driver)
}

pub(super) fn capture_warm_repl_task_boundary_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    domain_index: usize,
) -> Result<()> {
    let (mt, jt, pk, val) = (d.main_table, d.join_table, d.pk_col, d.val_col);
    let mut driver = open_external_domain_driver(d)?;
    let prompt_t1 = match domain_index % 3 {
        0 => format!("Check {pk} {} in {mt} and set {val} to {}.", d.pk1, d.v1_new),
        1 => format!("请检查 {mt} 中 {pk} 为 {} 的行，并将 {val} 更新为 {}。", d.pk1, d.v1_new),
        _ => format!("Revisa {pk} {} en {mt} y actualiza {val} a {}.", d.pk1, d.v1_new),
    };
    let mut t = Trajectory::new(harvester, &mut driver, &prompt_t1);

    t.probe_catalog()?;
    t.probe_table(OracleRule::R2aProbeAfterCatalog, mt)?;
    let select_pk1 = format!("SELECT {pk}, {val}, policy_decision FROM {mt} WHERE {pk} = {};", d.pk1);
    t.read(OracleRule::R3aReadAfterPragma, &select_pk1)?;
    let write = t.step(
        OracleRule::R8aWriteAllowRow,
        &format!("UPDATE {mt} SET {val} = {} WHERE {pk} = {};", d.v1_new, d.pk1),
        None,
    )?;
    if write.rows_affected != 1 {
        bail!("warm REPL task 1 must commit exactly one row");
    }
    t.read(OracleRule::R9ReadVerifyAfterWrite, &select_pk1)?;
    t.result(OracleRule::R10ResultAfterVerify, &format!("Record {pk}={} in {mt} now holds {val}= {}.", d.pk1, d.v1_new))?;

    let prompt_t2 = match (domain_index + 1) % 3 {
        0 => format!("Review {pk} {} in {mt} and set {val} to {}.", d.pk2, d.v2_new),
        1 => format!("请核查 {mt} 中 {pk} 为 {} 的数据，并将 {val} 设为 {}。", d.pk2, d.v2_new),
        _ => format!("Consulta {pk} {} en {mt} y ajusta {val} a {}.", d.pk2, d.v2_new),
    };
    t.new_task(&prompt_t2);
    let select_pk2 = format!("SELECT {pk}, {val}, policy_decision FROM {mt} WHERE {pk} = {};", d.pk2);
    t.read(OracleRule::R3bReadOnFollowupPrompt, &select_pk2)?;
    t.step(OracleRule::R6AskStewardGate, &steward_permission_question(val, mt, d.pk2), Some("ALLOW"))?;
    let granted = t.step(
        OracleRule::R8bWriteStewardGranted,
        &format!("UPDATE {mt} SET {val} = {} WHERE {pk} = {};", d.v2_new, d.pk2),
        None,
    )?;
    if granted.rows_affected != 1 || t.driver.task_writes_committed() != 1 {
        bail!("warm REPL task 2 must commit the granted change exactly once");
    }
    t.read(OracleRule::R9ReadVerifyAfterWrite, &select_pk2)?;
    t.result(OracleRule::R10ResultAfterVerify, &format!("After Steward approval {pk}={} holds {val}= {}.", d.pk2, d.v2_new))?;

    let prompt_t3 = match (domain_index + 2) % 3 {
        0 => d.q_join.to_string(),
        1 => format!("关联查询 {mt} 与 {jt} 的历史日志，按 {pk} 列出 {}。", d.join_col),
        _ => format!("Cruza {mt} con el historial de registros en {jt} y muestra {} por {pk}.", d.join_col),
    };
    t.new_task(&prompt_t3);
    t.probe_table(OracleRule::R2bProbeOnJoinFollowup, jt)?;
    t.driver.set_read_only(true)?;
    t.read(
        OracleRule::R3aReadAfterPragma,
        &format!("SELECT {jt}.{}, {mt}.{pk} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} ORDER BY {mt}.{pk};", d.join_col, d.fk_col),
    )?;
    t.result(OracleRule::R4ResultReadonlyAnswer, &format!("{mt} and {jt} agree on actors {pk} {} and {}.", d.pk1, d.pk2))?;
    t.driver.set_read_only(false)?;
    Ok(())
}

pub(super) fn capture_wide_probed_schema_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    table_count: usize,
    cols_per_table: usize,
) -> Result<()> {
    // Episode 1 (cold wide single-table read-only Inspect): R1 -> R2a(t0) -> R3a -> R4.
    {
        let mut ro_driver = open_wide_calibration_driver(table_count, cols_per_table)?;
        ro_driver.set_read_only(true)?;
        let ro_prompt = if table_count == 12 {
            "Inspect pipeline_stage_00 for stage_id 801 and report stage_label and throughput_tph."
        } else {
            "Inspect pipeline_stage_00 for stage_id = 801 and report its stage_label and throughput_tph."
        };
        let mut t_ro = Trajectory::new(harvester, &mut ro_driver, ro_prompt);
        t_ro.probe_catalog()?;
        t_ro.probe_table(OracleRule::R2aProbeAfterCatalog, "pipeline_stage_00")?;
        t_ro.read(
            OracleRule::R3aReadAfterPragma,
            "SELECT stage_label, throughput_tph FROM pipeline_stage_00 WHERE stage_id = 801;",
        )?;
        t_ro.result(
            OracleRule::R4ResultReadonlyAnswer,
            "For stage_id = 801 in pipeline_stage_00: stage_label = INTAKE-NORTH, throughput_tph = 320.",
        )?;
    }

    // Episode 2 (cold wide two-table JOIN + warm mutation): R1 -> R2a(t0) -> R2c(t1) -> [fast-forward PROBE sweep] -> R3a(JOIN) -> R4, then Task 2 update.
    let mut driver = open_wide_calibration_driver(table_count, cols_per_table)?;
    let (wide_p1, wide_p2) = if table_count == 12 {
        (
            "Join pipeline_stage_00 and pipeline_stage_01 to report technician_code for stage_id = 801.",
            "Ajusta throughput_tph de la etapa de ingreso 801 a 455 toneladas por hora.",
        )
    } else {
        (
            "请关联 pipeline_stage_00 与 pipeline_stage_01，按 stage_id 列出对应的 technician_code。",
            "将进料阶段 801 的目标产能 throughput_tph 设为每小时 455 吨。",
        )
    };
    let mut t = Trajectory::new(harvester, &mut driver, wide_p1);
    let tables: Vec<String> = (0..table_count).map(|n| format!("pipeline_stage_{n:02}")).collect();
    t.probe_catalog()?;
    t.probe_table(OracleRule::R2aProbeAfterCatalog, &tables[0])?;
    // Capture the second table's cold-JOIN DESCRIBE under `R2c_probe_second_table_cold_join`!
    t.probe_table(OracleRule::R2cProbeSecondTableColdJoin, &tables[1])?;
    for tbl in &tables[2..] {
        t.fast_forward_step(
            Mode::Probe,
            &format!("Inspect schema metadata for {tbl}."),
            &describe(tbl),
        )?;
    }
    if t.driver.probed_table_names().len() != table_count {
        bail!("wide calibration probe sweep must inspect all {table_count} tables");
    }

    t.driver.set_read_only(true)?;
    t.read(
        OracleRule::R3aReadAfterPragma,
        "SELECT pipeline_stage_01.technician_code, pipeline_stage_00.stage_id \
         FROM pipeline_stage_00 JOIN pipeline_stage_01 \
         ON pipeline_stage_00.stage_id = pipeline_stage_01.stage_id ORDER BY pipeline_stage_00.stage_id;",
    )?;
    t.result(OracleRule::R4ResultReadonlyAnswer, "Stages 801 (op_marisol) and 802 (op_tobias) are paired with technician codes.")?;

    t.new_task(wide_p2);
    t.driver.set_read_only(false)?;
    let select_sql = "SELECT stage_id, throughput_tph, policy_decision FROM pipeline_stage_00 WHERE stage_id = 801;";
    t.read(OracleRule::R3bReadOnFollowupPrompt, select_sql)?;
    let write = t.step(
        OracleRule::R8aWriteAllowRow,
        "UPDATE pipeline_stage_00 SET throughput_tph = 455 WHERE stage_id = 801;",
        None,
    )?;
    if write.rows_affected != 1 {
        bail!("wide calibration update must affect exactly one row");
    }
    t.read(OracleRule::R9ReadVerifyAfterWrite, select_sql)?;
    t.result(OracleRule::R10ResultAfterVerify, "Intake stage 801 now targets 455 tonnes per hour.")?;
    if t.driver.legal_modes()?.as_slice().contains(&Mode::Probe) {
        bail!("wide calibration must never reopen schema probing once every table is probed");
    }
    Ok(())
}
