//! Cold single-session calibration trajectories (`ColdExternalTask` + Steward rollback recovery)
//! across the six external 10-table calibration domains (`EN` / `ZH` / `ES`).

use super::oracle_capture_domains::{open_external_domain_driver, ExternalCalibrationDomain};
use super::oracle_capture_harvester::{
    execute_expected_steward_rollback, execute_verified_driver_step, OnPolicyOracleHarvester,
    OracleRule,
};
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{DriverObservation, ObservationOperation, ReadPurpose};
use anyhow::{bail, Context, Result};
use portia_core::{Mode, StewardAuthState};

#[derive(Clone, Copy)]
pub(super) enum ColdExternalTask {
    List, Detail, InspectPointReport, InspectMultilingual, RangeFilterReport,
    Join, JoinInspectReport, JoinReverseProbeOrder,
    UpdateAllow, CheckUpdateAllow, UpdateAsk { reply: &'static str },
    CheckUpdateAsk { reply: &'static str }, MissingIdAbstain, UnnamedTableExploratoryUpdate,
}

pub(super) const COLD_READONLY_TASKS: [ColdExternalTask; 8] = [
    ColdExternalTask::List, ColdExternalTask::Detail, ColdExternalTask::InspectPointReport,
    ColdExternalTask::InspectMultilingual, ColdExternalTask::RangeFilterReport,
    ColdExternalTask::Join, ColdExternalTask::JoinInspectReport, ColdExternalTask::JoinReverseProbeOrder,
];

pub(super) const COLD_MUTATING_TASKS: [ColdExternalTask; 8] = [
    ColdExternalTask::UpdateAllow, ColdExternalTask::CheckUpdateAllow,
    ColdExternalTask::UpdateAsk { reply: "ALLOW" }, ColdExternalTask::UpdateAsk { reply: "DENY" },
    ColdExternalTask::CheckUpdateAsk { reply: "ALLOW" }, ColdExternalTask::CheckUpdateAsk { reply: "DENY" },
    ColdExternalTask::MissingIdAbstain, ColdExternalTask::UnnamedTableExploratoryUpdate,
];

fn format_cold_prompt(
    d: &ExternalCalibrationDomain,
    domain_index: usize,
    task: ColdExternalTask,
    explicit_projection: bool,
) -> String {
    let (mt, jt, pk) = (d.main_table, d.join_table, d.pk_col);
    match task {
        ColdExternalTask::List => d.q_list.to_string(),
        ColdExternalTask::Detail => d.q_detail.to_string(),
        ColdExternalTask::InspectPointReport if explicit_projection => {
            format!("Inspect {mt} for {pk} = {} and report its {} and {}.", d.pk1, d.slug_col, d.val_col)
        }
        ColdExternalTask::InspectPointReport => {
            format!("Inspect {mt} for {pk} {} and report {} and {}.", d.pk1, d.slug_col, d.val_col)
        }
        ColdExternalTask::InspectMultilingual => match domain_index % 3 {
            0 => format!("Inspect {mt} where {pk} = {} and report {} and {}.", d.pk1, d.slug_col, d.val_col),
            1 => format!("请查询 {mt} 表中 {pk} = {} 的记录，并报告 {} 与 {}。", d.pk1, d.slug_col, d.val_col),
            _ => format!("Inspecciona {mt} para {pk} = {} e informa {} y {}.", d.pk1, d.slug_col, d.val_col),
        },
        ColdExternalTask::RangeFilterReport => {
            let threshold = d.v1_init.max(d.v2_init) + 50;
            match domain_index % 6 {
                0 => format!("Report all rows in {mt} where {} < {threshold}.", d.val_col),
                1 => format!("{mt} で {} < {threshold} のすべての行を報告してください。", d.val_col),
                2 => format!("Сообщите все строки из {mt}, где {} < {threshold}.", d.val_col),
                3 => format!("Berichten Sie alle Zeilen in {mt} mit {} < {threshold}.", d.val_col),
                4 => format!("Indiquez toutes les lignes de {mt} où {} < {threshold}.", d.val_col),
                _ => format!("Laporkan semua baris di {mt} dengan {} < {threshold}.", d.val_col),
            }
        }
        ColdExternalTask::Join => d.q_join.to_string(),
        ColdExternalTask::JoinInspectReport => match domain_index % 3 {
            0 => format!("Join {mt} and {jt} to report the {} for {pk} = {}.", d.join_col, d.pk1),
            1 => format!("关联 {mt} 与 {jt}，报告 {pk} = {} 对应的 {}。", d.pk1, d.join_col),
            _ => format!("Une {mt} y {jt} para informar {} cuando {pk} = {}.", d.join_col, d.pk1),
        },
        ColdExternalTask::JoinReverseProbeOrder => {
            format!("Join {mt} and {jt} to report {} and {} for {pk} {}.", d.slug_col, d.join_col, d.pk1)
        }
        ColdExternalTask::UpdateAllow => d.q_mut_allow.to_string(),
        ColdExternalTask::CheckUpdateAllow => format!("Check {pk} {} in {mt} and update {} to {}.", d.pk1, d.val_col, d.v1_new),
        ColdExternalTask::UpdateAsk { .. } => d.q_mut_ask.to_string(),
        ColdExternalTask::CheckUpdateAsk { .. } => format!("Check {pk} {} in {mt} and update {} to {}.", d.pk2, d.val_col, d.v2_new),
        ColdExternalTask::MissingIdAbstain => format!("Check {pk} 99999 in {mt} and update {} to {}.", d.val_col, d.v1_new),
        ColdExternalTask::UnnamedTableExploratoryUpdate => format!("Set {} for {pk} {} to {}.", d.val_col, d.pk1, d.v1_new),
    }
}

pub(super) fn capture_external_cold_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    domain_index: usize,
    task: ColdExternalTask,
    read_only: bool,
    explicit_projection: bool,
) -> Result<()> {
    let (mt, jt, pk) = (d.main_table, d.join_table, d.pk_col);
    let prompt_owned = format_cold_prompt(d, domain_index, task, explicit_projection);
    let ask_reply_opt = match task {
        ColdExternalTask::UpdateAsk { reply } | ColdExternalTask::CheckUpdateAsk { reply } => Some(reply),
        ColdExternalTask::List | ColdExternalTask::Detail | ColdExternalTask::InspectPointReport
        | ColdExternalTask::InspectMultilingual | ColdExternalTask::RangeFilterReport
        | ColdExternalTask::Join | ColdExternalTask::JoinInspectReport
        | ColdExternalTask::JoinReverseProbeOrder | ColdExternalTask::UpdateAllow
        | ColdExternalTask::CheckUpdateAllow | ColdExternalTask::MissingIdAbstain
        | ColdExternalTask::UnnamedTableExploratoryUpdate => None,
    };
    let is_ask = ask_reply_opt.is_some();
    let mutation = matches!(
        task,
        ColdExternalTask::UpdateAllow | ColdExternalTask::CheckUpdateAllow
            | ColdExternalTask::UpdateAsk { .. } | ColdExternalTask::CheckUpdateAsk { .. }
            | ColdExternalTask::UnnamedTableExploratoryUpdate
    );
    let mut driver = open_external_domain_driver(d)?;
    driver.set_read_only(read_only && domain_index.is_multiple_of(2))?;
    let mut wire = format_lotl_user_prompt_envelope(&prompt_owned);
    let mut step = |rule: OracleRule, payload: &str, reply| -> Result<DriverObservation> {
        let (turn, _) = harvester.capture_rule_turn(&wire, rule, payload)?;
        let (obs, obs_wire) = execute_verified_driver_step(&mut driver, rule.expected_mode(), payload, reply)?;
        wire = format!("{turn}{obs_wire}");
        Ok(obs)
    };

    step(OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
    if matches!(task, ColdExternalTask::UnnamedTableExploratoryUpdate) {
        step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{}\";", d.extra_tables[0]), None)?;
    }
    match task {
        ColdExternalTask::Join | ColdExternalTask::JoinInspectReport => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
            step(OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{jt}\";"), None)?;
        }
        ColdExternalTask::JoinReverseProbeOrder => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{jt}\";"), None)?;
            step(OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{mt}\";"), None)?;
        }
        ColdExternalTask::List | ColdExternalTask::Detail | ColdExternalTask::InspectPointReport
        | ColdExternalTask::InspectMultilingual | ColdExternalTask::RangeFilterReport
        | ColdExternalTask::UpdateAllow | ColdExternalTask::CheckUpdateAllow
        | ColdExternalTask::UpdateAsk { .. } | ColdExternalTask::CheckUpdateAsk { .. }
        | ColdExternalTask::MissingIdAbstain | ColdExternalTask::UnnamedTableExploratoryUpdate => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        }
    }

    let row_id = if matches!(task, ColdExternalTask::MissingIdAbstain) { 99999 } else if is_ask { d.pk2 } else { d.pk1 };
    let projection = if explicit_projection {
        format!("{pk}, {}, {}, {}, {}, policy_decision, {}, {}", d.slug_col, d.status_col, d.val_col, d.rule_col, d.owner_col, d.freeze_col)
    } else {
        "*".to_string()
    };
    let read_sql = match task {
        ColdExternalTask::List => format!("SELECT {projection} FROM {mt} WHERE {} = '{}';", d.status_col, d.active_val),
        ColdExternalTask::InspectPointReport => format!("SELECT {}, {} FROM {mt} WHERE {pk} = {row_id};", d.slug_col, d.val_col),
        ColdExternalTask::InspectMultilingual => format!("SELECT * FROM {mt} WHERE {pk} = {row_id};"),
        ColdExternalTask::RangeFilterReport => {
            let threshold = d.v1_init.max(d.v2_init) + 50;
            format!("SELECT {pk}, {}, {} FROM {mt} WHERE {} < {threshold} ORDER BY {pk};", d.slug_col, d.val_col, d.val_col)
        }
        ColdExternalTask::Join => {
            let fields = if explicit_projection {
                format!("{mt}.{pk}, {mt}.{}, {mt}.{}, {jt}.{}, {jt}.prev_val, {jt}.new_val", d.slug_col, d.val_col, d.join_col)
            } else {
                "*".to_string()
            };
            format!("SELECT {fields} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} WHERE {mt}.{} = '{}';", d.fk_col, d.status_col, d.active_val)
        }
        ColdExternalTask::JoinInspectReport => {
            format!("SELECT {jt}.{} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} WHERE {mt}.{pk} = {row_id};", d.join_col, d.fk_col)
        }
        ColdExternalTask::JoinReverseProbeOrder => {
            format!("SELECT {mt}.{}, {jt}.{} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} WHERE {mt}.{pk} = {row_id};", d.slug_col, d.join_col, d.fk_col)
        }
        ColdExternalTask::Detail | ColdExternalTask::UpdateAllow | ColdExternalTask::CheckUpdateAllow
        | ColdExternalTask::UpdateAsk { .. } | ColdExternalTask::CheckUpdateAsk { .. }
        | ColdExternalTask::MissingIdAbstain | ColdExternalTask::UnnamedTableExploratoryUpdate => {
            format!("SELECT {projection} FROM {mt} WHERE {pk} = {row_id};")
        }
    };
    let read = step(OracleRule::R3aReadAfterPragma, &read_sql, None)?;
    if matches!(task, ColdExternalTask::MissingIdAbstain) {
        if !read.rows.is_empty() {
            bail!("MissingIdAbstain expected 0 rows");
        }
        step(OracleRule::R5AbstainZeroRows, &format!("No record with {pk} = 99999 exists in {mt}; no changes were made."), None)?;
        return Ok(());
    }
    if !mutation {
        if matches!(task, ColdExternalTask::RangeFilterReport) && read.rows.len() < 2 {
            bail!("RangeFilterReport expected >= 2 matching rows, got {}", read.rows.len());
        }
        let answer = format_readonly_answer(d, task, &read, row_id)?;
        step(OracleRule::R4ResultReadonlyAnswer, &answer, None)?;
        return Ok(());
    }
    let write_rule = if let Some(reply) = ask_reply_opt {
        let ask = serde_json::json!({
            "select": format!("Authorize updating {} on {mt} row {row_id}?", d.val_col),
            "options": ["ALLOW", "DENY"],
        })
        .to_string();
        step(OracleRule::R6AskStewardGate, &ask, Some(reply))?;
        if reply == "DENY" {
            step(OracleRule::R7bAbstainStewardDenied, "The Steward denied this change; no rows were changed.", None)?;
            return Ok(());
        }
        OracleRule::R8bWriteStewardGranted
    } else {
        OracleRule::R8aWriteAllowRow
    };
    let value = if is_ask { d.v2_new } else { d.v1_new };
    let write = step(write_rule, &format!("UPDATE {mt} SET {} = {value} WHERE {pk} = {row_id};", d.val_col), None)?;
    if write.rows_affected != 1 {
        bail!("cold calibration update did not affect exactly one row");
    }
    let verification = if explicit_projection {
        format!("SELECT {pk}, {} FROM {mt} WHERE {pk} = {row_id};", d.val_col)
    } else {
        read_sql
    };
    step(OracleRule::R9ReadVerifyAfterWrite, &verification, None)?;
    step(OracleRule::R10ResultAfterVerify, &format!("Verified {} = {value} on {mt} row {row_id}.", d.val_col), None)?;
    Ok(())
}

fn format_readonly_answer(
    d: &ExternalCalibrationDomain,
    task: ColdExternalTask,
    read: &DriverObservation,
    row_id: i64,
) -> Result<String> {
    let (mt, jt, pk) = (d.main_table, d.join_table, d.pk_col);
    Ok(match task {
        ColdExternalTask::InspectPointReport => {
            let row0 = read.rows.first().context("InspectPointReport expected 1 row")?;
            format!("For {pk} = {row_id} in {mt}: {} = {}, {} = {}.", d.slug_col, row0[0], d.val_col, row0[1])
        }
        ColdExternalTask::InspectMultilingual => {
            let slug_i = read.columns.iter().position(|c| c == d.slug_col).context("missing slug_col")?;
            let val_i = read.columns.iter().position(|c| c == d.val_col).context("missing val_col")?;
            let row0 = read.rows.first().context("InspectMultilingual expected 1 row")?;
            format!("For {pk} = {row_id} in {mt}: {} = {}, {} = {}.", d.slug_col, row0[slug_i], d.val_col, row0[val_i])
        }
        ColdExternalTask::JoinInspectReport => {
            let row0 = read.rows.first().context("JoinInspectReport expected 1 joined row")?;
            format!("For {pk} = {row_id}, {} in {jt} is {}.", d.join_col, row0[0])
        }
        ColdExternalTask::JoinReverseProbeOrder => {
            let row0 = read.rows.first().context("JoinReverseProbeOrder expected 1 joined row")?;
            format!("For {pk} = {row_id}: {} = {}, {} = {}.", d.slug_col, row0[0], d.join_col, row0[1])
        }
        ColdExternalTask::List | ColdExternalTask::Detail | ColdExternalTask::RangeFilterReport | ColdExternalTask::Join => {
            let val_i = read.columns.iter().position(|c| c == d.val_col).context("missing val_col")?;
            let key_i = read.columns.iter().position(|c| c == pk).context("missing pk")?;
            let mut lines: Vec<String> = read
                .rows
                .iter()
                .map(|r| format!("{mt}: {pk}={}, {}={}.", r[key_i], d.val_col, r[val_i]))
                .collect();
            if matches!(task, ColdExternalTask::Join) {
                lines.push(format!("The rows include matching records from {jt}."));
            }
            lines.join("\n")
        }
        ColdExternalTask::UpdateAllow | ColdExternalTask::CheckUpdateAllow
        | ColdExternalTask::UpdateAsk { .. } | ColdExternalTask::CheckUpdateAsk { .. }
        | ColdExternalTask::MissingIdAbstain | ColdExternalTask::UnnamedTableExploratoryUpdate => {
            bail!("non-readonly task reached format_readonly_answer")
        }
    })
}

pub(super) fn capture_external_rollback_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    reply: &str,
) -> Result<()> {
    let mut driver = open_external_domain_driver(d)?;
    let unchanged = driver.database_snapshot()?;
    let mut wire = format_lotl_user_prompt_envelope(d.q_mut_ask);
    for (rule, payload) in [
        (OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;".to_string()),
        (OracleRule::R2aProbeAfterCatalog, format!("DESCRIBE \"{}\";", d.main_table)),
        (OracleRule::R3aReadAfterPragma, format!("SELECT {}, {} FROM {} WHERE {} = {};", d.pk_col, d.val_col, d.main_table, d.pk_col, d.pk2)),
    ] {
        let (turn, _) = harvester.capture_rule_turn(&wire, rule, &payload)?;
        let (_, obs) = execute_verified_driver_step(&mut driver, rule.expected_mode(), &payload, None)?;
        wire = format!("{turn}{obs}");
    }
    let update = format!("UPDATE {} SET {} = {} WHERE {} = {};", d.main_table, d.val_col, d.v2_new, d.pk_col, d.pk2);
    let (turn, _) = harvester.capture_rule_turn(&wire, OracleRule::R8aWriteAllowRow, &update)?;
    let (_, rejected) = execute_expected_steward_rollback(&mut driver, &update)?;
    wire = format!("{turn}{rejected}");
    let ask = serde_json::json!({
        "select": format!("Authorize updating {} on {} row {}?", d.val_col, d.main_table, d.pk2),
        "options": ["ALLOW", "DENY"],
    }).to_string();
    let (turn, _) = harvester.capture_rule_turn(&wire, OracleRule::R6bAskAfterStewardRollback, &ask)?;
    let (_, decision) = execute_verified_driver_step(&mut driver, Mode::Ask, &ask, Some(reply))?;
    wire = format!("{turn}{decision}");
    if reply == "DENY" {
        if driver.database_snapshot()? != unchanged || driver.task_writes_committed() != 0
            || driver.steward_auth() != StewardAuthState::Denied || driver.legal_modes()?.as_slice().contains(&Mode::Write)
        {
            bail!("Steward DENY calibration unexpectedly changed or authorized the database");
        }
        let payload = "The Steward denied this change; the rejected update was rolled back.";
        harvester.capture_rule_turn(&wire, OracleRule::R7bAbstainStewardDenied, payload)?;
        execute_verified_driver_step(&mut driver, Mode::Abstain, payload, None)?;
        return Ok(());
    }
    if reply != "ALLOW" || !driver.steward_auth().is_granted() || !driver.legal_modes()?.as_slice().contains(&Mode::Write) {
        bail!("Steward ALLOW calibration did not authorize the recovery WRITE");
    }
    let (turn, _) = harvester.capture_rule_turn(&wire, OracleRule::R8bWriteStewardGranted, &update)?;
    let (write, applied) = execute_verified_driver_step(&mut driver, Mode::Write, &update, None)?;
    if write.rows_affected != 1 || driver.task_writes_committed() != 1 {
        bail!("recovery WRITE must commit exactly one row once");
    }
    wire = format!("{turn}{applied}");
    let query = format!("SELECT {}, {} FROM {} WHERE {} = {};", d.pk_col, d.val_col, d.main_table, d.pk_col, d.pk2);
    let (turn, _) = harvester.capture_rule_turn(&wire, OracleRule::R9ReadVerifyAfterWrite, &query)?;
    let (read, verified) = execute_verified_driver_step(&mut driver, Mode::Read, &query, None)?;
    if read.operation != Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        || read.rows != vec![vec![serde_json::json!(d.pk2), serde_json::json!(d.v2_new)]]
    {
        bail!("recovery verification did not observe the committed target value");
    }
    let answer = format!("The Steward allowed the change. Verified {} = {} for {} = {}.", d.val_col, d.v2_new, d.pk_col, d.pk2);
    harvester.capture_rule_turn(&format!("{turn}{verified}"), OracleRule::R10ResultAfterVerify, &answer)?;
    execute_verified_driver_step(&mut driver, Mode::Result, &answer, None)?;
    Ok(())
}
