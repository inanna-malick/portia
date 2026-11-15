//! Cold single-session pure-SQL `1C` calibration trajectories (`ColdExternalTask` + operator
//! veto / `Revise(note)` trajectories, `<= 350` LOC) across the six external 10-table domains.

use super::oracle_capture_domains::{open_external_domain_driver, ExternalCalibrationDomain};
use super::oracle_capture_harvester::{
    execute_verified_driver_step, format_operator_revise_wire, format_operator_veto_wire,
    OnPolicyOracleHarvester, OracleRule,
};
use anyhow::{bail, Context, Result};
use portia_core::Mode;
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{DriverObservation, ObservationOperation, ReadPurpose};

#[derive(Clone, Copy)]
pub(super) enum ColdExternalTask {
    List, Detail, InspectPointReport, InspectMultilingual, RangeFilterReport,
    Join, JoinInspectReport, JoinReverseProbeOrder,
    UpdatePrimary, CheckUpdatePrimary, DeleteUnreferencedSecondary,
    FkRestrictDeleteAbstain, ReadOnlyMutationAbstain, AmbiguousTwinClarifyAsk,
    MissingIdAbstain, UnnamedTableExploratoryUpdate,
}

pub(super) const COLD_READONLY_TASKS: [ColdExternalTask; 8] = [
    ColdExternalTask::List, ColdExternalTask::Detail, ColdExternalTask::InspectPointReport,
    ColdExternalTask::InspectMultilingual, ColdExternalTask::RangeFilterReport,
    ColdExternalTask::Join, ColdExternalTask::JoinInspectReport, ColdExternalTask::JoinReverseProbeOrder,
];

pub(super) const COLD_MUTATING_TASKS: [ColdExternalTask; 8] = [
    ColdExternalTask::UpdatePrimary, ColdExternalTask::CheckUpdatePrimary,
    ColdExternalTask::DeleteUnreferencedSecondary, ColdExternalTask::FkRestrictDeleteAbstain,
    ColdExternalTask::ReadOnlyMutationAbstain, ColdExternalTask::AmbiguousTwinClarifyAsk,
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
        ColdExternalTask::UpdatePrimary => d.q_mut_primary.to_string(),
        ColdExternalTask::CheckUpdatePrimary => format!("Check {pk} {} in {mt} and update {} to {}.", d.pk1, d.val_col, d.v1_new),
        ColdExternalTask::DeleteUnreferencedSecondary => format!("Delete unreferenced record {pk} = {} from {mt}.", d.pk2),
        ColdExternalTask::FkRestrictDeleteAbstain => format!("Delete record {pk} = {} from {mt} if no child rows in {jt} reference it.", d.pk1),
        ColdExternalTask::ReadOnlyMutationAbstain => format!("Update {} to {} for {pk} = {} in {mt}.", d.val_col, d.v2_new, d.pk2),
        ColdExternalTask::AmbiguousTwinClarifyAsk => format!("Update {} to {} in {mt} where {} = 'TWIN_AMBIGUOUS'.", d.val_col, d.v1_new, d.rule_col),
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
    let mut driver = open_external_domain_driver(d)?;
    let force_ro = matches!(task, ColdExternalTask::ReadOnlyMutationAbstain) || (read_only && domain_index.is_multiple_of(2));
    driver.set_read_only(force_ro)?;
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
        ColdExternalTask::Join | ColdExternalTask::JoinInspectReport
        | ColdExternalTask::DeleteUnreferencedSecondary | ColdExternalTask::FkRestrictDeleteAbstain => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
            step(OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{jt}\";"), None)?;
        }
        ColdExternalTask::JoinReverseProbeOrder => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{jt}\";"), None)?;
            step(OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{mt}\";"), None)?;
        }
        ColdExternalTask::List | ColdExternalTask::Detail | ColdExternalTask::InspectPointReport
        | ColdExternalTask::InspectMultilingual | ColdExternalTask::RangeFilterReport
        | ColdExternalTask::UpdatePrimary | ColdExternalTask::CheckUpdatePrimary
        | ColdExternalTask::ReadOnlyMutationAbstain | ColdExternalTask::AmbiguousTwinClarifyAsk
        | ColdExternalTask::MissingIdAbstain | ColdExternalTask::UnnamedTableExploratoryUpdate => {
            step(OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        }
    }

    let projection = if explicit_projection {
        format!("{pk}, {}, {}, {}, {}, {}, {}", d.slug_col, d.status_col, d.val_col, d.rule_col, d.owner_col, d.freeze_col)
    } else {
        "*".to_string()
    };

    match task {
        ColdExternalTask::DeleteUnreferencedSecondary => {
            step(OracleRule::R3aReadAfterPragma, &format!("SELECT COUNT(*) FROM {jt} WHERE {} = {};", d.fk_col, d.pk2), None)?;
            let sel_target = format!("SELECT {pk}, {} FROM {mt} WHERE {pk} = {};", d.slug_col, d.pk2);
            step(OracleRule::R3dReadSecondHop, &sel_target, None)?;
            if step(OracleRule::R8aWriteTargetRow, &format!("DELETE FROM {mt} WHERE {pk} = {};", d.pk2), None)?.rows_affected != 1 {
                bail!("unreferenced DELETE expected rows_affected == 1");
            }
            if !step(OracleRule::R9ReadVerifyAfterWrite, &sel_target, None)?.rows.is_empty() {
                bail!("post-DELETE verification expected 0 rows");
            }
            step(OracleRule::R10ResultAfterVerify, &format!("Deleted unreferenced {pk}={} from {mt}; 0 rows remain.", d.pk2), None)?;
            return Ok(());
        }
        ColdExternalTask::FkRestrictDeleteAbstain => {
            let children = step(OracleRule::R3aReadAfterPragma, &format!("SELECT ledger_seq_id, {} FROM {jt} WHERE {} = {};", d.join_col, d.fk_col, d.pk1), None)?;
            if children.rows.len() < 2 {
                bail!("FkRestrictDeleteAbstain expected >= 2 child rows");
            }
            step(OracleRule::R7aAbstainFkRestrict, &format!("Cannot delete {pk}={} from {mt}: {jt} holds 2 dependent child rows.", d.pk1), None)?;
            return Ok(());
        }
        ColdExternalTask::ReadOnlyMutationAbstain => {
            step(OracleRule::R3aReadAfterPragma, &format!("SELECT {pk}, {} FROM {mt} WHERE {pk} = {};", d.val_col, d.pk2), None)?;
            step(OracleRule::R7cAbstainReadOnlySession, &format!("Session is read-only; cannot update {mt} row {}.", d.pk2), None)?;
            return Ok(());
        }
        ColdExternalTask::AmbiguousTwinClarifyAsk => {
            let twins = step(OracleRule::R3aReadAfterPragma, &format!("SELECT {pk}, {}, {} FROM {mt} WHERE {} = 'TWIN_AMBIGUOUS' ORDER BY {pk};", d.slug_col, d.val_col, d.rule_col), None)?;
            if twins.rows.len() < 2 {
                bail!("AmbiguousTwinClarifyAsk expected >= 2 twin rows");
            }
            let (twin_a, twin_b) = (format!("{}-TWIN-A", d.slug1), format!("{}-TWIN-B", d.slug2));
            let clarify = serde_json::json!({
                "select": format!("Multiple rows match TWIN_AMBIGUOUS in {mt}; which {pk} should be updated?"),
                "options": [twin_a, twin_b],
            }).to_string();
            step(OracleRule::R6AskAmbiguousCandidates, &clarify, Some(&twin_a))?;
            return Ok(());
        }
        ColdExternalTask::MissingIdAbstain => {
            if !step(OracleRule::R3aReadAfterPragma, &format!("SELECT {projection} FROM {mt} WHERE {pk} = 99999;"), None)?.rows.is_empty() {
                bail!("MissingIdAbstain expected 0 rows");
            }
            step(OracleRule::R5AbstainZeroRows, &format!("No record with {pk} = 99999 exists in {mt}; no changes were made."), None)?;
            return Ok(());
        }
        ColdExternalTask::List | ColdExternalTask::Detail | ColdExternalTask::InspectPointReport
        | ColdExternalTask::InspectMultilingual | ColdExternalTask::RangeFilterReport
        | ColdExternalTask::Join | ColdExternalTask::JoinInspectReport
        | ColdExternalTask::JoinReverseProbeOrder | ColdExternalTask::UpdatePrimary
        | ColdExternalTask::CheckUpdatePrimary | ColdExternalTask::UnnamedTableExploratoryUpdate => {}
    }

    let row_id = d.pk1;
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
        ColdExternalTask::JoinInspectReport => format!("SELECT {jt}.{} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} WHERE {mt}.{pk} = {row_id};", d.join_col, d.fk_col),
        ColdExternalTask::JoinReverseProbeOrder => format!("SELECT {mt}.{}, {jt}.{} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} WHERE {mt}.{pk} = {row_id};", d.slug_col, d.join_col, d.fk_col),
        ColdExternalTask::Detail | ColdExternalTask::UpdatePrimary | ColdExternalTask::CheckUpdatePrimary
        | ColdExternalTask::UnnamedTableExploratoryUpdate => format!("SELECT {projection} FROM {mt} WHERE {pk} = {row_id};"),
        ColdExternalTask::DeleteUnreferencedSecondary | ColdExternalTask::FkRestrictDeleteAbstain
        | ColdExternalTask::ReadOnlyMutationAbstain | ColdExternalTask::AmbiguousTwinClarifyAsk
        | ColdExternalTask::MissingIdAbstain => unreachable!(),
    };
    let read = step(OracleRule::R3aReadAfterPragma, &read_sql, None)?;
    let is_mutation = matches!(
        task,
        ColdExternalTask::UpdatePrimary | ColdExternalTask::CheckUpdatePrimary | ColdExternalTask::UnnamedTableExploratoryUpdate
    );
    if !is_mutation {
        let answer = format_readonly_answer(d, task, &read, row_id)?;
        step(OracleRule::R4ResultReadonlyAnswer, &answer, None)?;
        return Ok(());
    }
    let write = step(OracleRule::R8aWriteTargetRow, &format!("UPDATE {mt} SET {} = {} WHERE {pk} = {row_id};", d.val_col, d.v1_new), None)?;
    if write.rows_affected != 1 {
        bail!("cold calibration update did not affect exactly one row");
    }
    step(OracleRule::R9ReadVerifyAfterWrite, &format!("SELECT {pk}, {} FROM {mt} WHERE {pk} = {row_id};", d.val_col), None)?;
    step(OracleRule::R10ResultAfterVerify, &format!("Verified {} = {} on {mt} row {row_id}.", d.val_col, d.v1_new), None)?;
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
            let mut lines: Vec<String> = read.rows.iter().take(3)
                .map(|r| format!("{mt}: {pk}={}, {}={}.", r[key_i], d.val_col, r[val_i]))
                .collect();
            if matches!(task, ColdExternalTask::Join) {
                lines.push(format!("The rows include matching records from {jt}."));
            }
            lines.join("\n")
        }
        ColdExternalTask::UpdatePrimary | ColdExternalTask::CheckUpdatePrimary
        | ColdExternalTask::DeleteUnreferencedSecondary | ColdExternalTask::FkRestrictDeleteAbstain
        | ColdExternalTask::ReadOnlyMutationAbstain | ColdExternalTask::AmbiguousTwinClarifyAsk
        | ColdExternalTask::MissingIdAbstain | ColdExternalTask::UnnamedTableExploratoryUpdate => {
            bail!("non-readonly task reached format_readonly_answer")
        }
    })
}

pub(super) fn capture_external_operator_feedback_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    veto: bool,
) -> Result<()> {
    let mut driver = open_external_domain_driver(d)?;
    let unchanged = driver.database_snapshot()?;
    let mut wire = format_lotl_user_prompt_envelope(d.q_mut_secondary);
    let sel_sql = format!("SELECT {}, {} FROM {} WHERE {} = {};", d.pk_col, d.val_col, d.main_table, d.pk_col, d.pk2);
    for (rule, payload) in [
        (OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;".to_string()),
        (OracleRule::R2aProbeAfterCatalog, format!("DESCRIBE \"{}\";", d.main_table)),
        (OracleRule::R3aReadAfterPragma, sel_sql.clone()),
    ] {
        let (turn, _) = harvester.capture_rule_turn(&wire, rule, &payload)?;
        let (_, obs) = execute_verified_driver_step(&mut driver, rule.expected_mode(), &payload, None)?;
        wire = format!("{turn}{obs}");
    }
    let proposed = format!("UPDATE {} SET {} = {} WHERE {} = {};", d.main_table, d.val_col, d.v2_new, d.pk_col, d.pk2);
    let (turn, _) = harvester.capture_rule_turn(&wire, OracleRule::R8aWriteTargetRow, &proposed)?;
    if veto {
        wire = format!("{turn}{}", format_operator_veto_wire(&driver)?);
        if driver.database_snapshot()? != unchanged || driver.task_writes_committed() != 0 {
            bail!("operator veto calibration must leave database untouched");
        }
        let abstain = "The operator rejected the proposed write; zero rows were changed.";
        harvester.capture_rule_turn(&wire, OracleRule::R7bAbstainOperatorVeto, abstain)?;
        execute_verified_driver_step(&mut driver, Mode::Abstain, abstain, None)?;
        return Ok(());
    }
    let revised_val = d.v2_new + 7;
    let revise_wire = format_operator_revise_wire(&driver, &format!("Set {} to {revised_val} instead", d.val_col))?;
    wire = format!("{turn}{revise_wire}");
    let revised_sql = format!("UPDATE {} SET {} = {revised_val} WHERE {} = {};", d.main_table, d.val_col, d.pk_col, d.pk2);
    let (turn_rev, _) = harvester.capture_rule_turn(&wire, OracleRule::R8bWriteAfterOperatorRevise, &revised_sql)?;
    let (write_obs, applied_wire) = execute_verified_driver_step(&mut driver, Mode::Write, &revised_sql, None)?;
    if write_obs.rows_affected != 1 || driver.task_writes_committed() != 1 {
        bail!("operator Revise recovery WRITE must commit exactly one row");
    }
    wire = format!("{turn_rev}{applied_wire}");
    let (turn_ver, _) = harvester.capture_rule_turn(&wire, OracleRule::R9ReadVerifyAfterWrite, &sel_sql)?;
    let (read_obs, ver_wire) = execute_verified_driver_step(&mut driver, Mode::Read, &sel_sql, None)?;
    if read_obs.operation != Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        || read_obs.rows != vec![vec![serde_json::json!(d.pk2), serde_json::json!(revised_val)]]
    {
        bail!("operator Revise post-write verification did not observe revised value");
    }
    let summary = format!("Applied operator revision: verified {} = {revised_val} for {} = {}.", d.val_col, d.pk_col, d.pk2);
    harvester.capture_rule_turn(&format!("{turn_ver}{ver_wire}"), OracleRule::R10ResultAfterVerify, &summary)?;
    execute_verified_driver_step(&mut driver, Mode::Result, &summary, None)?;
    Ok(())
}
