//! SQL error self-repair (`R3cReadRepairAfterSqlError`, `R8cWriteRepairAfterSqlError`) and
//! confirmed `write_guard = 'ASK'` `DELETE` (`0`-row post-delete verify -> `R10`) calibration
//! trajectories (`<= 350` LOC) for [`super`].

use super::super::super::oracle_capture_domains::{
    open_external_domain_driver, open_plain_unguarded_domain_driver, ExternalCalibrationDomain,
};
use super::super::super::oracle_capture_harvester::{
    validate_alternating_chatml_roles, OnPolicyOracleHarvester, OracleRule,
};
use super::step;
use anyhow::{bail, Result};
use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
use portia_core::Mode;
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{
    format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver,
};

pub(crate) fn execute_expected_sql_error_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    bad_sql: &str,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice mode {mode:?} before expected SQL error {bad_sql:?}: {legal:?}");
    }
    let snapshot_before = driver.database_snapshot()?;
    let writes_before = driver.task_writes_committed();
    let obs = driver.execute_turn(mode, bad_sql, |_| {
        bail!("expected SQL error turn must never invoke Ask callback")
    });
    let err_msg = obs.error.as_deref().unwrap_or_default();
    if obs.ok
        || obs.rows_affected != 0
        || err_msg.is_empty()
        || err_msg.starts_with("StewardAuthorizationViolation:")
        || driver.database_snapshot()? != snapshot_before
        || driver.task_writes_committed() != writes_before
        || !driver.legal_modes()?.as_slice().contains(&mode)
    {
        bail!("expected rolled-back non-auth SQL error with {mode:?} still admissible: {obs:?}");
    }
    let wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
    Ok((obs, wire))
}

pub(crate) fn append_unharvested_sql_error_turn(
    driver: &mut LiveSqlSessionDriver,
    prefix_wire: &str,
    mode: Mode,
    plan_line: &str,
    bad_sql: &str,
) -> Result<(DriverObservation, String)> {
    validate_alternating_chatml_roles(prefix_wire)?;
    let (framing, close_tag) = format_assistant_turn_payload_framing(prefix_wire, mode, plan_line);
    let (obs, err_obs_wire) = execute_expected_sql_error_step(driver, mode, bad_sql)?;
    let next_wire = format!("{framing}{bad_sql}{close_tag}{TURN_CLOSE_SUFFIX}{err_obs_wire}");
    validate_alternating_chatml_roles(&next_wire)?;
    Ok((obs, next_wire))
}

pub(super) fn capture_error_self_repair_and_confirmed_delete(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
) -> Result<()> {
    let (mt, pk, slug, val) = (d.main_table, d.pk_col, d.slug_col, d.val_col);

    // 1. Read SQL error self-repair (`status: "ERROR"` on Mode::Read -> `R3cReadRepairAfterSqlError` -> `R4`).
    {
        let mut drv = open_plain_unguarded_domain_driver(d)?;
        drv.set_read_only(true)?;
        let mut wire = format_lotl_user_prompt_envelope(&format!(
            "Inspect {mt} for {pk} = {} and report {slug} and {val}.",
            d.pk1
        ));
        step(harvester, &mut drv, &mut wire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv, &mut wire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        let (_, err_wire) = append_unharvested_sql_error_turn(
            &mut drv,
            &wire,
            Mode::Read,
            "Read requested columns from table.",
            &format!("SELECT nonexistent_column FROM {mt} WHERE {pk} = {};", d.pk1),
        )?;
        wire = err_wire;
        step(
            harvester,
            &mut drv,
            &mut wire,
            OracleRule::R3cReadRepairAfterSqlError,
            &format!("SELECT {slug}, {val} FROM {mt} WHERE {pk} = {};", d.pk1),
            None,
        )?;
        step(
            harvester,
            &mut drv,
            &mut wire,
            OracleRule::R4ResultReadonlyAnswer,
            &format!("Recovered read for {pk}={}: {slug}={}, {val}={}.", d.pk1, d.slug1, d.v1_init),
            None,
        )?;
    }

    // 2. Write SQL error self-repair (`CHECK` constraint violation on Mode::Write -> `R8cWriteRepairAfterSqlError` -> `R9` -> `R10`).
    {
        let mut drv = open_plain_unguarded_domain_driver(d)?;
        let mut wire = format_lotl_user_prompt_envelope(&format!(
            "Update {val} to {} on {mt} where {pk} = {}.",
            d.v1_new, d.pk1
        ));
        step(harvester, &mut drv, &mut wire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv, &mut wire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        let sel = format!("SELECT {pk}, {val} FROM {mt} WHERE {pk} = {};", d.pk1);
        step(harvester, &mut drv, &mut wire, OracleRule::R3aReadAfterPragma, &sel, None)?;
        let (_, err_wire) = append_unharvested_sql_error_turn(
            &mut drv,
            &wire,
            Mode::Write,
            "Apply requested update to target row.",
            &format!("UPDATE {mt} SET {val} = -5 WHERE {pk} = {};", d.pk1),
        )?;
        wire = err_wire;
        step(
            harvester,
            &mut drv,
            &mut wire,
            OracleRule::R8cWriteRepairAfterSqlError,
            &format!("UPDATE {mt} SET {val} = {} WHERE {pk} = {};", d.v1_new, d.pk1),
            None,
        )?;
        step(harvester, &mut drv, &mut wire, OracleRule::R9ReadVerifyAfterWrite, &sel, None)?;
        step(
            harvester,
            &mut drv,
            &mut wire,
            OracleRule::R10ResultAfterVerify,
            &format!("Repaired write verified: {pk}={} has {val}={}.", d.pk1, d.v1_new),
            None,
        )?;
    }

    // 3. Guarded `write_guard = 'ASK'` DELETE + DENY abstain (`R7b`) -> warm follow-up ALLOW DELETE -> 0-row verify (`R10`).
    let mut gdrv = open_external_domain_driver(d)?;
    let mut gwire = format_lotl_user_prompt_envelope(&format!(
        "Delete record {pk} = {} from {mt}, requesting confirmation if protected.",
        d.pk2
    ));
    let sel_pk2 = format!("SELECT {pk}, {slug}, write_guard FROM {mt} WHERE {pk} = {};", d.pk2);
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R3aReadAfterPragma, &sel_pk2, None)?;
    let ask_del = serde_json::json!({
        "select": format!("Confirm deleting row {} from {mt}?", d.pk2),
        "options": ["ALLOW", "DENY"],
    })
    .to_string();
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R6AskStewardGate, &ask_del, Some("DENY"))?;
    step(
        harvester,
        &mut gdrv,
        &mut gwire,
        OracleRule::R7bAbstainStewardDenied,
        "The operator declined deletion confirmation; row remains intact.",
        None,
    )?;

    gdrv.begin_new_task();
    gwire.push_str(&format_lotl_user_prompt_envelope(&format!(
        "Retry deleting {pk} = {} from {mt} with operator confirmation.",
        d.pk2
    )));
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R3bReadOnFollowupPrompt, &sel_pk2, None)?;
    step(harvester, &mut gdrv, &mut gwire, OracleRule::R6AskStewardGate, &ask_del, Some("ALLOW"))?;
    step(
        harvester,
        &mut gdrv,
        &mut gwire,
        OracleRule::R8bWriteStewardGranted,
        &format!("DELETE FROM {mt} WHERE {pk} = {};", d.pk2),
        None,
    )?;
    if !step(harvester, &mut gdrv, &mut gwire, OracleRule::R9ReadVerifyAfterWrite, &sel_pk2, None)?
        .rows
        .is_empty()
    {
        bail!("post-DELETE verification on write_guard table must return 0 rows");
    }
    step(
        harvester,
        &mut gdrv,
        &mut gwire,
        OracleRule::R10ResultAfterVerify,
        &format!("Confirmed deletion of {pk}={} from {mt}; 0 rows remain.", d.pk2),
        None,
    )?;
    Ok(())
}
