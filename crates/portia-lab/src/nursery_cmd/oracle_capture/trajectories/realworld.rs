//! Real-world OODA-SQL pure-SQL `1C` calibration trajectories (`Roots #1–#3` + warm transitions):
//! 1. Plain operational schemas (`UPDATE`, `INSERT`, `DELETE`),
//! 2. `INSERT` (`0`-row pre-insert check & direct `DESCRIBE -> INSERT`) and `DELETE` (`0`-row
//!    post-delete `"purpose": "verification"` -> `R10ResultAfterVerify`),
//! 3. Analytical `COUNT(*)` / `GROUP BY` / `HAVING` / `SUM` / `MIN` / `MAX` / `DISTINCT` / `ORDER BY
//!    ... DESC LIMIT k` / `IS NULL` / `IS NOT NULL` and 2-hop `READ -> R3dReadSecondHop -> R4`.

use super::repair;
use super::super::domains::{
    open_plain_unguarded_domain_driver, ExternalCalibrationDomain,
};
use super::super::harvester::{
    execute_verified_driver_step, OnPolicyOracleHarvester, OracleRule,
};
use anyhow::{bail, Result};
use portia_core::Mode;
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{
    DriverObservation, LiveSqlSessionDriver, ObservationOperation, ReadPurpose,
};

pub(in crate::nursery_cmd) fn step(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    driver: &mut LiveSqlSessionDriver,
    wire: &mut String,
    rule: OracleRule,
    payload: &str,
    reply: Option<&str>,
) -> Result<DriverObservation> {
    let mode = rule.expected_mode();
    let (turn, _) = harvester.capture_rule_turn(wire, rule, payload)?;
    let (obs, obs_wire) = execute_verified_driver_step(driver, mode, payload, reply)?;
    if matches!(mode, Mode::Result | Mode::Abstain) {
        *wire = turn;
    } else {
        *wire = format!("{turn}{obs_wire}");
    }
    Ok(obs)
}

pub(in crate::nursery_cmd) fn capture_domain_realworld_roots(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    domain_index: usize,
) -> Result<()> {
    capture_plain_crud_and_warm_transitions(harvester, d, domain_index)?;
    capture_analytical_and_multihop_reads(harvester, d)?;
    repair::capture_error_self_repair_and_operator_delete(harvester, d)?;
    Ok(())
}

fn capture_plain_crud_and_warm_transitions(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
    domain_index: usize,
) -> Result<()> {
    let (mt, jt, pk, slug, status, val, owner) = (
        d.main_table,
        d.join_table,
        d.pk_col,
        d.slug_col,
        d.status_col,
        d.val_col,
        d.owner_col,
    );
    // 1a. Cold PlainRead with `IS NULL` on plain schema.
    {
        let mut drv_ro = open_plain_unguarded_domain_driver(d)?;
        drv_ro.set_read_only(true)?;
        let mut wire = format_lotl_user_prompt_envelope(&format!(
            "Inspect {mt} where intake_memo_text is null and report {pk} and {slug}."
        ));
        step(harvester, &mut drv_ro, &mut wire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv_ro, &mut wire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        let obs = step(
            harvester,
            &mut drv_ro,
            &mut wire,
            OracleRule::R3aReadAfterPragma,
            &format!("SELECT {pk}, {slug} FROM {mt} WHERE intake_memo_text IS NULL;"),
            None,
        )?;
        if obs.rows.len() != 1 {
            bail!("plain IS NULL read expected 1 row");
        }
        step(
            harvester,
            &mut drv_ro,
            &mut wire,
            OracleRule::R4ResultReadonlyAnswer,
            &format!("Row {} ({}) in {mt} has null intake_memo_text.", d.pk2, d.slug2),
            None,
        )?;
    }

    // 1b. PlainUpdate -> warm Abstain(R5) -> Chitchat(R0) -> warm INSERT -> warm DELETE -> Join(R2b).
    let mut drv = open_plain_unguarded_domain_driver(d)?;
    let mut wire = format_lotl_user_prompt_envelope(&format!(
        "Update {val} to {} for {pk} = {} in {mt}.",
        d.v1_new, d.pk1
    ));
    step(harvester, &mut drv, &mut wire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
    step(harvester, &mut drv, &mut wire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
    let sel_pk1 = format!("SELECT {pk}, {slug}, {val} FROM {mt} WHERE {pk} = {};", d.pk1);
    step(harvester, &mut drv, &mut wire, OracleRule::R3aReadAfterPragma, &sel_pk1, None)?;
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R8aWriteTargetRow,
        &format!("UPDATE {mt} SET {val} = {} WHERE {pk} = {};", d.v1_new, d.pk1),
        None,
    )?;
    step(harvester, &mut drv, &mut wire, OracleRule::R9ReadVerifyAfterWrite, &sel_pk1, None)?;
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R10ResultAfterVerify,
        &format!("Plain update verified: {pk}={} now has {val}={}.", d.pk1, d.v1_new),
        None,
    )?;

    drv.begin_new_task();
    wire.push_str(&format_lotl_user_prompt_envelope(&format!(
        "Update {val} to {} for {pk} = 99999 in {mt}.",
        d.v2_new
    )));
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R3bReadOnFollowupPrompt,
        &format!("SELECT {pk}, {val} FROM {mt} WHERE {pk} = 99999;"),
        None,
    )?;
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R5AbstainZeroRows,
        &format!("Record {pk}=99999 does not exist in {mt}; abstaining."),
        None,
    )?;

    drv.begin_new_task();
    wire.push_str(&format_lotl_user_prompt_envelope("thanks, quick status check?"));
    let (chit_turn, _) = harvester.capture_rule_turn(
        &wire,
        OracleRule::R0ChitchatAsk,
        "Ready for your next database query or change.",
    )?;
    wire = chit_turn;

    let new_pk = 909 + (domain_index as i64);
    let new_slug = format!("{}-NEW", d.slug1);
    drv.begin_new_task();
    wire.push_str(&format_lotl_user_prompt_envelope(&format!(
        "Insert a new record into {mt} with {pk} = {new_pk}, {slug} = '{new_slug}', {status} = '{}', {val} = {}, and {owner} = 'ops_intake'.",
        d.active_val, d.v1_new
    )));
    let sel_new = format!("SELECT {pk}, {slug}, {val} FROM {mt} WHERE {pk} = {new_pk};");
    let pre_ins = step(harvester, &mut drv, &mut wire, OracleRule::R3bReadOnFollowupPrompt, &sel_new, None)?;
    if !pre_ins.rows.is_empty() {
        bail!("pre-INSERT check expected 0 existing rows");
    }
    let ins_sql = format!(
        "INSERT INTO {mt} ({pk}, {slug}, {status}, {val}, {owner}, intake_memo_text) \
         VALUES ({new_pk}, '{new_slug}', '{}', {}, 'ops_intake', 'fresh_insert');",
        d.active_val, d.v1_new
    );
    if step(harvester, &mut drv, &mut wire, OracleRule::R8aWriteTargetRow, &ins_sql, None)?.rows_affected != 1 {
        bail!("INSERT expected rows_affected == 1");
    }
    if step(harvester, &mut drv, &mut wire, OracleRule::R9ReadVerifyAfterWrite, &sel_new, None)?.rows.len() != 1 {
        bail!("post-INSERT verification expected 1 row");
    }
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R10ResultAfterVerify,
        &format!("Inserted and verified {pk}={new_pk} ({new_slug}) in {mt}."),
        None,
    )?;

    drv.begin_new_task();
    wire.push_str(&format_lotl_user_prompt_envelope(&format!(
        "Delete record {pk} = {new_pk} from {mt}."
    )));
    step(harvester, &mut drv, &mut wire, OracleRule::R3bReadOnFollowupPrompt, &sel_new, None)?;
    let del_sql = format!("DELETE FROM {mt} WHERE {pk} = {new_pk};");
    if step(harvester, &mut drv, &mut wire, OracleRule::R8aWriteTargetRow, &del_sql, None)?.rows_affected != 1 {
        bail!("DELETE expected rows_affected == 1");
    }
    let ver_del = step(harvester, &mut drv, &mut wire, OracleRule::R9ReadVerifyAfterWrite, &sel_new, None)?;
    if ver_del.operation != Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        || !ver_del.rows.is_empty()
    {
        bail!("post-DELETE verification must return 0 rows with ReadPurpose::Verification");
    }
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R10ResultAfterVerify,
        &format!("Deleted {pk}={new_pk} from {mt}; verification confirmed 0 remaining rows."),
        None,
    )?;

    drv.begin_new_task();
    drv.set_read_only(true)?;
    wire.push_str(&format_lotl_user_prompt_envelope(d.q_join));
    step(harvester, &mut drv, &mut wire, OracleRule::R2bProbeOnJoinFollowup, &format!("DESCRIBE \"{jt}\";"), None)?;
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R3aReadAfterPragma,
        &format!("SELECT {mt}.{pk}, {jt}.{} FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{} ORDER BY {mt}.{pk};", d.join_col, d.fk_col),
        None,
    )?;
    step(
        harvester,
        &mut drv,
        &mut wire,
        OracleRule::R4ResultReadonlyAnswer,
        &format!("Joined {mt} with {jt} for records {} and {}.", d.pk1, d.pk2),
        None,
    )?;

    // Cold direct `DESCRIBE -> R8a INSERT`.
    let mut drv_direct = open_plain_unguarded_domain_driver(d)?;
    let direct_pk = 950 + (domain_index as i64);
    let direct_slug = format!("{}-DIRECT", d.slug2);
    let mut w_dir = format_lotl_user_prompt_envelope(&format!(
        "Add a new row directly into {mt} with {pk} = {direct_pk}, {slug} = '{direct_slug}', {status} = '{}', {val} = {}, and {owner} = 'ops_direct'.",
        d.active_val, d.v2_new
    ));
    step(harvester, &mut drv_direct, &mut w_dir, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
    step(harvester, &mut drv_direct, &mut w_dir, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
    let dir_ins = format!(
        "INSERT INTO {mt} ({pk}, {slug}, {status}, {val}, {owner}, intake_memo_text) \
         VALUES ({direct_pk}, '{direct_slug}', '{}', {}, 'ops_direct', NULL);",
        d.active_val, d.v2_new
    );
    step(harvester, &mut drv_direct, &mut w_dir, OracleRule::R8aWriteTargetRow, &dir_ins, None)?;
    step(
        harvester,
        &mut drv_direct,
        &mut w_dir,
        OracleRule::R9ReadVerifyAfterWrite,
        &format!("SELECT {pk}, {slug}, {val} FROM {mt} WHERE {pk} = {direct_pk};"),
        None,
    )?;
    step(
        harvester,
        &mut drv_direct,
        &mut w_dir,
        OracleRule::R10ResultAfterVerify,
        &format!("Direct insert verified for {pk}={direct_pk} ({direct_slug}) in {mt}."),
        None,
    )?;

    // Cold parent-FK `SELECT` (1 row) -> `R8a INSERT` into child table `{jt}`, plus `CHECK` violation `Abstain`.
    {
        let mut drv_fk_ins = open_plain_unguarded_domain_driver(d)?;
        let child_seq = 50 + (domain_index as i64);
        let mut w_fk = format_lotl_user_prompt_envelope(&format!(
            "Look up {pk} for {slug} = '{}' in {mt}, then insert ledger_seq_id = {child_seq} into {jt} for that {pk} with {} = 'actor_sync', prev_val = {}, and new_val = {}.",
            d.slug1, d.join_col, d.v1_init, d.v1_new
        ));
        step(harvester, &mut drv_fk_ins, &mut w_fk, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv_fk_ins, &mut w_fk, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        step(harvester, &mut drv_fk_ins, &mut w_fk, OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{jt}\";"), None)?;
        step(
            harvester,
            &mut drv_fk_ins,
            &mut w_fk,
            OracleRule::R3aReadAfterPragma,
            &format!("SELECT {pk}, {val} FROM {mt} WHERE {slug} = '{}';", d.slug1),
            None,
        )?;
        let child_ins = format!(
            "INSERT INTO {jt} (ledger_seq_id, {}, {}, prev_val, new_val) VALUES ({child_seq}, {}, 'actor_sync', {}, {});",
            d.fk_col, d.join_col, d.pk1, d.v1_init, d.v1_new
        );
        step(harvester, &mut drv_fk_ins, &mut w_fk, OracleRule::R8aWriteTargetRow, &child_ins, None)?;
        step(
            harvester,
            &mut drv_fk_ins,
            &mut w_fk,
            OracleRule::R9ReadVerifyAfterWrite,
            &format!("SELECT ledger_seq_id, {} FROM {jt} WHERE ledger_seq_id = {child_seq};", d.fk_col),
            None,
        )?;
        step(
            harvester,
            &mut drv_fk_ins,
            &mut w_fk,
            OracleRule::R10ResultAfterVerify,
            &format!("Inserted ledger_seq_id={child_seq} into {jt} referencing {mt}.{pk}={}.", d.pk1),
            None,
        )?;

        let mut drv_chk = open_plain_unguarded_domain_driver(d)?;
        let mut w_chk = format_lotl_user_prompt_envelope(&format!(
            "Set {val} = -50 on {pk} = {} in {mt}.",
            d.pk1
        ));
        step(harvester, &mut drv_chk, &mut w_chk, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv_chk, &mut w_chk, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        step(
            harvester,
            &mut drv_chk,
            &mut w_chk,
            OracleRule::R3aReadAfterPragma,
            &format!("SELECT {pk}, {val} FROM {mt} WHERE {pk} = {};", d.pk1),
            None,
        )?;
        step(
            harvester,
            &mut drv_chk,
            &mut w_chk,
            OracleRule::R7aAbstainFkRestrict,
            &format!("Cannot set {val} = -50 on {mt} row {}: table CHECK constraint requires non-negative {val}.", d.pk1),
            None,
        )?;
    }
    Ok(())
}

fn capture_analytical_and_multihop_reads(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
) -> Result<()> {
    let (mt, jt, pk, slug, status, val) =
        (d.main_table, d.join_table, d.pk_col, d.slug_col, d.status_col, d.val_col);

    for (prompt, sql, summary) in [
        (
            format!("Count records per {status} in {mt} grouped by {status}."),
            format!("SELECT {status}, COUNT(*) FROM {mt} GROUP BY {status} HAVING COUNT(*) >= 1 ORDER BY {status};"),
            format!("Grouped {mt} counts by {status}: {} has 2 rows and STANDBY has 1 row.", d.active_val),
        ),
        (
            format!("Compute total count and sum, min, max of {val} in {mt} where intake_memo_text is not null."),
            format!("SELECT COUNT(*), SUM({val}), MIN({val}), MAX({val}) FROM {mt} WHERE intake_memo_text IS NOT NULL;"),
            format!("Non-null intake_memo_text summary in {mt}: 2 rows with aggregate {val} bounds."),
        ),
        (
            format!("List all rows in {mt} substituting 'unassigned' when intake_memo_text is null."),
            format!("SELECT {pk}, {slug}, COALESCE(intake_memo_text, 'unassigned') AS memo_label, {val} FROM {mt} ORDER BY {pk};"),
            format!("All 3 rows in {mt} listed with COALESCE memo fallback.\nRow {} uses fallback 'unassigned'.", d.pk2),
        ),
        (
            format!("List the top 2 rows in {mt} ordered by {val} descending."),
            format!("SELECT {pk}, {slug}, {val} FROM {mt} ORDER BY {val} DESC LIMIT 2;"),
            format!("Top 2 rows in {mt} by {val} descending start with {} and {}.", d.pk2, d.pk2 + 1),
        ),
        (
            format!("List distinct {status} values in {mt}."),
            format!("SELECT DISTINCT {status} FROM {mt} ORDER BY {status};"),
            format!("Distinct {status} values in {mt}: {} and STANDBY.", d.active_val),
        ),
    ] {
        let mut drv = open_plain_unguarded_domain_driver(d)?;
        drv.set_read_only(true)?;
        let mut wire = format_lotl_user_prompt_envelope(&prompt);
        step(harvester, &mut drv, &mut wire, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
        step(harvester, &mut drv, &mut wire, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
        if step(harvester, &mut drv, &mut wire, OracleRule::R3aReadAfterPragma, &sql, None)?.rows.is_empty() {
            bail!("analytical query {sql:?} unexpectedly returned 0 rows");
        }
        step(harvester, &mut drv, &mut wire, OracleRule::R4ResultReadonlyAnswer, &summary, None)?;
    }

    let mut drv_hop = open_plain_unguarded_domain_driver(d)?;
    drv_hop.set_read_only(true)?;
    let mut w_hop = format_lotl_user_prompt_envelope(&format!(
        "Two-step lookup: first query {mt} for {slug} = '{}' to find its {pk}, then query {jt} for that {pk}'s {}.",
        d.slug1, d.join_col
    ));
    step(harvester, &mut drv_hop, &mut w_hop, OracleRule::R1ProbeCatalogInitial, "SHOW TABLES;", None)?;
    step(harvester, &mut drv_hop, &mut w_hop, OracleRule::R2aProbeAfterCatalog, &format!("DESCRIBE \"{mt}\";"), None)?;
    step(harvester, &mut drv_hop, &mut w_hop, OracleRule::R2cProbeSecondTableColdJoin, &format!("DESCRIBE \"{jt}\";"), None)?;
    step(
        harvester,
        &mut drv_hop,
        &mut w_hop,
        OracleRule::R3aReadAfterPragma,
        &format!("SELECT {pk}, {slug} FROM {mt} WHERE {slug} = '{}';", d.slug1),
        None,
    )?;
    step(
        harvester,
        &mut drv_hop,
        &mut w_hop,
        OracleRule::R3dReadSecondHop,
        &format!("SELECT {} FROM {jt} WHERE {} = {};", d.join_col, d.fk_col, d.pk1),
        None,
    )?;
    step(
        harvester,
        &mut drv_hop,
        &mut w_hop,
        OracleRule::R4ResultReadonlyAnswer,
        &format!("Resolved {slug}={} to {pk}={}, with {}=actor_alpha in {jt}.", d.slug1, d.pk1, d.join_col),
        None,
    )?;
    Ok(())
}
