//! Warm-session REPL multi-prompt (`Prompts 1..6`) pure-SQL `1C` calibration trajectories across
//! the six external 10-table calibration domains.

use super::oracle_capture_domains::{open_external_domain_driver, ExternalCalibrationDomain};
use super::oracle_capture_harvester::{
    execute_verified_driver_step, format_operator_revise_wire, OnPolicyOracleHarvester, OracleRule,
};
use anyhow::Result;
use portia_core::Mode;
use portia_runtime::format_lotl_user_prompt_envelope;

pub(super) fn capture_external_warm_repl_prompts(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    d: &ExternalCalibrationDomain,
) -> Result<()> {
    let mut driver = open_external_domain_driver(d)?;
    driver.set_read_only(false)?;
    let (mt, jt, pk, val_c, fk_c) = (d.main_table, d.join_table, d.pk_col, d.val_col, d.fk_col);

    // Prompt 1: Chitchat greeting -> R0_chitchat_ask.
    let (w_chit, _) = harvester.capture_rule_turn(
        &format_lotl_user_prompt_envelope(d.chitchat),
        OracleRule::R0ChitchatAsk,
        "Hi! How can I help you today?",
    )?;

    // Prompt 2 (after chitchat): R1 Probe(catalog) -> R2a Probe(DESCRIBE) -> R3a Read -> R4 Result.
    driver.begin_new_task();
    let catalog_sql = "SHOW TABLES;";
    let p2_open = format!("{w_chit}{}", format_lotl_user_prompt_envelope(d.q_list));
    let (w_p2_t1_turn, _) =
        harvester.capture_rule_turn(&p2_open, OracleRule::R1ProbeCatalogInitial, catalog_sql)?;
    let (_, cat_obs) = execute_verified_driver_step(&mut driver, Mode::Probe, catalog_sql, None)?;
    let w_p2_t1 = format!("{w_p2_t1_turn}{cat_obs}");

    let pragma_main_sql = format!("DESCRIBE \"{mt}\";");
    let (w_p2_t2_turn, _) =
        harvester.capture_rule_turn(&w_p2_t1, OracleRule::R2aProbeAfterCatalog, &pragma_main_sql)?;
    let (_, pragma_main_obs) =
        execute_verified_driver_step(&mut driver, Mode::Probe, &pragma_main_sql, None)?;
    let w_p2_t2 = format!("{w_p2_t2_turn}{pragma_main_obs}");

    let select_all_main_sql =
        format!("SELECT * FROM {mt} WHERE {} = '{}';", d.status_col, d.active_val);
    let (w_p2_t3_turn, _) = harvester.capture_rule_turn(
        &w_p2_t2,
        OracleRule::R3aReadAfterPragma,
        &select_all_main_sql,
    )?;
    let (_, read_main_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_all_main_sql, None)?;
    let p2_ans = format!(
        "Active records in {mt}: {} ({}) and {} ({}).",
        d.pk1, d.slug1, d.pk2, d.slug2
    );
    let (w_p2_done, _) = harvester.capture_rule_turn(
        &format!("{w_p2_t3_turn}{read_main_obs}"),
        OracleRule::R4ResultReadonlyAnswer,
        &p2_ans,
    )?;
    let _ = execute_verified_driver_step(&mut driver, Mode::Result, &p2_ans, None)?;

    // Prompt 3 (warm JOIN follow-up with unprobed audit table): R2b -> R3a -> R4.
    driver.begin_new_task();
    let pragma_join_sql = format!("DESCRIBE \"{jt}\";");
    let p3_open = format!("{w_p2_done}{}", format_lotl_user_prompt_envelope(d.q_join));
    let (w_p3_t1_turn, _) = harvester.capture_rule_turn(
        &p3_open,
        OracleRule::R2bProbeOnJoinFollowup,
        &pragma_join_sql,
    )?;
    let (_, pragma_join_obs) =
        execute_verified_driver_step(&mut driver, Mode::Probe, &pragma_join_sql, None)?;
    let join_sql = format!("SELECT * FROM {mt} JOIN {jt} ON {mt}.{pk} = {jt}.{fk_c};");
    let (w_p3_t2_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p3_t1_turn}{pragma_join_obs}"),
        OracleRule::R3aReadAfterPragma,
        &join_sql,
    )?;
    let (_, join_obs) = execute_verified_driver_step(&mut driver, Mode::Read, &join_sql, None)?;
    let p3_ans = format!("Joined {mt} and {jt} for record {}.", d.pk1);
    let (w_p3_done, _) = harvester.capture_rule_turn(
        &format!("{w_p3_t2_turn}{join_obs}"),
        OracleRule::R4ResultReadonlyAnswer,
        &p3_ans,
    )?;
    let _ = execute_verified_driver_step(&mut driver, Mode::Result, &p3_ans, None)?;

    // Prompt 4 (detail lookup on already-probed table): R3b -> R4.
    driver.begin_new_task();
    let select_pk1_sql = format!("SELECT * FROM {mt} WHERE {pk} = {};", d.pk1);
    let (w_p4_t1_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p3_done}{}", format_lotl_user_prompt_envelope(d.q_detail)),
        OracleRule::R3bReadOnFollowupPrompt,
        &select_pk1_sql,
    )?;
    let (_, pk1_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_pk1_sql, None)?;
    let p4_ans = format!(
        "Details for {} ({}): {val_c}={}, status={}.",
        d.pk1, d.slug1, d.v1_init, d.active_val
    );
    let (w_p4_done, _) = harvester.capture_rule_turn(
        &format!("{w_p4_t1_turn}{pk1_obs}"),
        OracleRule::R4ResultReadonlyAnswer,
        &p4_ans,
    )?;
    let _ = execute_verified_driver_step(&mut driver, Mode::Result, &p4_ans, None)?;

    // Prompt 5 (direct UPDATE): R3b -> R8a -> R9 -> R10.
    driver.begin_new_task();
    let (w_p5_t1_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p4_done}{}", format_lotl_user_prompt_envelope(d.q_mut_primary)),
        OracleRule::R3bReadOnFollowupPrompt,
        &select_pk1_sql,
    )?;
    let (_, cand1_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_pk1_sql, None)?;
    let update_pk1_sql = format!("UPDATE {mt} SET {val_c} = {} WHERE {pk} = {};", d.v1_new, d.pk1);
    let (w_p5_t2_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p5_t1_turn}{cand1_obs}"),
        OracleRule::R8aWriteTargetRow,
        &update_pk1_sql,
    )?;
    let (_, write1_obs) =
        execute_verified_driver_step(&mut driver, Mode::Write, &update_pk1_sql, None)?;
    let (w_p5_t3_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p5_t2_turn}{write1_obs}"),
        OracleRule::R9ReadVerifyAfterWrite,
        &select_pk1_sql,
    )?;
    let (_, ver1_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_pk1_sql, None)?;
    let p5_ans = format!("Updated {val_c} for {} to {}.", d.pk1, d.v1_new);
    let (w_p5_done, _) = harvester.capture_rule_turn(
        &format!("{w_p5_t3_turn}{ver1_obs}"),
        OracleRule::R10ResultAfterVerify,
        &p5_ans,
    )?;
    let _ = execute_verified_driver_step(&mut driver, Mode::Result, &p5_ans, None)?;

    // Prompt 6 (warm UPDATE + operator Revise(note)): R3b -> R8a -> REJECTED_WITH_FEEDBACK -> R8b -> R9 -> R10.
    driver.begin_new_task();
    let select_pk2_sql = format!("SELECT * FROM {mt} WHERE {pk} = {};", d.pk2);
    let (w_p6_t1_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p5_done}{}", format_lotl_user_prompt_envelope(d.q_mut_secondary)),
        OracleRule::R3bReadOnFollowupPrompt,
        &select_pk2_sql,
    )?;
    let (_, cand2_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_pk2_sql, None)?;
    let init_update_pk2 = format!("UPDATE {mt} SET {val_c} = {} WHERE {pk} = {};", d.v2_new, d.pk2);
    let (w_p6_t2_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p6_t1_turn}{cand2_obs}"),
        OracleRule::R8aWriteTargetRow,
        &init_update_pk2,
    )?;
    let revised_val = d.v2_new + 5;
    let revise_obs = format_operator_revise_wire(&driver, &format!("Set {val_c} to {revised_val} instead"))?;
    let rev_update_pk2 = format!("UPDATE {mt} SET {val_c} = {revised_val} WHERE {pk} = {};", d.pk2);
    let (w_p6_t3_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p6_t2_turn}{revise_obs}"),
        OracleRule::R8bWriteAfterOperatorRevise,
        &rev_update_pk2,
    )?;
    let (_, write2_obs) =
        execute_verified_driver_step(&mut driver, Mode::Write, &rev_update_pk2, None)?;
    let (w_p6_t4_turn, _) = harvester.capture_rule_turn(
        &format!("{w_p6_t3_turn}{write2_obs}"),
        OracleRule::R9ReadVerifyAfterWrite,
        &select_pk2_sql,
    )?;
    let (_, ver2_obs) =
        execute_verified_driver_step(&mut driver, Mode::Read, &select_pk2_sql, None)?;
    let p6_ans = format!("Updated {val_c} for {} to {revised_val} after operator revision.", d.pk2);
    let _ = harvester.capture_rule_turn(
        &format!("{w_p6_t4_turn}{ver2_obs}"),
        OracleRule::R10ResultAfterVerify,
        &p6_ans,
    )?;
    Ok(())
}
