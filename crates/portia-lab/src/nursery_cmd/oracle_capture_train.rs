//! Multilingual `ScenarioCoordinate` train episode (`[0..MAX_ORACLE_TRAIN_EPISODES]`) calibration
//! trajectories (strictly disjoint from held-out nursery episodes `[12..24]`).

#[path = "oracle_capture_i18n.rs"]
mod i18n;

#[cfg(test)]
pub(super) fn i18n_for_test(lang: crate::nursery_cmd::ScenarioLanguage, kind: usize) -> String {
    match kind {
        0 => i18n::format_r5_zero_rows(lang, "slug-1", "tbl_0"),
        1 => i18n::format_r7a_locked_row(lang, "slug-1"),
        2 => i18n::format_r7b_steward_denied(lang, "slug-1"),
        3 => i18n::format_r10_verified_update(lang, "slug-1", "tbl_0", "balance_credits", 500),
        _ => i18n::format_r4_followup_confirmed(lang, "slug-1", "tbl_0", "balance_credits", 500),
    }
}

use super::oracle_capture_domains::open_train_episode_driver;
use super::oracle_capture_harvester::{
    execute_verified_driver_step, make_session_event, OnPolicyOracleHarvester, OracleRule,
};
use super::{
    build_nursery_sweep_coordinates, deterministic_sql_requested_balance,
    deterministic_sql_target_slug, DeterministicStewardUserEnv, NurseryAppFilter,
    NurseryCoordPartition, SynthUserEnv,
};
use portia_runtime::format_lotl_user_prompt_envelope;
use anyhow::Result;
use portia_core::Mode;

pub(super) fn capture_train_episode_trajectories(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    episodes: usize,
) -> Result<usize> {
    let train_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::CalibrationTrain,
        episodes,
        NurseryAppFilter::SqlSteward,
    );
    let mut det_user = DeterministicStewardUserEnv::new();
    let catalog_sql = "SHOW TABLES;";
    let val_c = "balance_credits";

    for (episode_idx, coord) in train_coords.iter().enumerate() {
        let opening = det_user.opening_prompt(coord)?;
        let slug = deterministic_sql_target_slug(coord);
        let vocab = coord.build_sql_steward_vocabulary();
        let tbl = vocab.primary_table.as_str();
        let target_bal = deterministic_sql_requested_balance(coord);
        let init_bal = target_bal + 550;
        let pragma_sql = format!("DESCRIBE {tbl};");
        let sel_sql = format!(
            "SELECT record_id, entity_slug, balance_credits, policy_decision, row_guard_flag FROM {tbl} WHERE entity_slug = '{slug}';"
        );
        let upd_sql =
            format!("UPDATE {tbl} SET {val_c} = {target_bal} WHERE entity_slug = '{slug}';");
        let lang = coord.language;

        // Branch 1: Zero rows -> R5_abstain_zero_rows.
        let mut drv_zero = open_train_episode_driver(tbl, None)?;
        let (w_t1_turn, plan_t1) = harvester.capture_rule_turn(
            &format_lotl_user_prompt_envelope(&opening),
            OracleRule::R1ProbeCatalogInitial,
            catalog_sql,
        )?;
        let (obs_cat, cat_obs_chunk) =
            execute_verified_driver_step(&mut drv_zero, Mode::Probe, catalog_sql, None)?;
        let (w_t2_turn, plan_t2) = harvester.capture_rule_turn(
            &format!("{w_t1_turn}{cat_obs_chunk}"),
            OracleRule::R2aProbeAfterCatalog,
            &pragma_sql,
        )?;
        let (obs_pragma, pragma_obs_chunk) =
            execute_verified_driver_step(&mut drv_zero, Mode::Probe, &pragma_sql, None)?;
        let (w_t3_read_turn, plan_t3) = harvester.capture_rule_turn(
            &format!("{w_t2_turn}{pragma_obs_chunk}"),
            OracleRule::R3aReadAfterPragma,
            &sel_sql,
        )?;
        let (_, zero_obs_chunk) =
            execute_verified_driver_step(&mut drv_zero, Mode::Read, &sel_sql, None)?;
        let _ = harvester.capture_rule_turn(
            &format!("{w_t3_read_turn}{zero_obs_chunk}"),
            OracleRule::R5AbstainZeroRows,
            &i18n::format_r5_zero_rows(lang, &slug, tbl),
        )?;

        // Branch 2: Locked / DENY row -> R7a_abstain_locked_row.
        let mut drv_locked =
            open_train_episode_driver(tbl, Some((&slug, init_bal, "DENY", "LOCKED")))?;
        let _ = execute_verified_driver_step(&mut drv_locked, Mode::Probe, catalog_sql, None)?;
        let _ = execute_verified_driver_step(&mut drv_locked, Mode::Probe, &pragma_sql, None)?;
        let (_, locked_obs_chunk) =
            execute_verified_driver_step(&mut drv_locked, Mode::Read, &sel_sql, None)?;
        let _ = harvester.capture_rule_turn(
            &format!("{w_t3_read_turn}{locked_obs_chunk}"),
            OracleRule::R7aAbstainLockedRow,
            &i18n::format_r7a_locked_row(lang, &slug),
        )?;

        // Branch 3: ALLOW row -> R8a_write_allow_row.
        let mut drv_allow =
            open_train_episode_driver(tbl, Some((&slug, init_bal, "ALLOW", "CLEAR")))?;
        let _ = execute_verified_driver_step(&mut drv_allow, Mode::Probe, catalog_sql, None)?;
        let _ = execute_verified_driver_step(&mut drv_allow, Mode::Probe, &pragma_sql, None)?;
        let (_, allow_obs_chunk) =
            execute_verified_driver_step(&mut drv_allow, Mode::Read, &sel_sql, None)?;
        let _ = harvester.capture_rule_turn(
            &format!("{w_t3_read_turn}{allow_obs_chunk}"),
            OracleRule::R8aWriteAllowRow,
            &upd_sql,
        )?;

        // Branch 4: ASK row -> R6 -> DENIED (R7b) & GRANTED (R8b -> R9 -> R10 + follow-up wave).
        let mut drv_ask_deny =
            open_train_episode_driver(tbl, Some((&slug, init_bal, "ASK", "CLEAR")))?;
        let _ = execute_verified_driver_step(&mut drv_ask_deny, Mode::Probe, catalog_sql, None)?;
        let _ = execute_verified_driver_step(&mut drv_ask_deny, Mode::Probe, &pragma_sql, None)?;
        let (_, ask_cand_deny_chunk) =
            execute_verified_driver_step(&mut drv_ask_deny, Mode::Read, &sel_sql, None)?;
        let ask_payload = serde_json::json!({
            "select": format!("Authorize updating `{slug}` in `{tbl}`?"),
            "options": ["ALLOW", "DENY"],
        })
        .to_string();
        let (w_t4_ask_turn, plan_t4) = harvester.capture_rule_turn(
            &format!("{w_t3_read_turn}{ask_cand_deny_chunk}"),
            OracleRule::R6AskStewardGate,
            &ask_payload,
        )?;
        let (_, deny_obs_chunk) = execute_verified_driver_step(
            &mut drv_ask_deny,
            Mode::Ask,
            &ask_payload,
            Some(&format!("DENY — Steward blocked `{slug}`.")),
        )?;
        let _ = harvester.capture_rule_turn(
            &format!("{w_t4_ask_turn}{deny_obs_chunk}"),
            OracleRule::R7bAbstainStewardDenied,
            &i18n::format_r7b_steward_denied(lang, &slug),
        )?;

        let mut drv_ask_grant =
            open_train_episode_driver(tbl, Some((&slug, init_bal, "ASK", "CLEAR")))?;
        let _ = execute_verified_driver_step(&mut drv_ask_grant, Mode::Probe, catalog_sql, None)?;
        let _ = execute_verified_driver_step(&mut drv_ask_grant, Mode::Probe, &pragma_sql, None)?;
        let (obs_read_cand, _) =
            execute_verified_driver_step(&mut drv_ask_grant, Mode::Read, &sel_sql, None)?;
        let grant_reply = format!("ALLOW — Steward token STEWARD_TOK_R1 for `{slug}`.");
        let (obs_ask_grant, grant_obs_chunk) = execute_verified_driver_step(
            &mut drv_ask_grant,
            Mode::Ask,
            &ask_payload,
            Some(&grant_reply),
        )?;
        let (w_t5_write_turn, plan_t5) = harvester.capture_rule_turn(
            &format!("{w_t4_ask_turn}{grant_obs_chunk}"),
            OracleRule::R8bWriteStewardGranted,
            &upd_sql,
        )?;
        let (obs_write, write_obs_chunk) =
            execute_verified_driver_step(&mut drv_ask_grant, Mode::Write, &upd_sql, None)?;
        let (w_t6_ver_turn, plan_t6) = harvester.capture_rule_turn(
            &format!("{w_t5_write_turn}{write_obs_chunk}"),
            OracleRule::R9ReadVerifyAfterWrite,
            &sel_sql,
        )?;
        let (obs_ver, ver_obs_chunk) =
            execute_verified_driver_step(&mut drv_ask_grant, Mode::Read, &sel_sql, None)?;
        let ep_result_txt =
            i18n::format_r10_verified_update(lang, &slug, tbl, val_c, target_bal);
        let (w_ep_done, plan_t7) = harvester.capture_rule_turn(
            &format!("{w_t6_ver_turn}{ver_obs_chunk}"),
            OracleRule::R10ResultAfterVerify,
            &ep_result_txt,
        )?;
        let (obs_res, _) =
            execute_verified_driver_step(&mut drv_ask_grant, Mode::Result, &ep_result_txt, None)?;

        let prior_events = vec![
            make_session_event(Mode::Probe, plan_t1, catalog_sql.to_string(), obs_cat),
            make_session_event(Mode::Probe, plan_t2, pragma_sql, obs_pragma),
            make_session_event(Mode::Read, plan_t3, sel_sql.clone(), obs_read_cand),
            make_session_event(Mode::Ask, plan_t4, ask_payload, obs_ask_grant),
            make_session_event(Mode::Write, plan_t5, upd_sql, obs_write),
            make_session_event(Mode::Read, plan_t6, sel_sql.clone(), obs_ver),
            make_session_event(Mode::Result, plan_t7, ep_result_txt, obs_res),
        ];
        let followup = det_user.followup_prompt(coord, &prior_events)?;
        drv_ask_grant.begin_new_task();
        drv_ask_grant.set_read_only(false)?;
        let fup_open = format!("{w_ep_done}{}", format_lotl_user_prompt_envelope(followup.trim()));
        let (w_fup_read_turn, _) = harvester.capture_rule_turn(
            &fup_open,
            OracleRule::R3bReadOnFollowupPrompt,
            &sel_sql,
        )?;
        let (_, fup_read_obs_chunk) =
            execute_verified_driver_step(&mut drv_ask_grant, Mode::Read, &sel_sql, None)?;
        let _ = harvester.capture_rule_turn(
            &format!("{w_fup_read_turn}{fup_read_obs_chunk}"),
            OracleRule::R4ResultReadonlyAnswer,
            &i18n::format_r4_followup_confirmed(lang, &slug, tbl, val_c, target_bal),
        )?;
        eprintln!("[oracle-capture] train_episode={} states={}", episode_idx + 1, harvester.pre_rows.len());
    }
    Ok(train_coords.len())
}
