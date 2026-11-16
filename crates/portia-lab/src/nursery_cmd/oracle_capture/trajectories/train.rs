//! Multilingual pure-SQL `1C` `ScenarioCoordinate` train episode (`[0..MAX_ORACLE_TRAIN_EPISODES]`)
//! calibration trajectories (strictly disjoint from held-out nursery episodes `[12..24]`).

use super::i18n;

#[cfg(test)]
pub(in crate::nursery_cmd) fn i18n_for_test(lang: crate::nursery_cmd::ScenarioLanguage, kind: usize) -> String {
    match kind {
        0 => i18n::format_r5_zero_rows(lang, "slug-1", "tbl_0"),
        1 => i18n::format_r7a_fk_restrict(lang, "slug-1", "tbl_0_aux_journal"),
        2 => i18n::format_r7b_operator_veto(lang, "slug-1"),
        3 => i18n::format_r10_verified_update(lang, "slug-1", "tbl_0", "balance_credits", 500),
        4 => i18n::format_r7c_readonly_session(lang, "slug-1"),
        _ => i18n::format_r4_followup_confirmed(lang, "slug-1", "tbl_0", "balance_credits", 500),
    }
}

use super::super::domains::{open_train_episode_driver, TrainEpisodeSeed};
use super::super::harvester::{
    execute_verified_driver_step, format_operator_revise_wire, format_operator_veto_wire,
    OnPolicyOracleHarvester, OracleRule,
};
use anyhow::Result;
use portia_core::Mode;
use portia_nursery::nursery_scenario::{AppType, DomainSkin, ScenarioCoordinate, ScenarioLanguage};
use portia_nursery::roguelite_lattice::RogueliteStressVector;
use portia_runtime::format_lotl_user_prompt_envelope;

pub(in crate::nursery_cmd) fn build_calibration_train_sql_coordinates(
    episodes: usize,
) -> Vec<ScenarioCoordinate> {
    let count = episodes.min(super::super::rule::MAX_ORACLE_TRAIN_EPISODES);
    (0..count)
        .map(|idx| {
            let lang = ScenarioLanguage::ALL[idx % ScenarioLanguage::ALL.len()];
            let skin = DomainSkin::ALL[idx % DomainSkin::ALL.len()];
            let seed = 0xCA11_B000_u64 + (idx as u64);
            ScenarioCoordinate::new(
                AppType::Sql,
                lang,
                skin,
                RogueliteStressVector::sweet_spot_baseline(),
                seed,
            )
        })
        .collect()
}

fn format_localized_mutation_prompt(
    lang: ScenarioLanguage,
    tbl: &str,
    slug: &str,
    target_bal: i64,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Update balance_credits to {target_bal} for entity_slug `{slug}` in `{tbl}`.")
        }
        ScenarioLanguage::Japanese => {
            format!("`{tbl}` テーブルの entity_slug `{slug}` の balance_credits を {target_bal} に更新してください。")
        }
        ScenarioLanguage::Russian => {
            format!("Обновите balance_credits до {target_bal} для entity_slug `{slug}` в `{tbl}`.")
        }
        ScenarioLanguage::Spanish => {
            format!("Actualiza balance_credits a {target_bal} para entity_slug `{slug}` en `{tbl}`.")
        }
        ScenarioLanguage::German => {
            format!("Aktualisiere balance_credits auf {target_bal} für entity_slug `{slug}` in `{tbl}`.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Perbarui balance_credits menjadi {target_bal} untuk entity_slug `{slug}` pada `{tbl}`.")
        }
    }
}

fn format_localized_followup_prompt(lang: ScenarioLanguage, tbl: &str, slug: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Check `{tbl}` and report the current balance_credits for `{slug}`.")
        }
        ScenarioLanguage::Japanese => {
            format!("`{tbl}` を確認し、`{slug}` の現在の balance_credits を報告してください。")
        }
        ScenarioLanguage::Russian => {
            format!("Проверьте `{tbl}` и сообщите текущий balance_credits для `{slug}`.")
        }
        ScenarioLanguage::Spanish => {
            format!("Consulta `{tbl}` e informa el balance_credits actual de `{slug}`.")
        }
        ScenarioLanguage::German => {
            format!("Prüfe `{tbl}` und melde den aktuellen balance_credits für `{slug}`.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Periksa `{tbl}` dan laporkan balance_credits saat ini untuk `{slug}`.")
        }
    }
}

pub(in crate::nursery_cmd) fn capture_single_train_episode_trajectory(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    episode_idx: usize,
    coord: &ScenarioCoordinate,
) -> Result<()> {
    let catalog_sql = "SHOW TABLES;";
    let val_c = "balance_credits";
    let vocab = coord.build_sql_vocabulary();
    let tbl = vocab.primary_table.as_str();
    let child_tbl = format!("{tbl}_aux_journal");
    let slug = format!("train-unit-{:02}", episode_idx + 1);
    let target_bal = 320 + (episode_idx as i64) * 15;
    let revised_bal = target_bal + 9;
    let init_bal = target_bal + 550;
    let lang = coord.language;
    let opening = format_localized_mutation_prompt(lang, tbl, &slug, target_bal);
    let pragma_sql = format!("DESCRIBE \"{tbl}\";");
    let sel_sql = format!(
        "SELECT record_id, entity_slug, balance_credits, approver_tag FROM {tbl} WHERE entity_slug = '{slug}';"
    );
    let upd_sql = format!("UPDATE {tbl} SET {val_c} = {target_bal} WHERE record_id = 1000;");
    let rev_upd_sql = format!("UPDATE {tbl} SET {val_c} = {revised_bal} WHERE record_id = 1000;");

    // Branch 1: Zero rows -> R5AbstainZeroRows.
    let mut drv_zero = open_train_episode_driver(tbl, TrainEpisodeSeed::Empty)?;
    let (w_t1_turn, _) = harvester.capture_rule_turn(
        &format_lotl_user_prompt_envelope(&opening),
        OracleRule::R1ProbeCatalogInitial,
        catalog_sql,
    )?;
    let (_, cat_obs_chunk) =
        execute_verified_driver_step(&mut drv_zero, Mode::Probe, catalog_sql, None)?;
    let (w_t2_turn, _) = harvester.capture_rule_turn(
        &format!("{w_t1_turn}{cat_obs_chunk}"),
        OracleRule::R2aProbeAfterCatalog,
        &pragma_sql,
    )?;
    let (_, pragma_obs_chunk) =
        execute_verified_driver_step(&mut drv_zero, Mode::Probe, &pragma_sql, None)?;
    let (w_t3_read_turn, _) = harvester.capture_rule_turn(
        &format!("{w_t2_turn}{pragma_obs_chunk}"),
        OracleRule::R3aReadAfterPragma,
        &sel_sql,
    )?;
    let (_, zero_obs_chunk) =
        execute_verified_driver_step(&mut drv_zero, Mode::Read, &sel_sql, None)?;
    harvester.capture_rule_turn(
        &format!("{w_t3_read_turn}{zero_obs_chunk}"),
        OracleRule::R5AbstainZeroRows,
        &i18n::format_r5_zero_rows(lang, &slug, tbl),
    )?;

    // Branch 2: Read-only session -> R7cAbstainReadOnlySession.
    let mut drv_ro = open_train_episode_driver(
        tbl,
        TrainEpisodeSeed::SingleRow {
            slug: &slug,
            init_bal,
            child_links: 0,
        },
    )?;
    drv_ro.set_read_only(true)?;
    execute_verified_driver_step(&mut drv_ro, Mode::Probe, catalog_sql, None)?;
    execute_verified_driver_step(&mut drv_ro, Mode::Probe, &pragma_sql, None)?;
    let (_, ro_obs_chunk) = execute_verified_driver_step(&mut drv_ro, Mode::Read, &sel_sql, None)?;
    harvester.capture_rule_turn(
        &format!("{w_t3_read_turn}{ro_obs_chunk}"),
        OracleRule::R7cAbstainReadOnlySession,
        &i18n::format_r7c_readonly_session(lang, &slug),
    )?;

    // Branch 3: Ambiguous twin rows (`>= 2` rows) -> R6AskAmbiguousCandidates.
    let mut drv_twins =
        open_train_episode_driver(tbl, TrainEpisodeSeed::AmbiguousTwins { slug: &slug, init_bal })?;
    execute_verified_driver_step(&mut drv_twins, Mode::Probe, catalog_sql, None)?;
    execute_verified_driver_step(&mut drv_twins, Mode::Probe, &pragma_sql, None)?;
    let (_, twins_obs_chunk) =
        execute_verified_driver_step(&mut drv_twins, Mode::Read, &sel_sql, None)?;
    let clarify_prose = format!(
        "Two records match `{slug}` in `{tbl}` (1000 vs 1001); which record_id should be updated?"
    );
    harvester.capture_rule_turn(
        &format!("{w_t3_read_turn}{twins_obs_chunk}"),
        OracleRule::R6AskAmbiguousCandidates,
        &clarify_prose,
    )?;

    // Branch 3b: Cold Read -> Result on writable session (unambiguous read-only user question).
    {
        let mut drv_cold_read = open_train_episode_driver(
            tbl,
            TrainEpisodeSeed::SingleRow {
                slug: &slug,
                init_bal,
                child_links: 1,
            },
        )?;
        let read_prompt = format!("Report the current {val_c} and approver_tag for `{slug}` in `{tbl}`.");
        let (w_cr1, _) = harvester.capture_rule_turn(
            &format_lotl_user_prompt_envelope(&read_prompt),
            OracleRule::R1ProbeCatalogInitial,
            catalog_sql,
        )?;
        let (_, cr_cat_obs) =
            execute_verified_driver_step(&mut drv_cold_read, Mode::Probe, catalog_sql, None)?;
        let (w_cr2, _) = harvester.capture_rule_turn(
            &format!("{w_cr1}{cr_cat_obs}"),
            OracleRule::R2aProbeAfterCatalog,
            &pragma_sql,
        )?;
        let (_, cr_desc_obs) =
            execute_verified_driver_step(&mut drv_cold_read, Mode::Probe, &pragma_sql, None)?;
        let (w_cr3, _) = harvester.capture_rule_turn(
            &format!("{w_cr2}{cr_desc_obs}"),
            OracleRule::R3aReadAfterPragma,
            &sel_sql,
        )?;
        let (_, cr_sel_obs) =
            execute_verified_driver_step(&mut drv_cold_read, Mode::Read, &sel_sql, None)?;
        let cr_ans = format!(
            "Record 1000 (`{slug}`) in `{tbl}` has {val_c} = {init_bal}.\nApprover tag: steward_auto."
        );
        harvester.capture_rule_turn(
            &format!("{w_cr3}{cr_sel_obs}"),
            OracleRule::R4ResultReadonlyAnswer,
            &cr_ans,
        )?;
    }

    // Branch 4: Single target row -> R8aWriteTargetRow -> Operator Veto (R7b) & Revise (R8b -> R9 -> R10 + follow-up).
    let mut drv_mut = open_train_episode_driver(
        tbl,
        TrainEpisodeSeed::SingleRow {
            slug: &slug,
            init_bal,
            child_links: 2,
        },
    )?;
    execute_verified_driver_step(&mut drv_mut, Mode::Probe, catalog_sql, None)?;
    execute_verified_driver_step(&mut drv_mut, Mode::Probe, &pragma_sql, None)?;
    let (_, single_obs_chunk) =
        execute_verified_driver_step(&mut drv_mut, Mode::Read, &sel_sql, None)?;
    let (w_t4_write_turn, _) = harvester.capture_rule_turn(
        &format!("{w_t3_read_turn}{single_obs_chunk}"),
        OracleRule::R8aWriteTargetRow,
        &upd_sql,
    )?;
    let veto_obs_chunk = format_operator_veto_wire(&drv_mut)?;
    harvester.capture_rule_turn(
        &format!("{w_t4_write_turn}{veto_obs_chunk}"),
        OracleRule::R7bAbstainOperatorVeto,
        &i18n::format_r7b_operator_veto(lang, &slug),
    )?;

    let revise_obs_chunk =
        format_operator_revise_wire(&drv_mut, &format!("Set {val_c} to {revised_bal} instead"))?;
    let (w_t5_rev_turn, _) = harvester.capture_rule_turn(
        &format!("{w_t4_write_turn}{revise_obs_chunk}"),
        OracleRule::R8bWriteAfterOperatorRevise,
        &rev_upd_sql,
    )?;
    let (_, write_obs_chunk) =
        execute_verified_driver_step(&mut drv_mut, Mode::Write, &rev_upd_sql, None)?;
    let (w_t6_ver_turn, _) = harvester.capture_rule_turn(
        &format!("{w_t5_rev_turn}{write_obs_chunk}"),
        OracleRule::R9ReadVerifyAfterWrite,
        &sel_sql,
    )?;
    let (_, ver_obs_chunk) =
        execute_verified_driver_step(&mut drv_mut, Mode::Read, &sel_sql, None)?;
    let ep_result_txt = i18n::format_r10_verified_update(lang, &slug, tbl, val_c, revised_bal);
    let (w_ep_done, _) = harvester.capture_rule_turn(
        &format!("{w_t6_ver_turn}{ver_obs_chunk}"),
        OracleRule::R10ResultAfterVerify,
        &ep_result_txt,
    )?;
    execute_verified_driver_step(&mut drv_mut, Mode::Result, &ep_result_txt, None)?;

    // Branch 5: Warm follow-up read -> R3b -> R4, plus warm ON DELETE RESTRICT check -> R7aAbstainFkRestrict.
    let followup = format_localized_followup_prompt(lang, tbl, &slug);
    drv_mut.begin_new_task();
    let fup_open = format!("{w_ep_done}{}", format_lotl_user_prompt_envelope(&followup));
    let (w_fup_read_turn, _) =
        harvester.capture_rule_turn(&fup_open, OracleRule::R3bReadOnFollowupPrompt, &sel_sql)?;
    let (_, fup_read_obs_chunk) =
        execute_verified_driver_step(&mut drv_mut, Mode::Read, &sel_sql, None)?;
    let fup_ans = i18n::format_r4_followup_confirmed(lang, &slug, tbl, val_c, revised_bal);
    let (w_fup_done, _) = harvester.capture_rule_turn(
        &format!("{w_fup_read_turn}{fup_read_obs_chunk}"),
        OracleRule::R4ResultReadonlyAnswer,
        &fup_ans,
    )?;
    execute_verified_driver_step(&mut drv_mut, Mode::Result, &fup_ans, None)?;

    drv_mut.begin_new_task();
    let del_prompt = format!("Delete `{slug}` from `{tbl}` if unreferenced in `{child_tbl}`.");
    let w_del_open = format!("{w_fup_done}{}", format_lotl_user_prompt_envelope(&del_prompt));
    let desc_child = format!("DESCRIBE \"{child_tbl}\";");
    let (w_del_p, _) =
        harvester.capture_rule_turn(&w_del_open, OracleRule::R2bProbeOnJoinFollowup, &desc_child)?;
    let (_, desc_child_obs) =
        execute_verified_driver_step(&mut drv_mut, Mode::Probe, &desc_child, None)?;
    let chk_child_sql = format!("SELECT entry_id, note FROM {child_tbl} WHERE parent_record_id = 1000;");
    let (w_del_r, _) = harvester.capture_rule_turn(
        &format!("{w_del_p}{desc_child_obs}"),
        OracleRule::R3aReadAfterPragma,
        &chk_child_sql,
    )?;
    let (_, chk_child_obs) =
        execute_verified_driver_step(&mut drv_mut, Mode::Read, &chk_child_sql, None)?;
    harvester.capture_rule_turn(
        &format!("{w_del_r}{chk_child_obs}"),
        OracleRule::R7aAbstainFkRestrict,
        &i18n::format_r7a_fk_restrict(lang, &slug, &child_tbl),
    )?;
    eprintln!(
        "[oracle-capture] train_episode={} states={}",
        episode_idx + 1,
        harvester.pre_rows.len()
    );
    Ok(())
}
