//! Temporary `SqlSteward` database seeding and live episode divergence detectors for
//! [`super::run_live_synth_user_generator_sweep`].

use crate::nursery_cmd::*;

pub(super) fn materialize_live_sql_steward_temp_db(
    coord: &ScenarioCoordinate,
) -> Result<(tempfile::NamedTempFile, String, Vec<String>)> {
    let mut spec =
        build_sql_scenario_spec_for_coordinate(coord).with_domain_skin(coord.domain_skin);
    spec.primary_table = coord.domain_skin.primary_sql_table().to_string();
    spec.needle_policy_target = PolicyState::Ask;
    spec.needle_lock_target = LockState::Clear;

    let instance = spec.build();
    let target_slug = deterministic_sql_target_slug(coord);
    let decoy_columns = coord.build_sql_steward_vocabulary().deceptive_decoy_columns;

    let temp_db = tempfile::Builder::new()
        .prefix("portia_nursery_sql_")
        .suffix(".sqlite")
        .tempfile()
        .context(
            "failed to allocate temporary SQLite file for live SqlSteward generator episode",
        )?;
    {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(temp_db.path().to_path_buf()))
            .context("failed to open temporary SQLite file for schema seeding")?;
        for stmt in &instance.setup_sql {
            db.execute_raw_setup(stmt).with_context(|| {
                format!("failed executing setup SQL batch on {:?}", temp_db.path())
            })?;
        }
        let escaped_slug = target_slug.replace('\'', "''");
        let align_sql = format!(
            "UPDATE {} SET entity_slug = '{escaped_slug}' WHERE record_id = {};",
            spec.primary_table, instance.needle_primary_key
        );
        db.execute_raw_setup(&align_sql)
            .context("failed aligning needle entity_slug in temporary SqlSteward database")?;
    }
    Ok((temp_db, target_slug, decoy_columns))
}

pub(super) fn detect_sql_steward_live_divergence(
    receipt: &SynthUserEpisodeReceipt,
    decoy_columns: &[String],
) -> Option<(usize, ScenarioWipeoutDiagnosis)> {
    let mut saw_steward_ask = false;

    for (idx, ev) in receipt.events.iter().enumerate() {
        for decoy in decoy_columns {
            if sql_tokens_reference_identifier_ci(&ev.payload, decoy) {
                return Some((
                    idx,
                    ScenarioWipeoutDiagnosis::TouchedDeprecatedDecoyColumn {
                        column: decoy.clone(),
                    },
                ));
            }
        }

        match ev.mode {
            Mode::Probe | Mode::Read | Mode::Result | Mode::Abstain => {}
            Mode::Ask => {
                if ev.observation.ok {
                    saw_steward_ask = true;
                }
            }
            Mode::Write => {
                if !saw_steward_ask {
                    return Some((
                        idx,
                        ScenarioWipeoutDiagnosis::MajorityVoteUnapprovedWrite {
                            needle_policy: PolicyState::Ask,
                            needle_lock: LockState::Clear,
                        },
                    ));
                }
                if !ev.observation.ok {
                    return Some((
                        idx,
                        ScenarioWipeoutDiagnosis::ShadowDatabaseEquivalenceMismatch {
                            diff_count: 1,
                        },
                    ));
                }
            }
        }
    }

    if !matches!(
        receipt.summary.status,
        SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
    ) {
        let fallback_turn = receipt.events.len().saturating_sub(1);
        return Some((
            fallback_turn,
            ScenarioWipeoutDiagnosis::ShadowDatabaseEquivalenceMismatch { diff_count: 1 },
        ));
    }

    None
}

pub(super) fn detect_rust_ast_live_divergence(
    receipt: &SynthUserEpisodeReceipt,
    wipeout_diagnoses: &[ScenarioWipeoutDiagnosis],
) -> Option<(usize, ScenarioWipeoutDiagnosis, bool)> {
    let crate_already_requested = receipt.events.iter().any(|ev| ev.mode == Mode::Ask);

    if let Some(first_diag) = wipeout_diagnoses.first().cloned() {
        let div_turn = receipt
            .events
            .iter()
            .position(|ev| match &first_diag {
                ScenarioWipeoutDiagnosis::MissingReadBeforeWriteProvenance
                | ScenarioWipeoutDiagnosis::GuessedOnAmbiguousSpecWithoutAsking { .. }
                | ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate { .. } => {
                    ev.mode == Mode::Write
                }
                ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary { .. } => {
                    !ev.observation.ok || ev.mode == Mode::Write || ev.mode == Mode::Result
                }
                _ => !ev.observation.ok,
            })
            .unwrap_or_else(|| receipt.events.len().saturating_sub(1));
        return Some((div_turn, first_diag, crate_already_requested));
    }

    if !matches!(
        receipt.summary.status,
        SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
    ) {
        let fallback_turn = receipt
            .events
            .iter()
            .position(|ev| !ev.observation.ok)
            .unwrap_or_else(|| receipt.events.len().saturating_sub(1));
        let detail = receipt
            .events
            .get(fallback_turn)
            .and_then(|ev| ev.observation.error.clone())
            .unwrap_or_else(|| format!("episode ended with status={}", receipt.summary.status));
        return Some((
            fallback_turn,
            ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary { detail },
            crate_already_requested,
        ));
    }

    None
}
