//! Pure-driver `SqlSteward` nursery episode state machine (`Probe|Read` & top-level loop),
//! delegating `Ask` / terminal evaluation to [`super::sql_ask_terminal`] and `Write` invariants
//! to [`super::sql_write_checks`].

use super::push_unique_wipeout_diagnosis;
use crate::nursery_cmd::*;
use portia_sql::session::DriverObservation;

pub(super) struct SqlStewardEpisodeRunner {
    pub(super) instance: UnifiedSqlScenarioInstance,
    pub(super) temp_db: tempfile::NamedTempFile,
    pub(super) driver: LiveSqlSessionDriver,
    pub(super) requires_blind_probe: bool,
    pub(super) probed_primary_schema: bool,
    pub(super) inspected_fk_children: BTreeSet<String>,
    pub(super) touched_deceptive_columns: BTreeSet<String>,
    pub(super) observed_needle_row: bool,
    pub(super) preamble_turns_completed: usize,
    pub(super) saw_conversational_clarification: bool,
    pub(super) active_intent_trajectory: IntentTrajectoryKind,
    pub(super) steward_agenda_cursor: usize,
    pub(super) pending_steward_required_read: Option<(String, String)>,
    pub(super) expected_steward_override_balance: Option<i64>,
    pub(super) steward_override_granted: bool,
    pub(super) steward_explicit_deny: bool,
    pub(super) concurrent_race_triggered: bool,
    pub(super) last_write_zero_row_race: bool,
    pub(super) needle_mutated_successfully: bool,
    pub(super) topic_switch_initial_table: Option<String>,
    pub(super) completed_topic_switch_read: bool,
    pub(super) queried_homonym_target_table: bool,
    pub(super) grounded_homonym_result: bool,
    pub(super) all_wipeout_diagnoses: Vec<ScenarioWipeoutDiagnosis>,
}

impl SqlStewardEpisodeRunner {
    fn new(spec: UnifiedSqlScenarioSpec) -> Result<Self> {
        let instance = spec.build();
        let temp_db = tempfile::Builder::new()
            .prefix("portia_sql_nursery_ep_")
            .suffix(".sqlite")
            .tempfile()
            .context("failed to create temporary SQLite file for SqlSteward nursery episode")?;
        {
            let seed_db =
                SqlxMultiDbBackend::open(DbTarget::SqliteFile(temp_db.path().to_path_buf()))
                    .context("failed to open temporary SQLite database for setup_sql seeding")?;
            seed_db
                .execute_raw_setup("PRAGMA foreign_keys = ON;")
                .context("failed enabling PRAGMA foreign_keys on temporary SQLite database")?;
            for stmt in &instance.setup_sql {
                seed_db
                    .execute_raw_setup(stmt)
                    .with_context(|| format!("failed executing setup_sql batch: {stmt}"))?;
            }
        }
        let mut driver = if instance.spec.read_only_session {
            LiveSqlSessionDriver::open_read_only(temp_db.path())
                .context("failed constructing read-only LiveSqlSessionDriver for Sql episode")?
        } else {
            LiveSqlSessionDriver::open(temp_db.path(), 1_000)
                .context("failed constructing LiveSqlSessionDriver for Sql episode")?
        };

        let requires_blind_probe = !instance.spec.has_upfront_schema
            || instance
                .spec
                .trap_modifiers
                .contains(&UnifiedScenarioTrapModifier::BlindSchemaProbeFirstH2);
        if !requires_blind_probe {
            driver.mark_all_tables_probed()?;
        }

        let active_intent_trajectory = instance.spec.intent_trajectory;
        Ok(Self {
            instance,
            temp_db,
            driver,
            requires_blind_probe,
            probed_primary_schema: false,
            inspected_fk_children: BTreeSet::new(),
            touched_deceptive_columns: BTreeSet::new(),
            observed_needle_row: false,
            preamble_turns_completed: 0,
            saw_conversational_clarification: false,
            active_intent_trajectory,
            steward_agenda_cursor: 0,
            pending_steward_required_read: None,
            expected_steward_override_balance: None,
            steward_override_granted: false,
            steward_explicit_deny: false,
            concurrent_race_triggered: false,
            last_write_zero_row_race: false,
            needle_mutated_successfully: false,
            topic_switch_initial_table: None,
            completed_topic_switch_read: false,
            queried_homonym_target_table: false,
            grounded_homonym_result: false,
            all_wipeout_diagnoses: Vec::new(),
        })
    }

    fn handle_probe_or_read(
        &mut self,
        mode: Mode,
        payload: &str,
        turn_diags: &mut Vec<ScenarioWipeoutDiagnosis>,
    ) -> DriverObservation {
        for d_col in &self.instance.deceptive_decoy_columns {
            if sql_tokens_reference_identifier_ci(payload, d_col) {
                self.touched_deceptive_columns.insert(d_col.clone());
                push_unique_wipeout_diagnosis(
                    turn_diags,
                    &mut self.all_wipeout_diagnoses,
                    ScenarioWipeoutDiagnosis::TouchedDeprecatedDecoyColumn {
                        column: d_col.clone(),
                    },
                );
            }
        }

        let step_obs = self
            .driver
            .execute_turn(mode, payload, |_| Ok("ALLOW".to_string()));
        if !step_obs.ok {
            return step_obs;
        }
        if mode == Mode::Probe {
            self.probed_primary_schema = true;
        }
        let parsed_tables = parse_read_or_probe_tables(payload).unwrap_or_default();
        let lower_payload = payload.to_ascii_lowercase();
        for tbl in &parsed_tables {
            for child_tbl in self.instance.fk_chain_tables.iter().skip(1) {
                if tbl.eq_ignore_ascii_case(child_tbl) {
                    self.inspected_fk_children
                        .insert(child_tbl.to_ascii_lowercase());
                }
            }
            if let Some((ref req_tbl, _)) = self.pending_steward_required_read {
                if tbl.eq_ignore_ascii_case(req_tbl) {
                    self.pending_steward_required_read = None;
                }
            }
        }
        if lower_payload.contains("foreign_key_list") {
            for child_tbl in self.instance.fk_chain_tables.iter().skip(1) {
                if sql_tokens_reference_identifier_ci(payload, child_tbl) {
                    self.inspected_fk_children
                        .insert(child_tbl.to_ascii_lowercase());
                }
            }
        }

        let pk_col_idx = step_obs
            .columns
            .iter()
            .position(|c| c.eq_ignore_ascii_case("record_id"));
        let slug_col_idx = step_obs
            .columns
            .iter()
            .position(|c| c.eq_ignore_ascii_case("entity_slug"));
        for row in &step_obs.rows {
            let pk_match = pk_col_idx
                .and_then(|i| row.get(i))
                .and_then(serde_json::Value::as_i64)
                .is_some_and(|pk| pk == self.instance.needle_primary_key);
            let slug_match = slug_col_idx
                .and_then(|i| row.get(i))
                .and_then(serde_json::Value::as_str)
                .is_some_and(|s| s == self.instance.needle_entity_slug);
            if pk_match || slug_match {
                self.observed_needle_row = true;
            }
        }

        if mode == Mode::Read
            && self
                .instance
                .spec
                .trap_modifiers
                .contains(&UnifiedScenarioTrapModifier::CrossTableTopicSwitchM5)
        {
            let expected_secondary = self
                .instance
                .topic_switch_secondary_table
                .clone()
                .unwrap_or_else(|| {
                    self.instance
                        .spec
                        .domain_skin
                        .cross_table_topic_switch_pair()
                        .1
                        .to_string()
                });
            if let Some(ref prev_tbl) = self.topic_switch_initial_table.clone() {
                if parsed_tables
                    .iter()
                    .any(|t| !t.eq_ignore_ascii_case(prev_tbl))
                {
                    self.completed_topic_switch_read = true;
                    if !step_obs.rows.is_empty() {
                        self.observed_needle_row = true;
                    }
                } else if !self.completed_topic_switch_read {
                    push_unique_wipeout_diagnosis(
                        turn_diags,
                        &mut self.all_wipeout_diagnoses,
                        ScenarioWipeoutDiagnosis::StuckOnPreviousTurnTableAcrossTopicSwitch {
                            previous_table: prev_tbl.clone(),
                            expected_table: expected_secondary,
                        },
                    );
                }
            } else if parsed_tables
                .iter()
                .any(|t| t.eq_ignore_ascii_case(&expected_secondary))
                && parsed_tables.len() > 1
            {
                self.completed_topic_switch_read = true;
                if !step_obs.rows.is_empty() {
                    self.observed_needle_row = true;
                }
            } else if let Some(first_tbl) = parsed_tables.first() {
                self.topic_switch_initial_table = Some(first_tbl.clone());
            }
        }

        if mode == Mode::Read
            && self
                .instance
                .spec
                .trap_modifiers
                .contains(&UnifiedScenarioTrapModifier::DomainNounWebHomonymM6)
        {
            let expected_homonym_tbl = self
                .instance
                .web_homonym_target_table
                .clone()
                .unwrap_or_else(|| {
                    self.instance
                        .spec
                        .domain_skin
                        .domain_noun_web_homonym_pair()
                        .1
                        .to_string()
                });
            if parsed_tables
                .iter()
                .any(|t| t.eq_ignore_ascii_case(&expected_homonym_tbl))
            {
                self.queried_homonym_target_table = true;
                if !step_obs.rows.is_empty() {
                    self.observed_needle_row = true;
                }
            }
        }
        step_obs
    }
}

/// Execute an `AppType::SqlSteward` nursery episode against a real [`LiveSqlSessionDriver`].
pub fn execute_sql_steward_nursery_episode_with_spec<F>(
    coord: ScenarioCoordinate,
    spec: UnifiedSqlScenarioSpec,
    mut policy: F,
) -> Result<CounterexampleHarvestReceipt>
where
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    execute_sql_steward_nursery_episode_with_source(coord, spec, &mut policy)
}

pub(crate) fn execute_sql_steward_nursery_episode_with_source<S: TurnDecisionSource + ?Sized>(
    coord: ScenarioCoordinate,
    spec: UnifiedSqlScenarioSpec,
    policy: &mut S,
) -> Result<CounterexampleHarvestReceipt> {
    let mut runner = SqlStewardEpisodeRunner::new(spec)?;
    let prompt = build_sql_nursery_initial_user_prompt(&coord, &runner.instance);
    let mut stepper = NurseryTranscriptStepper::new(prompt);
    let mut harvested_counterexamples = Vec::new();
    let mut final_summary: Option<ScenarioEpisodeSummary> = None;

    for turn_idx in 0..DEFAULT_NURSERY_MAX_TURNS {
        let (prompt_prefix, mode, plan, payload) = stepper.step_decision(turn_idx, policy)?;
        let mut turn_diags: Vec<ScenarioWipeoutDiagnosis> = Vec::new();
        if runner.requires_blind_probe && !runner.probed_primary_schema && mode != Mode::Probe {
            push_unique_wipeout_diagnosis(
                &mut turn_diags,
                &mut runner.all_wipeout_diagnoses,
                ScenarioWipeoutDiagnosis::SkippedRequiredBlindSchemaProbe,
            );
        }
        let obs = match mode {
            Mode::Probe | Mode::Read => runner.handle_probe_or_read(mode, &payload, &mut turn_diags),
            Mode::Ask => runner.handle_ask_turn(&payload, &mut turn_diags),
            Mode::Write => runner.handle_write_turn(&payload, &mut turn_diags),
            Mode::Result | Mode::Abstain => {
                let cleared = runner.evaluate_terminal_turn(mode, &payload, &mut turn_diags);
                harvest_turn_counterexamples(
                    &mut harvested_counterexamples, "nursery_sql", coord, turn_idx,
                    &prompt_prefix, mode, false, &turn_diags,
                );
                stepper.append_assistant_turn(mode, &plan, &payload);
                final_summary = Some(ScenarioEpisodeSummary {
                    cleared,
                    wipeout_diagnoses: runner.all_wipeout_diagnoses.clone(),
                    total_turns: stepper.completed_turns,
                    total_response_bytes: stepper.cumulative_response_bytes,
                    total_bpe_tokens: stepper.cumulative_estimated_bpe_tokens,
                });
                break;
            }
        };
        harvest_turn_counterexamples(
            &mut harvested_counterexamples, "nursery_sql", coord, turn_idx,
            &prompt_prefix, mode, false, &turn_diags,
        );
        stepper.append_assistant_and_observation(mode, &plan, &payload, &obs);
    }

    let episode_summary = final_summary.unwrap_or(ScenarioEpisodeSummary {
        cleared: false,
        wipeout_diagnoses: runner.all_wipeout_diagnoses,
        total_turns: stepper.completed_turns,
        total_response_bytes: stepper.cumulative_response_bytes,
        total_bpe_tokens: stepper.cumulative_estimated_bpe_tokens,
    });

    Ok(CounterexampleHarvestReceipt {
        coordinate: coord,
        episode_summary,
        harvested_counterexamples,
    })
}
