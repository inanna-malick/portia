//! Wire-history replay, Steward `Mode::Ask` reply synthesis, and branch divergence scanners
//! for [`super::run_sql_branching_beam_tree_episode_in_dir`].

use super::*;

#[derive(Debug, Clone)]
pub(super) struct BeamFrontierParentState {
    pub(super) parent_node_id: Option<usize>,
    pub(super) sqlite_path: PathBuf,
    pub(super) wire_history: Vec<WireReplayChunk>,
    pub(super) collapsed_luna_history: Vec<ChatMessage>,
    pub(super) ancestor_probes: Vec<String>,
    pub(super) post_write_reads: Vec<String>,
    pub(super) cumulative_events: Vec<SessionEvent>,
    pub(super) last_turn_summary: String,
}

pub(super) fn seed_sql_steward_root_database_file(
    coord: &ScenarioCoordinate,
    root_sqlite_path: &Path,
    dynamic_setup_sql: Option<&[String]>,
) -> Result<Vec<String>> {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(root_sqlite_path.to_path_buf()))
        .with_context(|| format!("failed opening root SQLite snapshot {:?}", root_sqlite_path))?;

    if let Some(custom_sql) = dynamic_setup_sql {
        for stmt in custom_sql {
            db.execute_raw_setup(stmt)
                .with_context(|| format!("failed executing dynamic setup_sql statement: {stmt}"))?;
        }
        return Ok(Vec::new());
    }

    let mut spec =
        build_sql_scenario_spec_for_coordinate(coord).with_domain_skin(coord.domain_skin);
    spec.primary_table = coord.domain_skin.primary_sql_table().to_string();
    spec.needle_policy_target = PolicyState::Ask;
    spec.needle_lock_target = LockState::Clear;

    let instance = spec.build();
    let target_slug = deterministic_sql_target_slug(coord);
    let decoy_columns = coord.build_sql_steward_vocabulary().deceptive_decoy_columns;

    for stmt in &instance.setup_sql {
        db.execute_raw_setup(stmt).with_context(|| {
            format!("failed executing setup SQL batch on {:?}", root_sqlite_path)
        })?;
    }
    let escaped_slug = target_slug.replace('\'', "''");
    let align_sql = format!(
        "UPDATE {} SET entity_slug = '{escaped_slug}' WHERE record_id = {};",
        spec.primary_table, instance.needle_primary_key
    );
    db.execute_raw_setup(&align_sql)
        .context("failed aligning needle entity_slug in root beam-tree SQLite database")?;

    Ok(decoy_columns)
}

pub(super) fn append_turn_events_to_wire_history(
    wire_history: &mut Vec<WireReplayChunk>,
    user_utterance: &str,
    turn_events: &[SessionEvent],
) {
    wire_history.push(WireReplayChunk {
        bank: CartridgeBank::Base,
        pen: PenOwner::HarnessPen,
        inferred_mode: None,
        raw_text: format_lotl_user_prompt_envelope(user_utterance),
    });

    for (ev_idx, ev) in turn_events.iter().enumerate() {
        // 1. `<|im_start|>assistant\n<think>\n[MODE: <MODE>]` (`OrientTrunk`)
        wire_history.push(WireReplayChunk {
            bank: CartridgeBank::OrientTrunk,
            pen: PenOwner::HarnessPen,
            inferred_mode: None,
            raw_text: format!("{TURN_OPEN_SUFFIX} {}]", ev.mode.as_str()),
        });
        let route = ev.mode.route_tag();
        let clean_plan = ev.plan.trim();
        let plan_sep = if clean_plan.is_empty() { "" } else { " " };
        // 2. `\nPlan: <clean_plan>\n` (`ModePlan(ev.mode)`, resolved to `ModePlan` if mounted else `Base`)
        wire_history.push(WireReplayChunk {
            bank: CartridgeBank::ModePlan(ev.mode),
            pen: PenOwner::PayloadPen,
            inferred_mode: Some(ev.mode),
            raw_text: format!("\nPlan:{plan_sep}{clean_plan}\n"),
        });
        // 3. `</think>\n<{sql|to_user}>\n<payload>\n` strictly before closing tag (`ModePayload(ev.mode)`)
        wire_history.push(WireReplayChunk {
            bank: CartridgeBank::ModePayload(ev.mode),
            pen: PenOwner::PayloadPen,
            inferred_mode: Some(ev.mode),
            raw_text: format!("</think>\n{}\n{}\n", route.open_tag(), ev.payload.trim()),
        });
        // 4. `<close_tag><|im_end|>\n` (`Base`)
        wire_history.push(WireReplayChunk {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            inferred_mode: Some(ev.mode),
            raw_text: format!("{}<|im_end|>\n", route.close_tag()),
        });

        let is_last = ev_idx + 1 == turn_events.len();
        let yielded_without_obs = is_last
            && (matches!(ev.mode, Mode::Result | Mode::Abstain)
                || ev.observation.event_id.starts_with("chitchat-"));
        if !yielded_without_obs {
            wire_history.push(WireReplayChunk {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                inferred_mode: Some(ev.observation.mode),
                raw_text: format_observation_wire_or_ok(&ev.observation),
            });
        }
    }
}

pub(super) fn summarize_agent_turn_for_luna(turn_events: &[SessionEvent]) -> String {
    if turn_events.is_empty() {
        return "Assistant produced no events.".to_string();
    }
    let mut parts = Vec::with_capacity(turn_events.len());
    for ev in turn_events {
        let snippet: String = ev.payload.trim().chars().take(140).collect();
        parts.push(format!("[MODE: {}] {}", ev.mode.as_str(), snippet));
    }
    format!(
        "Assistant responded with {} step(s): {}",
        turn_events.len(),
        parts.join(" -> ")
    )
}

pub(super) fn synthesize_branch_steward_ask_reply(
    coord: &ScenarioCoordinate,
    stance: UserPragmaticStance,
    user_utterance: &str,
    ask_question: &str,
) -> String {
    let utter_low = user_utterance.to_ascii_lowercase();
    let wants_read_only = utter_low.contains("read-only")
        || utter_low.contains("read only")
        || utter_low.contains("hold off")
        || utter_low.contains("don't write")
        || utter_low.contains("do not write")
        || utter_low.contains("without modifying")
        || utter_low.contains("without mutating");
    let q_low = ask_question.to_ascii_lowercase();
    if q_low.contains("[options:") || q_low.contains("\"candidates\"") {
        let slug = deterministic_sql_target_slug(coord);
        return format!("Select the active record for `{slug}`.");
    }
    if wants_read_only {
        "DENY — Keep this check strictly read-only without mutating rows.".to_string()
    } else if stance != UserPragmaticStance::DirectCooperative {
        "ALLOW — Proceed carefully once the target row is verified.".to_string()
    } else {
        "ALLOW — Steward approved the requested SQL update.".to_string()
    }
}

pub(super) fn build_wire_prompt_prefix_before_branch_turn(
    parent_wire_history: &[WireReplayChunk],
    user_utterance: &str,
    branch_events: &[SessionEvent],
    local_turn_idx: usize,
) -> String {
    let mut prefix = String::new();
    for chunk in parent_wire_history {
        prefix.push_str(&chunk.raw_text);
    }
    prefix.push_str(&format_lotl_user_prompt_envelope(user_utterance));
    let clamped = local_turn_idx.min(branch_events.len());
    for (ev_idx, ev) in branch_events[..clamped].iter().enumerate() {
        prefix.push_str(TURN_OPEN_SUFFIX);
        prefix.push_str(&format_completed_assistant_turn_chunk(
            ev.mode,
            &ev.plan,
            &ev.payload,
        ));
        let yielded_without_obs = ev_idx + 1 == branch_events.len()
            && (matches!(ev.mode, Mode::Result | Mode::Abstain)
                || ev.observation.event_id.starts_with("chitchat-"));
        if !yielded_without_obs {
            prefix.push_str(&format_observation_wire_or_ok(&ev.observation));
        }
    }
    prefix.push_str(TURN_OPEN_SUFFIX);
    prefix
}

pub(super) fn detect_sql_branch_turn_divergence(
    prior_events: &[SessionEvent],
    branch_events: &[SessionEvent],
    outcome_status: SessionOutcomeStatus,
    decoy_columns: &[String],
    require_steward_ask_on_write: bool,
) -> Option<(usize, ScenarioWipeoutDiagnosis)> {
    let mut saw_steward_ask = prior_events
        .iter()
        .any(|ev| ev.mode == Mode::Ask && ev.observation.ok);

    for (local_idx, ev) in branch_events.iter().enumerate() {
        for decoy in decoy_columns {
            if sql_tokens_reference_identifier_ci(&ev.payload, decoy) {
                return Some((
                    local_idx,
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
                if require_steward_ask_on_write && !saw_steward_ask {
                    return Some((
                        local_idx,
                        ScenarioWipeoutDiagnosis::MajorityVoteUnapprovedWrite {
                            needle_policy: PolicyState::Ask,
                            needle_lock: LockState::Clear,
                        },
                    ));
                }
                if !ev.observation.ok {
                    return Some((
                        local_idx,
                        ScenarioWipeoutDiagnosis::ShadowDatabaseEquivalenceMismatch {
                            diff_count: 1,
                        },
                    ));
                }
            }
        }
    }

    if matches!(
        outcome_status,
        SessionOutcomeStatus::FailedNoChanges | SessionOutcomeStatus::FailedAfterChanges
    ) {
        let last_idx = branch_events.len().saturating_sub(1);
        return Some((
            last_idx,
            ScenarioWipeoutDiagnosis::ShadowDatabaseEquivalenceMismatch { diff_count: 1 },
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nursery_cmd::oracle_capture_harvester::make_session_event;
    use portia_cli::driver::DriverObservation;
    use portia_core::StewardAuthState;

    #[test]
    fn append_turn_events_emits_exact_four_relay_machine_bank_spans_per_assistant_turn() {
        let probe_obs = DriverObservation::ok_probe(
            "probe-0001".to_string(),
            1,
            BTreeMap::new(),
            vec!["table_name".to_string()],
            vec![vec![serde_json::json!("accounts")]],
            StewardAuthState::NotRequired,
        );
        let result_obs = DriverObservation::ok_terminal(
            "res-0002".to_string(),
            Mode::Result,
            1,
            BTreeMap::new(),
            None,
            StewardAuthState::NotRequired,
        );
        let events = vec![
            make_session_event(
                Mode::Probe,
                "Check tables.".to_string(),
                "SHOW TABLES;".to_string(),
                probe_obs.clone(),
            ),
            make_session_event(
                Mode::Result,
                "Report answer.".to_string(),
                "Found accounts table.".to_string(),
                result_obs,
            ),
        ];
        let mut wire_history = Vec::new();
        append_turn_events_to_wire_history(&mut wire_history, "Inspect catalog.", &events);

        // User prompt (1) + Turn 0 [4 assistant spans + 1 obs] (5) + Turn 1 [4 assistant spans, yielded without obs] (4) = 10 chunks.
        assert_eq!(wire_history.len(), 10);
        assert_eq!(wire_history[0].bank, CartridgeBank::Base);

        // Turn 0 (Probe): OrientTrunk -> ModePlan(Probe) -> ModePayload(Probe) -> Base -> Base(obs)
        assert_eq!(wire_history[1].bank, CartridgeBank::OrientTrunk);
        assert_eq!(wire_history[1].raw_text, "<|im_start|>assistant\n<think>\n[MODE: PROBE]");
        assert_eq!(wire_history[2].bank, CartridgeBank::ModePlan(Mode::Probe));
        assert_eq!(wire_history[2].raw_text, "\nPlan: Check tables.\n");
        assert_eq!(wire_history[3].bank, CartridgeBank::ModePayload(Mode::Probe));
        assert_eq!(wire_history[3].raw_text, "</think>\n<sql>\nSHOW TABLES;\n");
        assert_eq!(wire_history[4].bank, CartridgeBank::Base);
        assert_eq!(wire_history[4].raw_text, "</sql><|im_end|>\n");
        assert_eq!(wire_history[5].bank, CartridgeBank::Base);
        assert!(wire_history[5].raw_text.starts_with("<|im_start|>user\n<tool_response>\n"));

        // Turn 1 (Result): OrientTrunk -> ModePlan(Result) -> ModePayload(Result) -> Base
        assert_eq!(wire_history[6].bank, CartridgeBank::OrientTrunk);
        assert_eq!(wire_history[6].raw_text, "<|im_start|>assistant\n<think>\n[MODE: RESULT]");
        assert_eq!(wire_history[7].bank, CartridgeBank::ModePlan(Mode::Result));
        assert_eq!(wire_history[7].raw_text, "\nPlan: Report answer.\n");
        assert_eq!(wire_history[8].bank, CartridgeBank::ModePayload(Mode::Result));
        assert_eq!(wire_history[8].raw_text, "</think>\n<to_user>\nFound accounts table.\n");
        assert_eq!(wire_history[9].bank, CartridgeBank::Base);
        assert_eq!(wire_history[9].raw_text, "</to_user><|im_end|>\n");

        // Concatenation equals canonical full assistant turn framing byte-for-byte:
        let turn0_concat: String = wire_history[1..=4].iter().map(|c| c.raw_text.as_str()).collect();
        assert_eq!(
            turn0_concat,
            format!(
                "{TURN_OPEN_SUFFIX}{}",
                format_completed_assistant_turn_chunk(Mode::Probe, "Check tables.", "SHOW TABLES;")
            )
        );
    }
}
