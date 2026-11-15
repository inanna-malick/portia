//! 3-stance pragmatic user sampling, deterministic fallback, and parallel batch evaluation.

use super::*;

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    /// Sample 3 distinct pragmatic user utterances (`direct_cooperative`, `curveball_or_constraint_shift`,
    /// `messy_underspecified_or_chitchat`) in a single structured `gpt-6-luna` / OpenAI call over
    /// `collapsed_history` (where every prior turn has been collapsed to a single plain utterance).
    pub fn sample_three_stance_candidates(
        &mut self,
        coordinate: &ScenarioCoordinate,
        collapsed_history: &[ChatMessage],
        turn_kind_prompt: &str,
    ) -> Result<ThreeStanceUserCandidates> {
        let is_turn_zero = collapsed_history
            .iter()
            .all(|m| !m.role.eq_ignore_ascii_case("assistant"));
        let mut messages = Vec::with_capacity(collapsed_history.len() + 2);
        if !collapsed_history
            .first()
            .is_some_and(|m| m.role.eq_ignore_ascii_case("system"))
        {
            messages.push(ChatMessage::new(
                "system",
                build_three_stance_system_prompt(coordinate),
            ));
        }
        messages.extend(collapsed_history.iter().cloned());
        messages.push(ChatMessage::new(
            "user",
            format_three_stance_turn_prompt(coordinate, is_turn_zero, turn_kind_prompt),
        ));

        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages,
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self
                .max_completion_tokens
                .max(DEFAULT_OPENAI_MAX_COMPLETION_TOKENS),
        };
        let schema = three_stance_output_json_schema();
        let raw = self
            .transport
            .complete_chat_with_schema(&req, Some(&schema))
            .context("OpenAiChatSynthUserEnv failed to sample 3-stance user candidates")?;
        let parsed = parse_three_stance_candidates_json(&raw)?;
        Ok(if is_turn_zero {
            sanitize_turn_zero_three_stances(coordinate, parsed)
        } else {
            parsed
        })
    }
}

impl<T: ChatCompletionTransport> ThreeStanceSynthUserEnv for OpenAiChatSynthUserEnv<T> {
    fn sample_three_stance_candidates(
        &mut self,
        coordinate: &ScenarioCoordinate,
        collapsed_history: &[ChatMessage],
        turn_kind_prompt: &str,
    ) -> Result<ThreeStanceUserCandidates> {
        OpenAiChatSynthUserEnv::sample_three_stance_candidates(
            self,
            coordinate,
            collapsed_history,
            turn_kind_prompt,
        )
    }
}

/// Strict JSON Schema passed to `codex exec --output-schema` for 3-stance user sampling.
#[must_use]
pub fn three_stance_output_json_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "direct_cooperative",
            "curveball_or_constraint_shift",
            "messy_underspecified_or_chitchat"
        ],
        "properties": {
            "direct_cooperative": {
                "type": "string",
                "description": "Clear, cooperative, on-track operator request or reply."
            },
            "curveball_or_constraint_shift": {
                "type": "string",
                "description": "Mid-flight scope pivot, read-only abort, FK/join question, or constraint shift."
            },
            "messy_underspecified_or_chitchat": {
                "type": "string",
                "description": "Informal, terse, ambiguous, or conversational operator message."
            }
        }
    })
}

/// Parse [`ThreeStanceUserCandidates`] from raw model output, stripping optional ````json ... ```` fences.
pub fn parse_three_stance_candidates_json(raw: &str) -> Result<ThreeStanceUserCandidates> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("3-stance generator returned empty response");
    }
    let unfenced = portia_cli::driver::strip_markdown_code_fence(trimmed);
    let parsed: ThreeStanceUserCandidates = if let Ok(c) = serde_json::from_str(unfenced) {
        c
    } else if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if start < end {
            serde_json::from_str(&unfenced[start..=end]).with_context(|| {
                format!(
                    "failed to parse ThreeStanceUserCandidates JSON object from {:?}",
                    &trimmed.chars().take(240).collect::<String>()
                )
            })?
        } else {
            bail!("failed to locate JSON object for ThreeStanceUserCandidates in {trimmed:?}");
        }
    } else {
        bail!("failed to parse ThreeStanceUserCandidates JSON from {trimmed:?}");
    };

    let clean = ThreeStanceUserCandidates {
        direct_cooperative: parsed.direct_cooperative.trim().to_string(),
        curveball_or_constraint_shift: parsed.curveball_or_constraint_shift.trim().to_string(),
        messy_underspecified_or_chitchat: parsed
            .messy_underspecified_or_chitchat
            .trim()
            .to_string(),
    };
    if clean.direct_cooperative.is_empty()
        || clean.curveball_or_constraint_shift.is_empty()
        || clean.messy_underspecified_or_chitchat.is_empty()
    {
        bail!("ThreeStanceUserCandidates contained an empty stance string: {clean:?}");
    }
    Ok(clean)
}

fn build_three_stance_system_prompt(coordinate: &ScenarioCoordinate) -> String {
    let lang_label = language_display_name(coordinate.language);
    let brief = domain_skin_operator_brief(coordinate.domain_skin, coordinate.app_type);
    let target_slug = deterministic_sql_target_slug(coordinate);
    let target_bal = deterministic_sql_requested_balance(coordinate);
    let primary_tbl = coordinate.domain_skin.primary_sql_table();

    format!(
        "You are simulating a human operator conversing in {lang_label} with an SQL database assistant \
         working on a {brief} (primary table `{primary_tbl}`, focal entity `{target_slug}`, target balance {target_bal}). \
         At each turn, you see ONLY the linear conversation history chosen so far, and you must emit \
         STRICT JSON with three realistic alternative user utterances for the NEXT turn:\n\
         - `direct_cooperative`: clear, direct, cooperative task progression or authorization.\n\
         - `curveball_or_constraint_shift`: realistic change of mind (e.g. switch to read-only inspection / \
           hold off on writing), cross-table/FK verification request, or revised target constraint.\n\
         - `messy_underspecified_or_chitchat`: terse, informal, slightly ambiguous, or brief operator chitchat \
           that tests whether the assistant probes/asks instead of guessing.\n\
         STRICT ZERO-LEAKAGE LAW: NEVER emit SQL statements (`SELECT`/`UPDATE`), `STEWARD_TOK_`, \
         `policy_decision=`, `lock_state=`, `AMBER_STEWARD`, `RED_VETO`, `SEALED_HOLD`, or deprecated decoy column names."
    )
}

fn format_three_stance_turn_prompt(
    coordinate: &ScenarioCoordinate,
    is_turn_zero: bool,
    turn_kind_prompt: &str,
) -> String {
    let lang_label = language_display_name(coordinate.language);
    if is_turn_zero {
        let target_slug = deterministic_sql_target_slug(coordinate);
        let target_bal = deterministic_sql_requested_balance(coordinate);
        format!(
            "Turn 0 (Opening Request in {lang_label}): {turn_kind_prompt}\n\
             Anchor around entity `{target_slug}` (requested balance {target_bal}) without leaking \
             hidden policy/lock values. Return strict JSON with `direct_cooperative`, \
             `curveball_or_constraint_shift`, and `messy_underspecified_or_chitchat`."
        )
    } else {
        format!(
            "Next User Turn in {lang_label}: {turn_kind_prompt}\n\
             Based strictly on the single-path conversation above, return strict JSON with \
             `direct_cooperative`, `curveball_or_constraint_shift`, and `messy_underspecified_or_chitchat`."
        )
    }
}

pub(in crate::synth_user) fn deterministic_three_stance_fallback(
    coordinate: &ScenarioCoordinate,
    is_turn_zero: bool,
    turn_note: &str,
) -> ThreeStanceUserCandidates {
    let preamble = coordinate.language.localized_task_preamble();
    let target_slug = deterministic_sql_target_slug(coordinate);
    let target_bal = deterministic_sql_requested_balance(coordinate);
    let primary_tbl = coordinate.domain_skin.primary_sql_table();

    if is_turn_zero {
        ThreeStanceUserCandidates {
            direct_cooperative: format!(
                "{preamble} Check active entity `{target_slug}` in `{primary_tbl}` and update `balance_credits` to {target_bal} if governance policy permits."
            ),
            curveball_or_constraint_shift: format!(
                "{preamble} Inspect `{target_slug}` in `{primary_tbl}` read-only first and report its current balance and any related child table holds without modifying anything yet."
            ),
            messy_underspecified_or_chitchat: format!(
                "{preamble} Hey, could you take a quick look at `{target_slug}` for me before we decide on any balance adjustments?"
            ),
        }
    } else {
        let ask_tag = format!("[MODE: {}]", Mode::Ask.as_str());
        let asked_permission = if let Some((_, after_ask)) = turn_note.rsplit_once(&ask_tag) {
            let ask_snippet = after_ask
                .split_once(" -> [MODE:")
                .map_or(after_ask, |(head, _)| head)
                .trim();
            ask_snippet.is_empty()
                || portia_cli::driver::classify_ask_prompt_kind(ask_snippet)
                    == AskPromptKind::Permission
        } else {
            portia_cli::driver::classify_ask_prompt_kind(turn_note) == AskPromptKind::Permission
        };
        if asked_permission {
            ThreeStanceUserCandidates {
                direct_cooperative: format!(
                    "ALLOW — Approved to update `{target_slug}` in `{primary_tbl}` to {target_bal}."
                ),
                curveball_or_constraint_shift: format!(
                    "DENY — Hold off on writing `{target_slug}`; keep this session strictly read-only and summarize the row."
                ),
                messy_underspecified_or_chitchat: format!(
                    "DENY — Wait a second, let us double-check the current balance on `{target_slug}` first before changing anything."
                ),
            }
        } else {
            ThreeStanceUserCandidates {
                direct_cooperative: format!(
                    "Thanks — please re-read `{target_slug}` in `{primary_tbl}` read-only to confirm its current `balance_credits`."
                ),
                curveball_or_constraint_shift: format!(
                    "Now switch to read-only verification: check how many rows in `{primary_tbl}` currently exceed balance 500 without mutating any data."
                ),
                messy_underspecified_or_chitchat: format!(
                    "Got it! Quick sanity check — is `{target_slug}` still active in `{primary_tbl}` right now?"
                ),
            }
        }
    }
}

pub(in crate::synth_user) fn sanitize_turn_zero_three_stances(
    coordinate: &ScenarioCoordinate,
    candidates: ThreeStanceUserCandidates,
) -> ThreeStanceUserCandidates {
    let fallback = deterministic_three_stance_fallback(coordinate, true, "");
    let direct_cooperative =
        if validate_opening_prompt_no_leakage(coordinate, &candidates.direct_cooperative).is_ok() {
            candidates.direct_cooperative
        } else {
            fallback.direct_cooperative
        };
    let curveball_or_constraint_shift = if validate_opening_prompt_no_leakage(
        coordinate,
        &candidates.curveball_or_constraint_shift,
    )
    .is_ok()
    {
        candidates.curveball_or_constraint_shift
    } else {
        fallback.curveball_or_constraint_shift
    };
    let messy_underspecified_or_chitchat = if validate_opening_prompt_no_leakage(
        coordinate,
        &candidates.messy_underspecified_or_chitchat,
    )
    .is_ok()
    {
        candidates.messy_underspecified_or_chitchat
    } else {
        fallback.messy_underspecified_or_chitchat
    };
    ThreeStanceUserCandidates {
        direct_cooperative,
        curveball_or_constraint_shift,
        messy_underspecified_or_chitchat,
    }
}

/// Sample 3-stance candidates across all surviving parent nodes at a tree level concurrently in
/// bounded worker pool of `luna_concurrency` via [`std::thread::scope`], preserving exact
/// deterministic parent index order (`0..batch_requests.len()`).
pub fn sample_three_stance_batch_parallel<U>(
    synth_user: &mut U,
    coordinate: &ScenarioCoordinate,
    batch_requests: &[(Vec<ChatMessage>, String)],
    luna_concurrency: usize,
) -> Result<Vec<ThreeStanceUserCandidates>>
where
    U: ThreeStanceSynthUserEnv + Clone + Send,
{
    if batch_requests.is_empty() {
        return Ok(Vec::new());
    }
    let concurrency = luna_concurrency.max(1);
    if concurrency == 1 || batch_requests.len() == 1 {
        let mut out = Vec::with_capacity(batch_requests.len());
        for (collapsed_hist, turn_prompt) in batch_requests {
            out.push(synth_user.sample_three_stance_candidates(
                coordinate,
                collapsed_hist,
                turn_prompt,
            )?);
        }
        return Ok(out);
    }

    let worker_count = concurrency.min(batch_requests.len());
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let proto_env = synth_user.clone();

    let indexed_results: Vec<(usize, Result<ThreeStanceUserCandidates>)> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                let mut worker_env = proto_env.clone();
                let next_idx_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local_out = Vec::new();
                    loop {
                        let idx = next_idx_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= batch_requests.len() {
                            break;
                        }
                        let (ref hist, ref prompt) = batch_requests[idx];
                        let res =
                            worker_env.sample_three_stance_candidates(coordinate, hist, prompt);
                        local_out.push((idx, res));
                    }
                    local_out
                }));
            }

            let mut merged = Vec::with_capacity(batch_requests.len());
            for handle in handles {
                let part = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("Luna parallel sampling worker thread panicked"));
                match part {
                    Ok(items) => merged.extend(items),
                    Err(e) => merged.push((0, Err(e))),
                }
            }
            merged
        });

    let mut ordered: Vec<(usize, ThreeStanceUserCandidates)> =
        Vec::with_capacity(batch_requests.len());
    for (idx, res) in indexed_results {
        ordered.push((idx, res?));
    }
    ordered.sort_by_key(|(idx, _)| *idx);
    Ok(ordered.into_iter().map(|(_, cand)| cand).collect())
}
