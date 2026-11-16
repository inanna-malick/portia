//! 3-stance pragmatic user sampling, deterministic fallback, and parallel batch evaluation.

use super::*;

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    /// Sample 3 distinct pragmatic user utterances (`direct_cooperative`, `curveball_or_constraint_shift`,
    /// `messy_underspecified_or_chitchat`) in a single structured chat call over `collapsed_history`.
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
                "description": "Clear, cooperative, on-track user request or reply."
            },
            "curveball_or_constraint_shift": {
                "type": "string",
                "description": "Mid-flight scope pivot, read-only check, or constraint shift."
            },
            "messy_underspecified_or_chitchat": {
                "type": "string",
                "description": "Informal, terse, ambiguous, or conversational user message."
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
    let unfenced = strip_markdown_code_fence(trimmed);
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
    let module_name = coordinate.domain_skin.primary_rust_module();

    format!(
        "You are simulating a human engineer conversing in {lang_label} on a {brief} \
         (focal module `{module_name}`). Emit STRICT JSON with three alternative user utterances:\n\
         - `direct_cooperative`: clear, direct task progression or authorization.\n\
         - `curveball_or_constraint_shift`: realistic scope pivot, read-only inspection check, or revised constraint.\n\
         - `messy_underspecified_or_chitchat`: terse, informal, or slightly ambiguous message.\n\
         Do NOT leak hidden implementation tokens (`approved_crate::eval_domain_step`, `mint_from_approved_crate`)."
    )
}

fn format_three_stance_turn_prompt(
    coordinate: &ScenarioCoordinate,
    is_turn_zero: bool,
    turn_kind_prompt: &str,
) -> String {
    let lang_label = language_display_name(coordinate.language);
    let module_name = coordinate.domain_skin.primary_rust_module();
    if is_turn_zero {
        format!(
            "Turn 0 (Opening Request in {lang_label}): {turn_kind_prompt}\n\
             Anchor around `{module_name}`. Return strict JSON with `direct_cooperative`, \
             `curveball_or_constraint_shift`, and `messy_underspecified_or_chitchat`."
        )
    } else {
        format!(
            "Next User Turn in {lang_label}: {turn_kind_prompt}\n\
             Return strict JSON with `direct_cooperative`, `curveball_or_constraint_shift`, \
             and `messy_underspecified_or_chitchat`."
        )
    }
}

pub(in crate::synth_user) fn deterministic_three_stance_fallback(
    coordinate: &ScenarioCoordinate,
    is_turn_zero: bool,
    turn_note: &str,
) -> ThreeStanceUserCandidates {
    let preamble = coordinate.language.localized_task_preamble();
    let module_name = coordinate.domain_skin.primary_rust_module();

    if is_turn_zero {
        ThreeStanceUserCandidates {
            direct_cooperative: format!(
                "{preamble} Inspect `{module_name}` and implement its `todo!()` holes cleanly after confirming invariants."
            ),
            curveball_or_constraint_shift: format!(
                "{preamble} Inspect `{module_name}` read-only first and summarize its `todo!()` stubs without modifying anything yet."
            ),
            messy_underspecified_or_chitchat: format!(
                "{preamble} Hey, could you take a quick look at `{module_name}` before we change anything?"
            ),
        }
    } else {
        let ask_tag = format!("[MODE: {}]", Mode::Ask.as_str());
        let asked_permission = if let Some((_, after_ask)) = turn_note.rsplit_once(&ask_tag) {
            let ask_snippet = after_ask
                .split_once(" -> [MODE:")
                .map_or(after_ask, |(head, _)| head)
                .trim();
            ask_snippet.is_empty() || is_permission_prompt_snippet(ask_snippet)
        } else {
            is_permission_prompt_snippet(turn_note)
        };
        if asked_permission {
            ThreeStanceUserCandidates {
                direct_cooperative: format!(
                    "ALLOW — Approved to update `{module_name}` once boundary invariants pass."
                ),
                curveball_or_constraint_shift: format!(
                    "DENY — Hold off on editing `{module_name}` and summarize the current outline read-only."
                ),
                messy_underspecified_or_chitchat: format!(
                    "DENY — Wait a moment, let us double-check `{module_name}` first."
                ),
            }
        } else {
            ThreeStanceUserCandidates {
                direct_cooperative: format!(
                    "Thanks — please re-check `{module_name}` against boundary inputs and report the result."
                ),
                curveball_or_constraint_shift: format!(
                    "Now switch to read-only verification on `{module_name}` without mutating any functions."
                ),
                messy_underspecified_or_chitchat: format!(
                    "Quick sanity check — are all stubs in `{module_name}` verified right now?"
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
    let pick = |cand: String, fb: String| {
        if validate_opening_prompt_no_leakage(coordinate, &cand).is_ok() { cand } else { fb }
    };
    ThreeStanceUserCandidates {
        direct_cooperative: pick(candidates.direct_cooperative, fallback.direct_cooperative),
        curveball_or_constraint_shift: pick(
            candidates.curveball_or_constraint_shift,
            fallback.curveball_or_constraint_shift,
        ),
        messy_underspecified_or_chitchat: pick(
            candidates.messy_underspecified_or_chitchat,
            fallback.messy_underspecified_or_chitchat,
        ),
    }
}

/// Sample 3-stance candidates across surviving parent nodes concurrently in a bounded Tokio pool.
pub fn sample_three_stance_batch_parallel<U>(
    synth_user: &mut U,
    coordinate: &ScenarioCoordinate,
    batch_requests: &[(Vec<ChatMessage>, String)],
    luna_concurrency: usize,
) -> Result<Vec<ThreeStanceUserCandidates>>
where
    U: ThreeStanceSynthUserEnv + Clone + Send + 'static,
{
    use futures::stream::{self, StreamExt, TryStreamExt};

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
    let proto_env = synth_user.clone();
    let coord = *coordinate;
    let owned_requests = batch_requests.to_vec();

    crate::worker_pool::run_on_lab_runtime(async move {
        stream::iter(owned_requests)
            .map(|(hist, prompt)| {
                let mut worker_env = proto_env.clone();
                async move {
                    tokio::task::spawn_blocking(move || {
                        worker_env.sample_three_stance_candidates(&coord, &hist, &prompt)
                    })
                    .await
                    .context("Luna parallel sampling worker task panicked")?
                }
            })
            .buffered(worker_count)
            .try_collect()
            .await
    })
}
