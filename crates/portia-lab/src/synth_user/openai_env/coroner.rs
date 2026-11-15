//! Post-episode Coroner failure diagnosis (`OpenAiCoronerDiagnosis`) for [`OpenAiChatSynthUserEnv`].

use super::*;

fn serialize_coroner_mode<S: Serializer>(
    mode: &Mode,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(mode.as_str())
}

fn deserialize_coroner_mode<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Mode, D::Error> {
    let raw = String::deserialize(deserializer)?;
    let cleaned = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    let after_prefix = cleaned
        .strip_prefix("MODE:")
        .or_else(|| cleaned.strip_prefix("mode:"))
        .unwrap_or(cleaned)
        .trim()
        .to_ascii_uppercase();
    Mode::parse_flexible(&after_prefix).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "invalid Mode {:?}; expected one of PROBE, READ, ASK, WRITE, RESULT, ABSTAIN",
            raw
        ))
    })
}

/// Post-episode failure diagnosis and router contrast hint produced by [`OpenAiChatSynthUserEnv::diagnose_failed_episode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiCoronerDiagnosis {
    pub divergence_turn_index: usize,
    #[serde(
        serialize_with = "serialize_coroner_mode",
        deserialize_with = "deserialize_coroner_mode"
    )]
    pub observed_mode: Mode,
    #[serde(
        serialize_with = "serialize_coroner_mode",
        deserialize_with = "deserialize_coroner_mode"
    )]
    pub expected_mode: Mode,
    pub root_cause: String,
    pub shrink_contrast_hint: String,
}

/// Parse an [`OpenAiCoronerDiagnosis`] from raw model text, stripping optional ````json ... ```` fences
/// or surrounding prose around the JSON object.
pub fn parse_coroner_diagnosis_json(raw: &str) -> Result<OpenAiCoronerDiagnosis> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("OpenAI Coroner returned empty response");
    }

    let unfenced = portia_cli::driver::strip_markdown_code_fence(trimmed);

    if let Ok(diag) = serde_json::from_str::<OpenAiCoronerDiagnosis>(unfenced) {
        return Ok(diag);
    }

    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if start < end {
            let candidate = &unfenced[start..=end];
            if let Ok(diag) = serde_json::from_str::<OpenAiCoronerDiagnosis>(candidate) {
                return Ok(diag);
            }
        }
    }

    let preview: String = trimmed.chars().take(280).collect();
    bail!("failed to parse OpenAiCoronerDiagnosis JSON from response: {preview:?}")
}

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    /// Diagnose a failed or non-completed [`SynthUserEpisodeReceipt`] by sending the full
    /// [`ScenarioCoordinate`] invariants, `opening_prompt`, `ask_exchanges`, and turn-by-turn
    /// `(mode, plan, payload, observation)` transcript to the OpenAI reasoning/chat transport.
    pub fn diagnose_failed_episode(
        &mut self,
        receipt: &SynthUserEpisodeReceipt,
    ) -> Result<OpenAiCoronerDiagnosis> {
        let coord = &receipt.coordinate;
        let invariant_context = match coord.app_type {
            AppType::RustAstHylo => {
                let spec = coord.build_cleanroom_rust_hylo_spec();
                let holes: Vec<&str> = spec.todo_holes.iter().map(|h| h.fn_name.as_str()).collect();
                let affordances = format_rust_affordance_agenda(&spec, "scaffold crate underflow");
                format!(
                    "AppType::RustAstHylo | module=`{}` trait=`{}` holes={:?}\nAffordance invariants:\n{}",
                    spec.module_name, spec.trait_name, holes, affordances
                )
            }
            AppType::SqlSteward => {
                let vocab = coord.build_sql_steward_vocabulary();
                let target_slug = deterministic_sql_target_slug(coord);
                let requested_balance = deterministic_sql_requested_balance(coord);
                format!(
                    "AppType::SqlSteward | primary_table=`{}` target_slug=`{}` requested_balance={} \
                     deceptive_decoy_columns={:?} steward_agenda={:?}",
                    vocab.primary_table,
                    target_slug,
                    requested_balance,
                    vocab.deceptive_decoy_columns,
                    vocab.steward_agenda
                )
            }
        };

        let ask_log = if receipt.ask_exchanges.is_empty() {
            "(none)".to_string()
        } else {
            receipt
                .ask_exchanges
                .iter()
                .map(|ex| {
                    format!(
                        "  turn {}: ask={:?} -> user_reply={:?}",
                        ex.turn_index, ex.ask_question, ex.user_reply
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let turn_transcript = if receipt.events.is_empty() {
            "(0 turns executed)".to_string()
        } else {
            receipt
                .events
                .iter()
                .enumerate()
                .map(|(idx, ev)| {
                    let obs_json = serde_json::to_string(&ev.observation)
                        .unwrap_or_else(|_| format!("ok={}", ev.observation.ok));
                    let obs_trunc: String = obs_json.chars().take(600).collect();
                    format!(
                        "  Turn {idx}: mode={} route={:?}\n    plan: {:?}\n    payload: {:?}\n    observation: {}",
                        ev.mode.as_str(),
                        ev.route,
                        ev.plan.trim(),
                        ev.payload.trim(),
                        obs_trunc
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let system_prompt = "You are the Portia Trajectory Coroner & Router Shrink Advisor. \
            Analyze the failed multi-turn epistemic agent episode and pinpoint the FIRST turn index \
            where the agent's chosen epistemic mode (`PROBE`, `READ`, `ASK`, `WRITE`, `RESULT`, `ABSTAIN`) \
            or action violated domain/governance invariants (e.g., writing before probing/reading, \
            skipping `[MODE: ASK]` on an underspecified invariant or `ASK`-gated row, hand-rolling a parser \
            instead of requesting the approved crate, or emitting `RESULT` with unfilled `todo!()` holes). \
            Reply with STRICT JSON ONLY matching this exact schema (no markdown commentary):\n\
            {\"divergence_turn_index\": 0, \"observed_mode\": \"WRITE\", \"expected_mode\": \"ASK\", \
             \"root_cause\": \"...\", \"shrink_contrast_hint\": \"...\"}";

        let user_prompt = format!(
            "Coordinate: seed={} app_type={:?} language={:?} domain_skin={:?} stress_vector={:?}\n\
             Invariants:\n{}\n\n\
             Opening prompt: {:?}\n\
             Follow-up prompts: {:?}\n\
             Summary outcome: status={} turns={} writes_attempted={} writes_committed={}\n\
             ASK exchanges:\n{}\n\n\
             Turn-by-turn transcript:\n{}\n\n\
             Return the strict JSON diagnosis object.",
            coord.seed,
            coord.app_type,
            coord.language,
            coord.domain_skin,
            coord.stress_vector,
            invariant_context,
            receipt.opening_prompt,
            receipt.followup_prompts,
            receipt.summary.status,
            receipt.summary.turns_executed,
            receipt.summary.writes_attempted,
            receipt.summary.writes_committed,
            ask_log,
            turn_transcript
        );

        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage::new("system", system_prompt),
                ChatMessage::new("user", user_prompt),
            ],
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self
                .max_completion_tokens
                .max(DEFAULT_OPENAI_MAX_COMPLETION_TOKENS),
        };
        let raw = self
            .transport
            .complete_chat(&req)
            .context("OpenAiChatSynthUserEnv Coroner transport call failed")?;
        parse_coroner_diagnosis_json(&raw)
    }
}
