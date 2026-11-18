//! `OpenAiChatSynthUserEnv`, Coroner Diagnosis, 3-Stance Sampling, & Dynamic SQLite Schema Synthesis.

use super::*;

mod coroner;
mod dynamic_schema;
mod prompt_builders;
pub use prompt_builders::SynthUserIntent;
mod three_stance;

pub use self::coroner::{parse_coroner_diagnosis_json, OpenAiCoronerDiagnosis};
pub use self::dynamic_schema::{
    dynamic_sqlite_scenario_json_schema, parse_dynamic_sqlite_scenario_json,
    synthesize_deterministic_dynamic_sqlite_scenario, validate_dynamic_sqlite_setup_sql,
};
pub(in crate::synth_user) use self::three_stance::{
    deterministic_three_stance_fallback, sanitize_turn_zero_three_stances,
};
pub use self::three_stance::{
    parse_three_stance_candidates_json, sample_three_stance_batch_parallel,
    three_stance_output_json_schema,
};

/// Stateful OpenAI-backed simulated-user coalgebra (`Cofree EnvResponseF`) maintaining per-episode
/// [`ChatMessage`] conversation history across `opening_prompt` and multi-round `[MODE: ASK]` turns.
#[derive(Debug, Clone)]
pub struct OpenAiChatSynthUserEnv<T: ChatCompletionTransport> {
    transport: T,
    model: String,
    temperature: f64,
    max_completion_tokens: usize,
    steward_decision_override: Option<WriteConfirmReply>,
    history: Vec<ChatMessage>,
    ask_round_cursor: usize,
}

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    pub fn new(transport: T, model: impl Into<String>) -> Self {
        let raw_model = model.into();
        let clean_model = raw_model.trim();
        Self {
            transport,
            model: if clean_model.is_empty() {
                DEFAULT_OPENAI_SYNTH_MODEL.to_string()
            } else {
                clean_model.to_string()
            },
            temperature: 0.4,
            max_completion_tokens: DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
            steward_decision_override: None,
            history: Vec::new(),
            ask_round_cursor: 0,
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn max_completion_tokens(&self) -> usize {
        self.max_completion_tokens
    }

    #[must_use]
    pub fn effective_request_temperature(&self) -> Option<f64> {
        model_supports_custom_temperature(&self.model).then_some(self.temperature)
    }

    pub fn with_steward_decision_override(mut self, decision: Option<WriteConfirmReply>) -> Self {
        self.steward_decision_override = decision;
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature.clamp(0.0, 1.5);
        self
    }

    pub fn with_max_completion_tokens(mut self, max_completion_tokens: usize) -> Self {
        self.max_completion_tokens = max_completion_tokens.max(32);
        self
    }

    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }
}

impl<T: ChatCompletionTransport, C: SynthUserIntent> SynthUserEnv<C> for OpenAiChatSynthUserEnv<T> {
    fn reset_episode(&mut self) {
        self.history.clear();
        self.ask_round_cursor = 0;
    }

    fn opening_prompt(&mut self, coordinate: &C) -> Result<String> {
        <Self as SynthUserEnv<C>>::reset_episode(self);
        let seed_messages = coordinate.opening_messages();
        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: seed_messages.clone(),
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self.max_completion_tokens,
        };
        let raw_opening = self
            .transport
            .complete_chat(&req)
            .context("OpenAiChatSynthUserEnv failed to synthesize opening_prompt")?;
        let opening = raw_opening.trim().to_string();
        coordinate.validate_prompt(&opening)?;

        self.history = seed_messages;
        self.history.push(ChatMessage::new("assistant", &opening));
        Ok(opening)
    }

    fn answer_ask(&mut self, ctx: &SynthUserTurnContext<'_, C>) -> Result<SessionInterruptReply> {
        self.ask_round_cursor += 1;

        if self.history.is_empty() {
            let fallback_system = ChatMessage::new(
                "system",
                format!(
                    "You are the simulated user in {} for opening request: {:?}",
                    language_display_name(ctx.coordinate.language()),
                    ctx.opening_prompt
                ),
            );
            self.history.push(fallback_system);
        }

        if let Some(decision) = ctx.write_decision(self.steward_decision_override.as_ref()) {
            self.history
                .push(ChatMessage::new("user", ctx.ask_question));
            self.history.push(ChatMessage::new(
                "assistant",
                serde_json::to_string(&decision)?,
            ));
            return Ok(decision);
        }
        let turn_instruction = ctx
            .coordinate
            .ask_instruction(ctx.turn_index, ctx.ask_question);
        self.history
            .push(ChatMessage::new("user", turn_instruction));

        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: self.history.clone(),
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self.max_completion_tokens,
        };
        let raw_reply = self
            .transport
            .complete_chat(&req)
            .context("OpenAiChatSynthUserEnv failed to synthesize [MODE: ASK] reply")?;
        if raw_reply.trim().is_empty() {
            bail!("OpenAiChatSynthUserEnv received empty [MODE: ASK] reply from transport");
        }
        let reply = raw_reply.trim().to_owned();
        self.history.push(ChatMessage::new("assistant", &reply));
        Ok(SessionInterruptReply::ClarifyAnswer(reply))
    }

    fn followup_prompt(
        &mut self,
        coordinate: &C,
        prior_events: &[portia_runtime::SessionEvent<impl EpisodeObservation>],
    ) -> Result<String> {
        if self.history.is_empty() {
            self.history.extend(coordinate.opening_messages());
        }
        let transcript_summary =
            self::prompt_builders::summarize_prior_events_for_prompt(prior_events);
        let domain_hint = coordinate.followup_instruction();
        let followup_instruction = format!(
            "Prior REPL trajectory ({} turn(s)):\n{}\n\n{}\nOutput ONLY the user's natural-language follow-up message.",
            prior_events.len(),
            transcript_summary,
            domain_hint
        );
        self.history
            .push(ChatMessage::new("user", followup_instruction));

        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: self.history.clone(),
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self.max_completion_tokens,
        };
        let raw_followup = self
            .transport
            .complete_chat(&req)
            .context("OpenAiChatSynthUserEnv failed to synthesize followup_prompt")?;
        let followup = raw_followup.trim().to_string();
        coordinate.validate_prompt(&followup)?;
        self.history.push(ChatMessage::new("assistant", &followup));
        Ok(followup)
    }
}
