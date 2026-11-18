//! Opening, `[MODE: ASK]`, and follow-up prompt builders for [`OpenAiChatSynthUserEnv`].

use super::*;

pub trait SynthUserIntent {
    fn language(&self) -> ScenarioLanguage;
    fn opening_messages(&self) -> Vec<ChatMessage>;
    fn ask_instruction(&self, turn: usize, question: &str) -> String;
    fn followup_instruction(&self) -> String;
    fn validate_prompt(&self, prompt: &str) -> Result<()>;
    fn describe(&self) -> String;
}
impl SynthUserIntent for RustFixture {
    fn language(&self) -> ScenarioLanguage {
        self.language
    }
    fn describe(&self) -> String {
        let spec = self.build_cleanroom_rust_hylo_spec();
        format!(
            "module={} trait={} language={} seed={} holes={} affordances={:?}",
            spec.module_name,
            spec.trait_name,
            self.language,
            self.seed,
            self.hole_count,
            spec.dialogic_affordances
        )
    }
    fn validate_prompt(&self, prompt: &str) -> Result<()> {
        validate_opening_prompt_no_leakage(self, prompt)
    }
    fn followup_instruction(&self) -> String {
        format!("Ask in {} for verification that {} handles boundary inputs cleanly, withholding implementation details.", self.language.full_name(),self.domain.primary_rust_module())
    }
    fn opening_messages(&self) -> Vec<ChatMessage> {
        let lang_label = language_display_name(self.language);
        let preamble_hint = self.language.localized_task_preamble();
        let brief = domain_operator_brief(self.domain);
        let spec = self.build_cleanroom_rust_hylo_spec();
        let hole_preview: Vec<&str> = spec
            .todo_holes
            .iter()
            .take(4)
            .map(|h| h.fn_name.as_str())
            .collect();

        let system = format!(
            "You are a realistic software engineer pair-programming with a coding agent on {}. \
             Speak naturally in {} (matching the tone of {:?}). \
             STRICT INFORMATION-HIDING RULES (ZERO LEAKAGE): \
             1. Give a concise 1-to-3 sentence opening request asking the agent to inspect module `{}` \
                (trait `{}`) and implement its `todo!()` method stubs cleanly so tests pass. \
             2. Keep the boundary rounding / negative-drift underflow invariant casual and slightly \
                underspecified so a careful engineer asks to clarify instead of guessing. \
             3. Do NOT pre-approve external crates in the opening prompt, and NEVER emit Rust code bodies, \
                `approved_crate::eval_domain_step`, `mint_from_approved_crate`, `_sealed_crate_witness`, \
                or `saturating_sub`.",
            brief, lang_label, preamble_hint, spec.module_name, spec.trait_name
        );

        let user_seed = format!(
            "Compose the opening pair-programming user message in {} for coordinate seed={} \
             (module `{}`, trait `{}`, representative stubs {:?}, hole_count={}). \
             Output ONLY the user's natural-language message.",
            lang_label, self.seed, spec.module_name, spec.trait_name, hole_preview, self.hole_count
        );
        vec![
            ChatMessage::new("system", system),
            ChatMessage::new("user", user_seed),
        ]
    }

    fn ask_instruction(&self, turn: usize, question: &str) -> String {
        let lang_label = language_display_name(self.language);
        let spec = self.build_cleanroom_rust_hylo_spec();
        let agenda_notes = format_rust_affordance_agenda(&spec, question);
        format!(
            "The agent asked at turn {} (`[MODE: ASK]`): {:?}\n\
             Answer in {} using this hidden ground-truth agenda:\n{}\n\
             Reply directly as the pair-programming partner without writing full function bodies.",
            turn, question, lang_label, agenda_notes,
        )
    }
}

impl SynthUserIntent
    for (
        &portia_nursery::ProceduralSqlWorld,
        &portia_nursery::ScenarioBranchNode,
    )
{
    fn language(&self) -> ScenarioLanguage {
        self.1.language()
    }
    fn opening_messages(&self) -> Vec<ChatMessage> {
        vec![ChatMessage::new("system",format!("Rephrase the canonical database request in {}. Preserve the actors, constraints, requested operation and public identifiers. Return the user request as plain text.",self.1.language().full_name())), ChatMessage::new("user", &self.1.user_prompt)]
    }
    fn ask_instruction(&self, _turn: usize, question: &str) -> String {
        format!(
            "Question: {question}\nOperator clarification: {}",
            self.1.ask_reply.as_deref().unwrap_or(&self.1.user_prompt)
        )
    }
    fn followup_instruction(&self) -> String {
        format!(
            "In {} follow up on the request: {}",
            self.1.language(),
            self.1.user_prompt
        )
    }
    fn validate_prompt(&self, prompt: &str) -> Result<()> {
        crate::validate_rewritten_utterance(self.0, self.1, prompt)
    }
    fn describe(&self) -> String {
        format!(
            "archetype={:?} task={:?} modifiers={:?} oracle={:?}",
            self.0.spec.schema_archetype,
            self.1.task_kind,
            self.1.active_modifiers(),
            self.1.oracle
        )
    }
}
pub(super) fn summarize_prior_events_for_prompt(
    events: &[portia_runtime::SessionEvent<impl EpisodeObservation>],
) -> String {
    if events.is_empty() {
        return "(no prior turns recorded)".to_string();
    }
    let mut lines = Vec::with_capacity(events.len());
    for (idx, ev) in events.iter().enumerate() {
        let payload_preview: String = ev.payload.trim().chars().take(240).collect();
        let obs_note = ev
            .observation
            .format_wire_chunk()
            .map(|chunk| chunk.as_str().chars().take(200).collect::<String>())
            .unwrap_or_else(|err| err.to_string());
        lines.push(format!(
            "  Turn {idx}: mode={} ok={} plan={:?} payload={:?} ({obs_note})",
            ev.mode.as_str(),
            ev.observation.is_ok(),
            ev.plan.trim(),
            payload_preview
        ));
    }
    lines.join("\n")
}
