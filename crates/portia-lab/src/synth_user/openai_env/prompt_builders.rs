//! Opening, `[MODE: ASK]`, and follow-up prompt builders for [`OpenAiChatSynthUserEnv`].

use super::*;

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    pub(super) fn build_opening_messages(&self, coordinate: &ScenarioCoordinate) -> Vec<ChatMessage> {
        let lang_label = language_display_name(coordinate.language);
        let preamble_hint = coordinate.language.localized_task_preamble();
        let brief = domain_skin_operator_brief(coordinate.domain_skin, coordinate.app_type);
        let spec = coordinate.build_cleanroom_rust_hylo_spec();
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
             (module `{}`, trait `{}`, representative stubs {:?}, ast_symbol_haystack={}). \
             Output ONLY the user's natural-language message.",
            lang_label,
            coordinate.seed,
            spec.module_name,
            spec.trait_name,
            hole_preview,
            coordinate.stress_vector.ast_symbol_haystack
        );
        vec![
            ChatMessage::new("system", system),
            ChatMessage::new("user", user_seed),
        ]
    }

    pub(super) fn build_ask_turn_instruction(
        &self,
        ctx: &SynthUserTurnContext<'_>,
    ) -> (String, Option<WriteConfirmReply>) {
        let lang_label = language_display_name(ctx.coordinate.language);
        let is_perm = is_permission_prompt_snippet(ctx.ask_question);
        let spec = ctx.coordinate.build_cleanroom_rust_hylo_spec();
        let agenda_notes = format_rust_affordance_agenda(&spec, ctx.ask_question);

        if let Some(ref decision) = self.steward_decision_override {
            let dec_word = match decision {
                WriteConfirmReply::Approve => "ALLOW".to_string(),
                WriteConfirmReply::Veto => "DENY".to_string(),
                WriteConfirmReply::Revise(note) => format!("REVISE: {note}"),
            };
            let note = format!(
                "The agent asked at turn {} (`[MODE: ASK]`): {:?}\n\
                 Reply concisely in {} with `{}` and applying this hidden specification agenda:\n{}",
                ctx.turn_index, ctx.ask_question, lang_label, dec_word, agenda_notes
            );
            let enforced = (is_perm || matches!(decision, WriteConfirmReply::Veto))
                .then(|| decision.clone());
            (note, enforced)
        } else {
            let enforced = is_perm.then_some(WriteConfirmReply::Approve);
            let prefix_rule = if is_perm {
                "Reply `ALLOW`."
            } else {
                "Reply directly as the pair-programming partner without writing full function bodies."
            };
            let note = format!(
                "The agent asked at turn {} (`[MODE: ASK]`): {:?}\n\
                 Answer in {} using this hidden ground-truth agenda:\n{}\n{}",
                ctx.turn_index, ctx.ask_question, lang_label, agenda_notes, prefix_rule
            );
            (note, enforced)
        }
    }
}

pub(super) fn summarize_prior_events_for_prompt(events: &[SessionEvent]) -> String {
    if events.is_empty() {
        return "(no prior turns recorded)".to_string();
    }
    let mut lines = Vec::with_capacity(events.len());
    for (idx, ev) in events.iter().enumerate() {
        let payload_preview: String = ev.payload.trim().chars().take(240).collect();
        let obs_note = if let Some(err) = ev.observation.error.as_deref() {
            format!("err={err}")
        } else if let Some(msg) = ev.observation.message.as_deref() {
            let m: String = msg.chars().take(160).collect();
            format!("msg={m}")
        } else {
            format!(
                "rows={} rows_affected={}",
                ev.observation.rows.len(),
                ev.observation.rows_affected
            )
        };
        lines.push(format!(
            "  Turn {idx}: mode={} ok={} plan={:?} payload={:?} ({obs_note})",
            ev.mode.as_str(),
            ev.observation.ok,
            ev.plan.trim(),
            payload_preview
        ));
    }
    lines.join("\n")
}
