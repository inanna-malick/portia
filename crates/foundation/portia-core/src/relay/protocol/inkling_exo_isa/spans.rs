use super::*;

/// Internal turn state owned by `RelayMachine<InklingExoIsaProtocol>`.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingExoRelayState {
    pub bank_resolution: BankResolutionPolicy,
    pub spec: Option<ExoIsaTurnRequestSpec>,
    pub spans: Vec<PenSpanRecord>,
}

pub(super) fn span_violation(step: usize, detail: impl Into<String>) -> CoreProtocolError {
    CoreProtocolError::SinglePenViolation {
        step,
        detail: detail.into(),
    }
}

const fn is_legal_assistant_control_token(tok: u32) -> bool {
    matches!(
        tok,
        TOK_MESSAGE_MODEL
            | TOK_CONTENT_TEXT
            | TOK_MODEL_END_SAMPLING
            | TOK_CONTENT_THINKING
            | TOK_END_MESSAGE
            | TOK_INVOKE_TOOL_JSON
    ) || ExoChannel::from_token_id(tok).is_some()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModeLabelForm {
    ExoOpcode(ExoChannel),
    TmlToolJson,
    TmlPlainText,
}

impl ModeLabelForm {
    pub(super) const fn is_tml_v0(self) -> bool {
        matches!(self, Self::TmlToolJson | Self::TmlPlainText)
    }
}

pub(super) fn classify_mode_label_tokens(
    tokens: &[u32],
    is_subsequent_block: bool,
) -> Result<ModeLabelForm, &'static str> {
    let slice = if is_subsequent_block {
        let Some((&TOK_MESSAGE_MODEL, rest)) = tokens.split_first() else {
            return Err("subsequent ModeLabel block must open with TOK_MESSAGE_MODEL (200001)");
        };
        rest
    } else {
        tokens
    };
    match slice {
        [tid] if !is_subsequent_block && ExoChannel::from_token_id(*tid).is_some() => {
            Ok(ModeLabelForm::ExoOpcode(
                ExoChannel::from_token_id(*tid).expect("checked is_some above"),
            ))
        }
        [TOK_CONTENT_TEXT] => Ok(ModeLabelForm::TmlPlainText),
        [plain_hdr @ .., TOK_INVOKE_TOOL_JSON]
            if plain_hdr.iter().all(|&t| t < INKLING_NATURAL_VOCAB_LIMIT) =>
        {
            Ok(ModeLabelForm::TmlToolJson)
        }
        _ => Err("ModeLabel must be [ExoChannel], [TOK_CONTENT_TEXT], or [plain_name.., TOK_INVOKE_TOOL_JSON]"),
    }
}

pub(super) fn check_no_forbidden_tokens(
    tokens: &[u32],
    step: usize,
    label: &str,
) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok == TOK_IMAGE_PLACEHOLDER || tok >= INKLING_UNPADDED_VOCAB_SIZE as u32 {
            return Err(span_violation(
                step,
                format!("forbidden or out-of-vocab token {tok} in {label}[{pos}]"),
            ));
        }
        if tok >= INKLING_NATURAL_VOCAB_LIMIT && !is_legal_assistant_control_token(tok) {
            return Err(span_violation(
                step,
                format!("reserved/unused control token {tok} in {label}[{pos}]"),
            ));
        }
    }
    Ok(())
}

pub(super) fn check_all_plain_tokens(
    tokens: &[u32],
    step: usize,
    label: &str,
) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok >= INKLING_NATURAL_VOCAB_LIMIT {
            return Err(span_violation(
                step,
                format!(
                    "expected plain BPE token (< {INKLING_NATURAL_VOCAB_LIMIT}) in {label}[{pos}], got {tok}"
                ),
            ));
        }
    }
    Ok(())
}

fn bank_matches_resolution(
    observed: CartridgeBank,
    requested: CartridgeBank,
    policy: &BankResolutionPolicy,
) -> bool {
    let resolved = policy.resolve(requested);
    match policy {
        BankResolutionPolicy::UnpatchedBaseTrunk => observed == CartridgeBank::Base,
        BankResolutionPolicy::ManifestMounted(_) | BankResolutionPolicy::MeasuredManifest(_) => observed == resolved,
        BankResolutionPolicy::Released { steered, base_passthrough, .. } =>
            (steered.contains(&requested) || base_passthrough.contains(&requested)) && observed == resolved,
        BankResolutionPolicy::AllRequestedMounted => observed == resolved || observed == CartridgeBank::Base,
    }
}

/// Option C (`2`-Token Lookahead + Intra-CoT `## {Op} Plan` Gear-Shift) `15`-Token ISA `WireProtocol`.
///
/// ### Canonical `PenSpanRecord` Schedule Verified by `verify_pen_schedule`
/// 1. Retained thinking:
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> ExoRole(_) | OrientTrunk | Base`): `[200_001, 200_008]`
///    - `ThinkingBody` (`PayloadPen`, `Some(role_bank) -> role_bank`): Orient Markdown deliberation
///    - Optional intra-CoT gear-shift (`plan_gear_shift`):
///      * `PostModePrefill` (`HarnessPen`, `None -> ExoPlan(op) | Base`): `## {Op} Plan\n` header
///      * `PlanBody` (`PayloadPen`, `Some(ExoPlan(op)) -> ExoPlan(op)`): opcode-specific plan anchor
///    - `PostThinkingPrefill` (`HarnessPen`, `None -> OrientTrunk | Base`): `[200_010, 200_001]`
/// 2. Thinking envelope disabled:
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> OrientTrunk | Base`): `[200_001]`
/// 3. Single-token `ExoChannel` opcode + payload:
///    - `ModeLabel` (`RouterPen`, `Some(OrientTrunk | Base)`): `[channel.token_id()]` (`200_039..200_057`)
///    - Optional `PostPlanPrefill` (`HarnessPen`, `None -> ExoPayload(op) | Base`): `prefill_hud_text`
///    - `PayloadBody` (`PayloadPen`, `Some(ExoPayload(op) | Base)`, detaching `consumer_bank -> Base` on `200_010`)
///    - `TurnComplete` (`HarnessPen`, `None -> Base`): `[200_006]`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InklingExoIsaProtocol;

/// Intra-CoT `## {Op} Plan` span input for [`InklingExoIsaProtocol::build_option_c_spans`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionCPlanSpanInput<'a> {
    pub plan_bank: CartridgeBank,
    pub header_text: &'a str,
    pub header_tokens: &'a [u32],
    pub body_text: &'a str,
    pub body_tokens: &'a [u32],
}

/// Provenance for the two end-message delimiters in the canonical span builder.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OptionCSpanEndings {
    pub thinking_budget_forced: bool,
    pub harness_detach_end_message: bool,
}

impl InklingExoIsaProtocol {
    /// Construct canonical Option C `4`-beat `PenSpanRecord`s across both paths:
    /// - **Workhorse fast-path (`plan_section == None`):**
    ///   `<|message_model|><|content_thinking|>{orient_thinking_md}<|end_message|>` (`role_bank`)
    ///   `-> <|message_model|><|content_invoke_tool_{op}|>` (`orient_bank`, `RouterPen`)
    ///   `-> {injected_hud?}{raw_payload}` (`payload_bank`, `PayloadPen`)
    ///   `+ <|end_message|><|content_model_end_sampling|>` (`HarnessPen` -> `Base`).
    /// - **Intra-CoT Gear-Shift path (`plan_section == Some(...)`):**
    ///   Single `<|content_thinking|>` envelope split across `ThinkingBody` (`role_bank`) and
    ///   `PostModePrefill` + `PlanBody` (`plan_bank`) before closing `<|end_message|>`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_option_c_spans(
        role_bank: CartridgeBank,
        orient_bank: CartridgeBank,
        channel: ExoChannel,
        payload_bank: CartridgeBank,
        orient_thinking_md: &str,
        orient_thinking_tokens: &[u32],
        plan_section: Option<OptionCPlanSpanInput<'_>>,
        injected_hud: Option<(&str, &[u32])>,
        raw_payload: &str,
        payload_plain_tokens: &[u32],
        endings: OptionCSpanEndings,
    ) -> Result<Vec<PenSpanRecord>, CoreProtocolError> {
        let mut spans = Vec::with_capacity(9);
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: role_bank,
            text: "<|message_model|><|content_thinking|>".to_string(),
            token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        });
        if !orient_thinking_tokens.is_empty() {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                text: orient_thinking_md.to_string(),
                token_ids: orient_thinking_tokens.to_vec(),
            });
        }
        if let Some(plan) = plan_section {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: plan.plan_bank,
                text: plan.header_text.to_string(),
                token_ids: plan.header_tokens.to_vec(),
            });
            if !plan.body_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::PlanBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(plan.plan_bank),
                    consumer_bank: plan.plan_bank,
                    text: plan.body_text.to_string(),
                    token_ids: plan.body_tokens.to_vec(),
                });
            }
        }
        spans.push(PenSpanRecord {
            thinking_budget_forced: endings.thinking_budget_forced,
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: orient_bank,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            thinking_budget_forced: false,
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(orient_bank),
            consumer_bank: orient_bank,
            text: channel.token_str().to_string(),
            token_ids: vec![channel.token_id()],
        });
        if let Some((hud_text, hud_tokens)) = injected_hud {
            if !hud_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::PostPlanPrefill,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: payload_bank,
                    text: hud_text.to_string(),
                    token_ids: hud_tokens.to_vec(),
                });
            }
        }
        if endings.harness_detach_end_message {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(payload_bank),
                consumer_bank: payload_bank,
                text: raw_payload.to_string(),
                token_ids: payload_plain_tokens.to_vec(),
            });
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|end_message|><|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            });
        } else {
            let mut combined_ids = Vec::with_capacity(payload_plain_tokens.len() + 1);
            combined_ids.extend_from_slice(payload_plain_tokens);
            combined_ids.push(TOK_END_MESSAGE);
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(payload_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{raw_payload}<|end_message|>"),
                token_ids: combined_ids,
            });
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            });
        }
        Self::verify_pen_schedule(&spans)?;
        Ok(spans)
    }

    /// Construct canonical first-party `tml_v0` [`PenSpanRecord`]s for [`ExoWireProfile::TmlNativeBash`]
    /// (`[200001, 200008, ...cot..., 200010, 200001, ...tool_name..., 200049, ...json..., 200010, 200006]`
    /// or plain-text `[..., 200010, 200001, 200004, ...text..., 200010, 200006]`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_tml_native_bash_spans(
        open_thinking_envelope: bool,
        role_bank: CartridgeBank,
        orient_bank: CartridgeBank,
        payload_bank: CartridgeBank,
        orient_thinking_md: &str,
        orient_thinking_tokens: &[u32],
        blocks: &[(&str, &[u32], &str, &[u32])],
        endings: OptionCSpanEndings,
    ) -> Result<Vec<PenSpanRecord>, CoreProtocolError> {
        if blocks.is_empty() {
            return Err(span_violation(
                0,
                "build_tml_native_bash_spans requires at least one post-thinking assistant block",
            ));
        }
        let mut spans = Vec::with_capacity(4 + blocks.len() * 2);
        if open_thinking_envelope {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            });
            if !orient_thinking_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::ThinkingBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(role_bank),
                    consumer_bank: role_bank,
                    text: orient_thinking_md.to_string(),
                    token_ids: orient_thinking_tokens.to_vec(),
                });
            }
            spans.push(PenSpanRecord {
                thinking_budget_forced: endings.thinking_budget_forced,
                step_index: spans.len(),
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: orient_bank,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            });
        } else {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: orient_bank,
                text: "<|message_model|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL],
            });
        }

        for (b_idx, &(mode_text, mode_tokens, body_text, body_plain_tokens)) in
            blocks.iter().enumerate()
        {
            let is_last = b_idx + 1 == blocks.len();
            let (eff_mode_text, eff_mode_tokens) = if b_idx == 0 {
                (mode_text.to_string(), mode_tokens.to_vec())
            } else {
                let mut prefixed = Vec::with_capacity(1 + mode_tokens.len());
                prefixed.push(TOK_MESSAGE_MODEL);
                prefixed.extend_from_slice(mode_tokens);
                (format!("<|message_model|>{mode_text}"), prefixed)
            };
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(orient_bank),
                consumer_bank: orient_bank,
                text: eff_mode_text,
                token_ids: eff_mode_tokens,
            });
            if is_last && endings.harness_detach_end_message {
                if !body_plain_tokens.is_empty() {
                    spans.push(PenSpanRecord {
                        thinking_budget_forced: false,
                        step_index: spans.len(),
                        phase: RelayPhase::PayloadBody,
                        pen: PenOwner::PayloadPen,
                        producer_bank: Some(payload_bank),
                        consumer_bank: payload_bank,
                        text: body_text.to_string(),
                        token_ids: body_plain_tokens.to_vec(),
                    });
                }
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::TurnComplete,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: CartridgeBank::Base,
                    text: "<|end_message|><|content_model_end_sampling|>".to_string(),
                    token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
                });
            } else {
                let mut combined_ids = Vec::with_capacity(body_plain_tokens.len() + 1);
                combined_ids.extend_from_slice(body_plain_tokens);
                combined_ids.push(TOK_END_MESSAGE);
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::PayloadBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(payload_bank),
                    consumer_bank: CartridgeBank::Base,
                    text: format!("{body_text}<|end_message|>"),
                    token_ids: combined_ids,
                });
                if is_last {
                    spans.push(PenSpanRecord {
                        thinking_budget_forced: false,
                        step_index: spans.len(),
                        phase: RelayPhase::TurnComplete,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: CartridgeBank::Base,
                        text: "<|content_model_end_sampling|>".to_string(),
                        token_ids: vec![TOK_MODEL_END_SAMPLING],
                    });
                }
            }
        }
        Self::verify_pen_schedule(&spans)?;
        Ok(spans)
    }

    /// Construct canonical first-party `tml_v0` [`PenSpanRecord`]s for [`ExoWireProfile::TmlNativeTools`]
    /// where each post-thinking assistant block carries its own resolved `payload_bank`
    /// (e.g. `<|content_text|>` preamble on `ExoPayload(Respond)` followed by `read<|content_invoke_tool_json|>`
    /// on `ExoPayload(Read)`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_tml_native_tools_spans(
        open_thinking_envelope: bool,
        role_bank: CartridgeBank,
        orient_bank: CartridgeBank,
        orient_thinking_md: &str,
        orient_thinking_tokens: &[u32],
        blocks: &[(&str, &[u32], CartridgeBank, &str, &[u32])],
        endings: OptionCSpanEndings,
    ) -> Result<Vec<PenSpanRecord>, CoreProtocolError> {
        if blocks.is_empty() {
            return Err(span_violation(
                0,
                "build_tml_native_tools_spans requires at least one post-thinking assistant block",
            ));
        }
        let mut spans = Vec::with_capacity(4 + blocks.len() * 2);
        if open_thinking_envelope {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            });
            if !orient_thinking_tokens.is_empty() {
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::ThinkingBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(role_bank),
                    consumer_bank: role_bank,
                    text: orient_thinking_md.to_string(),
                    token_ids: orient_thinking_tokens.to_vec(),
                });
            }
            spans.push(PenSpanRecord {
                thinking_budget_forced: endings.thinking_budget_forced,
                step_index: spans.len(),
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: orient_bank,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            });
        } else {
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: orient_bank,
                text: "<|message_model|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL],
            });
        }

        for (b_idx, &(mode_text, mode_tokens, blk_payload_bank, body_text, body_plain_tokens)) in
            blocks.iter().enumerate()
        {
            let is_last = b_idx + 1 == blocks.len();
            let (eff_mode_text, eff_mode_tokens) = if b_idx == 0 {
                (mode_text.to_string(), mode_tokens.to_vec())
            } else {
                let mut prefixed = Vec::with_capacity(1 + mode_tokens.len());
                prefixed.push(TOK_MESSAGE_MODEL);
                prefixed.extend_from_slice(mode_tokens);
                (format!("<|message_model|>{mode_text}"), prefixed)
            };
            spans.push(PenSpanRecord {
                thinking_budget_forced: false,
                step_index: spans.len(),
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(orient_bank),
                consumer_bank: orient_bank,
                text: eff_mode_text,
                token_ids: eff_mode_tokens,
            });
            if is_last && endings.harness_detach_end_message {
                if !body_plain_tokens.is_empty() {
                    spans.push(PenSpanRecord {
                        thinking_budget_forced: false,
                        step_index: spans.len(),
                        phase: RelayPhase::PayloadBody,
                        pen: PenOwner::PayloadPen,
                        producer_bank: Some(blk_payload_bank),
                        consumer_bank: blk_payload_bank,
                        text: body_text.to_string(),
                        token_ids: body_plain_tokens.to_vec(),
                    });
                }
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::TurnComplete,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: CartridgeBank::Base,
                    text: "<|end_message|><|content_model_end_sampling|>".to_string(),
                    token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
                });
            } else {
                let mut combined_ids = Vec::with_capacity(body_plain_tokens.len() + 1);
                combined_ids.extend_from_slice(body_plain_tokens);
                combined_ids.push(TOK_END_MESSAGE);
                spans.push(PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: spans.len(),
                    phase: RelayPhase::PayloadBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(blk_payload_bank),
                    consumer_bank: CartridgeBank::Base,
                    text: format!("{body_text}<|end_message|>"),
                    token_ids: combined_ids,
                });
                if is_last {
                    spans.push(PenSpanRecord {
                        thinking_budget_forced: false,
                        step_index: spans.len(),
                        phase: RelayPhase::TurnComplete,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: CartridgeBank::Base,
                        text: "<|content_model_end_sampling|>".to_string(),
                        token_ids: vec![TOK_MODEL_END_SAMPLING],
                    });
                }
            }
        }
        Self::verify_pen_schedule(&spans)?;
        Ok(spans)
    }

    /// Extract structured post-thinking [`TmlBashAssistantBlock`]s directly from verified [`PenSpanRecord`]s.
    #[must_use]
    pub fn extract_tml_native_bash_blocks(spans: &[PenSpanRecord]) -> Vec<TmlBashAssistantBlock> {
        let mut blocks: Vec<TmlBashAssistantBlock> = Vec::new();
        let mut active_header: Option<Option<String>> = None;
        let mut body_acc = String::new();

        let flush = |hdr: &mut Option<Option<String>>,
                     acc: &mut String,
                     out: &mut Vec<TmlBashAssistantBlock>| {
            if let Some(kind) = hdr.take() {
                let body = std::mem::take(acc);
                match kind {
                    None => out.push(TmlBashAssistantBlock::PlainText { text: body }),
                    Some(header_name) => out.push(TmlBashAssistantBlock::InvokeToolJson {
                        header_name,
                        raw_json: body,
                    }),
                }
            }
        };

        for span in spans {
            match span.phase {
                RelayPhase::ModeLabel => {
                    flush(&mut active_header, &mut body_acc, &mut blocks);
                    if span.token_ids.last().copied() == Some(TOK_CONTENT_TEXT) {
                        active_header = Some(None);
                    } else if span.token_ids.last().copied() == Some(TOK_INVOKE_TOOL_JSON) {
                        let stripped = span
                            .text
                            .strip_prefix("<|message_model|>")
                            .unwrap_or(&span.text)
                            .strip_suffix("<|content_invoke_tool_json|>")
                            .unwrap_or(&span.text)
                            .to_owned();
                        active_header = Some(Some(stripped));
                    }
                }
                RelayPhase::PayloadBody => {
                    let piece = span
                        .text
                        .strip_suffix("<|end_message|>")
                        .unwrap_or(&span.text);
                    body_acc.push_str(piece);
                }
                RelayPhase::TurnComplete => {
                    flush(&mut active_header, &mut body_acc, &mut blocks);
                }
                RelayPhase::TurnOpenPrefill
                | RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill
                | RelayPhase::PostPlanPrefill => {}
            }
        }
        flush(&mut active_header, &mut body_acc, &mut blocks);
        blocks
    }

    /// Validate and lower a worker `ExoIsaTurnOutput` into a `CompletedRelayTurn<Self>`.
    pub fn finalize_span_output(
        bank_resolution: &BankResolutionPolicy,
        spec: &ExoIsaTurnRequestSpec,
        output: ExoIsaTurnOutput,
    ) -> Result<CompletedRelayTurn<Self>, CoreProtocolError> {
        if let Some(def) = &spec.visit41_deflator {
            def.validate("ExoIsaTurnRequestSpec.visit41_deflator")?;
        }
        if let Some(act) = &spec.turn_actuation {
            act.validate("ExoIsaTurnRequestSpec.turn_actuation")?;
        }
        if let Some(ref sha) = output.states_blob_sha256 {
            if !is_valid_lowercase_sha256_hex(sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoIsaTurnOutput.states_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        let mut seen_channels = BTreeSet::new();
        for b in &spec.branches {
            if !seen_channels.insert(b.channel) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "duplicate ExoChannel {:?} in ExoIsaTurnRequestSpec branches",
                    b.channel
                )));
            }
        }
        let branch = spec
            .branches
            .iter()
            .find(|b| b.channel == output.channel)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(format!(
                    "selected ExoChannel {:?} is not present in ExoIsaTurnRequestSpec branches",
                    output.channel
                ))
            })?;
        let plan_channel = output.pre_plan_channel.unwrap_or(output.channel);
        let plan_branch = spec
            .branches
            .iter()
            .find(|b| b.channel == plan_channel)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(format!(
                    "pre_plan_channel {:?} is not present in ExoIsaTurnRequestSpec branches",
                    plan_channel
                ))
            })?;

        Self::verify_pen_schedule(&output.spans)?;

        // Cross-check ThinkingBody, PlanBody, ModeLabel, and PayloadBody banks + token budgets.
        let mut orient_cot_tokens = 0usize;
        let mut plan_cot_tokens = 0usize;
        let mut payload_plain_tokens = 0usize;
        let mut active_block_branch: &ExoIsaBranchSpec = branch;
        let mut active_block_payload_tokens = 0usize;
        let mut observed_channel: Option<ExoChannel> = None;
        let mut observed_tml_blocks = 0usize;
        let mut saw_tml_tool_json_block = false;

        for (idx, span) in output.spans.iter().enumerate() {
            match span.phase {
                RelayPhase::PostThinkingPrefill => {
                    if !spec.effort.opens_thinking_envelope()
                        || !bank_matches_resolution(span.consumer_bank, spec.orient_bank, bank_resolution)
                    {
                        return Err(span_violation(idx, "thinking close requires an open thinking envelope and the resolved orient bank"));
                    }
                }
                RelayPhase::ThinkingBody => {
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    orient_cot_tokens += plain_n;
                    let expected_valid = if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        span.producer_bank.is_some_and(|prod| {
                            bank_matches_resolution(prod, spec.role_stance_bank, bank_resolution)
                        })
                    } else {
                        bank_matches_resolution(span.consumer_bank, spec.role_stance_bank, bank_resolution)
                    };
                    if !expected_valid {
                        return Err(span_violation(
                            idx,
                            format!(
                                "ThinkingBody bank {:?} incompatible with requested {:?}",
                                span.consumer_bank, spec.role_stance_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PostModePrefill => {
                    let Some(gear) = &plan_branch.plan_gear_shift else {
                        return Err(span_violation(
                            idx,
                            "PostModePrefill span emitted when plan_branch.plan_gear_shift is None",
                        ));
                    };
                    if !bank_matches_resolution(span.consumer_bank, gear.plan_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PostModePrefill bank {:?} incompatible with gear.plan_bank {:?}",
                                span.consumer_bank, gear.plan_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PlanBody => {
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    plan_cot_tokens += plain_n;
                    let Some(gear) = &plan_branch.plan_gear_shift else {
                        return Err(span_violation(
                            idx,
                            "PlanBody span emitted when plan_branch.plan_gear_shift is None",
                        ));
                    };
                    let expected_valid = if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        span.producer_bank.is_some_and(|prod| {
                            bank_matches_resolution(prod, gear.plan_bank, bank_resolution)
                        })
                    } else {
                        bank_matches_resolution(span.consumer_bank, gear.plan_bank, bank_resolution)
                    };
                    if !expected_valid {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PlanBody bank {:?} incompatible with gear.plan_bank {:?}",
                                span.consumer_bank, gear.plan_bank
                            ),
                        ));
                    }
                }
                RelayPhase::PostPlanPrefill => {
                    if !bank_matches_resolution(span.consumer_bank, branch.payload_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PostPlanPrefill bank {:?} incompatible with branch {:?}",
                                span.consumer_bank, branch.payload_bank
                            ),
                        ));
                    }
                }
                RelayPhase::ModeLabel => {
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "ModeLabel missing producer_bank"));
                    };
                    if !bank_matches_resolution(prod, spec.orient_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "ModeLabel producer_bank {:?} incompatible with requested {:?}",
                                prod, spec.orient_bank
                            ),
                        ));
                    }
                    let is_subsequent = observed_channel.is_some() || observed_tml_blocks > 0;
                    let form = classify_mode_label_tokens(&span.token_ids, is_subsequent)
                        .map_err(|msg| span_violation(idx, msg))?;
                    match (spec.wire_profile, form) {
                        (
                            ExoWireProfile::LegacyJson | ExoWireProfile::NativeSympathetic,
                            ModeLabelForm::ExoOpcode(ch),
                        ) => {
                            observed_channel = Some(ch);
                        }
                        (
                            ExoWireProfile::LegacyJson | ExoWireProfile::NativeSympathetic,
                            ModeLabelForm::TmlToolJson | ModeLabelForm::TmlPlainText,
                        ) => {
                            return Err(span_violation(
                                idx,
                                "ModeLabel must contain a single ExoChannel opcode under 15-op ExoWireProfile",
                            ));
                        }
                        (
                            ExoWireProfile::TmlNativeBash,
                            ModeLabelForm::TmlToolJson | ModeLabelForm::TmlPlainText,
                        ) => {
                            observed_tml_blocks += 1;
                            observed_channel = Some(ExoChannel::Bash);
                        }
                        (ExoWireProfile::TmlNativeBash, ModeLabelForm::ExoOpcode(ch)) => {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "TmlNativeBash forbids 15-op ExoChannel opcode {ch:?} ({}) on wire",
                                    ch.token_id()
                                ),
                            ));
                        }
                        (ExoWireProfile::TmlNativeTools, ModeLabelForm::TmlPlainText) => {
                            observed_tml_blocks += 1;
                            let blk_branch = spec
                                .branches
                                .iter()
                                .find(|b| b.channel == ExoChannel::Respond)
                                .unwrap_or(&spec.branches[0]);
                            active_block_branch = blk_branch;
                            active_block_payload_tokens = 0;
                            if !saw_tml_tool_json_block {
                                observed_channel = Some(blk_branch.channel);
                            }
                        }
                        (ExoWireProfile::TmlNativeTools, ModeLabelForm::TmlToolJson) => {
                            observed_tml_blocks += 1;
                            let hdr_name = span
                                .text
                                .strip_prefix("<|message_model|>")
                                .unwrap_or(&span.text)
                                .strip_suffix("<|content_invoke_tool_json|>")
                                .unwrap_or(&span.text);
                            let mapped_ch = crate::exo::TmlNativeToolKind::from_tool_name(hdr_name)
                                .map(crate::exo::TmlNativeToolKind::exo_channel);
                            let blk_branch = mapped_ch
                                .and_then(|ch| spec.branches.iter().find(|b| b.channel == ch))
                                .unwrap_or(&spec.branches[0]);
                            active_block_branch = blk_branch;
                            active_block_payload_tokens = 0;
                            if !saw_tml_tool_json_block {
                                saw_tml_tool_json_block = true;
                                observed_channel = Some(blk_branch.channel);
                            }
                        }
                        (ExoWireProfile::TmlNativeTools, ModeLabelForm::ExoOpcode(ch)) => {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "TmlNativeTools forbids 15-op ExoChannel opcode {ch:?} ({}) on wire",
                                    ch.token_id()
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::PayloadBody => {
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "PayloadBody missing producer_bank"));
                    };
                    let expected_payload_bank = if spec.wire_profile == ExoWireProfile::TmlNativeTools {
                        active_block_branch.payload_bank
                    } else {
                        branch.payload_bank
                    };
                    if !bank_matches_resolution(prod, expected_payload_bank, bank_resolution) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "PayloadBody producer_bank {:?} incompatible with branch {:?}",
                                prod, expected_payload_bank
                            ),
                        ));
                    }
                    let plain_n = match span.token_ids.last().copied() {
                        Some(TOK_END_MESSAGE) => span.token_ids.len() - 1,
                        _ => span.token_ids.len(),
                    };
                    payload_plain_tokens += plain_n;
                    active_block_payload_tokens += plain_n;
                    if spec.wire_profile == ExoWireProfile::TmlNativeTools
                        && active_block_branch.max_payload_tokens > 0
                        && active_block_payload_tokens > active_block_branch.max_payload_tokens
                    {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "PayloadBody token count {} exceeds max_payload_tokens {} for {:?}",
                            active_block_payload_tokens,
                            active_block_branch.max_payload_tokens,
                            active_block_branch.channel
                        )));
                    }
                }
                RelayPhase::TurnOpenPrefill | RelayPhase::TurnComplete => {}
            }
        }

        if plan_branch.plan_gear_shift.is_none()
            && output.plan_section_md.as_deref().is_some_and(|s| !s.is_empty())
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "non-empty plan_section_md returned for workhorse fast-path channel {:?} (`plan_gear_shift == None`)",
                plan_channel
            )));
        }

        if orient_cot_tokens > spec.max_orient_thinking_tokens {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ThinkingBody token count {orient_cot_tokens} exceeds max_orient_thinking_tokens {}",
                spec.max_orient_thinking_tokens
            )));
        }
        if let Some(gear) = &plan_branch.plan_gear_shift {
            if plan_cot_tokens > gear.max_plan_tokens {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "PlanBody token count {plan_cot_tokens} exceeds max_plan_tokens {}",
                    gear.max_plan_tokens
                )));
            }
        }
        if spec.wire_profile != ExoWireProfile::TmlNativeTools
            && branch.max_payload_tokens > 0
            && payload_plain_tokens > branch.max_payload_tokens
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "PayloadBody token count {payload_plain_tokens} exceeds max_payload_tokens {}",
                branch.max_payload_tokens
            )));
        }
        if observed_channel != Some(output.channel) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ModeLabel opcode {:?} does not match output.channel {:?}",
                observed_channel, output.channel
            )));
        }
        if let Some(act) = &spec.turn_actuation {
            if output.turn_origin != crate::exo::ExoTurnOrigin::Stock
                && output.turn_origin != act.turn_origin()
            {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoIsaTurnOutput.turn_origin ({:?}) contradicts requested turn_actuation ({:?})",
                    output.turn_origin,
                    act.turn_origin()
                )));
            }
            match act {
                crate::exo::ExoTurnActuationWire::SeededThink(seeded) => {
                    if !spec.effort.opens_thinking_envelope()
                        || seeded.stem_token_ids.len() >= spec.max_orient_thinking_tokens
                    {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "SeededThink stem length ({}) requires open thinking envelope and < max_orient_thinking_tokens ({})",
                            seeded.stem_token_ids.len(),
                            spec.max_orient_thinking_tokens
                        )));
                    }
                    if !seeded.stem_token_ids.is_empty() {
                        let observed_thinking: Vec<u32> = output
                            .spans
                            .iter()
                            .filter(|s| s.phase == RelayPhase::ThinkingBody)
                            .flat_map(|s| {
                                let slice = match s.token_ids.last().copied() {
                                    Some(TOK_END_MESSAGE) => &s.token_ids[..s.token_ids.len() - 1],
                                    _ => s.token_ids.as_slice(),
                                };
                                slice.iter().copied()
                            })
                            .collect();
                        if !observed_thinking.starts_with(&seeded.stem_token_ids) {
                            return Err(CoreProtocolError::BoundaryViolation(
                                "SeededThink ThinkingBody tokens do not begin with requested stem_token_ids".to_string(),
                            ));
                        }
                    }
                }
                crate::exo::ExoTurnActuationWire::GuidedReplay(guided) => {
                    if output.channel != guided.channel {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "GuidedReplay output.channel ({:?}) does not match requested guided.channel ({:?})",
                            output.channel, guided.channel
                        )));
                    }
                    if output.raw_payload != guided.raw_payload {
                        return Err(CoreProtocolError::BoundaryViolation(
                            "GuidedReplay output.raw_payload does not match requested guided.raw_payload".to_string(),
                        ));
                    }
                }
            }
        }

        // The worker commits the tentative lookahead only after either a natural
        // termination draw or exhaustion. A natural stop costs one sample, so
        // exactly budget plain tokens prove exhaustion of the active phase.
        let has_plan_header = output.spans.iter().any(|span| span.phase == RelayPhase::PostModePrefill);
        let has_plan_body = output.spans.iter().any(|span| span.phase == RelayPhase::PlanBody);
        if has_plan_body && !has_plan_header && plan_branch.plan_gear_shift.as_ref().is_some_and(|gear|
            !gear.section_header_markdown.is_empty()
        ) {
            return Err(span_violation(0, "missing requested plan header before PlanBody"));
        }
        let took_plan = has_plan_header || has_plan_body;
        let orient_exhausted = spec.max_orient_thinking_tokens > 0
            && orient_cot_tokens == spec.max_orient_thinking_tokens;
        let plan_exhausted = took_plan && plan_branch.plan_gear_shift.as_ref().is_some_and(|gear|
            gear.max_plan_tokens > 0 && plan_cot_tokens == gear.max_plan_tokens
        );
        if took_plan && orient_exhausted {
            return Err(span_violation(0, "plan gear shift after orient budget exhaustion"));
        }
        let forced = output.spans.iter().any(|span| span.thinking_budget_forced);
        if forced != output.thinking_budget_forced || forced != output.thinking_truncated
            || forced != (orient_exhausted || plan_exhausted)
            || (forced && spec.thinking_budget_policy != crate::ThinkingBudgetPolicy::ForceCloseAtBudget)
        {
            return Err(span_violation(0, "thinking close disagrees with budget, policy or worker receipt"));
        }

        // The selected Exo profile owns strict payload decoding. The relay
        // preserves a well-framed malformed invocation for model-visible feedback.
        let combined_plan = match &output.plan_section_md {
            Some(plan_sec) if !plan_sec.is_empty() => {
                if output.orient_thinking_md.is_empty() {
                    plan_sec.clone()
                } else {
                    format!("{}\n{}", output.orient_thinking_md, plan_sec)
                }
            }
            _ => output.orient_thinking_md.clone(),
        };
        let full_wire_text: String = output.spans.iter().map(|s| s.text.as_str()).collect();

        Ok(CompletedRelayTurn {
            mode: output.channel,
            route: output.channel,
            thinking: output.orient_thinking_md,
            plan: combined_plan,
            payload: output.raw_payload.clone(),
            action: ExoIsaTurnAction {
                channel: output.channel,
                plan_section_md: output.plan_section_md,
                raw_payload: output.raw_payload,
                payload_truncated: output.payload_truncated,
            },
            full_wire_text,
            spans: output.spans,
        })
    }
}
