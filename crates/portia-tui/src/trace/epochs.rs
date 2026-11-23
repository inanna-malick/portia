//! `CartridgeBank` epoch coalescing and Cartridge Rack summary cards for `SidebarMode::RawTokenTrace`.

use crate::state::{AnnotatedContextSpan, ContextSpanKind, TuiModelScaleSpec, TwoPaneTuiState};
use portia_core::relay::RelayPhase;
use portia_core::CartridgeBank;
use serde::{Deserialize, Serialize};

/// A contiguous epoch of tokens in the KV/DeltaNet context window consumed under a single
/// mounted [`CartridgeBank`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeEpoch {
    pub epoch_number: usize,
    pub turn_index: usize,
    pub bank: CartridgeBank,
    pub previous_bank: Option<CartridgeBank>,
    pub token_start: usize,
    pub token_end: usize,
    pub mount_reason: String,
    pub summary_action: String,
    pub spans: Vec<AnnotatedContextSpan>,
}

/// Summary card for a slot bank installed in the widened `M -> M + widened_slots` rack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedCartridgeBankCard {
    pub bank_name: String,
    pub physical_slots: String,
    pub mechanism: String,
    pub is_currently_mounted: bool,
    pub mount_count: usize,
    pub tokens_processed: usize,
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

fn describe_mount_trigger(
    first_span: &AnnotatedContextSpan,
    prev_bank: Option<CartridgeBank>,
    scale: &TuiModelScaleSpec,
) -> String {
    match (&first_span.kind, first_span.consumer_bank) {
        (ContextSpanKind::UserPromptEnvelope { turn_index }, CartridgeBank::Base) => {
            format!("Turn {turn_index} open: Prefilled user prompt under Base W_0")
        }
        (
            ContextSpanKind::UserPromptEnvelope { turn_index },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} open: Prefilled user prompt segment under {}",
            seg.wire_key()
        ),
        (
            ContextSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnOpenPrefill,
                ..
            },
            CartridgeBank::OrientTrunk,
        ) => format!(
            "Turn {turn_index} @ '[MODE:': Mounted OrientTrunk {} router slots",
            scale.format_orient_slots()
        ),
        (
            ContextSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill | RelayPhase::PlanBody,
                ..
            },
            CartridgeBank::ModePlan(mode),
        ) => format!(
            "Turn {turn_index} @ '\\nPlan:' (after '{}]'): Switched {:?} -> ModePlan({})",
            mode.as_str(),
            prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
            mode.as_str()
        ),
        (
            ContextSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill,
                ..
            },
            CartridgeBank::ModePayload(mode),
        ) => format!(
            "Turn {turn_index} @ '\\n' (tid=198 after '{}]'): Switched {:?} -> ModePayload({}) ({})",
            mode.as_str(),
            prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (
            ContextSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostPlanPrefill,
                ..
            },
            CartridgeBank::ModePayload(mode),
        ) => format!(
            "Turn {turn_index} @ '</think>': Switched {:?} -> ModePayload({}) ({})",
            prev_bank.unwrap_or(CartridgeBank::Base),
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (
            ContextSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnComplete,
                ..
            },
            CartridgeBank::Base,
        ) => format!(
            "Turn {turn_index} @ closing route tag: Detached {:?} -> Base W_0 for <|im_end|>",
            prev_bank.unwrap_or(CartridgeBank::Base)
        ),
        (
            ContextSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id,
                ..
            },
            CartridgeBank::Base,
        ) => format!(
            "Turn {turn_index} obs {event_id}: Consumed <tool_response> into KV/DeltaNet under Base W_0"
        ),
        (
            ContextSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id,
                ..
            },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} obs {event_id}: Consumed <tool_response> into KV/DeltaNet under {}",
            seg.wire_key()
        ),
        (_, CartridgeBank::OrientTrunk) => {
            format!("Mounted OrientTrunk ({})", scale.format_orient_slots())
        }
        (_, CartridgeBank::ModePlan(mode)) => format!("Mounted ModePlan({})", mode.as_str()),
        (_, CartridgeBank::ModePayload(mode)) => format!(
            "Mounted ModePayload({}) ({})",
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (_, CartridgeBank::RoleStance(role)) => format!("Mounted {}", role.wire_key()),
        (_, CartridgeBank::ExoPlan(ch)) => format!("Mounted ExoPlan({})", ch.as_str()),
        (_, CartridgeBank::ExoPayload(ch)) => format!("Mounted ExoPayload({})", ch.as_str()),
        (_, CartridgeBank::PrefillSegment(seg)) => format!("Mounted {}", seg.wire_key()),
        (_, CartridgeBank::Base) => "Mounted Base W_0".to_string(),
    }
}

fn describe_epoch_summary(spans: &[AnnotatedContextSpan], bank: CartridgeBank) -> String {
    match bank {
        CartridgeBank::OrientTrunk => spans
            .iter()
            .find(|s| {
                matches!(
                    s.kind,
                    ContextSpanKind::RelayPenSpan {
                        phase: RelayPhase::ModeLabel,
                        ..
                    }
                )
            })
            .map_or_else(
                || "Prefilled '[MODE:' under OrientTrunk".to_string(),
                |s| {
                    format!(
                        "Prefilled '[MODE:' (H=0) -> RouterPen emitted '{}'",
                        s.raw_text.trim()
                    )
                },
            ),
        CartridgeBank::ModePlan(mode) => {
            format!("ModePlan({}) <think> planning active", mode.as_str())
        }
        CartridgeBank::PrefillSegment(seg) => {
            format!("{} ASID prefill stamp active", seg.wire_key())
        }
        CartridgeBank::RoleStance(role) => format!("{} posture active", role.wire_key()),
        CartridgeBank::ExoPlan(ch) => format!("ExoPlan({}) active", ch.as_str()),
        CartridgeBank::ExoPayload(ch) => format!("ExoPayload({}) active", ch.as_str()),
        CartridgeBank::ModePayload(mode) => {
            let (mut plan_p, mut pay_p) = (String::new(), String::new());
            for s in spans {
                if let ContextSpanKind::RelayPenSpan { phase, .. } = s.kind {
                    if phase == RelayPhase::PlanBody {
                        plan_p = s.raw_text.trim().to_string();
                    } else if phase == RelayPhase::PayloadBody {
                        pay_p = s.raw_text.lines().next().unwrap_or("").trim().to_string();
                    }
                }
            }
            if !pay_p.is_empty() {
                format!(
                    "{}: Plan {:?} -> {:?}",
                    mode.as_str(),
                    truncate_preview(&plan_p, 24),
                    truncate_preview(&pay_p, 34)
                )
            } else {
                format!("ModePayload({}) active", mode.as_str())
            }
        }
        CartridgeBank::Base => {
            if spans
                .iter()
                .any(|s| matches!(s.kind, ContextSpanKind::UserPromptEnvelope { .. }))
            {
                "User prompt prefill under Base W_0 (0 active slots)".to_string()
            } else if spans
                .iter()
                .any(|s| matches!(s.kind, ContextSpanKind::ToolResponseEnvelope { .. }))
            {
                "Turn close <|im_end|> + SQL <tool_response> prefill (0 active slots)".to_string()
            } else {
                "Turn close <|im_end|> under un-steered Base W_0".to_string()
            }
        }
    }
}

/// Coalesce fine-grained [`AnnotatedContextSpan`]s into [`CartridgeEpoch`] blocks annotated with
/// `scale`'s physical layer & slot coordinates.
#[must_use]
pub fn coalesce_cartridge_epochs_for_scale(
    spans: &[AnnotatedContextSpan],
    scale: &TuiModelScaleSpec,
) -> Vec<CartridgeEpoch> {
    let mut epochs: Vec<CartridgeEpoch> = Vec::new();
    for span in spans {
        let span_turn = match &span.kind {
            ContextSpanKind::UserPromptEnvelope { turn_index }
            | ContextSpanKind::RelayPenSpan { turn_index, .. }
            | ContextSpanKind::ToolResponseEnvelope { turn_index, .. } => *turn_index,
        };
        if epochs
            .last()
            .is_some_and(|last| last.bank == span.consumer_bank && last.turn_index == span_turn)
        {
            let last = epochs.last_mut().expect("checked non-empty");
            last.token_end = span.token_end;
            last.spans.push(span.clone());
            last.summary_action = describe_epoch_summary(&last.spans, last.bank);
        } else {
            let prev_bank = epochs.last().map(|e| e.bank);
            let epoch_number = epochs.len() + 1;
            let mount_reason = describe_mount_trigger(span, prev_bank, scale);
            let sub_spans = vec![span.clone()];
            let summary_action = describe_epoch_summary(&sub_spans, span.consumer_bank);
            epochs.push(CartridgeEpoch {
                epoch_number,
                turn_index: span_turn,
                bank: span.consumer_bank,
                previous_bank: prev_bank,
                token_start: span.token_start,
                token_end: span.token_end,
                mount_reason,
                summary_action,
                spans: sub_spans,
            });
        }
    }
    epochs
}

/// Coalesce fine-grained [`AnnotatedContextSpan`]s using canonical `0.8B-Base` coordinates.
#[must_use]
pub fn coalesce_cartridge_epochs(spans: &[AnnotatedContextSpan]) -> Vec<CartridgeEpoch> {
    coalesce_cartridge_epochs_for_scale(spans, &TuiModelScaleSpec::default_08b_base())
}

/// Summarize the installed Cartridge Rack (`M -> M + widened_slots`) for `state`'s active
/// `Qwen3.5` model scale (`0.8B`, `2B`, `4B`, `9B`, `27B`) and live usage statistics.
#[must_use]
pub fn summarize_loaded_cartridge_rack(state: &TwoPaneTuiState) -> Vec<LoadedCartridgeBankCard> {
    let scale = state.model_scale_spec();
    let (mut b_m, mut b_t, mut o_m, mut o_t, mut p_m, mut p_t) = (0, 0, 0, 0, 0, 0);
    for ep in coalesce_cartridge_epochs_for_scale(&state.context_spans, &scale) {
        let n_tok = ep.token_end.saturating_sub(ep.token_start);
        match ep.bank {
            CartridgeBank::Base | CartridgeBank::PrefillSegment(_) => {
                b_m += 1;
                b_t += n_tok;
            }
            CartridgeBank::OrientTrunk => {
                o_m += 1;
                o_t += n_tok;
            }
            CartridgeBank::ModePlan(_)
            | CartridgeBank::ModePayload(_)
            | CartridgeBank::RoleStance(_)
            | CartridgeBank::ExoPlan(_)
            | CartridgeBank::ExoPayload(_) => {
                p_m += 1;
                p_t += n_tok;
            }
        }
    }
    let last = state.last_mounted_bank;
    vec![
        LoadedCartridgeBankCard {
            bank_name: format!("BANK 0 · Base W_0 ({} Un-Steered Trunk)", scale.scale_badge),
            physical_slots: format!(
                "Slots: none ({} native SwiGLU + {} DeltaNet + {} GQA)",
                scale.base_intermediate_size, scale.deltanet_layers, scale.gqa_layers
            ),
            mechanism: "Carries user prompts, <tool_response>, and <|im_end|> with 0 drift"
                .to_string(),
            is_currently_mounted: matches!(
                last,
                Some(CartridgeBank::Base | CartridgeBank::PrefillSegment(_))
            ) || last.is_none(),
            mount_count: b_m,
            tokens_processed: b_t,
        },
        LoadedCartridgeBankCard {
            bank_name: "BANK 1 · OrientTrunk (Pointer-ISA Epistemic Mode Router)".to_string(),
            physical_slots: format!(
                "{} (Stiefel SO(d={}) coupled diodes -> BPE Mode Toks)",
                scale.format_orient_slots(),
                scale.hidden_dim
            ),
            mechanism: "Mounted at '[MODE:' -> routes PROBE/READ/ASK/WRITE/RESULT/ABSTAIN"
                .to_string(),
            is_currently_mounted: last == Some(CartridgeBank::OrientTrunk),
            mount_count: o_m,
            tokens_processed: o_t,
        },
        LoadedCartridgeBankCard {
            bank_name: "BANK 2 · ModePayload (SQL / ModePayload(Ask -> Base W_0))".to_string(),
            physical_slots: format!(
                "{} (M: {} -> {}, Pointer-ISA Payload & Anti-Echo)",
                scale.format_payload_slots(),
                scale.base_intermediate_size,
                scale.widened_intermediate_size()
            ),
            mechanism: "Mounted at '\\n' (tid=198) -> detaches at '</sql>'/'</to_user>'"
                .to_string(),
            is_currently_mounted: matches!(
                last,
                Some(
                    CartridgeBank::ModePlan(_)
                        | CartridgeBank::ModePayload(_)
                        | CartridgeBank::RoleStance(_)
                        | CartridgeBank::ExoPlan(_)
                        | CartridgeBank::ExoPayload(_)
                )
            ),
            mount_count: p_m,
            tokens_processed: p_t,
        },
    ]
}
