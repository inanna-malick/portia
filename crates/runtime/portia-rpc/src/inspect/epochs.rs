//! Shared `CartridgeBank` epoch coalescer (`CoalescedCartridgeEpoch<S>`) unifying `portia-rpc`
//! (`session.inspect` over `&RecordedContextSpan`) and `portia-tui` (`RawTokenTrace` over
//! `AnnotatedContextSpan`) with zero duplicate state machines.

use super::scale_profile::{ArchitectureProfileKind, ModelScaleSpec};
use super::span_ledger::{RecordedContextSpan, SessionSpanKind};
use portia_core::bpe::TOKEN_NEWLINE;
use portia_core::relay::RelayPhase;
use portia_core::CartridgeBank;
use serde::{Deserialize, Serialize};

/// Borrowed view of a context-window span's semantic origin for epoch trigger & summary formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochSpanOrigin<'a> {
    EnvironmentSocket {
        turn_index: usize,
    },
    UserPromptEnvelope {
        turn_index: usize,
    },
    RelayPenSpan {
        turn_index: usize,
        phase: RelayPhase,
    },
    ToolResponseEnvelope {
        turn_index: usize,
        event_id: &'a str,
    },
}

impl EpochSpanOrigin<'_> {
    #[inline]
    #[must_use]
    pub const fn turn_index(self) -> usize {
        match self {
            Self::EnvironmentSocket { turn_index }
            | Self::UserPromptEnvelope { turn_index }
            | Self::RelayPenSpan { turn_index, .. }
            | Self::ToolResponseEnvelope { turn_index, .. } => turn_index,
        }
    }
}

/// Trait implemented by span records (`RecordedContextSpan`, `AnnotatedContextSpan`, and `&T`)
/// that can be coalesced into contiguous `(turn_index, CartridgeBank)` epochs.
pub trait EpochCoalesceableSpan {
    fn origin(&self) -> EpochSpanOrigin<'_>;
    fn active_bank(&self) -> CartridgeBank;
    fn token_start(&self) -> usize;
    fn token_end(&self) -> usize;
    fn raw_text(&self) -> &str;
}

impl<T: EpochCoalesceableSpan + ?Sized> EpochCoalesceableSpan for &T {
    #[inline]
    fn origin(&self) -> EpochSpanOrigin<'_> {
        (**self).origin()
    }

    #[inline]
    fn active_bank(&self) -> CartridgeBank {
        (**self).active_bank()
    }

    #[inline]
    fn token_start(&self) -> usize {
        (**self).token_start()
    }

    #[inline]
    fn token_end(&self) -> usize {
        (**self).token_end()
    }

    #[inline]
    fn raw_text(&self) -> &str {
        (**self).raw_text()
    }
}

impl EpochCoalesceableSpan for RecordedContextSpan {
    fn origin(&self) -> EpochSpanOrigin<'_> {
        match &self.kind {
            SessionSpanKind::EnvironmentSocket { turn_index } => {
                EpochSpanOrigin::EnvironmentSocket {
                    turn_index: *turn_index,
                }
            }
            SessionSpanKind::UserPromptEnvelope { turn_index } => {
                EpochSpanOrigin::UserPromptEnvelope {
                    turn_index: *turn_index,
                }
            }
            SessionSpanKind::RelayPenSpan {
                turn_index, phase, ..
            } => EpochSpanOrigin::RelayPenSpan {
                turn_index: *turn_index,
                phase: *phase,
            },
            SessionSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id,
                ..
            } => EpochSpanOrigin::ToolResponseEnvelope {
                turn_index: *turn_index,
                event_id: event_id.as_str(),
            },
        }
    }

    #[inline]
    fn active_bank(&self) -> CartridgeBank {
        self.mounted_bank
    }

    #[inline]
    fn token_start(&self) -> usize {
        self.token_start
    }

    #[inline]
    fn token_end(&self) -> usize {
        self.token_end
    }

    #[inline]
    fn raw_text(&self) -> &str {
        self.raw_text.as_str()
    }
}

/// A contiguous epoch of context-window tokens consumed under a single mounted [`CartridgeBank`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedCartridgeEpoch<S> {
    pub epoch_number: usize,
    pub turn_index: usize,
    pub bank: CartridgeBank,
    pub previous_bank: Option<CartridgeBank>,
    pub token_start: usize,
    pub token_end: usize,
    pub mount_reason: String,
    pub summary_action: String,
    pub spans: Vec<S>,
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

/// Format the boundary transition reason when a new `(turn_index, CartridgeBank)` epoch opens.
#[must_use]
pub fn describe_epoch_mount_trigger<S: EpochCoalesceableSpan>(
    first_span: &S,
    prev_bank: Option<CartridgeBank>,
    scale: &ModelScaleSpec,
) -> String {
    let ctx_bus = match scale.architecture_profile {
        ArchitectureProfileKind::Qwen35Hybrid => "KV/DeltaNet",
        ArchitectureProfileKind::Inkling2Loop => "KV/SWA",
        ArchitectureProfileKind::Qwen3Dense => "KV",
        ArchitectureProfileKind::Unknown => "context",
    };
    match (first_span.origin(), first_span.active_bank()) {
        (EpochSpanOrigin::EnvironmentSocket { turn_index }, _) => {
            format!("Turn {turn_index} SQL environment descriptor")
        }
        (EpochSpanOrigin::UserPromptEnvelope { turn_index }, CartridgeBank::Base) => {
            format!("Turn {turn_index} open: Prefilled user prompt under Base W_0")
        }
        (
            EpochSpanOrigin::UserPromptEnvelope { turn_index },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} open: Prefilled user prompt segment under {}",
            seg.wire_key()
        ),
        (
            EpochSpanOrigin::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnOpenPrefill,
            },
            CartridgeBank::OrientTrunk,
        ) => format!(
            "Turn {turn_index} @ '[MODE:': Mounted OrientTrunk {} router slots",
            scale.format_orient_slots()
        ),
        (
            EpochSpanOrigin::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill | RelayPhase::PlanBody,
            },
            CartridgeBank::ModePlan(mode),
        ) => format!(
            "Turn {turn_index} @ '\\nPlan:' (after '{}]'): Switched {:?} -> ModePlan({})",
            mode.as_str(),
            prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
            mode.as_str()
        ),
        (
            EpochSpanOrigin::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill,
            },
            CartridgeBank::ModePayload(mode),
        ) => {
            let mode_label = mode.as_str();
            let boundary = if scale.architecture_profile == ArchitectureProfileKind::Qwen35Hybrid {
                format!("tid={TOKEN_NEWLINE} after '{mode_label}]'")
            } else {
                format!("after '{mode_label}]'")
            };
            format!(
                "Turn {turn_index} @ '\\n' ({boundary}): Switched {:?} -> ModePayload({}) ({})",
                prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
                mode_label,
                scale.format_payload_slots()
            )
        }
        (
            EpochSpanOrigin::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostPlanPrefill,
            },
            CartridgeBank::ModePayload(mode),
        ) => format!(
            "Turn {turn_index} @ '</think>': Switched {:?} -> ModePayload({}) ({})",
            prev_bank.unwrap_or(CartridgeBank::Base),
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (
            EpochSpanOrigin::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnComplete,
            },
            CartridgeBank::Base,
        ) => format!(
            "Turn {turn_index} @ closing route tag: Detached {:?} -> Base W_0 for <|im_end|>",
            prev_bank.unwrap_or(CartridgeBank::Base)
        ),
        (EpochSpanOrigin::ToolResponseEnvelope { turn_index, event_id }, CartridgeBank::Base) => {
            format!(
                "Turn {turn_index} obs {event_id}: Consumed <tool_response> into {ctx_bus} under Base W_0"
            )
        }
        (
            EpochSpanOrigin::ToolResponseEnvelope { turn_index, event_id },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} obs {event_id}: Consumed <tool_response> into {ctx_bus} under {}",
            seg.wire_key()
        ),
        (_, CartridgeBank::ThinkingStance) => "Mounted ThinkingStance for post-training reasoning".into(),
        (_, CartridgeBank::OrientTrunk) => {
            format!("Mounted OrientTrunk ({})", scale.format_orient_slots())
        }
        (_, CartridgeBank::ModePlan(mode)) => format!("Mounted ModePlan({})", mode.as_str()),
        (_, CartridgeBank::ModePayload(mode)) => format!(
            "Mounted ModePayload({}) ({})",
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (_, CartridgeBank::ExoRole(role)) => format!("Mounted {}", role.wire_key()),
        (_, CartridgeBank::ExoPlan(ch)) => format!("Mounted ExoPlan({})", ch.as_str()),
        (_, CartridgeBank::ExoPayload(ch)) => format!(
            "Mounted ExoPayload({}) ({})",
            ch.as_str(),
            scale.format_payload_slots()
        ),
        (_, CartridgeBank::PrefillSegment(seg)) => format!("Mounted {}", seg.wire_key()),
        (_, CartridgeBank::Base) => "Mounted Base W_0".to_string(),
    }
}

/// Format a concise summary action string for a coalesced `CartridgeBank` epoch.
#[must_use]
pub fn describe_coalesced_epoch_summary<S: EpochCoalesceableSpan>(
    spans: &[S],
    bank: CartridgeBank,
) -> String {
    match bank {
        CartridgeBank::ThinkingStance => "Post thinking span".into(),
        CartridgeBank::OrientTrunk => spans
            .iter()
            .find(|s| {
                matches!(
                    s.origin(),
                    EpochSpanOrigin::RelayPenSpan {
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
                        s.raw_text().trim()
                    )
                },
            ),
        CartridgeBank::ModePlan(mode) => {
            format!("ModePlan({}) <think> planning active", mode.as_str())
        }
        CartridgeBank::PrefillSegment(seg) => {
            format!("{} ASID prefill stamp active", seg.wire_key())
        }
        CartridgeBank::ExoRole(role) => format!("{} posture active", role.wire_key()),
        CartridgeBank::ExoPlan(ch) => format!("ExoPlan({}) active", ch.as_str()),
        CartridgeBank::ExoPayload(ch) => format!("ExoPayload({}) active", ch.as_str()),
        CartridgeBank::ModePayload(mode) => {
            let (mut plan_p, mut pay_p) = (String::new(), String::new());
            for s in spans {
                if let EpochSpanOrigin::RelayPenSpan { phase, .. } = s.origin() {
                    if phase == RelayPhase::PlanBody {
                        plan_p = s.raw_text().trim().to_string();
                    } else if phase == RelayPhase::PayloadBody {
                        pay_p = s.raw_text().lines().next().unwrap_or("").trim().to_string();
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
                .any(|s| matches!(s.origin(), EpochSpanOrigin::UserPromptEnvelope { .. }))
            {
                "User prompt prefill under Base W_0 (0 active slots)".to_string()
            } else if spans
                .iter()
                .any(|s| matches!(s.origin(), EpochSpanOrigin::EnvironmentSocket { .. }))
            {
                "SQL environment prefill under Base W_0".to_string()
            } else if spans
                .iter()
                .any(|s| matches!(s.origin(), EpochSpanOrigin::ToolResponseEnvelope { .. }))
            {
                "Turn close <|im_end|> + SQL <tool_response> prefill (0 active slots)".to_string()
            } else {
                "Turn close <|im_end|> under un-steered Base W_0".to_string()
            }
        }
    }
}

/// Coalesce an iterator of [`EpochCoalesceableSpan`] items into contiguous `(turn_index, bank)`
/// [`CoalescedCartridgeEpoch`] blocks annotated with `scale`'s physical slot coordinates.
#[must_use]
pub fn coalesce_span_epochs<I, S>(spans: I, scale: &ModelScaleSpec) -> Vec<CoalescedCartridgeEpoch<S>>
where
    I: IntoIterator<Item = S>,
    S: EpochCoalesceableSpan,
{
    let mut epochs: Vec<CoalescedCartridgeEpoch<S>> = Vec::new();
    for span in spans {
        let span_turn = span.origin().turn_index();
        let span_bank = span.active_bank();
        if epochs
            .last()
            .is_some_and(|last| last.bank == span_bank && last.turn_index == span_turn)
        {
            let last = epochs.last_mut().expect("checked non-empty");
            last.token_end = span.token_end();
            last.spans.push(span);
            last.summary_action = describe_coalesced_epoch_summary(&last.spans, last.bank);
        } else {
            let prev_bank = epochs.last().map(|e| e.bank);
            let epoch_number = epochs.len() + 1;
            let mount_reason = describe_epoch_mount_trigger(&span, prev_bank, scale);
            let tok_start = span.token_start();
            let tok_end = span.token_end();
            let sub_spans = vec![span];
            let summary_action = describe_coalesced_epoch_summary(&sub_spans, span_bank);
            epochs.push(CoalescedCartridgeEpoch {
                epoch_number,
                turn_index: span_turn,
                bank: span_bank,
                previous_bank: prev_bank,
                token_start: tok_start,
                token_end: tok_end,
                mount_reason,
                summary_action,
                spans: sub_spans,
            });
        }
    }
    epochs
}
