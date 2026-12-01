//! `CartridgeBank` epoch coalescing and Cartridge Rack summary cards for `SidebarMode::RawTokenTrace`,
//! backed by [`portia_rpc::coalesce_span_epochs`] (`0` duplicate coalescers).

use crate::state::{AnnotatedContextSpan, ContextSpanKind, TuiModelScaleSpec, TwoPaneTuiState};
use portia_core::CartridgeBank;
use portia_rpc::{coalesce_span_epochs, EpochCoalesceableSpan, EpochSpanOrigin};
use serde::{Deserialize, Serialize};

/// A contiguous epoch of tokens in the KV/DeltaNet/SWA context window consumed under a single
/// mounted [`CartridgeBank`].
pub type CartridgeEpoch = portia_rpc::CoalescedCartridgeEpoch<AnnotatedContextSpan>;

impl EpochCoalesceableSpan for AnnotatedContextSpan {
    fn origin(&self) -> EpochSpanOrigin<'_> {
        match &self.kind {
            ContextSpanKind::EnvironmentSocket { turn_index } => {
                EpochSpanOrigin::EnvironmentSocket {
                    turn_index: *turn_index,
                }
            }
            ContextSpanKind::UserPromptEnvelope { turn_index } => {
                EpochSpanOrigin::UserPromptEnvelope {
                    turn_index: *turn_index,
                }
            }
            ContextSpanKind::RelayPenSpan {
                turn_index, phase, ..
            } => EpochSpanOrigin::RelayPenSpan {
                turn_index: *turn_index,
                phase: *phase,
            },
            ContextSpanKind::ToolResponseEnvelope {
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
        self.consumer_bank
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

/// Coalesce fine-grained [`AnnotatedContextSpan`]s into [`CartridgeEpoch`] blocks annotated with
/// `scale`'s physical layer/site & slot coordinates.
#[must_use]
pub fn coalesce_cartridge_epochs_for_scale(
    spans: &[AnnotatedContextSpan],
    scale: &TuiModelScaleSpec,
) -> Vec<CartridgeEpoch> {
    coalesce_span_epochs(spans.iter().cloned(), scale)
}

/// Coalesce fine-grained [`AnnotatedContextSpan`]s using canonical `0.8B-Base` coordinates.
#[must_use]
pub fn coalesce_cartridge_epochs(spans: &[AnnotatedContextSpan]) -> Vec<CartridgeEpoch> {
    coalesce_cartridge_epochs_for_scale(spans, &TuiModelScaleSpec::default_08b_base())
}

/// Summarize the installed Cartridge Rack (`M -> M + widened_slots`) for `state`'s active
/// `Qwen3.5` or `Inkling2Loop` model profile and live usage statistics.
#[must_use]
pub fn summarize_loaded_cartridge_rack(state: &TwoPaneTuiState) -> Vec<LoadedCartridgeBankCard> {
    let scale = state.model_scale_spec();
    let (mut b_m, mut b_t, mut o_m, mut o_t, mut p_m, mut p_t) = (0, 0, 0, 0, 0, 0);
    let (mut thinking_mounts, mut thinking_tokens) = (0, 0);
    for ep in coalesce_span_epochs(&state.context_spans, scale) {
        let n_tok = ep.token_end.saturating_sub(ep.token_start);
        match ep.bank {
            CartridgeBank::Base | CartridgeBank::PrefillSegment(_) => {
                b_m += 1;
                b_t += n_tok;
            }
            CartridgeBank::ThinkingStance => {
                thinking_mounts += 1;
                thinking_tokens += n_tok;
            }
            CartridgeBank::OrientTrunk => {
                o_m += 1;
                o_t += n_tok;
            }
            CartridgeBank::ModePlan(_)
            | CartridgeBank::ModePayload(_)
            | CartridgeBank::ExoRole(_)
            | CartridgeBank::ExoPlan(_)
            | CartridgeBank::ExoPayload(_) => {
                p_m += 1;
                p_t += n_tok;
            }
        }
    }
    let last = state.last_mounted_bank;
    let mut cards = vec![
        LoadedCartridgeBankCard {
            bank_name: format!("BANK 0 · Base W_0 ({} Un-Steered Trunk)", scale.scale_badge),
            physical_slots: format!("Slots: none ({})", scale.format_base_trunk_descriptor(true)),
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
            physical_slots: if scale.hidden_dim == 0 {
                scale.format_orient_slots()
            } else {
                format!(
                    "{} (Stiefel SO(d={}) coupled diodes -> BPE Mode Toks)",
                    scale.format_orient_slots(),
                    scale.hidden_dim
                )
            },
            mechanism: "Mounted at '[MODE:' -> routes PROBE/READ/ASK/WRITE/RESULT/ABSTAIN"
                .to_string(),
            is_currently_mounted: last == Some(CartridgeBank::OrientTrunk),
            mount_count: o_m,
            tokens_processed: o_t,
        },
        LoadedCartridgeBankCard {
            bank_name: "BANK 2 · ModePayload (SQL / ModePayload(Ask -> Base W_0))".to_string(),
            physical_slots: if scale.base_intermediate_size == 0 {
                scale.format_payload_slots()
            } else {
                format!(
                    "{} (M: {} -> {}, Pointer-ISA Payload & Anti-Echo)",
                    scale.format_payload_slots(),
                    scale.base_intermediate_size,
                    scale.widened_intermediate_size()
                )
            },
            mechanism: if scale.architecture_profile
                == portia_rpc::ArchitectureProfileKind::Qwen35Hybrid
            {
                "Mounted at the newline token (tid=198), then detached at the payload delimiter"
                    .to_string()
            } else {
                "Mounted for the generated payload".to_string()
            },
            is_currently_mounted: matches!(
                last,
                Some(
                    CartridgeBank::ModePlan(_)
                        | CartridgeBank::ModePayload(_)
                        | CartridgeBank::ExoRole(_)
                        | CartridgeBank::ExoPlan(_)
                        | CartridgeBank::ExoPayload(_)
                )
            ),
            mount_count: p_m,
            tokens_processed: p_t,
        },
    ];
    if thinking_mounts > 0 || last == Some(CartridgeBank::ThinkingStance) {
        cards.push(LoadedCartridgeBankCard {
            bank_name: "ThinkingStance".into(),
            physical_slots: "Phase-switched MLP bank".into(),
            mechanism: "Assistant opening and free thinking through </think>".into(),
            is_currently_mounted: last == Some(CartridgeBank::ThinkingStance),
            mount_count: thinking_mounts,
            tokens_processed: thinking_tokens,
        });
    }
    cards
}
