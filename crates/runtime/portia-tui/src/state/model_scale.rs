//! Multi-scale `Qwen3.5` architecture & `CartridgeBank` badge formatting for the SQL-OODA TUI,
//! backed directly by [`portia_rpc::ModelScaleSpec`] (`0` shadow twins).

use portia_core::{CartridgeBank, Mode};
pub use portia_rpc::ModelScaleSpec as TuiModelScaleSpec;

/// Format a [`CartridgeBank`] label with scale-accurate physical slot coordinates.
#[must_use]
pub fn format_cartridge_bank_badge_for_scale(
    bank: CartridgeBank,
    scale: &TuiModelScaleSpec,
) -> String {
    match bank {
        CartridgeBank::Base => format!(
            "Base [Un-Steered W_0 · {} · 0 Active Slots]",
            scale.format_base_trunk_descriptor(false)
        ),
        CartridgeBank::ThinkingStance => "ThinkingStance [Post thinking]".into(),
        CartridgeBank::OrientTrunk if scale.hidden_dim == 0 => {
            format!("OrientTrunk [{}]", scale.format_orient_slots())
        }
        CartridgeBank::OrientTrunk => format!(
            "OrientTrunk [{} · Pointer-ISA Stiefel SO(d={}) Router]",
            scale.format_orient_slots(),
            scale.hidden_dim
        ),
        CartridgeBank::ModePlan(mode) => format!(
            "ModePlan({}) [{} · Pointer-ISA <think> Planning Cartridge]",
            mode.as_str(),
            scale.format_payload_slots()
        ),
        CartridgeBank::PrefillSegment(seg) => format!(
            "{} [ASID Epistemic Stamp · HarnessPen H=0]",
            seg.wire_key()
        ),
        CartridgeBank::ExoRole(role) => {
            format!("{} [Inkling2Loop Actor Role Stance]", role.wire_key())
        }
        CartridgeBank::ExoPlan(ch) => format!("ExoPlan({}) [Inkling2Loop Plan Bank]", ch.as_str()),
        CartridgeBank::ExoPayload(ch) => format!(
            "ExoPayload({}) [{} · Inkling2Loop L23 MXFP8 Payload]",
            ch.as_str(),
            scale.format_payload_slots()
        ),
        CartridgeBank::ModePayload(mode) => match mode {
            Mode::Probe | Mode::Read | Mode::Write => format!(
                "ModePayload({}) [{} · Pointer-ISA SQL Payload]",
                mode.as_str(),
                scale.format_payload_slots()
            ),
            Mode::Ask => format!(
                "ModePayload(Ask · Structured-GUI [{}]) | ModePayload(Ask · Chitchat -> Base W_0)",
                scale.format_payload_slots()
            ),
            Mode::Result | Mode::Abstain => format!(
                "ModePayload({}) [{} -> Base W_0 Detach]",
                mode.as_str(),
                scale.format_payload_slots()
            ),
        },
    }
}

/// Format a [`CartridgeBank`] label using canonical `0.8B-Base` coordinates.
#[must_use]
pub fn format_cartridge_bank_badge(bank: CartridgeBank) -> String {
    format_cartridge_bank_badge_for_scale(bank, &TuiModelScaleSpec::default_08b_base())
}

#[cfg(test)]
#[path = "model_scale_tests.rs"]
mod tests;
