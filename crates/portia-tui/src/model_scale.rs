//! Multi-scale `Qwen3.5` architecture & compiled `WireCartridgeManifestJson` slot geometry
//! resolution (`0.8B`, `2B`, `4B`, `9B`, `27B`) for the SQL-OODA TUI.

use super::model_scale_parse::{
    candidate_cartridge_paths, canonical_architecture_tuple, compact_badge_from_family,
    CartridgeTopologyProbe,
};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_compiler::wire::TOTAL_RESERVED_SLOTS;
use portia_core::{CartridgeBank, Mode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Resolved physical transformer & widened SwiGLU rack geometry displayed in TUI chrome and
/// `SidebarMode::RawTokenTrace`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuiModelScaleSpec {
    pub canonical_family: String,
    pub scale_badge: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub deltanet_layers: usize,
    pub gqa_layers: usize,
    pub router_layer: usize,
    pub orient_slot_range: (usize, usize),
    pub payload_layer_ranges: Vec<(usize, usize, usize)>,
    pub inspected_from_cartridge: bool,
}

impl TuiModelScaleSpec {
    /// Canonical `Qwen/Qwen3.5-0.8B-Base` scale specification (`24L`, `d=1024`, `M=3584`, `L22`).
    #[must_use]
    pub fn default_08b_base() -> Self {
        Self::from_model_name("Qwen/Qwen3.5-0.8B-Base")
    }

    /// Derive canonical scale geometry purely from a model identifier (`0.8b-base`, `2b-base`,
    /// `4b-base`, `9b-base`, `27b`, or HuggingFace repo / snapshot path).
    #[must_use]
    pub fn from_model_name(raw_model: &str) -> Self {
        let trimmed = raw_model.trim();
        let effective = if trimmed.is_empty() {
            "Qwen/Qwen3.5-0.8B-Base"
        } else {
            trimmed
        };
        let normalized = normalize_model_identifier(effective);
        let scale_badge = compact_badge_from_family(&normalized);
        let (num_layers, hidden_dim, base_inter, dn_layers, gqa_layers, router_layer) =
            canonical_architecture_tuple(&normalized);
        let orient_slot_range = (base_inter, base_inter + 30);
        let payload_layer_ranges = vec![(router_layer, base_inter + 32, base_inter + 70)];

        Self {
            canonical_family: normalized,
            scale_badge,
            num_layers,
            hidden_dim,
            base_intermediate_size: base_inter,
            widened_slots: TOTAL_RESERVED_SLOTS,
            deltanet_layers: dn_layers,
            gqa_layers,
            router_layer,
            orient_slot_range,
            payload_layer_ranges,
            inspected_from_cartridge: false,
        }
    }

    /// Resolve scale geometry from `(model_name, cartridge_label)`, overlaying exact physical
    /// `base_intermediate_size`, `widened_slots`, `OrientTrunk`, and `ModePayload` layer/slot
    /// ranges when a matching `WireCartridgeManifestJson` is available on disk.
    #[must_use]
    pub fn resolve(model_name: &str, cartridge_label: &str) -> Self {
        let mut spec = Self::from_model_name(model_name);
        let trimmed_cart = cartridge_label.trim();
        if trimmed_cart.eq_ignore_ascii_case("none") || trimmed_cart.starts_with("none ") {
            spec.widened_slots = 0;
            return spec;
        }

        for cand in candidate_cartridge_paths(trimmed_cart) {
            let Ok(bytes) = std::fs::read(&cand) else {
                continue;
            };
            let Ok(probe) = serde_json::from_slice::<CartridgeTopologyProbe>(&bytes) else {
                continue;
            };
            if let Some(cart_fam) = probe.model_family() {
                let norm_cart_fam = normalize_model_identifier(cart_fam);
                if !model_name.trim().is_empty() && norm_cart_fam != spec.canonical_family {
                    continue;
                }
                if model_name.trim().is_empty() {
                    spec = Self::from_model_name(&norm_cart_fam);
                }
            }
            spec.apply_topology_probe(&probe);
            break;
        }
        spec
    }

    fn apply_topology_probe(&mut self, probe: &CartridgeTopologyProbe) {
        if let Some(base_m) = probe.base_intermediate_size.filter(|&m| m > 0) {
            self.base_intermediate_size = base_m;
        }
        if let Some(widened) = probe.widened_slots {
            self.widened_slots = widened;
        }

        if let Some(orient_layers) = probe.banks.get("OrientTrunk") {
            let mut best: Option<(usize, usize, usize)> = None;
            for (l_str, entries) in orient_layers {
                let Ok(layer_idx) = l_str.parse::<usize>() else {
                    continue;
                };
                let min_lo = entries.iter().map(|e| e.slot_lo).min();
                let max_hi = entries.iter().map(|e| e.slot_hi).max();
                if let (Some(lo), Some(hi)) = (min_lo, max_hi) {
                    if best.is_none_or(|(prev_l, _, _)| layer_idx >= prev_l) {
                        best = Some((layer_idx, lo, hi));
                    }
                }
            }
            if let Some((layer_idx, lo, hi)) = best {
                self.router_layer = layer_idx;
                self.orient_slot_range = (lo, hi);
            }
        }

        let mut payload_by_layer: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (bank_key, layer_map) in &probe.banks {
            if !bank_key.starts_with("ModePayload:") && !bank_key.starts_with("ModePlan:") {
                continue;
            }
            for (l_str, entries) in layer_map {
                let Ok(layer_idx) = l_str.parse::<usize>() else {
                    continue;
                };
                for entry in entries {
                    payload_by_layer
                        .entry(layer_idx)
                        .and_modify(|(lo, hi)| {
                            *lo = (*lo).min(entry.slot_lo);
                            *hi = (*hi).max(entry.slot_hi);
                        })
                        .or_insert((entry.slot_lo, entry.slot_hi));
                }
            }
        }
        if !payload_by_layer.is_empty() {
            self.payload_layer_ranges = payload_by_layer
                .into_iter()
                .map(|(l, (lo, hi))| (l, lo, hi))
                .collect();
        } else if self.orient_slot_range.0 >= self.base_intermediate_size {
            self.payload_layer_ranges = vec![(
                self.router_layer,
                self.base_intermediate_size + 32,
                self.base_intermediate_size + 70,
            )];
        }
        self.inspected_from_cartridge = true;
    }

    #[inline]
    #[must_use]
    pub const fn widened_intermediate_size(&self) -> usize {
        self.base_intermediate_size + self.widened_slots
    }

    #[must_use]
    pub fn format_orient_slots(&self) -> String {
        if self.widened_slots == 0 {
            return format!("L{}[unpatched W_0]", self.router_layer);
        }
        format!(
            "L{}[{}..{})",
            self.router_layer, self.orient_slot_range.0, self.orient_slot_range.1
        )
    }

    #[must_use]
    pub fn format_payload_slots(&self) -> String {
        if self.widened_slots == 0 {
            return format!("L{}[unpatched W_0]", self.router_layer);
        }
        if self.payload_layer_ranges.is_empty() {
            return format!(
                "L{}[{}..{})",
                self.router_layer,
                self.base_intermediate_size + 32,
                self.base_intermediate_size + 70
            );
        }
        self.payload_layer_ranges
            .iter()
            .map(|(layer, lo, hi)| format!("L{layer}[{lo}..{hi})"))
            .collect::<Vec<_>>()
            .join(" · ")
    }

    #[must_use]
    pub fn format_architecture_summary(&self) -> String {
        if self.widened_slots == 0 {
            format!(
                "{}L d={} M={} (unpatched · {} DeltaNet + {} GQA)",
                self.num_layers,
                self.hidden_dim,
                self.base_intermediate_size,
                self.deltanet_layers,
                self.gqa_layers
            )
        } else {
            format!(
                "{}L d={} M={}->{} ({} DeltaNet + {} GQA)",
                self.num_layers,
                self.hidden_dim,
                self.base_intermediate_size,
                self.widened_intermediate_size(),
                self.deltanet_layers,
                self.gqa_layers
            )
        }
    }
}

/// Format a [`CartridgeBank`] label with scale-accurate physical slot coordinates.
#[must_use]
pub fn format_cartridge_bank_badge_for_scale(
    bank: CartridgeBank,
    scale: &TuiModelScaleSpec,
) -> String {
    match bank {
        CartridgeBank::Base => format!(
            "Base [Un-Steered W_0 · {} SwiGLU + {} DeltaNet + {} GQA · 0 Active Slots]",
            scale.base_intermediate_size, scale.deltanet_layers, scale.gqa_layers
        ),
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
