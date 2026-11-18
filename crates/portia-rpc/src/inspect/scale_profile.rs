//! Canonical `Qwen3.5` scale-band geometry & unified [`ModelScaleSpec`] slot coordinate resolver
//! shared across `portia-rpc` (`session.inspect`) and `portia-tui` (`TuiModelScaleSpec`, `0` shadow twins).

pub use super::cartridge_probe::{
    discover_candidate_cartridge_paths, CartridgeTopologyProbe, SlotSpanProbe,
};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_compiler::wire::TOTAL_RESERVED_SLOTS;
use portia_core::EpistemicRuleTag;
use serde::{Deserialize, Serialize};
use std::path::Path;

const DEFAULT_ORIENT_SLOTS: usize = 2 * EpistemicRuleTag::ALL.len();

/// Canonical `Qwen` scale band (`0.8B` .. `32B`) with physical transformer architecture dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenScaleBand {
    B0_8,
    B1_9,
    B2,
    B4,
    B9,
    B14,
    B27,
    B32,
}

impl QwenScaleBand {
    /// `(num_layers, hidden_dim, base_intermediate_size, deltanet_layers, gqa_layers, router_layer)`.
    #[must_use]
    pub const fn architecture_tuple(self) -> (usize, usize, usize, usize, usize, usize) {
        match self {
            Self::B32 => (64, 5120, 25600, 48, 16, 62),
            Self::B27 => (64, 5120, 17408, 48, 16, 62),
            Self::B14 => (40, 5120, 17408, 30, 10, 38),
            Self::B9 => (32, 4096, 12288, 24, 8, 30),
            Self::B4 => (32, 2560, 9216, 24, 8, 30),
            Self::B2 | Self::B1_9 => (24, 2048, 6144, 18, 6, 22),
            Self::B0_8 => (24, 1024, 3584, 18, 6, 22),
        }
    }

    #[must_use]
    pub const fn base_inter_and_router(self) -> (usize, usize) {
        let (_, _, base_inter, _, _, router_layer) = self.architecture_tuple();
        (base_inter, router_layer)
    }
}

fn parse_scale_band_from_token(tok: &str) -> Option<QwenScaleBand> {
    let num_str = tok.strip_suffix('b').or_else(|| tok.strip_suffix('B'))?;
    if num_str.is_empty() || num_str.len() > 5 {
        return None;
    }
    if !num_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    match num_str {
        "32" | "32.0" => Some(QwenScaleBand::B32),
        "27" | "27.0" => Some(QwenScaleBand::B27),
        "14" | "14.0" => Some(QwenScaleBand::B14),
        "9" | "9.0" => Some(QwenScaleBand::B9),
        "4" | "4.0" => Some(QwenScaleBand::B4),
        "2" | "2.0" => Some(QwenScaleBand::B2),
        "1.9" => Some(QwenScaleBand::B1_9),
        "0.8" => Some(QwenScaleBand::B0_8),
        other => {
            let billions: f64 = other.parse().ok()?;
            if !billions.is_finite() || billions <= 0.0 {
                return None;
            }
            if billions >= 30.0 {
                Some(QwenScaleBand::B32)
            } else if billions >= 20.0 {
                Some(QwenScaleBand::B27)
            } else if billions >= 12.0 {
                Some(QwenScaleBand::B14)
            } else if billions >= 7.0 {
                Some(QwenScaleBand::B9)
            } else if billions >= 3.0 {
                Some(QwenScaleBand::B4)
            } else if billions >= 1.5 {
                Some(QwenScaleBand::B2)
            } else {
                Some(QwenScaleBand::B0_8)
            }
        }
    }
}

/// Resolve [`QwenScaleBand`] from a normalized HuggingFace repo ID or local snapshot path.
#[must_use]
pub fn resolve_qwen_scale_band(normalized: &str) -> QwenScaleBand {
    let trimmed = normalized.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "qwen/qwen3.5-27b" | "qwen/qwen3.5-27b-base" => return QwenScaleBand::B27,
        "qwen/qwen3.5-9b" | "qwen/qwen3.5-9b-base" => return QwenScaleBand::B9,
        "qwen/qwen3.5-4b" | "qwen/qwen3.5-4b-base" => return QwenScaleBand::B4,
        "qwen/qwen3.5-2b" | "qwen/qwen3.5-2b-base" => return QwenScaleBand::B2,
        "qwen/qwen3.5-0.8b" | "qwen/qwen3.5-0.8b-base" => return QwenScaleBand::B0_8,
        _ => {}
    }
    let scan_target = trimmed
        .split_once("/snapshots/")
        .or_else(|| trimmed.split_once("\\snapshots\\"))
        .map_or(trimmed, |(before, _)| before);
    for tok in scan_target.split(['/', '\\', '-', '_', ' ', ':']).rev() {
        if let Some(band) = parse_scale_band_from_token(tok) {
            return band;
        }
    }
    QwenScaleBand::B0_8
}

/// Compact header badge (`"0.8B-Base"`, `"9B-Base"`, etc.) derived from a normalized model family.
#[must_use]
pub fn compact_badge_from_family(normalized: &str) -> String {
    let clean = crate::terminal_format::sanitize_terminal_single_line(normalized);
    if let Some(rest) = clean.strip_prefix("Qwen/Qwen3.5-") {
        if !rest.trim().is_empty() {
            return rest.to_string();
        }
    }
    let base = Path::new(&clean)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&clean);
    base.strip_prefix("Qwen3.5-")
        .unwrap_or(base)
        .chars()
        .take(20)
        .collect()
}

/// Resolved physical transformer & widened SwiGLU rack geometry shared by `session.inspect` and TUI chrome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelScaleSpec {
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

impl ModelScaleSpec {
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
            resolve_qwen_scale_band(&normalized).architecture_tuple();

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
            orient_slot_range: (base_inter, base_inter + DEFAULT_ORIENT_SLOTS),
            payload_layer_ranges: vec![(
                router_layer,
                base_inter + DEFAULT_ORIENT_SLOTS,
                base_inter + TOTAL_RESERVED_SLOTS,
            )],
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

        for cand in discover_candidate_cartridge_paths(trimmed_cart) {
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
        if let Some((layer_idx, range)) = probe.orient_layer_and_range() {
            self.router_layer = layer_idx;
            self.orient_slot_range = range;
        }
        let payload_ranges = probe.payload_layer_ranges();
        if !payload_ranges.is_empty() {
            self.payload_layer_ranges = payload_ranges;
        } else if self.orient_slot_range.0 >= self.base_intermediate_size {
            let payload_lo = self
                .orient_slot_range
                .1
                .max(self.base_intermediate_size + DEFAULT_ORIENT_SLOTS);
            let payload_hi = self.widened_intermediate_size().max(payload_lo);
            self.payload_layer_ranges = vec![(self.router_layer, payload_lo, payload_hi)];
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
            format!("L{}[unpatched W_0]", self.router_layer)
        } else {
            format!(
                "L{}[{}..{})",
                self.router_layer, self.orient_slot_range.0, self.orient_slot_range.1
            )
        }
    }

    #[must_use]
    pub fn format_payload_slots(&self) -> String {
        if self.widened_slots == 0 {
            return format!("L{}[unpatched W_0]", self.router_layer);
        }
        if self.payload_layer_ranges.is_empty() {
            let payload_lo = self.base_intermediate_size + DEFAULT_ORIENT_SLOTS;
            let payload_hi = self.widened_intermediate_size().max(payload_lo);
            return format!("L{}[{}..{})", self.router_layer, payload_lo, payload_hi);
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
