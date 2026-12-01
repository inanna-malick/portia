//! Canonical `Qwen3.5` & `Inkling2Loop` architecture-profile geometry and unified [`ModelScaleSpec`]
//! slot/site coordinate resolver shared across `portia-rpc` (`session.inspect`) and `portia-tui`
//! (`TuiModelScaleSpec`, `0` shadow twins).

use portia_sql_types::EpistemicRuleTag;
pub use super::cartridge_probe::{
    discover_candidate_cartridge_paths, CartridgeTopologyProbe, SlotSpanProbe,
};
use portia_arch::model_identity::{
    normalize_model_identifier, resolve_model_family, INKLING_2_MINI_MODEL_ID,
};
use portia_core::TOTAL_RESERVED_SLOTS;
use portia_core::{
    LayerIndex, LoopSiteCoord, ModelFamily, ModelSourceSpec,
    RecurrentLoopTopology, INKLING_2_MINI_HIDDEN_SIZE,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

const DEFAULT_ORIENT_SLOTS: usize = 2 * EpistemicRuleTag::ALL.len();
const INKLING_2_MINI_MOE_INTERMEDIATE_SIZE: usize = 1152;
const INKLING_2_MINI_MOE_NUM_EXPERTS: usize = 128;
const INKLING_2_MINI_SWA_VISITS: usize = 40;
const INKLING_2_MINI_GLOBAL_VISITS: usize = 8;
const INKLING_2_MINI_ROUTER_LAYER: usize = 23;

/// Transformer architecture recognized from the model identity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchitectureProfileKind {
    #[default]
    Unknown,
    Qwen35Hybrid,
    Qwen3Dense,
    Inkling2Loop,
}

/// Canonical `Qwen` scale band (`0.6B` .. `32B`) with physical transformer architecture dimensions,
/// distinguishing `Qwen3Dense` (`0.6B, 1.7B, Qwen3-4B, 8B, 14B, 32B`) from `Qwen35Hybrid` (`0.8B, 2B, 4B, 9B, 27B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenScaleBand {
    B0_6,
    B0_8,
    B1_7,
    B1_9,
    B2,
    Qwen3B4,
    B4,
    B8,
    B9,
    B14,
    B27,
    B32,
}

#[derive(Debug, Clone, Copy)]
pub struct QwenScaleGeometry {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    pub deltanet_layers: usize,
}

impl QwenScaleGeometry {
    pub const fn router_layer(self) -> usize {
        self.num_layers.saturating_sub(2)
    }
    pub const fn gqa_layers(self) -> usize {
        self.num_layers.saturating_sub(self.deltanet_layers)
    }
}

#[test]
fn undersized_geometry_does_not_wrap_layer_counts() {
    let small = QwenScaleGeometry {
        num_layers: 1,
        deltanet_layers: 2,
        ..QwenScaleBand::B2.geometry()
    };
    assert_eq!((small.router_layer(), small.gqa_layers()), (0, 0));
}

impl QwenScaleBand {
    #[must_use]
    pub const fn geometry(self) -> QwenScaleGeometry {
        use portia_arch::qwen_config::QwenCheckpointGeometry;
        let reference = match self {
            Self::Qwen3B4 => QwenCheckpointGeometry::QWEN3_B4,
            Self::B0_6 => QwenCheckpointGeometry::QWEN3_B0_6,
            Self::B1_7 => QwenCheckpointGeometry::QWEN3_B1_7,
            Self::B8 => QwenCheckpointGeometry::QWEN3_B8,
            Self::B14 => QwenCheckpointGeometry::QWEN3_B14,
            Self::B32 => QwenCheckpointGeometry::QWEN3_B32,
            Self::B27 => {
                return QwenScaleGeometry {
                    num_layers: 64,
                    hidden_dim: 5120,
                    base_intermediate_size: 17408,
                    deltanet_layers: 48,
                }
            }
            Self::B9 => {
                return QwenScaleGeometry {
                    num_layers: 32,
                    hidden_dim: 4096,
                    base_intermediate_size: 12288,
                    deltanet_layers: 24,
                }
            }
            Self::B4 => {
                return QwenScaleGeometry {
                    num_layers: 32,
                    hidden_dim: 2560,
                    base_intermediate_size: 9216,
                    deltanet_layers: 24,
                }
            }
            Self::B2 | Self::B1_9 => {
                return QwenScaleGeometry {
                    num_layers: 24,
                    hidden_dim: 2048,
                    base_intermediate_size: 6144,
                    deltanet_layers: 18,
                }
            }
            Self::B0_8 => {
                return QwenScaleGeometry {
                    num_layers: 24,
                    hidden_dim: 1024,
                    base_intermediate_size: 3584,
                    deltanet_layers: 18,
                }
            }
        };
        QwenScaleGeometry {
            num_layers: reference.num_hidden_layers,
            hidden_dim: reference.hidden_size,
            base_intermediate_size: reference.base_intermediate_size,
            deltanet_layers: 0,
        }
    }
}

/// Resolve an exact supported Qwen model identifier or catalog alias.
#[must_use]
pub fn resolve_qwen_scale_band(model: &str) -> Option<QwenScaleBand> {
    use portia_core::QwenScaleBand as CatalogScale;
    match ModelFamily::parse_flexible(model) {
        Ok(ModelFamily::Qwen3_5 { scale, .. }) => {
            return match scale {
                CatalogScale::B0_8 => Some(QwenScaleBand::B0_8),
                CatalogScale::B2 => Some(QwenScaleBand::B2),
                CatalogScale::B4 => Some(QwenScaleBand::B4),
                CatalogScale::B9 => Some(QwenScaleBand::B9),
                CatalogScale::B27 => Some(QwenScaleBand::B27),
                CatalogScale::B0_6
                | CatalogScale::B1_7
                | CatalogScale::B8
                | CatalogScale::B14
                | CatalogScale::B32 => None,
            };
        }
        Ok(ModelFamily::Qwen3 { scale, .. }) => {
            return match scale {
                CatalogScale::B0_6 => Some(QwenScaleBand::B0_6),
                CatalogScale::B1_7 => Some(QwenScaleBand::B1_7),
                CatalogScale::B4 => Some(QwenScaleBand::Qwen3B4),
                CatalogScale::B8 => Some(QwenScaleBand::B8),
                CatalogScale::B14 => Some(QwenScaleBand::B14),
                CatalogScale::B32 => Some(QwenScaleBand::B32),
                CatalogScale::B0_8
                | CatalogScale::B2
                | CatalogScale::B9
                | CatalogScale::B27 => None,
            };
        }
        Ok(ModelFamily::Inkling2Mini | ModelFamily::CustomRepo(_)) | Err(_) => {}
    }
    let lower = model.trim().to_ascii_lowercase();
    match lower.strip_prefix("qwen/").unwrap_or(&lower) {
        "qwen3.5-1.9b" | "qwen3.5-1.9b-base" => Some(QwenScaleBand::B1_9),
        _ => None,
    }
}

/// Compact header badge (`"0.8B-Base"`, `"Qwen3-0.6B-Base"`, `"Inkling-2-Mini"`, etc.) derived from a normalized model family.
#[must_use]
pub fn compact_badge_from_family(normalized: &str) -> String {
    let clean = crate::terminal_format::sanitize_terminal_single_line(normalized);
    if ModelFamily::parse_flexible(&clean).is_ok_and(|family| family.is_inkling()) {
        return "Inkling-2-Mini".to_string();
    }
    if let Some(rest) = clean.strip_prefix("Qwen/Qwen3.5-") {
        if !rest.trim().is_empty() {
            return rest.to_string();
        }
    }
    if let Some(rest) = clean.strip_prefix("Qwen/Qwen3-") {
        if !rest.trim().is_empty() {
            return format!("Qwen3-{rest}");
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
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelScaleSpec {
    #[serde(default)]
    pub architecture_profile: ArchitectureProfileKind,
    pub canonical_family: String,
    pub scale_badge: String,
    pub num_layers: usize,
    #[serde(default)]
    pub loop_visits: usize,
    pub hidden_dim: usize,
    pub base_intermediate_size: usize,
    #[serde(default)]
    pub moe_num_experts: usize,
    pub widened_slots: usize,
    pub deltanet_layers: usize,
    pub gqa_layers: usize,
    #[serde(default)]
    pub swa_visits: usize,
    #[serde(default)]
    pub global_gqa_visits: usize,
    pub router_layer: usize,
    #[serde(default)]
    pub orient_site_coord: Option<LoopSiteCoord>,
    pub orient_slot_range: (usize, usize),
    pub payload_layer_ranges: Vec<(usize, usize, usize)>,
    #[serde(default)]
    pub payload_site_ranges: Vec<(LoopSiteCoord, usize, usize)>,
    pub inspected_from_cartridge: bool,
}

impl ModelScaleSpec {
    /// Canonical `Qwen/Qwen3.5-0.8B-Base` scale specification (`24L`, `d=1024`, `M=3584`, `L22`).
    #[must_use]
    pub fn default_08b_base() -> Self {
        Self::from_model_name("Qwen/Qwen3.5-0.8B-Base")
    }

    /// Canonical `thinkingmachines/Inkling-2-Mini` (`Inkling2Loop`) architecture specification
    /// (`24L`, `48` loop visits, `d=2304`, `128` MoE experts × `M=1152`, `40 SWA + 8 Global` visits, `L23`).
    #[must_use]
    pub fn inkling_2_mini() -> Self {
        let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let num_layers = topo.total_physical_layers();
        let loop_visits = topo.total_visit_steps();
        let base_inter = INKLING_2_MINI_MOE_INTERMEDIATE_SIZE;
        let router_layer = INKLING_2_MINI_ROUTER_LAYER;
        let router_site = LoopSiteCoord::from_layer(LayerIndex::new(router_layer));
        Self {
            architecture_profile: ArchitectureProfileKind::Inkling2Loop,
            canonical_family: INKLING_2_MINI_MODEL_ID.to_string(),
            scale_badge: "Inkling-2-Mini".to_string(),
            num_layers,
            loop_visits,
            hidden_dim: INKLING_2_MINI_HIDDEN_SIZE,
            base_intermediate_size: base_inter,
            moe_num_experts: INKLING_2_MINI_MOE_NUM_EXPERTS,
            widened_slots: TOTAL_RESERVED_SLOTS,
            deltanet_layers: 0,
            gqa_layers: num_layers,
            swa_visits: INKLING_2_MINI_SWA_VISITS,
            global_gqa_visits: INKLING_2_MINI_GLOBAL_VISITS,
            router_layer,
            orient_site_coord: Some(router_site),
            orient_slot_range: (base_inter, base_inter + DEFAULT_ORIENT_SLOTS),
            payload_layer_ranges: vec![(
                router_layer,
                base_inter + DEFAULT_ORIENT_SLOTS,
                base_inter + TOTAL_RESERVED_SLOTS,
            )],
            payload_site_ranges: vec![(
                router_site,
                base_inter + DEFAULT_ORIENT_SLOTS,
                base_inter + TOTAL_RESERVED_SLOTS,
            )],
            inspected_from_cartridge: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_inkling2_loop(&self) -> bool {
        matches!(
            self.architecture_profile,
            ArchitectureProfileKind::Inkling2Loop
        )
    }

    /// Derive canonical scale geometry purely from a model identifier (`0.8b-base`, `2b-base`,
    /// `4b-base`, `9b-base`, `27b`, `thinkingmachines/Inkling-2-Mini`, or HuggingFace snapshot path).
    #[must_use]
    pub fn from_model_name(raw_model: &str) -> Self {
        let trimmed = raw_model.trim();
        if trimmed.is_empty() {
            return Self::default();
        }
        let resolved_family = ModelSourceSpec::parse_wire_strict(trimmed)
            .ok()
            .and_then(|ms| ms.family().cloned())
            .or_else(|| resolve_model_family(trimmed, None).ok().flatten());
        let normalized = resolved_family.map(String::from).unwrap_or_else(|| normalize_model_identifier(trimmed));
        if ModelFamily::parse_flexible(&normalized).is_ok_and(|family| family.is_inkling()) {
            return Self::inkling_2_mini();
        }
        let scale_badge = compact_badge_from_family(&normalized);
        let Some(band) = resolve_qwen_scale_band(&normalized) else {
            return Self {
                canonical_family: normalized,
                scale_badge,
                ..Self::default()
            };
        };
        let architecture_profile = match band {
            QwenScaleBand::B0_6
            | QwenScaleBand::B1_7
            | QwenScaleBand::Qwen3B4
            | QwenScaleBand::B8
            | QwenScaleBand::B14
            | QwenScaleBand::B32 => ArchitectureProfileKind::Qwen3Dense,
            QwenScaleBand::B0_8
            | QwenScaleBand::B1_9
            | QwenScaleBand::B2
            | QwenScaleBand::B4
            | QwenScaleBand::B9
            | QwenScaleBand::B27 => ArchitectureProfileKind::Qwen35Hybrid,
        };
        let geometry = band.geometry();
        let QwenScaleGeometry {
            num_layers,
            hidden_dim,
            base_intermediate_size: base_inter,
            deltanet_layers: dn_layers,
        } = geometry;
        let router_layer = geometry.router_layer();
        let gqa_layers = geometry.gqa_layers();
        let router_site = LoopSiteCoord::from_layer(LayerIndex::new(router_layer));

        Self {
            architecture_profile,
            canonical_family: normalized,
            scale_badge,
            num_layers,
            loop_visits: num_layers,
            hidden_dim,
            base_intermediate_size: base_inter,
            moe_num_experts: 0,
            widened_slots: TOTAL_RESERVED_SLOTS,
            deltanet_layers: dn_layers,
            gqa_layers,
            swa_visits: 0,
            global_gqa_visits: gqa_layers,
            router_layer,
            orient_site_coord: Some(router_site),
            orient_slot_range: (base_inter, base_inter + DEFAULT_ORIENT_SLOTS),
            payload_layer_ranges: vec![(
                router_layer,
                base_inter + DEFAULT_ORIENT_SLOTS,
                base_inter + TOTAL_RESERVED_SLOTS,
            )],
            payload_site_ranges: vec![(
                router_site,
                base_inter + DEFAULT_ORIENT_SLOTS,
                base_inter + TOTAL_RESERVED_SLOTS,
            )],
            inspected_from_cartridge: false,
        }
    }

    /// Resolve scale geometry from `(model_name, cartridge_label)`, overlaying exact physical
    /// `base_intermediate_size`, `widened_slots`, `OrientTrunk`/`ExoRole`, and
    /// `ModePayload`/`ExoPayload` layer or `"17@2"` site ranges when a matching manifest is on disk.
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
                let norm_cart_fam = ModelFamily::parse_flexible(cart_fam).map_or_else(
                    |_| normalize_model_identifier(cart_fam),
                    |family| family.canonical_id(),
                );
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
        if let Some((site, range)) = probe.orient_site_and_range() {
            self.router_layer = site.layer.0;
            self.orient_site_coord = Some(site);
            self.orient_slot_range = range;
        }
        let payload_sites = probe.payload_site_ranges();
        let payload_layers = probe.payload_layer_ranges();
        if !payload_sites.is_empty() {
            self.payload_site_ranges = payload_sites;
            self.payload_layer_ranges = payload_layers;
        } else if let Some(site) = self.orient_site_coord.filter(|_| {
            self.architecture_profile != ArchitectureProfileKind::Unknown
                && self.orient_slot_range.0 >= self.base_intermediate_size
        }) {
            let payload_lo = self
                .orient_slot_range
                .1
                .max(self.base_intermediate_size + DEFAULT_ORIENT_SLOTS);
            let payload_hi = self.widened_intermediate_size().max(payload_lo);
            self.payload_layer_ranges = vec![(self.router_layer, payload_lo, payload_hi)];
            self.payload_site_ranges = vec![(site, payload_lo, payload_hi)];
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
        if self.architecture_profile == ArchitectureProfileKind::Unknown
            && self.orient_site_coord.is_none()
        {
            return "unavailable".into();
        }
        let site_label = self
            .orient_site_coord
            .filter(|c| c.visit.get() > 0)
            .map_or_else(|| self.router_layer.to_string(), |c| c.to_string());
        if self.widened_slots == 0 {
            format!("L{site_label}[unpatched W_0]")
        } else {
            format!(
                "L{site_label}[{}..{})",
                self.orient_slot_range.0, self.orient_slot_range.1
            )
        }
    }

    #[must_use]
    pub fn format_payload_slots(&self) -> String {
        if self.architecture_profile == ArchitectureProfileKind::Unknown
            && self.payload_layer_ranges.is_empty()
        {
            return "unavailable".into();
        }
        let site_label = self
            .orient_site_coord
            .filter(|c| c.visit.get() > 0)
            .map_or_else(|| self.router_layer.to_string(), |c| c.to_string());
        if self.widened_slots == 0 {
            return format!("L{site_label}[unpatched W_0]");
        }
        if !self.payload_site_ranges.is_empty()
            && self
                .payload_site_ranges
                .iter()
                .any(|(site, _, _)| site.visit.get() > 0)
        {
            return self
                .payload_site_ranges
                .iter()
                .map(|(site, lo, hi)| format!("L{site}[{lo}..{hi})"))
                .collect::<Vec<_>>()
                .join(" · ");
        }
        if self.payload_layer_ranges.is_empty() {
            let payload_lo = self.base_intermediate_size + DEFAULT_ORIENT_SLOTS;
            let payload_hi = self.widened_intermediate_size().max(payload_lo);
            return format!("L{}[{payload_lo}..{payload_hi})", self.router_layer);
        }
        self.payload_layer_ranges
            .iter()
            .map(|(layer, lo, hi)| format!("L{layer}[{lo}..{hi})"))
            .collect::<Vec<_>>()
            .join(" · ")
    }

    /// Short description of the un-steered trunk slots for rack cards and badges.
    #[must_use]
    pub fn format_base_trunk_descriptor(&self, include_native_word: bool) -> String {
        match self.architecture_profile {
            ArchitectureProfileKind::Unknown => "Architecture unavailable".into(),
            ArchitectureProfileKind::Qwen3Dense | ArchitectureProfileKind::Qwen35Hybrid => {
                let swiglu_label = if include_native_word {
                    "native SwiGLU"
                } else {
                    "SwiGLU"
                };
                if self.architecture_profile == ArchitectureProfileKind::Qwen3Dense {
                    format!(
                        "{} {swiglu_label} + {} GQA",
                        self.base_intermediate_size, self.gqa_layers
                    )
                } else {
                    format!(
                        "{} {swiglu_label} + {} DeltaNet + {} GQA",
                        self.base_intermediate_size, self.deltanet_layers, self.gqa_layers
                    )
                }
            }
            ArchitectureProfileKind::Inkling2Loop => {
                format!(
                    "{}×{} SoftcappedSwiGLU MoE + {} SWA + {} Global ({} visits)",
                    self.moe_num_experts,
                    self.base_intermediate_size,
                    self.swa_visits,
                    self.global_gqa_visits,
                    self.loop_visits
                )
            }
        }
    }

    #[must_use]
    pub fn format_architecture_summary(&self) -> String {
        match self.architecture_profile {
            ArchitectureProfileKind::Unknown => "Architecture unavailable".into(),
            ArchitectureProfileKind::Qwen3Dense => {
                if self.widened_slots == 0 {
                    format!(
                        "{}L d={} M={} (unpatched · {} GQA)",
                        self.num_layers,
                        self.hidden_dim,
                        self.base_intermediate_size,
                        self.gqa_layers
                    )
                } else {
                    format!(
                        "{}L d={} M={}->{} ({} GQA)",
                        self.num_layers,
                        self.hidden_dim,
                        self.base_intermediate_size,
                        self.widened_intermediate_size(),
                        self.gqa_layers
                    )
                }
            }
            ArchitectureProfileKind::Qwen35Hybrid => {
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
            ArchitectureProfileKind::Inkling2Loop => {
                if self.widened_slots == 0 {
                    format!(
                        "{}L ({} visits) d={} M={}×{} MoE (unpatched · {} SWA + {} Global)",
                        self.num_layers,
                        self.loop_visits,
                        self.hidden_dim,
                        self.moe_num_experts,
                        self.base_intermediate_size,
                        self.swa_visits,
                        self.global_gqa_visits
                    )
                } else {
                    format!(
                        "{}L ({} visits) d={} M={}->{} ({} MoE · {} SWA + {} Global)",
                        self.num_layers,
                        self.loop_visits,
                        self.hidden_dim,
                        self.base_intermediate_size,
                        self.widened_intermediate_size(),
                        self.moe_num_experts,
                        self.swa_visits,
                        self.global_gqa_visits
                    )
                }
            }
        }
    }
}
