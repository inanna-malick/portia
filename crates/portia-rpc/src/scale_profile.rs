//! Lightweight `Qwen3.5` scale & `WireCartridgeManifestJson` slot coordinate resolver for
//! `portia-rpc` forensic dumps (`session.inspect`), keeping `portia-rpc` 100% independent
//! of `portia-tui`.

use portia_compiler::model_identity::normalize_model_identifier;
use portia_compiler::wire::{WireCartridgeHeader, TOTAL_RESERVED_SLOTS};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RpcScaleProfile {
    pub canonical_family: String,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub router_layer: usize,
    pub orient_slot_range: (usize, usize),
    pub payload_layer_ranges: Vec<(usize, usize, usize)>,
}

#[derive(Deserialize)]
struct SlotSpanProbe {
    slot_lo: usize,
    slot_hi: usize,
}

#[derive(Deserialize)]
struct CartridgeTopologyProbe {
    #[serde(default)]
    header: Option<WireCartridgeHeader>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    base_intermediate_size: Option<usize>,
    #[serde(default)]
    widened_slots: Option<usize>,
    #[serde(default)]
    banks: BTreeMap<String, BTreeMap<String, Vec<SlotSpanProbe>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScaleBand {
    B0_8,
    B1_9,
    B2,
    B4,
    B9,
    B14,
    B27,
    B32,
}

impl ScaleBand {
    const fn base_inter_and_router(self) -> (usize, usize) {
        match self {
            Self::B32 => (25600, 62),
            Self::B27 => (17408, 62),
            Self::B14 => (17408, 38),
            Self::B9 => (12288, 30),
            Self::B4 => (9216, 30),
            Self::B2 | Self::B1_9 => (6144, 22),
            Self::B0_8 => (3584, 22),
        }
    }
}

fn parse_scale_band_from_token(tok: &str) -> Option<ScaleBand> {
    let num_str = tok
        .strip_suffix('b')
        .or_else(|| tok.strip_suffix('B'))?;
    if num_str.is_empty() || num_str.len() > 5 {
        return None;
    }
    if !num_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    if num_str == "32" || num_str == "32.0" {
        Some(ScaleBand::B32)
    } else if num_str == "27" || num_str == "27.0" {
        Some(ScaleBand::B27)
    } else if num_str == "14" || num_str == "14.0" {
        Some(ScaleBand::B14)
    } else if num_str == "9" || num_str == "9.0" {
        Some(ScaleBand::B9)
    } else if num_str == "4" || num_str == "4.0" {
        Some(ScaleBand::B4)
    } else if num_str == "2" || num_str == "2.0" {
        Some(ScaleBand::B2)
    } else if num_str == "1.9" {
        Some(ScaleBand::B1_9)
    } else if num_str == "0.8" {
        Some(ScaleBand::B0_8)
    } else {
        let billions: f64 = num_str.parse().ok()?;
        if !billions.is_finite() || billions <= 0.0 {
            return None;
        }
        if billions >= 30.0 {
            Some(ScaleBand::B32)
        } else if billions >= 20.0 {
            Some(ScaleBand::B27)
        } else if billions >= 12.0 {
            Some(ScaleBand::B14)
        } else if billions >= 7.0 {
            Some(ScaleBand::B9)
        } else if billions >= 3.0 {
            Some(ScaleBand::B4)
        } else if billions >= 1.5 {
            Some(ScaleBand::B2)
        } else {
            Some(ScaleBand::B0_8)
        }
    }
}

fn resolve_scale_band(normalized: &str) -> ScaleBand {
    let trimmed = normalized.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == "qwen/qwen3.5-27b" || lower == "qwen/qwen3.5-27b-base" {
        return ScaleBand::B27;
    } else if lower == "qwen/qwen3.5-9b" || lower == "qwen/qwen3.5-9b-base" {
        return ScaleBand::B9;
    } else if lower == "qwen/qwen3.5-4b" || lower == "qwen/qwen3.5-4b-base" {
        return ScaleBand::B4;
    } else if lower == "qwen/qwen3.5-2b" || lower == "qwen/qwen3.5-2b-base" {
        return ScaleBand::B2;
    } else if lower == "qwen/qwen3.5-0.8b" || lower == "qwen/qwen3.5-0.8b-base" {
        return ScaleBand::B0_8;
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
    ScaleBand::B0_8
}

fn candidate_cartridge_paths(cartridge_label: &str) -> Vec<PathBuf> {
    let raw = cartridge_label
        .trim()
        .trim_end_matches(" (default)")
        .trim_end_matches(" (env)")
        .trim();
    if raw.is_empty()
        || raw.eq_ignore_ascii_case("none")
        || raw.starts_with("none ")
        || raw.starts_with("unconfigured")
        || !raw.ends_with(".json")
    {
        return Vec::new();
    }
    let direct = PathBuf::from(raw);
    if direct.is_file() {
        return vec![direct];
    }
    let mut out = Vec::new();
    if let Ok(env_home) = std::env::var("PORTIA_HOME") {
        if !env_home.trim().is_empty() {
            out.push(PathBuf::from(env_home.trim()).join("artifacts").join(raw));
        }
    }
    out.push(PathBuf::from("artifacts").join(raw));
    if let Some(ws_root) = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        out.push(ws_root.join("artifacts").join(raw));
    }
    out.into_iter().filter(|p| p.is_file()).collect()
}

impl RpcScaleProfile {
    pub(crate) fn from_model_name(raw_model: &str) -> Self {
        let effective = if raw_model.trim().is_empty() {
            "Qwen/Qwen3.5-0.8B-Base"
        } else {
            raw_model.trim()
        };
        let normalized = normalize_model_identifier(effective);
        let (base_inter, router_layer) = resolve_scale_band(&normalized).base_inter_and_router();
        Self {
            canonical_family: normalized,
            base_intermediate_size: base_inter,
            widened_slots: TOTAL_RESERVED_SLOTS,
            router_layer,
            orient_slot_range: (base_inter, base_inter + 30),
            payload_layer_ranges: vec![(router_layer, base_inter + 32, base_inter + 70)],
        }
    }

    pub(crate) fn resolve(model_name: &str, cartridge_label: &str) -> Self {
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
            let cart_fam = probe
                .header
                .as_ref()
                .map(|h| h.model_family.as_str())
                .or(probe.model_id.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(fam) = cart_fam {
                let norm = normalize_model_identifier(fam);
                if !model_name.trim().is_empty() && norm != spec.canonical_family {
                    continue;
                }
                if model_name.trim().is_empty() {
                    spec = Self::from_model_name(&norm);
                }
            }
            spec.apply_probe(&probe);
            break;
        }
        spec
    }

    fn apply_probe(&mut self, probe: &CartridgeTopologyProbe) {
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
                if let (Some(lo), Some(hi)) = (
                    entries.iter().map(|e| e.slot_lo).min(),
                    entries.iter().map(|e| e.slot_hi).max(),
                ) {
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
        }
    }

    pub(crate) fn format_orient_slots(&self) -> String {
        if self.widened_slots == 0 {
            format!("L{}[unpatched W_0]", self.router_layer)
        } else {
            format!(
                "L{}[{}..{})",
                self.router_layer, self.orient_slot_range.0, self.orient_slot_range.1
            )
        }
    }

    pub(crate) fn format_payload_slots(&self) -> String {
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
}
