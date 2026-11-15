//! Token-delimited `Qwen3.5` scale-band parsing and on-disk `WireCartridgeManifestJson`
//! slot-topology probing helpers for [`super::model_scale::TuiModelScaleSpec`].

use portia_compiler::wire::WireCartridgeHeader;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
pub(super) struct SlotSpanProbe {
    pub(super) slot_lo: usize,
    pub(super) slot_hi: usize,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) w_gate: serde::de::IgnoredAny,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) w_up: serde::de::IgnoredAny,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) w_down: serde::de::IgnoredAny,
}

#[derive(Deserialize)]
pub(super) struct CartridgeTopologyProbe {
    #[serde(default)]
    pub(super) header: Option<WireCartridgeHeader>,
    #[serde(default)]
    pub(super) model_id: Option<String>,
    #[serde(default)]
    pub(super) base_intermediate_size: Option<usize>,
    #[serde(default)]
    pub(super) widened_slots: Option<usize>,
    #[serde(default)]
    pub(super) banks: BTreeMap<String, BTreeMap<String, Vec<SlotSpanProbe>>>,
}

impl CartridgeTopologyProbe {
    pub(super) fn model_family(&self) -> Option<&str> {
        self.header
            .as_ref()
            .map(|h| h.model_family.as_str())
            .or(self.model_id.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

pub(super) fn compact_badge_from_family(normalized: &str) -> String {
    if let Some(rest) = normalized.strip_prefix("Qwen/Qwen3.5-") {
        if !rest.trim().is_empty() {
            return rest.to_string();
        }
    }
    let base = Path::new(normalized)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(normalized);
    base.strip_prefix("Qwen3.5-")
        .unwrap_or(base)
        .chars()
        .take(20)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CanonicalScaleBand {
    B0_8,
    B1_9,
    B2,
    B4,
    B9,
    B14,
    B27,
    B32,
}

impl CanonicalScaleBand {
    pub(super) const fn architecture_tuple(
        self,
    ) -> (usize, usize, usize, usize, usize, usize) {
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
}

fn parse_scale_band_from_token(tok: &str) -> Option<CanonicalScaleBand> {
    let num_str = tok
        .strip_suffix('b')
        .or_else(|| tok.strip_suffix('B'))?;
    if num_str.is_empty() || num_str.len() > 5 {
        return None;
    }
    if !num_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    match num_str {
        "32" | "32.0" => Some(CanonicalScaleBand::B32),
        "27" | "27.0" => Some(CanonicalScaleBand::B27),
        "14" | "14.0" => Some(CanonicalScaleBand::B14),
        "9" | "9.0" => Some(CanonicalScaleBand::B9),
        "4" | "4.0" => Some(CanonicalScaleBand::B4),
        "2" | "2.0" => Some(CanonicalScaleBand::B2),
        "1.9" => Some(CanonicalScaleBand::B1_9),
        "0.8" => Some(CanonicalScaleBand::B0_8),
        other => {
            let Ok(billions) = other.parse::<f64>() else {
                return None;
            };
            if !billions.is_finite() || billions <= 0.0 {
                return None;
            }
            if billions >= 30.0 {
                Some(CanonicalScaleBand::B32)
            } else if billions >= 20.0 {
                Some(CanonicalScaleBand::B27)
            } else if billions >= 12.0 {
                Some(CanonicalScaleBand::B14)
            } else if billions >= 7.0 {
                Some(CanonicalScaleBand::B9)
            } else if billions >= 3.0 {
                Some(CanonicalScaleBand::B4)
            } else if billions >= 1.5 {
                Some(CanonicalScaleBand::B2)
            } else {
                Some(CanonicalScaleBand::B0_8)
            }
        }
    }
}

fn resolve_canonical_scale_band(normalized: &str) -> CanonicalScaleBand {
    let trimmed = normalized.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "qwen/qwen3.5-27b" | "qwen/qwen3.5-27b-base" => return CanonicalScaleBand::B27,
        "qwen/qwen3.5-9b" | "qwen/qwen3.5-9b-base" => return CanonicalScaleBand::B9,
        "qwen/qwen3.5-4b" | "qwen/qwen3.5-4b-base" => return CanonicalScaleBand::B4,
        "qwen/qwen3.5-2b" | "qwen/qwen3.5-2b-base" => return CanonicalScaleBand::B2,
        "qwen/qwen3.5-0.8b" | "qwen/qwen3.5-0.8b-base" => return CanonicalScaleBand::B0_8,
        _ => {}
    }

    let scan_target = if let Some((before_snap, _)) = trimmed.split_once("/snapshots/") {
        before_snap
    } else if let Some((before_snap, _)) = trimmed.split_once("\\snapshots\\") {
        before_snap
    } else {
        trimmed
    };

    for tok in scan_target
        .split(['/', '\\', '-', '_', ' ', ':'])
        .rev()
    {
        if let Some(band) = parse_scale_band_from_token(tok) {
            return band;
        }
    }

    CanonicalScaleBand::B0_8
}

pub(super) fn canonical_architecture_tuple(
    normalized: &str,
) -> (usize, usize, usize, usize, usize, usize) {
    resolve_canonical_scale_band(normalized).architecture_tuple()
}

pub(super) fn candidate_cartridge_paths(cartridge_label: &str) -> Vec<PathBuf> {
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
