//! Runtime `artifacts/<cartridge>.json` discovery and lightweight `WireCartridgeManifestJson`
//! slot-topology probe (`0` compile-time `env!("CARGO_MANIFEST_DIR")` paths).

use portia_compiler::wire::WireCartridgeHeader;
use portia_runtime::resolve_explicit_cartridge_against_roots;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Discover candidate on-disk cartridge JSON paths at runtime via direct path, `$PORTIA_HOME`,
/// `current_dir()`, and `current_exe()` canonical/raw ancestor walks (`0` compile-time paths).
#[must_use]
pub fn discover_candidate_cartridge_paths(cartridge_label: &str) -> Vec<PathBuf> {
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

    let push_unique = |out: &mut Vec<PathBuf>, p: PathBuf| {
        if p.is_file() && !out.contains(&p) {
            out.push(p);
        }
    };

    let mut out = Vec::new();
    push_unique(&mut out, resolve_explicit_cartridge_against_roots(&direct));
    let artifacts_rel = PathBuf::from("artifacts").join(raw);
    push_unique(
        &mut out,
        resolve_explicit_cartridge_against_roots(&artifacts_rel),
    );

    if let Ok(env_home) = std::env::var("PORTIA_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            let root = PathBuf::from(trimmed);
            push_unique(&mut out, root.join(&direct));
            push_unique(&mut out, root.join(&artifacts_rel));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(6) {
            push_unique(&mut out, anc.join(&direct));
            push_unique(&mut out, anc.join(&artifacts_rel));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(&exe) {
            for anc in canon.ancestors().skip(1).take(6) {
                push_unique(&mut out, anc.join(&direct));
                push_unique(&mut out, anc.join(&artifacts_rel));
            }
        }
        for anc in exe.ancestors().skip(1).take(6) {
            push_unique(&mut out, anc.join(&direct));
            push_unique(&mut out, anc.join(&artifacts_rel));
        }
    }
    out
}

/// Lightweight slot-span probe skipping dense weight arrays during manifest header inspection.
#[derive(Debug, Clone, Deserialize)]
pub struct SlotSpanProbe {
    pub slot_lo: usize,
    pub slot_hi: usize,
    #[serde(default)]
    #[allow(dead_code)]
    pub w_gate: serde::de::IgnoredAny,
    #[serde(default)]
    #[allow(dead_code)]
    pub w_up: serde::de::IgnoredAny,
    #[serde(default)]
    #[allow(dead_code)]
    pub w_down: serde::de::IgnoredAny,
}

/// Lightweight `WireCartridgeManifestJson` topology header & bank-slot coordinate probe.
#[derive(Debug, Clone, Deserialize)]
pub struct CartridgeTopologyProbe {
    #[serde(default)]
    pub header: Option<WireCartridgeHeader>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub base_intermediate_size: Option<usize>,
    #[serde(default)]
    pub widened_slots: Option<usize>,
    #[serde(default)]
    pub banks: BTreeMap<String, BTreeMap<String, Vec<SlotSpanProbe>>>,
}

impl CartridgeTopologyProbe {
    #[must_use]
    pub fn model_family(&self) -> Option<&str> {
        self.header
            .as_ref()
            .map(|h| h.model_family.as_str())
            .or(self.model_id.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    #[must_use]
    pub fn orient_layer_and_range(&self) -> Option<(usize, (usize, usize))> {
        let orient_layers = self.banks.get("OrientTrunk")?;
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
        best.map(|(l, lo, hi)| (l, (lo, hi)))
    }

    #[must_use]
    pub fn payload_layer_ranges(&self) -> Vec<(usize, usize, usize)> {
        let mut by_layer: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (bank_key, layer_map) in &self.banks {
            if !bank_key.starts_with("ModePayload:") && !bank_key.starts_with("ModePlan:") {
                continue;
            }
            for (l_str, entries) in layer_map {
                let Ok(layer_idx) = l_str.parse::<usize>() else {
                    continue;
                };
                for entry in entries {
                    by_layer
                        .entry(layer_idx)
                        .and_modify(|(lo, hi)| {
                            *lo = (*lo).min(entry.slot_lo);
                            *hi = (*hi).max(entry.slot_hi);
                        })
                        .or_insert((entry.slot_lo, entry.slot_hi));
                }
            }
        }
        by_layer
            .into_iter()
            .map(|(l, (lo, hi))| (l, lo, hi))
            .collect()
    }
}
