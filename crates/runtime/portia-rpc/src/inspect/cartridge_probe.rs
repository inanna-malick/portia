//! Runtime `artifacts/<cartridge>.json` discovery and lightweight `WireCartridgeManifestJson` /
//! `WireSiteCartridgeManifestJson` (`LoopSiteCoord` `"22"` & `"17@2"`) slot-topology probe
//! (`0` compile-time `env!("CARGO_MANIFEST_DIR")` paths).

use portia_core::WireCartridgeHeader;
use portia_core::{CartridgeBank, LoopSiteCoord, SiteMap, WireBankKey};
use portia_runtime::resolve_explicit_cartridge_against_roots;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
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

/// Lightweight `WireCartridgeManifestJson` & `WireSiteCartridgeManifestJson` topology header
/// and bank-slot coordinate probe supporting both bare layer keys (`"22"`) and recurrent
/// loop-visit site keys (`"17@2"`) via [`SiteMap`] + [`WireBankKey`] (`0` string prefix matching).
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
    #[serde(default, with = "portia_core::coords::banks_keyed_by_site")]
    pub banks: BTreeMap<WireBankKey, SiteMap<Vec<SlotSpanProbe>>>,
    #[serde(default, with = "portia_core::coords::banks_keyed_by_site")]
    pub recurrent_span_gates: BTreeMap<WireBankKey, SiteMap<serde::de::IgnoredAny>>,
    #[serde(default, with = "portia_core::coords::keyed_by_site")]
    pub permanent_static: SiteMap<Vec<SlotSpanProbe>>,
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

    /// Return the deterministic sorted union of non-`Base` steered dynamic banks across
    /// `self.banks` and `self.recurrent_span_gates`.
    #[must_use]
    pub fn effective_steered_banks(&self) -> BTreeSet<CartridgeBank> {
        self.banks
            .keys()
            .chain(self.recurrent_span_gates.keys())
            .map(|k| k.bank())
            .filter(|b| *b != CartridgeBank::Base)
            .collect()
    }

    /// Resolve the highest-site `OrientTrunk` (or `ExoRole:*` fallback) [`LoopSiteCoord`] and
    /// `[slot_lo, slot_hi)` range across layer-keyed and `"layer@visit"` site-keyed manifests.
    #[must_use]
    pub fn orient_site_and_range(&self) -> Option<(LoopSiteCoord, (usize, usize))> {
        let mut best: Option<(LoopSiteCoord, usize, usize)> = None;
        let consider_map = |site_map: &SiteMap<Vec<SlotSpanProbe>>,
                            best: &mut Option<(LoopSiteCoord, usize, usize)>| {
            for (&site, entries) in site_map {
                if let (Some(lo), Some(hi)) = (
                    entries.iter().map(|e| e.slot_lo).min(),
                    entries.iter().map(|e| e.slot_hi).max(),
                ) {
                    match best {
                        Some((prev_site, prev_lo, prev_hi)) if *prev_site == site => {
                            *prev_lo = (*prev_lo).min(lo);
                            *prev_hi = (*prev_hi).max(hi);
                        }
                        Some((prev_site, _, _)) if site < *prev_site => {}
                        _ => *best = Some((site, lo, hi)),
                    }
                }
            }
        };

        if let Some(orient_sites) = self.banks.get(&WireBankKey(CartridgeBank::OrientTrunk)) {
            consider_map(orient_sites, &mut best);
        } else {
            for (&WireBankKey(bank), site_map) in &self.banks {
                match bank {
                    CartridgeBank::ExoRole(_) => consider_map(site_map, &mut best),
                    CartridgeBank::Base
                    | CartridgeBank::ThinkingStance
                    | CartridgeBank::OrientTrunk
                    | CartridgeBank::ModePlan(_)
                    | CartridgeBank::ModePayload(_)
                    | CartridgeBank::ExoPlan(_)
                    | CartridgeBank::ExoPayload(_)
                    | CartridgeBank::PrefillSegment(_) => {}
                }
            }
        }
        best.map(|(site, lo, hi)| (site, (lo, hi)))
    }

    #[must_use]
    pub fn orient_layer_and_range(&self) -> Option<(usize, (usize, usize))> {
        self.orient_site_and_range()
            .map(|(site, range)| (site.layer.0, range))
    }

    /// Coalesce `[slot_lo, slot_hi)` ranges per [`LoopSiteCoord`] (`"28"`, `"17@2"`, `"23"`)
    /// across `ModePayload`, `ModePlan`, `ExoPayload`, and `ExoPlan` banks.
    #[must_use]
    pub fn payload_site_ranges(&self) -> Vec<(LoopSiteCoord, usize, usize)> {
        let mut by_site: BTreeMap<LoopSiteCoord, (usize, usize)> = BTreeMap::new();
        for (&WireBankKey(bank), site_map) in &self.banks {
            match bank {
                CartridgeBank::ModePayload(_)
                | CartridgeBank::ModePlan(_)
                | CartridgeBank::ExoPayload(_)
                | CartridgeBank::ExoPlan(_) => {
                    for (&site, entries) in site_map {
                        for entry in entries {
                            by_site
                                .entry(site)
                                .and_modify(|(lo, hi)| {
                                    *lo = (*lo).min(entry.slot_lo);
                                    *hi = (*hi).max(entry.slot_hi);
                                })
                                .or_insert((entry.slot_lo, entry.slot_hi));
                        }
                    }
                }
                CartridgeBank::Base
                | CartridgeBank::ThinkingStance
                | CartridgeBank::OrientTrunk
                | CartridgeBank::ExoRole(_)
                | CartridgeBank::PrefillSegment(_) => continue,
            }
        }
        by_site
            .into_iter()
            .map(|(site, (lo, hi))| (site, lo, hi))
            .collect()
    }

    #[must_use]
    pub fn payload_layer_ranges(&self) -> Vec<(usize, usize, usize)> {
        let mut by_layer: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (site, lo, hi) in self.payload_site_ranges() {
            by_layer
                .entry(site.layer.0)
                .and_modify(|(prev_lo, prev_hi)| {
                    *prev_lo = (*prev_lo).min(lo);
                    *prev_hi = (*prev_hi).max(hi);
                })
                .or_insert((lo, hi));
        }
        by_layer
            .into_iter()
            .map(|(layer, (lo, hi))| (layer, lo, hi))
            .collect()
    }

    /// Coalesce `[slot_lo, slot_hi)` ranges per [`LoopSiteCoord`] in `permanent_static`.
    #[must_use]
    pub fn permanent_static_site_ranges(&self) -> Vec<(LoopSiteCoord, usize, usize)> {
        let mut by_site: BTreeMap<LoopSiteCoord, (usize, usize)> = BTreeMap::new();
        for (&site, entries) in &self.permanent_static {
            for entry in entries {
                by_site
                    .entry(site)
                    .and_modify(|(lo, hi)| {
                        *lo = (*lo).min(entry.slot_lo);
                        *hi = (*hi).max(entry.slot_hi);
                    })
                    .or_insert((entry.slot_lo, entry.slot_hi));
            }
        }
        by_site
            .into_iter()
            .map(|(site, (lo, hi))| (site, lo, hi))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_probe_reports_effective_steered_banks_for_pure_k1_recurrent_span_gate() {
        let raw = serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 3584,
            "widened_slots": 0,
            "banks": {},
            "recurrent_span_gates": {
                "ThinkingStance": {
                    "0": {
                        "in_proj_a_bias": [-6.0, -6.0],
                        "in_proj_b_bias": [-4.0, -4.0]
                    }
                }
            }
        });
        let probe: CartridgeTopologyProbe =
            serde_json::from_value(raw).expect("parse pure k=1 topology probe");
        assert!(probe.banks.is_empty());
        assert_eq!(
            probe.effective_steered_banks(),
            BTreeSet::from([CartridgeBank::ThinkingStance])
        );
    }
}
