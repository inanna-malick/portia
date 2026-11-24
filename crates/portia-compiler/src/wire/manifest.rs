//! Executable runtime manifest (`WireCartridgeManifestJson`) and schema integrity validation.

use crate::error::V2CompilerError;
use crate::wire::layer::{LayerMap, SiteMap};
pub use crate::wire::{WireSoftcapSpec, WireVocabChannelPatchJson};
use crate::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireSlotEntryJson, MAX_WIDENED_SLOTS,
};
use portia_core::{
    CheckpointCompatibilityKey, GrammarCartridgeSpec, LoopSiteCoord, Mode, WireBankKey,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Complete executable runtime manifest consumed by `portia_qwen_stdio_worker.py` and `portia-cli`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WireCartridgeManifestJson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<WireCartridgeHeader>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    #[serde(default, with = "crate::wire::layer::banks_keyed_by_layer")]
    pub banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_layer"
    )]
    pub permanent_static: LayerMap<Vec<WireSlotEntryJson>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub softcapped_swiglu: Option<WireSoftcapSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bisimulation_receipt: Option<WireBisimulationReceipt>,
}

impl WireCartridgeManifestJson {
    /// Resolve canonical model family while rejecting conflicting metadata.
    pub fn model_family(&self) -> Result<Option<&str>, V2CompilerError> {
        let mut family = None;
        for id in [
            self.header.as_ref().map(|h| h.model_family.as_str()),
            self.model_id.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if id.trim().is_empty() || family.is_some_and(|prev| prev != id) {
                return Err(V2CompilerError::WireIntegrity(
                    "conflicting or empty cartridge model identities".to_string(),
                ));
            }
            family = Some(id);
        }
        Ok(family)
    }

    pub fn to_json_compact(&self) -> Result<String, V2CompilerError> {
        serde_json::to_string(self).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
    }

    pub fn to_json_pretty(&self) -> Result<String, V2CompilerError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self, V2CompilerError> {
        let parsed: Self =
            serde_json::from_str(raw).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        parsed.verify_schema_integrity()?;
        Ok(parsed)
    }

    /// Verify bounds, non-overlapping slot intervals, finite weights, and a self-consistent receipt.
    pub fn verify_schema_integrity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(false, false)
    }

    /// Verify schema integrity and additionally require at least one active compiled slot entry.
    pub fn verify_compiled_circuit_integrity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(true, false)
    }

    pub(crate) fn verify_schema_integrity_allowing_identity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(false, true)
    }

    fn verify_schema_integrity_inner(
        &self,
        require_slots: bool,
        allow_receipt_without_slots: bool,
    ) -> Result<(), V2CompilerError> {
        self.model_family()?;
        if let Some(compat) = &self.checkpoint_compatibility {
            compat
                .validate()
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        }
        if let Some(sc) = &self.softcapped_swiglu {
            sc.verify()?;
        }
        let is_vocab_only = !self.vocab_patches.is_empty()
            && self.banks.is_empty()
            && self.permanent_static.is_empty();
        if self.base_intermediate_size == 0
            || self.widened_slots > MAX_WIDENED_SLOTS
            || (self.widened_slots == 0 && !is_vocab_only)
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "widened_slots ({}) must be in 1..={MAX_WIDENED_SLOTS} (or 0 on vocab-only manifests) and base_intermediate_size ({}) must be > 0",
                self.widened_slots, self.base_intermediate_size
            )));
        }
        let base_m = self.base_intermediate_size;
        let max_slot = base_m + self.widened_slots;
        let mut inferred_d: Option<usize> = None;
        let mut static_by_layer: LayerMap<BTreeSet<usize>> = BTreeMap::new();
        let mut total_slot_entries = 0usize;

        for (l_key, entries) in &self.permanent_static {
            if entries.is_empty() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "permanent_static layer {l_key} carries an empty slot entry list"
                )));
            }
            let used = static_by_layer.entry(*l_key).or_default();
            for e in entries {
                if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "permanent_static slot [{}, {}) out of [{base_m}, {max_slot})",
                        e.slot_lo, e.slot_hi
                    )));
                }
                let d = *inferred_d.get_or_insert(e.w_down.len());
                e.verify_dimensions(d)?;
                for s in e.slot_lo..e.slot_hi {
                    if !used.insert(s) {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "overlapping permanent_static slot {s} on layer {l_key}"
                        )));
                    }
                }
                total_slot_entries += 1;
            }
        }

        for (bank_key, layers) in &self.banks {
            if require_slots && layers.is_empty() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "bank {bank_key} carries an empty layer map"
                )));
            }
            for (l_key, entries) in layers {
                if entries.is_empty() {
                    return Err(empty_bank_layer_err(bank_key, l_key));
                }
                let mut used = BTreeSet::new();
                let st_slots = static_by_layer.get(l_key);
                for e in entries {
                    if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "bank {bank_key} slot [{}, {}) out of [{base_m}, {max_slot})",
                            e.slot_lo, e.slot_hi
                        )));
                    }
                    let d = *inferred_d.get_or_insert(e.w_down.len());
                    e.verify_dimensions(d)?;
                    for s in e.slot_lo..e.slot_hi {
                        if !used.insert(s) || st_slots.is_some_and(|st| st.contains(&s)) {
                            return Err(V2CompilerError::WireIntegrity(format!(
                                "slot {s} collision in bank {bank_key} layer {l_key}"
                            )));
                        }
                    }
                    total_slot_entries += 1;
                }
            }
        }
        let mut seen_vocab_ids = BTreeSet::new();
        for vp in &self.vocab_patches {
            vp.verify_integrity(&mut inferred_d, &mut seen_vocab_ids)?;
        }
        let receipt_requires_slots =
            self.bisimulation_receipt.is_some() && !allow_receipt_without_slots;
        if (require_slots || receipt_requires_slots) && total_slot_entries == 0 {
            return Err(V2CompilerError::WireIntegrity(
                "manifest must contain at least one non-empty slot entry in permanent_static or banks"
                    .to_string(),
            ));
        }
        if let Some(rcpt) = &self.bisimulation_receipt {
            let acc = rcpt.compute_acceptance();
            if !acc.all_passed() {
                if !acc.leak_ok
                    && acc.rows_ok
                    && acc.gates_ok
                    && acc.mode_decode_ok
                    && acc.organs_passed()
                {
                    return Err(V2CompilerError::LeakCeilingExceeded {
                        actual: rcpt.max_negative_swiglu_leak_l2,
                        ceiling: rcpt.leak_ceiling,
                        manifest: Box::new(self.clone()),
                    });
                }
                return Err(V2CompilerError::WireIntegrity(
                    "manifest carries a failing bisimulation_receipt (bisimulation_holds() == false)"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

fn empty_bank_layer_err(
    bank_key: &WireBankKey,
    l_key: &portia_core::LayerIndex,
) -> V2CompilerError {
    V2CompilerError::WireIntegrity(format!(
        "bank {bank_key} layer {l_key} carries an empty slot entry list"
    ))
}

/// Site-aware executable runtime manifest supporting both layer keys (`"23"`) and
/// recurrent loop-visit site keys (`"17@2"`) across `banks` and `permanent_static`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WireSiteCartridgeManifestJson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<WireCartridgeHeader>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    #[serde(default, with = "crate::wire::layer::banks_keyed_by_site")]
    pub banks: BTreeMap<WireBankKey, SiteMap<Vec<WireSlotEntryJson>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_site"
    )]
    pub permanent_static: SiteMap<Vec<WireSlotEntryJson>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub softcapped_swiglu: Option<WireSoftcapSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bisimulation_receipt: Option<WireBisimulationReceipt>,
}

impl From<&WireCartridgeManifestJson> for WireSiteCartridgeManifestJson {
    fn from(layer_manifest: &WireCartridgeManifestJson) -> Self {
        let banks = layer_manifest
            .banks
            .iter()
            .map(|(&bank_key, layers)| {
                let site_map = layers
                    .iter()
                    .map(|(&l, entries)| (LoopSiteCoord::from_layer(l), entries.clone()))
                    .collect();
                (bank_key, site_map)
            })
            .collect();
        let permanent_static = layer_manifest
            .permanent_static
            .iter()
            .map(|(&l, entries)| (LoopSiteCoord::from_layer(l), entries.clone()))
            .collect();
        Self {
            header: layer_manifest.header.clone(),
            model_id: layer_manifest.model_id.clone(),
            checkpoint_compatibility: layer_manifest.checkpoint_compatibility.clone(),
            base_intermediate_size: layer_manifest.base_intermediate_size,
            widened_slots: layer_manifest.widened_slots,
            banks,
            permanent_static,
            vocab_patches: layer_manifest.vocab_patches.clone(),
            softcapped_swiglu: layer_manifest.softcapped_swiglu,
            mode_grammars: layer_manifest.mode_grammars.clone(),
            bisimulation_receipt: layer_manifest.bisimulation_receipt.clone(),
        }
    }
}

impl WireSiteCartridgeManifestJson {
    /// Resolve canonical model family while rejecting conflicting metadata.
    pub fn model_family(&self) -> Result<Option<&str>, V2CompilerError> {
        let mut family = None;
        for id in [
            self.header.as_ref().map(|h| h.model_family.as_str()),
            self.model_id.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if id.trim().is_empty() || family.is_some_and(|prev| prev != id) {
                return Err(V2CompilerError::WireIntegrity(
                    "conflicting or empty cartridge model identities".to_string(),
                ));
            }
            family = Some(id);
        }
        Ok(family)
    }

    pub fn to_json_compact(&self) -> Result<String, V2CompilerError> {
        serde_json::to_string(self).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
    }

    pub fn to_json_pretty(&self) -> Result<String, V2CompilerError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self, V2CompilerError> {
        let parsed: Self =
            serde_json::from_str(raw).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        parsed.verify_schema_integrity()?;
        Ok(parsed)
    }

    /// Verify bounds, non-overlapping slot intervals per `LoopSiteCoord`, finite weights,
    /// `vocab_patches`, `softcapped_swiglu`, `pass_scale`, and optional `bisimulation_receipt`.
    pub fn verify_schema_integrity(&self) -> Result<(), V2CompilerError> {
        self.model_family()?;
        if let Some(compat) = &self.checkpoint_compatibility {
            compat
                .validate()
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        }
        if let Some(sc) = &self.softcapped_swiglu {
            sc.verify()?;
        }
        let is_vocab_only = !self.vocab_patches.is_empty()
            && self.banks.is_empty()
            && self.permanent_static.is_empty();
        if self.base_intermediate_size == 0
            || self.widened_slots > MAX_WIDENED_SLOTS
            || (self.widened_slots == 0 && !is_vocab_only)
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "widened_slots ({}) must be in 1..={MAX_WIDENED_SLOTS} (or 0 on vocab-only manifests) and base_intermediate_size ({}) must be > 0",
                self.widened_slots, self.base_intermediate_size
            )));
        }
        let base_m = self.base_intermediate_size;
        let max_slot = base_m + self.widened_slots;
        let mut inferred_d: Option<usize> = None;
        let mut static_by_site: SiteMap<BTreeSet<usize>> = BTreeMap::new();
        let mut total_slot_entries = 0usize;

        for (site, entries) in &self.permanent_static {
            if entries.is_empty() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "permanent_static site {site} carries an empty slot entry list"
                )));
            }
            let used = static_by_site.entry(*site).or_default();
            for e in entries {
                if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "permanent_static slot [{}, {}) out of [{base_m}, {max_slot})",
                        e.slot_lo, e.slot_hi
                    )));
                }
                let d = *inferred_d.get_or_insert(e.w_down.len());
                e.verify_dimensions(d)?;
                for s in e.slot_lo..e.slot_hi {
                    if !used.insert(s) {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "overlapping permanent_static slot {s} on site {site}"
                        )));
                    }
                }
                total_slot_entries += 1;
            }
        }

        for (bank_key, sites) in &self.banks {
            for (site, entries) in sites {
                if entries.is_empty() {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "bank {bank_key} site {site} carries an empty slot entry list"
                    )));
                }
                let mut used = BTreeSet::new();
                let st_slots = static_by_site.get(site);
                let unvisited_st_slots = (site.visit.get() > 0)
                    .then(|| static_by_site.get(&LoopSiteCoord::from_layer(site.layer)))
                    .flatten();
                for e in entries {
                    if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "bank {bank_key} slot [{}, {}) out of [{base_m}, {max_slot})",
                            e.slot_lo, e.slot_hi
                        )));
                    }
                    let d = *inferred_d.get_or_insert(e.w_down.len());
                    e.verify_dimensions(d)?;
                    for s in e.slot_lo..e.slot_hi {
                        if !used.insert(s)
                            || st_slots.is_some_and(|st| st.contains(&s))
                            || unvisited_st_slots.is_some_and(|st| st.contains(&s))
                        {
                            return Err(V2CompilerError::WireIntegrity(format!(
                                "slot {s} collision in bank {bank_key} site {site}"
                            )));
                        }
                    }
                    total_slot_entries += 1;
                }
            }
        }
        let mut seen_vocab_ids = BTreeSet::new();
        for vp in &self.vocab_patches {
            vp.verify_integrity(&mut inferred_d, &mut seen_vocab_ids)?;
        }
        if self.bisimulation_receipt.is_some() && total_slot_entries == 0 {
            return Err(V2CompilerError::WireIntegrity(
                "manifest with bisimulation_receipt must contain at least one slot entry"
                    .to_string(),
            ));
        }
        if let Some(rcpt) = &self.bisimulation_receipt {
            if !rcpt.bisimulation_holds() {
                return Err(V2CompilerError::WireIntegrity(
                    "manifest carries a failing bisimulation_receipt (bisimulation_holds() == false)"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}
