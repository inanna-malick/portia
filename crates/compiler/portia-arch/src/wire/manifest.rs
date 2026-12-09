//! Parametric executable runtime manifest (`WireCartridgeManifest<K>`) unifying layer-keyed
//! [`WireCartridgeManifestJson`] (`LayerIndex`) and site-aware [`WireSiteCartridgeManifestJson`]
//! (`LoopSiteCoord`, `ADR-03`) with shared schema integrity validation.

mod brakes;
mod executable;
pub mod recurrent_span_gate;
pub use recurrent_span_gate::{
    WireDeltaNetHeadGateBiasJson, WireRecurrentSpanGateJson, WireRecurrentSpanGatesJson,
};
use crate::error::V2CompilerError;
use crate::qwen_config::QWEN3_VOCAB_SIZE;
pub use crate::wire::layer::ManifestCoordKey;
pub use crate::wire::{WireSoftcapSpec, WireVocabChannelPatchJson};
use crate::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireSlotEntryJson, MAX_WIDENED_SLOTS,
};
use portia_core::bpe::QWEN3_FIM_PROTECTED_IDS;
use portia_core::{
    ArtifactKind, ArtifactProvenanceRecord, CheckpointCompatibilityKey, GrammarCartridgeSpec,
    LayerIndex, LoopSiteCoord, Mode, ModelFamily, WireBankKey,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

fn is_qwen3_manifest_family(raw: &str) -> bool {
    if let Ok(fam) = ModelFamily::parse_flexible(raw) {
        if fam.is_qwen3() {
            return true;
        }
        if fam.is_qwen3_5() || fam.is_inkling() {
            return false;
        }
    }
    let lower = raw.trim().to_ascii_lowercase();
    lower == "qwen3"
        || lower.starts_with("qwen/qwen3-")
        || lower.starts_with("qwen3-")
        || lower.contains("models--qwen--qwen3-")
}

fn check_qwen3_vocab(vp: &WireVocabChannelPatchJson) -> Result<(), V2CompilerError> {
    let limit = QWEN3_VOCAB_SIZE as u32;
    if vp.token_id >= limit {
        return Err(V2CompilerError::WireIntegrity(format!(
            "vocab_patches entry {:?} token_id={} out of Qwen3 [0, {limit})",
            vp.label, vp.token_id
        )));
    }
    if vp.donor_token_id >= limit {
        return Err(V2CompilerError::WireIntegrity(format!(
            "vocab_patches entry {:?} donor_token_id={} out of Qwen3 [0, {limit})",
            vp.label, vp.donor_token_id
        )));
    }
    if QWEN3_FIM_PROTECTED_IDS.contains(&vp.token_id) {
        return Err(V2CompilerError::WireIntegrity(format!(
            "vocab_patches entry {:?} targets protected Qwen3 FIM token_id={} in 151659..=151664",
            vp.label, vp.token_id
        )));
    }
    Ok(())
}

fn default_true() -> bool {
    true
}

/// Geodesic `SO(d)` attention sink / output-gate head rotation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingGeodesicHeadSpec {
    pub head: usize,
    pub tangent_dir: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sink_angle_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub o_gate_angle_deg: Option<f32>,
    #[serde(default = "default_true")]
    pub enforce_unit_sphere: bool,
}

/// Layer-general attention sink / output-gate valve overlay (`antitilts` entry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingAntitiltSpec {
    pub layer_index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valve_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sink_proj_rows: Option<BTreeMap<usize, Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub o_gate_proj_rows: Option<BTreeMap<usize, Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geodesic_heads: Option<Vec<InklingGeodesicHeadSpec>>,
}

/// Additive post-sigmoid `e_score_correction_bias` delta on `(layer_index, expert_index)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingRouterNudgeSpec {
    pub layer_index: usize,
    pub expert_index: usize,
    pub bias_delta: f32,
}

/// Native MoE router row replacement (with optional post-sigmoid bias override).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingRouterRepointSpec {
    pub layer_index: usize,
    pub expert_index: usize,
    pub router_row: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_bias: Option<f32>,
}

/// Per-phase dynamic Inkling native brake overlay mounted under `inkling_brakes.phase_brakes`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingPhaseBrakeSpec {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alcoves: Vec<safetensors_surgeon::inkling::InklingDormantAlcoveSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub antitilt: Option<safetensors_surgeon::inkling::L23AttentionGeodesicPatchSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub antitilts: Vec<InklingAntitiltSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub router_nudges: Vec<InklingRouterNudgeSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub router_repoints: Vec<InklingRouterRepointSpec>,
}

/// Zero-width native edits mounted during Inkling stage replay and inference.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingBrakes {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alcoves: Vec<safetensors_surgeon::inkling::InklingDormantAlcoveSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub antitilt: Option<safetensors_surgeon::inkling::L23AttentionGeodesicPatchSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub antitilts: Vec<InklingAntitiltSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub router_nudges: Vec<InklingRouterNudgeSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub router_repoints: Vec<InklingRouterRepointSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_brakes: BTreeMap<WireBankKey, InklingPhaseBrakeSpec>,
}

/// Parametric executable runtime manifest consumed by `portia_qwen_stdio_worker.py`,
/// `portia_inkling_stdio_worker.py`, `portia-runtime`, and `portia-cli`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "K: ManifestCoordKey",
    deserialize = "K: ManifestCoordKey"
))]
pub struct WireCartridgeManifest<K: ManifestCoordKey = LayerIndex> {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<WireCartridgeHeader>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance_record: Option<ArtifactProvenanceRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compilation: Option<super::fitting::CompilationReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_study: Option<super::placement::PlacementIntervention>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_profile: Option<super::placement::PlacementProfileReceipt>,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pin_intents: Vec<super::PinIntentSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_slot_replacements: Vec<super::WireNativeMlpReplaceSpecJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inkling_brakes: Option<InklingBrakes>,
    #[serde(default, with = "crate::wire::layer::banks_keyed_by_coord")]
    pub banks: BTreeMap<WireBankKey, BTreeMap<K, Vec<WireSlotEntryJson>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_coord"
    )]
    pub permanent_static: BTreeMap<K, Vec<WireSlotEntryJson>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub recurrent_span_gates: WireRecurrentSpanGatesJson,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub softcapped_swiglu: Option<WireSoftcapSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_release: Option<super::deployment::DynamicBankRelease>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bisimulation_receipt: Option<WireBisimulationReceipt>,
}

impl<K: ManifestCoordKey> Default for WireCartridgeManifest<K> {
    fn default() -> Self {
        Self {
            header: None,
            model_id: None,
            checkpoint_compatibility: None,
            provenance_record: None,
            compilation: None,
            placement_study: None,
            placement_profile: None,
            base_intermediate_size: 0,
            widened_slots: 0,
            pin_intents: Vec::new(),
            native_slot_replacements: Vec::new(),
            banks: BTreeMap::new(),
            permanent_static: BTreeMap::new(),
            recurrent_span_gates: BTreeMap::new(),
            vocab_patches: Vec::new(),
            softcapped_swiglu: None,
            bank_release: None,
            mode_grammars: BTreeMap::new(),
            inkling_brakes: None,
            bisimulation_receipt: None,
        }
    }
}

/// Layer-keyed executable runtime manifest (`{"22": ...}`).
pub type WireCartridgeManifestJson = WireCartridgeManifest<LayerIndex>;

/// Site-aware executable runtime manifest supporting both layer keys (`"23"`) and
/// recurrent loop-visit site keys (`"17@2"`) across `banks` and `permanent_static`.
pub type WireSiteCartridgeManifestJson = WireCartridgeManifest<LoopSiteCoord>;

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
            provenance_record: layer_manifest.provenance_record.clone(),
            compilation: layer_manifest.compilation.clone(),
            placement_study: layer_manifest.placement_study,
            placement_profile: layer_manifest.placement_profile.clone(),
            base_intermediate_size: layer_manifest.base_intermediate_size,
            widened_slots: layer_manifest.widened_slots,
            pin_intents: layer_manifest.pin_intents.clone(),
            native_slot_replacements: layer_manifest.native_slot_replacements.clone(),
            banks,
            permanent_static,
            recurrent_span_gates: layer_manifest.recurrent_span_gates.clone(),
            vocab_patches: layer_manifest.vocab_patches.clone(),
            softcapped_swiglu: layer_manifest.softcapped_swiglu,
            bank_release: layer_manifest.bank_release.clone(),
            mode_grammars: layer_manifest.mode_grammars.clone(),
            inkling_brakes: layer_manifest.inkling_brakes.clone(),
            bisimulation_receipt: layer_manifest.bisimulation_receipt.clone(),
        }
    }
}

impl<K: ManifestCoordKey> WireCartridgeManifest<K> {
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

    /// Return the deterministic sorted union of non-`Base` dynamic banks steered by this manifest
    /// across `self.banks` (`SwiGLU` slot tables), `self.recurrent_span_gates` (`Gated-DeltaNet`
    /// span-gate bias tables), `self.inkling_brakes` `phase_brakes`, and any sealed `bank_release`
    /// / `recurrent_shutters` routing.
    #[must_use]
    pub fn effective_steered_banks(&self) -> BTreeSet<portia_core::CartridgeBank> {
        let mut out: BTreeSet<portia_core::CartridgeBank> = self
            .banks
            .keys()
            .chain(self.recurrent_span_gates.keys())
            .chain(
                self.inkling_brakes
                    .as_ref()
                    .into_iter()
                    .flat_map(|b| b.phase_brakes.keys()),
            )
            .map(|k| k.bank())
            .filter(|b| *b != portia_core::CartridgeBank::Base)
            .collect();
        if let Some(release) = &self.bank_release {
            out.extend(
                release
                    .routing
                    .steered_banks
                    .iter()
                    .copied()
                    .filter(|b| *b != portia_core::CartridgeBank::Base),
            );
            if let Some(shutters) = &release.recurrent_shutters {
                out.extend(
                    shutters
                        .probes
                        .iter()
                        .filter(|p| p.driver.is_some())
                        .map(|p| p.bank)
                        .filter(|b| *b != portia_core::CartridgeBank::Base),
                );
            }
        }
        out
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

    /// Verify bounds, non-overlapping slot intervals, finite weights, `vocab_patches`,
    /// `softcapped_swiglu`, `pass_scale`, and optional `bisimulation_receipt`.
    pub fn verify_schema_integrity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(false, false)
    }

    /// Verify schema integrity and additionally require at least one active compiled slot entry.
    pub fn verify_compiled_circuit_integrity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(true, false)
    }

    pub fn verify_schema_integrity_allowing_identity(&self) -> Result<(), V2CompilerError> {
        self.verify_schema_integrity_inner(false, true)
    }

    fn try_to_layer_manifest(&self) -> Option<WireCartridgeManifestJson> {
        let mut banks = BTreeMap::new();
        for (&bank_key, coords) in &self.banks {
            let mut layer_map = BTreeMap::new();
            for (&coord, entries) in coords {
                layer_map.insert(coord.as_layer_index()?, entries.clone());
            }
            banks.insert(bank_key, layer_map);
        }
        let mut permanent_static = BTreeMap::new();
        for (&coord, entries) in &self.permanent_static {
            permanent_static.insert(coord.as_layer_index()?, entries.clone());
        }
        Some(WireCartridgeManifestJson {
            header: self.header.clone(),
            model_id: self.model_id.clone(),
            checkpoint_compatibility: self.checkpoint_compatibility.clone(),
            provenance_record: self.provenance_record.clone(),
            compilation: self.compilation.clone(),
            placement_study: self.placement_study,
            placement_profile: self.placement_profile.clone(),
            base_intermediate_size: self.base_intermediate_size,
            widened_slots: self.widened_slots,
            pin_intents: self.pin_intents.clone(),
            native_slot_replacements: self.native_slot_replacements.clone(),
            banks,
            permanent_static,
            recurrent_span_gates: self.recurrent_span_gates.clone(),
            vocab_patches: self.vocab_patches.clone(),
            softcapped_swiglu: self.softcapped_swiglu,
            bank_release: self.bank_release.clone(),
            mode_grammars: self.mode_grammars.clone(),
            inkling_brakes: self.inkling_brakes.clone(),
            bisimulation_receipt: self.bisimulation_receipt.clone(),
        })
    }

    fn verify_schema_integrity_inner(
        &self,
        require_slots: bool,
        allow_receipt_without_slots: bool,
    ) -> Result<(), V2CompilerError> {
        if let Some(receipt) = &self.compilation {
            receipt.validate()?;
            if receipt.executable_sha256 != self.physical_executable_sha256()? {
                return Err(V2CompilerError::InvalidConfig { context: "CompilationReceipt", reason: "fit receipt does not cover these executable coefficients".into() });
            }
        }


        self.verify_physical_executable()?;
        self.verify_headwind_targets()?;
        self.verify_dynamic_bank_release()?;
        if let Some(receipt) = &self.placement_profile {
            receipt.validate().map_err(V2CompilerError::WireIntegrity)?;
            for leaf in &receipt.leaves {
                K::parse_canonical_wire_key(&leaf.chosen.to_wire_key())
                    .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
            }
        }
        let noun = K::COORD_NOUN;
        let declared_family = self.model_family()?;
        let is_qwen3 = declared_family.is_some_and(is_qwen3_manifest_family)
            || self
                .checkpoint_compatibility
                .as_ref()
                .is_some_and(|c| is_qwen3_manifest_family(c.canonical_model_family()));
        let is_inkling = declared_family
            .is_some_and(|s| ModelFamily::parse_flexible(s).is_ok_and(|f| f.is_inkling()))
            || self.checkpoint_compatibility.as_ref().is_some_and(|c| {
                ModelFamily::parse_flexible(c.canonical_model_family())
                    .is_ok_and(|f| f.is_inkling())
            });
        recurrent_span_gate::verify_recurrent_span_gates(
            &self.recurrent_span_gates,
            is_qwen3,
            is_inkling,
        )?;
        if let Some(compat) = &self.checkpoint_compatibility {
            compat
                .validate()
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        }
        if let Some(prov) = &self.provenance_record {
            if prov.artifact_kind() != ArtifactKind::CompiledCartridge {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "manifest provenance_record artifact_kind must be compiled_cartridge, got {}",
                    prov.artifact_kind().as_str()
                )));
            }
            prov.attestation()
                .validate()
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
            if let Some(compat) = &self.checkpoint_compatibility {
                let prov_compat = prov
                    .attestation()
                    .require_compatibility()
                    .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
                prov_compat
                    .verify_compatible_with(compat)
                    .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
                if let (Some(prov_git), Some(compat_git)) =
                    (prov_compat.git_tree_digest(), compat.git_tree_digest())
                {
                    if prov_git != compat_git {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "manifest provenance_record git_tree_digest ({prov_git}) mismatches checkpoint_compatibility ({compat_git})"
                        )));
                    }
                }
            }
        }
        if let Some(sc) = &self.softcapped_swiglu {
            sc.verify()?;
        }
        let grammar_only = self.bank_release.as_ref().is_some_and(|r| r.routing.steered_banks.is_empty())
            && self.compilation.as_ref().is_some_and(|r| r.mode == super::fitting::CompilationMode::ReleaseSealed
                && r.stages.len() == 1 && matches!(r.stages.values().next(), Some(super::fitting::FitDisposition::GrammarOnly { .. })))
            && self.widened_slots == 0 && self.permanent_static.is_empty() && self.recurrent_span_gates.is_empty() && self.bisimulation_receipt.is_none();
        let inkling_global = self.bank_release.as_ref().is_some_and(|r| r.routing.protocol == super::deployment::BankProtocol::InklingExo)
            && (!self.vocab_patches.is_empty() || self.inkling_brakes.is_some());
        if self.bank_release.as_ref().is_some_and(|r| r.routing.steered_banks.is_empty()) && !grammar_only && !inkling_global {
            return Err(V2CompilerError::WireIntegrity("a passthrough-only release requires the explicit grammar-only publication".into()));
        }
        let requires_no_widened_mlp = (!self.vocab_patches.is_empty()
            || !self.native_slot_replacements.is_empty()
            || self.inkling_brakes.is_some()
            || !self.pin_intents.is_empty()
            || !self.recurrent_span_gates.is_empty())
            && self.banks.is_empty()
            && self.permanent_static.is_empty();
        if self.base_intermediate_size == 0
            || self.widened_slots > MAX_WIDENED_SLOTS
            || (self.widened_slots == 0 && !requires_no_widened_mlp && !grammar_only)
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "widened_slots ({}) must be in 1..={MAX_WIDENED_SLOTS} (or 0 on manifests without widened MLP slots) and base_intermediate_size ({}) must be > 0",
                self.widened_slots, self.base_intermediate_size
            )));
        }
        let base_m = self.base_intermediate_size;
        let max_slot = base_m.checked_add(self.widened_slots).ok_or_else(|| {
            V2CompilerError::WireIntegrity("absolute slot interval overflows usize".into())
        })?;
        let mut inferred_d = match &self.inkling_brakes {
            Some(brakes) => {
                let checkpoint_family = self.checkpoint_compatibility.as_ref()
                    .map(CheckpointCompatibilityKey::canonical_model_family);
                if declared_family.or(checkpoint_family).is_none()
                    || [declared_family, checkpoint_family].into_iter().flatten()
                        .any(|s| !ModelFamily::parse_flexible(s).is_ok_and(|f| f.is_inkling()))
                {
                    return Err(V2CompilerError::WireIntegrity(
                        "native Inkling brakes require an Inkling model identity".into(),
                    ));
                }
                Some(brakes.verify(base_m)?)
            }
            None => None,
        };
        let mut static_by_coord: BTreeMap<K, BTreeSet<usize>> = BTreeMap::new();
        let mut total_slot_entries = 0usize;

        for (coord, entries) in &self.permanent_static {
            if entries.is_empty() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "permanent_static {noun} {coord} carries an empty slot entry list"
                )));
            }
            let used = static_by_coord.entry(*coord).or_default();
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
                            "overlapping permanent_static slot {s} on {noun} {coord}"
                        )));
                    }
                }
                total_slot_entries += 1;
            }
        }

        for (bank_key, coords) in &self.banks {
            if require_slots && coords.is_empty() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "bank {bank_key} carries an empty {noun} map"
                )));
            }
            for (coord, entries) in coords {
                if entries.is_empty() {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "bank {bank_key} {noun} {coord} carries an empty slot entry list"
                    )));
                }
                let mut used = BTreeSet::new();
                let st_slots = static_by_coord.get(coord);
                let base_st_slots = coord
                    .base_layer_coord()
                    .and_then(|base_coord| static_by_coord.get(&base_coord));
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
                            || base_st_slots.is_some_and(|st| st.contains(&s))
                        {
                            return Err(V2CompilerError::WireIntegrity(format!(
                                "slot {s} collision in bank {bank_key} {noun} {coord}"
                            )));
                        }
                    }
                    total_slot_entries += 1;
                }
            }
        }
        let mut edited_native = BTreeSet::new();
        for edit in &self.native_slot_replacements {
            let k = edit.slot_indices.len();
            if k == 0 || edit.gate_rows.is_empty() || !edit.gate_rows.len().is_multiple_of(k) {
                return Err(V2CompilerError::WireIntegrity(
                    "invalid native replacement width".into(),
                ));
            }
            let d = *inferred_d.get_or_insert(edit.gate_rows.len() / k);
            if edit.gate_rows.len() != k * d
                || edit.up_rows.len() != k * d
                || edit.down_cols.len() != k * d
                || edit
                    .slot_indices
                    .iter()
                    .any(|&j| j >= base_m || !edited_native.insert((edit.layer_index, j)))
                || edit
                    .gate_rows
                    .iter()
                    .chain(&edit.up_rows)
                    .chain(&edit.down_cols)
                    .any(|v| !v.is_finite())
            {
                return Err(V2CompilerError::WireIntegrity(
                    "invalid or duplicate native slot replacement".into(),
                ));
            }
        }
        if let Some(receipt) = &self.bisimulation_receipt {
            let entries = self
                .permanent_static
                .iter()
                .map(|(coord, rows)| (None, coord, rows))
                .chain(self.banks.iter().flat_map(|(&bank, coords)| {
                    coords
                        .iter()
                        .map(move |(coord, rows)| (Some(bank), coord, rows))
                }));
            let physical_pairs: BTreeSet<_> = entries
                .flat_map(|(bank, coord, rows)| {
                    rows.iter()
                        .filter(|e| e.slot_hi - e.slot_lo == 2)
                        .filter_map(move |e| {
                            coord
                                .as_layer_index()
                                .map(|layer| (bank, layer.get(), e.slot_lo))
                        })
                })
                .collect();
            let mut audited = BTreeSet::new();
            for audit in &receipt.margin_assists {
                let key = (audit.bank, audit.layer, audit.slot_lo);
                if !physical_pairs.contains(&key) || !audited.insert(key) {
                    return Err(V2CompilerError::WireIntegrity(
                        "margin assist needs its own mounted two-slot entry".into(),
                    ));
                }
            }
            if receipt.residual_source == super::ResidualSource::PhysicalStanceAudit
                && (audited.len() != total_slot_entries
                    || receipt.headwind_audits.iter().any(|a| a.target != crate::wire::HeadwindTarget::NativeProjection)
                    || receipt.headwind_audits.len() != self.native_slot_replacements.len())
            {
                return Err(V2CompilerError::WireIntegrity(
                    "physical stance receipt leaves executable edits unverified".into(),
                ));
            }
        }
        super::PinIntentSpec::slots_by_id(&self.pin_intents)?;
        for spec in &self.pin_intents {
            if inferred_d.is_none(){inferred_d=spec.physical_width();}
            spec.validate(inferred_d.unwrap_or_default())?;
            if let super::RailInitPolicy::FittedSemantic(fit)= &spec.rail_init {
                let receipt=self.compilation.as_ref().ok_or_else(|| V2CompilerError::WireIntegrity("semantic clipboard requires a signed fitter transaction".into()))?;
                fit.validate_receipt(receipt)?;
            }
        }
        let mut seen_vocab_ids = BTreeSet::new();
        for vp in &self.vocab_patches {
            vp.verify_integrity(&mut inferred_d, &mut seen_vocab_ids)?;
            if is_qwen3 {
                check_qwen3_vocab(vp)?;
            }
        }
        let receipt_requires_slots =
            self.bisimulation_receipt.is_some() && !allow_receipt_without_slots;
        if (require_slots || receipt_requires_slots)
            && !grammar_only
            && total_slot_entries == 0
            && self.native_slot_replacements.is_empty()
            && self.pin_intents.is_empty()
            && self.recurrent_span_gates.is_empty()
        {
            return Err(V2CompilerError::WireIntegrity(
                "manifest must contain at least one non-empty slot entry in permanent_static or banks"
                    .to_string(),
            ));
        }
        if let Some(rcpt) = &self.bisimulation_receipt {
            let acc = rcpt.compute_acceptance();
            if !acc.all_passed() {
                if !acc.leak_ok
                    && acc.forbidden_leak_ok
                    && acc.rows_ok
                    && acc.gates_ok
                    && acc.mode_decode_ok
                    && acc.organs_passed()
                {
                    if let Some(layer_manifest) = self.try_to_layer_manifest() {
                        return Err(V2CompilerError::LeakCeilingExceeded {
                            actual: rcpt.max_negative_swiglu_leak_l2,
                            ceiling: rcpt.leak_ceiling,
                            manifest: Box::new(layer_manifest),
                        });
                    }
                }
                return Err(V2CompilerError::WireIntegrity(format!(
                    "manifest carries a failing bisimulation_receipt (bisimulation_holds() == false): acc={acc:?} min_pos_g={:.4} max_neg_g={:.4} min_pos_cos={:.4} max_leak={:.6} ceil={:.6} pos_rows={} neg_rows={}",
                    rcpt.min_positive_gate_pre_silu,
                    rcpt.max_negative_gate_pre_silu,
                    rcpt.min_positive_chordal_cosine,
                    rcpt.max_negative_swiglu_leak_l2,
                    rcpt.leak_ceiling,
                    rcpt.positive_rows_checked,
                    rcpt.negative_rows_checked,
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ManifestCoordKey, WireCartridgeManifest, WireCartridgeManifestJson,
        WireSiteCartridgeManifestJson,
    };
    use crate::wire::WireSlotEntryJson;
    use portia_core::{CartridgeBank, LayerIndex, LoopSiteCoord, VisitIndex, WireBankKey};
    use std::collections::BTreeMap;
    use std::path::Path;

    fn sample_slot(slot_lo: usize) -> WireSlotEntryJson {
        WireSlotEntryJson {
            slot_lo,
            slot_hi: slot_lo + 1,
            w_gate: vec![vec![0.1_f32; 8]],
            w_up: vec![vec![0.2_f32; 8]],
            w_down: vec![vec![0.05_f32; 1]; 8],
            ..Default::default()
        }
    }

    #[test]
    fn router_fields_are_a_pair_at_decode_time() {
        let base = serde_json::to_value(sample_slot(32)).unwrap();
        assert!(base.get("pass_scale").is_none());
        let decoded: WireSlotEntryJson = serde_json::from_value(base.clone()).unwrap();
        assert_eq!(decoded.pass_scale, [1.0; 3]);
        let scales = [0.25, 0.5, 0.75];
        let explicit = serde_json::to_value(WireSlotEntryJson { pass_scale: scales, ..decoded }).unwrap();
        assert_eq!(serde_json::from_value::<WireSlotEntryJson>(explicit).unwrap().pass_scale, scales);
        let mut both = base.clone();
        for (key, value) in [("router_weights", serde_json::json!([[1.0]])),
                             ("router_biases", serde_json::json!([0.0]))] {
            let mut half = base.clone();
            half[key] = value.clone();
            assert!(serde_json::from_value::<WireSlotEntryJson>(half).unwrap_err()
                .to_string().contains("both router_weights and router_biases"));
            both[key] = value;
        }
        assert!(serde_json::from_value::<WireSlotEntryJson>(both).is_ok());
    }

    #[test]
    fn parametric_manifest_round_trips_byte_exact_and_enforces_base_layer_static_conflicts() {
        let mut layer_manifest: WireCartridgeManifest<LayerIndex> = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
            base_intermediate_size: 3584,
            widened_slots: 8,
            ..Default::default()
        };
        layer_manifest
            .permanent_static
            .insert(LayerIndex::new(17), vec![sample_slot(3584)]);
        layer_manifest
            .banks
            .entry(WireBankKey(CartridgeBank::OrientTrunk))
            .or_default()
            .insert(LayerIndex::new(22), vec![sample_slot(3585)]);

        let site_converted = WireSiteCartridgeManifestJson::from(&layer_manifest);
        let compact_layer = layer_manifest.to_json_compact().expect("layer compact");
        let compact_site = site_converted.to_json_compact().expect("site compact");
        assert_eq!(compact_layer, compact_site);
        assert_eq!(
            WireCartridgeManifestJson::from_json_str(&compact_layer).expect("parse layer"),
            layer_manifest
        );
        assert_eq!(
            WireSiteCartridgeManifestJson::from_json_str(&compact_site).expect("parse site"),
            site_converted
        );

        // `visit > 0` ("17@2") bank slot colliding with `permanent_static` on base layer "17" fails closed.
        let mut colliding_site = site_converted.clone();
        colliding_site
            .banks
            .entry(WireBankKey(CartridgeBank::OrientTrunk))
            .or_default()
            .insert(
                LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)),
                vec![sample_slot(3584)],
            );
        assert!(colliding_site.verify_schema_integrity().is_err());

        // Non-overlapping slot on "17@2" succeeds and rejects "17@0" on wire parse.
        let mut valid_site = site_converted;
        valid_site
            .banks
            .entry(WireBankKey(CartridgeBank::OrientTrunk))
            .or_default()
            .insert(
                LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)),
                vec![sample_slot(3586)],
            );
        let site_json = valid_site.to_json_compact().expect("serialize valid_site");
        assert!(site_json.contains("\"17@2\""));
        assert_eq!(
            WireSiteCartridgeManifestJson::from_json_str(&site_json).expect("round-trip site"),
            valid_site
        );
        assert!(WireCartridgeManifestJson::from_json_str(&site_json).is_err());
        assert!(
            LoopSiteCoord::parse_canonical_wire_key("17@0").is_err()
                && WireSiteCartridgeManifestJson::from_json_str(
                    &site_json.replace("\"17@2\"", "\"17@0\"")
                )
                .is_err()
        );

        // Shipped v3 0.8B manifest round-trips byte-identically across both type aliases.
        let shipped_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../artifacts/portia_v3_unified_cartridge_08b_base.json");
        let raw = std::fs::read_to_string(&shipped_path).expect("read shipped 08b manifest");
        let parsed_l = WireCartridgeManifestJson::from_json_str(&raw).expect("parse layer 08b");
        let parsed_s = WireSiteCartridgeManifestJson::from_json_str(&raw).expect("parse site 08b");
        assert_eq!(
            parsed_l.to_json_compact().expect("compact l"),
            parsed_s.to_json_compact().expect("compact s")
        );
        assert_eq!(WireSiteCartridgeManifestJson::from(&parsed_l), parsed_s);
        let _: BTreeMap<WireBankKey, BTreeMap<LayerIndex, Vec<WireSlotEntryJson>>> = parsed_l.banks;
    }

    #[test]
    fn manifest_provenance_crosscheck_and_routed_slot_dense_eval_guard() {
        use portia_core::{
            ArtifactKind, ArtifactProvenanceRecord, CheckpointCompatibilityKey, ComputeDtype,
            ProvenanceAttestation,
        };

        let compat_a = CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B-Base",
            &"a".repeat(64),
            &"b".repeat(64),
            ComputeDtype::Bfloat16,
            Some("c".repeat(64)),
        )
        .expect("compat_a");
        let compat_b = CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B-Base",
            &"d".repeat(64),
            &"b".repeat(64),
            ComputeDtype::Bfloat16,
            Some("c".repeat(64)),
        )
        .expect("compat_b");

        let prov_ok = ArtifactProvenanceRecord::new(
            ArtifactKind::CompiledCartridge,
            Some(&"e".repeat(64)),
            ProvenanceAttestation::RecordedAtRun {
                recorded_at_utc: "2026-11-25T00:00:00Z".to_string(),
                compatibility: compat_a.clone(),
                runtime_bindings: BTreeMap::new(),
            },
        )
        .expect("prov_ok");

        // [control]: matching CompiledCartridge provenance + checkpoint_compatibility succeeds.
        let mut manifest_ok = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
            checkpoint_compatibility: Some(compat_a.clone()),
            provenance_record: Some(prov_ok.clone()),
            base_intermediate_size: 3584,
            widened_slots: 8,
            ..Default::default()
        };
        manifest_ok
            .permanent_static
            .insert(LayerIndex::new(22), vec![sample_slot(3584)]);
        assert!(manifest_ok.verify_schema_integrity().is_ok());

        // [witness 1]: wrong ArtifactKind (ActivationCapture instead of CompiledCartridge) fails closed.
        let prov_wrong_kind = ArtifactProvenanceRecord::new(
            ArtifactKind::ActivationCapture,
            None,
            ProvenanceAttestation::RecordedAtRun {
                recorded_at_utc: "2026-11-25T00:00:00Z".to_string(),
                compatibility: compat_a.clone(),
                runtime_bindings: BTreeMap::new(),
            },
        )
        .expect("prov_wrong_kind");
        let mut bad_kind = manifest_ok.clone();
        bad_kind.provenance_record = Some(prov_wrong_kind);
        assert!(bad_kind.verify_schema_integrity().is_err());

        // [witness 2]: provenance_record compatibility disagrees with checkpoint_compatibility.
        let mut mismatch_compat = manifest_ok.clone();
        mismatch_compat.checkpoint_compatibility = Some(compat_b);
        assert!(mismatch_compat.verify_schema_integrity().is_err());

        // [control] vs [witness]: dense slot evaluates cleanly; routed MoE slot fails closed in dense eval.
        let dense_slot = sample_slot(3584);
        let x = [0.25_f64; 8];
        assert!(dense_slot.eval_gates_acts_and_delta_h(&x).is_ok());
        assert!(dense_slot.eval_delta_h(&x).is_ok());

        let mut routed_slot = dense_slot;
        routed_slot.router_weights = Some(vec![vec![0.1_f32; 8]]);
        routed_slot.router_biases = Some(vec![-1.5_f32]);
        assert!(routed_slot.verify_dimensions(8).is_ok());
        assert!(routed_slot.eval_gates_acts_and_delta_h(&x).is_err());
        assert!(routed_slot.eval_delta_h(&x).is_err());
    }

    #[test]
    fn qwen3_vocab_patches_allow_below_151936_and_reject_fim_ids_151659_to_151664() {
        use crate::wire::WireVocabChannelPatchJson;

        let mk_patch = |id: u32| WireVocabChannelPatchJson {
            label: format!("tok_{id}"),
            token_id: id,
            token_str: format!("<|tok_{id}|>"),
            donor_token_id: 42,
            embed_row: vec![0.125_f32; 8],
            unembed_row: None,
        };

        let qwen3_ok = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".to_string()),
            base_intermediate_size: 3072,
            widened_slots: 0,
            vocab_patches: vec![
                mk_patch(151_657),
                mk_patch(151_658),
                mk_patch(151_665),
                mk_patch(151_666),
                mk_patch(151_935),
            ],
            ..Default::default()
        };
        assert!(qwen3_ok.verify_schema_integrity().is_ok());

        for fim_id in 151_659_u32..=151_664_u32 {
            let mut bad_fim = qwen3_ok.clone();
            bad_fim.vocab_patches = vec![mk_patch(fim_id)];
            assert!(
                bad_fim.verify_schema_integrity().is_err(),
                "FIM id {fim_id} must fail closed on Qwen3"
            );
        }

        let mut bad_oob = qwen3_ok.clone();
        bad_oob.vocab_patches = vec![mk_patch(151_936)];
        assert!(bad_oob.verify_schema_integrity().is_err());

        // Non-Qwen3 (Qwen3.5 & Inkling) is unaffected by Qwen3's 151_936 / FIM ceiling.
        let mut qwen35_ok = qwen3_ok;
        qwen35_ok.model_id = Some("Qwen/Qwen3.5-0.8B-Base".to_string());
        qwen35_ok.vocab_patches = vec![mk_patch(151_660), mk_patch(180_000)];
        assert!(qwen35_ok.verify_schema_integrity().is_ok());
    }

    #[test]
    fn pure_k1_recurrent_span_gate_manifest_reports_effective_steered_banks_without_widened_slots() {
        use crate::wire::{WireDeltaNetHeadGateBiasJson, WireRecurrentSpanGateJson};
        use std::collections::BTreeSet;

        let mut gate = WireRecurrentSpanGateJson::default();
        gate.layers.insert(
            LayerIndex::new(0),
            WireDeltaNetHeadGateBiasJson {
                in_proj_a_bias: vec![-6.0_f32; 16],
                in_proj_b_bias: vec![-4.0_f32; 16],
            },
        );
        let mut manifest = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
            base_intermediate_size: 3584,
            widened_slots: 0,
            ..Default::default()
        };
        manifest
            .recurrent_span_gates
            .insert(WireBankKey(CartridgeBank::ThinkingStance), gate);

        assert!(manifest.banks.is_empty());
        assert!(manifest.verify_schema_integrity().is_ok());
        assert!(manifest.verify_compiled_circuit_integrity().is_ok());
        assert_eq!(
            manifest.effective_steered_banks(),
            BTreeSet::from([CartridgeBank::ThinkingStance])
        );
    }
}
