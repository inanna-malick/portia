//! Input validation, sidecar hydration, and mutability-scoped obligation preparation
//! (`cartridge_compile::prepare::obligations`).

use super::sources::{is_orient_trunk, ObligationSource, TargetSource};
use crate::cartridge_compile::{
    BackgroundActivationsSpec, CaptureSource, CompileCartridgeInputSpec, CompileSessionMutability,
    PipeSlotObligationSpec, TargetReadoutPolicy, TensorPipeCaptureResponse,
    DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
use crate::wire::{canonical_mode_readout_vector, TOTAL_RESERVED_SLOTS};
use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, Mode, MountPolicy, WireBankKey};
use std::collections::BTreeMap;
use std::path::Path;

/// Minimum trunk widening (`base_intermediate_size / hidden_dim`) of the shipped `Qwen3.5` MLP tables.
const DEFAULT_TRUNK_WIDENING: usize = 2;

pub(crate) struct PreparedCompileSpec {
    pub placement_profile: Option<crate::ir::PlacementProfileReceipt>,
    pub capture_sha256: String,
    pub capture: TensorPipeCaptureResponse,
    pub hidden_dim: usize,
    pub model_family: String,
    pub checkpoint_revision: Option<String>,
    pub base_inter: usize,
    pub widened_slots: usize,
    pub targets: TargetSource,
    pub background_activations: Option<BackgroundActivationsSpec>,
    pub required_payload_modes: Vec<Mode>,
    pub obligations: Vec<PipeSlotObligationSpec>,
    pub capture_source: CaptureSource,
    pub obligation_source: ObligationSource,
    pub active_modes: Vec<Mode>,
}

fn checked_mode_target(map: &BTreeMap<Mode, Vec<f64>>, mode: Mode, d: usize) -> Result<Option<&Vec<f64>>> {
    let Some(v) = map.get(&mode) else {
        return Ok(None);
    };
    if v.len() != d {
        bail!(
            "mode_target_vectors[{:?}] length ({}) does not match hidden_dim ({d})",
            mode.as_str(),
            v.len()
        );
    }
    Ok(Some(v))
}

impl CompileCartridgeInputSpec {
    /// Read a capture without an embedded domain plan.
    pub fn read(input_json: &Path) -> Result<Self> {
        Self::read_with_plan_validator(input_json, Self::reject_embedded_plan)
    }

    pub(crate) fn reject_embedded_plan(_: &serde_json::value::RawValue, _: &Self) -> Result<()> {
        bail!("embedded lowered_circuit_plan requires an explicit domain plan validator")
    }

    /// Check structural and domain invariants without altering the metadata used for provenance.
    pub fn read_with_plan_validator(
        input_json: &Path,
        validate_plan: impl FnOnce(&serde_json::value::RawValue, &Self) -> Result<()>,
    ) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct PlanHeader<'a> {
            schema_version: Option<&'a str>,
            causal_stage_count: Option<usize>,
        }

        let spec = Self::read_json(input_json)?;
        if let Some(raw) = &spec.lowered_circuit_plan {
            let header: PlanHeader = serde_json::from_str(raw.get())
                .with_context(|| format!("invalid lowered_circuit_plan header in {input_json:?}"))?;
            // A v2 envelope carries stages in its domain plan. Its owner validates that plan below.
            if header.schema_version != Some(crate::ir::CIRCUIT_PLAN_V2_SCHEMA_VERSION)
                && header.causal_stage_count.unwrap_or(0) == 0
            {
                bail!("lowered_circuit_plan.causal_stage_count must be positive in {input_json:?}");
            }
            validate_plan(raw, &spec).with_context(|| format!("invalid lowered_circuit_plan in {input_json:?}"))?;
        }
        Ok(spec)
    }

    fn read_json(input_json: &Path) -> Result<Self> {
        let file =
            std::fs::File::open(input_json).with_context(|| format!("failed to open {input_json:?}"))?;
        let len = file
            .metadata()
            .with_context(|| format!("failed to stat {input_json:?}"))?
            .len();
        if len > 0 {
            // SAFETY: `file` is a read-only local JSON capture input; `from_slice` finishes borrowing
            // `mmap` strictly before returning from this stack frame, avoiding a 200+ MB heap `String` copy.
            if let Ok(mmap) = unsafe { memmap2::MmapOptions::new().map(&file) } {
                return serde_json::from_slice(&mmap)
                    .with_context(|| format!("failed to parse {input_json:?}"));
            }
        }
        drop(file);
        let raw_bytes =
            std::fs::read(input_json).with_context(|| format!("failed to read {input_json:?}"))?;
        serde_json::from_slice(&raw_bytes).with_context(|| format!("failed to parse {input_json:?}"))
    }
}

pub(crate) fn prepare_compile_inputs(
    mut spec: CompileCartridgeInputSpec,
    input_json: &Path,
    mutability: CompileSessionMutability,
    cli_target_policy: TargetReadoutPolicy,
) -> Result<PreparedCompileSpec> {
    super::sidecar_hydration::hydrate_sql_sidecar_if_present(&mut spec, input_json)?;
    let capture_sha256 = super::sidecar_hydration::compute_canonical_capture_sha256(&mut spec)?;

    let active_modes = mutability.active_modes();

    let d = TensorPipeCaptureResponse::infer_layer_width(&spec.activations)?;
    super::sidecar_hydration::validate_hydrated_capture_dimensions(&spec, d, input_json)?;
    let def = DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE;
    if spec.base_intermediate_size.is_none() && def < DEFAULT_TRUNK_WIDENING * d {
        bail!(
            "capture hidden_dim {d} omits `base_intermediate_size`; the Qwen3.5-0.8B default {def}              is not >= {DEFAULT_TRUNK_WIDENING} x {d} — pass the real MLP width explicitly"
        );
    }
    let base_inter = spec.base_intermediate_size.unwrap_or(def);

    let target_policy = if cli_target_policy.allows_synthetic() || spec.allow_synthetic_fixture_targets {
        TargetReadoutPolicy::AllowSyntheticFixtures
    } else {
        TargetReadoutPolicy::ProductionCheckpointOnly
    };
    let obligation_source = ObligationSource::classify(&spec, input_json)?;
    let targets = TargetSource::resolve(&spec, target_policy, input_json)?;
    let raw_obs = spec.obligations.take().unwrap_or_default();

    let mut obligations = Vec::with_capacity(raw_obs.len());
    for mut ob in raw_obs {
        let mp = ob.mount.policy();
        match mp {
            MountPolicy::DynamicBank(CartridgeBank::ModePayload(m) | CartridgeBank::ModePlan(m)) => {
                if !active_modes.contains(&m) {
                    continue;
                }
            }
            MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) => {
                if ob.expected_mode.is_some_and(|m| !active_modes.contains(&m)) {
                    continue;
                }
            }
            MountPolicy::PermanentStatic
            | MountPolicy::DynamicBank(
                CartridgeBank::Base
                | CartridgeBank::ExoRole(_)
                | CartridgeBank::ExoPlan(_)
                | CartridgeBank::ExoPayload(_)
                | CartridgeBank::PrefillSegment(_),
            ) => {}
        }
        if let Some(ref contrast) = ob.readout_contrast {
            let g = targets.geometry().ok_or_else(|| {
                anyhow::anyhow!(
                    "obligation {} readout_contrast requires compiler_weight_geometry",
                    ob.obligation_id
                )
            })?;
            ob.v_target = g.derive_safe_token_readout_vector(contrast)?;
        } else if is_orient_trunk(mp) {
            if let (Some(mode), Some(map)) = (ob.expected_mode, targets.mode_targets()) {
                if ob.v_target.is_empty() || targets.overrides_present() {
                    if let Some(v_ov) = checked_mode_target(map, mode, d)? {
                        ob.v_target = v_ov.clone();
                    }
                }
            } else if ob.v_target.is_empty() && matches!(targets, TargetSource::SyntheticFixture) {
                if let Some(mode) = ob.expected_mode {
                    ob.v_target = canonical_mode_readout_vector(mode, d)?;
                }
            }
        }
        obligations.push(ob);
    }
    let (obligations, placement_profile) = super::super::input_specs::margin_assist::expand(obligations, d)?;
    if obligations.is_empty() {
        bail!("no active obligations remain after active_modes={active_modes:?} filtering");
    }
    let required_payload_modes: Vec<Mode> = spec
        .required_payload_modes
        .into_iter()
        .filter(|m| active_modes.contains(m))
        .collect();

    let capture = TensorPipeCaptureResponse {
        status: spec.status,
        activations: spec.activations,
        residuals: spec.residuals,
    };
    validate_mount_scopes_and_payload_coverage(
        &capture,
        &spec.capture_row_banks,
        &required_payload_modes,
        &obligations,
    )?;
    if !required_payload_modes.is_empty() && !targets.supports_readout_contrast() {
        bail!("required payload banks need compiler_weight_geometry");
    }

    Ok(PreparedCompileSpec {
        placement_profile,
        capture_sha256,
        capture,
        hidden_dim: d,
        model_family: spec
            .model_family
            .unwrap_or_else(|| "Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: spec.checkpoint_revision,
        base_inter,
        widened_slots: spec.widened_slots.unwrap_or(TOTAL_RESERVED_SLOTS),
        targets,
        background_activations: spec.background_activations,
        required_payload_modes,
        obligations,
        capture_source: CaptureSource::InputJson,
        obligation_source,
        active_modes,
    })
}

fn validate_mount_scopes_and_payload_coverage(
    capture: &TensorPipeCaptureResponse,
    capture_row_banks: &[WireBankKey],
    required_payload_modes: &[Mode],
    obligations: &[PipeSlotObligationSpec],
) -> Result<()> {
    if !capture_row_banks.is_empty() {
        if capture
            .activations
            .values()
            .any(|rows| rows.len() != capture_row_banks.len())
        {
            bail!("capture_row_banks length must match captured rows at every layer");
        }
        for ob in obligations {
            let mp = ob.mount.policy();
            if matches!(mp, MountPolicy::PermanentStatic) {
                continue;
            }
            for idx in ob
                .positive_prompt_indices
                .iter()
                .chain(&ob.negative_prompt_indices)
                .chain(&ob.background_prompt_indices)
                .chain(
                    ob.readout_contrast
                        .iter()
                        .flat_map(|c| c.competitor_by_row.keys()),
                )
            {
                let allowed = match mp {
                    MountPolicy::DynamicBank(CartridgeBank::PrefillSegment(seg)) => {
                        match capture_row_banks.get(*idx) {
                            Some(WireBankKey(CartridgeBank::Base)) => true,
                            Some(WireBankKey(CartridgeBank::PrefillSegment(actual))) => *actual == seg,
                            Some(WireBankKey(_)) | None => false,
                        }
                    }
                    MountPolicy::DynamicBank(bank) => capture_row_banks.get(*idx) == Some(&WireBankKey(bank)),
                    MountPolicy::PermanentStatic => true,
                };
                if !allowed {
                    bail!(
                        "obligation {} row {idx} lies outside its declared mount scope {}",
                        ob.obligation_id,
                        ob.mount.wire_key()
                    );
                }
            }
        }
    }
    for &req_mode in required_payload_modes {
        let bank = CartridgeBank::ModePayload(req_mode).wire_key();
        if !obligations.iter().any(|ob| {
            ob.mount.is_bank(bank)
                && ob.readout_contrast.is_some()
                && !ob.positive_prompt_indices.is_empty()
                && (!ob.negative_prompt_indices.is_empty() || !ob.background_prompt_indices.is_empty())
        }) {
            bail!(
                "required payload bank {bank} is missing a natural-token obligation with positive and negative coverage"
            );
        }
    }
    Ok(())
}
