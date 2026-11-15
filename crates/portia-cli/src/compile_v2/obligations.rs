//! Input validation and `RegimeExpr` schema governance specialization for
//! `portia-cli compile` (`compile_v2::obligations`).

use crate::compile::{
    specialize_regime_and_columns_with_governance, BackgroundActivationsSpec, CaptureSource,
    CompileCartridgeInputSpec, PipeSlotObligationSpec, RegimeSource, SchemaGovernanceColumns,
    SpecializedRegimeSummary, TargetReadoutPolicy, TensorPipeCaptureResponse,
    DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
use crate::compile_v2::derive_bindings::{checked_mode_target, derive_obligations_from_bindings};
use crate::compile_v2::sources::{is_orient_trunk, ObligationSource, TargetSource};
use anyhow::{bail, Context, Result};
use portia_compiler::wire::TOTAL_RESERVED_SLOTS;
use portia_core::pocket_dsl::{GuardedModeRule, GuardedRuleStateBinding, RegimeExpr};
use portia_core::{CartridgeBank, Mode, MountPolicy, WireBankKey};
use portia_sql::SessionMutability;
use std::path::Path;

/// Minimum trunk widening (`base_intermediate_size / hidden_dim`) of the shipped `Qwen3.5` MLP
/// tables; the `0.8B` default is only meaningful for captures narrower than this band.
const DEFAULT_TRUNK_WIDENING: usize = 2;

pub(crate) struct PreparedV2CompileSpec {
    pub raw_json: String,
    pub capture: TensorPipeCaptureResponse,
    pub target_policy: TargetReadoutPolicy,
    pub hidden_dim: usize,
    pub model_family: String,
    pub checkpoint_revision: Option<String>,
    pub base_inter: usize,
    pub widened_slots: usize,
    pub targets: TargetSource,
    pub background_activations: Option<BackgroundActivationsSpec>,
    pub required_payload_modes: Vec<Mode>,
    pub obligations: Vec<PipeSlotObligationSpec>,
    pub regime_source: RegimeSource,
    pub capture_source: CaptureSource,
    pub obligation_source: ObligationSource,
    pub matched_steward_columns: Vec<String>,
    pub matched_lock_columns: Vec<String>,
    pub active_modes: Vec<Mode>,
    pub guarded_rules: Vec<GuardedModeRule>,
    pub rule_state_bindings: Vec<GuardedRuleStateBinding>,
    #[allow(dead_code)]
    pub specialized_regime: RegimeExpr,
}

pub(crate) fn prepare_v2_compile_inputs(
    input_json: &Path,
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    governance: &SchemaGovernanceColumns,
    cli_target_policy: TargetReadoutPolicy,
) -> Result<PreparedV2CompileSpec> {
    let raw_json = std::fs::read_to_string(input_json)
        .with_context(|| format!("failed to read {input_json:?}"))?;
    let spec: CompileCartridgeInputSpec = serde_json::from_str(&raw_json)
        .with_context(|| format!("failed to parse {input_json:?}"))?;

    let mut eff_gov = governance.clone();
    for c in &spec.steward_columns {
        if !eff_gov.steward_columns.contains(c) {
            eff_gov.steward_columns.push(c.clone());
        }
    }
    for c in &spec.lock_columns {
        if !eff_gov.lock_columns.contains(c) {
            eff_gov.lock_columns.push(c.clone());
        }
    }
    eff_gov.schema_disclosed |= spec.schema_disclosed;

    let SpecializedRegimeSummary {
        specialized_regime,
        active_modes,
        guarded_rules,
        matched_steward_columns,
        matched_lock_columns,
        regime_source,
    } = specialize_regime_and_columns_with_governance(db, regime_json, mutability, &eff_gov)?;

    let capture = TensorPipeCaptureResponse {
        status: spec.status,
        activations: spec.activations.clone(),
        residuals: spec.residuals.clone(),
    };

    let d = capture.infer_hidden_dim()?;
    // The `Qwen3.5` MLP tables widen the trunk by `>= 2x` (`3584 / 1024 = 3.5`): a capture that
    // omits `base_intermediate_size` must not silently inherit the `0.8B` default, or `3584 + rel`
    // slot indices land on a `d = 2048` / `2560` trunk that only the exporter catches.
    let def = DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE;
    if spec.base_intermediate_size.is_none() && def < DEFAULT_TRUNK_WIDENING * d {
        bail!(
            "capture hidden_dim {d} omits `base_intermediate_size`; the Qwen3.5-0.8B default {def} \
             is not >= {DEFAULT_TRUNK_WIDENING} x {d} — pass the real MLP width explicitly"
        );
    }
    let base_inter = spec.base_intermediate_size.unwrap_or(def);
    let first_layer_idx = capture
        .activations
        .keys()
        .copied()
        .max()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "capture {input_json:?} carries no layer entry in `activations`; cannot infer the calibration layer"
            )
        })?;
    let first_layer = first_layer_idx.get();
    let num_rows = capture
        .activations
        .get(&first_layer_idx)
        .map_or(0, Vec::len);

    let target_policy =
        if cli_target_policy.allows_synthetic() || spec.allow_synthetic_fixture_targets {
            TargetReadoutPolicy::AllowSyntheticFixtures
        } else {
            TargetReadoutPolicy::ProductionCheckpointOnly
        };
    let obligation_source = ObligationSource::classify(&spec, regime_json, input_json)?;
    let targets = TargetSource::resolve(&spec, target_policy, input_json)?;

    let rule_state_bindings = match spec.row_states {
        Some(states) => {
            if states.len() != num_rows {
                bail!(
                    "`row_states` length ({}) != captured row count ({num_rows}) at layer {first_layer}",
                    states.len()
                );
            }
            specialized_regime.bind_capture_row_states(&states)
        }
        None => Vec::new(),
    };

    let raw_obs = match obligation_source {
        ObligationSource::ReboundFromRowStates => {
            let mut rebound = derive_obligations_from_bindings(
                d,
                first_layer,
                &active_modes,
                &rule_state_bindings,
                targets.mode_targets(),
                spec.payload_target_vectors.as_ref(),
                target_policy,
            )?;
            // The rebound pass owns `OrientTrunk`; keep every other pre-baked obligation as-is.
            crate::compile_v2::sources::retain_non_orient_trunk(&mut rebound);
            for ob in spec.obligations.clone().unwrap_or_default() {
                if !is_orient_trunk(ob.mount.policy()) {
                    rebound.push(ob);
                }
            }
            rebound
        }
        ObligationSource::Explicit => spec.obligations.clone().unwrap_or_default(),
        ObligationSource::DerivedFromRowStates => derive_obligations_from_bindings(
            d,
            first_layer,
            &active_modes,
            &rule_state_bindings,
            targets.mode_targets(),
            spec.payload_target_vectors.as_ref(),
            target_policy,
        )?,
    };

    let mut obligations = Vec::with_capacity(raw_obs.len());
    for mut ob in raw_obs {
        let mp = ob.mount.policy();
        if let MountPolicy::DynamicBank(CartridgeBank::ModePayload(m)) = mp {
            if !active_modes.contains(&m) {
                if obligation_source.is_preexisting() {
                    bail!(
                        "Obligation {:?} targets {} which is excluded by specialized active_modes {active_modes:?}",
                        ob.obligation_id,
                        ob.mount.wire_key()
                    );
                }
                continue;
            }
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
            }
        }
        obligations.push(ob);
    }

    validate_mount_scopes_and_payload_coverage(
        &capture,
        &spec.capture_row_banks,
        &spec.required_payload_modes,
        &obligations,
    )?;
    if !spec.required_payload_modes.is_empty() && !targets.supports_readout_contrast() {
        bail!("required payload banks need compiler_weight_geometry");
    }

    Ok(PreparedV2CompileSpec {
        raw_json,
        capture,
        target_policy,
        hidden_dim: d,
        model_family: spec
            .model_family
            .unwrap_or_else(|| "Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: spec.checkpoint_revision,
        base_inter,
        widened_slots: spec.widened_slots.unwrap_or(TOTAL_RESERVED_SLOTS),
        targets,
        background_activations: spec.background_activations,
        required_payload_modes: spec.required_payload_modes,
        obligations,
        regime_source,
        capture_source: CaptureSource::InputJson,
        obligation_source,
        matched_steward_columns,
        matched_lock_columns,
        active_modes,
        guarded_rules,
        rule_state_bindings,
        specialized_regime,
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
            let expected_bank = match mp {
                MountPolicy::DynamicBank(CartridgeBank::ModePlan(mode)) => {
                    Some(WireBankKey(CartridgeBank::ModePayload(mode)))
                }
                MountPolicy::DynamicBank(CartridgeBank::PrefillSegment(_)) => {
                    Some(WireBankKey(CartridgeBank::Base))
                }
                MountPolicy::DynamicBank(bank) => Some(WireBankKey(bank)),
                MountPolicy::PermanentStatic => None,
            };
            if let Some(exp) = expected_bank {
                for idx in ob
                    .positive_prompt_indices
                    .iter()
                    .chain(&ob.negative_prompt_indices)
                    .chain(&ob.background_prompt_indices)
                {
                    if capture_row_banks.get(*idx) != Some(&exp) {
                        bail!(
                            "obligation {} row {idx} lies outside its declared mount scope {}",
                            ob.obligation_id,
                            ob.mount.wire_key()
                        );
                    }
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
                && (!ob.negative_prompt_indices.is_empty()
                    || !ob.background_prompt_indices.is_empty())
        }) {
            bail!(
                "required payload bank {bank} is missing a natural-token obligation with positive and negative coverage"
            );
        }
    }
    Ok(())
}
