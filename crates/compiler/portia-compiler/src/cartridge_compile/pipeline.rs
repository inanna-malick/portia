//! End-to-end cartridge compilation pipeline (`prepare -> elaborate -> lowering::compile_circuit -> bisimulation`)
//! (`cartridge_compile::pipeline`).

use super::{
    elaborate, prepare, verify_wire_cartridge_bisimulation, CompileCartridgeInputSpec, CompileProvenanceReceipt,
    CompileSessionMutability, PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy,
};
use crate::ir::regalloc::AllocatedWireLeaf;
use crate::lowering::compile_circuit;
use crate::numerics::normalize_unit_vec;
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson};
use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, MountPolicy, SpanGrammarSource};
use std::collections::BTreeMap;
use std::path::Path;

/// Read the capture, validate its embedded plan and realize the native leaves in memory.
/// Relative sidecars resolve beside the input. The receipt hashes the validated capture
/// and its hydrated matrices. Publication belongs to the fitting pipeline.
pub fn realize_native_leaves(
    input_json: &Path,
    mutability: CompileSessionMutability,
    target_policy: TargetReadoutPolicy,
    validate_plan: impl FnOnce(&serde_json::value::RawValue, &CompileCartridgeInputSpec) -> Result<()>,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    let spec = CompileCartridgeInputSpec::read_with_plan_validator(input_json, validate_plan)?;
    let gaps = spec.capture_scope.as_ref().map_or(&[][..], |scope| scope.reasons.as_slice());
    if !gaps.is_empty() {
        anyhow::bail!("targeted diagnostic capture lacks required calibration coverage: {}", gaps.join("; "));
    }
    anyhow::ensure!(
        spec.status != super::CaptureStatus::DiagnosticActivations,
        "targeted diagnostic capture lacks the required calibration coverage"
    );
    let prep = prepare::prepare_compile_inputs(spec, input_json, mutability, target_policy)?;

    let mut elaborated = elaborate::elaborate_circuit_and_geometry(&prep)?;
    elaborated.registry.selected_placement=prep.placement_profile.clone();
    let compiled = compile_circuit(&elaborated.circuit, &elaborated.registry, &elaborated.geom)
        .context("portia-compiler compile_circuit failed")?;

    let compiler_rcpt = compiled
        .manifest
        .bisimulation_receipt
        .as_ref()
        .context("portia-compiler emitted no bisimulation_receipt")?;
    if !compiler_rcpt.bisimulation_holds() {
        bail!(
            "portia-compiler strict prototype audit failed (bisimulation_holds=false):              min_pos_gate={:.3} (>= 0.5), max_neg_gate={:.3} (<= -7.95),              min_pos_chordal_cosine={:.4} (>= 0.5), positive_rows={}, negative_rows={}",
            compiler_rcpt.min_positive_gate_pre_silu,
            compiler_rcpt.max_negative_gate_pre_silu,
            compiler_rcpt.min_positive_chordal_cosine,
            compiler_rcpt.positive_rows_checked,
            compiler_rcpt.negative_rows_checked,
        );
    }

    let resolved_target_dirs = compiled.resolved_target_dirs;
    let mut cartridge = compiled.manifest;
    // Schema-agnostic dynamic cartridges pair with a turn-time `PayloadGrammarAutomaton`
    // (`SpanGrammarSource::TurnStatefulAutomaton`, e.g. `EpistemicSqlGrammarCartridge`) so the
    // compiled weight manifest works across arbitrary databases without embedding one static schema.
    if !SpanGrammarSource::TurnStatefulAutomaton.embeds_in_manifest() {
        cartridge.mode_grammars = BTreeMap::new();
    }
    cartridge.header = Some(WireCartridgeHeader {
        model_family: prep.model_family.clone(),
        checkpoint_revision: prep.checkpoint_revision.clone(),
        capture_sha256: Some(prep.capture_sha256.clone()),
    });
    cartridge.model_id = Some(prep.model_family.clone());
    cartridge
        .verify_schema_integrity()
        .context("WireCartridgeManifestJson failed verify_schema_integrity()")?;

    let bisim_obligations = bisimulation_obligations_from_compile(
        &prep,
        &mut elaborated,
        &compiled.allocated,
        &resolved_target_dirs,
        &cartridge,
    )?;
    let bisim_receipt =
        verify_wire_cartridge_bisimulation(&cartridge, &prep.capture, &bisim_obligations)
            .context("WireCartridgeManifestJson failed verify_wire_cartridge_bisimulation()")?;
    if !bisim_receipt.bisimulation_holds() {
        bail!("bisimulation_receipt reported bisimulation_holds=false");
    }
    cartridge.bisimulation_receipt = Some(bisim_receipt.clone());

    for &mode in &prep.required_payload_modes {
        let bank = portia_core::WireBankKey(CartridgeBank::ModePayload(mode));
        let has_exec = cartridge.banks.get(&bank).is_some_and(|layers| {
            layers.values().flatten().any(|e| {
                [&e.w_gate, &e.w_up, &e.w_down]
                    .iter()
                    .all(|m| m.iter().flatten().any(|v| v.is_finite() && *v != 0.0))
            })
        });
        if !has_exec {
            bail!("required payload bank {bank} has no nonzero verified slots");
        }
    }

    let provenance = CompileProvenanceReceipt {
        capture_source: prep.capture_source,
        obligation_source: prep.obligation_source,
        hidden_dim: prep.hidden_dim,
        read_only: mutability.is_read_only(),
        active_modes: prep.active_modes,
        bisim: bisim_receipt,
    };

    Ok((cartridge, provenance))
}

pub(crate) fn bisimulation_obligations_from_compile(
    prep: &prepare::PreparedCompileSpec,
    elaborated: &mut elaborate::ElaboratedCircuitInputs,
    allocated: &[AllocatedWireLeaf],
    resolved_target_dirs: &BTreeMap<String, Vec<f64>>,
    cartridge: &WireCartridgeManifestJson,
) -> Result<Vec<PipeSlotObligationSpec>> {
    let mut bisim_obligations: Vec<PipeSlotObligationSpec> = Vec::with_capacity(allocated.len());
    for alloc in allocated {
        let mut ob = elaborated
            .resolved_obligations_by_rule
            .remove(&alloc.label)
            .with_context(|| format!("missing obligation record for rule {}", alloc.label))?;
        let abs_lo = prep.base_inter + alloc.rel_slot_lo;
        let abs_hi = prep.base_inter + alloc.rel_slot_hi;
        ob.slots = SlotRange::try_new(abs_lo, abs_hi)
            .with_context(|| format!("invalid allocated slot span [{abs_lo}..{abs_hi})"))?;

        if let Some(resolved_omega) = resolved_target_dirs
            .get(&alloc.label)
            .filter(|v| v.iter().any(|x| x.abs() > 1e-12))
        {
            ob.v_target = resolved_omega.clone();
        } else if ob.v_target.is_empty() {
            let layer_key = portia_core::LayerIndex::new(alloc.host_mlp_layer);
            let entries = match alloc.span.mount {
                MountPolicy::PermanentStatic => cartridge.permanent_static.get(&layer_key),
                MountPolicy::DynamicBank(bank) => cartridge
                    .banks
                    .get(&portia_core::WireBankKey(bank))
                    .and_then(|m| m.get(&layer_key)),
            };
            if let Some(entry) = entries.and_then(|es| {
                es.iter()
                    .find(|e| e.slot_lo == abs_lo && e.slot_hi == abs_hi)
            }) {
                let raw_down: Vec<f64> = entry
                    .w_down
                    .iter()
                    .map(|row| {
                        f64::from(row.get(1).or_else(|| row.first()).copied().unwrap_or(0.0))
                    })
                    .collect();
                ob.v_target = normalize_unit_vec(&raw_down).ok_or_else(|| {
                    anyhow::anyhow!("degenerate w_down on upstream rule {}", alloc.label)
                })?;
            }
        }
        bisim_obligations.push(ob);
    }

    Ok(bisim_obligations)
}
