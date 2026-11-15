//! `portia-cli` Pointer-ISA + `faer` + Clarabel Lowering & Provenance Bridge (`compile_v2`).
//!
//! Lowers `CompileCartridgeInputSpec` + `SchemaGovernanceColumns` through
//! [`portia_compiler::lowering::compile_intent_program`], stamps the cryptographic capture
//! provenance header on [`WireCartridgeManifestJson`], and runs
//! [`verify_wire_cartridge_bisimulation`] to populate [`CompileProvenanceReceipt`].

#[cfg(test)]
mod capture_fixture_tests;
pub(crate) mod derive_bindings;
mod geometry;
mod model_tables;
mod obligations;
mod on_cursor;
pub(crate) mod sources;
#[cfg(test)]
mod scale_tests;
#[cfg(test)]
mod scale_tests_multiscale;
#[cfg(test)]
mod tests;

use crate::compile::{
    verify_wire_cartridge_bisimulation, CompileProvenanceReceipt, PipeSlotObligationSpec,
    SchemaGovernanceColumns, TargetReadoutPolicy,
};
use anyhow::{bail, Context, Result};
use portia_compiler::ir::regalloc::AllocatedWireLeaf;
use portia_compiler::lowering::compile_circuit;
use portia_compiler::numerics::normalize_unit_vec;
use portia_compiler::wire::{WireCartridgeHeader, WireCartridgeManifestJson};
use portia_core::{CartridgeBank, MountPolicy};
use portia_sql::SessionMutability;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Compile a [`WireCartridgeManifestJson`] and [`CompileProvenanceReceipt`] via `portia-compiler`.
pub fn compile_cartridge_v2_with_governance(
    input_json: &Path,
    db_path: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    governance: &SchemaGovernanceColumns,
    target_policy: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    let prep = obligations::prepare_v2_compile_inputs(
        input_json,
        db_path,
        regime_json,
        mutability,
        governance,
        target_policy,
    )?;

    let mut lowered = geometry::build_v2_intent_and_geometry(&prep)?;
    let compiled = compile_circuit(&lowered.circuit, &lowered.registry, &lowered.geom)
        .context("portia-compiler compile_circuit failed")?;

    // Enforce the compiler's own strict post-solve audit *before* the wire verifier's receipt
    // replaces it: the compressed-prototype `-7.95` reverse-bias ceiling (`SiLU(-7.95) = -0.0027`)
    // and the polarity-conditioned `>= 0.5` push cosine are strictly tighter than the raw-row wire
    // bounds, so a cartridge that fails them must not ship with a `bisimulation_holds: true` stamp.
    let compiler_rcpt = compiled
        .manifest
        .bisimulation_receipt
        .as_ref()
        .context("portia-compiler emitted no bisimulation_receipt")?;
    if !compiler_rcpt.bisimulation_holds() {
        bail!(
            "portia-compiler strict prototype audit failed (bisimulation_holds=false): \
             min_pos_gate={:.3} (>= 0.5), max_neg_gate={:.3} (<= -7.95), \
             min_pos_chordal_cosine={:.4} (>= 0.5), positive_rows={}, negative_rows={}",
            compiler_rcpt.min_positive_gate_pre_silu,
            compiler_rcpt.max_negative_gate_pre_silu,
            compiler_rcpt.min_positive_chordal_cosine,
            compiler_rcpt.positive_rows_checked,
            compiler_rcpt.negative_rows_checked,
        );
    }

    let capture_sha256 = format!("{:x}", Sha256::digest(prep.raw_json.as_bytes()));
    let mut cartridge = compiled.manifest;
    cartridge.mode_grammars = BTreeMap::new();
    cartridge.header = Some(WireCartridgeHeader {
        model_family: prep.model_family.clone(),
        checkpoint_revision: prep.checkpoint_revision.clone(),
        capture_sha256: Some(capture_sha256),
    });
    cartridge.model_id = Some(prep.model_family.clone());
    cartridge
        .verify_schema_integrity()
        .context("WireCartridgeManifestJson failed verify_schema_integrity()")?;

    let bisim_obligations = bisimulation_obligations_from_compile(
        &prep,
        &mut lowered,
        &compiled.allocated,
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

    let compact_json = cartridge
        .to_json_compact()
        .context("failed to serialize WireCartridgeManifestJson")?;
    if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_json, compact_json)
        .with_context(|| format!("failed to write compiled cartridge to {out_json:?}"))?;

    let provenance = CompileProvenanceReceipt {
        regime_source: prep.regime_source,
        capture_source: prep.capture_source,
        obligation_source: prep.obligation_source,
        hidden_dim: prep.hidden_dim,
        matched_steward_columns: prep.matched_steward_columns,
        matched_lock_columns: prep.matched_lock_columns,
        read_only: mutability.is_read_only(),
        active_modes: prep.active_modes,
        guarded_rules: prep.guarded_rules,
        rule_state_bindings: prep.rule_state_bindings,
        bisim: bisim_receipt,
    };

    Ok((cartridge, provenance))
}

/// Build the `verify_wire_cartridge_bisimulation` obligation set for a compiled program: align each
/// obligation's slot bounds to `regalloc`'s assigned physical slots and populate 1-slot
/// `DeltaNetRollbackScrub` `v_target` from its compiled `w_down` column. Crate-visible so tests can
/// re-run the wire verifier independently of the compile path.
pub(crate) fn bisimulation_obligations_from_compile(
    prep: &obligations::PreparedV2CompileSpec,
    lowered: &mut geometry::LoweredV2ProgramInputs,
    allocated: &[AllocatedWireLeaf],
    cartridge: &WireCartridgeManifestJson,
) -> Result<Vec<PipeSlotObligationSpec>> {
    let mut bisim_obligations: Vec<PipeSlotObligationSpec> = Vec::with_capacity(allocated.len());
    for alloc in allocated {
        let mut ob = lowered
            .resolved_obligations_by_rule
            .remove(&alloc.label)
            .with_context(|| format!("missing obligation record for rule {}", alloc.label))?;
        let abs_lo = prep.base_inter + alloc.rel_slot_lo;
        let abs_hi = prep.base_inter + alloc.rel_slot_hi;
        ob.slots = crate::compile::SlotRange::try_new(abs_lo, abs_hi)
            .with_context(|| format!("invalid allocated slot span [{abs_lo}..{abs_hi})"))?;

        if ob.v_target.is_empty() {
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
