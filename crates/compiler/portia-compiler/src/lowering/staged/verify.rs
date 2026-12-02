//! Verify retained fitter evidence at publication against the actual candidate and physical plan.
use super::replay;
use super::{StageInterferenceReport, StageReplay};
use crate::error::V2CompilerError;
use crate::ir::regalloc::{allocate_neural_registers, RegisterAllocationPlan};
use crate::ir::{CaptureStageSpec, Circuit, Organ};
use crate::lowering::tables::CaptureRegistry;
use crate::wire::WireCartridgeManifestJson;
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
use std::collections::{BTreeMap, BTreeSet};

/// Both tensors and replay observations are hydrated from the bound immutable capture sidecars.
pub struct CapturedStageInputs<'a> {
    pub predecessor: (&'a CaptureRegistry, &'a StageReplay),
    /// Required whenever deployment mounts a different set of physically visible edits.
    pub deployed: Option<(&'a CaptureRegistry, &'a StageReplay)>,
}

fn invalid(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(reason.into())
}

/// Materialize exactly the specified allocated groups, preserving their absolute slots and
/// document-canonical IDs. An empty mount uses the unmodified checkpoint.
pub fn project_stage_manifest(
    manifest: &WireCartridgeManifestJson,
    allocation: &RegisterAllocationPlan,
    groups: &BTreeSet<usize>,
) -> Result<Option<WireCartridgeManifestJson>, V2CompilerError> {
    project_registered_groups(manifest, allocation, groups, |_| Ok((0, manifest)))
}

/// Project registered physical groups from one published manifest, or from the exact
/// batch that fitted each group while a stage session is still in progress.
pub(super) fn project_registered_groups<'a>(
    header: &WireCartridgeManifestJson,
    allocation: &RegisterAllocationPlan,
    groups: &BTreeSet<usize>,
    source: impl Fn(usize) -> Result<(usize, &'a WireCartridgeManifestJson), V2CompilerError>,
) -> Result<Option<WireCartridgeManifestJson>, V2CompilerError> {
    if groups.is_empty() {
        return Ok(None);
    }
    let symbols = crate::ir::IrDocument::from_allocation(allocation);
    let mut projection = WireCartridgeManifestJson {
        header: header.header.clone(),
        checkpoint_compatibility: header.checkpoint_compatibility.clone(),
        base_intermediate_size: header.base_intermediate_size,
        widened_slots: header.widened_slots,
        model_id: header.model_id.clone(),
        placement_profile: header.placement_profile.clone(),
        ..Default::default()
    };
    // A byte position has meaning within its measured source. Distinct fit batches
    // each start at zero. Filtering a published manifest uses one source batch.
    let mut slots = BTreeMap::<_, BTreeMap<(usize, usize), _>>::new();
    let mut occupied_slots = BTreeSet::new();
    let mut references = BTreeMap::new();
    let mut edited_native_slots = BTreeSet::new();
    let mut pins = BTreeMap::new();
    let mut replacements = BTreeMap::new();
    for &id in groups {
        let (batch, manifest) = source(id)?;
        let g = allocation
            .coalesced_groups
            .get(id)
            .ok_or_else(|| invalid("unknown projected group"))?;
        let layer = LayerIndex::new(g.host_mlp_layer);
        let first = &allocation.allocated_wires[g.member_wire_indices[0]].wire;
        let source = match g.mount_policy {
            MountPolicy::PermanentStatic => manifest.permanent_static.get(&layer),
            MountPolicy::DynamicBank(b) => manifest
                .banks
                .get(&WireBankKey(b))
                .and_then(|ls| ls.get(&layer)),
        };
        let mut lo = g.rel_slot_lo;
        let mut hi = g.rel_slot_hi;
        match first.organ() {
            Organ::PinIntent { clipboard } => {
                let canonical = symbols.published_clipboard(clipboard.clone())?;
                use crate::wire::RailInitPolicy as Rail;
                let mut realized = manifest.pin_intents.iter().enumerate().filter(|(_, p)| {
                    p.layer == canonical.layer
                        && p.slots == canonical.slots
                        && p.span_close == canonical.span_close
                        && (p.rail_init == canonical.rail_init
                            || match (&canonical.rail_init, &p.rail_init, canonical.layer.get()) {
                                (Rail::Token0SwiGlu, Rail::CapturedToken0SwiGlu(_), 1..) => true,
                                (Rail::DirectNative, Rail::FittedSemantic(real), 0) => {
                                    g.mount_policy == MountPolicy::PermanentStatic
                                        && real.rail.is_none()
                                }
                                (Rail::Token0SwiGlu, Rail::FittedSemantic(real), 1..) => {
                                    g.mount_policy == MountPolicy::PermanentStatic
                                        && real.rail.is_some()
                                }
                                (
                                    Rail::CapturedToken0SwiGlu(original),
                                    Rail::FittedSemantic(real),
                                    1..,
                                ) => {
                                    g.mount_policy == MountPolicy::PermanentStatic
                                        && real.rail.as_ref() == Some(original)
                                }
                                _ => false,
                            })
                });
                let (index, pin) = realized
                    .next()
                    .ok_or_else(|| invalid("allocated clipboard is absent from the executable"))?;
                if realized.next().is_some() {
                    return Err(invalid(
                        "ambiguous physical realization of an allocated clipboard",
                    ));
                }
                if pins.insert((batch, index), pin.clone()).is_some() {
                    return Err(invalid("two groups selected the same native clipboard"));
                }
            }
            Organ::DampHeadwind { .. } if g.mount_policy == MountPolicy::PermanentStatic => {
                let native = manifest
                    .native_slot_replacements
                    .iter()
                    .enumerate().filter(|(_, s)| s.layer_index == g.host_mlp_layer)
                    .collect::<Vec<_>>();
                match native.as_slice() {
                    [(index, edit)] => {
                        if edit.slot_indices.iter().any(|&slot| !edited_native_slots.insert((layer, slot)))
                            || replacements.insert((batch, *index), (*edit).clone()).is_some() {
                            return Err(invalid("two groups selected the same native slot replacement"));
                        }
                    }
                    [] if lo == hi => {
                        // Conditional brake is the unique spare pair after all allocated MLP rows.
                        lo = allocation
                            .coalesced_groups
                            .iter()
                            .filter(|o| o.host_mlp_layer == g.host_mlp_layer)
                            .map(|o| o.rel_slot_hi)
                            .max()
                            .unwrap_or(0);
                        hi = lo
                            .checked_add(2)
                            .ok_or_else(|| invalid("brake slot overflow"))?;
                    }
                    [] => (),
                    _ => return Err(invalid("ambiguous native damping allocation")),
                }
            }
            _ => (),
        }
        if lo < hi {
            let start = lo
                .checked_add(manifest.base_intermediate_size)
                .ok_or_else(|| invalid("stage slot overflow"))?;
            let end = hi
                .checked_add(manifest.base_intermediate_size)
                .ok_or_else(|| invalid("stage slot overflow"))?;
            let mut matches = source
                .into_iter()
                .flatten()
                .enumerate().filter(|(_, e)| e.slot_lo == start && e.slot_hi == end);
            let (index, entry) = matches
                .next()
                .ok_or_else(|| invalid("missing allocated group in executable"))?;
            if matches.next().is_some() {
                return Err(invalid("ambiguous group slot range"));
            }
            let shared = match first.organ() {
                Organ::PhaseCarrier { .. } => {
                    let address = (g.mount_policy, layer, start, end);
                    if let Some(&(prior_wire, prior_entry)) = references.get(&address) {
                        if !crate::ir::regalloc::same_reference(first.organ(), prior_wire)
                            || prior_entry != entry {
                            return Err(invalid("shared phase carrier has different physical coefficients"));
                        }
                        true
                    } else {
                        references.insert(address, (first.organ(), entry));
                        false
                    }
                }
                _ => false,
            };
            if !shared && ((start..end).any(|slot| !occupied_slots.insert((g.mount_policy, layer, slot)))
                || slots.entry((g.mount_policy, layer)).or_default()
                    .insert((batch, index), entry.clone()).is_some()) {
                return Err(invalid("two groups selected the same physical slot range"));
            }
        }
        for &i in &g.member_wire_indices {
            if let Some(b) = allocation.allocated_wires[i].span.mode_grammar.as_ref().filter(|b| b.grammar.is_constrained()) {
                if manifest.mode_grammars.get(&b.mode) != Some(&b.grammar) {
                    return Err(invalid("capture grammar disagrees with resolved plan"));
                }
                if projection.mode_grammars.insert(b.mode, b.grammar.clone()).is_some_and(|prior| prior != b.grammar) {
                    return Err(invalid("conflicting grammar bindings in physical stage projection"));
                }
            }
        }
    }
    for ((mount, layer), selected) in slots {
        let dest = match mount {
            MountPolicy::PermanentStatic => &mut projection.permanent_static,
            MountPolicy::DynamicBank(b) => projection.banks.entry(WireBankKey(b)).or_default(),
        };
        dest.insert(layer, selected.into_values().collect());
    }
    projection.pin_intents = pins.into_values().collect();
    crate::wire::PinIntentSpec::slots_by_id(&projection.pin_intents)?;
    projection.native_slot_replacements = replacements.into_values().collect();
    Ok(Some(projection))
}

/// Reconstruct an online fit from its frozen batches. A batch commits to the source
/// order of its own rows. The full, unmodified projection proves that every physical
/// edit in the new candidate is accounted for before any vectors are reordered.
pub(super) fn project_frozen_batches(
    candidate: &WireCartridgeManifestJson,
    allocation: &RegisterAllocationPlan,
    batches: &[super::FrozenFitBatch],
) -> Result<WireCartridgeManifestJson, V2CompilerError> {
    let mut origin = BTreeMap::new();
    for (index, batch) in batches.iter().enumerate() {
        for &group in &batch.receiver_groups {
            if origin.insert(group, index).is_some() {
                return Err(invalid("a frozen fit group occurs in more than one batch"));
            }
        }
        let projected = project_stage_manifest(candidate, allocation, &batch.receiver_groups)?
            .ok_or_else(|| invalid("empty frozen fit batch"))?;
        if projected.physical_executable_sha256()? != batch.executable_sha256 {
            return Err(invalid("refitted coefficients or row order differ from the frozen fit batch"));
        }
    }
    let groups = origin.keys().copied().collect();
    let original = project_stage_manifest(candidate, allocation, &groups)?
        .ok_or_else(|| invalid("missing frozen fit batches"))?;
    if original.physical_executable_sha256()? != candidate.physical_executable_sha256()? {
        return Err(invalid("frozen fit batches do not cover the complete executable"));
    }
    let ordered = project_registered_groups(candidate, allocation, &groups, |id| {
        Ok((origin[&id], candidate))
    })?.ok_or_else(|| invalid("missing frozen fit batches"))?;
    let mut result = candidate.clone();
    result.banks = ordered.banks;
    result.permanent_static = ordered.permanent_static;
    result.native_slot_replacements = ordered.native_slot_replacements;
    result.pin_intents = ordered.pin_intents;
    Ok(result)
}

fn projected_executable(
    manifest: &WireCartridgeManifestJson,
    allocation: &RegisterAllocationPlan,
    groups: &BTreeSet<usize>,
) -> Result<Option<String>, V2CompilerError> {
    project_stage_manifest(manifest, allocation, groups)?
        .map(|p| p.physical_executable_sha256())
        .transpose()
}

/// Re-derive the schedule and projected group bytes, then replay both measured arms against the
/// published summary. The input circuit must already be physically placed on the given allocation.
pub(super) fn measure_stage_interference<F>(
    circuit: &Circuit,
    allocation: &RegisterAllocationPlan,
    manifest: &WireCartridgeManifestJson,
    count: usize,
    retained: Option<&BTreeSet<usize>>,
    mut measure: F,
) -> Result<StageInterferenceReport, V2CompilerError>
where
    F: FnMut(
        &CaptureStageSpec,
        &[CaptureStageSpec],
        &str,
    ) -> Result<super::StageInterferenceReceipt, V2CompilerError>,
{
    let derived = allocate_neural_registers(circuit, manifest.widened_slots)?;
    if derived != *allocation {
        return Err(invalid("capture allocation differs from resolved circuit"));
    }
    let plan = circuit.capture_plan_for_groups(retained)?;
    let allocation_sha256 = allocation.physical_sha256()?;
    let exe = manifest.physical_executable_sha256()?;
    if plan.requires_binding || count != plan.stages.len() {
        return Err(invalid(
            "incomplete staged replay evidence for the actual circuit",
        ));
    }
    let all: BTreeSet<_> = (0..allocation.coalesced_groups.len()).collect();
    let selected = retained.unwrap_or(&all);
    if projected_executable(manifest, allocation, selected)?.as_deref() != Some(&exe) {
        return Err(invalid(
            "deployed executable contains edits outside the resolved allocation",
        ));
    }
    let stages = plan
        .stages
        .iter()
        .map(|stage| measure(stage, &plan.stages, &allocation_sha256))
        .collect::<Result<_, _>>()?;
    let report = StageInterferenceReport {
        allocated_groups: all.len(),
        omitted_groups: all.difference(selected).copied().collect(),
        executable_sha256: exe,
        allocation_sha256,
        stages,
    };
    report
        .verify(&report.executable_sha256, &report.allocation_sha256)
        .map_err(invalid)?;
    Ok(report)
}

pub(super) fn measure_stage(
    stage: &CaptureStageSpec,
    stages: &[CaptureStageSpec],
    allocation: &RegisterAllocationPlan,
    manifest: &WireCartridgeManifestJson,
    allocation_sha256: &str,
    obs: &CapturedStageInputs<'_>,
) -> Result<super::StageInterferenceReceipt, V2CompilerError> {
    let (source, tape) = obs.predecessor;
    let mut original = tape.clone();
    let isolated_mount = project_stage_manifest(manifest, allocation, &stage.predecessor_groups)?;
    let isolated_sha = isolated_mount
        .as_ref()
        .map(|m| m.physical_executable_sha256())
        .transpose()?;
    original.verify(
        isolated_sha.as_deref(),
        &replay::installed_banks(isolated_mount.as_ref()),
        stage,
        source,
        stages,
        allocation,
    )?;
    let retained = stages
        .iter()
        .flat_map(|s| s.receiver_groups.iter().copied())
        .collect::<BTreeSet<_>>();
    let groups = original
        .deployed_groups(stage, allocation)
        .intersection(&retained)
        .copied()
        .collect();
    let mut deployed;
    let (physical, replay) = match (groups == stage.predecessor_groups, obs.deployed) {
        (true, None) => (source, &original),
        (false, Some((rows, replay))) => {
            deployed = replay.clone();
            let mount = project_stage_manifest(manifest, allocation, &groups)?;
            let sha = mount
                .as_ref()
                .map(|m| m.physical_executable_sha256())
                .transpose()?;
            deployed.verify(
                sha.as_deref(),
                &replay::installed_banks(mount.as_ref()),
                stage,
                rows,
                stages,
                allocation,
            )?;
            (rows, &deployed)
        }
        _ => {
            return Err(invalid(
                "wrong counterfactual replay for physical mount schedule",
            ))
        }
    };
    let bound = stage
        .receiver_groups
        .iter()
        .flat_map(|&id| &allocation.coalesced_groups[id].member_wire_indices)
        .map(|&i| f64::from(allocation.allocated_wires[i].wire.receiver_input_bound))
        .fold(f64::INFINITY, f64::min);
    replay::compare(
        stage,
        (source, &original),
        (physical, replay),
        bound,
        groups,
        (allocation, allocation_sha256),
    )
}

pub fn verify_stage_interference(
    circuit: &Circuit,
    allocation: &RegisterAllocationPlan,
    manifest: &WireCartridgeManifestJson,
    evidence: &[CapturedStageInputs<'_>],
    report: &StageInterferenceReport,
) -> Result<(), V2CompilerError> {
    let count = allocation.coalesced_groups.len();
    if count != report.allocated_groups || report.omitted_groups.iter().any(|&g| g >= count) {
        return Err(invalid(
            "report group census differs from registered allocation",
        ));
    }
    let retained: BTreeSet<_> = (0..count)
        .filter(|g| !report.omitted_groups.contains(g))
        .collect();
    let measured = measure_stage_interference(
        circuit,
        allocation,
        manifest,
        evidence.len(),
        (!report.omitted_groups.is_empty()).then_some(&retained),
        |stage, all, sha| {
            let ordinal = all
                .iter()
                .position(|s| s.stage_index == stage.stage_index)
                .ok_or_else(|| invalid("unknown stage ordinal"))?;
            measure_stage(stage, all, allocation, manifest, sha, &evidence[ordinal])
        },
    )?;
    if measured != *report {
        return Err(invalid(
            "stage receipt differs from measured rows or schedule",
        ));
    }
    Ok(())
}
