//! Thin repeated signed cursor registrations for the bounded placement fixture.
//!
//! Never edit a retained tape, synthesize a tensor, or apply this to production
//! captures. Keep global activation ordinals and operational receipts, and
//! authenticate the original physical sidecar before projecting stage inputs.

use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::{
        gpu_fit::{EvidenceRow, FitEvidence, PhysicalFitHistories},
        CompileCartridgeInputSpec,
    },
    ir::{bind_and_verify_activation_sidecar, SidecarBindingReceipt},
    lowering::CaptureHistory,
    numerics::activation_sidecar::{write_f64_sidecar_views, SidecarRows},
    wire::fitting::CompilationMode,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Debug)]
pub(super) struct Projection {
    pub(super) source_tapes: usize,
    pub(super) projected_tapes: usize,
}

struct TapeIndex(BTreeMap<usize, usize>);

impl TapeIndex {
    fn at(&self, ordinal: &mut usize) -> Result<()> {
        *ordinal = *self
            .0
            .get(ordinal)
            .context("missing retained signed tape")?;
        Ok(())
    }

    fn ordinals(&self, ordinals: &mut [usize]) -> Result<()> {
        for ordinal in ordinals {
            self.at(ordinal)?;
        }
        Ok(())
    }

    fn set(&self, ordinals: &mut BTreeSet<usize>) -> Result<()> {
        *ordinals = std::mem::take(ordinals)
            .into_iter()
            .map(|mut i| {
                self.at(&mut i)?;
                Ok(i)
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    fn keys<V>(&self, keyed: &mut BTreeMap<usize, V>) -> Result<()> {
        *keyed = std::mem::take(keyed)
            .into_iter()
            .map(|(mut i, value)| {
                self.at(&mut i)?;
                Ok((i, value))
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
}

fn fixed_tapes(fit: &FitEvidence) -> BTreeSet<usize> {
    let h = &fit.physical_histories;
    let mut keep = BTreeSet::new();
    keep.extend(
        fit.post_think_readouts
            .values()
            .flat_map(|p| &p.continuation_histories),
    );
    keep.extend(h.rollout_forced_thoughts.keys());
    keep.extend(h.payload_readouts.values().flat_map(BTreeMap::keys));
    keep.extend(h.payload_forks.keys());
    keep.extend(
        h.receiver_rows
            .values()
            .flat_map(BTreeMap::values)
            .flatten(),
    );
    keep.extend(h.entry_headwinds.values().flatten().flat_map(|p| p.cursors));
    for controls in h.semantic_twins.values() {
        keep.extend(controls.pairs.iter().flat_map(|p| p.cursors));
        keep.extend(controls.ports.values().flatten());
        keep.extend(controls.sensors.values().flatten().flatten());
    }
    for rel in h.relational.values().flatten() {
        keep.extend([
            rel.key,
            rel.query,
            rel.key_off,
            rel.key_background,
            rel.query_off,
            rel.background,
        ]);
        keep.extend(&rel.decoys);
    }
    keep
}

fn remap_fit(fit: &mut FitEvidence, keep: BTreeSet<usize>) -> Result<()> {
    let index = TapeIndex(
        keep.into_iter()
            .enumerate()
            .map(|(new, old)| (old, new))
            .collect(),
    );
    let h = &mut fit.physical_histories;
    let old = std::mem::take(&mut h.tapes);
    h.tapes = index
        .0
        .keys()
        .map(|&i| old.get(i).cloned().context("unknown compact source tape"))
        .collect::<Result<_>>()?;

    for tape in h.rows.values_mut().flatten().flatten() {
        index.at(tape)?;
    }
    for tapes in h.native_cursors.values_mut() {
        index.ordinals(tapes)?;
    }
    for tapes in h.receiver_rows.values_mut().flat_map(BTreeMap::values_mut) {
        index.ordinals(tapes)?;
    }
    for contrast in fit.post_think_readouts.values_mut() {
        index.set(&mut contrast.continuation_histories)?;
    }
    index.keys(&mut h.rollout_forced_thoughts)?;
    index.keys(&mut h.payload_forks)?;
    for readouts in h.payload_readouts.values_mut() {
        index.keys(readouts)?;
    }
    for pair in h.entry_headwinds.values_mut().flatten() {
        index.ordinals(&mut pair.cursors)?;
    }
    for controls in h.semantic_twins.values_mut() {
        for pair in &mut controls.pairs {
            index.ordinals(&mut pair.cursors)?;
        }
        for ports in controls.ports.values_mut() {
            index.set(ports)?;
        }
        for pair in controls.sensors.values_mut().flatten() {
            index.ordinals(pair)?;
        }
    }
    for r in h.relational.values_mut().flatten() {
        for ordinal in [
            &mut r.key,
            &mut r.query,
            &mut r.key_off,
            &mut r.key_background,
            &mut r.query_off,
            &mut r.background,
        ] {
            index.at(ordinal)?;
        }
        index.ordinals(&mut r.decoys)?;
    }
    Ok(())
}

fn tape_cost(history: &CaptureHistory) -> usize {
    history.spans.iter().map(|span| span.token_ids.len()).sum()
}

fn thin_stage_rows(
    fit: &mut FitEvidence,
    fixed_tapes: &BTreeSet<usize>,
    global_rows_by_rule: &BTreeMap<String, BTreeSet<usize>>,
) -> Result<()> {
    let h = &mut fit.physical_histories;
    for (rule, rows) in &mut fit.stages {
        let Some(bound_tapes) = h.rows.get_mut(rule) else {
            continue;
        };
        ensure!(
            bound_tapes.len() == rows.len(),
            "{rule}: signed row and tape count differ"
        );
        let fixed_rows: BTreeSet<_> = global_rows_by_rule
            .iter()
            .filter(|(key, _)| {
                *key == rule
                    || rule
                        .rsplit_once('/')
                        .is_some_and(|(_, leaf)| leaf == key.as_str())
            })
            .flat_map(|(_, rows)| rows.iter().copied())
            .collect();
        let preserves_first = rule.ends_with("/release_runaway_thought");
        let mut best = BTreeMap::new();
        let mut keep = BTreeSet::new();
        let mut occupied = BTreeSet::new();
        for (i, (row, tape)) in rows.iter().zip(bound_tapes.iter()).enumerate() {
            let history = tape
                .map(|id| {
                    h.tapes
                        .get(id)
                        .context("stage row references an unknown tape")
                })
                .transpose()?;
            if let Some(history) = history {
                ensure!(
                    &EvidenceRow::from_history(row.row, history) == row,
                    "{rule}: capture tape role, world or fold differs from measured row"
                );
            }
            let final_bank = history
                .and_then(|t| t.spans.last())
                .map(|s| (s.requested_bank, s.bank));
            let key = (&row.world_id, &row.pack, row.fold, row.role, final_bank);
            if fixed_rows.contains(&row.row) || tape.is_some_and(|id| fixed_tapes.contains(&id)) {
                keep.insert(i);
                occupied.insert(key);
            }
            // The original headwind pairing chooses the first witnessed row
            // of each role. Preserve that choice even if another is shorter.
            let cost = if preserves_first {
                i
            } else {
                history.map_or(usize::MAX, tape_cost)
            };
            let candidate = (cost, i);
            let chosen = best.entry(key).or_insert(candidate);
            *chosen = (*chosen).min(candidate);
        }
        keep.extend(best.into_iter().filter_map(|(key, (_, i))| {
            (preserves_first || !occupied.contains(&key)).then_some(i)
        }));
        *rows = keep.iter().map(|&i| rows[i].clone()).collect();
        *bound_tapes = keep.iter().map(|&i| bound_tapes[i]).collect();
    }
    Ok(())
}

fn thin_native_cursors(h: &mut PhysicalFitHistories, keep: &mut BTreeSet<usize>) -> Result<()> {
    for cursors in h.native_cursors.values_mut() {
        let mut best = BTreeMap::new();
        let mut occupied = BTreeSet::new();
        let mut retained = BTreeSet::new();
        for &i in cursors.iter() {
            let t = h.tapes.get(i).context("unknown native placement tape")?;
            let bank = t.spans.last().map(|s| (s.requested_bank, s.bank));
            let key = (&t.world_id, &t.pack, t.fold, t.role, bank);
            if keep.contains(&i) {
                occupied.insert(key);
                retained.insert(i);
            }
            let candidate = (tape_cost(t), i);
            let chosen = best.entry(key).or_insert(candidate);
            *chosen = (*chosen).min(candidate);
        }
        retained.extend(
            best.into_iter()
                .filter_map(|(key, (_, i))| (!occupied.contains(&key)).then_some(i)),
        );
        cursors.retain(|i| retained.contains(i));
        keep.extend(retained);
    }
    Ok(())
}

/// Exact placed receivers and the real predecessor/control roles inherited
/// by these clipboard and thinking obligations. This is intentionally a
/// test fixture inventory, not a generalized selection strategy.
const MEASURED: &[&str] = &[
    "rule_evidence_reader",
    "shared_orient_router/R8a_write_target_row/turn_0",
    "shared_orient_router/R8a_write_target_row/turn_1",
    "sql_obligation_memory/fk_restrict_read",
    "sql_obligation_memory/read_only_read",
    "thinking_exit/emit_think_close/turn_0",
    "thinking_exit/emit_think_close/turn_1",
    "thinking_exit/recognize_completed_thought",
    "thinking_exit/release_runaway_thought",
];
const CLIPBOARD_CONTROL: &[&str] = &[
    "sql_obligation_memory/fk_restrict_discharge",
    "sql_obligation_memory/fk_restrict_latch",
    "sql_obligation_memory/read_only_discharge",
    "sql_obligation_memory/read_only_latch",
    "sql_obligation_memory/task_boundary_discharge",
];

fn scoped_to_fixture(name: &str) -> bool {
    let Some((_, suffix)) = name.split_once('/') else {
        return false;
    };
    MEASURED.contains(&suffix) || CLIPBOARD_CONTROL.contains(&suffix)
}

fn limit_to_placement(fit: &mut FitEvidence, document: &mut Value) -> Result<()> {
    for duty in MEASURED.iter().chain(CLIPBOARD_CONTROL) {
        let registered =
            |name: &String| name.split_once('/').is_some_and(|(_, tail)| tail == *duty);
        ensure!(
            fit.stages.keys().any(registered) && fit.physical_histories.rows.keys().any(registered),
            "compact fixture source lost an enrolled placement/control role: {duty}"
        );
    }
    ensure!(
        fit.physical_histories.semantic_twins.len() == 2,
        "fixture expected two real clipboard control families"
    );
    ensure!(
        fit.physical_histories.payload_readouts.is_empty()
            && fit.physical_histories.payload_forks.is_empty()
            && fit.physical_histories.relational.is_empty()
            && fit.physical_histories.receiver_rows.is_empty()
            && fit.phase_carriers.is_empty()
            && fit.receiver_rails.is_empty()
            && fit.paired_midpoints.is_empty(),
        "placement-only projection cannot silently discard additional measured producers"
    );
    // Keep the raw row matrices, operational receipts, and complete semantic
    // controls. Only remove unrelated stage supervision and its corresponding
    // explicitly registered SQL obligations from this new fixture source.
    fit.stages.retain(|name, _| scoped_to_fixture(name));
    fit.physical_histories
        .rows
        .retain(|name, _| scoped_to_fixture(name));
    fit.physical_histories
        .native_cursors
        .retain(|name, _| scoped_to_fixture(name));
    let obligations = document["obligations"]
        .as_array_mut()
        .context("missing SQL obligations")?;
    obligations.retain(|ob| ob["obligation_id"].as_str() == Some("R8a_write_target_row"));
    ensure!(
        obligations.len() == 1,
        "fixture must retain the signed Write actuator obligation"
    );
    Ok(())
}

/// Work on a freshly acquired fixture only. The sibling destination preserves
/// the recorded tokenizer and operand paths and cannot overwrite the source.
pub(super) fn project(source: &Path, output: &Path, checkpoint: &Path) -> Result<Projection> {
    let parent = source.parent().context("fixture capture has no parent")?;
    ensure!(
        output.parent() == Some(parent) && !output.exists(),
        "project into a fresh sibling fixture path"
    );
    let bytes = fs::read(source)?;
    let mut document: Value = serde_json::from_slice(&bytes)?;
    let spec: CompileCartridgeInputSpec = serde_json::from_slice(&bytes)?;
    ensure!(
        spec.placement_measurements.is_none() && spec.fit_evidence.stage_replay.is_none(),
        "compact fixture needs a fresh captured source, not a published placement receipt"
    );
    let bindings: Vec<SidecarBindingReceipt> =
        serde_json::from_value(document["lowered_circuit_plan"]["sidecar_bindings"].clone())?;
    let [original] = bindings.as_slice() else {
        anyhow::bail!("compact fixture requires one bound original activation sidecar");
    };
    ensure!(
        spec.activations_safetensors.as_deref() == Some(Path::new(&original.sidecar_rel_path))
            && spec.activations_safetensors_sha256.as_deref()
                == Some(original.raw_safetensors_sha256.as_str()),
        "capture does not name its signed activation archive"
    );
    let (_, mut matrices) = bind_and_verify_activation_sidecar(
        &parent.join(&original.sidecar_rel_path),
        Some(&original.raw_safetensors_sha256),
        Some(&original.logical_capture_sha256),
    )?;

    let mut fit = spec.fit_evidence;
    fit.verify_semantic_binding(matrices.get("semantic_history_sha256").map(Vec::as_slice))?;
    let original_deflation = fit
        .physical_histories
        .deflation_binding()?
        .map(|hash| vec![hash]);
    ensure!(
        matrices.get("deflation_history_sha256") == original_deflation.as_ref(),
        "source deflation history differs from its captured seal"
    );
    limit_to_placement(&mut fit, &mut document)?;
    let source_tapes = fit.physical_histories.tapes.len();
    let mut keep = fixed_tapes(&fit);
    let mut anchors: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    // In addition to semantic pairs, measured readout competitors and
    // paired-midpoint activation operands have real ordinal bindings.
    for ob in spec.obligations.iter().flatten() {
        if let Some(contrast) = &ob.readout_contrast {
            anchors
                .entry(ob.obligation_id.clone())
                .or_default()
                .extend(contrast.competitor_by_row.keys().copied());
        }
    }
    for (key, pairs) in &fit.paired_midpoints {
        anchors
            .entry(key.clone())
            .or_default()
            .extend(pairs.iter().map(|p| p.gate_row));
    }
    thin_stage_rows(&mut fit, &keep, &anchors)?;
    keep.extend(fit.physical_histories.rows.values().flatten().flatten());
    thin_native_cursors(&mut fit.physical_histories, &mut keep)?;
    remap_fit(&mut fit, keep)?;
    let projected_tapes = fit.physical_histories.tapes.len();

    if let Some(binding) = fit.semantic_binding()? {
        matrices.insert("semantic_history_sha256".into(), vec![binding]);
    } else {
        matrices.remove("semantic_history_sha256");
    }
    if let Some(binding) = fit.physical_histories.deflation_binding()? {
        matrices.insert("deflation_history_sha256".into(), vec![binding]);
    }
    let sidecar = output.with_extension("activations.safetensors");
    ensure!(
        !sidecar.exists(),
        "compact activation archive path already exists"
    );
    let views = matrices
        .iter()
        .map(|(key, rows)| (key.clone(), SidecarRows::Geometry(rows)))
        .collect();
    let logical = write_f64_sidecar_views(&sidecar, &views)?;
    let (receipt, _) =
        bind_and_verify_activation_sidecar(&sidecar.canonicalize()?, None, Some(&logical))?;
    document["fit_evidence"] = serde_json::to_value(fit)?;
    document["activations_safetensors"] = serde_json::to_value(&receipt.sidecar_rel_path)?;
    document["activations_safetensors_sha256"] =
        serde_json::to_value(&receipt.raw_safetensors_sha256)?;
    document["lowered_circuit_plan"]["sidecar_bindings"] = serde_json::to_value([receipt])?;
    fs::write(output, serde_json::to_vec(&document)?)?;
    portia_sql::recipes::read_sql_fit_capture(
        output,
        Some(checkpoint),
        CompilationMode::WindTunnelRapid,
    )
    .context("ordinary SQL reader rejected projected signed placement fixture")?;
    Ok(Projection {
        source_tapes,
        projected_tapes,
    })
}
