//! Project the published fit, physical replay and authenticated worker measurements.
use super::fit::FitArgs;
use anyhow::{Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{FitMeasurements, PreparedFit},
    wire::{
        fitting::{CompilationMode, FitDisposition, FitOmission},
        stage_replay::PayloadGuardMargin,
        ModeDecodeAudit, WireBisimulationReceipt, WireCartridgeManifestJson,
    },
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) type StageGroups = BTreeMap<String, BTreeMap<String, usize>>;

pub(super) fn groups(args: &FitArgs, prepared: &PreparedFit) -> Result<StageGroups> {
    let Some(path) = &args.scorecard_out_json else {
        return Ok(StageGroups::new());
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut stages = StageGroups::new();
    let mut endpoints = BTreeMap::new();
    for (key, wire) in prepared
        .wire_stage_keys()
        .iter()
        .zip(&prepared.allocation.allocated_wires)
    {
        endpoints.insert(wire.label.as_str(), wire);
        if let Some(short) = wire.wire.leaf_name.as_deref() {
            endpoints.insert(short, wire);
        }
        stages
            .entry(key.clone())
            .or_default()
            .insert(wire.label.clone(), wire.coalesce_group_id);
    }
    for kernel in &prepared.measured_kernels {
        for receiver in &kernel.receivers {
            let wire = endpoints
                .get(receiver.leaf())
                .context("missing allocated analytical receiver")?;
            stages
                .entry(kernel.key.clone())
                .or_default()
                .insert(wire.label.clone(), wire.coalesce_group_id);
        }
    }
    Ok(stages)
}

#[derive(Serialize)]
struct CompileScorecardReceipt<'a> {
    schema_version: &'static str,
    compilation_mode: CompilationMode,
    executable_sha256: &'a str,
    plan_sha256: &'a str,
    capture_sha256: &'a str,
    fit_knobs_sha256: Option<&'a str>,
    declared_stages: usize,
    fitted_stages: usize,
    grammar_only_stages: usize,
    omitted_stages: usize,
    omitted_by_reason: BTreeMap<String, usize>,
    allocated_groups: Option<usize>,
    fitted_groups: Option<usize>,
    omitted_groups: Option<usize>,
    stages: BTreeMap<&'a str, StageScorecardEntry<'a>>,
    bf16_bisimulation: Option<BisimulationScorecardSummary<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Disposition {
    Fitted,
    GrammarOnly,
    Omitted,
}

#[derive(Serialize)]
struct StageScorecardEntry<'a> {
    disposition: Disposition,
    omission_reason: Option<FitOmission>,
    fit_worlds: Option<usize>,
    guard_worlds: Option<usize>,
    receiver_groups: BTreeMap<&'a str, usize>,
    /// Each measured traversal stage owns its BF16 receiver comparison.
    physical_stages: BTreeMap<usize, ReceiverScore>,
    payload_guard_margins: Vec<&'a PayloadGuardMargin>,

    fit_margin_before: Option<f64>,
    fit_margin_after: Option<f64>,
    guard_margin_before: Option<f64>,
    guard_margin_after: Option<f64>,
    guard_lower_signed_write: Option<f64>,
    guard_owned_lower_signed_write: Option<f64>,
    guard_upper_off_l2: Option<f64>,
    guard_uncommanded_upper_off_l2: Option<f64>,
    guard_max_background_l2: Option<f64>,
    guard_uncommanded_max_background_l2: Option<f64>,
    /// Kernel-specific fit and held-out diagnostics signed by the numerical transaction.
    numerical_measurements: Option<&'a BTreeMap<String, f64>>,
    /// Independently recomputed measurements of the published coefficients.
    physical_measurements: Option<&'a BTreeMap<String, f64>>,
}

#[derive(Serialize)]
struct ReceiverScore {
    receiver_groups: BTreeSet<usize>,
    max_bf16_input_delta: f64,
    receiver_bound: f64,
}

#[derive(Serialize)]
struct BisimulationScorecardSummary<'a> {
    bisimulation_holds: bool,
    total_leaves_verified: usize,
    positive_rows_checked: usize,
    negative_rows_checked: usize,
    min_positive_gate_pre_silu: f64,
    max_negative_gate_pre_silu: f64,
    min_positive_chordal_cosine: f64,
    max_negative_swiglu_leak_l2: f64,
    leak_ceiling: f64,
    post_bf16_forbidden_leak_tan: Option<f64>,
    post_bf16_forbidden_leak_rad: Option<f64>,
    mode_decode: &'a ModeDecodeAudit,
}

impl<'a> From<&'a WireBisimulationReceipt> for BisimulationScorecardSummary<'a> {
    fn from(r: &'a WireBisimulationReceipt) -> Self {
        Self {
            bisimulation_holds: r.bisimulation_holds(),
            total_leaves_verified: r.total_leaves_verified,
            positive_rows_checked: r.positive_rows_checked,
            negative_rows_checked: r.negative_rows_checked,
            min_positive_gate_pre_silu: r.min_positive_gate_pre_silu,
            max_negative_gate_pre_silu: r.max_negative_gate_pre_silu,
            min_positive_chordal_cosine: r.min_positive_chordal_cosine,
            max_negative_swiglu_leak_l2: r.max_negative_swiglu_leak_l2,
            leak_ceiling: r.leak_ceiling,
            post_bf16_forbidden_leak_tan: r.post_bf16_forbidden_leak_tan,
            post_bf16_forbidden_leak_rad: r.post_bf16_forbidden_leak_rad,
            mode_decode: &r.mode_decode,
        }
    }
}

pub(super) fn publish(
    path: &Path,
    manifest: &WireCartridgeManifestJson,
    groups: StageGroups,
    numerical: &FitMeasurements,
) -> Result<()> {
    let r = manifest
        .compilation
        .as_ref()
        .context("missing compilation receipt")?;
    let proof = r.interference.as_ref();
    let mut card = CompileScorecardReceipt {
        schema_version: "portia-compile-scorecard-v1",
        compilation_mode: r.mode,
        executable_sha256: &r.executable_sha256,
        plan_sha256: &r.plan_sha256,
        capture_sha256: &r.capture_sha256,
        fit_knobs_sha256: r.fit_knobs_sha256.as_deref(),
        declared_stages: r.stages.len(),
        fitted_stages: 0,
        grammar_only_stages: 0,
        omitted_stages: 0,
        omitted_by_reason: BTreeMap::new(),
        stages: BTreeMap::new(),
        allocated_groups: proof.map(|p| p.allocated_groups),
        omitted_groups: proof.map(|p| p.omitted_groups.len()),
        fitted_groups: proof.map(|p| p.allocated_groups - p.omitted_groups.len()),
        bf16_bisimulation: manifest.bisimulation_receipt.as_ref().map(Into::into),
    };
    let physical_receivers: BTreeMap<_, _> = proof
        .into_iter()
        .flat_map(|report| &report.stages)
        .flat_map(|stage| stage.receiver_groups.iter().map(move |id| (*id, stage)))
        .collect();
    let payload_margins: BTreeMap<_, Vec<_>> = proof
        .into_iter()
        .flat_map(|report| &report.stages)
        .flat_map(|stage| &stage.payload_guard_margins)
        .fold(BTreeMap::new(), |mut margins, guard| {
            margins
                .entry(guard.receiver.as_str())
                .or_default()
                .push(guard);
            margins
        });
    for (name, disposition) in &r.stages {
        let (status, reason, fit_worlds, guard_worlds) = match disposition {
            FitDisposition::Fitted { worlds } => {
                card.fitted_stages += 1;
                (
                    Disposition::Fitted,
                    None,
                    Some(worlds.fit.len()),
                    Some(worlds.guard.len()),
                )
            }
            FitDisposition::GrammarOnly { .. } => {
                card.grammar_only_stages += 1;
                (Disposition::GrammarOnly, None, Some(0), Some(0))
            }
            FitDisposition::Omitted { reason } => {
                card.omitted_stages += 1;
                let tag = serde_json::to_value(reason)?;
                let key = tag
                    .as_str()
                    .or_else(|| tag.as_object()?.keys().next().map(String::as_str))
                    .context("missing omission tag")?;
                *card.omitted_by_reason.entry(key.into()).or_default() += 1;
                let counts = match reason {
                    FitOmission::InsufficientSupport {
                        fit_worlds,
                        guard_worlds,
                        ..
                    } => (Some(*fit_worlds), Some(*guard_worlds)),
                    _ => (None, None),
                };
                (Disposition::Omitted, Some(*reason), counts.0, counts.1)
            }
        };
        let mut receiver_groups = BTreeMap::new();
        let mut physical_stages = BTreeMap::new();
        let mut payload_guard_margins = Vec::new();
        for (leaf, &group) in groups.get(name).into_iter().flatten() {
            receiver_groups.insert(leaf.as_str(), group);
            if let Some(stage) = physical_receivers.get(&group) {
                physical_stages
                    .entry(stage.stage_index)
                    .or_insert_with(|| ReceiverScore {
                        receiver_groups: BTreeSet::new(),
                        max_bf16_input_delta: stage.max_bf16_input_delta,
                        receiver_bound: stage.receiver_bound,
                    })
                    .receiver_groups
                    .insert(group);
            }
            if let Some(margins) = payload_margins.get(leaf.as_str()) {
                payload_guard_margins.extend(margins);
            }
        }
        let measurements = r.measurements.get(name);
        let measured = |key: &str| measurements?.get(key).copied();
        card.stages.insert(
            name,
            StageScorecardEntry {
                disposition: status,
                omission_reason: reason,
                fit_worlds,
                guard_worlds,
                receiver_groups,
                physical_stages,
                payload_guard_margins,
                fit_margin_before: measured("fit_margin_before"),
                fit_margin_after: measured("fit_margin_after"),
                guard_margin_before: measured("guard_margin_before"),
                guard_margin_after: measured("guard_margin_after"),
                guard_lower_signed_write: measured("guard_lower_signed_write"),
                guard_owned_lower_signed_write: measured("guard_owned_lower_signed_write"),
                guard_upper_off_l2: measured("guard_upper_off_l2"),
                guard_uncommanded_upper_off_l2: measured("guard_uncommanded_upper_off_l2"),
                guard_max_background_l2: measured("guard_max_background_l2"),
                guard_uncommanded_max_background_l2: measured(
                    "guard_uncommanded_max_background_l2",
                ),
                numerical_measurements: numerical.get(name),
                physical_measurements: r.measurements.get(name),
            },
        );
    }
    portia_compiler::report::write_json_atomic_persist(path, &card)?;
    eprintln!("stage\tdisposition\tfit worlds\tguard worlds\tgroup");
    for (name, stage) in card.stages {
        eprintln!(
            "{name}\t{}\t{}\t{}\t{}",
            serde_json::to_value(stage.disposition)?
                .as_str()
                .unwrap_or_default(),
            stage.fit_worlds.map_or_else(|| "-".into(), |n| n.to_string()),
            stage.guard_worlds.map_or_else(|| "-".into(), |n| n.to_string()),
            stage
                .receiver_groups
                .values()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    Ok(())
}
