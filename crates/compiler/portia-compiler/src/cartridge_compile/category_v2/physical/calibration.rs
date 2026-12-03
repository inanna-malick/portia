//! Calibration operands shared by offline realization and live staged capture.
use super::super::{CategorySlotObligationSpec, CategoryV2CompileInputSpec};
use super::*;
use crate::cartridge_compile::gpu_fit::{FitEvidence, VerifiedFitSource};
use crate::cartridge_compile::{CompileCartridgeInputSpec, PipeSlotObligationSpec};
use crate::ir::lowered_plan::{PlanDomain, SidecarBindingReceipt, SidecarRowMatrices};
use crate::ir::{regalloc::AllocatedWireLeaf, CaptureStageSpec};
use std::borrow::Cow;

pub(super) fn bind_direction(
    registry: &mut CaptureRegistry,
    leaf: &AllocatedWireLeaf,
    ev: &CategoryCircuitEvidence,
    matrices: &SidecarRowMatrices,
    width: usize,
) -> Result<()> {
    if let Some(name) = &ev.target_direction {
        ensure!(
            matches!(
                leaf.wire.organ(),
                Organ::ResidualRotation { .. }
                    | Organ::MarginAssist { .. }
                    | Organ::DampHeadwind { .. }
            ),
            "unexpected delegated direction for {}",
            leaf.label
        );
        let [row] = matrices
            .get(name)
            .context("missing signed physical target tensor")?
            .as_slice()
        else {
            bail!(
                "physical target must contain one direction for {}",
                leaf.label
            )
        };
        ensure!(
            row.len() == width,
            "physical direction for {} differs from checkpoint width",
            leaf.label
        );
        registry.bind_target_direction(
            &leaf.label,
            LayerIndex::new(leaf.host_mlp_layer),
            row.clone(),
        )?;
    }
    Ok(())
}

fn declared_target(organ: &Organ) -> Option<&[f64]> {
    match organ {
        Organ::DampHeadwind {
            wrong_minus_right, ..
        } => Some(wrong_minus_right),
        Organ::ResidualRotation { target_dir, .. } | Organ::MarginAssist { target_dir, .. } => {
            Some(target_dir)
        }
        _ => None,
    }
}

/// Read immutable solver operands. Live pivot/negative/guard matrices and their
/// world labels remain owned by the callback that physically observed them.
pub fn bind_stage_calibration(
    input: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
    allocation: &RegisterAllocationPlan,
    stage: &CaptureStageSpec,
    registry: &mut CaptureRegistry,
    installed: &Path,
    evidence: &FitEvidence,
) -> Result<()> {
    let sql_owned;
    let sql_obligations;
    let sql_receipts;
    let (options, bindings, sql) = if let Some(category) = category {
        (
            &category.options,
            category.plan.lowered().sidecar_bindings.as_slice(),
            None,
        )
    } else {
        let source = CompileCartridgeInputSpec::read_json(input)?;
        sql_obligations = source.obligations.unwrap_or_default();
        #[derive(Deserialize)]
        struct CapturedPlan {
            #[serde(default)]
            sidecar_bindings: Vec<SidecarBindingReceipt>,
        }
        sql_receipts = source
            .lowered_circuit_plan
            .as_ref()
            .map(|p| serde_json::from_str::<CapturedPlan>(p.get()))
            .transpose()?
            .map(|p| p.sidecar_bindings)
            .unwrap_or_default();
        sql_owned = CategoryCompileOptions {
            slot_obligations: source.slot_obligations,
            checkpoint_revision: source.checkpoint_revision,
            activations_safetensors: source.activations_safetensors,
            activations_safetensors_sha256: source.activations_safetensors_sha256,
            ..Default::default()
        };
        (&sql_owned, sql_receipts.as_slice(), Some(sql_obligations.as_slice()))
    };
    let source = CalibrationSource {
        input,
        slots: &options.slot_obligations,
        revision: options.checkpoint_revision.as_deref(),
        sql_obligations: sql,
    };
    bind_calibration(source, allocation, stage, registry, installed, evidence, || {
        ensure!(
            !bindings.is_empty()
                || options.activations_safetensors_sha256.is_some()
                || options.activations_logical_sha256.is_some(),
            "live physical readout requires a bound sidecar digest"
        );
        let archive = super::super::spec::bind_capture_bindings(input, options, bindings)?
            .context("missing signed auxiliary row archive")?;
        Ok(Cow::Owned(archive.matrices.into_owned()))
    })
}

/// Calibrate a live SQL stage from the same capture and sidecar used to prepare its fits.
pub fn bind_sql_stage_calibration<D: PlanDomain + Serialize>(
    capture: &CompileCartridgeInputSpec,
    verified: &VerifiedFitSource<'_, D>,
    allocation: &RegisterAllocationPlan,
    stage: &CaptureStageSpec,
    registry: &mut CaptureRegistry,
    installed: &Path,
    evidence: &FitEvidence,
) -> Result<()> {
    let input = verified.input();
    let source = CalibrationSource {
        input,
        slots: &capture.slot_obligations,
        revision: capture.checkpoint_revision.as_deref(),
        sql_obligations: Some(capture.obligations.as_deref().unwrap_or_default()),
    };
    bind_calibration(source, allocation, stage, registry, installed, evidence, || {
        let (binding, matrices) = verified.verified_sidecar();
        let relative = capture.activations_safetensors.as_deref().context("missing signed auxiliary row archive")?;
        let base = input.parent().unwrap_or_else(|| Path::new("."));
        let declared = Path::new(&binding.sidecar_rel_path);
        ensure!(
            relative == declared || base.join(relative).canonicalize()? == base.join(declared).canonicalize()?,
            "SQL calibration sidecar differs from the bound fit archive"
        );
        if let Some(expected) = &capture.activations_safetensors_sha256 {
            ensure!(expected.trim().eq_ignore_ascii_case(&binding.raw_safetensors_sha256),
                "SQL calibration sidecar digest differs from the bound fit archive");
        }
        Ok(Cow::Borrowed(matrices))
    })
}

struct CalibrationSource<'a> {
    input: &'a Path,
    slots: &'a [CategorySlotObligationSpec],
    revision: Option<&'a str>,
    sql_obligations: Option<&'a [PipeSlotObligationSpec]>,
}

fn bind_calibration<'a>(
    source: CalibrationSource<'_>,
    allocation: &RegisterAllocationPlan,
    stage: &CaptureStageSpec,
    registry: &mut CaptureRegistry,
    installed: &Path,
    evidence: &FitEvidence,
    load_archive: impl FnOnce() -> Result<Cow<'a, SidecarRowMatrices>>,
) -> Result<()> {
    let input = source.input;
    let mut state = registry.calibration_operands();
    let selected: Vec<_> = allocation.allocated_wires.iter()
        .filter(|leaf| stage.receiver_groups.contains(&leaf.coalesce_group_id)).collect();
    ensure!(!selected.is_empty(), "live calibration stage has no allocated receivers");
    let mut declared = BTreeMap::<&str, &CategorySlotObligationSpec>::new();
    for ob in source
        .slots
        .iter()
        .filter(|o| o.physical_capture.is_some() || o.contrastive_stance.is_some())
    {
        ensure!(
            declared.insert(&ob.obligation_id, ob).is_none(),
            "duplicate physical capture {}",
            ob.obligation_id
        );
    }
    let needs_archive = selected.iter().any(|leaf| {
        declared
            .get(leaf.label.as_str())
            .and_then(|o| o.physical_capture.as_ref())
            .is_some_and(|ev| ev.target_direction.is_some())
    });
    let archive = needs_archive.then(load_archive).transpose()?;
    for leaf in selected {
        let layer = LayerIndex::new(leaf.host_mlp_layer);
        ensure!(
            leaf.span.mount == stage.mount
                && stage.triggers.contains(&(leaf.wire.trigger(), layer)),
            "live receiver layer or bank differs from {}",
            leaf.label
        );
        let declared_axis = declared_target(leaf.wire.organ());
        if let Some(obligations) = source.sql_obligations {
            PipeSlotObligationSpec::for_allocated_leaf(obligations, leaf)?;
            if let Some(direction) = evidence.measured_sql_readout(leaf)? {
                let row = direction.direction().with_context(|| format!("{}: selected SQL readout is unavailable", leaf.label))?;
                state.bind_target_direction(&leaf.label, layer, row.to_vec())?;
            }
        }
        let Some(ob) = declared.get(leaf.label.as_str()) else {
            if let Organ::DampHeadwind { passed_twin, .. } = leaf.wire.organ() {
                if let Some(pairs) = evidence.physical_histories.entry_headwinds.get(&leaf.label) {
                    let h = &evidence.physical_histories;
                    let ids = h.rows.get(&leaf.label).context("entry headwind lacks source histories")?;
                    let labels = evidence.stages.get(&leaf.label).context("entry headwind lacks native labels")?;
                    let mut known = BTreeSet::new();
                    let mut pair_ids = BTreeSet::new();
                    let portia_core::MountPolicy::DynamicBank(bank) = leaf.span.mount else {
                        anyhow::bail!("paired headwind requires a logical bank");
                    };
                    for pair in pairs {
                        let [bad,good]=pair.cursors;
                        let failed=h.tapes.get(bad).context("entry headwind failed cursor missing")?;
                        let passed=h.tapes.get(good).context("entry headwind passed cursor missing")?;
                        use crate::cartridge_compile::gpu_fit::EvidenceRole::{Positive,Negative};
                        ensure!(failed.role==Positive && passed.role==Negative && failed.world_id == passed.world_id && failed.fold==passed.fold
                            && failed.pack==passed.pack && failed.spans!=passed.spans && known.insert(&failed.world_id) && !pair.source.is_empty()
                            && [failed,passed].iter().all(|r| r.intervention.is_none() && r.spans.last().is_some_and(|s|s.requested_bank==bank)),
                            "invalid matched headwind world, fold or logical source bank");
                        pair_ids.extend([bad,good]);
                    }
                    ensure!(ids.len()==labels.len() && ids.iter().zip(labels).filter(|(_,l)|l.role!=crate::cartridge_compile::gpu_fit::EvidenceRole::Background)
                            .map(|(i,_)|i.context("unobserved thought cursor")).collect::<Result<BTreeSet<_>>>()? == pair_ids,
                        "native headwind pairs differ from the captured fit/guard rows");
                    if !state.measured_directions.contains_key(&(leaf.label.clone(),layer)) {
                        let failed=registry.resolve(leaf.wire.trigger(),layer)?.pos_residuals.mean_row();
                        let passed=registry.resolve((*passed_twin).into(),layer)?.pos_residuals.mean_row();
                        ensure!(failed.len()==passed.len(),"entry headwind residual widths differ");
                        let axis:Vec<_>=failed.iter().zip(&passed).map(|(f,p)|f-p).collect();
                        let unit=crate::numerics::normalize_unit_vec(&axis).context("matched headwind has no failed-minus-passed direction")?;
                        state.bind_target_direction(&leaf.label,layer,unit)?;
                    }
                }
            }
            if matches!(leaf.wire.organ(), Organ::MarginAssist { .. }) {
                let rail = evidence.receiver_rails.get(&leaf.label).context("missing rail for the scoped pre-MLP receiver")?;
                let source_dir=input.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
                ensure!(crate::export_safetensors::receiver_rail_capture_layer(source_dir,rail)?==layer,
                    "{}: measured rail consumer and placed margin layer differ",leaf.label);
                let index = allocation.allocated_wires.iter().position(|w| w.label==leaf.label).context("unallocated margin receiver")?;
                let trace = registry.observed_margins.get(&index).context("missing actual final-logit observations at the registered pivot")?;
                ensure!(trace.contrast==crate::lowering::online::margin::NativeContrast::registered(evidence,leaf)?,"archived output contrast or margin floor differs from registered SQL target");
                let key=(leaf.wire.trigger(),layer);
                let rows=trace.rows(registry.resolve(key.0,key.1)?)?;
                state.fit_installed_margin(key.0,key.1,installed,rail,&rows)?;
            }
            if let Some(axis) = declared_axis {
                let width = registry
                    .resolve(leaf.wire.trigger(), layer)?
                    .on_cursor_pre_mlp
                    .hidden_dim();
                state.target_direction(&leaf.label, layer, axis, width)?;
            }
            continue;
        };
        if let Some(stance) = &ob.contrastive_stance {
            let mount = ob.mount.as_ref().map_or(MountPolicy::PermanentStatic, super::super::MountTarget::policy);
            ensure!(ob.physical_capture.is_none() && ob.layer_idx == layer.get() && mount == leaf.span.mount,
                "stance calibration differs from its allocated layer or mount");
            if mount == MountPolicy::DynamicBank(portia_core::CartridgeBank::ThinkingStance) {
                let super::super::stance_capture::StanceCaptureInput::CalibrationFiles(files) = stance else {
                    bail!("thought-entry stage requires registered fragments");
                };
                ensure!(evidence.physical_histories.precommitment.get(&leaf.label) == Some(&files.fragment_sha256),
                    "stance calibration differs from registered fragment identities");
                let habit = super::super::stance_capture::precommitment::entry_habit(&leaf.label)?;
                let revision = source.revision.context("stance requires a checkpoint revision")?;
                let (fit, _) = stance.resolve(input.parent().unwrap_or(Path::new(".")), &Default::default(), revision, layer.get(), Some(habit))?;
                state.bind_target_direction(&leaf.label, layer, fit.direction)?;
            }
            let width = registry.resolve(leaf.wire.trigger(), layer)?.on_cursor_pre_mlp.hidden_dim();
            state.target_direction(&leaf.label, layer, declared_axis.context("stance requires a rotation target")?, width)?;
            continue;
        }
        let ev = ob
            .physical_capture
            .as_ref()
            .context("missing physical capture")?;
        ensure!(
            ob.layer_idx == layer.get()
                && ob.mount.as_ref().map_or(
                    MountPolicy::PermanentStatic,
                    super::super::MountTarget::policy
                ) == leaf.span.mount
                && ev.captured_after_layers == stage.upstream_mounted_layers,
            "physical calibration provenance differs from {}",
            leaf.label
        );
        let width = registry
            .resolve(leaf.wire.trigger(), layer)?
            .on_cursor_pre_mlp
            .hidden_dim();
        if let Some(archive) = &archive {
            bind_direction(&mut state, leaf, ev, archive, width)?;
        }
        if let Some(axis) = declared_axis {
            state.target_direction(&leaf.label, layer, axis, width)?;
        }
        match (&ev.margin_assist, leaf.wire.organ()) {
            (Some(env), Organ::MarginAssist { target_dir, .. }) => {
                if env.homogeneous_rail.is_some() {
                    state.bind_installed_margin_assist(
                        leaf.wire.trigger(),
                        layer,
                        env.clone(),
                        installed,
                    )?;
                } else {
                    ensure!(
                        !target_dir.is_empty(),
                        "delegated margin requires a homogeneous rail"
                    );
                    state.bind_margin_assist(leaf.wire.trigger(), layer, env.clone());
                }
            }
            (None, Organ::MarginAssist { .. }) | (Some(_), _) => {
                bail!("wrong margin calibration for {}", leaf.label)
            }
            _ => {}
        }
        if let Some(hw) = &ev.headwind {
            ensure!(
                matches!(leaf.wire.organ(), Organ::DampHeadwind { .. }),
                "headwind guard bound to another organ"
            );
            if let Some(prior) = state
                .expected_headwind
                .insert((leaf.wire.trigger(), layer), hw.clone())
            {
                ensure!(
                    prior == *hw,
                    "conflicting headwind guard custody for {}",
                    leaf.label
                );
            }
        }
    }
    registry.accept_calibration_operands(state);
    Ok(())
}
