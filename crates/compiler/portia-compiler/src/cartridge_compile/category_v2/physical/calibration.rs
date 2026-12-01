//! Calibration operands shared by offline realization and live staged capture.
use super::super::{CategorySlotObligationSpec, CategoryV2CompileInputSpec};
use super::*;
use crate::cartridge_compile::{CompileCartridgeInputSpec, PipeSlotObligationSpec};
use crate::ir::lowered_plan::{SidecarBindingReceipt, SidecarRowMatrices};
use crate::ir::{regalloc::AllocatedWireLeaf, CaptureStageSpec};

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
) -> Result<()> {
    let mut state = registry.calibration_operands();
    let rows = allocation
        .allocated_wires
        .iter()
        .filter(|leaf| stage.receiver_groups.contains(&leaf.coalesce_group_id));
    let selected: Vec<_> = rows.collect();
    if selected.is_empty() {
        bail!("live calibration stage has no allocated receivers");
    }
    let sql_owned;
    let mut sql_readouts = None;
    let sql_receipts;
    let (options, bindings) = if let Some(category) = category {
        (
            &category.options,
            category.plan.lowered().sidecar_bindings.as_slice(),
        )
    } else {
        let mut source: CompileCartridgeInputSpec =
            serde_json::from_reader(std::fs::File::open(input)?)?;
        source.hydrate_fit_readouts(input, Some(installed))?;
        sql_readouts = Some((source.fit_evidence, source.obligations.unwrap_or_default()));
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
            activations_safetensors: source.activations_safetensors,
            activations_safetensors_sha256: source.activations_safetensors_sha256,
            ..Default::default()
        };
        (&sql_owned, sql_receipts.as_slice())
    };
    let mut declared = BTreeMap::<&str, &CategorySlotObligationSpec>::new();
    for ob in options
        .slot_obligations
        .iter()
        .filter(|o| o.physical_capture.is_some())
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
    let archive = if needs_archive {
        ensure!(
            !bindings.is_empty()
                || options.activations_safetensors_sha256.is_some()
                || options.activations_logical_sha256.is_some(),
            "live physical readout requires a bound sidecar digest"
        );
        Some(
            super::super::spec::bind_capture_bindings(input, options, bindings)?
                .context("missing signed auxiliary row archive")?,
        )
    } else {
        None
    };
    for leaf in selected {
        let layer = LayerIndex::new(leaf.host_mlp_layer);
        ensure!(
            leaf.span.mount == stage.mount
                && stage.triggers.contains(&(leaf.wire.trigger(), layer)),
            "live receiver layer or bank differs from {}",
            leaf.label
        );
        let declared_axis = declared_target(leaf.wire.organ());
        if let Some((evidence, obligations)) = &sql_readouts {
            let _ = PipeSlotObligationSpec::for_allocated_leaf(obligations, leaf)?;
            if let Some(direction) = evidence.measured_sql_readout(leaf)? {
                let row = direction.direction.as_ref().with_context(|| format!("{}: selected degenerate SQL readout", leaf.label))?;
                state.bind_target_direction(&leaf.label, layer, row.clone())?;
            }
        }
        let Some(ob) = declared.get(leaf.label.as_str()) else {
            if matches!(leaf.wire.organ(), Organ::MarginAssist { .. }) {
                let (evidence, _) = sql_readouts.as_ref().context("a measured margin needs its registered native readout")?;
                let rail = evidence.receiver_rails.get(&leaf.label).context("missing rail for the scoped pre-MLP receiver")?;
                let index = allocation.allocated_wires.iter().position(|w| w.label==leaf.label).context("unallocated margin receiver")?;
                let trace = registry.observed_margins.get(&index).context("missing actual final-logit observations at the registered pivot")?;
                let contrast = evidence.measured_sql_readout(leaf)?.and_then(|r|r.contrast.as_ref()).context("missing physical token contrast")?;
                ensure!(trace.contrast==crate::lowering::online::margin::NativeContrast::from_readout(contrast)?,"archived output token contrast differs from registered SQL target");
                let key=(leaf.wire.trigger(),layer);
                let rows=trace.rows(registry.resolve(key.0,key.1)?)?;
                let envelope=if let Some(frozen)=state.margin_assists.get(&key) {
                    ensure!(frozen.homogeneous_rail.as_deref()==Some(rail),"counterfactual substituted another margin rail");
                    rows.verify(frozen)?;
                    frozen.clone()
                } else {
                    let reader=CaptureRegistry::installed_margin_reader(installed,layer,rail)?;
                    rows.fit(rail,reader.into_iter().map(f64::from).collect())?
                };
                state.bind_installed_margin_assist(key.0,key.1,envelope,installed)?;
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
            bind_direction(&mut state, leaf, ev, &archive.matrices, width)?;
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
