//! One-sided order-statistic bounds for a new exchangeable physical world. Multiple rows
//! from a single root contribute only its worst signed response.
use super::*;
use crate::cartridge_compile::PipeSlotObligationSpec;
use crate::wire::WireCartridgeManifestJson;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub(in crate::cartridge_compile::gpu_fit) fn fisher(
    prepared: &PreparedFit,
    stage: &FitStage,
    ob: &PipeSlotObligationSpec,
    manifest: &WireCartridgeManifestJson,
) -> Result<BTreeMap<String, f64>> {
    let mut output = BTreeMap::new();
    let evidence = prepared
        .operation_rows
        .get(&stage.key)
        .context("missing Fisher world provenance")?;
    let group = evidence.iter().any(|r| r.fold == EvidenceFold::Guard);
    if !group {
        return Ok(output);
    }
    let entries = super::relational::comounted(manifest, ob.mount.policy(), stage.layer);
    ensure!(!entries.is_empty(), "no physically mounted Fisher rows");
    let norm = crate::numerics::dot_f64(&ob.v_target, &ob.v_target).sqrt();
    ensure!(norm > 0., "missing signed Fisher target");
    let mut positive = BTreeMap::<&str, f64>::new();
    let mut negative = BTreeMap::<&str, f64>::new();
    let mut max_background = 0.0_f64;
    for (role, selected, physical) in [
        (
            EvidenceRole::Positive,
            &stage.selectors.guard_positive,
            &ob.positive_prompt_indices,
        ),
        (
            EvidenceRole::Negative,
            &stage.selectors.guard_negative,
            &ob.negative_prompt_indices,
        ),
        (
            EvidenceRole::Background,
            &stage.selectors.guard_background,
            &ob.background_prompt_indices,
        ),
    ] {
        ensure!(
            selected.len() <= physical.len(),
            "Fisher guard selectors exceed capture rows"
        );
        if selected.is_empty() {
            continue;
        }
        let indices = &physical[physical.len() - selected.len()..];
        let states = prepared
            .capture
            .extract_pre_mlp_rows(stage.layer, indices)?;
        for (&idx, x) in selected.iter().zip(states) {
            let source = evidence
                .get(idx)
                .context("Fisher guard row outside measured evidence")?;
            ensure!(
                source.fold == EvidenceFold::Guard && source.role == role,
                "Fisher guard row crosses a signed fold"
            );
            let mut delta = vec![0.0; x.len()];
            for entry in &entries {
                for (value, change) in delta.iter_mut().zip(entry.eval_delta_h(&x)?) {
                    *value += change;
                }
            }
            let leak = crate::numerics::dot_f64(&delta, &delta).sqrt();
            match role {
                EvidenceRole::Positive => {
                    let effect = crate::numerics::dot_f64(&delta, &ob.v_target) / norm;
                    positive
                        .entry(&source.world_id)
                        .and_modify(|v| *v = v.min(effect))
                        .or_insert(effect);
                }
                EvidenceRole::Negative => {
                    negative
                        .entry(&source.world_id)
                        .and_modify(|v| *v = v.max(leak))
                        .or_insert(leak);
                }
                EvidenceRole::Background => max_background = max_background.max(leak),
            }
        }
    }
    for (role, values) in [("on", &positive), ("off", &negative)] {
        if values.is_empty() {
            continue;
        }
        output.insert(format!("guard_{role}_worlds"), values.len() as f64);
        output.insert(
            format!("guard_{role}_order_statistic_nominal_coverage"),
            values.len() as f64 / (1 + values.len()) as f64,
        );
    }
    if let Some(lower) = positive.values().copied().reduce(f64::min) {
        ensure!(
            lower > 0.,
            "installed patch reverses a held-out world's signed Fisher target"
        );
        output.insert("guard_lower_signed_write".into(), lower);
    }
    if let Some(upper) = negative.values().copied().reduce(f64::max) {
        output.insert("guard_upper_off_l2".into(), upper);
    }
    output.insert("guard_max_background_l2".into(), max_background);
    Ok(output)
}

/// Measure the fitted row alone and the full mounted write after rounding both the
/// installed native projection and the enlarged projection on identical guard inputs.
#[allow(clippy::too_many_arguments)]
pub(in crate::cartridge_compile::gpu_fit) fn fisher_deployed(
    prepared: &PreparedFit,
    stage: &FitStage,
    ob: &PipeSlotObligationSpec,
    manifest: &WireCartridgeManifestJson,
    report: &crate::lowering::StageInterferenceReport,
    archive: &crate::lowering::StageEvidenceArchive,
    group_id: usize,
    native: &crate::discovery::DownstreamSwigluBlock,
) -> Result<BTreeMap<String, f64>> {
    use crate::lowering::{ReceiverInput, StagePass};
    use portia_core::{MountPolicy, WireBankKey};

    let group = prepared
        .allocation
        .coalesced_groups
        .get(group_id)
        .context("absent Fisher group")?;
    let [index] = group.member_wire_indices.as_slice() else {
        anyhow::bail!("unallocated Fisher interval")
    };
    ensure!(
        prepared.wire_stage_keys.get(*index) == Some(&stage.key)
            && stage.key == ob.obligation_id
            && matches!(stage.kernel, FitKernel::FisherDiode { .. })
            && group.host_mlp_layer == stage.layer.get()
            && ob.layer == stage.layer
            && group.mount_policy == ob.mount.policy()
            && native.layer_idx == stage.layer.get()
            && native.intermediate_size == manifest.base_intermediate_size
            && !manifest
                .native_slot_replacements
                .iter()
                .any(|e| e.layer_index == native.layer_idx),
        "Fisher guard differs from its installed host or declared receiver"
    );
    let (lo, hi) =
        ob.resolve_physical_slot_bounds(manifest.base_intermediate_size, manifest.widened_slots)?;
    ensure!(
        (lo, hi)
            == (
                manifest.base_intermediate_size + group.rel_slot_lo,
                manifest.base_intermediate_size + group.rel_slot_hi
            ),
        "Fisher guard addresses another allocated interval"
    );
    let layers = match group.mount_policy {
        MountPolicy::PermanentStatic => &manifest.permanent_static,
        MountPolicy::DynamicBank(b) => manifest
            .banks
            .get(&WireBankKey(b))
            .context("missing Fisher bank")?,
    };
    let mut own = layers
        .get(&stage.layer)
        .into_iter()
        .flatten()
        .filter(|e| (e.slot_lo, e.slot_hi) == (lo, hi));
    let selected = own.next().context("missing allocated Fisher row")?;
    ensure!(own.next().is_none(), "ambiguous allocated Fisher row");
    let declared = report
        .stages
        .iter()
        .find(|s| s.receiver_groups.contains(&group_id))
        .context("missing Fisher deployed stage")?;
    let pass = if declared.deployed_groups == declared.predecessor_groups {
        StagePass::Predecessors
    } else {
        StagePass::Deployed
    };
    let (observed, _, _) = archive.stage_observation(
        &prepared.circuit,
        &prepared.allocation,
        group_id,
        pass,
        &prepared.stage_directory,
        &prepared.request.plan_sha256,
        prepared
            .request
            .checkpoint
            .compatibility
            .checkpoint_config_sha256(),
    )?;
    ensure!(
        observed.replay.executable_sha256 == declared.deployed_executable_sha256,
        "Fisher guards belong to another deployed executable"
    );
    if matches!(
        stage.kernel,
        FitKernel::FisherDiode {
            target_column: None,
            ..
        }
    ) {
        let leaf = &prepared.allocation.allocated_wires[*index];
        let Organ::ResidualRotation {
            target_dir, angle, ..
        } = leaf.wire.organ()
        else {
            anyhow::bail!("Fisher interval has no declared rotation");
        };
        let registered = observed.registry.target_direction(
            &leaf.label,
            stage.layer,
            target_dir,
            native.hidden_dim,
        )?;
        ensure!(
            registered
                .iter()
                .map(|v| v * angle.radians().signum())
                .eq(ob.v_target.iter().copied()),
            "deployed Fisher target differs from its registered signed direction"
        );
    }
    let axis = crate::numerics::normalize_unit_vec(&ob.v_target)
        .context("invalid Fisher signed target")?;
    ensure!(
        axis.len() == native.hidden_dim,
        "Fisher signed target width differs from installed host"
    );
    let captures = observed.registry.resolve(group.trigger, stage.layer)?;
    let evidence = prepared
        .operation_rows
        .get(&stage.key)
        .context("absent Fisher row enrollment")?;
    let leak_ceiling = manifest
        .bisimulation_receipt
        .as_ref()
        .map_or(crate::wire::DEFAULT_SWIGLU_LEAK_CEILING, |r| r.leak_ceiling);
    let mut bounds = BTreeMap::new();
    for (role, name, metric, selectors) in [
        (
            EvidenceRole::Positive,
            "on",
            "lower_signed_write",
            &stage.selectors.guard_positive,
        ),
        (
            EvidenceRole::Negative,
            "off",
            "upper_off_l2",
            &stage.selectors.guard_negative,
        ),
        (
            EvidenceRole::Background,
            "background",
            "max_background_l2",
            &stage.selectors.guard_background,
        ),
    ] {
        let mut enrolled = BTreeMap::new();
        for &idx in selectors {
            let r = evidence
                .get(idx)
                .context("Fisher guard outside registered rows")?;
            ensure!(
                r.fold == EvidenceFold::Guard && r.role == role,
                "Fisher selector crosses a guard role or fold"
            );
            *enrolled
                .entry((r.pack.as_str(), r.world_id.as_str()))
                .or_insert(0_usize) += 1;
        }
        let positive = role == EvidenceRole::Positive;
        let (input, values) = if positive {
            (
                ReceiverInput::On(group.trigger, stage.layer),
                &captures.on_cursor_pre_mlp,
            )
        } else {
            (
                ReceiverInput::Off(group.trigger, stage.layer),
                &captures.off_cursor_pre_mlp,
            )
        };
        let histories = &observed
            .replay
            .histories
            .iter()
            .find(|h| h.input == input)
            .context("missing deployed Fisher guard histories")?
            .rows;
        let mut worlds = BTreeSet::new();
        let mut worst = if positive {
            [f64::INFINITY; 2]
        } else {
            [0.0_f64; 2]
        };
        for (i, h) in histories
            .iter()
            .enumerate()
            .filter(|(_, h)| h.fold == EvidenceFold::Guard && h.role == role)
        {
            let remaining = enrolled
                .get_mut(&(h.pack.as_str(), h.world_id.as_str()))
                .context("unregistered Fisher deployed guard world")?;
            *remaining = remaining
                .checked_sub(1)
                .context("extra deployed guard cursor in Fisher world")?;
            worlds.insert(&h.world_id);
            let bank = h
                .spans
                .last()
                .context("empty Fisher guard history")?
                .requested_bank;
            let active = MountPolicy::DynamicBank(bank);
            ensure!(
                group.mount_policy.co_mounted_with(active),
                "Fisher receiver outside its guard mount"
            );
            let mut entries = super::relational::comounted(manifest, active, stage.layer);
            entries.sort_by_key(|e| e.slot_lo);
            ensure!(
                entries.windows(2).all(|w| w[0].slot_hi <= w[1].slot_lo),
                "overlapping co-mounted Fisher intervals"
            );
            let changes =
                fisher_effects(native, values.row(i), selected, &entries, &axis, positive)?;
            for (bound, value) in worst.iter_mut().zip(changes) {
                *bound = if positive {
                    bound.min(value)
                } else {
                    bound.max(value)
                };
            }
        }
        ensure!(
            enrolled.values().all(|&n| n == 0),
            "missing Fisher deployed guard cursors"
        );
        if worlds.is_empty() {
            ensure!(
                role == EvidenceRole::Background
                    || prepared.request.compilation_mode != CompilationMode::ReleaseSealed,
                "missing held-out Fisher guard worlds"
            );
            continue;
        }
        if !positive {
            ensure!(
                worst.into_iter().all(|v| v < leak_ceiling),
                "rounded Fisher {name} collateral exceeds its physical leak ceiling {leak_ceiling}"
            );
        }
        let n = worlds.len() as f64;
        bounds.insert(format!("guard_{name}_worlds"), n);
        bounds.insert(
            format!("guard_{name}_order_statistic_nominal_coverage"),
            n / (1. + n),
        );
        bounds.insert(format!("guard_owned_{metric}"), worst[0]);
        bounds.insert(format!("guard_{metric}"), worst[1]);
    }
    Ok(bounds)
}

fn fisher_effects(
    native: &crate::discovery::DownstreamSwigluBlock,
    x: &[f64],
    selected: &crate::wire::WireSlotEntryJson,
    mounted: &[&crate::wire::WireSlotEntryJson],
    axis: &[f64],
    positive: bool,
) -> Result<[f64; 2]> {
    let row = crate::solvers::mlp::actuation::MlpProjectionRow::from_native(native, x)?;
    let effects = [row.delta([selected])?, row.delta(mounted.iter().copied())?];
    let values = effects.map(|delta| {
        if positive {
            crate::numerics::dot_f64(&delta, axis)
        } else {
            crate::numerics::l2_norm(&delta)
        }
    });
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite deployed Fisher write"
    );
    ensure!(
        !positive || values.iter().all(|&v| v > 0.),
        "Fisher interval or co-mounted bank lost its rounded signed guard write"
    );
    Ok(values)
}

/// Explain a failed certificate when one physical neuron saw indistinguishable operands
/// for a learned positive and a registered held-out hard negative. This runs only
/// after the fit and its independent BF16 audit have failed.
pub(in crate::cartridge_compile::gpu_fit) fn indistinguishable_guard(
    prepared: &PreparedFit,
    obligations: &[PipeSlotObligationSpec],
) -> Option<String> {
    use crate::cartridge_compile::elaborate::on_cursor::OrientTrunkModeSets;
    let modes = OrientTrunkModeSets::from_obligations(obligations);
    for ob in obligations {
        let Some(stage) = prepared
            .request
            .stages
            .iter()
            .find(|s| s.key == ob.obligation_id)
        else {
            continue;
        };
        let rows = prepared.capture.activations.get(&ob.layer)?;
        let sources = prepared.operation_rows.get(&ob.obligation_id)?;
        let bits = |index: usize| -> Option<Vec<u16>> {
            Some(
                rows.get(index)?
                    .iter()
                    .map(|&x| half::bf16::from_f64(x).to_bits())
                    .collect(),
            )
        };
        let positives: BTreeMap<_, _> = stage
            .selectors
            .fit_positive
            .iter()
            .zip(&ob.positive_prompt_indices)
            .filter_map(|(&ordinal, &row)| Some((bits(row)?, sources.get(ordinal)?)))
            .collect();
        let hard = modes.resolve_bisim_neg_indices(ob);
        let guard_indices = ob
            .negative_prompt_indices
            .get(stage.selectors.fit_negative.len()..)?;
        for (&ordinal, &index) in stage.selectors.guard_negative.iter().zip(guard_indices) {
            if !hard.contains(&index) {
                continue;
            }
            if let Some(pos) = positives.get(&bits(index)?) {
                let neg = sources.get(ordinal)?;
                return Some(format!("{} layer {} received identical BF16 pre-MLP inputs for fit positive world {} row {} and guard negative world {} row {}", ob.obligation_id, ob.layer, pos.world_id, pos.row, neg.world_id, neg.row));
            }
        }
    }
    None
}

#[test]
fn fisher_cannot_borrow_a_signed_write_lost_to_native_rounding_or_a_mount() -> Result<()> {
    use crate::{discovery::DownstreamSwigluBlock, numerics::StateMatrix, wire::WireSlotEntryJson};
    let native_row = |v| StateMatrix::from_rows("Fisher rounding fixture", &[vec![v]]);
    let native = DownstreamSwigluBlock::try_new(
        0,
        vec![1.],
        native_row(1.)?,
        native_row(1.)?,
        native_row(2048.)?,
    )?;
    let entry = |slot, scalar| WireSlotEntryJson {
        slot_lo: slot,
        slot_hi: slot + 1,
        w_gate: vec![vec![1.]],
        w_up: vec![vec![1.]],
        w_down: vec![vec![scalar]],
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: false,
        pass_scale: [1.; 3],
    };
    let tiny = entry(1, 0.1);
    let active = entry(2, 64.);
    let opposite = entry(1, -64.);
    let x = [1.];
    assert!(tiny.eval_delta_h(&x)?[0] > 0.);
    assert!(fisher_effects(&native, &x, &tiny, &[&tiny, &active], &x, true).is_err());
    assert!(fisher_effects(&native, &x, &active, &[&opposite, &active], &x, true).is_err());
    let useful = fisher_effects(&native, &x, &active, &[&tiny, &active], &x, true)?;
    assert!(useful.iter().all(|&v| v > 0.));
    Ok(())
}
