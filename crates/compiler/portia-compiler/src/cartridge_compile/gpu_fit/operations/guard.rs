//! One-sided order-statistic bounds for a new exchangeable physical world. Multiple rows
//! from a single root contribute only its worst signed response.
use super::*;
use crate::cartridge_compile::PipeSlotObligationSpec;
use crate::wire::WireCartridgeManifestJson;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use crate::lowering::{CaptureHistory, ReceiverInput, StageInterferenceReceipt, StageInterferenceReport};
use portia_core::MountPolicy;

fn signed_cursor<'a>(p: &'a PreparedFit, stage: &FitStage, ordinal: usize, role: EvidenceRole) -> Result<Option<&'a CaptureHistory>> {
    let Some(indices) = p.fisher_histories.get(&stage.key) else { return Ok(None) };
    let Some(i) = indices.get(ordinal).context("Fisher cursor outside its signed registration")? else { return Ok(None) };
    let row = p.operation_rows.get(&stage.key).and_then(|v| v.get(ordinal)).context("unregistered Fisher guard row")?;
    let h = p.stage_replay.as_ref().and_then(|a| a.histories.get(*i)).context("unregistered Fisher guard tape")?;
    ensure!(h.role == role && row.role == role && h.fold == EvidenceFold::Guard && row.fold == h.fold
        && row.pack == h.pack && row.world_id == h.world_id, "Fisher cursor differs from its signed guard duty");
    Ok(Some(h))
}

struct Command<'a> {
    slots: (usize, usize),
    mount: MountPolicy,
    verification_row: usize,
    cursor: &'a CaptureHistory,
}

/// Every exception names an observed positive from the sibling's own fitted Guard selectors.
/// Deployed passes additionally share the actual mounted executable and effective bank history.
fn sibling_commands<'a>(p: &'a PreparedFit, subject: &FitStage, deployed: Option<(&StageInterferenceReport, &StageInterferenceReceipt)>) -> Result<Vec<Command<'a>>> {
    let Some(archive) = &p.stage_replay else { return Ok(Vec::new()) };
    let schedule = deployed.map(|_| p.circuit.capture_plan_for_groups(archive.retained_groups.as_ref())).transpose()?;
    let mut commands = Vec::new();
    for sibling in p.request.stages.iter().filter(|s| s.layer == subject.layer && s.key != subject.key && p.fisher_histories.contains_key(&s.key) && matches!(s.kernel, FitKernel::FisherDiode { .. })) {
        let Some(ob) = p.obligations.get(&sibling.key) else { continue };
        let slots = ob.resolve_physical_slot_bounds(p.base_intermediate_size, p.widened_slots)?;
        let mount = ob.mount.policy();
        let Some(index) = p.wire_stage_keys.iter().position(|k| k == &sibling.key) else { continue };
        let leaf = &p.allocation.allocated_wires[index];
        let group = &p.allocation.coalesced_groups[leaf.coalesce_group_id];
        ensure!(group.member_wire_indices.as_slice() == [index] && group.host_mlp_layer == sibling.layer.get() && group.mount_policy == mount
            && slots == (p.base_intermediate_size + group.rel_slot_lo, p.base_intermediate_size + group.rel_slot_hi), "Fisher sibling differs from its allocated site");
        let observed = if let Some((report, receiver)) = deployed {
            if !receiver.deployed_groups.contains(&group.group_id) { continue; }
            let staged = report.stages.iter().find(|s| s.receiver_groups.contains(&group.group_id)).context("missing sibling deployed stage")?;
            if staged.deployed_executable_sha256 != receiver.deployed_executable_sha256 { continue; }
            let arm = archive.stages.iter().find(|s| s.receiver_groups == staged.receiver_groups).context("missing sibling archived stage")?;
            let pass = if staged.deployed_groups == staged.predecessor_groups { &arm.predecessor } else { arm.deployed.as_ref().context("missing sibling deployed pass")? };
            ensure!(pass.executable_sha256 == staged.deployed_executable_sha256, "sibling guard mount differs from its verified deployed executable");
            let stage = schedule.as_ref().and_then(|p| p.stages.iter().find(|s| s.receiver_groups == staged.receiver_groups)).context("missing physical sibling receiver schedule")?;
            let on = stage.receiver_inputs(&p.allocation).iter().position(|k| *k == ReceiverInput::On(group.trigger, sibling.layer)).context("missing sibling on-cursor hook")?;
            Some(&pass.inputs.get(on).context("missing sibling on-cursor enrollment")?.history_indices)
        } else { None };
        let positives = &sibling.selectors.guard_positive;
        ensure!(ob.positive_prompt_indices.len() == sibling.selectors.fit_positive.len() + positives.len(), "incomplete sibling Fisher positive enrollment");
        for (&ordinal, &verification_row) in positives.iter().zip(&ob.positive_prompt_indices[sibling.selectors.fit_positive.len()..]) {
            let Some(mut cursor) = signed_cursor(p, sibling, ordinal, EvidenceRole::Positive)? else { continue };
            if let Some(ids) = observed {
                let mut matching = ids.iter().filter_map(|&id| archive.histories.get(id)).filter(|h| h.same_requested_cursor(cursor));
                let actual = matching.next().context("registered Fisher sibling absent from its deployed positive pass")?;
                ensure!(matching.next().is_none(), "ambiguous deployed Fisher positive");
                cursor = actual;
            }
            commands.push(Command { slots, mount, verification_row, cursor });
        }
    }
    Ok(commands)
}

fn commanded_slots(commands: &[Command<'_>], cursor: &CaptureHistory, active: MountPolicy, verification_row: Option<usize>) -> BTreeSet<(usize, usize)> {
    commands.iter().filter(|c| c.mount.co_mounted_with(active) && verification_row.is_none_or(|row| row == c.verification_row)
        && c.cursor.same_physical_cursor(cursor)).map(|c| c.slots).collect()
}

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
    let own = ob.resolve_physical_slot_bounds(manifest.base_intermediate_size, manifest.widened_slots)?;
    ensure!(entries.iter().filter(|e| (e.slot_lo, e.slot_hi) == own).count() == 1, "absent or ambiguous Fisher receiver interval");
    let norm = crate::numerics::dot_f64(&ob.v_target, &ob.v_target).sqrt();
    ensure!(norm > 0., "missing signed Fisher target");
    let mut positive = BTreeMap::<&str, f64>::new();
    let mut owned_lower = f64::INFINITY;
    let mut negative = BTreeMap::<&str, f64>::new();
    let mut max_background = 0.0_f64;
    let commands = sibling_commands(prepared, stage, None)?;
    let mut uncommanded_off = 0.0_f64;
    let mut uncommanded_bg = 0.0_f64;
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
        for ((&idx, &verification_row), x) in selected.iter().zip(indices).zip(states) {
            let source = evidence
                .get(idx)
                .context("Fisher guard row outside measured evidence")?;
            ensure!(
                source.fold == EvidenceFold::Guard && source.role == role,
                "Fisher guard row crosses a signed fold"
            );
            let mut delta = vec![0.0; x.len()];
            let mut uncommanded = vec![0.0; x.len()];
            let mut largest_interval = 0.0_f64;
            let allowed = match (role, signed_cursor(prepared, stage, idx, role)?) {
                (EvidenceRole::Negative | EvidenceRole::Background, Some(h)) => {
                    let bank = h.spans.last().context("empty Fisher guard cursor")?.requested_bank;
                    commanded_slots(&commands, h, MountPolicy::DynamicBank(bank), Some(verification_row))
                }
                _ => BTreeSet::new(),
            };
            for entry in &entries {
                let commanded = allowed.contains(&(entry.slot_lo, entry.slot_hi));
                let write = entry.eval_delta_h(&x)?;
                if role == EvidenceRole::Positive && (entry.slot_lo, entry.slot_hi) == own {
                    let signed = crate::numerics::dot_f64(&write, &ob.v_target) / norm;
                    ensure!(signed.is_finite() && signed > 0., "{}: isolated Fisher receiver lost its held-out positive write", stage.key);
                    owned_lower = owned_lower.min(signed);
                }
                if !commanded { largest_interval = largest_interval.max(crate::numerics::l2_norm(&write)); }
                for (i, change) in write.into_iter().enumerate() {
                    delta[i] += change;
                    if !commanded { uncommanded[i] += change; }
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
                    uncommanded_off = uncommanded_off.max(largest_interval.max(crate::numerics::l2_norm(&uncommanded)));
                    negative
                        .entry(&source.world_id)
                        .and_modify(|v| *v = v.max(leak))
                        .or_insert(leak);
                }
                EvidenceRole::Background => {
                    max_background = max_background.max(leak);
                    uncommanded_bg = uncommanded_bg.max(largest_interval.max(crate::numerics::l2_norm(&uncommanded)));
                }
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
    if let Some((&world, &lower)) = positive.iter().min_by(|a, b| a.1.total_cmp(b.1)) {
        ensure!(
            lower > 0.,
            "installed patch reverses a held-out world's signed Fisher target for {} in {world} (signed write {lower})",
            stage.key
        );
        output.insert("guard_lower_signed_write".into(), lower);
        output.insert("guard_owned_lower_signed_write".into(), owned_lower);
    }
    if let Some(upper) = negative.values().copied().reduce(f64::max) {
        output.insert("guard_upper_off_l2".into(), upper);
        output.insert("guard_uncommanded_upper_off_l2".into(), uncommanded_off);
    }
    output.insert("guard_max_background_l2".into(), max_background);
    output.insert("guard_uncommanded_max_background_l2".into(), uncommanded_bg);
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
    let commands = sibling_commands(prepared, stage, Some((report, declared)))?;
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
        let registration = selectors.iter().map(|&idx| signed_cursor(prepared, stage, idx, role)).collect::<Result<Vec<_>>>()?;
        let mut worlds = BTreeSet::new();
        let mut worst = if positive {
            [f64::INFINITY; 3]
        } else {
            [0.0_f64; 3]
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
            let registered = registration.iter().flatten().any(|source| source.same_requested_cursor(h));
            ensure!(registered || registration.iter().any(Option::is_none), "deployed Fisher guard substituted a signed cursor");
            let allowed = if !positive && registered {
                let bank = h.spans.last().context("empty deployed Fisher guard cursor")?.bank;
                commanded_slots(&commands, h, MountPolicy::DynamicBank(bank), None)
            } else { BTreeSet::new() };
            let changes = fisher_effects(native, values.row(i), selected, &entries, &axis, positive, &allowed)?;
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
                worst[0] < leak_ceiling && worst[2] < leak_ceiling,
                "{}: rounded Fisher {name} exceeds physical leak ceiling {leak_ceiling} (owned {}, mounted {}, uncommanded {})", stage.key, worst[0], worst[1], worst[2]
            );
            bounds.insert(format!("guard_uncommanded_{metric}"), worst[2]);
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
    commanded: &BTreeSet<(usize, usize)>,
) -> Result<[f64; 3]> {
    let row = crate::solvers::mlp::actuation::MlpProjectionRow::from_native(native, x)?;
    let full = row.delta(mounted.iter().copied())?;
    let owned = row.delta([selected])?;
    let values = [&owned, &full].map(|delta| {
        if positive {
            crate::numerics::dot_f64(delta, axis)
        } else {
            crate::numerics::l2_norm(delta)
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
    let mut collateral = values[1];
    if !positive && !commanded.is_empty() {
        ensure!(!commanded.contains(&(selected.slot_lo, selected.slot_hi)), "a Fisher receiver cannot excuse its own write");
        let expected = row.delta(mounted.iter().copied().filter(|e| commanded.contains(&(e.slot_lo, e.slot_hi))))?;
        let difference: Vec<_> = full.iter().zip(expected).map(|(v, expected)| v - expected).collect();
        let remaining = row.delta(mounted.iter().copied().filter(|e| !commanded.contains(&(e.slot_lo, e.slot_hi))))?;
        collateral = crate::numerics::l2_norm(&difference).max(crate::numerics::l2_norm(&remaining));
        ensure!(collateral.is_finite(), "nonfinite uncommanded Fisher write");
    }
    if !positive {
        for entry in mounted.iter().copied().filter(|e| !commanded.contains(&(e.slot_lo, e.slot_hi))) {
            let isolated = crate::numerics::l2_norm(&row.delta([entry])?);
            ensure!(isolated.is_finite(), "nonfinite isolated Fisher collateral");
            collateral = collateral.max(isolated);
        }
    }
    Ok([values[0], values[1], collateral])
}

/// Explain a failed certificate when one physical neuron saw indistinguishable operands
/// for a learned positive and a registered held-out hard negative. This runs only
/// after the fit and its independent BF16 audit have failed.
pub(in crate::cartridge_compile::gpu_fit) fn indistinguishable_guard(
    prepared: &PreparedFit,
    obligations: &[PipeSlotObligationSpec],
) -> Option<String> {
    use crate::cartridge_compile::gpu_fit::fisher_geometry::OrientTrunkModeSets;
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
    let none = BTreeSet::new();
    assert!(fisher_effects(&native, &x, &tiny, &[&tiny, &active], &x, true, &none).is_err());
    assert!(fisher_effects(&native, &x, &active, &[&opposite, &active], &x, true, &none).is_err());
    let useful = fisher_effects(&native, &x, &active, &[&tiny, &active], &x, true, &none)?;
    assert!(useful.iter().all(|&v| v > 0.));
    let commanded = [(active.slot_lo, active.slot_hi)].into();
    let [owned, full, uncommanded] = fisher_effects(&native, &x, &tiny, &[&tiny, &active], &x, false, &commanded)?;
    assert_eq!((owned, uncommanded), (0., 0.));
    assert!(full > 0.);
    let unregistered = entry(3, 32.);
    let changed = fisher_effects(&native, &x, &tiny, &[&tiny, &active, &unregistered], &x, false, &commanded)?;
    assert!(changed[1] > full && changed[2] > 0.);
    let cancelling = entry(4, -32.);
    let cancelled = fisher_effects(&native, &x, &tiny, &[&tiny, &active, &unregistered, &cancelling], &x, false, &commanded)?;
    assert_eq!(cancelled[1], full);
    assert!(cancelled[2] > 0.);
    assert!(fisher_effects(&native, &x, &active, &[&tiny, &active], &x, false, &commanded).is_err());
    let bank = MountPolicy::DynamicBank(portia_core::CartridgeBank::OrientTrunk);
    let cursor: CaptureHistory = serde_json::from_value(serde_json::json!({
        "world_id":"a","pack":"original","fold":"guard","role":"positive",
        "spans":[{"requested_bank":"OrientTrunk","bank":"OrientTrunk","token_ids":[8]}]
    }))?;
    let commands = [Command { slots: (2, 3), mount: bank, verification_row: 4, cursor: &cursor }];
    let mut off = cursor.clone();
    off.role = EvidenceRole::Negative;
    assert_eq!(commanded_slots(&commands, &off, bank, Some(4)), commanded);
    assert!(commanded_slots(&commands, &off, bank, Some(3)).is_empty());
    off.spans[0].bank = portia_core::CartridgeBank::Base;
    assert!(commanded_slots(&commands, &off, bank, None).is_empty());
    Ok(())
}
