//! Lower registered semantic twins to native tensors after reforwarding their actual joined predecessor.
use super::*;
use crate::ir::lowered_plan::SidecarRowMatrices;
use crate::ir::Circuit;
use crate::lowering::{PinCapturePort, ReceiverInput, StagedNativeRow};

fn target(
    ports: &BTreeSet<PinCapturePort>,
    slot: portia_arch::ir_id::ClipboardSlotId,
    role: EvidenceRole,
) -> Result<Vec<f64>> {
    let on = role == EvidenceRole::Positive;
    let set = on && ports.contains(&PinCapturePort::Latch(slot));
    let clear = on
        && (ports.contains(&PinCapturePort::Discharge(slot))
            || ports.contains(&PinCapturePort::SpanClose));
    ensure!(
        !(set && clear),
        "same clipboard cursor sets and clears its register"
    );
    let read = on && ports.contains(&PinCapturePort::Read(slot));
    Ok(vec![
        if set || clear { 1. } else { -1. },
        if set {
            1.
        } else if clear {
            -1.
        } else {
            0.
        },
        if read { 1. } else { -1. },
        1.,
    ])
}

fn readout(
    rows: &[StagedNativeRow],
    histories: &[crate::lowering::CaptureHistory],
    width: usize,
) -> Result<Vec<f64>> {
    let mut sums = [vec![0.; width], vec![0.; width]];
    let mut counts = [0usize; 2];
    for r in rows {
        let history = histories
            .get(r.history_index)
            .context("unregistered semantic readout")?;
        if history.fold != EvidenceFold::Fit || history.role == EvidenceRole::Background {
            continue;
        }
        ensure!(r.values.len() == width, "semantic residual width changed");
        let i = usize::from(history.role == EvidenceRole::Positive);
        counts[i] += 1;
        for (sum, &x) in sums[i].iter_mut().zip(&r.values) {
            *sum += x;
        }
    }
    ensure!(
        counts.iter().all(|&n| n > 0),
        "semantic readout lacks a signed fit-world contrast"
    );
    let delta = sums[1]
        .iter()
        .zip(&sums[0])
        .map(|(p, n)| p / counts[1] as f64 - n / counts[0] as f64)
        .collect::<Vec<_>>();
    let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
    ensure!(
        norm.is_finite() && norm > 0.,
        "zero or nonfinite semantic readout"
    );
    Ok(delta.into_iter().map(|v| v / norm).collect())
}

/// The ridge solve acts only on the row space of the scoped fit activations.
fn fit_reader_span<'a>(
    rows: impl Iterator<Item = (EvidenceFold, &'a [f64])>,
) -> Result<Vec<Vec<f64>>> {
    let fit = rows
        .filter(|(fold, _)| *fold == EvidenceFold::Fit)
        .map(|(_, r)| r.to_vec())
        .collect::<Vec<_>>();
    let inputs = crate::numerics::StateMatrix::from_rows("semantic reader fit inputs", &fit)?;
    let subspace = crate::numerics::OrthonormalSubspace::from_row_space_svd(
        "semantic reader fit inputs",
        &inputs,
        f64::EPSILON,
        inputs.hidden_dim(),
    )?;
    ensure!(
        subspace.rank() > 0,
        "zero-rank semantic reader at its physical receiver"
    );
    Ok((0..subspace.rank())
        .map(|i| subspace.basis_col(i).to_vec())
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::cartridge_compile::gpu_fit) fn operands(
    k: &PlannedKernel,
    evidence: &FitEvidence,
    alloc: &RegisterAllocationPlan,
    circuit: &Circuit,
    stage_dir: &Path,
    source_dir: &Path,
    plan_hash: &str,
    checkpoint_sha: &str,
    capture: &SidecarRowMatrices,
) -> Result<(SidecarRowMatrices, Vec<usize>)> {
    let [FitReceiver::Clipboard { leaf, slot }] = k.receivers.as_slice() else {
        anyhow::bail!("semantic history names a non-clipboard receiver")
    };
    let wire = alloc
        .allocated_wires
        .iter()
        .find(|w| w.label == *leaf || w.wire.leaf_name.as_deref() == Some(leaf))
        .context("missing scoped native clipboard")?;
    let Organ::PinIntent { clipboard } = wire.wire.organ() else {
        anyhow::bail!("semantic receiver is not a native clipboard")
    };
    let symbols = IrDocument::from_allocation(alloc);
    let slot_id = clipboard
        .slots
        .iter()
        .find(|s| symbols.published_id(s.id) == Some(*slot))
        .context("semantic operation names an absent native slot")?
        .id;
    let archive = evidence
        .stage_replay
        .as_ref()
        .context("registered semantic controls require physical precursor replay")?;
    let staged = archive.predecessor_fit_rows(
        circuit,
        alloc,
        wire.coalesce_group_id,
        stage_dir,
        plan_hash,
        checkpoint_sha,
    )?;
    let mut matrices = SidecarRowMatrices::new();
    if let Some(rail) = evidence.receiver_rails.get(leaf) {
        ensure!(
            crate::export_safetensors::receiver_rail_capture_layer(source_dir, rail)?
                == clipboard.layer,
            "semantic carrier rail was measured at a different receiver"
        );
        rail.frame.validate(rail.frame.rail.len())?;
    } else {
        ensure!(
            clipboard.layer.get() == 0 && clipboard.rail_init == RailInitPolicy::DirectNative,
            "transported clipboard requires an authenticated carrier at its receiver"
        );
    }
    let mut captures = BTreeMap::<usize, (&[f64], BTreeSet<PinCapturePort>)>::new();
    let mut residual = None;
    for (key, rows) in &staged.native {
        let ReceiverInput::Pin(pin) = key else {
            continue;
        };
        if pin.group != wire.coalesce_group_id {
            continue;
        }
        match pin.port {
            PinCapturePort::Readout(i) if i == slot_id => {
                ensure!(
                    residual.replace(rows).is_none(),
                    "duplicate semantic readout"
                );
                continue;
            }
            PinCapturePort::SpanClose => (),
            PinCapturePort::Latch(i) | PinCapturePort::Discharge(i) | PinCapturePort::Read(i)
                if i == slot_id => {}
            _ => continue,
        }
        for row in rows {
            let (x, ports) = captures
                .entry(row.history_index)
                .or_insert_with(|| (&row.values, BTreeSet::new()));
            ensure!(
                *x == row.values && ports.insert(pin.port),
                "inconsistent or duplicated semantic native-input row"
            );
        }
    }
    let physical = &evidence.physical_histories;
    let control = &physical.semantic_twins[&k.key];
    let declared = evidence
        .stages
        .get(&k.key)
        .context("unregistered semantic stage")?;
    let origins = physical
        .rows
        .get(&k.key)
        .context("unregistered semantic histories")?;
    ensure!(
        declared.len() == origins.len(),
        "semantic stage row count changed"
    );
    let mut expected_ids = Vec::new();
    let mut matched_histories = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut seen = BTreeSet::new();
    let mut receipt_ids = BTreeSet::new();
    let asserted: BTreeSet<_> = declared.iter().map(|row| row.fold).collect();
    for fold in [EvidenceFold::Fit, EvidenceFold::Guard]
        .into_iter()
        .filter(|f| asserted.contains(f))
    {
        for (i, twin) in control.pairs.iter().enumerate() {
            let [a, b] = twin.cursors;
            let a = physical
                .tapes
                .get(a)
                .context("semantic twin arm outside physical history")?;
            let b = physical
                .tapes
                .get(b)
                .context("semantic twin arm outside physical history")?;
            ensure!(
                a.fold == b.fold
                    && a.world_id == b.world_id
                    && a.pack == b.pack
                    && a.spans != b.spans,
                "semantic twin must have distinct arms in one physical fold and root"
            );
            if a.fold != fold {
                continue;
            }
            ensure!(
                !twin.source.is_empty() && receipt_ids.insert(&twin.source),
                "missing or duplicated SQL semantic twin witness"
            );
            for (id, origin) in twin.cursors.into_iter().zip([a, b]) {
                let j = x.len();
                ensure!(
                    declared.get(j) == Some(&EvidenceRow::from_history(j, origin))
                        && origins.get(j) == Some(&Some(id)),
                    "semantic twin row differs from the registered counterfactual cursor"
                );
                let mut matches = captures
                    .iter()
                    .filter(|(n, _)| archive.histories[**n].same_requested_cursor(origin));
                let (&n, (value, ports)) = matches
                    .next()
                    .context("semantic twin arm absent from its actual mounted native hook")?;
                ensure!(
                    matches.next().is_none() && seen.insert(n),
                    "ambiguous or reused semantic twin history"
                );
                matched_histories.push(n);
                x.push(value.to_vec());
                y.push(target(ports, slot_id, origin.role)?);
                expected_ids.push(i64::try_from(i)?);
            }
        }
    }
    ensure!(
        x.len() == declared.len(),
        "extra semantic supervision outside registered physical twins"
    );
    let file = evidence
        .operands
        .as_ref()
        .context("missing semantic twin ordinal tensor")?;
    let raw = std::fs::read(source_dir.join(&file.path))?;
    ensure!(
        super::super::super::prepare::digest(&raw) == file.sha256,
        "semantic registration operand archive changed"
    );
    let tensor = SafeTensors::deserialize(&raw)?;
    ensure!(
        Array::read(tensor.tensor(&k.inputs["twin_ids"])?)?.integers()? == expected_ids,
        "semantic tensor ordinal groups different physical arms"
    );
    let width = x
        .first()
        .context("semantic receiver has no physical twin inputs")?
        .len();
    let name = &k.inputs["frame"];
    if let Some(registered) = &control.reader_frame {
        ensure!(
            registered == name,
            "slot-local reader frame differs from its registered operand"
        );
        let frame = capture
            .get(registered)
            .context("slot-local reader frame is absent from the authenticated capture")?;
        ensure!(
            !frame.is_empty() && frame.iter().all(|row| row.len() == width),
            "captured reader frame does not fit its measured recurrent input"
        );
    } else if capture.contains_key(name) {
        anyhow::bail!("slot-local reader frame {name} lacks its semantic registration");
    } else {
        let span = fit_reader_span(
            x.iter()
                .zip(&matched_histories)
                .map(|(row, &i)| (archive.histories[i].fold, row.as_slice())),
        )?;
        matrices.insert(name.clone(), span);
    }
    let r = readout(
        residual.context("missing signed residual-after-attention measurement")?,
        &archive.histories,
        width,
    )?;
    for (port, rows) in [("activations", x), ("targets", y), ("readout", vec![r])] {
        matrices.insert(k.inputs[port].clone(), rows);
    }
    Ok((matrices, matched_histories))
}

#[cfg(test)]
mod tests {
    use super::{fit_reader_span, EvidenceFold};

    #[test]
    fn local_reader_span_keeps_independent_fit_features_and_excludes_guard_only_direction() {
        let span = fit_reader_span(
            [
                (EvidenceFold::Fit, [1., 0., 0.].as_slice()),
                (EvidenceFold::Guard, [0., 0., 12.].as_slice()),
                (EvidenceFold::Fit, [0., 1., 0.].as_slice()),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(span.len(), 2);
        for axis in 0..3 {
            let energy: f64 = span.iter().map(|v| v[axis] * v[axis]).sum();
            assert!((energy - f64::from(axis < 2)).abs() < 1e-12);
        }
    }
}
