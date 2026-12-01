//! Numerical operations with outputs consumed by several *existing* circuit receivers.
pub(super) mod semantic;
pub(super) mod phase;
pub(super) mod guard;
pub(super) mod relational;
pub(super) mod transport;
use super::*;
use crate::ir::{regalloc::RegisterAllocationPlan, Organ};
use crate::wire::fitting::{CompilationMode, FitDisposition, FitOmission, WorldFolds};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Resolve each authored operand once to the key used for the verified physical register.
pub(super) fn resolve_receivers(
    kernel: &PlannedKernel,
    allocation: &RegisterAllocationPlan, evidence:&FitEvidence, required:&BTreeSet<String>,
) -> Result<PlannedKernel> {
    let mut resolved = kernel.clone();
    for receiver in &mut resolved.receivers {
        let name = receiver.leaf();
        let mut candidates = allocation
            .allocated_wires
            .iter()
            .filter(|wire| wire.label == name || wire.wire.leaf_name.as_deref() == Some(name));
        let wire = candidates
            .next()
            .with_context(|| format!("{}: missing physical receiver {name}", kernel.key))?;
        ensure!(
            candidates.next().is_none(),
            "{}: ambiguous receiver {name}",
            kernel.key
        );
        *receiver.leaf_mut() = if evidence.stages.contains_key(&wire.label) || required.contains(&wire.label) {
            wire.label.clone()
        } else {wire.wire.leaf_name.as_ref().unwrap_or(&wire.label).clone()};
    }
    Ok(resolved)
}

/// One analytical operation participates in the same declared physical fold census as its receivers.
pub(super) fn stage(
    k: &PlannedKernel,
    allocation: &RegisterAllocationPlan,
    evidence: &FitEvidence,
    mode: CompilationMode,
) -> Result<(FitDisposition, Option<FitStage>)> {
    let rows = evidence
        .stages
        .get(&k.key)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut sel = FitSelectors::default();
    let mut worlds = WorldFolds::default();
    let mut seen = BTreeSet::new();
    for row in rows {
        ensure!(
            seen.insert((matches!(k.kernel, FitKernel::NopeRelationalBridge { .. }).then_some(row.role), row.row)),
            "{}: reused analytical fit/guard selector",
            k.key
        );
        super::prepare::selectors(&mut sel, row.fold, row.role).push(row.row);
        if row.role != EvidenceRole::Background {
            match row.fold {
                EvidenceFold::Fit => &mut worlds.fit,
                EvidenceFold::Guard => &mut worlds.guard,
            }.insert(row.world_id.clone());
        }
    }
    let mut sources = BTreeSet::new();
    let mut destinations = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let mut queries = BTreeSet::new();
    let mut native = BTreeSet::new();
    let mut receiver_evidence = BTreeMap::new();
    ensure!(
        !k.receivers.is_empty(),
        "{}: numerical operation has no physical consumers",
        k.key
    );
    for receiver in &k.receivers {
        let name = receiver.leaf();
        ensure!(
            native.insert(name),
            "{}: repeated numerical receiver {name}",
            k.key
        );
        let mut matches = allocation
            .allocated_wires
            .iter()
            .filter(|w| w.label == name || w.wire.leaf_name.as_deref() == Some(name));
        let wire = matches
            .next()
            .with_context(|| format!("{}: unknown physical receiver {name}", k.key))?;
        ensure!(
            matches.next().is_none(),
            "{}: scoped receiver name {name} is ambiguous",
            k.key
        );
        let local_name = wire.wire.leaf_name.as_ref().unwrap_or(&wire.label);
        let measurements = evidence.stages.get(&wire.label).or_else(|| evidence.stages.get(local_name));
        receiver_evidence.insert(name, measurements.map(Vec::as_slice).unwrap_or_default());
        let span = wire.rel_slot_hi - wire.rel_slot_lo;
        match (&k.kernel, receiver, wire.wire.organ()) {
            (FitKernel::SemanticDarkControl { ridge, margin }, FitReceiver::Clipboard { slot, .. }, Organ::PinIntent { clipboard }) => {
                let canonical = crate::ir::IrDocument::from_allocation(allocation).published_clipboard(clipboard.clone())?;
                ensure!(
                    k.receivers.len() == 1 && ridge.is_finite() && *ridge > 0. && margin.is_finite() && *margin >= 1.
                    && k.layer == clipboard.layer && wire.span.mount == portia_core::MountPolicy::PermanentStatic
                    && wire.inhibited_by.is_empty() && canonical.slots.iter().any(|s| s.id == *slot)
                    && clipboard.ports().all(|p| matches!(p, portia_arch::wire::PulseDriver::SemanticTwinDiode {..}))
                    && clipboard.slots.iter().all(|s| matches!(s.readout, portia_arch::wire::PinReadout::CapturedLocus {..})),
                    "{}: semantic control requires a declared slot on a static native clipboard", k.key
                );
            }
            (
                FitKernel::LaminarTransport {
                    dst_layer,
                    channels,
                    probe_rank,
                    fd_eps,
                },
                FitReceiver::Transport {
                    column,
                    at_destination,
                    ..
                },
                Organ::ResidualRotation { angle, .. },
            ) => {
                ensure!(
                    *channels > 0
                        && *probe_rank >= *channels
                        && fd_eps.is_finite()
                        && *fd_eps > 0.
                        && *column < *channels
                        && k.layer < *dst_layer
                        && angle.radians() > 0.
                        && wire.host_mlp_layer
                            == if *at_destination {
                                dst_layer.get()
                            } else {
                                k.layer.get()
                            },
                    "{}: transport operand disagrees with authored receiver host, angle or channel",
                    k.key
                );
                ensure!(
                    if *at_destination {
                        destinations.insert(*column)
                    } else {
                        sources.insert(*column)
                    },
                    "{}: repeated physical transport receiver for a channel",
                    k.key
                );
            }
            (
                FitKernel::NopeRelationalBridge {
                    rank,
                    gqa_layer,
                    copy_heads,
                },
                FitReceiver::Key { channel, .. },
                Organ::EpistemicStamp { bus, .. },
            )
            | (
                FitKernel::NopeRelationalBridge {
                    rank,
                    gqa_layer,
                    copy_heads,
                },
                FitReceiver::Query { channel, .. },
                Organ::EpistemicRead { bus, .. },
            ) => {
                ensure!(
                    span == 2
                        && *channel < *rank
                        && k.layer.get() == wire.host_mlp_layer
                        && bus.window().target_gqa() == *gqa_layer
                        && bus.symbolic_copy_heads().as_slice() == copy_heads
                        && k.layer.get().checked_add(1) == Some(gqa_layer.get()),
                    "{}: relational rows exceed or disagree with declared physical bus",
                    k.key
                );
                ensure!(
                    match receiver {
                        FitReceiver::Key { .. } => keys.insert(*channel),
                        _ => queries.insert(*channel),
                    },
                    "{}: repeated key/query channel",
                    k.key
                );
            }
            _ => bail!(
                "{}: numerical operation does not realize the declared native organ {name}",
                k.key
            ),
        }
    }
    if let FitKernel::LaminarTransport { channels, .. } = &k.kernel {
        ensure!(
            sources.len() == *channels && sources == destinations,
            "{}: each transport channel requires an actual source and destination",
            k.key
        );
        ensure!(
            sel.fit_negative.is_empty()
                && sel.guard_negative.is_empty()
                && sel.fit_background.is_empty()
                && sel.guard_background.is_empty(),
            "{}: finite-difference probe sequences must identify contributing positive cursors",
            k.key
        );
    }
    if let FitKernel::NopeRelationalBridge { rank, .. } = &k.kernel {
        ensure!(
            *rank > 0 && keys.len() == *rank && keys == queries,
            "{}: every relational channel must have a key and query receiver",
            k.key
        );
    }
    let omission = if sel.fit_positive.is_empty() {
        Some(FitOmission::NoFitPositive)
    } else if matches!(k.kernel, FitKernel::NopeRelationalBridge { .. })
        && sel.fit_negative.is_empty()
    {
        Some(FitOmission::NoFitNegative)
    } else if mode == CompilationMode::ReleaseSealed && sel.guard_positive.is_empty() {
        Some(FitOmission::NoGuardPositive)
    } else if mode == CompilationMode::ReleaseSealed
        && matches!(k.kernel, FitKernel::NopeRelationalBridge { .. })
        && sel.guard_negative.is_empty()
    {
        Some(FitOmission::NoGuardNegative)
    } else {
        None
    };
    let omission = omission.or_else(|| {
        if !matches!(k.kernel, FitKernel::LaminarTransport { .. }) {
            return None;
        }
        k.receivers.iter().find_map(|r| {
            let required = receiver_evidence[r.leaf()];
            [
                (
                    EvidenceFold::Fit,
                    EvidenceRole::Positive,
                    FitOmission::NoFitPositive,
                ),
                (
                    EvidenceFold::Fit,
                    EvidenceRole::Negative,
                    FitOmission::NoFitNegative,
                ),
                (
                    EvidenceFold::Guard,
                    EvidenceRole::Positive,
                    FitOmission::NoGuardPositive,
                ),
                (
                    EvidenceFold::Guard,
                    EvidenceRole::Negative,
                    FitOmission::NoGuardNegative,
                ),
            ]
            .into_iter()
            .find_map(|(fold, role, reason)| {
                ((fold == EvidenceFold::Fit || mode == CompilationMode::ReleaseSealed)
                    && !required.iter().any(|e| e.fold == fold && e.role == role))
                .then_some(reason)
            })
        })
    });
    if let Some(reason) = omission {
        ensure!(
            mode == CompilationMode::WindTunnelRapid,
            "release lacks physical {} rows for {:?}",
            k.key,
            reason
        );
        return Ok((FitDisposition::Omitted { reason }, None));
    }
    ensure!(
        k.inputs.keys().map(String::as_str).collect::<BTreeSet<_>>()
            == k.kernel.inputs().iter().copied().collect(),
        "{}: incorrectly bound tensor operands",
        k.key
    );
    let mut outputs: BTreeMap<_, _> = k
        .kernel
        .outputs()
        .iter()
        .map(|r| (r.to_string(), format!("stage.{}.{r}", k.key)))
        .collect();
    if matches!(k.kernel, FitKernel::LaminarTransport { .. }) {
        for role in ["probe_basis", "plus_means", "minus_means", "source_norms"] {
            outputs.insert(role.into(), format!("stage.{}.{role}", k.key));
            if !sel.guard_positive.is_empty() {
                outputs.insert(
                    format!("guard_{role}"),
                    format!("stage.{}.guard_{role}", k.key),
                );
            }
        }
        if !sel.guard_positive.is_empty() {
            for r in ["guard_transport", "guard_gains"] {
                outputs.insert(r.into(), format!("stage.{}.{r}", k.key));
            }
        }
    }
    Ok((
        FitDisposition::Fitted { worlds },
        Some(FitStage {
            key: k.key.clone(),
            layer: k.layer,
            kernel: k.kernel.clone(),
            inputs: k.inputs.clone(),
            selectors: sel,
            outputs,
        }),
    ))
}
