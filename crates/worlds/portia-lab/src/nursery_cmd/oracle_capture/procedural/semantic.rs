//! Counterfactual SQL clipboard duties taken from verified sibling decisions and their own payload boundaries.
use super::super::evidence::VerifiedPairs;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitProgram, FitReceiver,
    PhysicalFitHistories, SemanticControlHistories, SemanticTwin,
};
use portia_sql::recipes::{
    ClipboardPulse, LoweredSqlCircuitPlan, SqlMeasurementDuty, SqlObligation,
};
use std::collections::{BTreeMap, BTreeSet};

/// Trusted physical decisions and the actual ordinal of each event on their tape.
pub(super) type DecisionEvents = BTreeMap<usize, BTreeMap<String, Vec<usize>>>;

struct Sources<'a> {
    latch: &'a str,
    discharge: &'a str,
    read: &'a str,
    close: &'a str,
}

fn ordinal(
    events: &BTreeMap<String, Vec<usize>>,
    sensor: &str,
    tapes: &PhysicalFitHistories,
    role: Option<EvidenceRole>,
) -> Result<Option<usize>> {
    let mut iter = events
        .get(sensor)
        .into_iter()
        .flatten()
        .copied()
        .filter(|&i| role.is_none_or(|role| role == tapes.tapes[i].role));
    let first = iter.next();
    ensure!(
        iter.next().is_none(),
        "ambiguous scoped SQL clipboard cursor"
    );
    Ok(first)
}

/// Each sensor has binary on/off classes. Both arms can independently assert different
/// native writes (e.g. set vs clear) at those same exact physical prefixes.
fn role_at(source: &mut PhysicalFitHistories, id: usize, role: EvidenceRole) -> usize {
    if source.tapes[id].role == role {
        return id;
    }
    let mut h = source.tapes[id].clone();
    h.role = role;
    if let Some(index) = source.tapes.iter().position(|row| *row == h) {
        return index;
    }
    source.tapes.push(h);
    source.tapes.len() - 1
}

fn add_sensor(
    source: &mut PhysicalFitHistories,
    result: &mut SemanticControlHistories,
    sensor: &str,
    left: usize,
    right: usize,
) -> Result<()> {
    let (a, b) = (&source.tapes[left], &source.tapes[right]);
    if (a.role == EvidenceRole::Positive) == (b.role == EvidenceRole::Positive) {
        return Ok(());
    }
    ensure!(
        a.world_id == b.world_id && a.fold == b.fold && a.pack == b.pack && a.spans != b.spans,
        "semantic diode comparison crosses a physical root or repeats one prefix"
    );
    let (positive, off) = if a.role == EvidenceRole::Positive {
        (left, right)
    } else {
        (right, left)
    };
    let negative = role_at(source, off, EvidenceRole::Negative);
    let rows = result.sensors.entry(sensor.into()).or_default();
    if !rows.contains(&[positive, negative]) {
        rows.push([positive, negative]);
    }
    Ok(())
}

fn add_twin(
    source: &PhysicalFitHistories,
    result: &mut SemanticControlHistories,
    witness: String,
    arms: [(usize, Vec<&str>); 2],
) -> Result<()> {
    let [a, b] = arms.each_ref().map(|(id, _)| &source.tapes[*id]);
    ensure!(
        a.world_id == b.world_id && a.pack == b.pack && a.fold == b.fold,
        "verified SQL clipboard siblings cross a capture world or fold"
    );
    if a.spans == b.spans {
        return Ok(());
    }
    let cursors = arms.each_ref().map(|(id, _)| *id);
    // The same root/cursor may occur in several verified pair records. Count it once.
    if result
        .pairs
        .iter()
        .any(|t| t.cursors.iter().any(|i| cursors.contains(i)))
    {
        return Ok(());
    }
    for (id, ports) in arms {
        for name in ports {
            result.ports.entry(name.to_string()).or_default().insert(id);
        }
    }
    result.pairs.push(SemanticTwin {
        source: witness,
        cursors,
    });
    Ok(())
}

fn record_pair(
    source: &mut PhysicalFitHistories,
    out: &mut SemanticControlHistories,
    key: &str,
    src: &Sources<'_>,
    arms: [&BTreeMap<String, Vec<usize>>; 2],
) -> Result<()> {
    let ids = |sensor: &str, source: &PhysicalFitHistories| -> Result<Option<[usize; 2]>> {
        let a = ordinal(arms[0], sensor, source, None)?;
        let b = ordinal(arms[1], sensor, source, None)?;
        Ok(a.zip(b).map(|(a, b)| [a, b]))
    };
    if let Some([a, b]) = ids(src.read, source)? {
        add_sensor(source, out, src.read, a, b)?;
        if source.tapes[a].role != source.tapes[b].role {
            add_twin(
                source,
                out,
                format!("{key}/read"),
                [(a, vec![src.read]), (b, vec![src.read])],
            )?;
        }
    }
    if let (Some(latches), Some(clears)) = (ids(src.latch, source)?, ids(src.discharge, source)?) {
        add_sensor(source, out, src.latch, latches[0], latches[1])?;
        add_sensor(source, out, src.discharge, clears[0], clears[1])?;
        let arm = |source: &mut PhysicalFitHistories, i: usize| -> Result<_> {
            let l = latches[i];
            let d = clears[i];
            ensure!(
                source.tapes[l].spans == source.tapes[d].spans,
                "latch and discharge measure different ToolObs cursors"
            );
            match (
                source.tapes[l].role == EvidenceRole::Positive,
                source.tapes[d].role == EvidenceRole::Positive,
            ) {
                (true, true) => {
                    anyhow::bail!("one native SQL observation both latches and discharges a slot")
                }
                (true, false) => Ok((l, vec![src.latch], 1)),
                (false, true) => Ok((d, vec![src.discharge], -1)),
                (false, false) => Ok((
                    role_at(source, l, EvidenceRole::Negative),
                    vec![src.latch, src.discharge],
                    0,
                )),
            }
        };
        let (a, ap, at) = arm(source, 0)?;
        let (b, bp, bt) = arm(source, 1)?;
        if at != bt {
            add_twin(source, out, format!("{key}/write"), [(a, ap), (b, bp)])?;
        }
    }
    for (i, events) in arms.iter().enumerate() {
        let rows = events.get(src.close).map(Vec::as_slice).unwrap_or(&[]);
        let collect = |role| {
            rows.iter()
                .copied()
                .filter(|&r| source.tapes[r].role == role)
                .collect::<Vec<_>>()
        };
        let positives = collect(EvidenceRole::Positive);
        let negatives = collect(EvidenceRole::Negative);
        // Each scored twin consumes distinct physical cursors. Prefer matching the
        // first-token operator and tool arms when both exist, then payload closes.
        for &a in &positives {
            let user = source.tapes[a].spans.last().is_some_and(|s| {
                s.requested_bank
                    == portia_core::CartridgeBank::PrefillSegment(
                        portia_core::PrefillSegmentKind::User,
                    )
            });
            let mut controls = negatives.clone();
            controls.sort_by_key(|b| {
                let at_tool = source.tapes[*b].spans.last().is_some_and(|s| {
                    s.requested_bank
                        == portia_core::CartridgeBank::PrefillSegment(
                            portia_core::PrefillSegmentKind::ToolObs,
                        )
                        && s.token_ids.len() == 1
                });
                at_tool != user
            });
            for b in controls {
                add_sensor(source, out, src.close, a, b)?;
                add_twin(
                    source,
                    out,
                    format!("{key}/boundary/{i}/{a}/{b}"),
                    [(a, vec![src.close]), (b, vec![src.close])],
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn register(
    plan: &LoweredSqlCircuitPlan,
    physical: &mut PhysicalFitHistories,
    verified: &VerifiedPairs,
    events: &DecisionEvents,
) -> Result<()> {
    let Some(fit) = &plan.lowered().fitting else {
        return Ok(());
    };
    let leaves = plan.native_measurement_duties();
    let Some(close) = leaves
        .iter()
        .find(|l| l.duty == Some(SqlMeasurementDuty::TaskBoundaryDischarge))
    else {
        return Ok(());
    };
    let mut symbols = portia_compiler::ir::IrDocument::new();
    symbols.serialize_circuit_json(&plan.circuit)?;
    for op in &fit.kernels {
        let [FitReceiver::Clipboard { slot, .. }] = op.receivers.as_slice() else {
            continue;
        };
        let port = |pulse| {
            leaves
                .iter()
                .find_map(|l| {
                    let Some(SqlMeasurementDuty::Clipboard {
                        slot: local,
                        obligation,
                        pulse: p,
                    }) = &l.duty
                    else {
                        return None;
                    };
                    (symbols.published_id(*local) == Some(*slot) && *p == pulse)
                        .then_some((*obligation, l.scoped.as_str()))
                })
                .context("authored semantic slot lacks a scoped pulse")
        };
        let (duty, latch) = port(ClipboardPulse::Latch)?;
        let src = Sources {
            latch,
            discharge: port(ClipboardPulse::Discharge)?.1,
            read: port(ClipboardPulse::Read)?.1,
            close: &close.scoped,
        };
        let mut result = SemanticControlHistories::default();
        for pair in &verified.records {
            let rows = match duty {
                SqlObligation::ForeignKeyRestrict => pair.restricted_mutation_rows(),
                SqlObligation::ReadOnly => match pair.session_access_rows() {
                    Some(arm) => {
                        if let Some(writable) = events.get(&arm.read_write) {
                            let cleared = ordinal(
                                writable,
                                src.discharge,
                                physical,
                                Some(EvidenceRole::Positive),
                            )?
                            .is_some();
                            ensure!(!cleared || arm.prior.is_read_only(), "writable control discharged without a verified prior read-only state");
                        }
                        Some((arm.parent_task_sha256, [arm.read_only, arm.read_write]))
                    }
                    None => None,
                },
            };
            if let Some((id, [a, b])) = rows {
                if let (Some(a), Some(b)) = (events.get(&a), events.get(&b)) {
                    record_pair(physical, &mut result, id, &src, [a, b])?;
                }
            }
        }
        if !result.pairs.is_empty() {
            physical.semantic_twins.insert(op.key.clone(), result);
        }
    }
    retain_independent_pairs(physical)
}

/// A shared opening socket can reach the same token before either world is
/// disclosed. It cannot supply independent fit and guard samples for that diode.
fn retain_independent_pairs(physical: &mut PhysicalFitHistories) -> Result<()> {
    let tapes = &physical.tapes;
    let prefix = |id: usize| (&tapes[id].spans, &tapes[id].intervention);
    let mut labels = BTreeMap::<String, BTreeMap<_, _>>::new();
    for control in physical.semantic_twins.values() {
        for (name, pairs) in &control.sensors {
            let known = labels.entry(name.clone()).or_default();
            for &id in pairs.iter().flatten() {
                let h = &tapes[id];
                let (role, folds) = known.entry(prefix(id)).or_insert((h.role, BTreeSet::new()));
                ensure!(*role == h.role, "{name}: identical sensor prefix has conflicting roles");
                folds.insert(h.fold);
            }
        }
    }
    for control in physical.semantic_twins.values_mut() {
        let mut shared_ports = BTreeSet::new();
        for (name, pairs) in &mut control.sensors {
            let shared = |id| labels[name].get(&prefix(id)).is_some_and(|(_, folds)| folds.len() > 1);
            pairs.retain(|&[p, n]| !shared(p) && !shared(n));
            if let Some(port) = control.ports.get(name) {
                shared_ports.extend(port.iter().copied().filter(|&id| shared(id)));
            }
        }
        control.sensors.retain(|_, pairs| !pairs.is_empty());
        if !shared_ports.is_empty() {
            control.pairs.retain(|pair| !pair.cursors.iter().any(|id| shared_ports.contains(id)));
            let scored: BTreeSet<_> = control.pairs.iter().flat_map(|pair| pair.cursors).collect();
            control.ports.retain(|_, ids| {
                ids.retain(|id| scored.contains(id));
                !ids.is_empty()
            });
        }
    }
    Ok(())
}

/// Publish distinct sensor labels, keeping one ordinal per pair arm in the analytical operation.
pub(super) fn register_fit_rows(
    evidence: &mut FitEvidence,
    program: &FitProgram,
) -> Result<BTreeMap<String, Vec<i64>>> {
    let mut tensors = BTreeMap::new();
    let mut sensors = BTreeMap::<String, BTreeSet<usize>>::new();
    let physical = &mut evidence.physical_histories;
    for (key, histories) in &physical.semantic_twins {
        for (name, rows) in &histories.sensors {
            sensors
                .entry(name.clone())
                .or_default()
                .extend(rows.iter().flatten().copied());
        }
        let op = program
            .kernels
            .iter()
            .find(|k| k.key == *key)
            .context("unknown semantic twin operation")?;
        let [FitReceiver::Clipboard { leaf, .. }] = op.receivers.as_slice() else {
            anyhow::bail!("semantic twin has a non-clipboard receiver")
        };
        if !evidence.receiver_rails.contains_key(leaf) {
            continue;
        }
        let mut labels = Vec::new();
        let mut origins = Vec::new();
        let mut ids = Vec::new();
        for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
            if histories.ports.len() != 4
                || !histories.ports.values().all(|rows| {
                    rows.iter().any(|&i| {
                        let h = &physical.tapes[i];
                        h.fold == fold && h.role == EvidenceRole::Positive
                    })
                })
            {
                continue;
            }
            for (i, pair) in histories
                .pairs
                .iter()
                .enumerate()
                .filter(|(_, p)| physical.tapes[p.cursors[0]].fold == fold)
            {
                for id in pair.cursors {
                    labels.push(EvidenceRow::from_history(labels.len(), &physical.tapes[id]));
                    origins.push(Some(id));
                    ids.push(i64::try_from(i)?);
                }
            }
        }
        if labels.iter().any(|row| row.fold == EvidenceFold::Fit) {
            ensure!(
                evidence.stages.insert(key.clone(), labels).is_none(),
                "duplicate semantic control source"
            );
            physical.rows.insert(key.clone(), origins);
            tensors.insert(op.inputs["twin_ids"].clone(), ids);
        }
    }
    for (name, ids) in sensors {
        let rows = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| EvidenceRow::from_history(i, &physical.tapes[id]))
            .collect();
        ensure!(
            evidence.stages.insert(name.clone(), rows).is_none(),
            "conflicting SQL sensor supervision"
        );
        physical
            .rows
            .insert(name, ids.into_iter().map(Some).collect());
    }
    Ok(tensors)
}
