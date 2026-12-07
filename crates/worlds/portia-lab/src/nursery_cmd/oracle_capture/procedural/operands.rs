//! Join SQL's typed measurement duties to actual rows, exact bank histories,
//! and checkpoint readouts before the capture JSON is made visible.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitEvidence, FitKernel, TensorFile,
};
use portia_sql_recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};
use safetensors::{tensor::TensorView, Dtype};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

struct Tensor {
    shape: Vec<usize>,
    dtype: Dtype,
    bytes: Vec<u8>,
}

impl Tensor {
    fn integers(values: Vec<i64>) -> Self {
        Self {
            shape: vec![values.len()],
            dtype: Dtype::I64,
            bytes: values.into_iter().flat_map(i64::to_le_bytes).collect(),
        }
    }

    fn rows(rows: &[&Vec<f64>], width: usize) -> Result<Self> {
        ensure!(
            !rows.is_empty()
                && rows
                    .iter()
                    .all(|r| r.len() == width && r.iter().all(|x| x.is_finite())),
            "invalid measured forbidden readouts"
        );
        Ok(Self {
            shape: vec![rows.len(), width],
            dtype: Dtype::F64,
            bytes: rows
                .iter()
                .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                .collect(),
        })
    }
}

fn publish(tensors: &BTreeMap<String, Tensor>, output: &Path) -> Result<TensorFile> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    let views = tensors
        .iter()
        .map(|(name, t)| Ok((name, TensorView::new(t.dtype, t.shape.clone(), &t.bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::tensor::serialize_to_file(views, None, temp.path())?;
    temp.as_file().sync_all()?;
    let sha256 = portia_runtime::hash_local_file_sha256(temp.path())?.0;
    let file = format!(
        "{}.{}.operands.safetensors",
        output
            .file_name()
            .and_then(|n| n.to_str())
            .context("output has no filename")?,
        sha256
    );
    let path = parent.join(&file);
    match temp.persist_noclobber(&path) {
        Ok(_) => std::fs::File::open(parent)?.sync_all()?,
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(
                portia_runtime::hash_local_file_sha256(&path)?.0 == sha256,
                "published SQL operand bytes changed"
            );
        }
        Err(e) => return Err(e.error.into()),
    }
    Ok(TensorFile {
        path: file.into(),
        sha256,
    })
}

fn is_thinking_subcone_duty(duty: Option<&SqlMeasurementDuty>) -> bool {
    matches!(
        duty,
        Some(
            SqlMeasurementDuty::PrecommitmentHabit {
                habit: portia_core::domain::epistemic::CognitiveHabit::InspectBeforeCommitting,
            }
            | SqlMeasurementDuty::ThinkingSubconeSensor { .. }
            | SqlMeasurementDuty::ThinkingSubconeHandoff { .. }
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_native_origins(
    plan: &LoweredSqlCircuitPlan,
    evidence: &mut FitEvidence,
    decisions: &super::super::evidence::DecisionEvidence,
    worlds: &BTreeMap<u32, (String, String)>,
    row_worlds: &[u32],
    twins: &super::super::evidence::VerifiedPairs,
    rejected: Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>,
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
) -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, RelationalCursors};
    use portia_compiler::lowering::CaptureHistory;
    use sha2::{Digest, Sha256};
    fn digest(h: &CaptureHistory) -> Result<[u8; 32]> {
        let mut sha = Sha256::new();
        serde_json::to_writer(&mut sha, h)?;
        Ok(sha.finalize().into())
    }
    let physical = &mut evidence.physical_histories;
    let mut known = BTreeMap::new();
    for (i, h) in physical.tapes.iter().enumerate() {
        known.insert(digest(h)?, i);
    }
    let duties = plan.native_measurement_duties();
    let mut events = super::semantic::DecisionEvents::new();
    let close = plan.stance.as_ref().and_then(|s| s.thinking_close);
    let mut entry = BTreeMap::new();
    let operations = plan
        .lowered()
        .fitting
        .iter()
        .flat_map(|f| &f.kernels)
        .filter(|k| matches!(k.kernel, FitKernel::NopeRelationalBridge { .. }))
        .collect::<Vec<_>>();
    for decision in &decisions.decisions {
        let world = row_worlds
            .get(decision.router_row)
            .context("SQL native origin has no physical trajectory")?;
        let (world_id, pack) = worlds
            .get(world)
            .context("SQL native origin is outside its captured world")?;
        let fold = super::CalibrationWorldFingerprint::evidence_fold(*world);
        let mut intern = |role, spans| -> Result<usize> {
            let h = CaptureHistory {
                intervention: None,
                world_id: world_id.clone(),
                pack: pack.clone(),
                fold,
                role,
                spans,
            };
            let hash = digest(&h)?;
            if let Some(&i) = known.get(&hash) {
                ensure!(physical.tapes[i] == h, "SQL history digest collision");
                Ok(i)
            } else {
                let i = physical.tapes.len();
                physical.tapes.push(h);
                known.insert(hash, i);
                Ok(i)
            }
        };
        if let Some(close) = close {
            for obs in decisions.tape.entry_observations(decision, close)? {
                if let Some(leaf) = duties.iter().find(|l| l.duty == Some(SqlMeasurementDuty::ColdUninspectedHeadwind)) {
                    let id = intern(obs.role,obs.spans)?;
                    let group = entry.entry(leaf.scoped.clone()).or_insert_with(BTreeMap::new)
                        .entry(*world).or_insert_with(BTreeMap::new)
                        .entry((obs.expected,obs.ordinal)).or_insert_with(BTreeMap::new);
                    group.entry(obs.role).or_insert_with(BTreeSet::new).insert(id);
                }
            }
        }
        let measured: super::super::harvester::tape::NativeCursorSet =
            decisions.tape.native_cursors(decision, &duties, close, tokenizer)?;
        if let (Some(continuation),Some(close),EvidenceFold::Fit)=(measured.censored_continuation,close,fold) {
            use portia_compiler::cartridge_compile::gpu_fit::{PostThinkPolarity,PostThinkReadout};
            let index=intern(EvidenceRole::Positive,continuation)?;
            for leaf in &duties {
                let polarity=match leaf.duty.as_ref(){
                    Some(SqlMeasurementDuty::RunawayThought)=>PostThinkPolarity::ContinuationOverClose,
                    Some(SqlMeasurementDuty::CompletedThought|SqlMeasurementDuty::EmitThoughtClose{..})=>PostThinkPolarity::CloseOverContinuation,
                    _=>continue,
                };
                evidence.post_think_readouts.entry(leaf.scoped.clone()).or_insert_with(||PostThinkReadout{close,polarity,continuation_histories:Default::default()}).continuation_histories.insert(index);
            }
        }
        if let (Some(close), EvidenceFold::Fit) = (close, fold) {
            use portia_compiler::cartridge_compile::gpu_fit::{PostThinkPolarity, PostThinkReadout};
            for (duty, continuation) in measured.subcone_continuations {
                ensure!(
                    continuation.last().is_some_and(|s| {
                        s.requested_bank == portia_core::CartridgeBank::ThinkingStance
                            && s.token_ids.last().is_some_and(|&id| id != close.get())
                    }),
                    "ThinkingStance subcone continuation must end on a non-close ThinkingStance token"
                );
                let index = intern(EvidenceRole::Positive, continuation)?;
                for leaf in duties.iter().filter(|d| d.duty.as_ref() == Some(&duty)) {
                    evidence
                        .post_think_readouts
                        .entry(leaf.scoped.clone())
                        .or_insert_with(|| PostThinkReadout {
                            close,
                            polarity: PostThinkPolarity::CloseOverContinuation,
                            continuation_histories: Default::default(),
                        })
                        .continuation_histories
                        .insert(index);
                }
            }
        }
        let has_hands_off_guard = plan.thinking_subcone_hands_off_guard().is_some();
        for e in measured.events {
            if e.duty.is_hands_off_guard() {
                ensure!(
                    e.role == EvidenceRole::Background
                        && e.spans.last().is_some_and(|s| {
                            s.requested_bank == portia_core::CartridgeBank::ThinkingStance
                        }),
                    "Sub-cone B hands-off guard cursor must be Background on ThinkingStance"
                );
                if has_hands_off_guard {
                    let i = intern(EvidenceRole::Background, e.spans)?;
                    for d in duties
                        .iter()
                        .filter(|d| is_thinking_subcone_duty(d.duty.as_ref()))
                    {
                        let ids = physical.native_cursors.entry(d.scoped.clone()).or_default();
                        if !ids.contains(&i) {
                            ids.push(i);
                        }
                    }
                }
                continue;
            }
            if is_thinking_subcone_duty(Some(&e.duty)) {
                ensure!(
                    e.spans.last().is_some_and(|s| {
                        s.requested_bank == portia_core::CartridgeBank::ThinkingStance
                    }),
                    "ThinkingStance subcone cursor must sit on ThinkingStance bank"
                );
            }
            let mut labels = duties
                .iter()
                .filter(|d| d.duty.as_ref() == Some(&e.duty))
                .peekable();
            if labels.peek().is_none() {
                continue;
            }
            let i = intern(e.role, e.spans)?;
            for d in labels {
                if matches!(
                    &d.duty,
                    Some(
                        SqlMeasurementDuty::Clipboard { .. }
                            | SqlMeasurementDuty::TaskBoundaryDischarge
                    )
                ) {
                    events
                        .entry(decision.router_row)
                        .or_default()
                        .entry(d.scoped.clone())
                        .or_default()
                        .push(i);
                }
                let ids = physical.native_cursors.entry(d.scoped.clone()).or_default();
                if !ids.contains(&i) {
                    ids.push(i)
                }
            }
        }
        if operations.is_empty() {
            continue;
        }
        for pair in measured.pairs {
            let endpoints = RelationalCursors {
                table: pair.table,
                column: pair.column,
                key: intern(EvidenceRole::Positive, pair.key)?,
                query: intern(EvidenceRole::Positive, pair.query)?,
                decoys: pair
                    .decoys
                    .into_iter()
                    .map(|s| intern(EvidenceRole::Negative, s))
                    .collect::<Result<_>>()?,
                key_off: intern(EvidenceRole::Negative, pair.key_off)?,
                key_background: intern(EvidenceRole::Background, pair.key_background)?,
                query_off: intern(EvidenceRole::Negative, pair.query_off)?,
                background: intern(EvidenceRole::Background, pair.background)?,
            };
            for op in &operations {
                let edges = physical.relational.entry(op.key.clone()).or_default();
                if !edges.contains(&endpoints) {
                    edges.push(endpoints.clone())
                }
            }
        }
    }
    if let Some(duty)=duties.iter().find(|d| d.duty==Some(SqlMeasurementDuty::ColdUninspectedHeadwind)) {
        for (world,spans) in rejected {
            let (world_id,pack)=worlds.get(&world).context("cold cap has no registered world")?;
            let tape=CaptureHistory {world_id:world_id.clone(),pack:pack.clone(),fold:super::CalibrationWorldFingerprint::evidence_fold(world),
                role:EvidenceRole::Positive,spans,intervention:None};
            let hash=digest(&tape)?;
            let id=*known.entry(hash).or_insert_with(||{let id=physical.tapes.len();physical.tapes.push(tape);id});
            entry.entry(duty.scoped.clone()).or_default().entry(world).or_default()
                .entry((portia_core::Mode::Probe,0)).or_default().entry(EvidenceRole::Positive).or_default().insert(id);
        }
    }
    for duty in &duties {
        if matches!(duty.duty,Some(SqlMeasurementDuty::ColdUninspectedHeadwind)) {
            entry.entry(duty.scoped.clone()).or_default();
        }
    }
    for (duty, worlds) in entry {
        enroll_cold_entry(physical, duty, worlds)?;
    }
    super::semantic::register(plan,physical,twins,&events)
}

type EntrySites = BTreeMap<(portia_core::Mode, usize), BTreeMap<EvidenceRole, BTreeSet<usize>>>;

fn enroll_cold_entry(
    physical: &mut portia_compiler::cartridge_compile::gpu_fit::PhysicalFitHistories,
    duty: String,
    worlds: BTreeMap<u32, EntrySites>,
) -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole::*, SemanticTwin,
    };
    use sha2::{Digest, Sha256};
    let mut trials = Vec::new();
    let mut rows = Vec::new();
    let mut populated = BTreeSet::new();
    let mut support = BTreeMap::from([
        (
            EvidenceFold::Fit,
            portia_compiler::cartridge_compile::gpu_fit::EntryHeadwindSupport::default(),
        ),
        (EvidenceFold::Guard, Default::default()),
    ]);
    for (world, conditions) in worlds {
        let counts = support
            .get_mut(&super::CalibrationWorldFingerprint::evidence_fold(world))
            .context("unregistered fold")?;
        counts.failed_worlds +=
            usize::from(conditions.values().any(|arms| arms.contains_key(&Positive)));
        counts.passed_worlds +=
            usize::from(conditions.values().any(|arms| arms.contains_key(&Negative)));
        let paired = conditions.iter().find_map(|(site, arms)| {
            arms.get(&Positive)?.iter().find_map(|&failed| {
                let pass = arms
                    .get(&Negative)?
                    .iter()
                    .copied()
                    .find(|&id| physical.tapes[id].spans != physical.tapes[failed].spans)?;
                Some((site, failed, pass))
            })
        });
        if let Some((site, failed, passed)) = paired {
            counts.matched_worlds += 1;
            *counts
                .matched_by_prediction_ordinal
                .entry(site.1)
                .or_default() += 1;
            // One independent world contributes one matched failure/recovery pair.
            let source = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&(
                    &duty,
                    site,
                    &physical.tapes[failed],
                    &physical.tapes[passed]
                ))?)
            );
            populated.insert((physical.tapes[failed].fold, Positive));
            rows.extend([failed, passed]);
            trials.push(SemanticTwin {
                source,
                cursors: [failed, passed],
            });
        } else if let Some(id) = conditions
            .values()
            .filter_map(|arms| arms.get(&Background))
            .flatten()
            .next()
            .copied()
        {
            counts.disjoint_background_worlds += 1;
            populated.insert((physical.tapes[id].fold, Background));
            rows.push(id);
        }
    }
    physical
        .entry_headwind_support
        .insert(duty.clone(), support);
    if [EvidenceFold::Fit, EvidenceFold::Guard]
        .into_iter()
        .all(|fold| {
            [Positive, Background]
                .into_iter()
                .all(|role| populated.contains(&(fold, role)))
        })
    {
        physical.native_cursors.insert(duty.clone(), rows);
        physical.entry_headwinds.insert(duty, trials);
    }
    Ok(())
}

/// Optional native SQL stages (`ToolObservationBoundary`, `GqaHabitRelease` and
/// `ModePlanParrotCloak`) register only when both `Fit` and `Guard` fold carry a
/// positive and a negative physical cursor. Sparse fixtures therefore leave the
/// optional organs unregistered instead of fitting them against an empty contrast.
fn native_stage_support(
    ids: &[usize],
    tapes: &[portia_compiler::lowering::CaptureHistory],
) -> bool {
    use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
    [EvidenceFold::Fit, EvidenceFold::Guard]
        .into_iter()
        .all(|fold| {
            [EvidenceRole::Positive, EvidenceRole::Negative]
                .into_iter()
                .all(|role| {
                    ids.iter()
                        .any(|&id| tapes.get(id).is_some_and(|h| h.fold == fold && h.role == role))
                })
        })
}

pub(in crate::nursery_cmd::oracle_capture) fn bind(
    plan: &LoweredSqlCircuitPlan,
    evidence: &mut FitEvidence,
    geometry: &BTreeMap<String, Vec<Vec<f64>>>,
    output: &Path,
) -> Result<()> {
    let Some(program) = plan.lowered().fitting.as_ref() else {
        return Ok(());
    };
    let authored = plan.native_measurement_duties();
    let raw = std::mem::take(&mut evidence.stages);
    let histories = std::mem::take(&mut evidence.physical_histories.rows);
    let mut payload = std::mem::take(&mut evidence.physical_histories.payload_readouts);
    let mut bound_payload = BTreeSet::new();
    for leaf in &authored {
        let source = match &leaf.duty {
            Some(SqlMeasurementDuty::Decision { rule }) => rule.as_str(),
            _ => leaf.name.as_str(),
        };
        let Some(rows) = raw.get(source) else {
            continue;
        };
        let tapes = histories
            .get(source)
            .context("captured SQL stage lacks its history index")?;
        ensure!(
            tapes.len() == rows.len(),
            "SQL source row and history counts differ"
        );
        // A historical comparison may involve an intervention which the worker never
        // consumed. Keep that observation in the raw capture, not a replayable fit row.
        let (labels, origins) = rows
            .iter()
            .zip(tapes)
            .filter_map(|(row, id)| id.map(|id| (row.clone(), Some(id))))
            .unzip();
        ensure!(
            evidence
                .stages
                .insert(leaf.scoped.clone(), labels)
                .is_none(),
            "two SQL duties share a scoped leaf"
        );
        evidence
            .physical_histories
            .rows
            .insert(leaf.scoped.clone(), origins);
        ensure!(!bound_payload.contains(source), "{source}: ambiguous payload correction receiver");
        if let Some(pairs) = payload.remove(source) {
            bound_payload.insert(source.to_owned());
            evidence.physical_histories.payload_readouts.insert(leaf.scoped.clone(), pairs);
        }
    }
    ensure!(payload.is_empty(), "payload correction has no allocated SQL receiver");
    // Transformer directions from the observed continuation compete only on genuinely
    // inhabited physical stages. The stage planner will read these prefixes at the winning site.
    for (leaf,ids) in &evidence.physical_histories.native_cursors {
        let duty = authored
            .iter()
            .find(|a| a.scoped == *leaf)
            .and_then(|a| a.duty.as_ref());
        let optional = matches!(
            duty,
            Some(&SqlMeasurementDuty::ToolObservationBoundary)
                | Some(&SqlMeasurementDuty::GqaHabitRelease)
                | Some(&SqlMeasurementDuty::ModePlanParrotCloak { .. })
        );
        let thinking_subcone = is_thinking_subcone_duty(duty);
        let supported = if optional {
            native_stage_support(ids, &evidence.physical_histories.tapes)
        } else if thinking_subcone {
            native_stage_support(ids, &evidence.physical_histories.tapes)
                && evidence.post_think_readouts.contains_key(leaf)
        } else {
            evidence.post_think_readouts.contains_key(leaf)
                || evidence.physical_histories.entry_headwinds.contains_key(leaf)
        };
        if !supported {
            if thinking_subcone {
                evidence.post_think_readouts.remove(leaf);
            }
            continue;
        }
        ensure!(!evidence.stages.contains_key(leaf),"duplicate native PostThink observation");
        let mut rows=Vec::new();let mut origins=Vec::new();
        let mut foreground_prefixes = BTreeSet::new();
        if thinking_subcone {
            for &id in ids {
                let h = evidence
                    .physical_histories
                    .tapes
                    .get(id)
                    .context("missing measured thought prefix")?;
                if h.role != EvidenceRole::Background {
                    foreground_prefixes.insert((&h.world_id, &h.spans));
                }
            }
        }
        for &id in ids {
            let h=evidence.physical_histories.tapes.get(id).context("missing measured thought prefix")?;
            if thinking_subcone
                && h.role == EvidenceRole::Background
                && foreground_prefixes.contains(&(&h.world_id, &h.spans))
            {
                continue;
            }
            rows.push(EvidenceRow::from_history(rows.len(),h));
            origins.push(Some(id));
        }
        evidence.stages.insert(leaf.clone(),rows);
        evidence.physical_histories.rows.insert(leaf.clone(),origins);
    }
    let mut tensors = BTreeMap::new();
    for (name, ids) in super::semantic::register_fit_rows(evidence,program)? {
        tensors.insert(name,Tensor::integers(ids));
    }
    let protected:Vec<_>=["geometry.vocab_top_k_eigvecs","geometry.protected_sql_embeddings"].iter()
        .filter_map(|k|geometry.get(*k)).flatten().collect();
    for operation in &program.kernels {
        if matches!(operation.kernel, FitKernel::NopeRelationalBridge { .. }) {
            if let Some(edges)=evidence.physical_histories.relational.get(&operation.key) {
                use portia_compiler::cartridge_compile::gpu_fit::FitReceiver;
                let mut offsets=vec![0i64];
                let mut rows=Vec::new();
                let mut key_rows=Vec::new();
                let mut query_rows=Vec::new();
                for (i,e) in edges.iter().enumerate() {
                    offsets.push(offsets.last().copied().unwrap().checked_add(i64::try_from(e.decoys.len())?).context("too many relational decoys")?);
                    for (role,k,q) in [(EvidenceRole::Positive,e.key,e.query),(EvidenceRole::Negative,e.key_off,e.query_off),(EvidenceRole::Background,e.key_background,e.background)] {
                        let h=&evidence.physical_histories.tapes[k];
                        ensure!(h.role==role,"relational selector conflicts with the captured role");
                        rows.push(EvidenceRow::from_history(i,h));
                        key_rows.push(Some(k));
                        query_rows.push(Some(q));
                    }
                }
                for r in &operation.receivers {
                    let origins=match r{FitReceiver::Key{..}=>&key_rows, FitReceiver::Query{..}=>&query_rows,_=>anyhow::bail!("unexpected relational endpoint")};
                    ensure!(evidence.stages.insert(r.leaf().into(),rows.clone()).is_none(),"conflicting independent relational supervision");
                    evidence.physical_histories.rows.insert(r.leaf().into(),origins.clone());
                }
                evidence.stages.insert(operation.key.clone(),rows);
                evidence.physical_histories.rows.insert(operation.key.clone(),query_rows);
                tensors.insert(operation.inputs["decoy_offsets"].clone(),Tensor::integers(offsets));
                tensors.insert(operation.inputs["forbidden"].clone(),Tensor::rows(&protected,plan.d_model)?);
            }
            continue;
        }
        if !matches!(operation.kernel, FitKernel::LaminarTransport { .. }) {
            continue;
        }
        // Each channel's captured source/destination share the same task decision.
        let mut origin_set = BTreeSet::new();
        for receiver in &operation.receivers {
            let Some(rows) = evidence.stages.get(receiver.leaf()) else {
                continue;
            };
            let tapes = &evidence.physical_histories.rows[receiver.leaf()];
            for (label, origin) in rows.iter().zip(tapes) {
                if label.role == EvidenceRole::Positive {
                    origin_set.insert(
                        origin
                            .context("positive SQL transport cursor lacks its measured prefix")?,
                    );
                }
            }
        }
        if origin_set.is_empty() {
            continue;
        }
        let mut labels = Vec::new();
        let mut ids = Vec::new();
        let mut offsets = vec![0i64];
        let mut tapes = Vec::new();
        for index in origin_set {
            let source = evidence
                .physical_histories
                .tapes
                .get(index)
                .context("transport references missing source history")?;
            let n = ids.len();
            ids.extend(
                source
                    .spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied().map(i64::from)),
            );
            ensure!(
                ids.len() > n && source.role == EvidenceRole::Positive,
                "transport probe is not a measured positive prefix"
            );
            offsets.push(i64::try_from(ids.len())?);
            labels.push(EvidenceRow {
                world_id: source.world_id.clone(),
                pack: source.pack.clone(),
                fold: source.fold,
                role: source.role,
                row: tapes.len(),
            });
            tapes.push(Some(index));
        }
        let inputs = &operation.inputs;
        tensors.insert(inputs["probe_ids"].clone(), Tensor::integers(ids));
        tensors.insert(inputs["probe_offsets"].clone(), Tensor::integers(offsets));
        tensors.insert(
            inputs["forbidden"].clone(),
            Tensor::rows(&protected, plan.d_model)?,
        );
        evidence.stages.insert(operation.key.clone(), labels);
        evidence
            .physical_histories
            .rows
            .insert(operation.key.clone(), tapes);
    }
    if !tensors.is_empty() {
        ensure!(
            evidence.operands.is_none(),
            "SQL fit already names an unrelated operand archive"
        );
        evidence.operands = Some(publish(&tensors, output)?);
    }
    Ok(())
}

#[cfg(test)]
mod cold_entry_tests {
    use super::*;
    use portia_compiler::{
        cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole::*, PhysicalFitHistories},
        lowering::{CaptureBankSpan, CaptureHistory},
    };
    use portia_core::{CartridgeBank, Mode, PrefillSegmentKind};

    #[test]
    fn cold_entry_enrolls_matched_ordinal_zero_and_disjoint_background_in_both_folds() -> Result<()>
    {
        let mut physical = PhysicalFitHistories::default();
        let mut worlds = BTreeMap::<u32, EntrySites>::new();
        let duty = "thinking_entry/cold_uninspected_headwind";
        for (world, role, prompt) in [
            (0, Positive, 71),
            (0, Negative, 72),
            (1, Positive, 81),
            (1, Negative, 82),
            (2, Background, 91),
            (3, Background, 92),
        ] {
            let fold = super::super::CalibrationWorldFingerprint::evidence_fold(world);
            let id = physical.tapes.len();
            physical.tapes.push(CaptureHistory {
                world_id: world.to_string(),
                pack: "fixture".into(),
                fold,
                role,
                intervention: None,
                spans: vec![
                    CaptureBankSpan {
                        requested_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                        bank: CartridgeBank::Base,
                        token_ids: vec![prompt],
                    },
                    CaptureBankSpan {
                        requested_bank: CartridgeBank::ThinkingStance,
                        bank: CartridgeBank::Base,
                        token_ids: vec![90],
                    },
                ],
            });
            worlds
                .entry(world)
                .or_default()
                .entry((Mode::Probe, 0))
                .or_default()
                .entry(role)
                .or_default()
                .insert(id);
        }
        enroll_cold_entry(&mut physical, duty.to_owned(), worlds)?;
        let cursors = &physical.native_cursors[duty];
        assert_eq!(physical.entry_headwinds[duty].len(), 2);
        for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
            let support = &physical.entry_headwind_support[duty][&fold];
            assert_eq!(
                support.matched_by_prediction_ordinal,
                BTreeMap::from([(0, 1)])
            );
            assert_eq!(support.disjoint_background_worlds, 1);
            for role in [Positive, Background] {
                assert_eq!(
                    cursors
                        .iter()
                        .filter(|&&id| {
                            let tape = &physical.tapes[id];
                            tape.role == role && tape.fold == fold
                        })
                        .count(),
                    1
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod native_stage_support_tests {
    use super::*;
    use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
    use portia_compiler::lowering::CaptureHistory;

    fn tape(world: &str, fold: EvidenceFold, role: EvidenceRole) -> CaptureHistory {
        CaptureHistory {
            intervention: None,
            world_id: world.to_owned(),
            pack: "journal".to_owned(),
            fold,
            role,
            spans: Vec::new(),
        }
    }

    #[test]
    fn optional_native_stages_need_pos_and_neg_cursors_in_both_folds() {
        let tapes = [
            tape("fit-pos", EvidenceFold::Fit, EvidenceRole::Positive),
            tape("fit-neg", EvidenceFold::Fit, EvidenceRole::Negative),
            tape("guard-pos", EvidenceFold::Guard, EvidenceRole::Positive),
            tape("guard-neg", EvidenceFold::Guard, EvidenceRole::Negative),
        ];
        for duty in [
            SqlMeasurementDuty::ToolObservationBoundary,
            SqlMeasurementDuty::GqaHabitRelease,
            SqlMeasurementDuty::ModePlanParrotCloak { mode: portia_core::Mode::Write },
        ] {
            assert!(matches!(
                Some(&duty),
                Some(&SqlMeasurementDuty::ToolObservationBoundary)
                    | Some(&SqlMeasurementDuty::GqaHabitRelease)
                    | Some(&SqlMeasurementDuty::ModePlanParrotCloak { .. })
            ));
            assert!(native_stage_support(&[0, 1, 2, 3], &tapes));
            assert!(!native_stage_support(&[0, 1], &tapes));
            assert!(!native_stage_support(&[0, 2], &tapes));
            assert!(!native_stage_support(&[], &tapes));
        }
    }
}

#[cfg(test)]
mod thinking_subcone_rebind_tests {
    use super::*;
    use crate::nursery_cmd::oracle_capture::{
        checkpoint::{self, CaptureTokenizer},
        harvester::{
            evidence::{CapturedDecisionRows, CaptureTrajectory, TeacherDecision},
            reference_decode_policy,
            tape::{HistoryObservations, ToolReceipt},
        },
        obligations::assemble_oracle_obligations,
        procedural::{build_procedural_work_units, fit_evidence, rollout},
        rebind::{rebind_oracle_capture_bundle, OracleCaptureRebindConfig},
        OracleCaptureBundleJson, DEFAULT_ORACLE_CAPTURE_SEED,
    };
    use half::bf16;
    use portia_arch::wire::deployment::InstalledSubstrate;
    use portia_compiler::{
        cartridge_compile::{
            gpu_fit::{EvidenceFold, MeasuredSqlReadout, PostThinkPolarity},
            CaptureScope, CaptureStatus, CompileCartridgeInputSpec, CompilerWeightGeometrySpec,
        },
        ir::{PlanTopologyWitness, SidecarBindingReceipt},
        lowering::online::OnlineLayout,
        model_identity::compute_snapshot_compatibility_key,
        write_f64_sidecar_views, CheckpointGeometryOptions, QwenCheckpointConfig, SidecarRows,
    };
    use portia_core::{
        domain::epistemic::{CognitiveHabit, ThinkingSubcone},
        relay::BankResolutionPolicy,
        CartridgeBank, ComputeDtype, GenerationStopReason, Mode, PenOwner, PrefillSegmentKind,
        QwenTurnWireStyle, WireBankKey,
    };
    use portia_nursery::{procedural_sql::StepHarvestRole, InteractionChannel};
    use portia_runtime::{
        calibration::{
            CalibrationModeChoice, CalibrationThinkingClose, CalibrationThinkingTrace,
            CalibrationThoughtEmission, CalibrationTurnCapture, RouterBackgroundStep,
        },
        emit_active_replay_spans_for_turn, emit_settled_replay_spans_for_turn,
        EpisodeSpanKind, EpisodeWireSpan,
    };
    use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};
    use serde_json::json;

    fn synthetic_byte_level_sql_tokenizer_json() -> Vec<u8> {
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut byte_chars = ['\0'; 256];
        let mut extra = 0_u32;
        for (b, (&is_direct, dst)) in direct.iter().zip(byte_chars.iter_mut()).enumerate() {
            if is_direct {
                *dst = char::from_u32(b as u32).unwrap();
            } else {
                *dst = char::from_u32(256 + extra).unwrap();
                extra += 1;
            }
        }
        let mut vocab = serde_json::Map::new();
        for (tid, &ch) in byte_chars.iter().enumerate() {
            let mut buf = [0_u8; 4];
            vocab.insert(ch.encode_utf8(&mut buf).to_owned(), json!(tid));
        }
        let words = [
            "ĠProbe", "ĠRead", "ĠAsk", "ĠWrite", "ĠResult", "ĠHold", "The", "SELECT", "UPDATE",
            "INSERT", "DELETE", "RETURN", "Ġrows", "Ġempty", "ĊĊ", "ĠĊ", "Wait",
        ];
        let mut next_id = 256usize;
        for w in words {
            vocab.insert(w.to_owned(), json!(next_id));
            next_id += 1;
        }
        let mut added_tokens = Vec::new();
        for (piece, special) in [
            ("<|endoftext|>", true),
            ("<|im_start|>", false),
            ("<|im_end|>", false),
            ("<think>", false),
            ("</think>", false),
        ] {
            vocab.insert(piece.to_owned(), json!(next_id));
            added_tokens.push(json!({
                "id": next_id,
                "content": piece,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": special,
            }));
            next_id += 1;
        }
        while next_id < 512 {
            vocab.insert(format!("tok_{next_id:04}"), json!(next_id));
            next_id += 1;
        }
        serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": vocab,
                "merges": []
            }
        }))
        .unwrap()
    }

    fn write_synth_qwen35_checkpoint(dir: &Path) -> CaptureTokenizer {
        std::fs::create_dir_all(dir).unwrap();
        let tok_bytes = synthetic_byte_level_sql_tokenizer_json();
        std::fs::write(dir.join("tokenizer.json"), &tok_bytes).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            br#"{"model_max_length": 32768}"#,
        )
        .unwrap();
        let harness =
            lark_bpe_proptest::TokenizerHarness::from_hf_tokenizer_json_bytes(&tok_bytes).unwrap();
        let vocab = 512usize;
        let (d, m, layers) = (64usize, 32usize, 8usize);
        let layer_types: Vec<&str> = (0..layers)
            .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let cfg = json!({
            "model_type": "qwen3_5",
            "text_config": {
                "dtype": "bfloat16",
                "hidden_size": d,
                "intermediate_size": m,
                "num_hidden_layers": layers,
                "vocab_size": vocab,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "partial_rotary_factor": 0.25,
                "tie_word_embeddings": false,
                "layer_types": layer_types,
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut emb = vec![0.0_f64; vocab * d];
        let mut lm_head = vec![0.0_f64; vocab * d];
        for r in 0..vocab {
            emb[r * d + (d - 1)] = 1.0;
            lm_head[r * d + (r % (d - 4))] = 2.0 + (r % 7) as f64 * 0.25;
            lm_head[r * d + ((r * 3 + 1) % (d - 4))] += 0.5;
        }
        let mut tensors: Vec<(String, Vec<usize>, Vec<f64>)> = vec![
            ("model.language_model.norm.weight".into(), vec![d], vec![0.25; d]),
            ("model.language_model.embed_tokens.weight".into(), vec![vocab, d], emb),
            ("lm_head.weight".into(), vec![vocab, d], lm_head),
        ];
        for l in 0..layers {
            tensors.push((
                format!("model.language_model.layers.{l}.post_attention_layernorm.weight"),
                vec![d],
                vec![0.125; d],
            ));
            let (mut wg, mut wu, mut wd) = (vec![0.0; m * d], vec![0.0; m * d], vec![0.0; d * m]);
            wg[0] = 1.0;
            wu[0] = 1.0;
            wd[0] = 0.25;
            tensors.push((format!("model.language_model.layers.{l}.mlp.gate_proj.weight"), vec![m, d], wg));
            tensors.push((format!("model.language_model.layers.{l}.mlp.up_proj.weight"), vec![m, d], wu));
            tensors.push((format!("model.language_model.layers.{l}.mlp.down_proj.weight"), vec![d, m], wd));
        }

        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, values) in &tensors {
            let start = payload.len();
            for &v in values {
                payload.extend_from_slice(&bf16::from_f64(v).to_bits().to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.clone(),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&hdr_bytes);
        bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();

        let sha256 = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&tok_bytes));
        CaptureTokenizer {
            bytes: tok_bytes,
            sha256,
            harness,
        }
    }

    fn build_two_world_bundle(
        dir: &Path,
        ckpt_dir: &Path,
        cap_tok: &CaptureTokenizer,
        include_circular_wait: bool,
    ) -> Result<(std::path::PathBuf, LoweredSqlCircuitPlan)> {
        let qwen_cfg = QwenCheckpointConfig::from_checkpoint_dir(ckpt_dir)?;
        let compat = compute_snapshot_compatibility_key(
            ckpt_dir,
            Some("Qwen/Qwen3.5-0.8B"),
            ComputeDtype::Bfloat16,
            None,
        )?;
        let topology = PlanTopologyWitness::from_checkpoint_config(compat, &qwen_cfg);
        let backend = tokenizers::Tokenizer::from_bytes(&cap_tok.bytes).map_err(anyhow::Error::msg)?;
        let target_layer = 6usize;
        let mut plan = portia_sql_recipes::elaborate_sql_scale_circuit_plan(
            &backend,
            &topology,
            (&qwen_cfg).into(),
            None,
            target_layer,
            None,
            QwenTurnWireStyle::PostThinkDirect,
        )?;
        let close_tok = plan.stance.as_ref().and_then(|s| s.thinking_close).unwrap();
        let mode_first = checkpoint::mode_first_tokens(&cap_tok.harness)?;
        let mode_starters: BTreeMap<Mode, u32> =
            mode_first.iter().map(|(&tid, &m)| (m, tid)).collect();

        let (units, _, _) = build_procedural_work_units(
            InteractionChannel::HumanColleague,
            None,
            2,
            DEFAULT_ORACLE_CAPTURE_SEED,
            None,
            None,
            1,
            true,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        )?;
        // Pick one Fit unit (even world_id) and one Guard unit (odd world_id).
        let fit_unit = units
            .iter()
            .find(|u| u.fold.world_id.is_multiple_of(2))
            .expect("fit world unit")
            .clone();
        let guard_unit = units
            .iter()
            .find(|u| !u.fold.world_id.is_multiple_of(2))
            .expect("guard world unit")
            .clone();
        let selected_units = vec![fit_unit, guard_unit];

        let mut harvester = crate::nursery_cmd::oracle_capture::harvester::OnPolicyOracleHarvester::new_merge_sink(
            &cap_tok.harness,
            plan.aux_layer,
            target_layer,
            qwen_cfg.d_model,
            32,
        )?
        .with_wire_style(QwenTurnWireStyle::PostThinkDirect)
        .with_max_thinking_tokens(Some(512));

        let bank_policy = BankResolutionPolicy::UnpatchedBaseTrunk;
        for unit in &selected_units {
            let tree = &unit.tree;
            let node = &tree.nodes[0];
            let backend_db =
                portia_nursery::procedural_sql::open_node_pre_state_backend(&tree.world, node)?;
            let mut driver = LiveSqlSessionDriver::from_backend(
                backend_db,
                crate::nursery_cmd::scenario_tree::node_runner::node_write_policy(node),
            )?;
            driver.set_interaction_channel(tree.channel);
            driver.set_current_date(tree.world.session_date());
            let socket = driver.session_socket();
            let socket_wire = socket.system_envelope();
            let prompt_wire = portia_runtime::format_user_prompt_envelope(&node.user_prompt);

            let mut history_spans = vec![
                EpisodeWireSpan {
                    kind: EpisodeSpanKind::EnvironmentSocket {
                        turn_index: 0,
                        socket,
                    },
                    pen: PenOwner::HarnessPen,
                    requested_bank: CartridgeBank::Base,
                    resolved_bank: CartridgeBank::Base,
                    producer_bank: None,
                    thinking_budget_forced: false,
                    inferred_mode: None,
                    token_ids: cap_tok.harness.tokenize_str(&socket_wire),
                    text: socket_wire,
                    captured_layers: Default::default(),
                    captured_sites: Default::default(),
                },
                EpisodeWireSpan {
                    kind: EpisodeSpanKind::UserPromptSegment {
                        turn_index: 0,
                        segment: PrefillSegmentKind::User,
                    },
                    pen: PenOwner::HarnessPen,
                    requested_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                    resolved_bank: CartridgeBank::Base,
                    producer_bank: None,
                    thinking_budget_forced: false,
                    inferred_mode: None,
                    token_ids: cap_tok.harness.tokenize_str(&prompt_wire),
                    text: prompt_wire,
                    captured_layers: Default::default(),
                    captured_sites: Default::default(),
                },
            ];
            let trajectory = CaptureTrajectory::new(
                tree,
                node,
                 crate::nursery_cmd::oracle_capture::CalibrationTrajectoryVariant::CanonicalPrimary,
                0,
            )?;
            let mut observations = HistoryObservations::new();

            // Record first two harvested steps: step 0 (`Uninspected` Probe) and step 1 (`Disclosed`).
            for (step_idx, step) in node.reference_steps.iter().enumerate().take(2) {
                let StepHarvestRole::Harvest(rule) = step.harvest_role else {
                    break;
                };
                let legal = driver.legal_modes()?;
                let mode = step.mode;
                let think_body = if step_idx == 0 {
                    // Cold Uninspected turn speculating a backticked identifier -> Sub-cone A Pos!
                    "The user asked a question. Maybe table `billing_accounts` has customer_id? Let me run SHOW TABLES first."
                } else if include_circular_wait {
                    // Disclosed post-inspection turn with settled first pass (Sub-cone B Bg + Sub-cone C Neg)
                    // followed by 2nd `\n\nWait` circular rehash (Sub-cone C Pos)!
                    "The catalog disclosed the tables clearly, so let us inspect the schema columns.\n\nWait, should I check another table?\n\nWait, no, DESCRIBE is already the exact next step."
                } else {
                    // Disclosed post-inspection turn with clean first-pass reasoning only (0 waits).
                    "The catalog disclosed the tables clearly, so let us inspect the schema columns right away."
                };
                let plan_line = "Inspect schema state.";
                let mut active = emit_active_replay_spans_for_turn(
                    step_idx,
                    mode,
                    think_body,
                    plan_line,
                    &step.payload,
                    &bank_policy,
                );
                for s in &mut active {
                    s.token_ids = cap_tok.harness.tokenize_str(&s.text);
                    if s.pen != PenOwner::HarnessPen {
                        s.producer_bank = Some(s.resolved_bank);
                    }
                }
                let opener_ids = cap_tok
                    .harness
                    .tokenize_str(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL);
                let body_token_ids = cap_tok.harness.tokenize_str(think_body);
                let lo = opener_ids.len();
                let hi = lo + body_token_ids.len();
                active[0].token_ids = opener_ids
                    .iter()
                    .chain(&body_token_ids)
                    .copied()
                    .chain(std::iter::once(close_tok.get()))
                    .collect();
                let post_think = CalibrationThinkingTrace {
                    text: active[0].text.clone(),
                    token_ids: active[0].token_ids.clone(),
                    teacher_forced: false,
                    close: Some(CalibrationThinkingClose::ModelGenerated),
                    model_emission: Some(CalibrationThoughtEmission {
                        stop_reason: Some(GenerationStopReason::StopToken {
                            token_id: close_tok.get(),
                        }),
                        span_tokens: Some([lo, hi]),
                        text: think_body.to_owned(),
                        token_ids: body_token_ids,
                    }),
                };

                let router_framing_ids = cap_tok
                    .harness
                    .tokenize_str(portia_core::relay::POST_THINK_MODE_OPEN_FRAMING);
                let router_label = format!(" {}]", mode.as_str());
                let router_label_ids = cap_tok.harness.tokenize_str(&router_label);
                active[1].token_ids = router_framing_ids
                    .iter()
                    .chain(&router_label_ids)
                    .copied()
                    .collect();
                let router_decision_tok = router_label_ids[0];
                let trie = cap_tok.harness.tok_env().tok_trie();
                let router_bg: Vec<RouterBackgroundStep> = router_label_ids
                    .iter()
                    .map(|&tid| RouterBackgroundStep {
                        token_id: tid,
                        token_piece: String::from_utf8_lossy(&trie.decode(&[tid])).into_owned(),
                        captured_layers: Default::default(),
                    })
                    .collect();

                let open_byte_len = active[3].text.find('\n').expect("payload opener newline") + 1;
                let open_ids = cap_tok.harness.tokenize_str(&active[3].text[..open_byte_len]);
                let payload_body_ids =
                    cap_tok.harness.tokenize_str(&active[3].text[open_byte_len..]);
                let open_tok_len = open_ids.len();
                active[3].token_ids = open_ids.into_iter().chain(payload_body_ids).collect();
                let payload_bytes = open_byte_len..active[3].text.len();
                let payload_tokens = open_tok_len..active[3].token_ids.len();

                let router_row = harvester.row_token_ids.len();
                harvester.row_trajectory_ids.push(unit.fold.world_id);
                harvester
                    .row_banks
                    .push(WireBankKey(CartridgeBank::OrientTrunk));
                harvester.row_token_ids.push(router_decision_tok);
                harvester.groups.entry(rule).or_default().push(router_row);
                for bg in &router_bg {
                    let bg_row = harvester.row_token_ids.len();
                    harvester.row_trajectory_ids.push(unit.fold.world_id);
                    harvester
                        .row_banks
                        .push(WireBankKey(CartridgeBank::OrientTrunk));
                    harvester.row_token_ids.push(bg.token_id);
                    harvester.router_background_rows.push(bg_row);
                }
                let row_end = harvester.row_token_ids.len();

                let settled_all = emit_settled_replay_spans_for_turn(
                    step_idx,
                    mode,
                    plan_line,
                    &step.payload,
                    &bank_policy,
                );
                let mut settled_tail: [EpisodeWireSpan; 4] =
                    settled_all[1..].to_vec().try_into().unwrap();
                for s in &mut settled_tail {
                    s.token_ids = cap_tok.harness.tokenize_str(&s.text);
                }

                let mut turn_cap = CalibrationTurnCapture {
                    completed_choice: (legal.as_slice().len() >= 2).then(|| {
                        CalibrationModeChoice {
                            mode,
                            legal: legal.clone(),
                            token_ids: router_label_ids,
                        }
                    }),
                    history_spans: history_spans.clone(),
                    router_top_token_ids: vec![mode_starters[&mode]],
                    post_think: Some(post_think),
                    thinking_entry_layers: Default::default(),
                    wire_style: QwenTurnWireStyle::PostThinkDirect,
                    oracle_mode: mode,
                    generated_plan_line: format!(" {plan_line}\n"),
                    router_decision_layers: Default::default(),
                    router_background: router_bg,
                    plan_rows: Vec::new(),
                    payload_rows: Vec::new(),
                    payload_tokens,
                    plan_token_start: None,
                    payload_bytes,
                    full_turn_wire: String::new(),
                    spans: active,
                    settled_tail_spans: settled_tail,
                };

                harvester.evidence.record(
                    TeacherDecision {
                        legal_modes: &legal,
                        trajectory: &trajectory,
                        observations: &observations,
                        outlier: None,
                        bindings: None,
                        reference_step: step_idx,
                        warranted: true,
                        r6_resolution: None,
                    },
                    rule,
                    CapturedDecisionRows {
                        rows: router_row..row_end,
                        presence: None,
                        result_selector: None,
                        result_fork_offset: None,
                        plan_offsets: Vec::new(),
                    },
                    &mode_first,
                    &cap_tok.harness,
                    &mut turn_cap,
                )?;

                let obs = driver.execute_turn(mode, &step.payload, |_| {
                    Ok(portia_core::SessionInterruptReply::ApproveWrite)
                });
                let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
                let receipt = ToolReceipt::from_driver(&driver, &step.payload, &obs, &obs_wire)?;
                harvester
                    .evidence
                    .record_reply(&trajectory, step_idx, &receipt, &obs_wire)?;

                let mut settled_spans = emit_settled_replay_spans_for_turn(
                    step_idx,
                    mode,
                    plan_line,
                    &step.payload,
                    &bank_policy,
                );
                for s in &mut settled_spans {
                    s.token_ids = cap_tok.harness.tokenize_str(&s.text);
                    if s.pen != PenOwner::HarnessPen {
                        s.producer_bank = Some(s.resolved_bank);
                    }
                }
                history_spans.extend(settled_spans);
                observations.insert(step_idx, receipt);
                history_spans.push(EpisodeWireSpan {
                    kind: EpisodeSpanKind::ToolObservation {
                        turn_index: step_idx,
                        event_id: format!("tool-{step_idx}"),
                        route: portia_core::RouteTag::ToDatabase,
                    },
                    pen: PenOwner::HarnessPen,
                    requested_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
                    resolved_bank: CartridgeBank::Base,
                    producer_bank: None,
                    thinking_budget_forced: false,
                    inferred_mode: None,
                    token_ids: cap_tok.harness.tokenize_str(&obs_wire),
                    text: obs_wire,
                    captured_layers: Default::default(),
                    captured_sites: Default::default(),
                });
            }
        }

        let rollout_rows = rollout::Rows::default();
        let assembled = assemble_oracle_obligations(
            &harvester,
            &rollout_rows,
            InteractionChannel::HumanColleague,
            target_layer,
            qwen_cfg.base_intermediate_size,
            128,
            &plan,
            &cap_tok.harness,
        )?;

        let mut readout_ids = assembled.payload_token_vec.clone();
        readout_ids.push(close_tok.get());
        readout_ids.extend(
            harvester
                .evidence
                .tape
                .fit_thinking_continuation_tokens(
                    &harvester.evidence.decisions,
                    &harvester.row_trajectory_ids,
                    close_tok,
                    &cap_tok.harness,
                )?,
        );
        readout_ids.sort_unstable();
        readout_ids.dedup();

        let mut weight_geometry = CompilerWeightGeometrySpec::extract_from_checkpoint(
            ckpt_dir,
            &CheckpointGeometryOptions::new(Some(target_layer), &readout_ids),
        )?;
        let geom_matrices = weight_geometry.take_safetensors_matrices();

        for d in &mut harvester.evidence.decisions {
            d.positive_router_row = assembled.positive_router_rows.get(&d.router_row).copied();
        }
        harvester.evidence.tape.verify(
            &mut harvester.evidence.decisions,
            &cap_tok.harness,
            &harvester.row_token_ids,
        )?;

        let pairs = Default::default();
        let mut evidence = fit_evidence(
            &selected_units,
            &harvester,
            &assembled.obligations,
            &plan,
            &pairs,
            Vec::new(),
            &rollout_rows,
        )?;
        let bundle_path = dir.join(if include_circular_wait {
            "source_full.json"
        } else {
            "source_sparse.json"
        });
        super::bind(&plan, &mut evidence, &geom_matrices, &bundle_path)?;

        let installed = InstalledSubstrate::read(ckpt_dir)?;
        evidence.installed_substrate_sha256 = Some(installed.sha256);

        let total_rows = harvester.row_token_ids.len();
        let zero_rows = vec![vec![0.125_f64; qwen_cfg.d_model]; total_rows];
        let sidecar_name = format!(
            "{}.activations.safetensors",
            bundle_path.file_name().unwrap().to_str().unwrap()
        );
        let sidecar_path = dir.join(&sidecar_name);
        let mut sidecar_tensors: BTreeMap<String, SidecarRows<'_>> = BTreeMap::from([
            (
                format!("activations.{target_layer}"),
                SidecarRows::Geometry(zero_rows.as_slice()),
            ),
            (
                format!("residuals.{target_layer}"),
                SidecarRows::Geometry(zero_rows.as_slice()),
            ),
        ]);
        for (k, m) in &geom_matrices {
            sidecar_tensors.insert(k.clone(), SidecarRows::Geometry(m.as_slice()));
        }
        let logical_sha = write_f64_sidecar_views(&sidecar_path, &sidecar_tensors)?;
        let raw_sha = portia_runtime::hash_local_file_sha256(&sidecar_path)?.0;
        plan.bind_capture_sidecar(SidecarBindingReceipt {
            sidecar_rel_path: sidecar_name.clone(),
            raw_safetensors_sha256: raw_sha.clone(),
            logical_capture_sha256: logical_sha,
        })?;
        let tok_binding = cap_tok.publish(&bundle_path)?;
        let bundle = OracleCaptureBundleJson {
            tokenizer: tok_binding,
            room_counts_by_depth: BTreeMap::from([(0, 2)]),
            compile_input: CompileCartridgeInputSpec {
                fit_evidence: evidence,
                slot_obligations: Vec::new(),
                capture_scope: Some(CaptureScope {
                    independent_worlds: 2,
                    fit_worlds: 1,
                    guard_worlds: 1,
                    reasons: vec!["synthetic 2-world unit test".into()],
                }),
                placement_measurements: None,
                status: CaptureStatus::DiagnosticActivations,
                activations_safetensors: Some(sidecar_name.into()),
                activations_safetensors_sha256: Some(raw_sha),
                obligations: Some(assembled.obligations),
                required_payload_modes: vec![Mode::Probe, Mode::Read],
                capture_row_banks: harvester.row_banks,
                row_trajectory_ids: harvester.row_trajectory_ids,
                lowered_circuit_plan: Some(serde_json::value::to_raw_value(&plan)?),
                model_family: Some("Qwen/Qwen3.5-0.8B".into()),
                checkpoint_revision: Some("unit-test-rev".into()),
                base_intermediate_size: Some(qwen_cfg.base_intermediate_size),
                widened_slots: Some(128),
                compiler_weight_geometry: Some(weight_geometry),
                ..CompileCartridgeInputSpec::default()
            },
            calibration_worlds: selected_units.iter().map(|u| u.fold.clone()).collect(),
            reference_decode_policy: reference_decode_policy(
                QwenTurnWireStyle::PostThinkDirect,
                32,
                Some(512),
            ),
            operational_tape: harvester.evidence.tape,
            oracle_decisions: harvester.evidence.decisions,
            router_mode_first_tokens: mode_first,
            rule_support: Default::default(),
            observation_fork_arms: Default::default(),
            sibling_pairs: Default::default(),
            capture_row_token_ids: harvester.row_token_ids,
            empty_result_fork_rows: Vec::new(),
            nonempty_result_fork_rows: Vec::new(),
        };
        std::fs::write(&bundle_path, serde_json::to_vec(&bundle)?)?;
        Ok((bundle_path, plan))
    }

    #[test]
    fn thinking_subcones_emit_thinking_stance_cursors_gate_sparse_folds_and_roundtrip_rebind(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("synth_ckpt");
        let cap_tok = write_synth_qwen35_checkpoint(&ckpt_dir);

        // 1. Witnessed Sub-cone A + B + C capture + `--rebind-capture-from` round-trip:
        let full_dir = tmp.path().join("full");
        std::fs::create_dir_all(&full_dir)?;
        let (source_full, plan) = build_two_world_bundle(&full_dir, &ckpt_dir, &cap_tok, true)?;
        let guard_desc = plan
            .thinking_subcone_hands_off_guard()
            .expect("Sub-cone B guard descriptor");

        let rebound_full = full_dir.join("rebound_full.json");
        let rcpt = rebind_oracle_capture_bundle(
            &source_full,
            &rebound_full,
            &OracleCaptureRebindConfig {
                checkpoint_dir: Some(ckpt_dir.clone()),
                model: ckpt_dir.to_string_lossy().into_owned(),
                target_layer: Some(6),
                ..OracleCaptureRebindConfig::default()
            },
        )?;
        assert_eq!(rcpt.target_layer, 6);

        let (hydrated_spec, rebound_plan) = portia_sql_recipes::read_sql_fit_capture(
            &rebound_full,
            Some(&ckpt_dir),
            portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
        )?;
        let fe = &hydrated_spec.fit_evidence;

        // Sub-cone B (`fresh_evidence_hands_off`) must NEVER appear as a standalone stage key:
        assert!(
            !fe.stages.contains_key(&guard_desc.scoped)
                && !fe.physical_histories.native_cursors.contains_key(&guard_desc.scoped)
                && !fe.post_think_readouts.contains_key(&guard_desc.scoped),
            "Sub-cone B hands-off guard must allocate zero standalone stage keys"
        );

        let expected_leaves = [
            "portia_sql_Sub1B/thinking_entry/inspect_before_committing",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_sensor",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_to_scout",
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_sensor",
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_handoff",
        ];
        for leaf in expected_leaves {
            let rows = fe
                .stages
                .get(leaf)
                .unwrap_or_else(|| panic!("expected admitted ThinkingStance stage {leaf}"));
            let origins = &fe.physical_histories.rows[leaf];
            assert_eq!(rows.len(), origins.len());

            // Pos, Neg, and Sub-cone B Bg must all be present across Fit and Guard folds:
            for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
                for role in [
                    EvidenceRole::Positive,
                    EvidenceRole::Negative,
                    EvidenceRole::Background,
                ] {
                    assert!(
                        rows.iter().any(|r| r.fold == fold && r.role == role),
                        "stage {leaf} missing ({fold:?}, {role:?}) in {rows:?}"
                    );
                }
            }

            // Every cursor on a `ThinkingStance` leaf must end strictly on `CartridgeBank::ThinkingStance`:
            for &origin in origins {
                let tape_idx = origin.expect("replayable physical history index");
                let h = &fe.physical_histories.tapes[tape_idx];
                assert_eq!(
                    h.spans.last().map(|s| s.requested_bank),
                    Some(CartridgeBank::ThinkingStance),
                    "bank mismatch on {leaf} cursor"
                );
            }

            // Fit-fold `post_think_readouts` (`CloseOverContinuation`) + hydrated `measured_readouts`:
            let pt = fe
                .post_think_readouts
                .get(leaf)
                .unwrap_or_else(|| panic!("missing post_think_readouts for {leaf}"));
            assert_eq!(pt.polarity, PostThinkPolarity::CloseOverContinuation);
            assert!(!pt.continuation_histories.is_empty());
            for &cont_idx in &pt.continuation_histories {
                let cont = &fe.physical_histories.tapes[cont_idx];
                assert_eq!(cont.fold, EvidenceFold::Fit);
                assert_eq!(
                    cont.spans.last().map(|s| s.requested_bank),
                    Some(CartridgeBank::ThinkingStance)
                );
            }
            assert!(
                matches!(
                    fe.measured_readouts.get(leaf),
                    Some(MeasuredSqlReadout::Measured { direction, .. })
                        if direction.iter().any(|&v| v != 0.0)
                ),
                "missing hydrated non-zero W_U readout direction for {leaf}"
            );
        }

        // Verify `PrecommitmentHabit`, `ThinkingSubconeSensor`, and `ThinkingSubconeHandoff` duties match:
        let duties = rebound_plan.native_measurement_duties();
        assert!(duties.iter().any(|d| {
            d.duty
                == Some(SqlMeasurementDuty::PrecommitmentHabit {
                    habit: CognitiveHabit::InspectBeforeCommitting,
                })
        }));
        assert!(duties.iter().any(|d| {
            d.duty
                == Some(SqlMeasurementDuty::ThinkingSubconeHandoff {
                    subcone: ThinkingSubcone::PostSettlementCircularHandoff,
                })
        }));

        // 2. Sparse 2-room capture without `2nd+` `\n\nWait`s cleanly omits Sub-cone C in `WindTunnelRapid`
        //    while retaining witnessed Sub-cone A!
        let sparse_dir = tmp.path().join("sparse");
        std::fs::create_dir_all(&sparse_dir)?;
        let (source_sparse, _) = build_two_world_bundle(&sparse_dir, &ckpt_dir, &cap_tok, false)?;
        let (sparse_spec, sparse_plan) = portia_sql_recipes::read_sql_fit_capture(
            &source_sparse,
            Some(&ckpt_dir),
            portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
        )?;
        let sfe = &sparse_spec.fit_evidence;
        for a_leaf in [
            "portia_sql_Sub1B/thinking_entry/inspect_before_committing",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_sensor",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_to_scout",
        ] {
            assert!(sfe.stages.contains_key(a_leaf), "Sub-cone A leaf {a_leaf} should stay admitted");
        }
        for c_leaf in [
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_sensor",
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_handoff",
        ] {
            assert!(
                !sfe.stages.contains_key(c_leaf) && !sfe.post_think_readouts.contains_key(c_leaf),
                "un-witnessed Sub-cone C leaf {c_leaf} must be cleanly omitted"
            );
        }
        let layout = OnlineLayout::for_plan(
            sparse_plan.lowered(),
            sfe,
            "unit-test-rev",
            qwen_cfg_intermediate(&ckpt_dir),
            128,
            None,
        )?
        .expect("online layout");
        let pending = layout
            .pending_placement(
                portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
                &Default::default(),
            )?
            .expect("profile-guided SQL stance");
        assert!(
            !pending
                .candidates()
                .probes
                .iter()
                .any(|p| p.rule.contains("post_settlement_circular")),
            "omitted Sub-cone C must emit zero placement probes in WindTunnelRapid"
        );
        assert!(
            pending
                .candidates()
                .probes
                .iter()
                .any(|p| p.rule.ends_with("uninspected_speculation_sensor")),
            "witnessed Sub-cone A sensor must remain eligible for placement"
        );
        Ok(())
    }

    fn qwen_cfg_intermediate(ckpt_dir: &Path) -> usize {
        QwenCheckpointConfig::from_checkpoint_dir(ckpt_dir)
            .unwrap()
            .base_intermediate_size
    }

    fn copy_dir_flat(src: &Path, dst: &Path) -> Result<()> {
        std::fs::create_dir_all(dst)?;
        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                std::fs::copy(entry.path(), dst.join(entry.file_name()))?;
            }
        }
        Ok(())
    }

    #[test]
    fn rebind_accepts_optional_companion_files_and_rejects_physical_mutations() -> Result<()> {
        use portia_compiler::cartridge_compile::gpu_fit::AcquisitionMount;
        use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
        use portia_core::LayerIndex;

        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("synth_ckpt");
        let cap_tok = write_synth_qwen35_checkpoint(&ckpt_dir);
        let orig_substrate = InstalledSubstrate::read(&ckpt_dir)?.sha256;

        let src_dir = tmp.path().join("src");
        std::fs::create_dir_all(&src_dir)?;
        let (source_full, _) = build_two_world_bundle(&src_dir, &ckpt_dir, &cap_tok, false)?;

        let portable_dir = tmp.path().join("portable");
        std::fs::create_dir_all(&portable_dir)?;
        let portable_src = portable_dir.join("portable_capture.json");
        std::fs::copy(&source_full, &portable_src)?;

        // Add optional Hugging Face companion files (`merges.txt`, `vocab.json`, `generation_config.json`)
        // downloaded by `snapshot_download` that are absent from `from_pretrained` minimal caches.
        let ckpt_companions = tmp.path().join("synth_ckpt_companions");
        copy_dir_flat(&ckpt_dir, &ckpt_companions)?;
        std::fs::write(ckpt_companions.join("merges.txt"), b"#version: 0.2\nG a\n")?;
        std::fs::write(ckpt_companions.join("vocab.json"), br#"{"a": 0}"#)?;
        std::fs::write(
            ckpt_companions.join("generation_config.json"),
            br#"{"eos_token_id": 273}"#,
        )?;
        let companion_substrate = InstalledSubstrate::read(&ckpt_companions)?.sha256;
        assert_ne!(companion_substrate, orig_substrate);

        // 1. Full sidecar-present rebind updates `installed_substrate_sha256` and passes hydration:
        let rebound_full = tmp.path().join("out_full").join("rebound_full.json");
        rebind_oracle_capture_bundle(
            &source_full,
            &rebound_full,
            &OracleCaptureRebindConfig {
                checkpoint_dir: Some(ckpt_companions.clone()),
                model: ckpt_companions.to_string_lossy().into_owned(),
                ..OracleCaptureRebindConfig::default()
            },
        )?;
        let (full_spec, _) = portia_sql_recipes::read_sql_fit_capture(
            &rebound_full,
            Some(&ckpt_companions),
            portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
        )?;
        assert_eq!(
            full_spec.fit_evidence.installed_substrate_sha256.as_deref(),
            Some(companion_substrate.as_str())
        );

        // 2. Portable JSON-only rebind (and stock `AcquisitionMount`) updates `installed_substrate_sha256`:
        let mut stock_acq_bundle: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&portable_src)?)?;
        stock_acq_bundle["fit_evidence"]["physical_histories"]["acquisition"] = serde_json::to_value(
            AcquisitionMount::stock(orig_substrate.clone())?,
        )?;
        let stock_acq_src = portable_dir.join("portable_stock_acq.json");
        std::fs::write(&stock_acq_src, serde_json::to_vec(&stock_acq_bundle)?)?;

        let rebound_portable = tmp.path().join("out_portable").join("rebound_portable.json");
        rebind_oracle_capture_bundle(
            &stock_acq_src,
            &rebound_portable,
            &OracleCaptureRebindConfig {
                checkpoint_dir: Some(ckpt_companions.clone()),
                model: ckpt_companions.to_string_lossy().into_owned(),
                ..OracleCaptureRebindConfig::default()
            },
        )?;
        let (portable_spec, _) = portia_sql_recipes::read_sql_fit_capture(
            &rebound_portable,
            Some(&ckpt_companions),
            portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
        )?;
        assert_eq!(
            portable_spec.fit_evidence.installed_substrate_sha256.as_deref(),
            Some(companion_substrate.as_str())
        );
        assert_eq!(
            portable_spec
                .fit_evidence
                .physical_histories
                .acquisition
                .as_ref()
                .map(AcquisitionMount::substrate_sha256),
            Some(companion_substrate.as_str())
        );

        // 3. Missing or malformed `installed_substrate_sha256` fails closed:
        for bad_sub in [serde_json::Value::Null, json!(""), json!("not-a-sha256")] {
            let mut broken = stock_acq_bundle.clone();
            broken["fit_evidence"]["installed_substrate_sha256"] = bad_sub;
            let broken_src = portable_dir.join("broken_sub.json");
            std::fs::write(&broken_src, serde_json::to_vec(&broken)?)?;
            let err_out = tmp.path().join("err_out").join("rebound.json");
            assert!(
                rebind_oracle_capture_bundle(
                    &broken_src,
                    &err_out,
                    &OracleCaptureRebindConfig {
                        checkpoint_dir: Some(ckpt_companions.clone()),
                        model: ckpt_companions.to_string_lossy().into_owned(),
                        ..OracleCaptureRebindConfig::default()
                    },
                )
                .is_err()
            );
        }

        // 4. Mounted cartridge `AcquisitionMount` fails closed if substrate digest changed:
        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 32,
            widened_slots: 2,
            ..Default::default()
        };
        manifest.permanent_static.insert(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 32,
                slot_hi: 33,
                w_gate: vec![vec![1.0]],
                w_up: vec![vec![1.0]],
                w_down: vec![vec![1.0]],
                ..Default::default()
            }],
        );
        let raw_manifest = serde_json::to_string(&manifest)?;
        let manifest_sha = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&raw_manifest));
        let mounted_acq = AcquisitionMount::mounted(
            orig_substrate.clone(),
            manifest_sha,
            "b".repeat(64),
            raw_manifest,
        )?;
        let mut mounted_bundle = stock_acq_bundle.clone();
        mounted_bundle["fit_evidence"]["physical_histories"]["acquisition"] =
            serde_json::to_value(mounted_acq)?;
        let mounted_src = portable_dir.join("mounted_acq.json");
        std::fs::write(&mounted_src, serde_json::to_vec(&mounted_bundle)?)?;
        assert!(
            rebind_oracle_capture_bundle(
                &mounted_src,
                &tmp.path().join("err_mounted").join("rebound.json"),
                &OracleCaptureRebindConfig {
                    checkpoint_dir: Some(ckpt_companions.clone()),
                    model: ckpt_companions.to_string_lossy().into_owned(),
                    ..OracleCaptureRebindConfig::default()
                },
            )
            .is_err()
        );

        // 5. Real weight, config, framed-tokenizer, or chat-template mutations fail closed:
        let ckpt_bad_weight = tmp.path().join("ckpt_bad_weight");
        copy_dir_flat(&ckpt_dir, &ckpt_bad_weight)?;
        let mut shard = std::fs::read(ckpt_bad_weight.join("model.safetensors"))?;
        let last = shard.len() - 1;
        shard[last] ^= 0x01;
        std::fs::write(ckpt_bad_weight.join("model.safetensors"), shard)?;
        assert!(
            rebind_oracle_capture_bundle(
                &portable_src,
                &tmp.path().join("err_weight").join("rebound.json"),
                &OracleCaptureRebindConfig {
                    checkpoint_dir: Some(ckpt_bad_weight.clone()),
                    model: ckpt_bad_weight.to_string_lossy().into_owned(),
                    ..OracleCaptureRebindConfig::default()
                },
            )
            .is_err()
        );

        let ckpt_bad_cfg = tmp.path().join("ckpt_bad_cfg");
        copy_dir_flat(&ckpt_dir, &ckpt_bad_cfg)?;
        let mut cfg_bytes = std::fs::read(ckpt_bad_cfg.join("config.json"))?;
        cfg_bytes.push(b'\n');
        std::fs::write(ckpt_bad_cfg.join("config.json"), cfg_bytes)?;
        assert!(
            rebind_oracle_capture_bundle(
                &portable_src,
                &tmp.path().join("err_cfg").join("rebound.json"),
                &OracleCaptureRebindConfig {
                    checkpoint_dir: Some(ckpt_bad_cfg.clone()),
                    model: ckpt_bad_cfg.to_string_lossy().into_owned(),
                    ..OracleCaptureRebindConfig::default()
                },
            )
            .is_err()
        );

        let ckpt_bad_jinja = tmp.path().join("ckpt_bad_jinja");
        copy_dir_flat(&ckpt_dir, &ckpt_bad_jinja)?;
        std::fs::write(ckpt_bad_jinja.join("chat_template.jinja"), b"{{ messages }}")?;
        assert!(
            rebind_oracle_capture_bundle(
                &portable_src,
                &tmp.path().join("err_jinja").join("rebound.json"),
                &OracleCaptureRebindConfig {
                    checkpoint_dir: Some(ckpt_bad_jinja.clone()),
                    model: ckpt_bad_jinja.to_string_lossy().into_owned(),
                    ..OracleCaptureRebindConfig::default()
                },
            )
            .is_err()
        );

        let ckpt_bad_tok = tmp.path().join("ckpt_bad_tok");
        copy_dir_flat(&ckpt_dir, &ckpt_bad_tok)?;
        std::fs::write(
            ckpt_bad_tok.join("tokenizer_config.json"),
            br#"{"model_max_length": 16384}"#,
        )?;
        assert!(
            rebind_oracle_capture_bundle(
                &portable_src,
                &tmp.path().join("err_tok").join("rebound.json"),
                &OracleCaptureRebindConfig {
                    checkpoint_dir: Some(ckpt_bad_tok.clone()),
                    model: ckpt_bad_tok.to_string_lossy().into_owned(),
                    ..OracleCaptureRebindConfig::default()
                },
            )
            .is_err()
        );

        Ok(())
    }
}
