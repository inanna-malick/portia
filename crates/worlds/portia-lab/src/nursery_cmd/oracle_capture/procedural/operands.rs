//! Join SQL's typed measurement duties to actual rows, exact bank histories,
//! and checkpoint readouts before the capture JSON is made visible.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitEvidence, FitKernel, TensorFile,
};
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};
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

pub(super) fn record_native_origins(
    plan: &LoweredSqlCircuitPlan,
    evidence: &mut FitEvidence,
    decisions: &super::super::evidence::DecisionEvidence,
    worlds: &BTreeMap<u32, (String, String)>,
    row_worlds: &[u32],
    twins: &super::super::evidence::VerifiedPairs,
    rejected: Vec<(u32,Vec<portia_compiler::lowering::CaptureBankSpan>)>,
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
            decisions.tape.native_cursors(decision, &duties, close)?;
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
        for e in measured.events {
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
        let optional = matches!(
            authored
                .iter()
                .find(|a| a.scoped == *leaf)
                .and_then(|a| a.duty.as_ref()),
            Some(&SqlMeasurementDuty::ToolObservationBoundary)
                | Some(&SqlMeasurementDuty::GqaHabitRelease)
                | Some(&SqlMeasurementDuty::ModePlanParrotCloak { .. })
        );
        let supported = if optional {
            native_stage_support(ids, &evidence.physical_histories.tapes)
        } else {
            evidence.post_think_readouts.contains_key(leaf)
                || evidence.physical_histories.entry_headwinds.contains_key(leaf)
        };
        if !supported {
            continue;
        }
        ensure!(!evidence.stages.contains_key(leaf),"duplicate native PostThink observation");
        let mut rows=Vec::new();let mut origins=Vec::new();
        for &id in ids {
            let h=evidence.physical_histories.tapes.get(id).context("missing measured thought prefix")?;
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
