//! Two independently written domain fragments for the mixed native assembly fixture.
use crate::{
    cartridge_compile::category_v2::stance_capture::{
        StanceCollector, StanceFiles, StanceProbeConfig,
    },
    discovery::{
        epistemic::stance::{
            StanceControl, StanceCursor, StanceDomain, StanceSample, StanceVerdict,
        },
        sibling_cov::SiblingObservationSplit,
    },
    lowering::CaptureBankSpan,
};
use anyhow::Result;
use portia_arch::bpe_encoder::HfPlainBpeEncoder;
use portia_core::{
    CapturedLayerState, CartridgeBank,
    domain::epistemic::{
        BoundaryGrade, CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading,
        Identifiability, Resolvability, Visibility,
    },
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct CountWitness {
    has_distractor: bool,
}
impl EpistemicEvidence for CountWitness {
    fn epistemic_reading(&self) -> EpistemicReading {
        EpistemicReading {
            coords: EpistemicCoords {
                visibility: Visibility::EvidenceObserved,
                identifiability: Identifiability::PointSettled,
                resolvability: Resolvability::ToolReachable,
            },
            habits: self
                .has_distractor
                .then_some(CognitiveHabit::IsolateDistractors)
                .into_iter()
                .collect(),
        }
    }
}

pub(super) fn install_tokenizer(dir: &Path) -> Result<()> {
    let words = [
        "[UNK]",
        "Math",
        "Sql",
        "count",
        "distractor",
        "control",
        "zero",
        "one",
        "two",
        "three",
        "scaffold",
        "<|im_start|>assistant",
        "<think>",
    ];
    let vocab: BTreeMap<_, _> = words.into_iter().enumerate().map(|(i, w)| (w, i)).collect();
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "model":{"type":"WordLevel","unk_token":"[UNK]","vocab":vocab},
            "pre_tokenizer":{"type":"WhitespaceSplit"},
        }))?,
    )?;
    Ok(())
}

fn cursor(encoder: &HfPlainBpeEncoder, prompt: &str) -> Result<StanceCursor> {
    StanceCursor::thinking_entry(vec![
        CaptureBankSpan {
            requested_bank: CartridgeBank::Base,
            bank: CartridgeBank::Base,
            token_ids: encoder.encode_checkpoint_wire(prompt)?,
        },
        CaptureBankSpan {
            requested_bank: CartridgeBank::ThinkingStance,
            bank: CartridgeBank::Base,
            token_ids: encoder
                .encode_checkpoint_wire(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL)?,
        },
    ])
}

pub(super) struct Sources {
    pub registration: PathBuf,
    states: BTreeMap<Vec<u32>, CapturedLayerState>,
}

pub(super) fn registration(
    dir: &Path,
    checkpoint: &Path,
    revision: &str,
    layer: usize,
) -> Result<Sources> {
    let mut states = BTreeMap::new();
    let encoder = HfPlainBpeEncoder::from_file(&checkpoint.join("tokenizer.json"))?;
    let mut digests = BTreeMap::new();
    let habit = CognitiveHabit::IsolateDistractors;
    for domain in [StanceDomain::Math, StanceDomain::Sql] {
        let path = dir.join(format!("{domain:?}.json"));
        let mut recorder = StanceCollector::new(
            StanceProbeConfig {
                habit,
                scaffold: "scaffold".into(),
                within_domain_ridge: 0.1,
                out_json: path.clone(),
            },
            domain,
            revision.to_owned(),
            layer,
        )?;
        for (i, (name, x)) in [("zero", -12.), ("one", 12.), ("two", 8.), ("three", 0.)]
            .into_iter()
            .enumerate()
        {
            let fit = i < 2;
            let protected = i == 3;
            let raw = format!("{domain:?} count distractor {name}");
            let id = format!("{domain:?}-{name}");
            let split = if fit {
                SiblingObservationSplit::CalibrationFit
            } else {
                SiblingObservationSplit::DevGuard
            };
            assert!(recorder.observe(id.clone(), split, &raw, |arm| {
                let scaffolded = arm != raw;
                let expected = 7 + i;
                let answer = if protected || scaffolded {
                    expected
                } else {
                    expected + 1
                };
                let witness = CountWitness {
                    has_distractor: true,
                };
                let grade = if answer == expected {
                    BoundaryGrade::Pass(witness)
                } else {
                    BoundaryGrade::Fail(witness)
                };
                let mut row = vec![0.; 16];
                if protected {
                    row[3] = 20.;
                } else {
                    row[0] = 20.;
                    row[1] = x;
                    if scaffolded {
                        row[1] += 5.;
                        row[2] += 2.;
                    }
                }
                // A different determinate world from the same family is evaluated on both
                // arms. Its tokens, answer and evidence do not come from the challenge.
                let control = if domain == StanceDomain::Math {
                    let control_task = format!(
                        "{domain:?} count control {name}{}",
                        if scaffolded { "\nscaffold" } else { "" }
                    );
                    let control_rows: Vec<_> = (0..=i).collect();
                    let verdict = if control_rows.len() == i + 1 {
                        StanceVerdict::Pass
                    } else {
                        StanceVerdict::Fail
                    };
                    let control_cursor = cursor(&encoder, &control_task)?;
                    let StanceCursor::ThinkingEntry { spans } = &control_cursor else { unreachable!() };
                    let tokens = spans.iter().flat_map(|s| s.token_ids.iter().copied()).collect();
                    let mut quiet = vec![0.; 16];
                    quiet[3] = 20.;
                    assert!(states.insert(tokens, CapturedLayerState {
                        pre_mlp: quiet.clone(), residual: Some(quiet),
                    }).is_none());
                    Some(StanceControl {
                        source_family: "arithmetic_count".into(),
                        world_id: format!("{id}-determinate"),
                        prompt_sha256: format!("{:x}", Sha256::digest(control_task.as_bytes())),
                        cursor: control_cursor,
                        verdict,
                        epistemic: CountWitness {
                            has_distractor: false,
                        }
                        .epistemic_reading(),
                    })
                } else {
                    None
                };
                let state = CapturedLayerState {
                    pre_mlp: row.clone(),
                    residual: Some(row),
                };
                let cursor = cursor(&encoder, arm)?;
                let StanceCursor::ThinkingEntry { spans } = &cursor else {
                    unreachable!()
                };
                let ids = spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect::<Vec<_>>();
                assert!(states.insert(ids, state.clone()).is_none());
                Ok((
                    grade,
                    StanceSample {
                        state,
                        cursor,
                        physical_pack: Some(format!("{domain:?}-pack")),
                        source_family: control.as_ref().map(|c| c.source_family.clone()),
                        control,
                    },
                ))
            })?);
        }
        recorder.finish()?;
        digests.insert(domain, format!("{:x}", Sha256::digest(fs::read(path)?)));
    }
    let files = StanceFiles {
        math: "Math.json".into(),
        sql: "Sql.json".into(),
        coding_guard: None,
        fragment_sha256: digests,
    };
    let output = dir.join("stance-registration.json");
    fs::write(
        &output,
        serde_json::to_vec(&BTreeMap::from([(habit, files)]))?,
    )?;
    Ok(Sources {
        registration: output,
        states,
    })
}

#[test]
fn registered_guard_digest_requires_observed_coding_source() -> Result<()> {
    let dir = tempfile::tempdir()?;
    install_tokenizer(dir.path())?;
    let sources = registration(dir.path(), dir.path(), "fixture", 0)?;
    let registration: BTreeMap<CognitiveHabit, StanceFiles> =
        serde_json::from_slice(&fs::read(sources.registration)?)?;
    let mut files = registration[&CognitiveHabit::IsolateDistractors].clone();
    files.fragment_sha256.insert(
        StanceDomain::Coding,
        files.fragment_sha256[&StanceDomain::Math].clone(),
    );
    let Err(error) = files.open_fragment(&dir.path().join(&files.math), StanceDomain::Math, true)
    else {
        anyhow::bail!("accepted a registered coding guard with no source");
    };
    assert!(error.to_string().contains("coding guard source"));
    Ok(())
}

impl Sources {
    pub(super) fn predecessor_archive(
        &self,
        input: &Path,
        installed: &Path,
        submitted: &crate::cartridge_compile::category_v2::CategoryV2CompileInputSpec,
        evidence: &crate::cartridge_compile::gpu_fit::FitEvidence,
        checkpoint: &str,
    ) -> Result<crate::lowering::StageEvidenceArchive> {
        use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
        use crate::ir::regalloc::allocate_neural_registers;
        use crate::lowering::{
            ArchivedStage, ArchivedStagePass, CaptureHistory, CaptureRegistry, InputHistories,
            ReceiverInput, RuleCaptureData, StageEvidenceArchive, StageReplay,
        };
        use crate::numerics::StateMatrix;
        let dir = input.parent().unwrap();
        let plan = submitted.plan.lowered();
        let circuit = plan.circuit.as_ref().unwrap();
        let allocation = allocate_neural_registers(circuit, 4)?;
        let mut histories = evidence.physical_histories.tapes.clone();
        let mut states = histories
            .iter()
            .map(|h| {
                let tokens = h
                    .spans
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect::<Vec<_>>();
                self.states[&tokens].clone()
            })
            .collect::<Vec<_>>();
        let stance_rows = histories.len();
        for (i, role) in [EvidenceRole::Positive, EvidenceRole::Negative]
            .into_iter()
            .enumerate()
        {
            let mut row = vec![0.; 16];
            row[if i == 0 { 0 } else { 3 }] = 20.;
            states.push(CapturedLayerState {
                pre_mlp: row.clone(),
                residual: Some(row),
            });
            histories.push(CaptureHistory {
                world_id: format!("fisher-world-{i}"),
                pack: "fisher-fixture".into(),
                fold: EvidenceFold::Fit,
                role,
                spans: vec![CaptureBankSpan {
                    requested_bank: CartridgeBank::ThinkingStance,
                    bank: CartridgeBank::Base,
                    token_ids: vec![4 + i as u32],
                }],
                intervention: None,
            });
        }
        let mut stages = Vec::new();
        for stage in circuit.capture_plan()?.stages {
            let mut matrices = BTreeMap::new();
            let mut inputs = Vec::new();
            for input in stage.receiver_inputs(&allocation) {
                let (trigger, on, normalized) = match input {
                    ReceiverInput::On(t, _) => (t, true, true),
                    ReceiverInput::Residual(t, _) => (t, true, false),
                    ReceiverInput::Off(t, _) => (t, false, true),
                    ReceiverInput::OffResidual(t, _) => (t, false, false),
                    _ => anyhow::bail!("unexpected operand in two-rotation fixture"),
                };
                let group = allocation
                    .coalesced_groups
                    .iter()
                    .find(|g| g.trigger == trigger)
                    .unwrap();
                let fisher =
                    allocation.allocated_wires[group.member_wire_indices[0]].label == "fisher";
                let history_indices = histories
                    .iter()
                    .enumerate()
                    .filter(|(n, h)| {
                        (*n >= stance_rows) == fisher && (h.role == EvidenceRole::Positive) == on
                    })
                    .map(|(n, _)| n)
                    .collect::<Vec<_>>();

                let rows = history_indices
                    .iter()
                    .map(|&n| {
                        if normalized {
                            states[n].pre_mlp.clone()
                        } else {
                            states[n].residual.clone().unwrap()
                        }
                    })
                    .collect::<Vec<_>>();
                matrices.insert(input, StateMatrix::from_rows("precursor fixture", &rows)?);
                inputs.push(InputHistories {
                    input,
                    rows: history_indices
                        .iter()
                        .map(|&i| histories[i].clone())
                        .collect(),
                });
            }
            let mut registry = CaptureRegistry::new();
            for &(t, l) in &stage.triggers {
                let crate::ir::TriggerHandle::Locus(locus) = t else {
                    anyhow::bail!("unexpected non-locus receiver")
                };
                registry.bind_locus_slice(
                    locus,
                    l,
                    RuleCaptureData::standard_positive(
                        matrices[&ReceiverInput::On(t, l)].clone(),
                        matrices[&ReceiverInput::Residual(t, l)].clone(),
                        matrices[&ReceiverInput::Off(t, l)].clone(),
                        Default::default(),
                    ),
                );
                registry.bind_off_residuals(
                    t,
                    l,
                    matrices[&ReceiverInput::OffResidual(t, l)].clone(),
                );
            }
            crate::cartridge_compile::category_v2::bind_stage_calibration(
                input,
                Some(submitted),
                &allocation,
                &stage,
                &mut registry,
                installed,
                evidence,
            )?;
            let predecessor = ArchivedStagePass::record(
                &stage,
                &allocation,
                &registry,
                &StageReplay {
                    executable_sha256: None,
                    histories: inputs,
                },
                &mut histories,
                dir,
            )?;
            stages.push(ArchivedStage {
                receiver_groups: stage.receiver_groups,
                predecessor,
                deployed: None,
            });
        }
        Ok(StageEvidenceArchive {
            selection: Default::default(),
            fit_batches: Vec::new(),
            frozen_executable_sha256: None,
            retained_groups: None,
            plan_sha256: format!("{:x}", Sha256::digest(serde_json::to_vec(plan)?)),
            checkpoint_config_sha256: checkpoint.into(),
            allocation_sha256: allocation.physical_sha256()?,
            histories,
            stages,
        })
    }
}

/// Re-sign a single changed physical measurement without changing its observed tokens or provenance.
pub(super) fn altered_archive(
    pristine: &crate::lowering::StageEvidenceArchive,
    dir: &Path,
    change_axis: bool,
) -> Result<crate::lowering::StageEvidenceArchive> {
    let mut altered = pristine.clone();
    let stage = altered
        .stages
        .iter_mut()
        .find(|s| s.receiver_groups.contains(&1))
        .unwrap();
    let pass = &mut stage.predecessor;
    let (_, mut data) = crate::ir::bind_and_verify_activation_sidecar(
        &dir.join(&pass.sidecar.sidecar_rel_path),
        None,
        None,
    )?;
    let (key, row) = if change_axis {
        ("target.1", 0)
    } else {
        let receiver = pass
            .inputs
            .iter()
            .find(|r| {
                r.history_indices.iter().any(|&i| {
                    altered.histories[i].world_id == "Math-two"
                        && altered.histories[i].role
                            == crate::cartridge_compile::gpu_fit::EvidenceRole::Positive
                })
            })
            .unwrap();
        (
            receiver.tensor.as_str(),
            receiver
                .history_indices
                .iter()
                .position(|&i| altered.histories[i].world_id == "Math-two")
                .unwrap(),
        )
    };
    data.get_mut(key).unwrap()[row][0] += 1.;
    let path = dir.join("changed.safetensors");
    crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
        &path,
        &data
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect(),
    )?;
    pass.sidecar = crate::ir::bind_and_verify_activation_sidecar(&path, None, None)?.0;
    Ok(altered)
}
