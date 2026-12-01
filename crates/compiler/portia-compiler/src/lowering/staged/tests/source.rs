use super::{BANK, FAMILY, NAMES, REVISION};
use crate::{
    cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole},
    ir::{regalloc::RegisterAllocationPlan, Circuit, Locus, TriggerHandle},
    lowering::{
        ArchivedStage, ArchivedStagePass, CaptureBankSpan, CaptureHistory, CaptureRegistry,
        HeadwindGuard, InputHistories, ReceiverInput, RuleCaptureData, StageEvidenceArchive,
        StageReplay,
    },
    numerics::StateMatrix,
    solvers::mlp::headwind::{HeadwindEvidence, HeadwindWorldRow},
};
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, LayerIndex};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Kind {
    Failed,
    Passed,
    Background,
}
#[derive(Deserialize)]
pub(super) struct Row {
    pub duty: usize,
    pub fold: EvidenceFold,
    pub kind: Kind,
    pub world_id: String,
    pub tokens: Vec<u32>,
    requested_bank: CartridgeBank,
    resolved_bank: CartridgeBank,
    pub residual: Vec<f64>,
    pub pre_mlp: Vec<f64>,
    pub mlp_output: Vec<f64>,
    pub logits: Vec<f64>,
}
#[derive(Deserialize)]
pub(super) struct Native {
    pub gate: Vec<Vec<f64>>,
    pub up: Vec<Vec<f64>>,
    pub down_cols: Vec<Vec<f64>>,
    pub norm: Vec<f64>,
}
#[derive(Deserialize)]
pub(super) struct Observations {
    pub readback: Option<crate::wire::WireCartridgeManifestJson>,
    pub base_intermediate_size: usize,
    pub native: Native,
    pub axes: Vec<Vec<f64>>,
    pub rows: Vec<Row>,
    pub readout_tokens: Vec<[usize; 2]>,
    installed_substrate_sha256: String,
}
pub(super) fn matrix(rows: &[Vec<f64>]) -> Result<StateMatrix> {
    Ok(StateMatrix::from_rows("observed pre-MLP fixture", rows)?)
}
impl Row {
    pub fn history(&self) -> CaptureHistory {
        let role = match self.kind {
            Kind::Failed => EvidenceRole::Positive,
            Kind::Passed => EvidenceRole::Negative,
            Kind::Background => EvidenceRole::Background,
        };
        CaptureHistory {
            pack: NAMES[self.duty].into(),
            world_id: self.world_id.clone(),
            fold: self.fold,
            role,
            spans: vec![CaptureBankSpan {
                requested_bank: self.requested_bank,
                bank: self.resolved_bank,
                token_ids: self.tokens.clone(),
            }],
            intervention: None,
        }
    }
}
fn python() -> Command {
    let mut cmd =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    cmd.env(
        "PYTHONPATH",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts"),
    )
    .env("OMP_NUM_THREADS", "1");
    cmd
}
impl Observations {
    pub fn measure(dir: &Path, manifest: Option<&Path>) -> Result<Self> {
        let mut cmd = python();
        cmd.arg(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/lowering/staged/tests/conditional_rows.py"),
        )
        .arg(dir);
        if let Some(file) = manifest {
            cmd.arg(file);
        }
        let o = cmd.output()?;
        ensure!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let o: Self = serde_json::from_reader(fs::File::open(dir.join(if manifest.is_some() {
            "mounted_rows.json"
        } else {
            "stock_rows.json"
        }))?)?;
        ensure!(
            o.rows.len() == 72
                && o.rows.iter().all(|r| r.requested_bank == BANK
                    && r.resolved_bank
                        == if manifest.is_some() {
                            BANK
                        } else {
                            CartridgeBank::Base
                        })
        );
        Ok(o)
    }
    pub fn pick(&self, duty: usize, fold: EvidenceFold, kind: Kind) -> Vec<&Row> {
        self.rows
            .iter()
            .filter(|r| r.duty == duty && r.fold == fold && r.kind == kind)
            .collect()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        circuit: &Circuit,
        alloc: &RegisterAllocationPlan,
        triggers: &[Locus; 4],
        twins: &[Locus; 3],
        checkpoint: &Path,
        dir: &Path,
        sha: Option<&str>,
        mount: Option<&mut StageEvidenceArchive>,
    ) -> Result<(StageEvidenceArchive, CaptureRegistry)> {
        use EvidenceFold::{Fit, Guard};
        use Kind::{Background, Failed, Passed};
        let layer = LayerIndex::new(0);
        let by_input = |input: ReceiverInput| -> Result<Vec<&Row>> {
            let (handle, is_on, guard) = match input {
                ReceiverInput::On(t, _) | ReceiverInput::Residual(t, _) => (t, true, None),
                ReceiverInput::Off(t, _) | ReceiverInput::OffResidual(t, _) => (t, false, None),
                ReceiverInput::HeadwindGuard(t, _, k) => (t, false, Some(k)),
                _ => anyhow::bail!("unrelated stage receiver"),
            };
            let twin = twins.iter().position(|&t| TriggerHandle::from(t) == handle);
            let i = triggers
                .iter()
                .position(|&t| TriggerHandle::from(t) == handle)
                .or(twin)
                .context("unknown latch")?;
            Ok(if i == 3 {
                self.rows
                    .iter()
                    .filter(|r| r.duty == 3 && (r.kind == Failed) == is_on)
                    .collect()
            } else {
                let (f, k) = match guard {
                    Some(HeadwindGuard::Failed) => (Guard, Failed),
                    Some(HeadwindGuard::Passed) => (Guard, Passed),
                    Some(HeadwindGuard::Background) => (Guard, Background),
                    None if !is_on => (Fit, Background),
                    None if twin.is_some() => (Fit, Passed),
                    None => (Fit, Failed),
                };
                self.pick(i, f, k)
            })
        };
        let mut registry = CaptureRegistry::new();
        for &t in triggers.iter().chain(twins) {
            let on = by_input(ReceiverInput::On(t.into(), layer))?;
            let off = by_input(ReceiverInput::Off(t.into(), layer))?;
            let m = |r: &[&Row], raw: bool| {
                matrix(
                    &r.iter()
                        .map(|r| {
                            if raw {
                                r.residual.clone()
                            } else {
                                r.pre_mlp.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            };
            registry.bind_locus_slice(
                t,
                layer,
                RuleCaptureData::standard_positive(
                    m(&on, false)?,
                    m(&on, true)?,
                    m(&off, false)?,
                    Default::default(),
                ),
            );
            registry.bind_off_residuals(t.into(), layer, m(&off, true)?);
        }
        for (i, &t) in triggers[..3].iter().enumerate() {
            let rows = |f, k| self.pick(i, f, k);
            let labels = |f, k| {
                rows(f, k)
                    .into_iter()
                    .map(|r| HeadwindWorldRow::measure(r.world_id.clone(), &r.pre_mlp))
                    .collect()
            };
            let tensor = |k| {
                matrix(
                    &rows(Guard, k)
                        .into_iter()
                        .map(|r| r.pre_mlp.clone())
                        .collect::<Vec<_>>(),
                )
            };
            registry.bind_headwind(
                t.into(),
                layer,
                HeadwindEvidence {
                    wrong_minus_right_sha256: HeadwindWorldRow::digest(&self.axes[i]),
                    fit_failed: labels(Fit, Failed),
                    fit_passed: labels(Fit, Passed),
                    fit_background: labels(Fit, Background),
                    guard_failed: labels(Guard, Failed),
                    guard_passed: labels(Guard, Passed),
                    guard_background: labels(Guard, Background),
                }
                .bind_rows(
                    tensor(Failed)?,
                    tensor(Passed)?,
                    tensor(Background)?,
                )?,
            );
        }
        let mut archive = if let Some(a) = mount.as_deref() {
            a.clone()
        } else {
            let plan = self.plan(dir, circuit, checkpoint)?;
            StageEvidenceArchive {
                plan_sha256: format!("{:x}", Sha256::digest(serde_json::to_vec(&plan)?)),
                checkpoint_config_sha256: plan
                    .topology
                    .as_ref()
                    .unwrap()
                    .compatibility
                    .checkpoint_config_sha256()
                    .into(),
                allocation_sha256: alloc.physical_sha256()?,
                retained_groups: None,
                histories: vec![],
                stages: vec![],
            }
        };
        for stage in circuit.capture_plan()?.stages {
            let histories = stage
                .receiver_inputs(alloc)
                .into_iter()
                .map(|input| {
                    Ok(InputHistories {
                        input,
                        rows: by_input(input)?.iter().map(|r| r.history()).collect(),
                    })
                })
                .collect::<Result<_>>()?;
            let arm = ArchivedStagePass::record(
                &stage,
                alloc,
                &registry,
                &StageReplay {
                    executable_sha256: sha.map(str::to_owned),
                    histories,
                },
                &mut archive.histories,
                dir,
            )?;
            if sha.is_some() {
                archive
                    .stages
                    .iter_mut()
                    .find(|s| s.receiver_groups == stage.receiver_groups)
                    .context("unknown deployed stage")?
                    .deployed = Some(arm);
            } else {
                archive.stages.push(ArchivedStage {
                    receiver_groups: stage.receiver_groups,
                    predecessor: arm,
                    deployed: None,
                });
            }
        }
        if let Some(a) = mount {
            *a = archive.clone();
        }
        Ok((archive, registry))
    }
    fn plan(
        &self,
        dir: &Path,
        circuit: &Circuit,
        checkpoint: &Path,
    ) -> Result<crate::ir::LoweredCircuitPlan> {
        use crate::ir::{
            lowered_plan::{
                CircuitDomainSpec, CircuitPlacementKind, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
            },
            LoweredCircuitPlan, PlanTopologyWitness,
        };
        use portia_arch::{
            model_identity::compute_snapshot_compatibility_key,
            wire::deployment::{BankProtocol, BankRoutingPlan},
        };
        use portia_core::{ComputeDtype, LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
        let rows = self.rows.iter().filter(|r| r.duty == 3).collect::<Vec<_>>();
        let mut tables = BTreeMap::from([
            (
                "activations.0".into(),
                rows.iter().map(|r| r.pre_mlp.clone()).collect::<Vec<_>>(),
            ),
            (
                "residuals.0".into(),
                rows.iter().map(|r| r.residual.clone()).collect(),
            ),
            (
                "geometry.norm_weight".into(),
                vec![self.native.norm.clone()],
            ),
        ]);
        for (i, name) in super::NAMES[..3].iter().enumerate() {
            for (suffix, kind, raw) in [
                ("on", Kind::Failed, false),
                ("res", Kind::Failed, true),
                ("off", Kind::Background, false),
                ("twin", Kind::Passed, false),
                ("twin_res", Kind::Passed, true),
            ] {
                tables.insert(
                    format!("{name}.{suffix}"),
                    self.pick(i, EvidenceFold::Fit, kind)
                        .into_iter()
                        .map(|row| {
                            if raw {
                                row.residual.clone()
                            } else {
                                row.pre_mlp.clone()
                            }
                        })
                        .collect(),
                );
            }
        }
        let sidecar = dir.join("physical.safetensors");
        crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
            &sidecar,
            &tables
                .iter()
                .map(|(k, v): (&String, &Vec<_>)| (k.clone(), v.as_slice()))
                .collect(),
        )?;
        let protocol = BankProtocol::QwenPostThinkDirect;
        let steered = BTreeSet::from([BANK]);
        Ok(LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            bank_routing: Some(BankRoutingPlan {
                protocol,
                declared_base_passthrough_banks: protocol
                    .reachable_banks()
                    .difference(&steered)
                    .copied()
                    .collect(),
                steered_banks: steered,
            }),
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: false,
            },
            topology: Some(PlanTopologyWitness {
                compatibility: compute_snapshot_compatibility_key(
                    checkpoint,
                    Some(FAMILY),
                    ComputeDtype::Bfloat16,
                    None,
                )?,
                rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
                query_layout: QueryLayout::Plain,
                layer_attention_kinds: vec![LayerAttentionKind::FullGqa],
                tie_word_embeddings: false,
                passthrough_rotary_dim: 0,
            }),
            circuit: Some(circuit.clone()),
            capture_stages: circuit.capture_plan()?.stages,
            fitting: Some(crate::cartridge_compile::gpu_fit::FitProgram {
                required_packs: BTreeSet::from([NAMES[3].into()]),
                ..Default::default()
            }),
            sidecar_bindings: vec![
                crate::ir::bind_and_verify_activation_sidecar(&sidecar, None, None)?.0,
            ],
        })
    }
}
fn prepare(
    dir: &Path,
    source: &Observations,
    circuit: &Circuit,
    alloc: &RegisterAllocationPlan,
    archive: &StageEvidenceArchive,
    release: bool,
) -> Result<(
    std::path::PathBuf,
    crate::cartridge_compile::gpu_fit::PreparedFit,
)> {
    use crate::cartridge_compile::{
        category_v2::{CategoryCompileOptions, CategoryV2CompileInputSpec, PlanInput},
        gpu_fit::{prepare_fit_with_native, EvidenceRow, FitEvidence, FitSource},
    };
    use crate::wire::fitting::CompilationMode;
    let plan = source.plan(dir, circuit, &dir.join("stock"))?;
    ensure!(alloc.physical_sha256()? == archive.allocation_sha256);
    let mut evidence = FitEvidence {
        installed_substrate_sha256: Some(source.installed_substrate_sha256.clone()),
        stage_replay: Some(archive.clone()),
        ..Default::default()
    };
    for (i, key) in NAMES.iter().enumerate() {
        let mut labeled = Vec::new();
        let mut ids = Vec::new();
        for (n, r) in source.rows.iter().filter(|r| r.duty == i).enumerate() {
            let h = r.history();
            ids.push(Some(evidence.physical_histories.tapes.len()));
            evidence.physical_histories.tapes.push(h.clone());
            labeled.push(EvidenceRow::from_history(n, &h));
        }
        evidence.stages.insert((*key).to_owned(), labeled);
        evidence
            .physical_histories
            .rows
            .insert((*key).to_owned(), ids);
    }
    let slot_obligations = NAMES[..3]
        .iter()
        .map(|name| {
            use crate::cartridge_compile::{
                category_v2::{CategoryCircuitEvidence, CategorySlotObligationSpec},
                MountTarget,
            };
            CategorySlotObligationSpec {
                obligation_id: (*name).into(),
                layer_idx: 0,
                mount: Some(MountTarget::resolved(
                    portia_core::MountPolicy::DynamicBank(BANK),
                )),
                physical_capture: Some(CategoryCircuitEvidence {
                    on_cursor_pre_mlp: format!("{name}.on"),
                    pivot_residuals: format!("{name}.res"),
                    off_cursor_pre_mlp: format!("{name}.off"),
                    passed_twin_pre_mlp: Some(format!("{name}.twin")),
                    passed_twin_residuals: Some(format!("{name}.twin_res")),
                    captured_after_layers: Default::default(),
                    target_direction: None,
                    headwind: None,
                    margin_assist: None,
                    polarities: vec![],
                }),
                ..Default::default()
            }
        })
        .collect();
    let input = dir.join(if release {
        "release-capture.json"
    } else {
        "partial-capture.json"
    });
    fs::write(
        &input,
        serde_json::to_vec(&CategoryV2CompileInputSpec {
            plan: PlanInput::Inline(plan.clone()),
            options: CategoryCompileOptions {
                slot_obligations,
                fit_evidence: evidence.clone(),
                base_intermediate_size: Some(source.base_intermediate_size),
                widened_slots: Some(8),
                activations_safetensors: Some("physical.safetensors".into()),
                checkpoint_revision: Some(REVISION.into()),
                model_family: Some(FAMILY.into()),
                ..Default::default()
            },
        })?,
    )?;
    let fisher_group = BTreeSet::from([3]);
    let prepared = prepare_fit_with_native(
        &FitSource {
            input: &input,
            plan: &plan,
            evidence: &evidence,
            checkpoint_revision: REVISION,
            base_intermediate_size: source.base_intermediate_size,
            widened_slots: 8,
            placement: None,
            obligations: &[],
            scoped_gates: Default::default(),
        },
        if release {
            CompilationMode::ReleaseSealed
        } else {
            CompilationMode::WindTunnelRapid
        },
        dir,
        &NAMES[..3].iter().map(|s| (*s).to_owned()).collect(),
        (!release).then_some(&fisher_group),
    )?;
    Ok((input, prepared))
}
fn numerical(
    dir: &Path,
    prepared: &crate::cartridge_compile::gpu_fit::PreparedFit,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let request = dir.join("request.json");
    let response = dir.join("response.json");
    fs::write(&request, serde_json::to_vec(&prepared.request)?)?;
    let o = python()
        .args([
            "-m",
            "mech_interp.circuit_gpu_fitter",
            "--device",
            "cpu",
            "--request",
        ])
        .arg(&request)
        .arg("--response")
        .arg(&response)
        .output()?;
    ensure!(
        o.status.success(),
        "numerical worker: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    Ok((request, response))
}

pub(super) fn fit_fisher(
    dir: &Path,
    source: &Observations,
    circuit: &Circuit,
    alloc: &RegisterAllocationPlan,
    archive: &StageEvidenceArchive,
) -> Result<crate::wire::WireSlotEntryJson> {
    let (_, prepared) = prepare(dir, source, circuit, alloc, archive, false)?;
    let (request, response) = numerical(dir, &prepared)?;
    let coefficients = crate::cartridge_compile::gpu_fit::realize_fitted_coefficients(
        &prepared,
        Some((&request, &response)),
        Some(&dir.join("stock")),
        None,
    )?;
    let [row] = coefficients.manifest.banks[&portia_core::WireBankKey(BANK)][&LayerIndex::new(0)]
        .as_slice()
    else {
        anyhow::bail!("expected one measured Fisher pair")
    };
    Ok(row.clone())
}

pub(super) fn release(
    dir: &Path,
    source: &Observations,
    circuit: &Circuit,
    alloc: &RegisterAllocationPlan,
    archive: &StageEvidenceArchive,
    out: &Path,
) -> Result<crate::wire::WireCartridgeManifestJson> {
    let (input, prepared) = prepare(dir, source, circuit, alloc, archive, true)?;
    let installed = dir.join("stock");
    let native = crate::cartridge_compile::category_v2::realize_native_groups(
        &input,
        &prepared,
        &prepared.native_groups,
        &installed,
    )?;
    let (request, response) = numerical(dir, &prepared)?;
    crate::cartridge_compile::gpu_fit::publish_fit(
        prepared,
        Some((&request, &response)),
        Some(&installed),
        Some(&native),
        None,
        out,
    )
}
