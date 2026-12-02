//! Replay the native layer-zero recurrent hooks of two separately scoped clipboard registers.
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{
        prepare_fit, realize_fitted_coefficients, EvidenceFold, EvidenceRole, EvidenceRow,
        FitEvidence, FitKernel, FitProgram, FitReceiver, FitSource, PlannedKernel, TensorFile,
    },
    ir::{
        bind_and_verify_activation_sidecar,
        handles::ir_id::ClipboardSlotId,
        regalloc::{allocate_neural_registers, RegisterAllocationPlan},
        CaptureStageSpec, Circuit, CircuitDomainSpec, CircuitPlacementKind, IrDocument, Locus,
        LoweredCircuitPlan, Organ, PlanTopologyWitness, StaticPlacementMode,
        CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    },
    lowering::{
        project_stage_manifest, ArchivedStage, ArchivedStagePass, CaptureBankSpan, CaptureHistory,
        CaptureRegistry, InputHistories, PinCapturePort, ReceiverInput, RuleCaptureData,
        StageEvidenceArchive, StageReplay,
    },
    model_identity::compute_snapshot_compatibility_key,
    numerics::StateMatrix,
    wire::{
        deployment::InstalledSubstrate, fitting::CompilationMode, PinIntentSlot, PinIntentSpec,
        PinReadout, PulseDriver, RailInitPolicy, WireCartridgeManifestJson,
    },
    QwenCheckpointConfig,
};
use portia_core::{CartridgeBank, ComputeDtype};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

#[path = "fit_fixtures/margin.rs"]
mod margin;

#[path = "fit_fixtures/mixed.rs"]
mod mixed;

fn py() -> Command {
    let mut p = Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    p.env(
        "PYTHONPATH",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts"),
    )
    .env("CUDA_VISIBLE_DEVICES", "")
    .env("OMP_NUM_THREADS", "1")
    .env("MKL_NUM_THREADS", "1");
    p
}
fn success(out: Output) -> Result<()> {
    ensure!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn python_and_rust_bind_the_same_installed_recurrent_host() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let cfg = json!({"intermediate_size":32, "portia_recurrent_host":{"pin_executable_sha256":"a".repeat(64),
        "native_source": {"kind":"published", "source_substrate_sha256":"1".repeat(64),
            "source_manifest_sha256":"2".repeat(64), "compilation_sha256":"3".repeat(64),
            "slot_stages_sha256":"4".repeat(64)}, "slots":[{
        "slot": ClipboardSlotId::new_local(),"layer":1,"key_head":1,"value_head":1,"address":0,
        "phase_roles":{CartridgeBank::ThinkingStance.wire_key():"write_read"}
    }]}});
    fs::write(root.join("config.json"), serde_json::to_vec(&cfg)?)?;
    fs::write(root.join("tokenizer.json"), b"{}")?;
    let entry = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![1], &[1])?;
    fs::write(
        root.join("model.safetensors"),
        safetensors::tensor::serialize([("weight", entry)], None)?,
    )?;
    let installed = InstalledSubstrate::read(root)?;
    let out=py().args(["-c","from worker_common.checkpoint import compute_installed_substrate_sha256 as h; import sys; print(h(sys.argv[1]))"]).arg(root).output()?;
    ensure!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout)?.trim(), installed.sha256);
    Ok(())
}

#[derive(Debug, Deserialize)]
struct Event {
    world: String,
    fit: bool,
    positive: bool,
    event: String,
    tokens: Vec<u32>,
}
impl Event {
    fn history(&self) -> CaptureHistory {
        CaptureHistory {
            intervention: None,
            world_id: self.world.clone(),
            pack: "obligations".into(),
            fold: if self.fit {
                EvidenceFold::Fit
            } else {
                EvidenceFold::Guard
            },
            role: if self.positive {
                EvidenceRole::Positive
            } else {
                EvidenceRole::Negative
            },
            spans: vec![CaptureBankSpan {
                requested_bank: CartridgeBank::Base,
                bank: CartridgeBank::Base,
                token_ids: self.tokens.clone(),
            }],
        }
    }
}
struct Capture {
    layer: portia_core::LayerIndex,
    events: [Vec<Event>; 2],
    slots: [ClipboardSlotId; 2],
    trigger: Locus,
}
impl Capture {
    fn record(
        &self,
        root: &Path,
        arm: &str,
        allocation: &RegisterAllocationPlan,
        stage: &CaptureStageSpec,
        tapes: &mut Vec<CaptureHistory>,
        sha: Option<String>,
    ) -> Result<ArchivedStagePass> {
        let (_, data) = bind_and_verify_activation_sidecar(
            &root.join(format!("{arm}.safetensors")),
            None,
            None,
        )?;
        let table = |s: usize, name: &str, idx: &[usize]| -> Result<StateMatrix> {
            let rows = &data[&format!("{s}.{name}")];
            Ok(StateMatrix::from_rows(
                "measured Qwen hook",
                &idx.iter().map(|&i| rows[i].clone()).collect::<Vec<_>>(),
            )?)
        };
        let select = |s: usize, f: &dyn Fn(&Event) -> bool| {
            self.events[s]
                .iter()
                .enumerate()
                .filter(|(_, e)| f(e))
                .map(|(i, _)| i)
                .collect::<Vec<_>>()
        };
        let pos = select(0, &|e| e.positive);
        let neg = select(0, &|e| !e.positive);
        let layer = self.layer;
        let mut registry = CaptureRegistry::new();
        registry.bind_locus_slice(
            self.trigger,
            layer,
            RuleCaptureData::standard_positive(
                table(0, "gate", &pos)?,
                table(0, "residual", &pos)?,
                table(0, "gate", &neg)?,
                Default::default(),
            ),
        );
        registry.bind_off_residuals(self.trigger.into(), layer, table(0, "residual", &neg)?);
        let mut inputs = vec![];
        for input in stage.receiver_inputs(allocation) {
            let (s, indices) = match input {
                ReceiverInput::Pin(pin) => {
                    let slot_id = match pin.port {
                        PinCapturePort::SpanClose => self.slots[0],
                        PinCapturePort::Latch(id)
                        | PinCapturePort::Discharge(id)
                        | PinCapturePort::Read(id)
                        | PinCapturePort::Readout(id) => id,
                    };
                    let s = self
                        .slots
                        .iter()
                        .position(|id| *id == slot_id)
                        .context("unknown slot")?;
                    let indices = select(s, &|e| match pin.port {
                        PinCapturePort::SpanClose => {
                            matches!(e.event.as_str(), "close" | "idle_close")
                        }
                        PinCapturePort::Latch(_) => e.event == "latch",
                        PinCapturePort::Discharge(_) => {
                            matches!(e.event.as_str(), "discharge" | "idle")
                        }
                        PinCapturePort::Read(_) => e.event == "read",
                        PinCapturePort::Readout(_) => true,
                    });
                    let hook = if matches!(pin.port, PinCapturePort::Readout(_)) {
                        "residual"
                    } else {
                        "recurrent"
                    };
                    registry.bind_pin_receiver(pin, table(s, hook, &indices)?);
                    (s, indices)
                }
                ReceiverInput::On(..) | ReceiverInput::Residual(..) => (0, pos.clone()),
                ReceiverInput::Off(..) | ReceiverInput::OffResidual(..) => (0, neg.clone()),
                _ => anyhow::bail!("unexpected clipboard input"),
            };
            inputs.push(InputHistories {
                input,
                rows: indices
                    .iter()
                    .map(|&i| self.events[s][i].history())
                    .collect(),
            });
        }
        Ok(ArchivedStagePass::record(
            stage,
            allocation,
            &registry,
            &StageReplay {
                executable_sha256: sha,
                histories: inputs,
            },
            tapes,
            root,
        )?)
    }
}
/// The same measured fixture can also submit only registered cursor arms. Numerical
/// controls, their labels and the residual readout must then come from the mounted archive.
fn verify_registered_projection(
    root:&Path, plan:&LoweredCircuitPlan<CircuitDomainSpec>, evidence:&FitEvidence,
    capture:&Capture, installed:&Path,
)->Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::{SemanticControlHistories, SemanticTwin};
    let mut plan=plan.clone();let mut evidence=evidence.clone();
    let archived=evidence.stage_replay.as_ref().unwrap();
    evidence.physical_histories.tapes=archived.histories.clone();
    let programs=&mut plan.fitting.as_mut().unwrap().kernels;
    for (i,op) in programs.iter_mut().enumerate(){
        let mut registration=SemanticControlHistories {reader_frame: Some(op.inputs["frame"].clone()), ..Default::default()};
        let mut origins=Vec::new();
        for (pair,events) in capture.events[i].chunks_exact(2).enumerate(){
            let mut ids=[0;2];
            for (index,event) in events.iter().enumerate(){
                let id=evidence.physical_histories.tapes.iter().position(|h|*h==event.history())
                    .context("genuine fixture event lacks its mounted input")?;
                ids[index]=id;origins.push(Some(id));
            }
            registration.pairs.push(SemanticTwin{source:format!("fixture-{i}-{pair}"), cursors:ids});
        }
        evidence.physical_histories.rows.insert(op.key.clone(),origins);
        evidence.physical_histories.semantic_twins.insert(op.key.clone(),registration);
        for port in ["activations","targets","readout"]{op.inputs.insert(port.into(),format!("mounted.{i}.{port}"));}
    }
    let (_,mut matrices)=bind_and_verify_activation_sidecar(&root.join("base.safetensors"),None,None)?;
    matrices.insert("semantic_history_sha256".into(),vec![evidence.semantic_binding()?.unwrap()]);
    let registered=root.join("registered.safetensors");
    portia_compiler::write_f64_row_matrices_sidecar(&registered,
        &matrices.iter().map(|(k,v)|(k.clone(),v.as_slice())).collect())?;
    let (mut binding,_)=bind_and_verify_activation_sidecar(&registered,None,None)?;
    binding.sidecar_rel_path="registered.safetensors".into();plan.sidecar_bindings=vec![binding];
    evidence.stage_replay.as_mut().unwrap().plan_sha256=digest(&serde_json::to_vec(&plan)?);
    let input=root.join("registered.json");
    fs::write(&input,serde_json::to_vec(&json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence}))?)?;
    let source=FitSource{input:&input,plan:&plan,evidence:&evidence,checkpoint_revision:"semantic",base_intermediate_size:32,
        widened_slots:8,placement:None,obligations:&[],scoped_gates:Default::default()};
    let prepared=prepare_fit(&source,CompilationMode::WindTunnelRapid,root)?;
    let req=root.join("registered-request.json");let rsp=root.join("registered-response.json");
    fs::write(&req,serde_json::to_vec(&prepared.request)?)?;
    success(py().args(["-m","mech_interp.circuit_gpu_fitter","--request"]).arg(&req).arg("--response").arg(&rsp)
        .args(["--device","cpu"]).output()?)?;
    let result=realize_fitted_coefficients(&prepared,Some((&req,&rsp)),Some(installed),None)?;
    ensure!(result.manifest.pin_intents.len()==1,"registered semantic events produced no installed clipboard");
    let mut swapped_plan = plan.clone();
    let slots = &mut swapped_plan.fitting.as_mut().unwrap().kernels;
    let foreign = slots[1].inputs["frame"].clone();
    slots[0].inputs.insert("frame".into(), foreign);
    let mut relabeled = evidence.clone();
    relabeled.stage_replay.as_mut().unwrap().plan_sha256 = digest(&serde_json::to_vec(&swapped_plan)?);
    let swapped = FitSource { plan: &swapped_plan, evidence: &relabeled, scoped_gates: Default::default(), ..source };
    ensure!(prepare_fit(&swapped, CompilationMode::WindTunnelRapid, root)
        .err().is_some_and(|e| format!("{e:#}").contains("reader frame differs from its registered operand")),
        "swapping the two slot-local reader frames survived a newly hashed plan");
    let mut forged=evidence.clone();
    forged.physical_histories.semantic_twins.get_mut("control0").unwrap().pairs[0].cursors.swap(0,1);
    let different=FitSource{evidence:&forged,..source};
    ensure!(prepare_fit(&different,CompilationMode::WindTunnelRapid,root).err()
        .is_some_and(|err|format!("{err:#}").contains("differ from the measured activation sidecar")),
        "registered cursor substitution was accepted");
    Ok(())
}

#[test]
fn stock_semantic_clipboard_keeps_both_slots_and_rejects_changed_events() -> Result<()> {
    publish_clipboard(false)
}
#[test]
fn measured_native_source_drives_only_its_authorized_bank() -> Result<()> {
    publish_clipboard(true)
}

fn publish_clipboard(transported: bool) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(if transported {
        "../../foundation/safetensors-surgeon/tests/shutter.py"
    } else {
        "tests/fit_fixtures/semantic.py"
    });
    let rail = if transported {
        Some(mixed::prepare(root, &fixture)?)
    } else {
        success(py().arg(&fixture).arg(root).output()?)?;
        None
    };
    let installed = root.join(if transported {
        "producer"
    } else {
        "snapshots/semantic"
    });
    let layer = portia_core::LayerIndex::new(usize::from(transported));
    let base_width = InstalledSubstrate::read(&installed)?.base_intermediate_size;
    let identity = compute_snapshot_compatibility_key(
        &installed,
        Some(if transported {
            "custom/qwen3.5"
        } else {
            "Qwen/Qwen3.5-0.8B-Base"
        }),
        ComputeDtype::Bfloat16,
        None,
    )?;
    let topo = PlanTopologyWitness::from_checkpoint_config(
        identity.clone(),
        &QwenCheckpointConfig::from_checkpoint_dir(&installed)?,
    );
    let slots = [ClipboardSlotId::new_local(), ClipboardSlotId::new_local()];
    let trigger = Locus::new();
    let event = || PulseDriver::SemanticTwinDiode {
        locus: Locus::new().id(),
    };
    let pin = PinIntentSpec {
        layer,
        rail_init: if transported {
            RailInitPolicy::Token0SwiGlu
        } else {
            RailInitPolicy::DirectNative
        },
        span_close: event(),
        slots: slots
            .iter()
            .map(|&id| PinIntentSlot {
                id,
                phase_roles: if transported && id == slots[0] {
                    [(
                        mixed::active(),
                        portia_compiler::wire::deployment::recurrent::ShutterRole::WriteRead,
                    )]
                    .into()
                } else {
                    Default::default()
                },
                latch: event(),
                discharge: event(),
                read: event(),
                readout: PinReadout::CapturedLocus {
                    locus: Locus::new().id(),
                },
            })
            .collect(),
    };
    let mut circuit = trigger
        .drives(Organ::PinIntent { clipboard: pin })
        .named("clipboard");
    let Circuit::Wire(wire) = &mut circuit else {
        anyhow::bail!("expected named single leaf")
    };
    // The native write has a measured behavioral effect on post-attention rows.
    // This bounded fixture registers a finite tolerance in RMS-normalized coordinates.
    wire.receiver_input_bound = 0.25f64.try_into().map_err(anyhow::Error::msg)?;
    let mut symbols = IrDocument::new();
    symbols.serialize_circuit_json(&circuit)?;
    let kernels = slots
        .iter()
        .enumerate()
        .map(|(s, &local)| {
            let kernel = FitKernel::SemanticDarkControl {
                ridge: if transported { 1e-12 } else { 1e-6 },
                margin: 5.,
            };
            Ok(PlannedKernel {
                key: format!("control{s}"),
                layer,
                depends_on: vec![],
                receivers: vec![FitReceiver::Clipboard {
                    leaf: "clipboard".into(),
                    slot: symbols
                        .published_id(local)
                        .context("unbound semantic slot")?,
                }],
                inputs: kernel
                    .inputs()
                    .iter()
                    .map(|&role| {
                        (
                            role.to_owned(),
                            format!(
                                "{s}.{}",
                                if role == "activations" {
                                    "recurrent"
                                } else {
                                    role
                                }
                            ),
                        )
                    })
                    .collect(),
                kernel,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut binding =
        bind_and_verify_activation_sidecar(&root.join("base.safetensors"), None, None)?.0;
    binding.sidecar_rel_path = "base.safetensors".into();
    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 8 },
        },
        bank_routing: None,
        topology: Some(topo),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        circuit: Some(circuit.clone()),
        capture_stages: vec![],
        sidecar_bindings: vec![binding],
        fitting: Some(FitProgram {
            kernels,
            required_packs: ["obligations".into()].into(),
            ..Default::default()
        }),
    };
    let mut events: BTreeMap<String, Vec<Event>> =
        serde_json::from_slice(&fs::read(root.join("events.json"))?)?;
    let capture = Capture {
        layer,
        events: [events.remove("0").unwrap(), events.remove("1").unwrap()],
        slots,
        trigger,
    };
    let alloc = allocate_neural_registers(&circuit, 8)?;
    let stage = circuit.capture_plan()?.stages.remove(0);
    let mut histories = vec![];
    let base = capture.record(root, "base", &alloc, &stage, &mut histories, None)?;
    let mut evidence = FitEvidence {
        receiver_rails: rail.into_iter().map(|w| ("clipboard".into(), w)).collect(),
        installed_substrate_sha256: Some(InstalledSubstrate::read(&installed)?.sha256),
        operands: Some(TensorFile {
            path: PathBuf::from("operands.safetensors"),
            sha256: digest(&fs::read(root.join("operands.safetensors"))?),
        }),
        stages: capture
            .events
            .iter()
            .enumerate()
            .map(|(s, ev)| {
                (
                    format!("control{s}"),
                    ev.iter()
                        .enumerate()
                        .map(|(row, event)| {
                            let h = event.history();
                            EvidenceRow {
                                row,
                                role: h.role,
                                fold: h.fold,
                                world_id: h.world_id,
                                pack: h.pack,
                            }
                        })
                        .collect(),
                )
            })
            .collect(),
        stage_replay: Some(StageEvidenceArchive {
            selection: Default::default(),
            fit_batches: Vec::new(),
            frozen_executable_sha256: None,
            retained_groups: None,
            plan_sha256: digest(&serde_json::to_vec(&plan)?),
            checkpoint_config_sha256: identity.checkpoint_config_sha256().to_string(),
            allocation_sha256: alloc.physical_sha256()?,
            histories,
            stages: vec![ArchivedStage {
                receiver_groups: stage.receiver_groups.clone(),
                predecessor: base,
                deployed: None,
            }],
        }),
        ..Default::default()
    };
    verify_registered_projection(root,&plan,&evidence,&capture,&installed)?;
    let input = root.join("capture.json");
    let write = |path: &Path, evidence: &FitEvidence| -> Result<()> {
        fs::write(
            path,
            serde_json::to_vec(
                &json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,"checkpoint_revision":"semantic","base_intermediate_size":base_width,"activations_safetensors":"base.safetensors"}),
            )?,
        )?;
        Ok(())
    };
    write(&input, &evidence)?;
    let source = FitSource {
        input: &input,
        plan: &plan,
        evidence: &evidence,
        checkpoint_revision: "semantic",
        base_intermediate_size: base_width,
        widened_slots: 8,
        placement: None,
        obligations: &[],
        scoped_gates: Default::default(),
    };
    let prepared = prepare_fit(&source, CompilationMode::WindTunnelRapid, root)?;
    let request = root.join("request.json");
    let response = root.join("response.json");
    fs::write(&request, serde_json::to_vec(&prepared.request)?)?;
    success(
        py().args(["-m", "mech_interp.circuit_gpu_fitter", "--request"])
            .arg(&request)
            .arg("--response")
            .arg(&response)
            .args(["--device", "cpu"])
            .output()?,
    )?;
    let candidate = realize_fitted_coefficients(
        &prepared,
        Some((&request, &response)),
        Some(&installed),
        None,
    )?;
    // An erroneous worker can recompute a valid content digest. A zero write
    // reader still has to fail native signed-magnitude verification.
    let mut forged: serde_json::Value = serde_json::from_slice(&fs::read(&response)?)?;
    let coef_path = forged["coefficients"]["path"]
        .as_str()
        .context("missing coefficient file")?;
    let src = fs::read(root.join(coef_path))?;
    let archive = safetensors::SafeTensors::deserialize(&src)?;
    let mut views = archive.tensors();
    let (_, target) = views
        .iter_mut()
        .find(|(name, _)| name == "stage.control0.controls")
        .context("missing slot controls")?;
    let mut changed = target.data().to_vec();
    let row_bytes = target.shape()[1] * 4;
    ensure!(
        target.dtype() == safetensors::Dtype::F32,
        "unexpected control dtype"
    );
    changed[..row_bytes].fill(0);
    *target =
        safetensors::tensor::TensorView::new(target.dtype(), target.shape().to_vec(), &changed)?;
    let corrupted = safetensors::tensor::serialize(views, None)?;
    fs::write(root.join("forged-controls.safetensors"), &corrupted)?;
    forged["coefficients"] =
        json!({"path":"forged-controls.safetensors","sha256":digest(&corrupted)});
    let forged_file = root.join("forged-response.json");
    fs::write(&forged_file, serde_json::to_vec(&forged)?)?;
    let failed = realize_fitted_coefficients(
        &prepared,
        Some((&request, &forged_file)),
        Some(&installed),
        None,
    )
    .err()
    .context("native verifier accepted unsigned writes")?;
    ensure!(
        format!("{failed:#}").contains("insufficient signed physical controls"),
        "{failed:#}"
    );
    let projection = project_stage_manifest(&candidate.manifest, &alloc, &stage.receiver_groups)?
        .context("missing physical mount")?;
    let live = portia_compiler::cartridge_compile::gpu_fit::materialize_pin_precursor(
        &projection,
        &[(&prepared, &candidate)],
        &installed,
        root,
    )?;
    let projected_path = root.join("private-projection.json");
    fs::write(&projected_path, serde_json::to_vec(&projection)?)?;
    let fingerprint = || {
        Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["fingerprint", "--stage-forward-checkpoint"])
            .arg(&installed)
            .arg("--stage-forward-manifest")
            .arg(&projected_path)
            .arg("--stage-forward-native-checkpoint")
            .arg(&live)
            .output()
    };
    success(fingerprint()?)?;
    let original = fs::read(&input)?;
    let mut modified = original.clone();
    modified.push(b' ');
    fs::write(&input, modified)?;
    let rejected = fingerprint()?;
    ensure!(
        !rejected.status.success()
            && String::from_utf8_lossy(&rejected.stderr)
                .contains("private stage source capture changed"),
        "{}",
        String::from_utf8_lossy(&rejected.stderr)
    );
    fs::write(&input, original)?;
    if transported {
        success(
            py().arg(&fixture)
                .arg("capture")
                .arg(root)
                .arg(&live)
                .arg("deployed")
                .output()?,
        )?;
    } else {
        success(py().arg(&fixture).arg(root).arg(&live).output()?)?;
        // Compare each same-slot and crossed-slot read on the same held-out histories.
        // The paired stock forwards also exercise both per-slot and global clearing.
        let gains = |arm: &str| -> Result<BTreeMap<String, [f64; 3]>> {
            Ok(serde_json::from_slice(&fs::read(
                root.join(format!("{arm}-gains.json")),
            )?)?)
        };
        let stock = gains("base")?;
        let active = gains("deployed")?;
        for written in 0..2 {
            for read in 0..2 {
                let k = format!("{written}.{read}");
                let effect = std::array::from_fn::<_, 3, _>(|i| active[&k][i] - stock[&k][i]);
                if written == read {
                    ensure!(effect[0] > 0.25, "retained stock slot {k} has {effect:?}");
                } else {
                    ensure!(
                        effect[0].abs() < 0.02,
                        "inactive sibling {k} has {effect:?}"
                    );
                }
                ensure!(
                    effect[1].abs() < 0.02 && effect[2].abs() < 0.02,
                    "cleared stock slot {k} has {effect:?}"
                );
            }
        }
    }
    let archive = evidence.stage_replay.as_mut().unwrap();
    archive.stages[0].deployed = Some(capture.record(
        root,
        "deployed",
        &alloc,
        &stage,
        &mut archive.histories,
        Some(projection.physical_executable_sha256()?),
    )?);
    // Keep the original source intact for the private-stage readback operator.
    let final_input = root.join("observed.json");
    write(&final_input, &evidence)?;
    let compile = |path: &Path, out: &Path| -> Result<Output> {
        Ok(Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["compile", "--input-json"])
            .arg(path)
            .arg("--out-json")
            .arg(out)
            .args([
                "--compilation-mode",
                "wind-tunnel-rapid",
                "--fit-device",
                "cpu",
                "--installed-checkpoint",
            ])
            .arg(&installed)
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()?)
    };
    let out = root.join("published.json");
    success(compile(&final_input, &out)?)?;
    let published = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
    let [pin] = published.pin_intents.as_slice() else {
        anyhow::bail!("wrong installed register count")
    };
    let RailInitPolicy::FittedSemantic(fitted) = &pin.rail_init else {
        anyhow::bail!("lost semantic receiver proof")
    };
    assert_eq!(fitted.slots.len(), 2);
    assert_ne!(
        fitted.slots[&pin.slots[0].id].controls,
        fitted.slots[&pin.slots[1].id].controls
    );
    let checked = published
        .compilation
        .as_ref()
        .context("missing compilation proof")?;
    for name in ["control0", "control1"] {
        let m = &checked.measurements[name];
        for fold in ["fit", "guard"] {
            assert_eq!(m[&format!("{fold}_paired_twins")], 3.);
            assert!(m[&format!("{fold}_write_min")] >= 1. && m[&format!("{fold}_read_min")] >= 1.);
            assert!(m[&format!("{fold}_latch_max_error")] <= 0.05);
        }
    }
    if transported {
        return mixed::overlay(root, &final_input, &out, &installed, &published, &fixture);
    }
    // A downstream capture cannot adopt another original source or checkpoint.
    let source_bytes = fs::read(&final_input)?;
    let mut overlay: serde_json::Value = serde_json::from_slice(&source_bytes)?;
    let expected_source = digest(&source_bytes);
    let substrate = InstalledSubstrate::read(&installed)?;
    let registration = root.join("overlay-origin.json");
    let rejected_origin = root.join("never-published.json");
    overlay["fit_evidence"]["native_source"] = json!({
        "capture":{"path":"observed.json","sha256":digest(b"other source")},
        "checkpoint":installed, "source_substrate_sha256":substrate.sha256
    });
    overlay["fit_evidence"]["recurrent_shutter_request"] =
        json!({"path":"unused.json","sha256":digest(b"registered request")});
    fs::write(&registration, serde_json::to_vec(&overlay)?)?;
    let changed_capture = compile(&registration, &rejected_origin)?;
    ensure!(
        !changed_capture.status.success()
            && String::from_utf8_lossy(&changed_capture.stderr)
                .contains("native source input digest changed"),
        "{}",
        String::from_utf8_lossy(&changed_capture.stderr)
    );
    overlay["fit_evidence"]["native_source"]["capture"]["sha256"] = json!(expected_source);
    overlay["fit_evidence"]["native_source"]["source_substrate_sha256"] =
        json!(digest(b"other checkpoint"));
    fs::write(&registration, serde_json::to_vec(&overlay)?)?;
    let changed_checkpoint = compile(&registration, &rejected_origin)?;
    ensure!(
        !changed_checkpoint.status.success()
            && String::from_utf8_lossy(&changed_checkpoint.stderr)
                .contains("registered unmarked stock checkpoint"),
        "{}",
        String::from_utf8_lossy(&changed_checkpoint.stderr)
    );
    ensure!(
        !rejected_origin.exists(),
        "an unverified native source reached publication"
    );
    evidence.stages.get_mut("control0").unwrap()[0].role = EvidenceRole::Negative;
    let bad = root.join("wrong-role.json");
    write(&bad, &evidence)?;
    let rejected = root.join("rejected.json");
    let result = compile(&bad, &rejected)?;
    ensure!(
        !result.status.success() && !rejected.exists(),
        "accepted a reclassified latch cursor"
    );
    Ok(())
}
