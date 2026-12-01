//! The original measured stock program and its independently captured routed overlay.
use super::*;
use portia_compiler::{
    export_safetensors::{
        export_cartridge_to_safetensors_dir_with_receipt, materialize_phase_carrier_preview,
        phase_carrier_entry, prepare_rail_capture, ExportSafetensorsOptions,
    },
    model_identity::WorkerLaunchOptions,
    wire::{
        DarkReadoutClaim, OmegaDarkFrame, RailCapturePlan, RailConsumerWitness, RailGuard,
        WireSlotEntryJson,
    },
};
use portia_core::{LayerIndex, Mode};

pub(super) fn active() -> CartridgeBank {
    CartridgeBank::ModePayload(Mode::Read)
}
fn write(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    fs::write(path, serde_json::to_vec(value)?)?;
    Ok(())
}
fn export(input: &Path, file: &Path, out: &Path) -> Result<()> {
    export_cartridge_to_safetensors_dir_with_receipt(
        input,
        file,
        out,
        &[],
        false,
        &ExportSafetensorsOptions {
            launch_options: WorkerLaunchOptions {
                model_family: Some("custom/qwen3.5".into()),
                ..Default::default()
            },
            static_only: true,
            ..Default::default()
        },
    )?;
    Ok(())
}
pub(super) fn capture_rail(
    root: &Path,
    source: &Path,
    preview: &Path,
    frame: OmegaDarkFrame,
    prefixes: Vec<Vec<u32>>,
    name: &str,
    guard: RailGuard,
) -> Result<RailConsumerWitness> {
    let baseline = InstalledSubstrate::read(source)?;
    let plan = RailCapturePlan {
        guard,
        baseline_checkpoint: source.to_owned(),
        producer_checkpoint: preview.to_owned(),
        layer: 1,
        consumer_prefixes: prefixes,
        frame,
        producer_slot_lo: baseline.base_intermediate_size,
        probe_count: 32,
        amplitude: 1e-5,
    };
    let request = prepare_rail_capture(&plan, root)?;
    let file = root.join(format!("{name}-plan.json"));
    let response = root.join(format!("{name}-observed.json"));
    write(&file, &request)?;
    success(
        py().args(["-m", "mech_interp.circuit_gpu_fitter", "--request"])
            .arg(&file)
            .arg("--response")
            .arg(&response)
            .arg("--rail-baseline")
            .arg(source)
            .arg("--checkpoint")
            .arg(preview)
            .args(["--device", "cpu"])
            .output()?,
    )?;
    Ok(serde_json::from_slice(&fs::read(response)?)?)
}

pub(super) fn preview(
    root: &Path,
    source: &Path,
    frame: &OmegaDarkFrame,
    name: &str,
) -> Result<(PathBuf, WireSlotEntryJson)> {
    let base = InstalledSubstrate::read(source)?.base_intermediate_size;
    let row = phase_carrier_entry(source, base..base + 64, frame, 32, 1e-5)?;
    let checkpoint = root.join(name);
    materialize_phase_carrier_preview(source, &checkpoint, base..base + 64, frame, 32, 1e-5, 64)?;
    Ok((checkpoint, row))
}
pub(super) fn prepare(root: &Path, fixture: &Path) -> Result<RailConsumerWitness> {
    success(py().arg(fixture).arg("prepare").arg(root).output()?)?;
    let stock = root.join("base");
    let frame: OmegaDarkFrame = serde_json::from_slice(&fs::read(root.join("frame.json"))?)?;
    let (source, _) = preview(root, &stock, &frame, "producer")?;
    let rail = capture_rail(
        root,
        &stock,
        &source,
        frame,
        vec![vec![], vec![21], vec![22]],
        "native-rail",
        RailGuard::WholeModel,
    )?;
    success(
        py().arg(fixture)
            .arg("capture")
            .arg(root)
            .arg(&source)
            .arg("base")
            .output()?,
    )?;
    Ok(rail)
}
#[derive(Deserialize)]
struct OverlayEvent {
    world: String,
    fit: bool,
    positive: bool,
    spans: Vec<CaptureBankSpan>,
}
impl OverlayEvent {
    fn history(&self, deployed: bool) -> CaptureHistory {
        let mut spans = self.spans.clone();
        if !deployed {
            for span in &mut spans {
                span.bank = CartridgeBank::Base;
            }
        }
        CaptureHistory {
            intervention: None,
            world_id: self.world.clone(),
            pack: "carrier".into(),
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
            spans,
        }
    }
}
fn file(path: &Path) -> Result<TensorFile> {
    Ok(TensorFile {
        path: path.canonicalize()?,
        sha256: digest(&fs::read(path)?),
    })
}
struct RoutedRig<'a> {
    root: &'a Path,
    events: Vec<OverlayEvent>,
    allocation: RegisterAllocationPlan,
    stage: CaptureStageSpec,
    trigger: Locus,
}
impl RoutedRig<'_> {
    fn archive(
        &self,
        arm: &str,
        histories: &mut Vec<CaptureHistory>,
        sha: Option<String>,
    ) -> Result<ArchivedStagePass> {
        let path = self.root.join(format!("overlay_{arm}.safetensors"));
        let (_, tables) = bind_and_verify_activation_sidecar(&path, None, None)?;
        let selection = |positive: bool, name: &str| -> Result<StateMatrix> {
            let table = &tables[name];
            Ok(StateMatrix::from_rows(
                "physical phase receiver",
                &self
                    .events
                    .iter()
                    .zip(table)
                    .filter(|(e, _)| e.positive == positive)
                    .map(|(_, r)| r.clone())
                    .collect::<Vec<_>>(),
            )?)
        };
        let mut registry = CaptureRegistry::new();
        let layer = LayerIndex::new(0);
        registry.bind_locus_slice(
            self.trigger,
            layer,
            RuleCaptureData::standard_positive(
                selection(true, "gate")?,
                selection(true, "residual")?,
                selection(false, "gate")?,
                Default::default(),
            ),
        );
        registry.bind_off_residuals(self.trigger.into(), layer, selection(false, "residual")?);
        let mut inputs = Vec::new();
        for input in self.stage.receiver_inputs(&self.allocation) {
            let on = match input {
                ReceiverInput::On(..) | ReceiverInput::Residual(..) => true,
                ReceiverInput::Off(..) | ReceiverInput::OffResidual(..) => false,
                _ => anyhow::bail!("unexpected phase carrier receiver"),
            };
            inputs.push(InputHistories {
                input,
                rows: self
                    .events
                    .iter()
                    .filter(|e| e.positive == on)
                    .map(|e| e.history(sha.is_some()))
                    .collect(),
            });
        }
        Ok(ArchivedStagePass::record(
            &self.stage,
            &self.allocation,
            &registry,
            &StageReplay {
                executable_sha256: sha,
                histories: inputs,
            },
            histories,
            self.root,
        )?)
    }
}
fn shutter_registration(
    root: &Path,
    id: ClipboardSlotId,
    checkpoint: &InstalledSubstrate,
    cart: &WireCartridgeManifestJson,
    routing: &portia_compiler::wire::deployment::BankRoutingPlan,
    row: &WireSlotEntryJson,
) -> Result<TensorFile> {
    use portia_compiler::wire::deployment::{
        recurrent::{ShutterDriver, ShutterRole},
        shutter_driver_sha256,
    };
    let phase = active();
    let layer = LayerIndex::new(0);
    let control = ShutterDriver {
        role: ShutterRole::WriteRead,
        layer,
        slot_lo: row.slot_lo,
        slot_hi: row.slot_hi,
        coefficients_sha256: shutter_driver_sha256(phase, layer, row)?,
    };
    let user = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User);
    let tool = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::ToolObs);
    let prime = |token| {
        [
            (CartridgeBank::Base, 15),
            (user, 16),
            (CartridgeBank::Base, 17),
            (CartridgeBank::ThinkingStance, 19),
            (phase, token),
            (CartridgeBank::Base, 20),
            (tool, 8),
            (user, 16),
            (CartridgeBank::Base, 17),
            (CartridgeBank::ThinkingStance, 19),
        ]
        .map(|(bank, token)| json!({"bank":bank,"tokens":[token]}))
    };
    let cases = routing
        .protocol
        .reachable_banks()
        .into_iter()
        .map(|bank| {
            json!({
                "slot": id, "bank": bank, "driver": (bank == phase).then_some(&control),
                "positive_token": 10, "negative_token": 11,
                "prime_open": prime(7), "prime_clear": prime(1),
                "latch": [7], "clear": [1], "read": [4],
            })
        })
        .collect::<Vec<_>>();
    let request = root.join("shutter-registration.json");
    write(
        &request,
        &json!({"schema_version":"portia-recurrent-shutter-v1","installed_substrate_sha256":checkpoint.sha256,"bank_payloads_sha256":cart.physical_executable_sha256()?,"cases":cases}),
    )?;
    file(&request)
}
pub(super) fn overlay(
    root: &Path,
    source_capture: &Path,
    native_manifest: &Path,
    original: &Path,
    source: &WireCartridgeManifestJson,
    fixture: &Path,
) -> Result<()> {
    use portia_compiler::{
        cartridge_compile::gpu_fit::{
            NativeFitSource, NativeNumericalFiles, PhaseCarrierMeasurement,
        },
        ir::HostSpan,
        wire::deployment::{recurrent::ShutterRole, BankProtocol, BankRoutingPlan},
    };
    use portia_core::WireBankKey;
    use std::collections::BTreeSet;
    let installed = root.join("installed-native");
    export(original, native_manifest, &installed)?;
    let stock = InstalledSubstrate::read(&installed)?;
    let host = stock
        .recurrent_host
        .as_ref()
        .context("native source omitted register marker")?;
    let [slot] = host.slots.as_slice() else {
        anyhow::bail!("expected one switched register and one protected permanent sibling")
    };
    let installed_slot = slot.slot;
    let phase = active();
    let mut axis = vec![0.; 32];
    axis[..2].fill(0.5_f32.sqrt());
    let frame = OmegaDarkFrame {
        claim: DarkReadoutClaim::CheckedLowLeakage,
        rail: axis,
        wires: vec![],
    };
    let (active_preview, driver) = preview(root, &installed, &frame, "phase-preview")?;
    let mut m = WireCartridgeManifestJson {
        model_id: Some("custom/qwen3.5".into()),
        base_intermediate_size: stock.base_intermediate_size,
        widened_slots: 64,
        ..Default::default()
    };
    m.banks.insert(
        WireBankKey(phase),
        BTreeMap::from([(LayerIndex::new(0), vec![driver.clone()])]),
    );
    let driver_file = root.join("physical-driver.json");
    write(&driver_file, &m)?;
    success(
        py().arg(fixture)
            .arg("capture-overlay")
            .arg(root)
            .arg(&installed)
            .arg(&driver_file)
            .output()?,
    )?;
    let events: Vec<OverlayEvent> =
        serde_json::from_slice(&fs::read(root.join("overlay_events.json"))?)?;
    let prefixes = events
        .iter()
        .map(|e| {
            let mut tokens = e
                .spans
                .iter()
                .flat_map(|s| s.token_ids.iter())
                .copied()
                .collect::<Vec<_>>();
            tokens.pop();
            tokens
        })
        .chain(std::iter::once(Vec::new()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let rail = capture_rail(
        root,
        &installed,
        &active_preview,
        frame.clone(),
        prefixes,
        "overlay-rail",
        RailGuard::DisarmInstalledReadout {
            slot: installed_slot,
        },
    )?;
    let protocol = BankProtocol::QwenPostThinkDirect;
    let steered = BTreeSet::from([phase]);
    let routing = BankRoutingPlan {
        declared_base_passthrough_banks: protocol
            .reachable_banks()
            .difference(&steered)
            .copied()
            .collect(),
        protocol,
        steered_banks: steered,
    };
    let shutter = shutter_registration(root, installed_slot, &stock, &m, &routing, &driver)?;
    let trigger = Locus::new();
    let circuit = trigger
        .drives(Organ::PhaseCarrier {
            installed_slot,
            role: ShutterRole::WriteRead,
            frame,
            probe_count: 32,
            amplitude: 1e-5,
        })
        .named("read-carrier")
        .mounted_on(HostSpan::mode_payload(Mode::Read));
    let allocation = allocate_neural_registers(&circuit, 64)?;
    let stage = circuit.capture_plan()?.stages.remove(0);
    let rig = RoutedRig {
        root,
        events,
        allocation,
        stage,
        trigger,
    };
    let mut binding = bind_and_verify_activation_sidecar(
        &root.join("overlay_predecessor.safetensors"),
        None,
        None,
    )?
    .0;
    binding.sidecar_rel_path = "overlay_predecessor.safetensors".into();
    let compat = compute_snapshot_compatibility_key(
        &installed,
        Some("custom/qwen3.5"),
        ComputeDtype::Bfloat16,
        None,
    )?;
    let topology = PlanTopologyWitness::from_checkpoint_config(
        compat.clone(),
        &QwenCheckpointConfig::from_checkpoint_dir(&installed)?,
    );
    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        placement: CircuitPlacementKind::DynamicRuntimeSpan,
        bank_routing: Some(routing),
        topology: Some(topology),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        circuit: Some(circuit),
        capture_stages: vec![],
        sidecar_bindings: vec![binding],
        fitting: Some(FitProgram {
            required_packs: ["carrier".into()].into(),
            ..Default::default()
        }),
    };
    let projection = project_stage_manifest(&m, &rig.allocation, &rig.stage.receiver_groups)?
        .context("phase driver missing from projection")?;
    let mut histories = Vec::new();
    let before = rig.archive("predecessor", &mut histories, None)?;
    let after = rig.archive(
        "deployed",
        &mut histories,
        Some(projection.physical_executable_sha256()?),
    )?;
    let archive = StageEvidenceArchive {
        retained_groups: None,
        plan_sha256: digest(&serde_json::to_vec(&plan)?),
        checkpoint_config_sha256: compat.checkpoint_config_sha256().into(),
        allocation_sha256: rig.allocation.physical_sha256()?,
        histories,
        stages: vec![ArchivedStage {
            receiver_groups: rig.stage.receiver_groups.clone(),
            predecessor: before,
            deployed: Some(after),
        }],
    };

    let mut row_idx = [0, 0];
    let rows = rig
        .events
        .iter()
        .map(|e| {
            let h = e.history(true);
            let pos = usize::from(e.positive);
            let row = row_idx[pos];
            row_idx[pos] += 1;
            EvidenceRow {
                pack: h.pack,
                fold: h.fold,
                role: h.role,
                world_id: h.world_id,
                row,
            }
        })
        .collect();
    let mut runs = fs::read_dir(root.join("published.json.fit"))?;
    let run_dir = runs
        .next()
        .context("original fit directory missing")??
        .path();
    ensure!(
        runs.next().is_none(),
        "original source ran multiple fitting transactions"
    );
    let request = file(&run_dir.join("request.json"))?;
    let response = file(&run_dir.join("response.json"))?;
    let tx = source
        .compilation
        .as_ref()
        .and_then(|receipt| receipt.numerical.as_ref())
        .context("original static source omitted its numerical transaction")?;
    ensure!(
        tx.request_sha256 == request.sha256 && tx.response_sha256 == response.sha256,
        "retained files differ from the published native numerical transaction"
    );
    let evidence = FitEvidence {
        native_source: Some(NativeFitSource {
            capture: file(source_capture)?,
            checkpoint: original.to_owned(),
            source_substrate_sha256: InstalledSubstrate::read(original)?.sha256,
            numerical: Some(NativeNumericalFiles { request, response }),
            placement_evidence: None,
        }),
        stages: [("read-carrier".into(), rows)].into(),
        phase_carriers: [(
            "read-carrier".into(),
            PhaseCarrierMeasurement {
                preview_checkpoint: active_preview,
                rail,
            },
        )]
        .into(),
        recurrent_shutter_request: Some(shutter),
        installed_substrate_sha256: Some(stock.sha256.clone()),
        stage_replay: Some(archive),
        ..Default::default()
    };
    let input = root.join("routed.json");
    write(
        &input,
        &json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,"checkpoint_revision":"installed","base_intermediate_size":stock.base_intermediate_size,"widened_slots":64,"activations_safetensors":"overlay_predecessor.safetensors"}),
    )?;
    let out = root.join("released.json");
    let compile = |existing: Option<&Path>| -> Result<Output> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_portia-cli"));
        cmd.args(["compile", "--input-json"])
            .arg(&input)
            .arg("--out-json")
            .arg(&out)
            .args([
                "--compilation-mode",
                "wind-tunnel-rapid",
                "--fit-device",
                "cpu",
            ])
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "");
        if let Some(path) = existing {
            cmd.arg("--installed-checkpoint").arg(path);
        }
        Ok(cmd.output()?)
    };
    let wrong = compile(Some(original))?;
    ensure!(
        !wrong.status.success()
            && !out.exists()
            && String::from_utf8_lossy(&wrong.stderr)
                .contains("differs from the recompiled native program"),
        "{}",
        String::from_utf8_lossy(&wrong.stderr)
    );
    success(compile(None)?)?;
    let published = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
    let prior = published
        .compilation
        .as_ref()
        .and_then(|r| r.native_origin.as_ref())
        .context("lost original compilation")?;
    ensure!(
        Some(prior.compilation.as_ref()) == source.compilation.as_ref()
            && prior.installed_substrate_sha256 == stock.sha256
            && published.pin_intents.is_empty(),
        "overlay lost original native provenance or redeclared the register"
    );
    let bank = published
        .bank_release
        .as_ref()
        .context("missing dynamic bank proof")?;
    let replay = bank
        .recurrent_shutters
        .as_ref()
        .context("missing verified shutter replay")?;
    ensure!(
        replay.probes.len() == bank.routing.protocol.reachable_banks().len(),
        "not all bank phases were measured"
    );
    ensure!(
        published
            .compilation
            .as_ref()
            .is_some_and(|r| r.mode() == CompilationMode::WindTunnelRapid)
            && prior.compilation.mode() == CompilationMode::WindTunnelRapid,
        "diagnostic fixture unexpectedly graduated to a sealed release"
    );
    let p = replay
        .probes
        .iter()
        .find(|p| p.bank == phase)
        .context("missing active shutter")?;
    ensure!(
        p.write_gain.get() >= 1. && p.read_gain.get() >= 0.25,
        "insufficient active write/read measurements"
    );
    ensure!(
        replay
            .probes
            .iter()
            .filter(|p| p.driver.is_none())
            .all(|p| p.off_write_max_abs.get() <= 1e-6 && p.off_read_max_abs.get() <= 1e-3),
        "off-phase leak"
    );
    let retained = root
        .join("released.json.fit")
        .join(format!("native-{}", stock.sha256));
    ensure!(
        InstalledSubstrate::read(&retained)? == stock,
        "retained native checkpoint differs"
    );
    success(compile(Some(&retained))?)?;
    let resumed = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(out)?)?;
    ensure!(
        resumed.bank_release == published.bank_release
            && resumed.compilation == published.compilation,
        "restarted physical program changed"
    );
    Ok(())
}
