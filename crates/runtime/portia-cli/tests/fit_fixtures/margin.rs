//! Verify a local homogeneous decision against independent stock final logits.
use super::*;
use portia_compiler::{
    cartridge_compile::{
        category_v2::bind_stage_calibration,
        gpu_fit::{FitCheckpoint, MeasuredSqlReadout},
        TokenReadoutContrastSpec,
    },
    lowering::{
        online::{StageForwardRequest, StageForwardResponse, StageMount, StagePlacement, SubstrateMount},
        realize_allocated_native_groups, ModelGeometryTables, StagePass,
    },
    numerics::sod::ChordalAngleRad,
    wire::OmegaDarkFrame,
};
use portia_core::{LayerIndex, TokenId};
use std::collections::BTreeSet;

#[test]
fn stock_margin_replays_held_out_logits_and_rejects_substituted_observations() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fit_fixtures/margin.py");
    success(py().arg(script).arg(root).output()?)?;
    let stock = root.join("base");
    let frame: OmegaDarkFrame = serde_json::from_slice(&fs::read(root.join("frame.json"))?)?;
    let (installed, _) = mixed::preview(root, &stock, &frame, "margin-host")?;
    let rail = mixed::capture_rail(
        root,
        &stock,
        &installed,
        frame,
        vec![vec![], vec![21], vec![22]],
        "margin-rail",
        portia_compiler::wire::RailGuard::WholeModel,
    )?;
    let substrate = InstalledSubstrate::read(&installed)?;
    let compatibility = compute_snapshot_compatibility_key(
        &installed,
        Some("custom/qwen3.5"),
        ComputeDtype::Bfloat16,
        None,
    )?;
    let checkpoint = FitCheckpoint {
        compatibility,
        revision: "local-margin".into(),
    };
    let circuit = Locus::new()
        .drives(Organ::MarginAssist {
            layer: LayerIndex::new(1),
            target_dir: vec![],
            angle: ChordalAngleRad::new(4f64.to_radians()),
        })
        .named("margin");
    let allocation = allocate_neural_registers(&circuit, 2)?;
    let schedule = circuit.capture_plan()?.stages;
    let stage = &schedule[0];
    let label = allocation.allocated_wires[0].label.clone();
    let target: Vec<f64> = serde_json::from_slice(&fs::read(root.join("target.json"))?)?;
    let mut evidence = FitEvidence::default();
    evidence.measured_readouts.insert(
        label.clone(),
        MeasuredSqlReadout::Measured {
            direction: target,
            contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId(40)],
                suppress_token_ids: vec![TokenId(41)],
                competitor_by_row: Default::default(),
                suppress_weight: 1.,
            }),
        },
    );
    evidence.receiver_rails.insert(label.clone(), rail);
    // The fixture's BF16 output head gives oppositely signed native margins.
    // Register a small positive floor at the actual receiver before capture.
    evidence.margin_floors.insert(label.clone(), 0.0625);
    let mut role_rows = [0; 2];
    for i in 0..12 {
        let fold = if i < 6 {
            EvidenceFold::Fit
        } else {
            EvidenceFold::Guard
        };
        let (role, k) = if (i / 2) % 3 == 2 {
            (EvidenceRole::Negative, 1)
        } else {
            (EvidenceRole::Positive, 0)
        };
        let world_id = format!("f{}-w{}", i / 6, i % 6);
        let h = CaptureHistory {
            intervention: None,
            world_id: world_id.clone(),
            pack: "fixture".into(),
            fold,
            role,
            spans: vec![CaptureBankSpan {
                bank: CartridgeBank::Base,
                requested_bank: CartridgeBank::Base,
                token_ids: vec![if i < 6 { 21 } else { 22 }, 28 + i],
            }],
        };
        let n = evidence.physical_histories.tapes.len();
        evidence.physical_histories.tapes.push(h);
        evidence
            .physical_histories
            .rows
            .entry(label.clone())
            .or_default()
            .push(Some(n));
        evidence
            .stages
            .entry(label.clone())
            .or_default()
            .push(EvidenceRow {
                role,
                fold,
                row: role_rows[k],
                world_id,
                pack: "fixture".into(),
            });
        role_rows[k] += 1;
    }
    let plan_sha = digest(&serde_json::to_vec(&circuit)?);
    let empty = BTreeSet::new();
    let input = root.join("calibration.json");
    fs::write(&input, b"{}")?;
    let capture = |name: &str,
                   pass: StagePass,
                   groups: &BTreeSet<usize>,
                   manifest: Option<&WireCartridgeManifestJson>,
                   frozen: Option<&CaptureRegistry>|
     -> Result<(CaptureRegistry, StageReplay)> {
        let work = root.join(name);
        fs::create_dir(&work)?;
        let source = SubstrateMount::read(&installed)?;
        let mount = StageMount::from_projection(&allocation, groups, manifest, |_| {
            Err(portia_compiler::V2CompilerError::WireIntegrity("margin fixture requested a native installation".into()))
        })?;
        let request = StageForwardRequest::new(
            &plan_sha,
            &checkpoint,
            &source,
            &allocation,
            stage,
            stage,
            pass,
            mount,
            &evidence,
            StagePlacement::PermanentStatic {},
        )?;
        let req = work.join("request.json");
        let rsp = work.join("response.json");
        let bytes = serde_json::to_vec(&request)?;
        fs::write(&req, &bytes)?;
        success(
            py().env("PORTIA_CLI_BIN", env!("CARGO_BIN_EXE_portia-cli"))
                .args(["-m", "mech_interp.circuit_gpu_fitter", "--stage-forward"])
                .arg(&req)
                .arg("--response")
                .arg(&rsp)
                .arg("--checkpoint")
                .arg(&installed)
                .args(["--device", "cpu"])
                .output()?,
        )?;
        let response: StageForwardResponse = serde_json::from_slice(&fs::read(rsp)?)?;
        Ok(request.accept(
            response,
            &digest(&bytes),
            &work,
            &schedule,
            &allocation,
            &mut |registry, _histories| {
                if let Some(prior) = frozen {
                    registry.accept_calibration_operands(prior.calibration_operands());
                }
                bind_stage_calibration(
                    &input,
                    None,
                    &allocation,
                    stage,
                    registry,
                    &installed,
                    &evidence,
                )
                .map_err(|e| portia_compiler::V2CompilerError::WireIntegrity(format!("{e:#}")))
            },
        )?)
    };
    let (reg, replay) = capture("native", StagePass::Predecessors, &empty, None, None)?;
    let geom = ModelGeometryTables {
        base_intermediate_size: substrate.base_intermediate_size,
        widened_slot_capacity: 2,
        model_id: "custom/qwen3.5".into(),
        ..Default::default()
    };
    let compiled = realize_allocated_native_groups(&allocation, &[0].into(), &reg, &geom)?;
    let mut histories = vec![];
    let predecessor =
        ArchivedStagePass::record(stage, &allocation, &reg, &replay, &mut histories, root)?;
    let all = BTreeSet::from([0]);
    let projected = project_stage_manifest(&compiled.manifest, &allocation, &all)?
        .context("missing compiled active margin")?;
    let (treated, treated_replay) = capture(
        "active",
        StagePass::Deployed,
        &all,
        Some(&projected),
        Some(&reg),
    )?;
    let deployed = ArchivedStagePass::record(
        stage,
        &allocation,
        &treated,
        &treated_replay,
        &mut histories,
        root,
    )?;
    let mut archive = StageEvidenceArchive {
        selection: Default::default(),
        fit_batches: Vec::new(),
        frozen_executable_sha256: None,
        plan_sha256: plan_sha.clone(),
        checkpoint_config_sha256: checkpoint.compatibility.checkpoint_config_sha256().into(),
        allocation_sha256: allocation.physical_sha256()?,
        retained_groups: None,
        histories,
        stages: vec![ArchivedStage {
            receiver_groups: [0].into(),
            predecessor,
            deployed: Some(deployed),
        }],
    };
    let verify = |archive: &StageEvidenceArchive| {
        archive.measure(
            &circuit,
            &allocation,
            &compiled.manifest,
            root,
            &plan_sha,
            checkpoint.compatibility.checkpoint_config_sha256(),
        )
    };
    verify(&archive)?;
    let reopen = |a: &StageEvidenceArchive| {
        a.predecessor_fit_rows(
            &circuit,
            &allocation,
            0,
            root,
            &plan_sha,
            checkpoint.compatibility.checkpoint_config_sha256(),
        )
    };
    let rows = reopen(&archive)?;
    ensure!(
        rows.observed_margin.is_some()
            && rows.on.iter().any(|r| r.fold == EvidenceFold::Guard)
            && rows
                .margin
                .as_ref()
                .is_some_and(|m| m.homogeneous_rail.is_some() && m.target_margin == 0.0625 && m.saturation_deficit > 0.),
        "missing signed actual margin receipt"
    );
    ensure!(
        compiled.manifest.permanent_static[&LayerIndex::new(1)][0].slot_hi
            - compiled.manifest.permanent_static[&LayerIndex::new(1)][0].slot_lo
            == 2,
        "expected physical pair"
    );
    let sidecar = &archive.stages[0].predecessor.sidecar;
    let (_, mut matrices) = bind_and_verify_activation_sidecar(
        &root.join(&sidecar.sidecar_rel_path),
        Some(&sidecar.raw_safetensors_sha256),
        Some(&sidecar.logical_capture_sha256),
    )?;
    let after = &archive.stages[0]
        .deployed
        .as_ref()
        .context("missing treated pass")?
        .sidecar;
    let (_, active) = bind_and_verify_activation_sidecar(
        &root.join(&after.sidecar_rel_path),
        Some(&after.raw_safetensors_sha256),
        Some(&after.logical_capture_sha256),
    )?;
    ensure!(rows.on.iter().enumerate().filter(|(_,r)|r.fold==EvidenceFold::Guard).any(|(i,_)| matrices["observed_margin.0"][0][i]<0. && active["observed_margin.0"][0][i]>matrices["observed_margin.0"][0][i]),
        "registered treatment did not move a deficient held-out output toward the intended decision");
    let guard = rows
        .on
        .iter()
        .position(|r| r.fold == EvidenceFold::Guard)
        .context("missing physical guard")?;
    let report = matrices
        .get_mut("observed_margin.0")
        .context("no raw native margins")?;
    ensure!(report[0][guard] != 0., "degenerate guard contrast");
    report[0][guard] *= -1.;
    let rewrite = |name: &str,
                   rows: &BTreeMap<String, Vec<Vec<f64>>>|
     -> Result<portia_compiler::ir::SidecarBindingReceipt> {
        let path = root.join(name);
        portia_compiler::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
            &path,
            &rows
                .iter()
                .map(|(k, v)| (k.clone(), v.as_slice()))
                .collect(),
        )?;
        let (mut receipt, _) = bind_and_verify_activation_sidecar(&path, None, None)?;
        receipt.sidecar_rel_path = name.into();
        Ok(receipt)
    };
    let mut stripped = active.clone();
    stripped.remove("observed_margin.0");
    let mut missing = archive.clone();
    let absent = missing.stages[0]
        .deployed
        .as_mut()
        .context("missing active arm")?;
    absent.observed_margins.clear();
    absent.sidecar = rewrite("stripped.safetensors", &stripped)?;
    let orphan = verify(&missing).expect_err("accepted a margin receiver without its contrast");
    ensure!(orphan.to_string().contains("archived margin receiver differs from its allocated pivot"),
        "unexpected error for the dangling receiver: {orphan}");
    missing.stages[0]
        .deployed
        .as_mut()
        .context("missing active arm")?
        .margin_receivers
        .clear();
    let missing = verify(&missing)
        .expect_err("accepted a self-consistent archive without treated output observations");
    ensure!(missing.to_string().contains("counterfactual omitted"),
        "unexpected error for the missing treated contrast: {missing}");
    let mut reversed = active.clone();
    reversed
        .get_mut("observed_margin.0")
        .context("missing active raw margin")?[0][guard] =
        -10. - matrices["observed_margin.0"][0][guard].abs();
    let mut regressed = archive.clone();
    regressed.stages[0]
        .deployed
        .as_mut()
        .context("no active margin")?
        .sidecar = rewrite("regressed.safetensors", &reversed)?;
    let regression = verify(&regressed)
        .expect_err("accepted a rehashed archive with harmful treated output");
    ensure!(regression.to_string().contains("regressed the observed"),
        "unexpected error for the harmful treated output: {regression}");
    let changed = rewrite("changed-guard.safetensors", &matrices)?;
    let mut altered = archive.clone();
    altered.stages[0].predecessor.sidecar = changed;
    ensure!(
        reopen(&altered).is_err_and(|e| e.to_string().contains("signed logit margin")),
        "accepted a rehashed archive with a reversed held-out decision"
    );
    archive.stages[0].predecessor.sidecar.raw_safetensors_sha256 = "0".repeat(64);
    ensure!(
        reopen(&archive).is_err(),
        "accepted altered native margin observation"
    );
    Ok(())
}
