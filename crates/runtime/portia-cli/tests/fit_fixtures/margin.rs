//! Verify a local homogeneous decision against independent stock final logits.
use super::*;
use portia_compiler::{
    cartridge_compile::{
        category_v2::bind_stage_calibration,
        gpu_fit::{FitCheckpoint, MeasuredSqlReadout},
        TokenReadoutContrastSpec,
    },
    lowering::{
        online::{StageForwardRequest, StageForwardResponse},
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
        MeasuredSqlReadout {
            direction: Some(target),
            contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId(40)],
                suppress_token_ids: vec![TokenId(41)],
                competitor_by_row: Default::default(),
                suppress_weight: 1.,
            }),
        },
    );
    evidence.receiver_rails.insert(label.clone(), rail);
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
    let request = StageForwardRequest::new(
        &plan_sha,
        &checkpoint,
        &substrate.sha256,
        &allocation,
        stage,
        stage,
        StagePass::Predecessors,
        &empty,
        None,
        &evidence,
        None,
    )?;
    let req = root.join("request.json");
    let rsp = root.join("response.json");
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
    let input = root.join("calibration.json");
    fs::write(&input, b"{}")?;
    let (reg, replay) = request.accept(
        response,
        &digest(&bytes),
        root,
        &schedule,
        &allocation,
        &mut |reg| {
            bind_stage_calibration(&input, None, &allocation, stage, reg, &installed, &evidence)
                .map_err(|e| portia_compiler::V2CompilerError::WireIntegrity(format!("{e:#}")))
        },
    )?;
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
    let mut archive = StageEvidenceArchive {
        plan_sha256: plan_sha.clone(),
        checkpoint_config_sha256: checkpoint.compatibility.checkpoint_config_sha256().into(),
        allocation_sha256: allocation.physical_sha256()?,
        retained_groups: None,
        histories,
        stages: vec![ArchivedStage {
            receiver_groups: [0].into(),
            predecessor,
            deployed: None,
        }],
    };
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
                .is_some_and(|m| m.homogeneous_rail.is_some() && m.saturation_deficit > 0.),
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
    let forged = root.join("changed-guard.safetensors");
    portia_compiler::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
        &forged,
        &matrices
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect(),
    )?;
    let (mut changed, _) = bind_and_verify_activation_sidecar(&forged, None, None)?;
    changed.sidecar_rel_path = "changed-guard.safetensors".into();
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
