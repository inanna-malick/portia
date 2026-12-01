use super::*;
use crate::{
    discovery::DownstreamSwigluBlock,
    export_safetensors::tests::{fixture_pin_intent, write_tiny_qwen3_ckpt},
    ir::{Locus, Organ, TriggerHandle},
    lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables},
    solvers::mlp::headwind::{HeadwindEvidence, HeadwindWorldRow},
};
use serde_json::json;

#[test]
fn physical_receipt_protects_the_entire_export_and_verifies_staged_bf16_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let checkpoint = tmp.path().join("checkpoint");
    let d = 32;
    let m = 3;
    write_tiny_qwen3_ckpt(&checkpoint, d, m, 128);
    let row = |first| {
        let mut v = vec![0.; d];
        v[0] = first;
        v
    };
    let matrix = |rows: &[Vec<f64>]| StateMatrix::from_rows("certified fixture", rows).unwrap();
    let fail = matrix(&[row(1.), row(2.)]);
    let pass = matrix(&[row(0.), row(0.)]);
    let bg = matrix(&[row(0.)]);
    let readout = row(-1.);
    let label = |prefix: &str, m: &StateMatrix| {
        (0..m.nrows())
            .map(|i| HeadwindWorldRow::measure(format!("{prefix}/{i}"), m.row(i)))
            .collect()
    };
    let evidence = HeadwindEvidence {
        wrong_minus_right_sha256: HeadwindWorldRow::digest(&readout),
        fit_failed: label("fit", &fail),
        fit_passed: label("fit", &pass),
        fit_background: label("fit-bg", &bg),
        guard_failed: label("guard", &fail),
        guard_passed: label("guard", &pass),
        guard_background: label("guard-bg", &bg),
    };
    let layer = LayerIndex::new(1);
    let failed = Locus::new();
    let passed = Locus::new();
    let circuit = failed.drives(Organ::DampHeadwind {
        layer,
        passed_twin: passed,
        wrong_minus_right: readout,
        max_channels: 2,
        epsilon_bg: 0.01,
    });
    let mut caps = CaptureRegistry::new();
    for (handle, activation) in [(failed, &fail), (passed, &pass)] {
        caps.bind_locus(
            handle,
            LocusCapture::new(
                layer,
                activation.clone(),
                activation.clone(),
                bg.clone(),
                Default::default(),
            ),
        );
    }
    caps.bind_headwind(
        TriggerHandle::Locus(failed),
        layer,
        evidence.bind_rows(fail, pass, bg).unwrap(),
    );
    let geometry = |v| matrix(&vec![vec![v; d]; m]);
    let native = DownstreamSwigluBlock::try_new(
        1,
        vec![1.; d],
        geometry(0.5),
        geometry(-0.5),
        geometry(0.25),
    )
    .unwrap();
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3-0.6B-Base".into(),
        base_intermediate_size: m,
        ..Default::default()
    };
    geom.downstream_mlps.insert(1, native);
    let compiled = compile_circuit(&circuit, &caps, &geom).unwrap().manifest;
    let raw = serde_json::to_value(&compiled).unwrap();
    let round: WireCartridgeManifestJson = serde_json::from_value(raw.clone()).unwrap();
    round.verify_physical_executable().unwrap();
    WireSiteCartridgeManifestJson::from(&round)
        .verify_physical_executable()
        .unwrap();
    let path = tmp.path().join("declared.json");
    let export = |value: &serde_json::Value, options: &ExportSafetensorsOptions, out: &str| {
        std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        export_cartridge_to_safetensors_dir_with_receipt(
            &checkpoint,
            &path,
            &tmp.path().join(out),
            &[],
            true,
            options,
        )
    };
    let options = ExportSafetensorsOptions::default();
    export(&raw, &options, "ok").unwrap();
    let hf = super::super::inspect_hf_config(&checkpoint).unwrap();
    read_back(&tmp.path().join("ok"), &hf, &round, 0).unwrap();
    assert!(read_back(&checkpoint, &hf, &round, 0).is_err());
    let mut changed = compiled.clone();
    changed.native_slot_replacements[0].down_cols.fill(0.);
    assert!(export(
        &serde_json::to_value(changed).unwrap(),
        &options,
        "tampered"
    )
    .is_err());
    let mut mixed = compiled.clone();
    mixed.pin_intents.push(fixture_pin_intent());
    assert!(mixed.verify_physical_executable().is_err());
    let mut extra = raw;
    extra["projected_dense_edits"] = json!([{
        "tensor_name":"model.layers.0.mlp.up_proj.weight","rows":m,"cols":d,
        "delta_row_major":vec![0.25;m*d],"protected_input_basis_rows":[]
    }]);
    assert!(export(&extra, &options, "external-dense").is_err());
    assert!(!tmp.path().join("tampered").exists() && !tmp.path().join("external-dense").exists());
}

#[test]
fn certified_widened_margin_checks_physical_columns_and_rejects_export_only_edits() {
    use crate::{numerics::sod::ChordalAngleRad, solvers::mlp::margin::MarginAssistCapture};
    let tmp = tempfile::tempdir().unwrap();
    let checkpoint = tmp.path().join("checkpoint");
    write_tiny_qwen3_ckpt(&checkpoint, 4, 8, 128);
    let mat = |v: &[[f64; 4]]| {
        StateMatrix::from_rows(
            "margin export",
            &v.iter().map(|v| v.to_vec()).collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let layer = LayerIndex::new(1);
    let pivot = Locus::new();
    let mut capture = CaptureRegistry::new();
    capture.bind_locus(
        pivot,
        LocusCapture::new(
            layer,
            mat(&[[1., 0., 1., 0.], [1., 0.5, 1., 0.], [1., 1.5, 1., 0.]]),
            mat(&[[1., 0., 0., 0.]; 3]),
            mat(&[[1., 0., 0., 0.], [1., 2., 0., 0.]]),
            Default::default(),
        ),
    );
    capture.bind_margin_assist(
        TriggerHandle::Locus(pivot),
        layer,
        MarginAssistCapture {
            native_margin_readout: vec![0., 1., 0., 0.],
            fit_scale: None,
            homogeneous_rail: None,
            unit_bias_readout: vec![1., 0., 0., 0.],
            commitment_readout: vec![0., 0., 1., 0.],
            target_margin: 1.,
            saturation_deficit: 1.,
        },
    );
    let organ = pivot.drives(Organ::MarginAssist {
        layer,
        angle: ChordalAngleRad::new(4.0_f64.to_radians()),
        target_dir: vec![0., 0., 0., 1.],
    });
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3-0.6B-Base".into(),
        base_intermediate_size: 8,
        widened_slot_capacity: 2,
        ..Default::default()
    };
    let manifest = compile_circuit(&organ, &capture, &geom).unwrap().manifest;
    let file = tmp.path().join("margin.json");
    std::fs::write(&file, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let export = |options: &ExportSafetensorsOptions, name: &str| {
        export_cartridge_to_safetensors_dir_with_receipt(
            &checkpoint,
            &file,
            &tmp.path().join(name),
            &[],
            true,
            options,
        )
    };
    export(&ExportSafetensorsOptions::default(), "margin").unwrap();
    let hf = super::super::inspect_hf_config(&checkpoint).unwrap();
    read_back(&tmp.path().join("margin"), &hf, &manifest, 2).unwrap();
    let native = LayerNativeMlpReplaceSpec {
        layer_index: 0,
        slot_indices: vec![0],
        gate_rows: vec![0.; 4],
        up_rows: vec![0.; 4],
        down_cols: vec![0.; 4],
    };
    let options = ExportSafetensorsOptions {
        native_slot_edits: vec![native],
        ..Default::default()
    };
    assert!(
        format!("{:#}", export(&options, "extra-native").unwrap_err())
            .contains("additional native slot edits")
    );
    let options = ExportSafetensorsOptions {
        projected_dense_edits: vec![ProjectedDenseEditSpec {
            tensor_name: "model.layers.0.mlp.up_proj.weight".into(),
            rows: 8,
            cols: 4,
            source: DenseDeltaSource2D::MaterializedRowMajor(vec![0.25; 32]),
            protected_input_subspace: crate::numerics::subspace::OrthonormalSubspace::empty(4),
        }],
        ..Default::default()
    };
    assert!(
        format!("{:#}", export(&options, "extra-projected").unwrap_err())
            .contains("additional projected tensor edits")
    );
}
