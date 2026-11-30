//! `.safetensors` Activation Sidecar round-trip bit-exactness,
//! multi-dtype (`F64` / `F32` / `BF16` / `F16`) `mmap` decoding, and fail-closed validation suite.

use half::{bf16, f16};
use portia_compiler::cartridge_compile::{
    compile_cartridge, BackgroundActivationsSpec, CaptureStatus,
    CompileCartridgeInputSpec, CompileSessionMutability, CompilerWeightGeometrySpec,
    ExplicitObligationOrgan, MountTarget, PipeSlotObligationSpec, QkLayerVectorsSpec,
    SlotRange, TargetReadoutPolicy,
};
use portia_compiler::{read_activation_sidecar, write_f64_row_matrices_sidecar};
use portia_core::{LayerIndex, Mode};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

fn build_sql_spec_fixture() -> CompileCartridgeInputSpec {
    let d = 32usize;
    let mut activations = BTreeMap::new();
    let mut residuals = BTreeMap::new();
    for l_idx in [18usize, 22usize] {
        let mut rows = vec![vec![0.0; d]; 8];
        for (idx, row) in rows.iter_mut().enumerate() {
            row[0] = 2.1;
            row[1] = if idx < 2 { 2.6 + 0.05 * (idx as f64) } else { -1.15 };
            row[2] = if (2..4).contains(&idx) {
                2.55 + 0.04 * (idx as f64)
            } else {
                -1.05 - 0.02 * (idx as f64)
            };
            row[3 + (idx % 5)] = 0.07 * ((idx + 1) as f64);
        }
        let res: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| v * 3.75).collect())
            .collect();
        activations.insert(LayerIndex::new(l_idx), rows);
        residuals.insert(LayerIndex::new(l_idx), res);
    }

    let bg_rows: Vec<Vec<f64>> = (0..6)
        .map(|i| {
            let mut r = vec![0.0; d];
            r[0] = 1.9;
            r[12 + (i % 4)] = 0.35 * ((i + 1) as f64);
            r
        })
        .collect();
    let background_activations = BTreeMap::from([
        (LayerIndex::new(18), bg_rows.clone()),
        (LayerIndex::new(22), bg_rows),
    ]);

    let mut vocab_top_k_eigvecs = vec![vec![0.0; 2]; d];
    vocab_top_k_eigvecs[28][0] = 1.0;
    vocab_top_k_eigvecs[29][1] = 1.0;
    let qk_layer_vectors = BTreeMap::from([(
        LayerIndex::new(18),
        QkLayerVectorsSpec {
            v_pos_gate: Some(unit_vec(d, 5)),
            v_neg_gate: Some(unit_vec(d, 6)),
            v_qk_set: Some(unit_vec(d, 7)),
            v_qk_where: Some(unit_vec(d, 8)),
            ..QkLayerVectorsSpec::default()
        },
    )]);
    let mut named_token_unembeddings = BTreeMap::new();
    for (idx, tid_key) in [
        "5140", "18104", "5574", "37272", "27604", "13732", "29211", "3563", "2152", "58498",
        "44807", "31942", "4913",
    ]
    .into_iter()
    .enumerate()
    {
        let mut v = vec![0.0; d];
        v[10 + idx] = 1.0;
        v[11 + idx] = -0.35;
        named_token_unembeddings.insert(tid_key.to_string(), v);
    }

    let mk_ob = |id: &str, bank: &str, mode: Option<Mode>, layer: usize, pos: Vec<usize>, neg: Vec<usize>, organ: Option<ExplicitObligationOrgan>| {
        PipeSlotObligationSpec {
            organ,
            readout_contrast: None,
            obligation_id: id.to_string(),
            mount: MountTarget::parse(bank).expect("known bank"),
            expected_mode: mode,
            layer: portia_core::LayerIndex::new(layer),
            slots: SlotRange::try_new(0, 2).expect("legal span"),
            positive_prompt_indices: pos,
            negative_prompt_indices: neg,
            background_prompt_indices: vec![4, 5, 6, 7],
            v_target: Vec::new(),
            theta_rad: 0.62,
            gate_target: 3.4,
            gate_neg_target: -8.2,
        }
    };

    CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        capture_scope: None,
        activations_safetensors: None,
        activations_safetensors_sha256: None,
        activations,
        residuals: Some(residuals),
        obligations: Some(vec![
            mk_ob("pre_gqa_l18", "UnifiedStatic", None, 18, vec![0, 1], vec![2, 3], None),
            mk_ob("orient_read_l22", "OrientTrunk", Some(Mode::Read), 22, vec![0, 1], vec![2, 3], None),
            mk_ob("orient_ask_l22", "OrientTrunk", Some(Mode::Ask), 22, vec![2, 3], vec![0, 1], None),
        ]),
        mode_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        row_trajectory_ids: Vec::new(),
        lowered_circuit_plan: None,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some("rev-wave8-sidecar".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(32),
        compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
            vocab_top_k_eigvecs,
            protected_sql_embeddings: vec![unit_vec(d, 2), unit_vec(d, 3)],
            norm_weight: (0..d).map(|idx| 0.04 * ((idx % 5) as f64)).collect(),
            target_post_attention_layernorm_weight: (0..d)
                .map(|idx| 0.03 * ((idx % 7) as f64))
                .collect(),
            mean_natural_token_norm: 0.75,
            qk_layer_vectors,
            deltanet_layer_weights: BTreeMap::new(),
            named_token_unembeddings,
            downstream_mlp_anti_echo: None,
            rmsnorm_convention: portia_core::RmsNormWeightConvention::default(),
        }),
        background_activations: Some(BackgroundActivationsSpec::ByLayer(background_activations)),
        allow_synthetic_fixture_targets: false,
    }
}

#[test]
fn sql_safetensors_sidecar_relative_path_matches_inline_manifest_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let inline_spec = build_sql_spec_fixture();
    let inline_in = dir.path().join("inline_capture.json");
    let inline_out = dir.path().join("inline_manifest.json");
    let raw_inline_json = serde_json::to_string(&inline_spec).unwrap();
    std::fs::write(&inline_in, &raw_inline_json).unwrap();
    // Parse back from JSON so both inline and `.safetensors` sidecar start from the exact same `f64` bits
    // (`serde_json` without `float_roundtrip` can shift non-dyadic base-10 literals by 1 ULP on text parse).
    let parsed_inline_spec: CompileCartridgeInputSpec = serde_json::from_str(&raw_inline_json).unwrap();

    let (manifest_inline, prov_inline) = compile_cartridge(
        &inline_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &inline_out,
    )
    .expect("inline SQL capture should compile cleanly");

    let sidecar_rel = "sub/cap_08b.json.activations.safetensors";
    let sidecar_abs = dir.path().join(sidecar_rel);
    let mut matrices: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    for (layer, rows) in &parsed_inline_spec.activations {
        matrices.insert(format!("activations.{}", layer.get()), rows.as_slice());
    }
    for (layer, rows) in parsed_inline_spec.residuals.as_ref().unwrap() {
        matrices.insert(format!("residuals.{}", layer.get()), rows.as_slice());
    }
    if let Some(BackgroundActivationsSpec::ByLayer(bg_map)) = &parsed_inline_spec.background_activations {
        for (layer, rows) in bg_map {
            matrices.insert(format!("background_activations.{}", layer.get()), rows.as_slice());
        }
    }
    write_f64_row_matrices_sidecar(&sidecar_abs, &matrices).unwrap();

    let mut sidecar_spec = parsed_inline_spec;
    sidecar_spec.activations_safetensors = Some(PathBuf::from(sidecar_rel));
    sidecar_spec.activations.clear();
    sidecar_spec.residuals = None;
    sidecar_spec.background_activations = None;

    let sidecar_json = serde_json::to_string(&sidecar_spec).unwrap();
    assert!(!sidecar_json.contains("\"activations\":"), "empty inline activations must be omitted");
    assert!(!sidecar_json.contains("\"residuals\":"), "empty inline residuals must be omitted");
    assert!(!sidecar_json.contains("\"background_activations\":"));

    let sidecar_in = dir.path().join("sidecar_capture.json");
    let sidecar_out = dir.path().join("sidecar_manifest.json");
    std::fs::write(&sidecar_in, &sidecar_json).unwrap();

    let (manifest_sidecar, prov_sidecar) = compile_cartridge(
        &sidecar_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &sidecar_out,
    )
    .expect("sidecar SQL capture should compile cleanly");

    assert_eq!(
        manifest_inline.header.as_ref().unwrap().capture_sha256,
        manifest_sidecar.header.as_ref().unwrap().capture_sha256
    );
    assert_eq!(manifest_inline, manifest_sidecar);
    assert_eq!(
        std::fs::read_to_string(&inline_out).unwrap(),
        std::fs::read_to_string(&sidecar_out).unwrap()
    );
    assert_eq!(prov_inline.bisim, prov_sidecar.bisim);

    // IEEE-754 `-0.0` vs `+0.0` across inline JSON (`"-0.0"`) and raw `.safetensors` (`0x8000...`)
    // produces bit-identical canonical `capture_sha256` and manifests:
    let neg_inline_json = raw_inline_json.replace(":0.0,", ":-0.0,").replace("[0.0,", "[-0.0,");
    assert!(neg_inline_json.contains("-0.0"));
    let neg_in = dir.path().join("neg_zero_inline.json");
    let neg_out = dir.path().join("neg_zero_manifest.json");
    std::fs::write(&neg_in, &neg_inline_json).unwrap();
    let manifest_neg_zero =
        portia_compiler::cartridge_compile::compile_cartridge_command(&neg_in, &neg_out)
            .expect("inline -0.0 capture must compile cleanly");
    assert_eq!(
        manifest_neg_zero.header.as_ref().unwrap().capture_sha256,
        manifest_sidecar.header.as_ref().unwrap().capture_sha256
    );
    assert_eq!(manifest_neg_zero, manifest_sidecar);

    // Unified activation + `geometry.*` `.safetensors` sidecar (`take_safetensors_matrices`)
    // omits inline 2D weight matrices in JSON and produces bit-identical `capture_sha256` & manifest!
    let mut geom_sidecar_spec = serde_json::from_str::<CompileCartridgeInputSpec>(&raw_inline_json).unwrap();
    if let Some(ref mut geom) = geom_sidecar_spec.compiler_weight_geometry {
        geom.downstream_mlp_anti_echo = Some(
            portia_compiler::cartridge_compile::DownstreamMlpAntiEchoSpec {
                w_gate: vec![unit_vec(32, 0), unit_vec(32, 1)],
                w_up: vec![unit_vec(32, 2), unit_vec(32, 3)],
                w_down: (0..32)
                    .map(|r| if r == 4 { vec![0.5, -0.25] } else { vec![0.0, 0.0] })
                    .collect(),
                post_attn_norm_weight: vec![0.02; 32],
                top_k_anti_echo_neurons: 2,
            },
        );
        geom.qk_layer_vectors.get_mut(&LayerIndex::new(18)).unwrap().w_q =
            Some(vec![unit_vec(32, 7), unit_vec(32, 8)]);
    }
    let full_inline_in = dir.path().join("full_geom_inline.json");
    let full_inline_out = dir.path().join("full_geom_inline_out.json");
    let full_inline_raw = serde_json::to_string(&geom_sidecar_spec).unwrap();
    std::fs::write(&full_inline_in, &full_inline_raw).unwrap();
    let parsed_full: CompileCartridgeInputSpec = serde_json::from_str(&full_inline_raw).unwrap();
    let (manifest_full_inline, _) = compile_cartridge(
        &full_inline_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &full_inline_out,
    )
    .unwrap();

    let mut slim_spec = parsed_full.clone();
    let geom_owned = slim_spec
        .compiler_weight_geometry
        .as_mut()
        .unwrap()
        .take_safetensors_matrices();
    assert!(geom_owned.contains_key("geometry.downstream_mlp_anti_echo.w_gate"));
    assert!(geom_owned.contains_key("geometry.qk_layer_vectors.18.w_q"));

    let unified_sc_rel = "unified_act_and_geom.safetensors";
    let unified_sc_abs = dir.path().join(unified_sc_rel);
    let mut unified_mats: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    for (layer, rows) in &parsed_full.activations {
        unified_mats.insert(format!("activations.{}", layer.get()), rows.as_slice());
    }
    for (layer, rows) in parsed_full.residuals.as_ref().unwrap() {
        unified_mats.insert(format!("residuals.{}", layer.get()), rows.as_slice());
    }
    if let Some(BackgroundActivationsSpec::ByLayer(ref bg_map)) = parsed_full.background_activations {
        for (layer, rows) in bg_map {
            unified_mats.insert(format!("background_activations.{}", layer.get()), rows.as_slice());
        }
    }
    for (k, rows) in &geom_owned {
        unified_mats.insert(k.clone(), rows.as_slice());
    }
    write_f64_row_matrices_sidecar(&unified_sc_abs, &unified_mats).unwrap();

    slim_spec.activations_safetensors = Some(PathBuf::from(unified_sc_rel));
    slim_spec.activations.clear();
    slim_spec.residuals = None;
    slim_spec.background_activations = None;
    let slim_json = serde_json::to_string(&slim_spec).unwrap();
    assert!(!slim_json.contains("\"w_gate\":"));
    assert!(!slim_json.contains("\"vocab_top_k_eigvecs\":"));

    let slim_in = dir.path().join("unified_slim_in.json");
    let slim_out = dir.path().join("unified_slim_out.json");
    std::fs::write(&slim_in, &slim_json).unwrap();
    let (manifest_unified, _) = compile_cartridge(
        &slim_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &slim_out,
    )
    .expect("unified activation + geometry sidecar must compile cleanly");
    assert_eq!(
        manifest_full_inline.header.as_ref().unwrap().capture_sha256,
        manifest_unified.header.as_ref().unwrap().capture_sha256
    );
    assert_eq!(manifest_full_inline, manifest_unified);
}

#[test]
fn sidecar_reader_decodes_f64_f32_bf16_f16_and_fails_closed_on_corrupt_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let multi_path = dir.path().join("multi_dtype.safetensors");
    let f32_bytes: Vec<u8> = [1.25f32, -2.5, -0.0, 4.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let bf16_bytes: Vec<u8> = [1.5f32, -0.75, 2.0, -0.0]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = [-0.0f32, -1.25, 3.0, -0.5]
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    serialize_to_file(
        vec![
            ("m_f32", TensorView::new(Dtype::F32, vec![2, 2], &f32_bytes).unwrap()),
            ("m_bf16", TensorView::new(Dtype::BF16, vec![2, 2], &bf16_bytes).unwrap()),
            ("m_f16", TensorView::new(Dtype::F16, vec![2, 2], &f16_bytes).unwrap()),
        ],
        None,
        &multi_path,
    )
    .unwrap();

    let decoded = read_activation_sidecar(&multi_path).unwrap();
    assert_eq!(decoded["m_f32"], vec![vec![1.25, -2.5], vec![0.0, 4.0]]);
    assert_eq!(decoded["m_f32"][1][0].to_bits(), 0);
    assert_eq!(decoded["m_bf16"], vec![vec![1.5, -0.75], vec![2.0, 0.0]]);
    assert_eq!(decoded["m_bf16"][1][1].to_bits(), 0);
    assert_eq!(decoded["m_f16"], vec![vec![0.0, -1.25], vec![3.0, -0.5]]);
    assert_eq!(decoded["m_f16"][0][0].to_bits(), 0);

    // 1. Non-2D tensor shape fails closed.
    let bad_3d = dir.path().join("bad_3d.safetensors");
    serialize_to_file(
        vec![("activations.22", TensorView::new(Dtype::F32, vec![1, 2, 2], &f32_bytes).unwrap())],
        None,
        &bad_3d,
    )
    .unwrap();
    assert!(read_activation_sidecar(&bad_3d).unwrap_err().to_string().contains("2D"));

    // 2. NaN / Inf element fails closed on both read and write.
    let bad_nan = dir.path().join("bad_nan.safetensors");
    let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, 0.0, 2.0].into_iter().flat_map(f32::to_le_bytes).collect();
    serialize_to_file(
        vec![("activations.22", TensorView::new(Dtype::F32, vec![2, 2], &nan_bytes).unwrap())],
        None,
        &bad_nan,
    )
    .unwrap();
    assert!(read_activation_sidecar(&bad_nan).unwrap_err().to_string().contains("non-finite"));
    let nan_rows = vec![vec![1.0, f64::INFINITY]];
    assert!(write_f64_row_matrices_sidecar(
        &dir.path().join("reject_inf.safetensors"),
        &BTreeMap::from([("activations.22".to_string(), nan_rows.as_slice())]),
    )
    .is_err());

    // 3. Missing sidecar path & residual/activation dimension mismatch fail closed in SQL compile.
    let mut missing_spec = build_sql_spec_fixture();
    missing_spec.activations_safetensors = Some(PathBuf::from("does_not_exist.safetensors"));
    missing_spec.activations.clear();
    let missing_in = dir.path().join("missing_sc.json");
    std::fs::write(&missing_in, serde_json::to_string(&missing_spec).unwrap()).unwrap();
    assert!(compile_cartridge(
        &missing_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &dir.path().join("unused.json"),
    )
    .is_err());

    let mis_sc = dir.path().join("mismatch.safetensors");
    let good_l22 = build_sql_spec_fixture().activations[&LayerIndex::new(22)].clone();
    let bad_res = vec![vec![0.5; 16]; good_l22.len()];
    write_f64_row_matrices_sidecar(
        &mis_sc,
        &BTreeMap::from([
            ("activations.22".to_string(), good_l22.as_slice()),
            ("residuals.22".to_string(), bad_res.as_slice()),
        ]),
    )
    .unwrap();
    let mut mis_spec = build_sql_spec_fixture();
    mis_spec.activations_safetensors = Some(PathBuf::from("mismatch.safetensors"));
    mis_spec.activations.clear();
    mis_spec.residuals = None;
    let mis_in = dir.path().join("mis_in.json");
    std::fs::write(&mis_in, serde_json::to_string(&mis_spec).unwrap()).unwrap();
    assert!(compile_cartridge(
        &mis_in,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &dir.path().join("unused2.json"),
    )
    .is_err());
}
