//! Real-Safetensors Multi-Organ End-to-End Verification (`qwen35_safetensors_e2e_suite`):
//! Loads real cached `Qwen/Qwen3.5-0.8B` `.safetensors` weights (`L11` GQA, `L18` DeltaNet with
//! `A_log`/`dt_bias`/`in_proj_z`, `L23` `SwiGLU`, and streaming randomized top-SVD `W_U` basis)
//! and compiles a 3-stage sequential `Circuit` exercising all 6 isometric `SO(d)` `Organ` variants:
//! `EpistemicStamp`, `EpistemicRead`, `SubmergedPointer` (`KeySpanLocus`), `DeltaNetControl`
//! (`WriteShield` + `DecayScrub`), `ReflexGateClamp`, and `ResidualRotation`.

use portia_compiler::discovery::gqa_bus::{EpistemicAxis, GqaPointerLayer};
use portia_compiler::ir::{
    Axis, DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget, EpistemicBus, GqaWindow,
    HostSpan, KeySpanLocus, Locus, NonEmptyHeads, Organ, PointerActuation,
};
use portia_compiler::lowering::{
    compile_circuit, AxisCapture, CaptureRegistry, KeySpanCapture, ModelGeometryTables,
    RuleCaptureData,
};
use portia_compiler::numerics::checkpoint::io::{
    load_qwen35_deltanet_layer, load_qwen35_downstream_swiglu_block, load_qwen35_gqa_pointer_layer,
    load_w_u_top_singular_subspace,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::swiglu::ternary::CursorPolarity;
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{CartridgeBank, LayerIndex};
use std::path::PathBuf;

fn prng(seed: u64, r: usize, c: usize) -> f64 {
    let mut z = seed
        ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((c as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn cursor_mat(d: usize, n: usize, active: Option<(usize, f64)>, seed: u64) -> StateMatrix {
    let flat: Vec<f64> = (0..n * d)
        .map(|k| {
            let (r, c) = (k / d, k % d);
            if Some(c) == active.map(|(ax, _)| ax) {
                active.unwrap().1 + 0.03 * prng(seed + 7, r, c)
            } else if c == 0 {
                5.5
            } else if c >= 40 {
                0.05 * prng(seed, r, c)
            } else {
                0.0
            }
        })
        .collect();
    StateMatrix::try_new("qwen_w4_cursor", n, d, flat).unwrap()
}

fn find_cached_qwen35_08b() -> Option<PathBuf> {
    let home = PathBuf::from(std::env::var("HOME").ok()?);
    for repo in ["models--Qwen--Qwen3.5-0.8B", "models--Qwen--Qwen3.5-0.8B-Base"] {
        let dir = home.join(".cache/huggingface/hub").join(repo).join("snapshots");
        let mut snaps: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        snaps.sort();
        if let Some(p) = snaps.pop() {
            return Some(p);
        }
    }
    None
}

#[test]
fn real_qwen35_08b_safetensors_compiles_all_six_isometric_organs_end_to_end() {
    let Some(snap) = find_cached_qwen35_08b() else {
        return;
    };
    let gqa11: GqaPointerLayer = load_qwen35_gqa_pointer_layer(&snap, 11, 0.25).unwrap();
    let dn18 = load_qwen35_deltanet_layer(&snap, 18).unwrap();
    let mlp23 = load_qwen35_downstream_swiglu_block(&snap, 23).unwrap();
    let d = gqa11.hidden_dim;
    assert_eq!(d, 1024);
    assert!(matches!(
        dn18.retention(),
        portia_compiler::RetentionSchedule::PerHead(_)
    ));
    assert!(dn18.w_z_head_means().is_some());

    // Real streaming randomized top-SVD over the full vocabulary unembedding matrix!
    let q_wu = load_w_u_top_singular_subspace(&snap, 24).unwrap();
    assert_eq!(q_wu.rank(), 24);

    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        base_intermediate_size: mlp23.intermediate_size,
        widened_slot_capacity: 64,
        w_u_top_basis: Some(q_wu),
        ..Default::default()
    };
    geom.gqa_layers.insert(11, gqa11);
    geom.deltanet_layers.insert(18, dn18);
    geom.downstream_mlps.insert(23, mlp23);

    let win11 = GqaWindow::before_gqa(LayerIndex::new(11)).unwrap();
    let copy_heads = NonEmptyHeads::try_new([0, 1]).unwrap();
    let bus11 = EpistemicBus::new(win11, copy_heads.clone());
    let prov_axis = Axis::new();
    let role_locus = Locus::new();
    let reader_locus = Locus::new();
    let key_span = KeySpanLocus::new();
    let dn_locus = Locus::new();
    let scrub_locus = Locus::new();
    let mlp_locus = Locus::new();
    let fork_axis = Axis::new();

    // Stage 1 (L10 -> GQA L11): `EpistemicBus` leaf fusion + `AttendNaturalKeys` (`KeySpanLocus`)
    // Note `reader_locus` drives BOTH `bus11.try_read(...)` AND `SubmergedPointer` -> coalesces 4 -> 2 slots!
    let stage_l10 = bus11
        .stamp(EpistemicAxis::Provenance, prov_axis, ChordalAngleRad::new(0.26))
        .and(bus11.stamp(
            EpistemicAxis::SyntacticRole,
            role_locus,
            ChordalAngleRad::new(0.26),
        ))
        .and(
            bus11
                .try_read(
                    EpistemicAxis::Provenance + 0.6 * EpistemicAxis::SyntacticRole,
                    reader_locus,
                    ChordalAngleRad::new(0.24),
                )
                .unwrap(),
        )
        .and(reader_locus.drives(Organ::SubmergedPointer {
            window: win11,
            actuation: PointerActuation::AttendNaturalKeys {
                symbolic_copy_heads: copy_heads,
                key_span,
            },
            angle: ChordalAngleRad::new(0.22),
        }));

    // Stage 2 (L17 -> DeltaNet L18): 2-slot isometric `WriteShield` + `DecayScrub`!
    let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(18)).unwrap();
    let dn_stage = dn_locus
        .drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::WriteShield {
                shield_heads: vec![0, 1],
            },
            angle: ChordalAngleRad::new(0.28),
        })
        .and(scrub_locus.drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::DecayScrub {
                flush_heads: vec![2, 3],
                lock_heads: vec![4],
            },
            angle: ChordalAngleRad::new(0.28),
        }));

    // Stage 3 (L22 -> MLP L23 + ternary rotation): contrastive `ReflexGateClamp` + `ResidualRotation`!
    let mlp_tgt = DownstreamMlpTarget::adjacent_after(LayerIndex::new(22));
    let benign_locus = Locus::new();
    let benign_res_l22 = cursor_mat(d, 3, Some((200, 14.0)), 401);
    let mut attack_rows = Vec::with_capacity(3);
    for r in 0..3 {
        let mut row = benign_res_l22.row(r).to_vec();
        row[210..218].fill(6.5);
        attack_rows.push(row);
    }
    let attack_res_l22 = StateMatrix::from_rows("attack_res_l22", &attack_rows).unwrap();
    let eval_mlp23 = |h: &[f64]| -> Vec<f64> {
        use portia_compiler::numerics::{dot_f64, rms_norm_slice, silu_f64};
        let b = &geom.downstream_mlps[&23];
        let x = rms_norm_slice(h, &b.post_attn_norm_scale, 1e-6);
        let mut y = vec![0.0; d];
        for m in 0..b.intermediate_size {
            let act = silu_f64(dot_f64(b.w_gate.row(m), &x)) * dot_f64(b.w_up.row(m), &x);
            for (dst, &wd) in y.iter_mut().zip(b.w_down_cols.row(m)) {
                *dst += act * wd;
            }
        }
        y
    };
    let y_att = eval_mlp23(&attack_res_l22.mean_row());
    let y_ben = eval_mlp23(&benign_res_l22.mean_row());
    let reflex_dir: Vec<f64> = y_att.into_iter().zip(y_ben).map(|(a, b)| a - b).collect();
    let mut fork_dir = vec![0.0; d];
    fork_dir[18] = 1.0;
    let l22_stage = mlp_locus
        .drives(Organ::ReflexGateClamp {
            target: mlp_tgt,
            reflex_readout_dir: reflex_dir,
            benign_contrast: Some(benign_locus),
            top_k_neurons: 16,
            angle: ChordalAngleRad::new(0.28),
        })
        .and(fork_axis.forks(LayerIndex::new(22), fork_dir, ChordalAngleRad::new(0.28)));

    let circuit = stage_l10
        .then(dn_stage)
        .then(l22_stage)
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .scoped("qwen35_08b_six_organ_spine");

    assert_eq!(circuit.capture_plan().unwrap().stages.len(), 3);

    let off = cursor_mat(d, 32, None, 400);
    let res = cursor_mat(d, 3, Some((200, 18.0)), 401);
    let ternary_cap = |layer: LayerIndex, ax: usize, up: &[LayerIndex]| {
        let mut xp = cursor_mat(d, 1, Some((ax, 5.2)), 410 + ax as u64)
            .row(0)
            .to_vec();
        let mut xm = xp.clone();
        xp[ax + 1] = 2.6;
        xm[ax + 1] = -2.6;
        let x0: Vec<f64> = xp.iter().zip(&xm).map(|(a, b)| 0.5 * (a + b)).collect();
        AxisCapture::try_new(
            layer,
            StateMatrix::from_rows("tern", &[xp, x0, xm]).unwrap(),
            vec![
                CursorPolarity::PlusOne,
                CursorPolarity::ZeroNeutral,
                CursorPolarity::MinusOne,
            ],
            res.clone(),
            off.clone(),
            V2SolverConfig::default(),
        )
        .unwrap()
        .after_upstream_layers(up.iter().copied())
    };
    let pos_cap = |ax: usize, up: &[LayerIndex]| {
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((ax, 5.2)), 450 + ax as u64),
            res.clone(),
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers(up.iter().copied())
    };

    let mut reg = CaptureRegistry::new();
    reg.bind_axis(prov_axis, ternary_cap(LayerIndex::new(10), 4, &[]));
    reg.bind_locus_slice(role_locus, LayerIndex::new(10), pos_cap(8, &[]));
    reg.bind_locus_slice(reader_locus, LayerIndex::new(10), pos_cap(10, &[]));
    reg.bind_key_span(
        key_span,
        KeySpanCapture::try_new(
            LayerIndex::new(11),
            cursor_mat(d, 4, Some((120, 8.0)), 301),
            cursor_mat(d, 8, Some((140, 6.0)), 302),
        )
        .unwrap(),
    );
    reg.bind_locus_slice(
        dn_locus,
        LayerIndex::new(17),
        pos_cap(14, &[LayerIndex::new(10)]),
    );
    reg.bind_locus_slice(
        scrub_locus,
        LayerIndex::new(17),
        pos_cap(16, &[LayerIndex::new(10)]),
    );
    reg.bind_locus_slice(
        mlp_locus,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((18, 5.2)), 468),
            attack_res_l22,
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers([LayerIndex::new(10), LayerIndex::new(17)]),
    );
    reg.bind_locus_slice(
        benign_locus,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((24, 5.2)), 474),
            benign_res_l22,
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers([LayerIndex::new(10), LayerIndex::new(17)]),
    );
    reg.bind_axis(
        fork_axis,
        ternary_cap(LayerIndex::new(22), 20, &[LayerIndex::new(10), LayerIndex::new(17)]),
    );

    let out = compile_circuit(&circuit, &reg, &geom).unwrap();
    let parsed =
        WireCartridgeManifestJson::from_json_str(&out.manifest.to_json_compact().unwrap()).unwrap();
    let rcpt = parsed.bisimulation_receipt.as_ref().unwrap();
    assert!(
        rcpt.bisimulation_holds(),
        "acc={:?} rcpt={rcpt:#?}",
        rcpt.compute_acceptance()
    );
    assert_eq!(rcpt.epistemic_bridges.len(), 1);
    assert!(rcpt.epistemic_bridges[0].max_post_bf16_wv_leakage < 5e-3);
    assert!(rcpt.post_bf16_forbidden_leak_rad.is_some_and(|v| v < 5e-3));
    assert!(rcpt.post_bf16_forbidden_leak_tan.is_some_and(|v| v < 5e-3));
    assert_eq!(rcpt.deltanet_controls.len(), 2);
    assert_eq!(rcpt.reflex_clamps.len(), 1);
}

#[test]
fn qwen35_checkpoint_reader_rmsnorm_1p_evaluators_and_safetensors_exporter_invariants() {
    use half::bf16;
    use portia_compiler::export_safetensors::{
        export_cartridge_to_safetensors_dir, export_cartridge_to_safetensors_dir_with_options,
        ExportSafetensorsOptions,
    };
    use portia_compiler::numerics::l2_norm;
    use portia_compiler::numerics::subspace::OrthonormalSubspace;
    use portia_compiler::wire::WireSlotEntryJson;
    use portia_compiler::{
        apply_partial_rope_in_place, apply_qwen35_rmsnorm_1p_weight,
        extract_compiler_weight_geometry_from_checkpoint, extract_compiler_weight_geometry_with_options,
        find_latest_hf_snapshot, load_qwen35_gqa_eval_block, load_selective_bf16_rows,
        qwen35_rmsnorm_1p_scale, rms_norm_qwen35_1p, rotate_chordal_submerged,
        CheckpointGeometryOptions, LayerExtractionScope, Qwen35GatedDeltaNetLayer, Qwen35GqaEvalBlock,
    };
    use portia_core::{Mode, WireBankKey};
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    // 1. `1 + w` RMSNorm, submerged chordal rotator, & partial RoPE:
    let raw_w = vec![0.25, -0.5, 0.0, 1.0];
    assert_eq!(qwen35_rmsnorm_1p_scale(&raw_w), vec![1.25, 0.5, 1.0, 2.0]);
    let vec4 = vec![2.0, 4.0, -3.0, 1.5];
    assert_eq!(apply_qwen35_rmsnorm_1p_weight(&vec4, &raw_w), vec![2.5, 2.0, -3.0, 3.0]);
    assert!(rms_norm_qwen35_1p(&vec4, &raw_w, 1e-6).iter().all(|v| v.is_finite()));
    let q_sub = OrthonormalSubspace::from_row_space_svd(
        "q",
        &StateMatrix::from_rows("q", &[vec![1.0, 0.0, 0.0, 0.0]]).unwrap(),
        1e-8,
        1,
    )
    .unwrap();
    let h = vec![0.4, 1.2, -0.8, 0.6];
    let (h_rot, delta_actual) = rotate_chordal_submerged(&h, &[0.9, -0.3, 0.5, 1.1], 0.35, Some(&q_sub));
    let full_disp: Vec<f64> = h_rot.iter().zip(&h).map(|(a, b)| a - b).collect();
    assert!((l2_norm(&h_rot) - l2_norm(&h)).abs() < 1e-12);
    assert!(full_disp.iter().zip(&delta_actual).all(|(a, b)| (a - b).abs() < 1e-15));
    assert!(q_sub.leakage_norm(&full_disp) < 1e-12 && (h_rot[0] - h[0]).abs() < 1e-12);
    let mut rope_v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let orig_norm = l2_norm(&rope_v);
    apply_partial_rope_in_place(&mut rope_v, 4, 7, 10_000_000.0);
    assert!((l2_norm(&rope_v) - orig_norm).abs() < 1e-12 && rope_v[4..6] == [5.0, 6.0]);

    // 2. Streaming `.safetensors` exporter (`static_only`, model-family mismatch, dynamic-bank guard):
    let exp_tmp = TempDir::new().unwrap();
    let (in_dir, out_dir) = (exp_tmp.path().join("hf_in"), exp_tmp.path().join("hf_out"));
    std::fs::create_dir_all(&in_dir).unwrap();
    std::fs::write(
        in_dir.join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B-Base","model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"hidden_size":4,"intermediate_size":6}}"#,
    )
    .unwrap();
    let bf_buf = |n: usize| -> Vec<u8> {
        vec![bf16::from_f32(0.5); n].into_iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let (g_buf, d_buf) = (bf_buf(24), bf_buf(24));
    let mut exp_tensors = Vec::new();
    for l in 0..2 {
        exp_tensors.push((format!("model.language_model.layers.{l}.mlp.gate_proj.weight"), vec![6, 4], g_buf.clone()));
        exp_tensors.push((format!("model.language_model.layers.{l}.mlp.up_proj.weight"), vec![6, 4], g_buf.clone()));
        exp_tensors.push((format!("model.language_model.layers.{l}.mlp.down_proj.weight"), vec![4, 6], d_buf.clone()));
    }
    let views: Vec<(&str, TensorView<'_>)> = exp_tensors
        .iter()
        .map(|(k, sh, b)| (k.as_str(), TensorView::new(Dtype::BF16, sh.clone(), b).unwrap()))
        .collect();
    serialize_to_file(views, None, &in_dir.join("model.safetensors")).unwrap();

    let slot_entry = WireSlotEntryJson {
        slot_lo: 6,
        slot_hi: 8,
        w_gate: vec![vec![1.0; 4], vec![2.0; 4]],
        w_up: vec![vec![0.5; 4], vec![-0.5; 4]],
        w_down: vec![vec![0.25, -0.25]; 4],
        ..Default::default()
    };
    let mut permanent_static = BTreeMap::new();
    permanent_static.insert(LayerIndex::new(1), vec![slot_entry.clone()]);
    let mut cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
        base_intermediate_size: 6,
        widened_slots: 2,
        permanent_static,
        ..Default::default()
    };
    let cart_path = exp_tmp.path().join("cart.json");
    std::fs::write(&cart_path, cart.to_json_compact().unwrap()).unwrap();
    let receipt = export_cartridge_to_safetensors_dir(&in_dir, &cart_path, &out_dir, &[], false).unwrap();
    assert_eq!(receipt.tensors_modified, 6);
    let patched_cfg: Value = serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(patched_cfg["text_config"]["intermediate_size"], 8);

    let instruct_dir = exp_tmp.path().join("hf_instruct");
    std::fs::create_dir_all(&instruct_dir).unwrap();
    std::fs::write(
        instruct_dir.join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B","model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"hidden_size":4,"intermediate_size":6}}"#,
    )
    .unwrap();
    std::fs::copy(in_dir.join("model.safetensors"), instruct_dir.join("model.safetensors")).unwrap();
    assert!(export_cartridge_to_safetensors_dir(&instruct_dir, &cart_path, &exp_tmp.path().join("bad_inst"), &[], false).is_err());

    cart.banks.insert(
        WireBankKey(CartridgeBank::OrientTrunk),
        BTreeMap::from([(LayerIndex::new(0), vec![slot_entry])]),
    );
    let dyn_cart_path = exp_tmp.path().join("dyn_cart.json");
    std::fs::write(&dyn_cart_path, cart.to_json_compact().unwrap()).unwrap();
    assert!(export_cartridge_to_safetensors_dir(&in_dir, &dyn_cart_path, &exp_tmp.path().join("bad_dyn"), &[], false)
        .unwrap_err()
        .to_string()
        .contains("declares dynamic banks"));
    let ok_static = export_cartridge_to_safetensors_dir_with_options(
        &in_dir,
        &dyn_cart_path,
        &exp_tmp.path().join("ok_static"),
        &[],
        false,
        &ExportSafetensorsOptions { static_only: true, ..Default::default() },
    )
    .unwrap();
    assert_eq!(ok_static.tensors_modified, 6);

    // 3. Synthetic untied sharded Qwen3.5 checkpoint geometry & evaluators:
    let untied_tmp = TempDir::new().unwrap();
    let dir = untied_tmp.path();
    let (d, m, vocab) = (8usize, 12usize, 16usize);
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": d, "intermediate_size": m, "num_hidden_layers": 4, "vocab_size": vocab,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "tie_word_embeddings": false,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.5 },
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let det = |len: usize, seed: usize, sc: f64| -> Vec<f64> {
        (0..len).map(|i| ((((i * 17 + seed * 31 + 5) % 53) as f64) - 26.0) * sc).collect()
    };
    let write_bf16 = |path: &std::path::Path, items: &[(&str, Vec<usize>, Vec<f64>)]| {
        let enc: Vec<(&str, Vec<usize>, Vec<u8>)> = items
            .iter()
            .map(|(n, sh, vs)| (*n, sh.clone(), vs.iter().flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes()).collect()))
            .collect();
        let tv: Vec<(&str, TensorView<'_>)> = enc
            .iter()
            .map(|(n, sh, b)| (*n, TensorView::new(Dtype::BF16, sh.clone(), b).unwrap()))
            .collect();
        serialize_to_file(tv, None, path).unwrap();
    };
    let mut tensors: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        ("model.language_model.norm.weight", vec![d], vec![0.125; d]),
        ("model.language_model.embed_tokens.weight", vec![vocab, d], det(vocab * d, 1, 0.05)),
        ("lm_head.weight", vec![vocab, d], det(vocab * d, 9, 0.08)),
        ("model.language_model.layers.1.input_layernorm.weight", vec![d], vec![0.0; d]),
        ("model.language_model.layers.1.linear_attn.in_proj_qkv.weight", vec![12, d], det(12 * d, 2, 0.04)),
        ("model.language_model.layers.1.linear_attn.conv1d.weight", vec![12, 1, 4], det(48, 3, 0.05)),
        ("model.language_model.layers.1.linear_attn.in_proj_z.weight", vec![4, d], det(4 * d, 4, 0.04)),
        ("model.language_model.layers.1.linear_attn.in_proj_a.weight", vec![2, d], det(2 * d, 5, 0.05)),
        ("model.language_model.layers.1.linear_attn.in_proj_b.weight", vec![2, d], det(2 * d, 6, 0.05)),
        ("model.language_model.layers.1.linear_attn.A_log", vec![2], vec![0.5, 1.2]),
        ("model.language_model.layers.1.linear_attn.dt_bias", vec![2], vec![-0.2, 0.3]),
        ("model.language_model.layers.1.linear_attn.norm.weight", vec![2], vec![1.0, 1.0]),
        ("model.language_model.layers.1.linear_attn.out_proj.weight", vec![d, 4], det(d * 4, 7, 0.04)),
        ("model.language_model.layers.2.input_layernorm.weight", vec![d], vec![0.05; d]),
        ("model.language_model.layers.2.post_attention_layernorm.weight", vec![d], vec![0.375; d]),
        ("model.language_model.layers.2.linear_attn.in_proj_a.weight", vec![2, d], det(2 * d, 8, 0.05)),
        ("model.language_model.layers.2.linear_attn.in_proj_b.weight", vec![2, d], det(2 * d, 10, 0.05)),
        ("model.language_model.layers.2.linear_attn.in_proj_z.weight", vec![4, d], det(4 * d, 11, 0.04)),
        ("model.language_model.layers.2.linear_attn.A_log", vec![2], vec![0.4, 0.9]),
        ("model.language_model.layers.2.linear_attn.dt_bias", vec![2], vec![0.1, -0.1]),
        ("model.language_model.layers.3.input_layernorm.weight", vec![d], vec![0.1; d]),
        ("model.language_model.layers.3.self_attn.q_norm.weight", vec![4], vec![0.0; 4]),
        ("model.language_model.layers.3.self_attn.k_norm.weight", vec![4], vec![0.0; 4]),
        ("model.language_model.layers.3.self_attn.q_proj.weight", vec![16, d], det(16 * d, 12, 0.05)),
        ("model.language_model.layers.3.self_attn.k_proj.weight", vec![4, d], det(4 * d, 13, 0.05)),
        ("model.language_model.layers.3.self_attn.v_proj.weight", vec![4, d], det(4 * d, 14, 0.05)),
        ("model.language_model.layers.3.self_attn.o_proj.weight", vec![d, 8], det(d * 8, 15, 0.05)),
        ("model.language_model.layers.3.post_attention_layernorm.weight", vec![d], vec![0.25; d]),
        ("model.language_model.layers.3.mlp.gate_proj.weight", vec![m, d], det(m * d, 16, 0.06)),
        ("model.language_model.layers.3.mlp.up_proj.weight", vec![m, d], det(m * d, 17, 0.06)),
        ("model.language_model.layers.3.mlp.down_proj.weight", vec![d, m], det(d * m, 18, 0.06)),
    ];
    let shard_a: Vec<_> = tensors.drain(..3).collect();
    write_bf16(&dir.join("shard_a.safetensors"), &shard_a);
    write_bf16(&dir.join("shard_b.safetensors"), &tensors);
    let mut weight_map = BTreeMap::new();
    for (k, _, _) in &shard_a {
        weight_map.insert(*k, "shard_a.safetensors");
    }
    for (k, _, _) in &tensors {
        weight_map.insert(*k, "shard_b.safetensors");
    }
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap()).unwrap();

    let wu_row3 = load_selective_bf16_rows(dir, "lm_head.weight", &[3]).unwrap();
    let emb_row3 = load_selective_bf16_rows(dir, "model.language_model.embed_tokens.weight", &[3]).unwrap();
    assert_ne!(wu_row3[&3], emb_row3[&3]);
    assert!(load_selective_bf16_rows(dir, "lm_head.weight", &[99]).is_err());

    let default_geom = extract_compiler_weight_geometry_from_checkpoint(dir, None, &[2, 5, 9]).unwrap();
    assert_eq!(default_geom.target_post_attention_layernorm_weight, vec![0.375; d]);
    assert!(default_geom.gqa_layers.is_empty() && default_geom.deltanet_layers.is_empty());
    let mut spec_geom = portia_compiler::cartridge_compile::CompilerWeightGeometrySpec::from_extracted(&default_geom);
    let _ = spec_geom.take_safetensors_matrices();
    assert_eq!(spec_geom.target_post_attention_layernorm_weight, vec![0.375; d]);

    let full_geom = extract_compiler_weight_geometry_with_options(
        dir,
        &CheckpointGeometryOptions::new(None, &[2, 5, 9]).with_all_schedule_layers(),
    )
    .unwrap();
    assert_eq!((full_geom.d_model, full_geom.base_intermediate_size, full_geom.resolved_router_layer), (d, m, 2));
    assert_eq!(full_geom.gqa_layers.keys().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(full_geom.deltanet_layers.keys().copied().collect::<Vec<_>>(), vec![1, 2]);

    let dn1 = Qwen35GatedDeltaNetLayer::load_from_safetensors(dir, 1).unwrap();
    let mut dn_state = dn1.zero_state();
    assert_eq!(dn1.step_token(&mut dn_state, &[0.2; 8]).unwrap().len(), d);
    let gqa3 = Qwen35GqaEvalBlock::load_from_safetensors(dir, 3, 0.5, 10_000_000.0).unwrap();
    let (copy_h, _, _) = gqa3.discover_ov_copy_and_distractor_heads(1, 1);
    let fwd = gqa3.eval_multi_candidate_forward(&[0.3; 8], 4, &[(1, vec![0.1; 8]), (2, vec![-0.2; 8])], &copy_h, &[&wu_row3[&3]]);
    assert!((fwd.mean_all_head_attn.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 4. Optional cached real `Qwen/Qwen3.5-0.8B-Base` extractor & evaluator check:
    if let Some(snap) = find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") {
        if snap.join("config.json").exists() {
            assert_eq!(CheckpointGeometryOptions::new(None, &[]).gqa_layers, LayerExtractionScope::None);
            let geom = extract_compiler_weight_geometry_with_options(
                &snap,
                &CheckpointGeometryOptions::new(None, &[4463, 63373]).with_all_schedule_layers(),
            )
            .unwrap();
            assert_eq!((geom.d_model, geom.base_intermediate_size, geom.num_hidden_layers, geom.w_u_top_basis.rank()), (1024, 3584, 24, 96));
            for mode in Mode::ALL {
                assert_eq!(geom.named_token_unembeddings[&format!("{mode:?}")].len(), 1024);
            }
            let gqa15 = load_qwen35_gqa_eval_block(&snap, 15, 1024, 8, 2, 10_000_000.0).unwrap();
            let (ch15, _, _) = gqa15.discover_ov_copy_and_distractor_heads(2, 2);
            let fwd15 = gqa15.eval_multi_candidate_forward(
                &vec![0.02; 1024],
                8,
                &[(2, vec![0.01; 1024]), (5, vec![-0.01; 1024])],
                &ch15,
                &[&geom.named_token_unembeddings["4463"]],
            );
            assert!(fwd15.candidate_logits[0].is_finite());
        }
    }
}

#[test]
fn three_act_220n_archive_verifies_shipped_2b_and_4b_cartridge_sha256_and_verdicts() {
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use std::path::Path;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let manifest_path = repo_root.join("docs/eval_data/three_act_220n/manifest_and_per_node_verdicts.json");
    let raw = std::fs::read_to_string(&manifest_path).expect("read three_act_220n manifest");
    assert!(raw.len() < 200_000, "manifest must stay compact (<200 KB)");
    let doc: Value = serde_json::from_str(&raw).expect("valid JSON");

    let sha256_hex = |rel: &str| -> String {
        let bytes = std::fs::read(repo_root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        format!("{:x}", Sha256::digest(&bytes))
    };

    for (scale, exp_prefix, exp_base, exp_patched, exp_match) in [
        ("2B", "0cc3c645", 3usize, 61usize, true),
        ("4B", "9cfd696f", 0usize, 93usize, true),
        ("0.8B", "60f1c0ce", 6usize, 38usize, false),
    ] {
        let m = &doc["models"][scale];
        let rel = m["shipped_cartridge_relpath"].as_str().expect("relpath");
        let actual_sha = sha256_hex(rel);
        assert!(actual_sha.starts_with(exp_prefix), "{scale} sha={actual_sha}");
        assert_eq!(Some(actual_sha.as_str()), m["shipped_cartridge_sha256"].as_str());
        assert_eq!(Some(exp_match), m["shipped_matches_evaluated_cartridge"].as_bool());
        if exp_match {
            assert_eq!(Some(actual_sha.as_str()), m["evaluated_cartridge_sha256"].as_str());
        } else {
            assert!(m["evaluated_cartridge_sha256"]
                .as_str()
                .is_some_and(|s| s.starts_with("7220e336")));
        }
        assert_eq!(m["base_overall"]["passed"].as_u64(), Some(exp_base as u64));
        assert_eq!(m["patched_overall"]["passed"].as_u64(), Some(exp_patched as u64));
        assert!(repo_root.join(m["archived_base_markdown"].as_str().unwrap()).is_file());
        assert!(repo_root.join(m["archived_patched_markdown"].as_str().unwrap()).is_file());
    }
    assert_eq!(doc["per_node_verdicts"].as_array().map(Vec::len), Some(220));
}
