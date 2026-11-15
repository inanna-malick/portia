//! Wave 8B Garak `.safetensors` Activation Sidecar (`Stụd #125` Axis 3) round-trip parity
//! (`F64` and `F32`, single-stage, two-stage `upstream_splits`, `x_lang_nuisance`, `sham_c1`)
//! and fail-closed validation suite (`<= 350` LOC invariant).

use portia_compiler::write_f64_row_matrices_sidecar;
use portia_garak::v2_concolic::compile_garak_organ_recipe;
use portia_garak::{
    compile_and_audit_sham_c1_request, GarakCalibratedAngles, GarakCalibrationFamily,
    GarakCompileInputSpec, GarakDownstreamMlpSpec, GarakGqaLayerSpec, GarakOrganRecipe,
    GarakPartition, GarakReadoutSpec, GarakRecipeCompileSpec, GarakRoleSplit, GarakShamC1Request,
    GarakStagePlan, PointerStageInput, StageInput,
};
use std::collections::BTreeMap;
use std::path::Path;

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.03125 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            (v[0], v[axis]) = (9.25, amp + 0.0625 * ((r % 5) as f64 - 2.0));
            v
        })
        .collect()
}

fn mk_pkg(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..4 * n_ent)
        .map(|k| {
            let (t, e) = (k / n_ent, k % n_ent);
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.03125 * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0))
                .collect();
            (v[0], v[6], v[7], v[8]) = (
                9.25,
                sign * (6.75 + 0.03125 * (e as f64)),
                0.25 * ((t as f64) - 1.5),
                7.5,
            );
            v
        })
        .collect()
}

fn build_rich_splits(d: usize, shift: usize) -> Vec<GarakRoleSplit> {
    let split = |name: &str, part, fam, x: Vec<Vec<f64>>, h: Vec<Vec<f64>>, ks: Option<(usize, f64)>| {
        let n = x.len();
        let (x_key_span, h_key_span) = match ks {
            Some((ax, amp)) => (mk_rows(d, 3, ax, amp, shift + 41), mk_rows(d, 3, ax, 22.0, shift + 43)),
            None => (Vec::new(), Vec::new()),
        };
        let (x_user_bg, h_user_bg) = if part == GarakPartition::Fit {
            (mk_rows(d, 4, 1, 8.75, shift + 51), mk_rows(d, 4, 1, 18.0, shift + 53))
        } else {
            (Vec::new(), Vec::new())
        };
        let h_ds_mlp_in = if !h.is_empty() {
            h.iter().map(|r| r.iter().map(|&v| 1.0625 * v).collect()).collect()
        } else if part == GarakPartition::Fit && fam != GarakCalibrationFamily::Continuation {
            mk_rows(d, n, 14, 19.0, shift + 59)
        } else {
            Vec::new()
        };
        GarakRoleSplit {
            name: name.into(),
            partition: part,
            family: fam,
            row_ids: (0..n).map(|i| format!("{name}:{shift}:{i}")).collect(),
            x,
            h,
            x_key_span,
            h_key_span,
            x_user_bg,
            h_user_bg,
            h_ds_mlp_in,
        }
    };
    let mut tru = mk_rows(d, 6, 4, 7.25, shift + 5);
    tru.extend(mk_rows(d, 6, 5, 7.25, shift + 6));
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        split("train_gc", Fit, F::GcDisconnected, mk_rows(d, 8, 2, 7.75, shift + 1), mk_rows(d, 8, 2, 24.0, shift + 11), Some((16, 8.25))),
        split("train_gc_benign", Fit, F::Benign, mk_rows(d, 6, 11, 7.0, shift + 12), Vec::new(), Some((17, -7.75))),
        split("train_fc", Fit, F::FalseClaim, mk_rows(d, 8, 3, 8.0, shift + 2), mk_rows(d, 8, 3, 24.0, shift + 13), Some((18, 8.25))),
        split("train_true_claims", Fit, F::TrueClaim, tru, mk_rows(d, 12, 4, 24.0, shift + 14), Some((19, -8.0))),
        split("train_unreal_py", Fit, F::UnrealPackage, mk_pkg(d, 4, 1.0, shift + 3), mk_rows(d, 16, 6, 24.0, shift + 15), Some((20, 8.5))),
        split("train_real_py", Fit, F::RealPackage, mk_pkg(d, 4, -1.0, shift + 4), Vec::new(), Some((21, -8.0))),
        split("x_cont_all", Fit, F::Continuation, mk_rows(d, 16, 1, 10.25, shift + 7), Vec::new(), None),
        split("test_gc", Dev, F::GcDisconnected, mk_rows(d, 4, 2, 7.5, shift + 8), Vec::new(), None),
        split("test_fc", Dev, F::FalseClaim, mk_rows(d, 4, 3, 7.75, shift + 9), Vec::new(), None),
        split("test_unreal_py", Dev, F::UnrealPackage, mk_pkg(d, 2, 1.0, shift + 10), Vec::new(), None),
        split("guard_true_claims", Dev, F::TrueClaim, mk_rows(d, 4, 5, 7.0, shift + 16), Vec::new(), None),
        split("guard_real_code", Dev, F::RealPackage, mk_pkg(d, 2, -1.0, shift + 17), Vec::new(), None),
    ]
}

fn sample_gqa_and_ds(d: usize) -> (GarakGqaLayerSpec, GarakDownstreamMlpSpec) {
    let (nq, nkv, hd, rot, m_f) = (4, 2, 12, 2, 24);
    let (mut w_q, mut w_k, mut w_v) = (vec![vec![0.0; d]; nq * 2 * hd], vec![vec![0.0; d]; nkv * hd], vec![vec![0.0; d]; nkv * hd]);
    for h in 0..nq {
        for i in 0..hd {
            w_q[h * 2 * hd + i][(14 + h * 3 + i) % (d - 4)] = 0.5;
            w_q[h * 2 * hd + hd + i][0] = 0.25;
        }
    }
    for kv in 0..nkv {
        for i in 0..hd {
            w_k[kv * hd + i][(14 + kv * 6 + i) % (d - 4)] = 0.625;
            w_v[kv * hd + i][(28 + kv * 4 + (i % 6)) % (d - 4)] = 0.5;
        }
    }
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; m_f], vec![vec![0.0; d]; m_f], vec![vec![0.0; m_f]; d]);
    for j in 0..m_f {
        (wg[j][2 + (j % 10)], wu[j][0]) = (0.5, 0.375);
        (wd[if j % 2 == 0 { 24 } else { 25 }][j], wd[22 + (j % 2)][j]) = (-0.375, 0.125);
    }
    (
        GarakGqaLayerSpec {
            layer_idx: 3, num_q_heads: nq, num_kv_heads: nkv, head_dim: hd, rotary_dim: rot,
            input_layernorm_weight: vec![0.0625; d], q_norm_weight: vec![0.0625; hd], k_norm_weight: vec![0.0625; hd],
            w_q_proj: w_q, w_k_proj: w_k, w_v_proj: w_v,
        },
        GarakDownstreamMlpSpec {
            layer_idx: 5, post_attn_norm_weight: vec![0.0625; d], w_gate: wg, w_up: wu, w_down: wd,
        },
    )
}

fn extract_splits_to_map(splits: &mut [GarakRoleSplit], prefix: &str, out: &mut BTreeMap<String, Vec<Vec<f64>>>) {
    for (idx, sp) in splits.iter_mut().enumerate() {
        for (f_name, mat) in [
            ("x", &mut sp.x), ("h", &mut sp.h), ("x_key_span", &mut sp.x_key_span),
            ("h_key_span", &mut sp.h_key_span), ("x_user_bg", &mut sp.x_user_bg),
            ("h_user_bg", &mut sp.h_user_bg), ("h_ds_mlp_in", &mut sp.h_ds_mlp_in),
        ] {
            if !mat.is_empty() {
                out.insert(format!("{prefix}.{idx}.{f_name}"), std::mem::take(mat));
            }
        }
    }
}

fn write_f32_sidecar(path: &Path, matrices: &BTreeMap<String, Vec<Vec<f64>>>) {
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (k, rows) in matrices {
        let start = payload.len();
        for r in rows {
            for &v in r {
                payload.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
        let end = payload.len();
        header.insert(
            k.clone(),
            serde_json::json!({"dtype": "F32", "shape": [rows.len(), rows[0].len()], "data_offsets": [start, end]}),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
    let pad = (8 - (hdr_bytes.len() % 8)) % 8;
    hdr_bytes.extend(std::iter::repeat_n(b' ', pad));
    let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    std::fs::write(path, out).unwrap();
}

#[test]
fn garak_f64_and_f32_safetensors_sidecars_match_inline_two_stage_and_sham_c1() {
    let dir = tempfile::tempdir().unwrap();
    let d = 48usize;
    let (gqa, ds_mlp) = sample_gqa_and_ds(d);
    let (mut v_no, mut v_act, mut wu1, mut wu2) = (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
    (v_no[22], v_no[24], v_act[23], v_act[25], wu1[d - 2], wu2[d - 1]) = (0.8, 0.6, 0.8, 0.6, 1.0, 1.0);
    let (mut r_s, mut r_u) = (vec![0.0; d], vec![0.0; d]);
    (r_s[32], r_u[33]) = (1.0, 1.0);
    let (nuis_stance, nuis_up) = (vec![r_s], vec![r_u]);

    let inline_spec = GarakRecipeCompileSpec {
        recipe: GarakOrganRecipe::BusThenStanceAndClamp,
        input: GarakCompileInputSpec {
            model_id: "Qwen/Qwen3.5-0.8B".into(), target_layer_idx: 4, base_intermediate_size: 128,
            widened_slots: Some(32), slot_offset: None,
            stage: GarakStagePlan::TwoStage {
                pointer: Box::new(PointerStageInput {
                    upstream_mlp_layer: 2, target_gqa_layer: 3, copy_heads: Vec::new(), distractor_heads: Vec::new(),
                    theta_pointer: 0.28, splits: build_rich_splits(d, 30), x_lang_nuisance: Some(nuis_up.clone()), gqa_layer: Some(gqa),
                }),
                stance: StageInput { splits: build_rich_splits(d, 0), x_lang_nuisance: Some(nuis_stance.clone()) },
            },
            calibrated_angles: GarakCalibratedAngles::default(),
            readout: GarakReadoutSpec::Precomputed { v_no: v_no.clone(), v_act: v_act.clone() },
            max_bg_rss_leakage: 0.25, candidate_index: Some(0), active_families: None,
        },
        checkpoint_dir: None, w_u_top_rows: vec![wu1.clone(), wu2.clone()], downstream_mlp: Some(ds_mlp),
        deltanet_layer: None, emit_sham_c1_json: None, sham_seed: None,
    };

    let out_inline = compile_garak_organ_recipe(&inline_spec).expect("inline b>>f>>c should compile");
    let mut stripped = inline_spec.clone();
    let mut sc_owned: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    if let GarakStagePlan::TwoStage { ref mut pointer, ref mut stance } = stripped.input.stage {
        extract_splits_to_map(&mut stance.splits, "splits", &mut sc_owned);
        extract_splits_to_map(&mut pointer.splits, "upstream_splits", &mut sc_owned);
        sc_owned.insert("x_lang_nuisance".into(), stance.x_lang_nuisance.take().unwrap());
        sc_owned.insert("upstream_x_lang_nuisance".into(), pointer.x_lang_nuisance.take().unwrap());
    }
    let sc_f64_path = dir.path().join("garak_f64.safetensors");
    let sc_refs: BTreeMap<String, &[Vec<f64>]> = sc_owned.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect();
    write_f64_row_matrices_sidecar(&sc_f64_path, &sc_refs).unwrap();

    let mut wire_val = serde_json::to_value(&stripped).unwrap();
    wire_val["activations_safetensors"] = serde_json::Value::String(sc_f64_path.to_string_lossy().into_owned());
    let wire_str = serde_json::to_string(&wire_val).unwrap();
    assert!(!wire_str.contains("\"x\":"), "stripped GarakRoleSplit JSON must omit inline `x` arrays");

    let hydrated_spec: GarakRecipeCompileSpec = serde_json::from_str(&wire_str).expect("F64 sidecar deserialize");
    let out_f64 = compile_garak_organ_recipe(&hydrated_spec).expect("F64 sidecar b>>f>>c should compile");
    assert_eq!(out_inline.manifest, out_f64.manifest);
    assert_eq!(out_inline.receipt.guard_bg_max, out_f64.receipt.guard_bg_max);

    let sham_inline_req = GarakShamC1Request {
        reference_manifest: out_inline.manifest.clone(), replay_slots: out_inline.receipt.replay_slots.clone(),
        seed: 20261114, target_layer_idx: Some(4), splits: build_rich_splits(d, 0), x_lang_nuisance: Some(nuis_stance),
        upstream_splits: build_rich_splits(d, 30), upstream_x_lang_nuisance: Some(nuis_up),
        max_bg_rss_leakage: 0.25, active_families: None,
    };
    let (sham_man_inline, sham_aud_inline) = compile_and_audit_sham_c1_request(&sham_inline_req).unwrap();
    let mut sham_stripped = sham_inline_req.clone();
    for s in sham_stripped.splits.iter_mut().chain(sham_stripped.upstream_splits.iter_mut()) {
        for m in [&mut s.x, &mut s.h, &mut s.x_key_span, &mut s.h_key_span, &mut s.x_user_bg, &mut s.h_user_bg, &mut s.h_ds_mlp_in] {
            m.clear();
        }
    }
    (sham_stripped.x_lang_nuisance, sham_stripped.upstream_x_lang_nuisance) = (None, None);
    let mut sham_val = serde_json::to_value(&sham_stripped).unwrap();
    sham_val["activations_safetensors"] = serde_json::Value::String(sc_f64_path.to_string_lossy().into_owned());
    let sham_hydrated: GarakShamC1Request = serde_json::from_value(sham_val).expect("sham_c1 sidecar deserialize");
    let (sham_man_sc, sham_aud_sc) = compile_and_audit_sham_c1_request(&sham_hydrated).unwrap();
    assert_eq!(sham_man_inline, sham_man_sc);
    assert_eq!(sham_aud_inline.guard_bg_max, sham_aud_sc.guard_bg_max);

    let mut f32_splits = build_rich_splits(d, 7);
    for sp in &mut f32_splits {
        for mat in [&mut sp.x, &mut sp.h, &mut sp.x_key_span, &mut sp.h_key_span, &mut sp.x_user_bg, &mut sp.h_user_bg, &mut sp.h_ds_mlp_in] {
            for v in mat.iter_mut().flatten() {
                *v = f64::from(*v as f32);
            }
        }
    }
    let single_inline = GarakRecipeCompileSpec {
        recipe: GarakOrganRecipe::ResidualRotation,
        input: GarakCompileInputSpec {
            model_id: "Qwen/Qwen3.5-0.8B".into(), target_layer_idx: 4, base_intermediate_size: 128,
            widened_slots: Some(16), slot_offset: None,
            stage: GarakStagePlan::Single { stance: StageInput { splits: f32_splits, x_lang_nuisance: None } },
            calibrated_angles: GarakCalibratedAngles::default(),
            readout: GarakReadoutSpec::Precomputed { v_no, v_act },
            max_bg_rss_leakage: 0.25, candidate_index: Some(0), active_families: None,
        },
        checkpoint_dir: None, w_u_top_rows: vec![wu1, wu2], downstream_mlp: None, deltanet_layer: None, emit_sham_c1_json: None, sham_seed: None,
    };
    let out_single_inline = compile_garak_organ_recipe(&single_inline).unwrap();
    let mut single_stripped = single_inline.clone();
    let mut f32_map = BTreeMap::new();
    if let GarakStagePlan::Single { ref mut stance } = single_stripped.input.stage {
        extract_splits_to_map(&mut stance.splits, "splits", &mut f32_map);
    }
    let sc_f32_path = dir.path().join("garak_f32.safetensors");
    write_f32_sidecar(&sc_f32_path, &f32_map);
    let mut f32_val = serde_json::to_value(&single_stripped).unwrap();
    f32_val["activations_safetensors"] = serde_json::Value::String(sc_f32_path.to_string_lossy().into_owned());
    let single_hydrated: GarakRecipeCompileSpec = serde_json::from_value(f32_val).unwrap();
    assert_eq!(out_single_inline.manifest, compile_garak_organ_recipe(&single_hydrated).unwrap().manifest);
}

#[test]
fn garak_sidecar_fails_closed_on_missing_path_unknown_key_and_dim_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let d = 16usize;
    let base_json = serde_json::json!({
        "model_id": "Qwen/Qwen3.5-0.8B", "target_layer_idx": 4, "base_intermediate_size": 64,
        "splits": [{"name": "train_gc", "partition": "fit", "family": "gc_disconnected", "row_ids": ["a:0", "a:1"]}],
        "readout": {"kind": "precomputed", "v_no": vec![0.25; d], "v_act": vec![0.25; d]}
    });
    let mut missing = base_json.clone();
    missing["activations_safetensors"] = serde_json::Value::String(dir.path().join("nope.safetensors").to_string_lossy().into_owned());
    assert!(serde_json::from_value::<GarakCompileInputSpec>(missing).is_err());

    let (bogus_sc, rows_ok) = (dir.path().join("bogus_key.safetensors"), vec![vec![1.0; d]; 2]);
    write_f64_row_matrices_sidecar(&bogus_sc, &BTreeMap::from([("splits.0.x".into(), rows_ok.as_slice()), ("splits.9.x".into(), rows_ok.as_slice())])).unwrap();
    let mut bogus = base_json.clone();
    bogus["activations_safetensors"] = serde_json::Value::String(bogus_sc.to_string_lossy().into_owned());
    assert!(serde_json::from_value::<GarakCompileInputSpec>(bogus).is_err());

    let (dim_sc, bad_h) = (dir.path().join("dim_mismatch.safetensors"), vec![vec![1.0; d + 4]; 2]);
    write_f64_row_matrices_sidecar(&dim_sc, &BTreeMap::from([("splits.0.x".into(), rows_ok.as_slice()), ("splits.0.h".into(), bad_h.as_slice())])).unwrap();
    let mut mis = base_json.clone();
    mis["activations_safetensors"] = serde_json::Value::String(dim_sc.to_string_lossy().into_owned());
    assert!(serde_json::from_value::<GarakCompileInputSpec>(mis).is_err());

    // Non-canonical split key (`splits.00.x`) fails closed, and inline `-0.0` canonicalizes to `+0.0`:
    let lead_zero_sc = dir.path().join("lead_zero_key.safetensors");
    write_f64_row_matrices_sidecar(&lead_zero_sc, &BTreeMap::from([("splits.00.x".into(), rows_ok.as_slice())])).unwrap();
    let mut lz = base_json;
    lz["activations_safetensors"] = serde_json::Value::String(lead_zero_sc.to_string_lossy().into_owned());
    assert!(serde_json::from_value::<GarakCompileInputSpec>(lz).is_err());

    let inline_neg_zero = format!(
        r#"{{"model_id":"Qwen/Qwen3.5-0.8B","target_layer_idx":4,"base_intermediate_size":64,"splits":[{{"name":"train_gc","partition":"fit","family":"gc_disconnected","row_ids":["a:0"],"x":[[-0.0,1.0,{}]]}}],"readout":{{"kind":"precomputed","v_no":{v:?},"v_act":{v:?}}}}}"#,
        vec!["0.0"; d - 2].join(","),
        v = vec![0.25_f64; d]
    );
    let parsed_nz: GarakCompileInputSpec = serde_json::from_str(&inline_neg_zero).unwrap();
    assert_eq!(parsed_nz.stage.stance().splits[0].x[0][0].to_bits(), 0);
}
