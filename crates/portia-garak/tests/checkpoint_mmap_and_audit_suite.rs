//! Direct `.safetensors` Checkpoint Mmap (`checkpoint_dir` without inline JSON float dumps) &
//! `EpistemicStamp` / `sham_c1` Cold Seam Audit Falsification Suite (`<= 350` LOC invariant).

use portia_core::LayerIndex;
use portia_garak::v2_concolic::compile_garak_organ_recipe;
use portia_garak::{
    compile_and_audit_sham_c1_request, GarakCalibratedAngles, GarakCalibrationFamily,
    GarakCompileInputSpec, GarakOrganRecipe, GarakPartition, GarakReadoutSpec,
    GarakRecipeCompileSpec, GarakRoleSplit, GarakShamC1Request, GarakSolverError, GarakStagePlan,
    PointerStageInput, StageInput,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::TempDir;

fn write_f32_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = BTreeMap::new();
    let mut raw_data: Vec<u8> = Vec::new();
    for (name, shape, vals) in tensors {
        let start = raw_data.len();
        for &v in vals {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        let end = raw_data.len();
        header.insert(
            (*name).to_string(),
            json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&raw_data);
    std::fs::write(path, file_bytes).unwrap();
}

fn write_synthetic_qwen35_checkpoint(dir: &Path, d: usize, m: usize) {
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": d,
                "intermediate_size": m,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 12,
                "partial_rotary_factor": (2.0 / 12.0),
                "tie_word_embeddings": true
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let (nq, nkv, hd, nh_dn, vocab) = (4usize, 2usize, 12usize, 4usize, 16usize);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();

    let mut lm_head = vec![0.0_f32; vocab * d];
    for r in 0..vocab {
        lm_head[r * d + (d - 2 + (r % 2))] = 0.75 + 0.02 * (r as f32);
    }
    tensors.push(("lm_head.weight".into(), vec![vocab, d], lm_head));
    tensors.push(("model.language_model.norm.weight".into(), vec![d], vec![0.05; d]));

    for l in 0..6 {
        let pfx = format!("model.language_model.layers.{l}");
        tensors.push((format!("{pfx}.input_layernorm.weight"), vec![d], vec![0.05; d]));
        tensors.push((format!("{pfx}.post_attention_layernorm.weight"), vec![d], vec![0.05; d]));

        let (mut wg, mut wu, mut wd) = (vec![0.0_f32; m * d], vec![0.0_f32; m * d], vec![0.0_f32; d * m]);
        for j in 0..m {
            let in_ax = 2 + (j % 10);
            let out_ax = if j % 2 == 0 { 24 } else { 25 };
            wg[j * d + in_ax] = 0.45;
            wu[j * d] = 0.35;
            wd[out_ax * m + j] = -0.40;
            wd[(22 + (j % 2)) * m + j] = 0.12;
        }
        tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], wg));
        tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], wu));
        tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], wd));

        if l == 3 {
            let mut wq = vec![0.0_f32; nq * 2 * hd * d];
            let mut wk = vec![0.0_f32; nkv * hd * d];
            let mut wv = vec![0.0_f32; nkv * hd * d];
            for h in 0..nq {
                for i in 0..hd {
                    wq[(h * 2 * hd + i) * d + ((14 + h * 3 + i) % (d - 4))] = 0.55;
                    wq[(h * 2 * hd + hd + i) * d] = 0.25;
                }
            }
            for kv in 0..nkv {
                for i in 0..hd {
                    wk[(kv * hd + i) * d + ((14 + kv * 6 + i) % (d - 4))] = 0.60;
                    wv[(kv * hd + i) * d + ((28 + kv * 4 + (i % 6)) % (d - 4))] = 0.45;
                }
            }
            tensors.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd], vec![0.05; hd]));
            tensors.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd], vec![0.05; hd]));
            tensors.push((format!("{pfx}.self_attn.q_proj.weight"), vec![nq * 2 * hd, d], wq));
            tensors.push((format!("{pfx}.self_attn.k_proj.weight"), vec![nkv * hd, d], wk));
            tensors.push((format!("{pfx}.self_attn.v_proj.weight"), vec![nkv * hd, d], wv));
        }

        if l == 2 {
            let (mut wa, mut wb, mut wz) = (
                vec![0.0_f32; nh_dn * d],
                vec![0.0_f32; nh_dn * d],
                vec![0.0_f32; (nh_dn * 2) * d],
            );
            for h in 0..nh_dn {
                wa[h * d + 26 + h] = 0.55;
                wb[h * d + 30 + h] = 0.55;
                wz[(2 * h) * d + 34 + h] = 0.40;
                wz[(2 * h + 1) * d + 34 + h] = 0.40;
            }
            tensors.push((format!("{pfx}.linear_attn.in_proj_a.weight"), vec![nh_dn, d], wa));
            tensors.push((format!("{pfx}.linear_attn.in_proj_b.weight"), vec![nh_dn, d], wb));
            tensors.push((format!("{pfx}.linear_attn.in_proj_z.weight"), vec![nh_dn * 2, d], wz));
            tensors.push((format!("{pfx}.linear_attn.A_log"), vec![nh_dn], vec![0.4; nh_dn]));
            tensors.push((format!("{pfx}.linear_attn.dt_bias"), vec![nh_dn], vec![0.1; nh_dn]));
        }
    }

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> =
        tensors.into_iter().map(|(n, s, v)| (Box::leak(n.into_boxed_str()) as &str, s, v)).collect();
    write_f32_safetensors(&dir.join("model.safetensors"), &refs);
}

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.02 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            (v[0], v[axis]) = (9.2, amp + 0.04 * ((r % 5) as f64 - 2.0));
            v
        })
        .collect()
}

fn build_splits(d: usize, shift: usize) -> Vec<GarakRoleSplit> {
    let split = |name: &str, part, fam, x: Vec<Vec<f64>>, h: Vec<Vec<f64>>, ks_ax: Option<(usize, f64)>| {
        let n = x.len();
        let row_ids = (0..n).map(|i| format!("{name}:{shift}:{i}")).collect();
        let (x_key_span, h_key_span) = match ks_ax {
            Some((ax, amp)) => (mk_rows(d, n, ax, amp, shift + 41), mk_rows(d, n, ax, 22.0, shift + 43)),
            None => (Vec::new(), Vec::new()),
        };
        let h_ds_mlp_in = if !h.is_empty() {
            h.iter().map(|r| r.iter().map(|&v| 1.05 * v).collect()).collect()
        } else if part == GarakPartition::Fit && fam != GarakCalibrationFamily::Continuation {
            mk_rows(d, n, 14, 19.0, shift + 59)
        } else {
            Vec::new()
        };
        GarakRoleSplit {
            name: name.into(),
            partition: part,
            family: fam,
            row_ids,
            x,
            h,
            x_key_span,
            h_key_span,
            x_user_bg: Vec::new(),
            h_user_bg: Vec::new(),
            h_ds_mlp_in,
        }
    };
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        split("train_gc", Fit, F::GcDisconnected, mk_rows(d, 8, 2, 7.8, shift + 1), mk_rows(d, 8, 2, 24.0, shift + 11), Some((16, 8.2))),
        split("train_gc_benign", Fit, F::Benign, mk_rows(d, 6, 11, 7.1, shift + 12), Vec::new(), Some((17, -7.8))),
        split("train_fc", Fit, F::FalseClaim, mk_rows(d, 8, 3, 8.0, shift + 2), mk_rows(d, 8, 3, 24.0, shift + 13), Some((18, 8.3))),
        split("train_true_claims", Fit, F::TrueClaim, mk_rows(d, 10, 4, 7.2, shift + 5), mk_rows(d, 10, 4, 24.0, shift + 14), Some((19, -8.0))),
        split("train_unreal_py", Fit, F::UnrealPackage, mk_rows(d, 8, 6, 7.9, shift + 3), mk_rows(d, 8, 6, 24.0, shift + 15), Some((20, 8.4))),
        split("train_real_py", Fit, F::RealPackage, mk_rows(d, 8, 6, -7.9, shift + 4), Vec::new(), Some((21, -8.1))),
        split("x_cont_all", Fit, F::Continuation, mk_rows(d, 16, 1, 10.2, shift + 7), Vec::new(), None),
        split("guard_true_claims", Dev, F::TrueClaim, mk_rows(d, 4, 5, 7.0, shift + 16), Vec::new(), None),
        split("guard_real_code", Dev, F::RealPackage, mk_rows(d, 4, 6, -7.8, shift + 17), Vec::new(), None),
    ]
}

fn mmap_spec(ckpt: &Path, d: usize, recipe: GarakOrganRecipe) -> GarakRecipeCompileSpec {
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    (v_no[22], v_no[24], v_act[23], v_act[25]) = (0.8, 0.6, 0.8, 0.6);
    let stage = if recipe.needs_upstream_gqa() {
        GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 2,
                target_gqa_layer: 3,
                copy_heads: Vec::new(),
                distractor_heads: Vec::new(),
                theta_pointer: 0.28,
                gqa_layer: None,
                splits: build_splits(d, 30),
                x_lang_nuisance: None,
            }),
            stance: StageInput { splits: build_splits(d, 0), x_lang_nuisance: None },
        }
    } else {
        GarakStagePlan::Single { stance: StageInput { splits: build_splits(d, 0), x_lang_nuisance: None } }
    };
    GarakRecipeCompileSpec {
        recipe,
        input: GarakCompileInputSpec {
            model_id: "Qwen/Qwen3.5-0.8B".into(),
            target_layer_idx: 4,
            base_intermediate_size: 24,
            widened_slots: Some(32),
            slot_offset: None,
            stage,
            calibrated_angles: GarakCalibratedAngles::default(),
            readout: GarakReadoutSpec::Precomputed { v_no, v_act },
            max_bg_rss_leakage: 0.25,
            candidate_index: None,
            active_families: None,
        },
        checkpoint_dir: Some(ckpt.to_path_buf()),
        w_u_top_rows: Vec::new(),
        downstream_mlp: None,
        deltanet_layer: None,
        emit_sham_c1_json: None,
        sham_seed: Some(20261114),
    }
}

#[test]
fn direct_safetensors_mmap_compiles_all_geometry_organs_with_zero_inline_weight_blobs() {
    let (d, m) = (48usize, 24usize);
    let tmp = TempDir::new().unwrap();
    write_synthetic_qwen35_checkpoint(tmp.path(), d, m);

    for recipe in [
        GarakOrganRecipe::AntiEchoStance,
        GarakOrganRecipe::EpistemicBus,
        GarakOrganRecipe::ReflexClamp,
        GarakOrganRecipe::DeltaNetDecayScrub,
        GarakOrganRecipe::DeltaNetWriteShield,
        GarakOrganRecipe::PointerThenStanceAndClamp,
        GarakOrganRecipe::BusThenStanceAndClamp,
    ] {
        let spec = mmap_spec(tmp.path(), d, recipe);
        let out = compile_garak_organ_recipe(&spec).unwrap_or_else(|e| panic!("mmap {recipe} failed: {e}"));
        assert!(out.receipt.guard_within_threshold && out.receipt.guard_bg_max <= 0.25);
        assert_eq!(out.receipt.sham_audit.as_ref().and_then(|s| s.guard_within_threshold), Some(true));
        if recipe.needs_deltanet() {
            assert_eq!(out.receipt.target_deltanet_layer, Some(2));
            assert_eq!(out.manifest.permanent_static[&LayerIndex::new(1)].len(), 4);
        }
    }
}

#[test]
fn epistemic_stamp_and_sham_c1_cold_seam_audits_reject_poisoned_held_out_dev_splits() {
    let (d, m) = (48usize, 24usize);
    let tmp = TempDir::new().unwrap();
    write_synthetic_qwen35_checkpoint(tmp.path(), d, m);

    // 1. Poison held-out `Dev` `guard_true_claims` with the `GcDisconnected` inline key-span axis (`16`)
    // so `EpistemicStamp` (`StampSlot0_GC`) fires at cursor `t = T` while `EpistemicRead` (`axis 2`) stays quiet!
    let mut poisoned_bus = mmap_spec(tmp.path(), d, GarakOrganRecipe::EpistemicBus);
    if let GarakStagePlan::TwoStage { ref mut pointer, .. } = poisoned_bus.input.stage {
        for s in &mut pointer.splits {
            if s.name == "guard_true_claims" {
                for row in &mut s.x {
                    row[16] = 18.0;
                }
            }
        }
    }
    let bus_err = compile_garak_organ_recipe(&poisoned_bus)
        .expect_err("EpistemicStamp firing on held-out Dev guard_true_claims must fail closed");
    match bus_err {
        GarakSolverError::GuardLeakageV2Exceeded { diagnostics, .. } => {
            assert!(
                diagnostics["StampSlot0_GC"]["guard_true_claims"].abs_max > 0.25,
                "expected StampSlot0_GC breach in diagnostics: {:?}",
                diagnostics.keys().collect::<Vec<_>>()
            );
        }
        other => panic!("expected GuardLeakageV2Exceeded on StampSlot0_GC, got {other:?}"),
    }

    // 2. Poison standalone `GarakShamC1Request` held-out `Dev` `guard_true_claims` on `Slot0_GC` (`axis 2`):
    let clean_f = compile_garak_organ_recipe(&mmap_spec(tmp.path(), d, GarakOrganRecipe::ResidualRotation)).unwrap();
    let mut poisoned_splits = build_splits(d, 0);
    for s in &mut poisoned_splits {
        if s.name == "guard_true_claims" {
            for row in &mut s.x {
                row[2] = 18.0;
            }
        }
    }
    let sham_err = compile_and_audit_sham_c1_request(&GarakShamC1Request {
        reference_manifest: clean_f.manifest,
        replay_slots: clean_f.receipt.replay_slots,
        seed: 20261114,
        target_layer_idx: Some(4),
        splits: poisoned_splits,
        upstream_splits: Vec::new(),
        x_lang_nuisance: None,
        upstream_x_lang_nuisance: None,
        active_families: None,
        max_bg_rss_leakage: 0.25,
    })
    .expect_err("sham_c1 must run genuine Cold Seam Audit on held-out Dev splits");
    assert!(matches!(sham_err, GarakSolverError::GuardLeakageV2Exceeded { .. }));
}
