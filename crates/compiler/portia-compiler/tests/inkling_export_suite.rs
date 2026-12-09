use half::bf16;
use portia_compiler_inkling::{
    InklingExportGeometry, InklingExportOptions, D1AlcoveOptions, D1AlcoveSelection, D1AlcoveReadout,
    build_inkling_export_plan, compile_exo_isa_vocab_patches_multidepth,
    compile_inkling_from_d1_bundle, compile_l23_geodesic_copy_head_antitilt,
    compile_quiet_alcoves_from_d1_bundle, compile_static_moe_router_row,
    compile_upstream_quiet_alcoves, d1_visit_step_to_site_and_disposition,
    evaluate_exo_isa_unembed_lgo_cv, extract_inkling_skeleton, probe_h_final_channel_separability,
    project_embed_to_modula_sphere, project_unembed_to_unit_sphere, unweighted_rms_norm,
    AlcoveHabitatPolicy, CorePassRegime, D1AnchorRecord, D1BundleCompileOptions,
    FullStackSiteDisposition, HydratedInklingSkeleton, HydratedLabStatesBundle, IsaDepthBucket,
    L23CopyHeadAntitiltOptions, MultiDepthVocabMetadata, QuietAlcoveObligation,
    RouterSlotDisposition, SparseVocabTable, StaticRouterOptions, VerifiedQuietAlcove,
    VocabIsaCompileOptions, INKLING_RMS_EPS, PASS_SCALE_READOUT_P3,
};

use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};

use portia_core::exo::{
    D1AnchorKind, ExoAnchorKind, ExoChannel, ExoRoleEnvelope, RepoSlug, TrajectoryRole,
    INKLING_UNPADDED_VOCAB_SIZE, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL,
};
use portia_core::{
    AnchorId, AnchorParent, CartridgeBank, ExoRoleStance, LayerIndex, LoopSiteCoord, TokenOffset,
    VisitIndex, VisitStepIndex, WireBankKey,
};

use safetensors::tensor::TensorView;
use safetensors::Dtype;
use safetensors_surgeon::quantize_mxfp8_1x32;
use std::collections::BTreeMap;
use std::path::Path;

struct DetRng(u64);

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn randn(&mut self) -> f64 {
        let u1 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))).clamp(1e-15, 1.0 - 1e-15);
        let u2 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))).clamp(1e-15, 1.0 - 1e-15);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn randn_vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.randn() * scale).collect()
    }

    fn unit_vec(&mut self, len: usize) -> Vec<f64> {
        normalize_unit_vec(&self.randn_vec(len, 1.0)).unwrap()
    }
}

fn f32_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v as f32).to_le_bytes())
        .collect()
}

fn write_safetensors_items(path: &Path, items: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
    let views: Vec<(&str, TensorView<'_>)> = items
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    safetensors::tensor::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn wave9a_sparse_vocab_qr_4bucket_cv_cw2_l23_geodesic_quiet_alcoves_and_d1_3d_export_weld() {
    use portia_compiler::export_safetensors::{
        export_cartridge_to_safetensors_dir_with_receipt, ExportSafetensorsOptions,
    };

    let mut rng = DetRng::new(0x09AC_238A);
    let d = 64usize; // divisible by 32 for MXFP8

    // 1. Wave-9A: `tint_alpha == 0.60`, 4th bucket `BeyondLogScaleFloor >= 8,192`, common-donor
    //    orthogonal complement + 2-pass cross-channel QR, and LGO-CV confusion matrix over SparseVocabTable!
    assert!((VocabIsaCompileOptions::default().tint_alpha - 0.60).abs() < 1e-12);
    assert_eq!(IsaDepthBucket::from_turn_and_kv_tokens(2, 8_191), IsaDepthBucket::Turn1);
    assert_eq!(IsaDepthBucket::from_turn_and_kv_tokens(2, 8_192), IsaDepthBucket::BeyondLogScaleFloor);

    let mut sparse_e_map = BTreeMap::new();
    let mut sparse_u_map = BTreeMap::new();
    let mut lexical_ids = Vec::new();
    for tid in 0..80u32 {
        lexical_ids.push(tid);
        sparse_e_map.insert(tid, project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap());
        sparse_u_map.insert(tid, project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap());
    }
    for tid in 199_998..(INKLING_UNPADDED_VOCAB_SIZE as u32) {
        sparse_e_map.insert(tid, project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap());
        sparse_u_map.insert(tid, project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap());
    }
    // Deliberately make tint tokens for Edit (`200_050`) and Shell (`200_051`) share 90% of donor `200_049`
    // + a shared lexical carrier so without common-donor complement + 2-pass cross-channel QR they would collide!
    let don_200049 = sparse_e_map[&TOK_INVOKE_TOOL_JSON].clone();
    let shared_lex = rng.unit_vec(d);
    for (idx, _ch) in ExoChannel::ALL.into_iter().enumerate() {
        let tid = 10 + (idx as u32);
        let mut specific = vec![0.0_f64; d];
        specific[16 + idx] = 1.0;
        let polluted: Vec<f64> = (0..d)
            .map(|j| 0.85 * don_200049[j] + 4.0 * shared_lex[j] + 1.2 * specific[j])
            .collect();
        sparse_e_map.insert(tid, project_embed_to_modula_sphere(&polluted).unwrap());
    }

    let sparse_e = SparseVocabTable::try_new(d, INKLING_UNPADDED_VOCAB_SIZE, sparse_e_map).unwrap();
    let sparse_u = SparseVocabTable::try_new(d, INKLING_UNPADDED_VOCAB_SIZE, sparse_u_map).unwrap();
    let tint_ch: BTreeMap<ExoChannel, Vec<u32>> = ExoChannel::ALL
        .into_iter()
        .enumerate()
        .map(|(idx, ch)| (ch, vec![10 + idx as u32]))
        .collect();
    let tint_ro: BTreeMap<ExoRoleEnvelope, Vec<u32>> = ExoRoleEnvelope::ALL
        .into_iter()
        .enumerate()
        .map(|(idx, r)| (r, vec![40 + idx as u32]))
        .collect();

    let (mut h_pos_4b, mut buckets_4b, mut groups_4b) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let mut v_log_floor = vec![0.0_f64; d];
    v_log_floor[3] = 3.5;
    for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
        let (mut rows, mut bs, mut gs) = (Vec::new(), Vec::new(), Vec::new());
        for grp in 0..4usize {
            for &(b, mult) in &[
                (IsaDepthBucket::Turn1, -1.0),
                (IsaDepthBucket::Turn4, 0.0),
                (IsaDepthBucket::Turn7Plus, 0.8),
                (IsaDepthBucket::BeyondLogScaleFloor, 2.2),
            ] {
                for (j, &vf) in v_log_floor.iter().enumerate() {
                    let sig = if j == 16 + idx { 2.8 } else if j == 2 { 2.5 } else { 0.0 };
                    rows.push(sig + mult * vf + rng.randn() * 0.05);
                }
                bs.push(b);
                gs.push(grp);
            }
        }
        h_pos_4b.insert(ch, StateMatrix::try_new("hp4", 16, d, rows).unwrap());
        buckets_4b.insert(ch, bs);
        groups_4b.insert(ch, gs);
    }
    let mut bg_4b = Vec::with_capacity(64 * d);
    for r in 0..64 {
        let mult = if r % 2 == 0 { 2.2 } else { -1.0 };
        for (j, &vf) in v_log_floor.iter().enumerate() {
            bg_4b.push((if j == 1 { 3.0 } else { 0.0 }) + mult * vf + rng.randn() * 0.08);
        }
    }
    let h_bg_4b = StateMatrix::try_new("hb4", 64, d, bg_4b).unwrap();
    let norm_w_4b = vec![4.0_f64; d];
    let sep = probe_h_final_channel_separability(&h_pos_4b, Some(&norm_w_4b), Some(&groups_4b), 1e-2, INKLING_RMS_EPS).unwrap();
    assert_eq!(sep.cv_confusion_matrix.len(), 13);
    assert_eq!(sep.max_off_diagonal_confusions, 0);

    let md_4b_missing_bg_groups = MultiDepthVocabMetadata {
        depth_buckets_by_channel: buckets_4b.clone(),
        group_ids_by_channel: Some(groups_4b.clone()),
        bg_group_ids: None,
        carrier_group_ids: None,
        depth_drift_weight: 8.0,
    };
    assert!(
        evaluate_exo_isa_unembed_lgo_cv(
            &sparse_e, &sparse_u, &tint_ch, &tint_ro, &h_pos_4b, &h_bg_4b,
            Some(&norm_w_4b), None, None, &md_4b_missing_bg_groups, &VocabIsaCompileOptions::default(),
        ).is_err(),
        "evaluate_exo_isa_unembed_lgo_cv must reject missing bg_group_ids to prevent h_bg fold leaks"
    );

    let mut carrier_4b_data = Vec::with_capacity(64 * d);
    for _ in 0..64 {
        let mut crow = rng.randn_vec(d, 0.04);
        crow[2] += 2.5;
        carrier_4b_data.extend_from_slice(&crow);
    }
    let carrier_4b = StateMatrix::try_new("carrier4", 64, d, carrier_4b_data).unwrap();
    let bg_groups_4b: Vec<usize> = (0..64).map(|r| r % 4).collect();
    let md_4b_no_carrier_groups = MultiDepthVocabMetadata {
        depth_buckets_by_channel: buckets_4b.clone(),
        group_ids_by_channel: Some(groups_4b.clone()),
        bg_group_ids: Some(bg_groups_4b.clone()),
        carrier_group_ids: None,
        depth_drift_weight: 8.0,
    };
    assert!(
        evaluate_exo_isa_unembed_lgo_cv(
            &sparse_e, &sparse_u, &tint_ch, &tint_ro, &h_pos_4b, &h_bg_4b,
            Some(&norm_w_4b), None, Some(&carrier_4b), &md_4b_no_carrier_groups, &VocabIsaCompileOptions::default(),
        ).is_err(),
        "evaluate_exo_isa_unembed_lgo_cv must reject carrier_states without carrier_group_ids"
    );

    let md_4b = MultiDepthVocabMetadata {
        depth_buckets_by_channel: buckets_4b,
        group_ids_by_channel: Some(groups_4b),
        bg_group_ids: Some(bg_groups_4b.clone()),
        carrier_group_ids: Some(bg_groups_4b),
        depth_drift_weight: 8.0,
    };
    // B13.4 witness: unscaled d=64 (`||y_bg||_2 == 8.0`, Farkas cap -4.17 > -6.0) must fail closed
    // rather than returning an infeasible carrier angle!
    assert!(
        compile_exo_isa_vocab_patches_multidepth(
            &sparse_e, &sparse_u, &tint_ch, &tint_ro, Some(&h_pos_4b), Some(&h_bg_4b),
            None, None, Some(&carrier_4b), Some(&md_4b), &VocabIsaCompileOptions::default(),
        ).is_err()
    );
    let sparse_patches = compile_exo_isa_vocab_patches_multidepth(
        &sparse_e, &sparse_u, &tint_ch, &tint_ro, Some(&h_pos_4b), Some(&h_bg_4b),
        Some(&norm_w_4b), None, Some(&carrier_4b), Some(&md_4b), &VocabIsaCompileOptions::default(),
    ).unwrap();
    assert_eq!(sparse_patches.len(), 15);
    let edit_patch = sparse_patches.iter().find(|p| p.token_id == ExoChannel::Edit.token_id()).unwrap();
    let bash_patch = sparse_patches.iter().find(|p| p.token_id == ExoChannel::Bash.token_id()).unwrap();
    let e_edit: Vec<f64> = edit_patch.embed_row.iter().map(|&x| f64::from(x)).collect();
    let e_bash: Vec<f64> = bash_patch.embed_row.iter().map(|&x| f64::from(x)).collect();
    let cos_edit_donor = dot_f64(&e_edit, &don_200049) / (l2_norm(&e_edit) * l2_norm(&don_200049));
    let cos_edit_bash = dot_f64(&e_edit, &e_bash) / (l2_norm(&e_edit) * l2_norm(&e_bash));
    assert!(cos_edit_donor < 0.78, "tint_alpha=0.60 must cut 200050 vs 200049 cosine from 0.98 -> <0.78, got {cos_edit_donor}");
    assert!(cos_edit_bash < 0.40, "2-pass cross-channel QR must decouple sibling channel embeds, got {cos_edit_bash}");

    let lgo_cv = evaluate_exo_isa_unembed_lgo_cv(
        &sparse_e, &sparse_u, &tint_ch, &tint_ro, &h_pos_4b, &h_bg_4b,
        Some(&norm_w_4b), None, Some(&carrier_4b), &md_4b, &VocabIsaCompileOptions::default(),
    ).unwrap();
    assert!((lgo_cv.cv_top1_acc - 1.0).abs() < 1e-12 && lgo_cv.max_off_diagonal_confusions == 0);

    // 2. Quiet-Alcove Router (`RouterSlotDisposition::QuietAlcove`, `z_bg <= -4.5` -> 2x+ smaller ||w_r||_2)
    //    + Plate 38A Lobotomy Guard + CW-2 `compile_l23_geodesic_copy_head_antitilt`:
    let mut base_rw_d = Vec::with_capacity(16 * d);
    for _ in 0..16 {
        base_rw_d.extend_from_slice(&rng.randn_vec(d, 0.08));
    }
    let base_rw = StateMatrix::try_new("rw16", 16, d, base_rw_d).unwrap();
    let mut base_rb = vec![-0.02_f64; 16];
    base_rb[4] = -0.45;
    base_rb[8] = -0.45;
    let mk_states = |rng: &mut DetRng, n: usize, ax: usize| -> StateMatrix {
        let mut v = Vec::with_capacity(n * d);
        for _ in 0..n {
            let mut r = rng.randn_vec(d, 0.06);
            r[0] += 2.5;
            r[ax] += 2.6;
            v.extend_from_slice(&unweighted_rms_norm(&r, INKLING_RMS_EPS));
        }
        StateMatrix::try_new("st", n, d, v).unwrap()
    };
    let xp_r = mk_states(&mut rng, 24, 5);
    let xb_r = mk_states(&mut rng, 64, 6);
    let r_app = compile_static_moe_router_row(&xp_r, &xb_r, &base_rw, &base_rb, None, &StaticRouterOptions::default()).unwrap();
    let mut quiet_opts = StaticRouterOptions::quiet_alcove();
    quiet_opts.top_k = 8;
    assert_eq!(quiet_opts.disposition, RouterSlotDisposition::QuietAlcove);
    let r_quiet = compile_static_moe_router_row(&xp_r, &xb_r, &base_rw, &base_rb, None, &quiet_opts).unwrap();
    let norm_app: f64 = r_app.router_weight.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    let norm_quiet: f64 = r_quiet.router_weight.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    assert!(norm_quiet * 1.4 < norm_app && r_quiet.bg_top8_entry_count == 0, "expected smaller quiet norm: {norm_quiet} vs {norm_app}");

    // Plate 38A guard rejects high-duty L23 quartet under default `UpstreamQuietOnly`:
    let bad_l23_q = QuietAlcoveObligation::new(VerifiedQuietAlcove::L23QuartetPremiseTapper4, xp_r.clone(), vec![0.1; d]);
    let xg_map = BTreeMap::from([(21usize, mk_states(&mut rng, 20, 7)), (23, mk_states(&mut rng, 20, 7))]);
    let xb_map = BTreeMap::from([(21usize, xb_r.clone()), (23, xb_r.clone())]);
    let r_map = BTreeMap::from([(21usize, (base_rw.clone(), base_rb.clone())), (23, (base_rw.clone(), base_rb.clone()))]);
    assert!(compile_upstream_quiet_alcoves(32, &[bad_l23_q], &xg_map, &xb_map, &r_map, None, None, AlcoveHabitatPolicy::UpstreamQuietOnly).is_err());

    let mut wd_ok = vec![0.0_f64; d];
    wd_ok[12] = 1.0;
    let ok_l21_q = QuietAlcoveObligation::new(VerifiedQuietAlcove::L21Expert8, xp_r.clone(), wd_ok);
    let ok_layers = compile_upstream_quiet_alcoves(32, &[ok_l21_q], &xg_map, &xb_map, &r_map, None, None, AlcoveHabitatPolicy::UpstreamQuietOnly).unwrap();
    assert!(ok_layers[0].audit.law7_passed && ok_layers[0].audit.bg_top8_rates == vec![0.0]);

    // CW-2 `compile_l23_geodesic_copy_head_antitilt` (`1.5°..3.1°` SO(d) on unit Modula rows):
    let mut sink_d = Vec::with_capacity(16 * d);
    for _ in 0..16 {
        sink_d.extend_from_slice(&project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap());
    }
    let mut gate_d = Vec::with_capacity(16 * 4 * d);
    for _ in 0..(16 * 4) {
        gate_d.extend_from_slice(&project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap());
    }
    let sink_mat = StateMatrix::try_new("sink23", 16, d, sink_d).unwrap();
    let gate_mat = StateMatrix::try_new("gate23", 64, d, gate_d).unwrap();
    let x_tilt = mk_states(&mut rng, 20, 9);
    let (geo_patch, geo_rec) = compile_l23_geodesic_copy_head_antitilt(
        &sink_mat, &gate_mat, &x_tilt, &xb_r, &L23CopyHeadAntitiltOptions::default(),
    ).unwrap();
    assert_eq!(geo_patch.sink_proj_rows.len(), 5);
    assert_eq!(geo_patch.o_gate_proj_rows.len(), 20);
    assert!(geo_rec.mean_sink_tilt_logit_delta > 0.0 && geo_rec.mean_o_gate_tilt_logit_delta < 0.0);
    assert!(geo_rec.max_row_norm_rel_drift < 1e-6 && geo_rec.qk_perturbation_l2 == 0.0);

    // 3. End-to-end `compile_inkling_from_d1_bundle` + `compile_quiet_alcoves_from_d1_bundle` +
    //    unified `export_cartridge_to_safetensors_dir_with_receipt` (`3D MXFP8` + `--patch-exo-tokenizer`
    //    + fail-closed rejection of looped `L6..19` non-uniform `pass_scale != [1,1,1]`!):
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("mini_mxfp8_ckpt");
    let out_dir = tmp.path().join("exported_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "hidden_size": d, "moe_intermediate_size": 32, "num_hidden_layers": 24,
            "n_routed_experts": 16, "num_experts_per_tok": 8,
            "vocab_size": INKLING_UNPADDED_VOCAB_SIZE, "unpadded_vocab_size": INKLING_UNPADDED_VOCAB_SIZE
        }).to_string(),
    ).unwrap();
    let added_toks: Vec<serde_json::Value> = (199_998..INKLING_UNPADDED_VOCAB_SIZE as u32)
        .map(|tid| {
            let content = match tid {
                199_998 => "<|unused|>".to_string(),
                TOK_MESSAGE_MODEL => "<|message_model|>".to_string(),
                TOK_INVOKE_TOOL_JSON => "<|content_invoke_tool_json|>".to_string(),
                TOK_INVOKE_TOOL_TEXT => "<|content_invoke_tool_text|>".to_string(),
                _ => format!("<|unused_{tid}|>"),
            };
            serde_json::json!({"id": tid, "content": content, "special": true})
        })
        .collect();
    let dec_map: serde_json::Map<String, serde_json::Value> = added_toks
        .iter()
        .map(|it| (it["id"].as_u64().unwrap().to_string(), serde_json::json!({"content": it["content"], "special": true})))
        .collect();
    std::fs::write(ckpt_dir.join("tokenizer.json"), serde_json::json!({"added_tokens": added_toks, "model": {"vocab": {"def": 0, "fn": 1}}}).to_string()).unwrap();
    std::fs::write(ckpt_dir.join("tokenizer_config.json"), serde_json::json!({"vocab_size": INKLING_UNPADDED_VOCAB_SIZE, "added_tokens_decoder": dec_map}).to_string()).unwrap();

    // Build compact 24-layer MXFP8 checkpoint (with small 256-row vocab in `config.json` override for fast disk test):
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "hidden_size": d, "moe_intermediate_size": 32, "num_hidden_layers": 24,
            "n_routed_experts": 16, "num_experts_per_tok": 8,
            "vocab_size": 256, "unpadded_vocab_size": 256
        }).to_string(),
    ).unwrap();
    let (gu_q, gu_sc) = quantize_mxfp8_1x32(&vec![0.01_f32; 16 * 64 * d]).unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(&vec![-0.01_f32; 16 * d * 32]).unwrap();
    let mut ckpt_items: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        ("model.llm.embed.weight".into(), Dtype::BF16, vec![256, d], bf16_bytes(&rng.randn_vec(256 * d, 0.2))),
        ("model.llm.unembed.weight".into(), Dtype::BF16, vec![256, d], bf16_bytes(&rng.randn_vec(256 * d, 0.2))),
        ("model.llm.norm.weight".into(), Dtype::BF16, vec![d], bf16_bytes(&vec![1.0; d])),
        ("model.llm.embed_norm.weight".into(), Dtype::BF16, vec![d], bf16_bytes(&vec![1.0; d])),
        ("model.llm.attn_res.output_query".into(), Dtype::BF16, vec![d], bf16_bytes(&rng.randn_vec(d, 0.2))),
        ("model.llm.layers.23.attn.attn_sink_proj.weight".into(), Dtype::BF16, vec![16, d], bf16_bytes(sink_mat.as_slice())),
        ("model.llm.layers.23.attn.gate_attn.weight".into(), Dtype::BF16, vec![64, d], bf16_bytes(gate_mat.as_slice())),
    ];
    for l in 0..24usize {
        if l < 23 {
            let qr = if (l + 1) % 6 == 5 { 3 } else { 1 };
            ckpt_items.push((format!("model.llm.attn_res.attn_queries.{l}"), Dtype::BF16, if qr == 1 { vec![d] } else { vec![qr, d] }, bf16_bytes(&rng.randn_vec(qr * d, 0.2))));
        }
        ckpt_items.push((format!("model.llm.attn_res.mlp_queries.{l}"), Dtype::BF16, vec![d], bf16_bytes(&rng.randn_vec(d, 0.2))));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp_sconv.weight"), Dtype::BF16, vec![d, 4], bf16_bytes(&rng.randn_vec(d * 4, 0.1))));
        ckpt_items.push((format!("model.llm.layers.{l}.attn_sconv.weight"), Dtype::BF16, vec![d, 4], bf16_bytes(&rng.randn_vec(d * 4, 0.1))));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.gate.weight"), Dtype::BF16, vec![16, d], bf16_bytes(base_rw.as_slice())));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.gate.bias"), Dtype::F32, vec![16], f32_bytes(&base_rb)));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.experts.w13_weight"), Dtype::F8_E4M3, vec![16, 64, d], gu_q.clone()));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.experts.w13_weight_scale"), Dtype::U8, vec![16, 64, d / 32], gu_sc.clone()));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.experts.w2_weight"), Dtype::F8_E4M3, vec![16, d, 32], dn_q.clone()));
        ckpt_items.push((format!("model.llm.layers.{l}.mlp.experts.w2_weight_scale"), Dtype::U8, vec![16, d, 1], dn_sc.clone()));
    }
    write_safetensors_items(&ckpt_dir.join("model.safetensors"), &ckpt_items);

    let skel_path = tmp.path().join("skel.safetensors");
    extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    let skel = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();
    assert!(!skel.lexical_token_ids.is_empty() && skel.l23_sink_proj.is_some() && skel.l23_o_gate_proj.is_some());

    // Synthesize D1 bundle with 2 repos (`repo_alpha`, `repo_beta`), `parent_anchor_id` deflated siblings (`k_div = 1`),
    // and site_visits `[45 (L21), 47 (L23)]`:
    assert_eq!(
        d1_visit_step_to_site_and_disposition(VisitStepIndex::new(47)).unwrap(),
        (LoopSiteCoord::from_layer(LayerIndex::new(23)), FullStackSiteDisposition::Coda)
    );
    assert_eq!(
        d1_visit_step_to_site_and_disposition(VisitStepIndex::new(41)).unwrap(),
        (LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)), FullStackSiteDisposition::Core(CorePassRegime::ReadoutP3))
    );
    assert!(d1_visit_step_to_site_and_disposition(VisitStepIndex::new(5)).is_err());
    assert!(d1_visit_step_to_site_and_disposition(VisitStepIndex::new(8)).is_err());

    let mut anchors = Vec::new();
    let mut mlp_flat = Vec::new();
    let mut res_flat = Vec::new();
    for (repo_i, repo_prefix) in ["happy-dom", "obsidian-linter"].iter().enumerate() {
        for rep in 0..4usize {
            let task_id_str = format!("{repo_prefix}-{}", 100 + rep);
            let base_aid = anchors.len() as u64;
            let pass_ch = if rep % 2 == 0 { ExoChannel::Edit } else { ExoChannel::Bash };
            // Primary episode rollout (`TrajectoryRole::PrimaryEpisode`):
            // step 0 (`turn_open_think`, shared stem token 501) -> step 1 (`cot_end_handoff`, `edit`/`bash`)
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base_aid),
                parent_anchor_id: AnchorParent::Root,
                run_id: "r1".into(),
                task_id: task_id_str.clone(),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 0,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
                tok_idx: TokenOffset::new(2),
                channel: "content_text".into(),
                kv_tokens: 512,
                episode_verdict: portia_core::EpisodeH0Verdict::Pending,
                emitted_token_id: Some(portia_core::TokenId::new(501)),
                ..D1AnchorRecord::default()
            });
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base_aid + 1),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base_aid)),
                run_id: "r1".into(),
                task_id: task_id_str.clone(),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
                tok_idx: TokenOffset::new(12),
                channel: pass_ch.as_str().into(),
                kv_tokens: if repo_i == 1 { 9_000 } else { 1_024 },
                episode_verdict: portia_core::EpisodeH0Verdict::Passed,
                emitted_token_id: Some(portia_core::TokenId::new(pass_ch.token_id())),
                ..D1AnchorRecord::default()
            });
            // Deflated Fail sibling rollout under the SAME `(run_id, arm, task_id)` separated via
            // `TrajectoryRole::CounterfactualSibling { sibling_idx: 0 }` and linked via `ChildOf(base_aid)`:
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base_aid + 2),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base_aid)),
                run_id: "r1".into(),
                task_id: task_id_str.clone(),
                trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 0,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
                tok_idx: TokenOffset::new(2),
                channel: "content_text".into(),
                kv_tokens: 512,
                episode_verdict: portia_core::EpisodeH0Verdict::Failed,
                emitted_token_id: Some(portia_core::TokenId::new(501)),
                ..D1AnchorRecord::default()
            });
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base_aid + 3),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base_aid + 2)),
                run_id: "r1".into(),
                task_id: task_id_str,
                trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
                tok_idx: TokenOffset::new(12),
                channel: "python".into(),
                kv_tokens: 1_024,
                episode_verdict: portia_core::EpisodeH0Verdict::Failed,
                emitted_token_id: Some(portia_core::TokenId::new(ExoChannel::Python.token_id())),
                ..D1AnchorRecord::default()
            });

            for local in 0..4 {
                for _vs in [45usize, 47] {
                    let mut m_row = rng.randn_vec(d, 0.05);
                    m_row[0] += 2.5;
                    let mut r_row = rng.randn_vec(d, 0.05);
                    if local == 1 {
                        m_row[10] += 3.0;
                        r_row[14 + (rep % 2)] += 2.5;
                    } else if local == 3 {
                        m_row[11] += 3.0;
                        r_row[18] -= 2.5;
                    } else {
                        m_row[12] += 2.8;
                    }
                    mlp_flat.extend_from_slice(&unweighted_rms_norm(&m_row, INKLING_RMS_EPS));
                    res_flat.extend_from_slice(&r_row);
                }
            }
        }
        // Populate 200 disjoint `Pending` background anchors per repository (`400` total across
        // `happy-dom` and `obsidian-linter`) so Vovk `1 / (n_bg + 1) <= 0.0025` passes Gate-1 un-shimmed!
        for bg_rep in 0..200usize {
            let bg_aid = anchors.len() as u64;
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(bg_aid),
                parent_anchor_id: AnchorParent::Root,
                run_id: "r_bg".into(),
                task_id: format!("{repo_prefix}-{}", 500 + bg_rep),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 0,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
                tok_idx: TokenOffset::new(1),
                channel: "content_text".into(),
                kv_tokens: 256,
                episode_verdict: portia_core::EpisodeH0Verdict::Pending,
                emitted_token_id: Some(portia_core::TokenId::new(777)),
                ..D1AnchorRecord::default()
            });
            for _vs in [45usize, 47] {
                let mut m_row = rng.randn_vec(d, 0.06);
                m_row[0] += 2.5;
                m_row[12] += 2.8;
                let r_row = rng.randn_vec(d, 0.05);
                mlp_flat.extend_from_slice(&unweighted_rms_norm(&m_row, INKLING_RMS_EPS));
                res_flat.extend_from_slice(&r_row);
            }
        }
    }
    assert_eq!(anchors[0].resolved_repo_slug(), RepoSlug::try_new("happy-dom").unwrap());
    let mut hf_flat = Vec::with_capacity(anchors.len() * d);
    for a_idx in 0..anchors.len() {
        let v47_base = (a_idx * 2 + 1) * d;
        hf_flat.extend_from_slice(&res_flat[v47_base..v47_base + d]);
    }
    let d1_states = HydratedLabStatesBundle {
        n_anchors: anchors.len(),
        n_sites: 2,
        site_visits: vec![45, 47],
        hidden_size: d,
        mlp_in_flat: mlp_flat,
        resid_post_flat: res_flat,
        h_final_flat: Some(hf_flat),
        h_final_present: Some(vec![true; anchors.len()]),
        final_input_alpha_flat: Some(vec![0.42_f64; anchors.len()]),
        final_input_alpha_cols: 1,
        final_input_alpha_present: Some(vec![true; anchors.len()]),
    };

    // [witness M-2]: Hyphenated DeepSWE tasks belonging to a SINGLE upstream repo (`happy-dom-*`)
    // MUST collapse to `1` RepoSlug and fail closed at Gate-1 (`< 2` distinct repos):
    let mut single_repo_anchors = anchors.clone();
    for a in &mut single_repo_anchors {
        a.repo_slug = None;
        a.task_id = a.task_id.replace("obsidian-linter", "happy-dom");
    }
    assert!(
        compile_inkling_from_d1_bundle(
            &single_repo_anchors,
            &d1_states,
            Some(&skel),
            &D1BundleCompileOptions {
                target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                target_visit_step: Some(47),
                ..D1BundleCompileOptions::default()
            },
        )
        .is_err(),
        "single-repo hyphenated DeepSWE bundle must fail Gate-1 conformal check"
    );

    // [witness M-4]: Identical measured `emitted_token_id`s across pass/fail siblings must NOT
    // flip bits (`^= 1`) to fabricate synthetic `k_div` pairs:
    let mut no_div_anchors = anchors.clone();
    for a in &mut no_div_anchors {
        a.emitted_token_id = Some(portia_core::TokenId::new(501));
    }
    let no_div_out = compile_inkling_from_d1_bundle(
        &no_div_anchors,
        &d1_states,
        Some(&skel),
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(47),
            ..D1BundleCompileOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        no_div_out.k_div_pairs_distilled, 0,
        "identical measured emitted_token_ids must yield 0 k_div pairs without ^= 1 fabrication"
    );

    let d1_out = compile_inkling_from_d1_bundle(
        &anchors,
        &d1_states,
        Some(&skel),
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(47),
            ..D1BundleCompileOptions::default()
        },
    ).unwrap();
    assert_eq!(d1_out.k_div_pairs_distilled, 8);
    assert!(d1_out.channel_separability.is_some());
    assert_eq!(d1_out.conformal_passed_count, 1);
    assert_eq!(d1_out.conformal_failed_count, 0);
    assert_eq!(d1_out.deployed_slots_failed_count, 0);
    assert!(d1_out.readout_certificate.is_measured_final_reader());
    assert!(d1_out.gate1_certified);
    assert!(!d1_out.conformal_reports.is_empty());
    assert!(d1_out.skeleton_simulation.as_ref().unwrap().passed);

    // Quiet alcove + L23 geodesic anti-tilt direct compilation from D1 bundle:
    let alcove_bundle_out = compile_quiet_alcoves_from_d1_bundle(
        &anchors, &d1_states, &skel,
        D1AlcoveOptions {
            alcoves: D1AlcoveSelection::Selected(&[VerifiedQuietAlcove::L21Expert8]),
            l23_antitilt: true,
            readout: D1AlcoveReadout::AllowAnalytical,
            ..Default::default()
        },
    ).unwrap();
    assert!(alcove_bundle_out.l23_antitilt_receipt.is_some());
    assert!(alcove_bundle_out.skeleton_simulation.passed);

    let mut with_native_brakes = d1_out.manifest.clone();
    with_native_brakes.inkling_brakes = Some(portia_compiler::wire::InklingBrakes {
        alcoves: alcove_bundle_out.plan.alcoves,
        antitilt: alcove_bundle_out.plan.l23_attention_patch,
        ..Default::default()
    });
    let error = build_inkling_export_plan(&with_native_brakes, InklingExportOptions {
        geometry: InklingExportGeometry::Skeleton(&skel),
        ..Default::default()
    }).unwrap_err();
    assert!(error.to_string().contains("native brakes"), "{error}");

    // Unified `export_cartridge_to_safetensors_dir_with_receipt` on 3D MXFP8 Inkling checkpoint!
    let cart_path = tmp.path().join("d1_manifest.json");
    std::fs::write(&cart_path, d1_out.manifest.to_json_pretty().unwrap()).unwrap();
    let export_rec = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &cart_path,
        &out_dir,
        &["ExoPayload:edit".to_string()],
        true,
        &ExportSafetensorsOptions {
            static_only: false,
            patch_exo_tokenizer: true,
            skeleton_safetensors: Some(skel_path),
            pad_experts_to_multiple: Some(4),
            launch_options: Default::default(),
            inkling_planner: Some(std::sync::Arc::new(
                portia_compiler_inkling::NativeInkling3dExportPlanner,
            )),
            ..Default::default()
        },
    ).unwrap();
    assert!(export_rec.patch_receipt.tensors_modified >= 24 * 4);
    let patched_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(patched_cfg["n_routed_experts"], 20); // 16 + 4 padded
    let patched_tok_raw = std::fs::read_to_string(out_dir.join("tokenizer.json")).unwrap();
    assert!(patched_tok_raw.contains(ExoChannel::Edit.token_str()));

    // Looped multi-pass (`17@2` / `pass_scale = [0, 0, 1]`) MUST fail closed with clear runtime-sidecar guidance!
    let mut looped_manifest = d1_out.manifest.clone();
    let entry23 = looped_manifest.banks.values().next().unwrap().values().next().unwrap()[0].clone();
    let mut entry17 = entry23;
    entry17.pass_scale = PASS_SCALE_READOUT_P3;
    looped_manifest.banks.insert(
        WireBankKey(CartridgeBank::OrientTrunk),
        BTreeMap::from([(LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)), vec![entry17])]),
    );
    let err_looped = build_inkling_export_plan(&looped_manifest, InklingExportOptions {
        geometry: InklingExportGeometry::Skeleton(&skel),
        ..Default::default()
    }).unwrap_err();
    assert!(err_looped.to_string().contains("sidecar"), "expected runtime sidecar guidance, got: {err_looped}");
}
