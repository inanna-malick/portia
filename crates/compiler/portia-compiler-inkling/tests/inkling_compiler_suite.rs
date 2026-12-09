//! Integration and property tests for `portia_compiler_inkling`:
//! 1. `Inkling-2-Mini` model identity, `WireSiteCartridgeManifestJson`, & `v3` wire compatibility.
//! 2. Central finite-difference Jacobians, `56`-query causal `BlockAttnRes` nullspace, fail-closed
//!    `collect_causal_downstream_queries`, and `post_conv_calibrated` (`compute_coda_l23_readout_target`
//!    -> `InklingFullStackExoRecipe` -> `simulate_surgery_against_skeleton` + static `.safetensors` `1:1` cursor parity across negative/near-zero/zero `g_i`).
//! 3. Post-sigmoid joint `128 + R` `Top-8` router (`10k` `0.0%` bg leak + `-8.0` deadlock guard), full-rank
//!    (`d = 416 > 384`) `SoftcappedSwiGLU` Zener diodes, Vovk conformal `proptest`, & `KL_H`.
//! 4. Multi-depth `15`-token Fisher ISA with realistic `||norm_w||_2 ≈ 268`, anisotropic `embed_norm_w`
//!    (`|w_i| < 1e-4` guard + `1000x` scale), `30 * tanh(z/30)` softcapping, `0.0` neutral-carrier skew
//!    across all `13` `ExoChannel` opcodes, and `role_child = 200003` / `unembed_row == None`.
//! 5. Full-stack `[1,1,0]` vs `[0,0,1]` `k_div` recipe, Law-7 `MXFP8` alcoves, & HF/`TmlRaw` skeletons.

use half::bf16;
use portia_arch::model_identity::{
    INKLING_2_MINI_MODEL_ID, canonical_family_for_model_type, compute_snapshot_compatibility_key,
    is_inkling2_model_type, normalize_model_identifier, resolve_model_family,
};
use portia_arch::wire::{
    DEFAULT_PASS_SCALE, WireCartridgeManifestJson, WireSiteCartridgeManifestJson,
    WireSlotEntryJson, WireVocabChannelPatchJson,
};
use portia_compiler_inkling::{
    AlcoveRoomObligation, CodaReadoutOptions, CorePassRegime, CounterfactualSiblingPair,
    D1AnchorRecord, D1BundleCompileOptions, DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, DEFAULT_SKELETON_NULLSPACE_TOL, DiodeTargets,
    EMPIRICAL_OUTLIER_COORDS, FullStackSiteDisposition, HydratedInklingSkeleton,
    INKLING_GATE_SOFTCAP, INKLING_HIDDEN_SIZE, INKLING_LOGIT_SOFTCAP,
    INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS, INKLING_ROUTED_SCALING_FACTOR,
    INKLING_TOP_K_EXPERTS, INKLING_UP_SOFTCAP, InklingCheckpointConfig, InklingCompilerError,
    InklingExportGeometry, InklingExportOptions, InklingFullStackExoRecipe,
    InklingFullStackSiteObligation, InklingReaderQueryBank, IsaDepthBucket,
    L23_LAW7_QUARTET_ALCOVES, MAX_GATE1_CONFORMAL_ALPHA, MIN_STATIC_SCONV_CURSOR_GAIN,
    MultiDepthVocabMetadata, PASS_SCALE_READOUT_P3, PASS_SCALE_TELEGRAPH_P12, ShortConvWeights,
    SkeletonKeyLayout, SkeletonSiteAuditSpec, SkeletonSurgerySpec, SplitConformalThreshold,
    StaticRouterOptions, VerifiedQuietAlcove, VocabIsaCompileOptions, audit_router_bias_candidate,
    block_attn_res_forward, block_attn_res_jacobian, block_attn_res_multi_query_forward,
    block_attn_res_multi_query_jacobian, build_inkling_alcove_patch_plan,
    build_inkling_export_plan, canonical_exo_isa_tokenizer_rewrite_specs,
    canonicalize_skeleton_tensor_key, coda_direct_readout_forward, coda_h_final_cotangent,
    collect_causal_downstream_queries, compile_biorthogonal_layer_alcoves,
    compile_exo_isa_vocab_patches_multidepth, compile_inkling_from_d1_bundle,
    compile_inkling_full_stack_exo_manifest, compile_inkling_zener_diode_slot,
    compile_law7_l23_quartet, compile_static_moe_router_row, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, discover_top_k_rms_outlier_coords,
    distill_counterfactual_siblings_at_k_div, evaluate_conformal_diode_repo_cv,
    extract_inkling_skeleton, first_token_divergence, merge_outlier_coords_with_empirical,
    probe_h_final_channel_separability, project_embed_to_modula_sphere,
    project_orthogonal_two_pass, project_unembed_to_unit_sphere,
    shannon_entropy_weighted_kl_from_logits, shannon_entropy_weighted_kl_from_probs,
    simulate_inkling_topk_router, simulate_surgery_against_skeleton, softcapped_gate_fn,
    softcapped_swiglu, softcapped_up_fn, unweighted_rms_jacobian, unweighted_rms_jvp,
    unweighted_rms_norm, verify_disjoint_repo_groups, verify_exo_isa_in_bounds, weighted_rms_norm,
};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE,
    TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL,
    TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
};
use portia_core::{
    CartridgeBank, ComputeDtype, ExoRoleStance, ExpertIndex, LayerIndex, LoopSiteCoord,
    RecurrentLoopTopology, VisitIndex, WireBankKey,
};
use portia_numerics::{StateMatrix, dot_f64, l2_norm, normalize_unit_vec};
use proptest::prelude::*;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use safetensors_surgeon::{
    VocabRowPatchSpec, apply_checkpoint_patch, dequantize_mxfp8_1x32, encode_f8_e4m3fn,
    quantize_mxfp8_1x32, verify_modula_vocab_patch_norms,
};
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
        let u1 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)))
            .clamp(1e-15, 1.0 - 1e-15);
        let u2 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)))
            .clamp(1e-15, 1.0 - 1e-15);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn randn_vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.randn() * scale).collect()
    }

    fn randn_mat(&mut self, nrows: usize, ncols: usize, scale: f64) -> StateMatrix {
        StateMatrix::try_new(
            "randn_mat",
            nrows,
            ncols,
            self.randn_vec(nrows * ncols, scale),
        )
        .unwrap()
    }

    fn unit_vec(&mut self, len: usize) -> Vec<f64> {
        normalize_unit_vec(&self.randn_vec(len, 1.0)).unwrap()
    }
}

fn f32_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| (v as f32).to_le_bytes())
        .collect()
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

fn synth_reader_bank(rng: &mut DetRng, d: usize, with_msg: bool) -> InklingReaderQueryBank {
    let mut attn_q = BTreeMap::new();
    let mut mlp_q = BTreeMap::new();
    for l in 0..24usize {
        if l > 0 {
            attn_q.insert(l, rng.randn_mat(if l % 6 == 5 { 3 } else { 1 }, d, 0.4));
        }
        mlp_q.insert(l, rng.randn_mat(1, d, 0.4));
    }
    let final_q = rng.randn_mat(1, d, 0.5);
    let msg_q = with_msg.then(|| rng.randn_mat(12, d, 0.4));
    InklingReaderQueryBank::try_new(
        RecurrentLoopTopology::INKLING_2_MINI_3PASS,
        d,
        attn_q,
        mlp_q,
        final_q,
        msg_q,
    )
    .unwrap()
}

#[test]
fn inkling_model_identity_config_provenance_and_v3_wire_backcompat() {
    for raw in [
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/inkling-2-mini",
        "inkling-2-mini",
        "inkling2-mini",
        "INKLING-2-MINI",
    ] {
        assert_eq!(normalize_model_identifier(raw), INKLING_2_MINI_MODEL_ID);
    }
    assert!(
        is_inkling2_model_type("inkling2")
            && is_inkling2_model_type("inkling2_loop")
            && !is_inkling2_model_type("qwen3_5")
    );
    assert_eq!(
        canonical_family_for_model_type("inkling2_loop"),
        Some(INKLING_2_MINI_MODEL_ID)
    );
    assert_eq!(
        resolve_model_family(
            "/cache/models--thinkingmachines--Inkling-2-Mini/snapshots/abcdef01",
            None
        )
        .unwrap(),
        Some(portia_core::ModelFamily::Inkling2Mini)
    );

    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"moe_intermediate_size":1152,"num_hidden_layers":24,"n_routed_experts":128}}"#,
    )
    .unwrap();
    std::fs::write(tmp.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    write_safetensors_items(
        &tmp.path().join("model.safetensors"),
        &[(
            "model.llm.embed.weight".into(),
            Dtype::BF16,
            vec![2, 2],
            vec![0x3cu8; 8],
        )],
    );
    let ckpt_cfg = InklingCheckpointConfig::from_checkpoint_dir(tmp.path()).unwrap();
    assert_eq!(
        (ckpt_cfg.hidden_size, ckpt_cfg.moe_intermediate_size),
        (INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE)
    );
    let compat_key =
        compute_snapshot_compatibility_key(tmp.path(), None, ComputeDtype::Bfloat16, None).unwrap();
    assert_eq!(
        serde_json::to_value(&compat_key).unwrap()["canonical_model_family"],
        INKLING_2_MINI_MODEL_ID
    );

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap();
    let v3_path = repo_root.join("artifacts/portia_v3_unified_cartridge_08b_base.json");
    if v3_path.is_file() {
        let parsed =
            WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&v3_path).unwrap())
                .unwrap();
        assert!(parsed.vocab_patches.is_empty() && parsed.softcapped_swiglu.is_none());
        let re_encoded = parsed.to_json_compact().unwrap();
        for absent in [
            "vocab_patches",
            "softcapped_swiglu",
            "router_weights",
            "post_conv_calibrated",
            "pass_scale",
        ] {
            assert!(!re_encoded.contains(absent));
        }
    }

    let good_vocab_only = WireCartridgeManifestJson {
        model_id: Some(INKLING_2_MINI_MODEL_ID.into()),
        base_intermediate_size: INKLING_MOE_INTERMEDIATE_SIZE,
        widened_slots: 0,
        vocab_patches: vec![WireVocabChannelPatchJson {
            label: "channel:bash".into(),
            token_id: ExoChannel::Bash.token_id(),
            token_str: ExoChannel::Bash.token_str().into(),
            donor_token_id: TOK_INVOKE_TOOL_JSON,
            embed_row: vec![0.1; 16],
            unembed_row: Some(vec![-0.2; 16]),
        }],
        ..Default::default()
    };
    assert_eq!(
        WireCartridgeManifestJson::from_json_str(&good_vocab_only.to_json_compact().unwrap())
            .unwrap(),
        good_vocab_only
    );
    for bad_tid in [TOK_IMAGE_PLACEHOLDER, INKLING_UNPADDED_VOCAB_SIZE as u32] {
        let mut bad = good_vocab_only.clone();
        bad.vocab_patches[0].token_id = bad_tid;
        assert!(bad.verify_schema_integrity().is_err());
    }
    let bad_router_entry = WireSlotEntryJson {
        slot_lo: 1152,
        slot_hi: 1153,
        w_gate: vec![vec![0.0; 8]],
        w_up: vec![vec![0.0; 8]],
        w_down: vec![vec![0.0; 1]; 8],
        router_weights: Some(vec![vec![0.1; 8]]),
        router_biases: None,
        post_conv_calibrated: true,
        pass_scale: DEFAULT_PASS_SCALE,
    };
    assert!(bad_router_entry.verify_dimensions(8).is_err());

    let mk_entry = |lo: usize, ps: [f32; 3]| WireSlotEntryJson {
        slot_lo: lo,
        slot_hi: lo + 1,
        w_gate: vec![vec![0.25; 8]],
        w_up: vec![vec![0.5; 8]],
        w_down: vec![vec![0.1; 1]; 8],
        pass_scale: ps,
        ..Default::default()
    };
    let mut site_banks = BTreeMap::new();
    site_banks.insert(
        WireBankKey(CartridgeBank::ExoRole(ExoRoleStance::Coordinator)),
        [
            (
                LoopSiteCoord::new(LayerIndex::new(10), VisitIndex::new(1)),
                vec![mk_entry(1152, [1.0, 1.0, 0.0])],
            ),
            (
                LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)),
                vec![mk_entry(1153, [0.0, 0.0, 1.0])],
            ),
            (
                LoopSiteCoord::from_layer(LayerIndex::new(23)),
                vec![mk_entry(1152, DEFAULT_PASS_SCALE)],
            ),
        ]
        .into_iter()
        .collect(),
    );
    let site_manifest = WireSiteCartridgeManifestJson {
        model_id: Some(INKLING_2_MINI_MODEL_ID.into()),
        base_intermediate_size: 1152,
        widened_slots: 4,
        banks: site_banks,
        ..Default::default()
    };
    let site_json = site_manifest.to_json_compact().unwrap();
    for needle in [
        "\"ExoRole:coordinator\"",
        "\"10@1\"",
        "\"17@2\"",
        "\"23\"",
        "\"pass_scale\":[1.0,1.0,0.0]",
        "\"pass_scale\":[0.0,0.0,1.0]",
    ] {
        assert!(site_json.contains(needle));
    }
    assert_eq!(
        WireSiteCartridgeManifestJson::from_json_str(&site_json).unwrap(),
        site_manifest
    );
}

#[test]
fn finite_difference_jacobians_56_query_nullspace_and_fail_closed_message_queries() {
    assert!(softcapped_gate_fn(-8.5, INKLING_GATE_SOFTCAP).abs() < 1.3e-3);
    assert!((softcapped_gate_fn(-1.2188, INKLING_GATE_SOFTCAP) - (-0.2698)).abs() < 1e-3);
    assert!((softcapped_gate_fn(7.0, INKLING_GATE_SOFTCAP) - 3.7621).abs() < 1e-3);
    assert!((softcapped_gate_fn(40.0, INKLING_GATE_SOFTCAP) - 4.0).abs() < 1e-5);
    assert!(
        (softcapped_swiglu(7.0, 1.0, INKLING_GATE_SOFTCAP, INKLING_UP_SOFTCAP)
            - softcapped_gate_fn(7.0, INKLING_GATE_SOFTCAP)
                * softcapped_up_fn(1.0, INKLING_UP_SOFTCAP))
        .abs()
            < 1e-12
    );

    let mut rng = DetRng::new(11);
    let d_small = 18usize;
    let eps_fd = 1e-6_f64;
    let v = rng.randn_vec(d_small, 1.7);
    let dv = rng.randn_vec(d_small, 0.4);
    let j_rms = unweighted_rms_jacobian(&v, INKLING_RMS_EPS).unwrap();
    let jvp = unweighted_rms_jvp(&v, &dv, INKLING_RMS_EPS).unwrap();
    for col in 0..d_small {
        let (mut vp, mut vm) = (v.clone(), v.clone());
        vp[col] += eps_fd;
        vm[col] -= eps_fd;
        let (yp, ym) = (
            unweighted_rms_norm(&vp, INKLING_RMS_EPS),
            unweighted_rms_norm(&vm, INKLING_RMS_EPS),
        );
        for row in 0..d_small {
            assert!(((yp[row] - ym[row]) / (2.0 * eps_fd) - j_rms[(row, col)]).abs() < 1e-8);
        }
    }
    for row in 0..d_small {
        let mv: f64 = (0..d_small).map(|c| j_rms[(row, c)] * dv[c]).sum();
        assert!((mv - jvp[row]).abs() < 1e-14);
    }

    // Single-query & `[3, d]` multi-query `BlockAttnRes` Jacobians vs central FD:
    let bs = rng.randn_mat(5, d_small, 2.1);
    let q = rng.randn_vec(d_small, 0.8);
    let cot = rng.randn_vec(d_small, 1.0);
    let delta_bs = rng.randn_mat(5, d_small, 0.05);
    let res = block_attn_res_jacobian(&bs, &q, Some(&cot), Some(&delta_bs), INKLING_RMS_EPS, true)
        .unwrap();
    let (j_val, j_tag, j_tot) = (
        res.jacobian_value.as_ref().unwrap(),
        res.jacobian_routing_tag.as_ref().unwrap(),
        res.jacobian_total.as_ref().unwrap(),
    );
    for i in 0..5 {
        for r in 0..d_small {
            for c in 0..d_small {
                assert!((j_val[i][(r, c)] + j_tag[i][(r, c)] - j_tot[i][(r, c)]).abs() < 1e-15);
            }
        }
    }
    let shift_bs = |sign: f64| {
        StateMatrix::try_new(
            "bs_s",
            5,
            d_small,
            bs.as_slice()
                .iter()
                .zip(delta_bs.as_slice())
                .map(|(&b, &db)| b + sign * eps_fd * db)
                .collect(),
        )
        .unwrap()
    };
    let fd_bar = (dot_f64(
        &block_attn_res_forward(&shift_bs(1.0), &q, INKLING_RMS_EPS)
            .unwrap()
            .output,
        &cot,
    ) - dot_f64(
        &block_attn_res_forward(&shift_bs(-1.0), &q, INKLING_RMS_EPS)
            .unwrap()
            .output,
        &cot,
    )) / (2.0 * eps_fd);
    assert!(
        (fd_bar - (res.value_attr.iter().sum::<f64>() + res.routing_tag_attr.iter().sum::<f64>()))
            .abs()
            < 1e-9
    );

    let gq3 = rng.randn_mat(3, d_small, 0.7);
    let cot3 = rng.randn_mat(3, d_small, 0.6);
    let mq_jac = block_attn_res_multi_query_jacobian(
        &bs,
        &gq3,
        Some(&cot3),
        Some(&delta_bs),
        INKLING_RMS_EPS,
        true,
    )
    .unwrap();
    let (fwd_p, fwd_m) = (
        block_attn_res_multi_query_forward(&shift_bs(1.0), &gq3, INKLING_RMS_EPS).unwrap(),
        block_attn_res_multi_query_forward(&shift_bs(-1.0), &gq3, INKLING_RMS_EPS).unwrap(),
    );
    for q_idx in 0..3 {
        let rhs: f64 = mq_jac[q_idx]
            .pullback_total
            .as_ref()
            .unwrap()
            .as_slice()
            .iter()
            .zip(delta_bs.as_slice())
            .map(|(a, b)| a * b)
            .sum();
        let fd_q = (dot_f64(&fwd_p[q_idx].output, cot3.row(q_idx))
            - dot_f64(&fwd_m[q_idx].output, cot3.row(q_idx)))
            / (2.0 * eps_fd);
        assert!((fd_q - rhs).abs() < 1e-8);
    }

    // `coda_h_final_cotangent` FD + `d = 2304` `compute_coda_l23_readout_target`:
    let hf_s = rng.randn_vec(d_small, 1.3);
    let nw_s: Vec<f64> = rng
        .randn_vec(d_small, 0.1)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect();
    let up_s = rng.randn_vec(d_small, 0.6);
    let un_s = rng.randn_mat(4, d_small, 0.6);
    let yn0 = weighted_rms_norm(&hf_s, &nw_s, INKLING_RMS_EPS).unwrap();
    let raw_p0 = dot_f64(&yn0, &up_s);
    let raw_n0: Vec<f64> = (0..4).map(|k| dot_f64(&yn0, un_s.row(k))).collect();
    let g_cot = coda_h_final_cotangent(
        &hf_s,
        &nw_s,
        &up_s,
        &un_s,
        raw_p0,
        &raw_n0,
        INKLING_LOGIT_SOFTCAP,
        INKLING_RMS_EPS,
    )
    .unwrap();
    let eval_soft_margin = |h: &[f64]| -> f64 {
        let yn = weighted_rms_norm(h, &nw_s, INKLING_RMS_EPS).unwrap();
        let zp = INKLING_LOGIT_SOFTCAP * (dot_f64(&yn, &up_s) / INKLING_LOGIT_SOFTCAP).tanh();
        let zn: f64 = (0..4)
            .map(|k| {
                INKLING_LOGIT_SOFTCAP * (dot_f64(&yn, un_s.row(k)) / INKLING_LOGIT_SOFTCAP).tanh()
            })
            .sum::<f64>()
            / 4.0;
        zp - zn
    };
    for j in 0..d_small {
        let (mut hp, mut hm) = (hf_s.clone(), hf_s.clone());
        hp[j] += eps_fd;
        hm[j] -= eps_fd;
        assert!(
            ((eval_soft_margin(&hp) - eval_soft_margin(&hm)) / (2.0 * eps_fd) - g_cot[j]).abs()
                < 1e-8
        );
    }

    let d = INKLING_HIDDEN_SIZE;
    let prior_blocks = rng.randn_mat(4, d, 2.2);
    let mut v4_base = rng.randn_vec(d, 2.2);
    for (idx, &coord) in EMPIRICAL_OUTLIER_COORDS.iter().enumerate() {
        v4_base[coord] = if idx % 2 == 0 { -16.5 } else { 24.0 };
    }
    let q_fin = rng.randn_vec(d, 0.9);
    let mut prot_data = q_fin.clone();
    prot_data.extend_from_slice(&rng.randn_vec(31 * d, 0.9));
    let protected_queries = StateMatrix::try_new("prot_q", 32, d, prot_data).unwrap();
    let mut stacked_data = prior_blocks.as_slice().to_vec();
    stacked_data.extend_from_slice(&v4_base);
    let bar_fwd = block_attn_res_forward(
        &StateMatrix::try_new("s5", 5, d, stacked_data).unwrap(),
        &q_fin,
        INKLING_RMS_EPS,
    )
    .unwrap();
    let norm_w: Vec<f64> = rng
        .randn_vec(d, 0.08)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect();
    let (u_pos, u_negs) = (rng.randn_vec(d, 0.05), rng.randn_mat(5, d, 0.05));
    let sconv = ShortConvWeights::from_kernel_d_by_4(&rng.randn_mat(d, 4, 0.12)).unwrap();
    let yn = weighted_rms_norm(&bar_fwd.output, &norm_w, INKLING_RMS_EPS).unwrap();
    let raw_pos = dot_f64(&yn, &u_pos);
    let raw_negs: Vec<f64> = (0..5).map(|k| dot_f64(&yn, u_negs.row(k))).collect();
    let target = compute_coda_l23_readout_target(
        &v4_base,
        &bar_fwd.output,
        bar_fwd.alpha[4],
        &norm_w,
        &u_pos,
        &u_negs,
        raw_pos,
        &raw_negs,
        &sconv,
        Some(&protected_queries),
        &CodaReadoutOptions {
            target_logit_delta: 4.25,
            ..CodaReadoutOptions::default()
        },
    )
    .unwrap();
    assert!(!target.post_conv_calibrated);
    for &c in &EMPIRICAL_OUTLIER_COORDS {
        assert_eq!((target.delta_v4[c], target.w_down[c]), (0.0, 0.0));
    }
    let jrms_dv4 = unweighted_rms_jvp(&v4_base, &target.delta_v4, INKLING_RMS_EPS).unwrap();
    for r in 0..protected_queries.nrows() {
        assert!(dot_f64(protected_queries.row(r), &target.delta_v4).abs() < 1e-13);
        assert!(dot_f64(protected_queries.row(r), &jrms_dv4).abs() < 1e-13);
    }
    let (m_p, a_p) = coda_direct_readout_forward(
        &target
            .w_down
            .iter()
            .map(|&w| eps_fd * w)
            .collect::<Vec<_>>(),
        &prior_blocks,
        &v4_base,
        &q_fin,
        &norm_w,
        &u_pos,
        &u_negs,
        &sconv,
        INKLING_LOGIT_SOFTCAP,
        INKLING_RMS_EPS,
    )
    .unwrap();
    let (m_m, a_m) = coda_direct_readout_forward(
        &target
            .w_down
            .iter()
            .map(|&w| -eps_fd * w)
            .collect::<Vec<_>>(),
        &prior_blocks,
        &v4_base,
        &q_fin,
        &norm_w,
        &u_pos,
        &u_negs,
        &sconv,
        INKLING_LOGIT_SOFTCAP,
        INKLING_RMS_EPS,
    )
    .unwrap();
    assert!(((m_p - m_m) / (2.0 * eps_fd) - 4.25).abs() < 1e-8);
    assert!((0..5).all(|s| ((a_p[s] - a_m[s]) / (2.0 * eps_fd)).abs() < 1e-8));

    // `56`-query `InklingReaderQueryBank` + fail-closed `include_cross_loop_messages == true` without `message_input_queries`:
    let d_site = 48usize;
    let bank_with_msg = synth_reader_bank(&mut rng, d_site, true);
    let bank_no_msg = synth_reader_bank(&mut rng, d_site, false);
    assert_eq!(bank_with_msg.total_depthwise_reader_count(), 56);
    let site = |l: usize, v: usize| LoopSiteCoord::new(LayerIndex::new(l), VisitIndex::new(v));
    assert_eq!(
        collect_causal_downstream_queries(&bank_with_msg, site(23, 0), false)
            .unwrap()
            .unwrap()
            .nrows(),
        1
    );
    assert_eq!(
        collect_causal_downstream_queries(&bank_with_msg, site(22, 0), false)
            .unwrap()
            .unwrap()
            .nrows(),
        5
    );
    assert_eq!(
        collect_causal_downstream_queries(&bank_with_msg, site(17, 2), false)
            .unwrap()
            .unwrap()
            .nrows(),
        15
    );
    assert!(
        collect_causal_downstream_queries(&bank_with_msg, site(17, 1), false)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        collect_causal_downstream_queries(&bank_with_msg, site(17, 1), true)
            .unwrap()
            .unwrap()
            .nrows(),
        12
    );
    assert!(
        collect_causal_downstream_queries(&bank_no_msg, site(17, 1), true).is_err(),
        "include_cross_loop_messages=true must fail closed when message_input_queries is None"
    );

    let mut cal_data = rng.randn_vec(32 * d_site, 0.15);
    for r in 0..32 {
        (
            cal_data[r * d_site + 3],
            cal_data[r * d_site + 7],
            cal_data[r * d_site + 11],
        ) = (18.0, -14.0, 11.0);
    }
    let cal_states = StateMatrix::try_new("cal", 32, d_site, cal_data).unwrap();
    assert_eq!(
        &discover_top_k_rms_outlier_coords(&cal_states, 8).unwrap()[..3],
        &[3, 7, 11]
    );
    let merged = merge_outlier_coords_with_empirical(&cal_states, 8).unwrap();
    let sconv_site = ShortConvWeights::from_cursor_tap(vec![0.15; d_site], None, 4).unwrap();
    let v_blk = rng.randn_vec(d_site, 0.9);
    let h_fin = rng.randn_vec(d_site, 0.9);
    let nw_site = vec![1.0_f64; d_site];
    let up_site = rng.unit_vec(d_site);
    let un_site = rng.randn_mat(3, d_site, 0.4);
    let site_tgt = compute_causal_site_readout_target(
        site(22, 0),
        &bank_no_msg,
        &cal_states,
        8,
        &v_blk,
        &h_fin,
        0.35,
        &nw_site,
        &up_site,
        &un_site,
        0.2,
        &[-0.1; 3],
        &sconv_site,
        3.75,
    )
    .unwrap();
    let cq22 = collect_causal_downstream_queries(&bank_no_msg, site(22, 0), false)
        .unwrap()
        .unwrap();
    for r in 0..cq22.nrows() {
        assert!(dot_f64(cq22.row(r), &site_tgt.delta_v4).abs() < 1e-12);
    }
    assert!(merged.iter().all(|&c| site_tgt.w_down[c] == 0.0));
}

#[test]
fn root_cause_1_post_conv_calibrated_roundtrip_nullspace_and_static_export_cursor_parity() {
    let mut rng = DetRng::new(0xC0DA_2316);
    let d = 64usize;
    let base_e = 16usize;
    let moe_inter = 32usize;

    // Construct anisotropic `post_mlp_sconv` with:
    // - coord 5: exact zero `g_5 == 0.0` (`w_conv0 = -1.0`, matching `L11` singular tap!)
    // - coord 6: near-zero `g_6 == 0.0004 < 1e-3` (`L16` singular regime!)
    // - coords 7..14: negative `g_i < 0` (`w_conv0 = -2.4 -> g_i ≈ -0.626`)
    // - remaining coords: varied positive gains `g_i in [0.15, 1.35]`
    let mut w_conv0 = vec![0.35_f64; d];
    w_conv0[5] = -1.0;
    w_conv0[6] = -1.0 + 0.0004 * 5.0_f64.sqrt();
    for slot in &mut w_conv0[7..14] {
        *slot = -2.4;
    }
    for (idx, slot) in w_conv0[14..].iter_mut().enumerate() {
        *slot = -0.5 + 0.05 * (idx as f64);
    }
    let sconv23 = ShortConvWeights::from_cursor_tap(
        w_conv0.clone(),
        Some([vec![0.02; d], vec![-0.01; d], vec![0.005; d]]),
        4,
    )
    .unwrap();

    // Build synthetic 24-layer skeleton with this exact `L23` `ShortConv` & `56` reader queries:
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("rc1_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": d,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 24,
                "n_routed_experts": base_e,
                "num_experts_per_tok": 8,
                "conv_kernel_size": 4,
                "unpadded_vocab_size": 128
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut items: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            Dtype::BF16,
            vec![128, d],
            bf16_bytes(&rng.randn_vec(128 * d, 0.2)),
        ),
        (
            "lm_head.weight".into(),
            Dtype::BF16,
            vec![128, d],
            bf16_bytes(&rng.randn_vec(128 * d, 0.2)),
        ),
        (
            "model.norm.weight".into(),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ),
        (
            "model.final_input.query".into(),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.35)),
        ),
        (
            "model.message_input.query".into(),
            Dtype::F32,
            vec![12, 4, d],
            f32_bytes(&rng.randn_vec(48 * d, 0.25)),
        ),
    ];
    for l in 0..24usize {
        if l > 0 {
            let qr = if l % 6 == 5 { 3 } else { 1 };
            items.push((
                format!("model.layers.{l}.attention_input.query"),
                Dtype::F32,
                if qr == 1 { vec![d] } else { vec![qr, d] },
                f32_bytes(&rng.randn_vec(qr * d, 0.3)),
            ));
        }
        items.push((
            format!("model.layers.{l}.mlp_input.query"),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.3)),
        ));
        items.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ));
        items.push((
            format!("model.layers.{l}.post_attention_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d, 1, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        let mlp_conv_flat: Vec<f64> = if l == 23 {
            (0..d)
                .flat_map(|i| [0.005, -0.01, 0.02, w_conv0[i]])
                .collect()
        } else {
            rng.randn_vec(d * 4, 0.1)
        };
        items.push((
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d, 1, 4],
            f32_bytes(&mlp_conv_flat),
        ));
        items.push((
            format!("model.layers.{l}.mlp.gate.weight"),
            Dtype::F32,
            vec![base_e, d],
            f32_bytes(&rng.randn_vec(base_e * d, 0.25)),
        ));
        items.push((
            format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
            Dtype::F32,
            vec![base_e],
            f32_bytes(&vec![-0.02; base_e]),
        ));
    }
    write_safetensors_items(&ckpt_dir.join("model.safetensors"), &items);
    let skel_path = tmp.path().join("rc1_skeleton.safetensors");
    extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    let skeleton = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();

    // Compile post-conv `compute_coda_l23_readout_target` + `InklingFullStackExoRecipe` against `skeleton.reader_query_bank`:
    let site_l23 = LoopSiteCoord::from_layer(LayerIndex::new(23));
    let prot_q = collect_causal_downstream_queries(&skeleton.reader_query_bank, site_l23, false)
        .unwrap()
        .unwrap();
    let prior_blocks = rng.randn_mat(4, d, 1.2);
    let v4_base = rng.randn_vec(d, 1.2);
    let mut stacked_5 = prior_blocks.as_slice().to_vec();
    stacked_5.extend_from_slice(&v4_base);
    let bar = block_attn_res_forward(
        &StateMatrix::try_new("b5", 5, d, stacked_5).unwrap(),
        prot_q.row(0),
        INKLING_RMS_EPS,
    )
    .unwrap();
    let u_pos = rng.unit_vec(d);
    let u_negs = rng.randn_mat(3, d, 0.4);

    let mk_cluster = |rng: &mut DetRng, n: usize, axis: usize| -> StateMatrix {
        let mut data = Vec::with_capacity(n * d);
        for _ in 0..n {
            let mut v = rng.randn_vec(d, 0.05);
            v[0] = 2.5;
            v[axis] = 3.0;
            data.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
        }
        StateMatrix::try_new("cl", n, d, data).unwrap()
    };
    let (x_pos, x_neg, x_bg) = (
        mk_cluster(&mut rng, 24, 16),
        mk_cluster(&mut rng, 24, 17),
        mk_cluster(&mut rng, 96, 18),
    );

    let guarded_outliers = sconv23.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN);
    let coda_opts = CodaReadoutOptions {
        target_logit_delta: 3.5,
        outlier_coords: guarded_outliers,
        precompensate_sconv: false,
        ..CodaReadoutOptions::default()
    };
    let y_norm23 =
        weighted_rms_norm(&bar.output, &skeleton.final_norm_weight, coda_opts.eps).unwrap();
    let raw_pos23 = dot_f64(&y_norm23, &u_pos);
    let raw_negs23: Vec<f64> = (0..u_negs.nrows())
        .map(|k| dot_f64(&y_norm23, u_negs.row(k)))
        .collect();
    let target23 = compute_coda_l23_readout_target(
        &v4_base,
        &bar.output,
        bar.alpha[4],
        &skeleton.final_norm_weight,
        &u_pos,
        &u_negs,
        raw_pos23,
        &raw_negs23,
        &sconv23,
        Some(&prot_q),
        &coda_opts,
    )
    .unwrap();
    assert!(target23.post_conv_calibrated);
    // Singular (`g_5 == 0`) & near-singular (`|g_6| < 1e-3`) coordinates are zeroed BEFORE nullspace projection:
    assert_eq!((target23.w_down[5], target23.w_down[6]), (0.0, 0.0));

    let mut full_prot_data = unweighted_rms_norm(&v4_base, coda_opts.eps);
    full_prot_data.extend_from_slice(prot_q.as_slice());
    let full_prot = StateMatrix::try_new(
        "payload_l23_protected",
        1 + prot_q.nrows(),
        d,
        full_prot_data,
    )
    .unwrap();

    let ob23 = InklingFullStackSiteObligation {
        obligation_id: "exo_payload_edit".to_string(),
        bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
        site: site_l23,
        disposition: FullStackSiteDisposition::Coda,
        diode: DiodeTargets::default(),
        x_pos,
        x_neg,
        x_bg,
        x_pos_other_passes: None,
        pos_group_ids: None,
        neg_group_ids: None,
        bg_group_ids: None,
        pair_midpoints: None,
        readout_w_down: target23.w_down,
        dynamic_outlier_k: None,
        post_conv_calibrated: target23.post_conv_calibrated,
    };
    let recipe = InklingFullStackExoRecipe::new(d, 32, vec![ob23]);
    let compiled =
        compile_inkling_full_stack_exo_manifest(&recipe, Vec::new(), Some(&skeleton.routers))
            .unwrap();

    let sconv_map = BTreeMap::from([(23usize, sconv23.clone())]);
    let pq_map = BTreeMap::from([(23usize, full_prot)]);
    let export_plan = build_inkling_export_plan(
        &compiled.manifest,
        InklingExportOptions {
            geometry: InklingExportGeometry::Checkpoint {
                shortconv: &sconv_map,
                reader_queries: &pq_map,
            },
            pad_to_multiple: Some(8),
            ..Default::default()
        },
    )
    .unwrap();

    // An already-masked singular tap does not establish orthogonality to a new causal reader.
    let bank = WireBankKey(CartridgeBank::ExoPayload(ExoChannel::Edit));
    let mut changed_reader = compiled.manifest.clone();
    let slots = changed_reader
        .banks
        .get_mut(&bank)
        .unwrap()
        .get_mut(&site_l23)
        .unwrap();
    slots[0].w_down[0][0] = 1.0;
    let mut reader = vec![0.0; d];
    reader[0] = 1.0;
    let readers = BTreeMap::from([(23, StateMatrix::from_rows("new_reader", &[reader]).unwrap())]);
    let projected = build_inkling_export_plan(
        &changed_reader,
        InklingExportOptions {
            geometry: InklingExportGeometry::Checkpoint {
                shortconv: &sconv_map,
                reader_queries: &readers,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(projected.appended_experts[0].slots[0].w_down[0].abs() < 1e-12);

    // 1. Fail-closed export without ShortConv weights when `post_conv_calibrated == true`:
    assert!(
        build_inkling_export_plan(&compiled.manifest, InklingExportOptions::default()).is_err()
    );

    // 2. Sidecar (`post_conv_calibrated == true`) passes `simulate_surgery_against_skeleton` with `< 1e-6` nullspace:
    let sidecar_spec =
        SkeletonSurgerySpec::from_wire_site_manifest(&compiled.manifest, 1e-6).unwrap();
    let sidecar_report = simulate_surgery_against_skeleton(&skeleton, &sidecar_spec).unwrap();
    assert!(sidecar_report.passed, "{sidecar_report:?}");
    assert!(sidecar_report.max_causal_reader_abs_cos < 1e-6);

    // 3. Static `.safetensors` lowering (`post_conv_calibrated == false`) ALSO passes `simulate_surgery_against_skeleton`
    //    AND produces identical post-conv cursor residual output AND positive target logit shift!
    let export_spec = SkeletonSurgerySpec::from_export_plan(&export_plan, 1e-6).unwrap();
    let export_report = simulate_surgery_against_skeleton(&skeleton, &export_spec).unwrap();
    assert!(export_report.passed, "{export_report:?}");
    assert!(export_report.max_causal_reader_abs_cos < 1e-6);

    let sidecar_entry = &compiled.manifest.banks
        [&WireBankKey(CartridgeBank::ExoPayload(ExoChannel::Edit))][&site_l23][0];
    let static_slot = &export_plan.appended_experts[0].slots[0];
    assert!(sidecar_entry.post_conv_calibrated && !static_slot.post_conv_calibrated);
    assert_eq!((static_slot.w_down[5], static_slot.w_down[6]), (0.0, 0.0));

    let sidecar_step: Vec<f64> = (0..d)
        .map(|i| f64::from(sidecar_entry.w_down[i][0]))
        .collect();
    let static_moe_out: Vec<f64> = static_slot.w_down.iter().map(|&v| f64::from(v)).collect();
    let static_post_conv: Vec<f64> = (0..d)
        .map(|i| sconv23.cursor_gain_at(i) * static_moe_out[i])
        .collect();
    for i in 0..d {
        assert!(
            (sidecar_step[i] - static_post_conv[i]).abs() < 1e-5,
            "coord {i} (g_i={}) sidecar={} != static_post_conv={}",
            sconv23.cursor_gain_at(i),
            sidecar_step[i],
            static_post_conv[i]
        );
    }

    let (margin_base, _) = coda_direct_readout_forward(
        &vec![0.0; d],
        &prior_blocks,
        &v4_base,
        prot_q.row(0),
        &skeleton.final_norm_weight,
        &u_pos,
        &u_negs,
        &sconv23,
        INKLING_LOGIT_SOFTCAP,
        INKLING_RMS_EPS,
    )
    .unwrap();
    let (margin_patched, _) = coda_direct_readout_forward(
        &static_moe_out,
        &prior_blocks,
        &v4_base,
        prot_q.row(0),
        &skeleton.final_norm_weight,
        &u_pos,
        &u_negs,
        &sconv23,
        INKLING_LOGIT_SOFTCAP,
        INKLING_RMS_EPS,
    )
    .unwrap();
    assert!(
        margin_patched > margin_base + 0.5,
        "expected positive target logit shift under anisotropic/negative/zero g_i, got {margin_base} -> {margin_patched}"
    );

    let plan2 = build_inkling_export_plan(
        &compiled.manifest,
        InklingExportOptions {
            geometry: InklingExportGeometry::Skeleton(&skeleton),
            pad_to_multiple: Some(8),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        plan2.appended_experts.len(),
        export_plan.appended_experts.len()
    );
}

#[test]
fn joint_128_plus_r_router_10k_zero_bg_leak_zener_diode_conformal_cv_and_kl_h() {
    let mut rng = DetRng::new(73);
    let d = 128usize;
    let mut rw_data = Vec::with_capacity(128 * d);
    for _ in 0..128 {
        rw_data.extend_from_slice(&rng.unit_vec(d));
    }
    let base_rw = StateMatrix::try_new("base_rw", 128, d, rw_data).unwrap();
    let mut base_rb: Vec<f64> = (0..128)
        .map(|i| 0.0010 - (i as f64) * (0.0460 / 127.0))
        .collect();
    base_rb[7] = -0.00246;
    for (k, slot) in base_rb.iter_mut().enumerate().skip(8) {
        *slot = -0.0030 - ((k - 8) as f64) * (0.0570 / 119.0);
    }
    base_rb[123] = -0.9773;

    let synth_normed =
        |rng: &mut DetRng, n: usize, sig_axis: Option<usize>, noise: f64| -> StateMatrix {
            let mut rows = Vec::with_capacity(n * d);
            for _ in 0..n {
                let mut v = rng.randn_vec(d, noise);
                v[0] += 3.2;
                if let Some(ax) = sig_axis {
                    v[ax] += 2.8;
                }
                rows.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
            }
            StateMatrix::try_new("sn", n, d, rows).unwrap()
        };

    let x_pos_fit = synth_normed(&mut rng, 48, Some(1), 0.06);
    let x_sib_fit = synth_normed(&mut rng, 48, Some(2), 0.06);
    let x_bg_fit = synth_normed(&mut rng, 256, None, 0.08);
    let x_bg_10k = synth_normed(&mut rng, 10_000, None, 0.08);
    let x_pos_eval = synth_normed(&mut rng, 200, Some(1), 0.06);

    assert!(
        audit_router_bias_candidate(-8.0, &base_rb, None, 8, 0.01)
            .unwrap()
            .is_deadlocked
    );
    assert!(matches!(
        compile_static_moe_router_row(
            &x_pos_fit,
            &x_bg_fit,
            &base_rw,
            &base_rb,
            Some(&x_sib_fit),
            &StaticRouterOptions {
                requested_bias: Some(-8.0),
                ..StaticRouterOptions::default()
            },
        )
        .unwrap_err(),
        InklingCompilerError::DeadlockedRouterBias(_)
    ));

    let r_res = compile_static_moe_router_row(
        &x_pos_fit,
        &x_bg_fit,
        &base_rw,
        &base_rb,
        Some(&x_sib_fit),
        &StaticRouterOptions::default(),
    )
    .unwrap();
    let mut wid_w_data = base_rw.as_slice().to_vec();
    wid_w_data.extend(r_res.router_weight.iter().map(|&v| f64::from(v)));
    let widened_w = StateMatrix::try_new("wid_w", 129, d, wid_w_data).unwrap();
    let mut widened_b = base_rb.clone();
    widened_b.push(r_res.router_bias);

    let bg_sim_10k = simulate_inkling_topk_router(
        &x_bg_10k,
        &widened_w,
        &widened_b,
        INKLING_TOP_K_EXPERTS,
        INKLING_ROUTED_SCALING_FACTOR,
    )
    .unwrap();
    assert_eq!(
        bg_sim_10k
            .topk_indices
            .iter()
            .filter(|idxs| idxs.contains(&128))
            .count(),
        0
    );
    let pos_sim = simulate_inkling_topk_router(
        &x_pos_eval,
        &widened_w,
        &widened_b,
        INKLING_TOP_K_EXPERTS,
        INKLING_ROUTED_SCALING_FACTOR,
    )
    .unwrap();
    assert_eq!(
        pos_sim
            .topk_indices
            .iter()
            .filter(|idxs| idxs.contains(&128))
            .count(),
        x_pos_eval.nrows()
    );

    // Joint `128 + R` (`R = 2` bimodal subcones) router simulation verification:
    let x_pos_b = synth_normed(&mut rng, 48, Some(3), 0.06);
    let x_pos_bimodal = StateMatrix::vstack("bimodal_pos", &[&x_pos_fit, &x_pos_b]).unwrap();
    let groups: Vec<usize> = (0..x_pos_bimodal.nrows()).map(|i| i % 6).collect();
    let neg_groups: Vec<usize> = (0..x_sib_fit.nrows()).map(|i| i % 6).collect();
    let bg_groups: Vec<usize> = (0..x_bg_fit.nrows()).map(|i| i % 6).collect();
    let mut w_down = vec![0.0_f64; d];
    w_down[10] = 1.5;
    let bundle = compile_inkling_zener_diode_slot(
        "exo_payload_fold",
        LayerIndex::new(23),
        CartridgeBank::ExoPayload(ExoChannel::Fold),
        None,
        &DiodeTargets::default(),
        &x_pos_bimodal,
        &x_sib_fit,
        &x_bg_fit,
        &w_down,
        None,
        Some(&groups),
        Some(&neg_groups),
        Some(&bg_groups),
        None,
        Some(&base_rw),
        Some(&base_rb),
        true,
    )
    .unwrap();
    assert_eq!(bundle.diagnostics.subcone_count, 2);
    assert!(bundle.diagnostics.gate1_passed);

    // Verify `mean_pos_route_weight` on subcone 0 matches joint `128 + 2 = 130` Top-8 simulation:
    let mut joint_130_w = base_rw.as_slice().to_vec();
    let mut joint_130_b = base_rb.clone();
    for s in 0..2 {
        joint_130_w.extend(
            bundle.slots[s]
                .router_weight
                .as_ref()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v)),
        );
        joint_130_b.push(f64::from(bundle.slots[s].router_bias.unwrap()));
    }
    let g0_on_fit: f64 = bundle.slots[0]
        .w_gate
        .iter()
        .zip(x_pos_fit.row(0))
        .map(|(&w, &x)| f64::from(w) * x)
        .sum();
    let x_sub0 = if g0_on_fit > 0.0 {
        &x_pos_fit
    } else {
        &x_pos_b
    };
    let joint_sim = simulate_inkling_topk_router(
        x_sub0,
        &StateMatrix::try_new("j130", 130, d, joint_130_w).unwrap(),
        &joint_130_b,
        INKLING_TOP_K_EXPERTS,
        INKLING_ROUTED_SCALING_FACTOR,
    )
    .unwrap();
    let joint_mean_w0: f64 = (0..x_sub0.nrows())
        .map(|r| {
            joint_sim.topk_indices[r]
                .iter()
                .position(|&idx| idx == 128)
                .map_or(0.0, |p| joint_sim.topk_weights[r][p])
        })
        .sum::<f64>()
        / (x_sub0.nrows() as f64);
    assert!(
        (bundle.router_results[0].mean_pos_route_weight - joint_mean_w0).abs() < 1e-6,
        "router_and_diode must simulate joint 128+R normalization: {} vs {}",
        bundle.router_results[0].mean_pos_route_weight,
        joint_mean_w0
    );

    // Full-rank `d = 416 > 384` Zener diode check:
    let d_wide = 416usize;
    let mut x_hi_pos = Vec::with_capacity(16 * d_wide);
    let mut x_hi_neg = Vec::with_capacity(16 * d_wide);
    let mut x_hi_bg = Vec::with_capacity(400 * d_wide);
    for r in 0..400 {
        let mut row = vec![0.0_f64; d_wide];
        row[r % 400] = 2.0;
        row[410] = rng.randn() * 0.01;
        x_hi_bg.extend_from_slice(&row);
    }
    for _ in 0..16 {
        let (mut rp, mut rn) = (rng.randn_vec(d_wide, 0.02), rng.randn_vec(d_wide, 0.02));
        rp[410] = 0.35;
        rn[410] = -0.35;
        rp[411] = 0.50;
        rn[411] = 0.50;
        x_hi_pos.extend_from_slice(&rp);
        x_hi_neg.extend_from_slice(&rn);
    }
    let mut wd_wide = vec![0.0_f64; d_wide];
    wd_wide[0] = 1.0;
    let wide_bundle = compile_inkling_zener_diode_slot(
        "full_rank_416",
        LayerIndex::new(23),
        CartridgeBank::ExoPayload(ExoChannel::Commit),
        None,
        &DiodeTargets::default(),
        &StateMatrix::try_new("hp", 16, d_wide, x_hi_pos).unwrap(),
        &StateMatrix::try_new("hn", 16, d_wide, x_hi_neg).unwrap(),
        &StateMatrix::try_new("hb", 400, d_wide, x_hi_bg).unwrap(),
        &wd_wide,
        None,
        Some(&[0usize; 16]),
        None,
        None,
        None,
        None,
        None,
        true,
    )
    .unwrap();
    assert!(
        wide_bundle.diagnostics.min_pos_gate >= 2.2
            && (0.8..=4.2).contains(&wide_bundle.diagnostics.mean_pos_gate)
            && wide_bundle.diagnostics.max_neg_gate <= -8.5 + 1e-6,
        "expected positive gates inside Zener Fisher window [0.8, 4.2] (got min={}, mean={}, max_neg={})",
        wide_bundle.diagnostics.min_pos_gate,
        wide_bundle.diagnostics.mean_pos_gate,
        wide_bundle.diagnostics.max_neg_gate,
    );

    // Conformal LRO-CV + `KL_H` syntax-dilution guard:
    assert!(verify_disjoint_repo_groups(&[0, 1, 2], &[3, 4]).is_ok());
    assert!(verify_disjoint_repo_groups(&[0, 1, 2], &[2, 4]).is_err());
    assert!(
        SplitConformalThreshold::calibrate(
            &vec![-9.0; 400],
            None,
            MAX_GATE1_CONFORMAL_ALPHA + 0.001,
            false
        )
        .unwrap()
        .verify_gate1()
        .is_err()
    );
    assert!(
        SplitConformalThreshold::calibrate(&vec![-9.0; 50], None, DEFAULT_CONFORMAL_ALPHA, false)
            .unwrap()
            .verify_gate1()
            .is_err()
    );

    let d_cv = 32usize;
    let (mut pos_cv, mut neg_cv, mut bg_cv) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pos_repos, mut neg_repos, mut bg_repos) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..40 {
        let (mut vp, mut vn) = (rng.randn_vec(d_cv, 0.08), rng.randn_vec(d_cv, 0.08));
        vp[0] += 2.6;
        vp[1] += 2.4;
        vn[0] += 2.6;
        vn[2] += 2.4;
        pos_cv.extend_from_slice(&unweighted_rms_norm(&vp, INKLING_RMS_EPS));
        neg_cv.extend_from_slice(&unweighted_rms_norm(&vn, INKLING_RMS_EPS));
        pos_repos.push(r % 4);
        neg_repos.push(r % 4);
    }
    for r in 0..400 {
        let mut vb = rng.randn_vec(d_cv, 0.10);
        vb[0] += 2.6;
        bg_cv.extend_from_slice(&unweighted_rms_norm(&vb, INKLING_RMS_EPS));
        bg_repos.push(r % 4);
    }
    let cv_rep = evaluate_conformal_diode_repo_cv(
        &StateMatrix::try_new("cp", 40, d_cv, pos_cv).unwrap(),
        &pos_repos,
        &StateMatrix::try_new("cn", 40, d_cv, neg_cv).unwrap(),
        &neg_repos,
        &StateMatrix::try_new("cb", 400, d_cv, bg_cv).unwrap(),
        &bg_repos,
        &DiodeTargets::default(),
        DEFAULT_CONFORMAL_ALPHA,
    )
    .unwrap();
    assert!(cv_rep.gate1_conformal_passed && (cv_rep.out_of_fold_pos_tpr - 1.0).abs() < 1e-12);

    // [witness M-2]: A spurious repo-memorizing feature (orthogonal axes per repo with zero cross-repo
    // invariant signal) MUST fail Leave-Repo-Out conformal Gate-1 once `pos`, `neg`, and `bg` hold out each repo!
    let (mut sp_pos, mut sp_neg, mut sp_bg) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sp_pr, mut sp_nr, mut sp_br) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..40 {
        let repo = r % 2;
        let (mut vp, mut vn) = (rng.randn_vec(d_cv, 0.05), rng.randn_vec(d_cv, 0.05));
        vp[0] += 2.5;
        vn[0] += 2.5;
        let sign = if repo == 0 { 1.0 } else { -1.0 };
        vp[4] += 2.6 * sign;
        vn[4] -= 2.6 * sign;
        sp_pos.extend_from_slice(&unweighted_rms_norm(&vp, INKLING_RMS_EPS));
        sp_neg.extend_from_slice(&unweighted_rms_norm(&vn, INKLING_RMS_EPS));
        sp_pr.push(repo);
        sp_nr.push(repo);
    }
    for r in 0..400 {
        let mut vb = rng.randn_vec(d_cv, 0.08);
        vb[0] += 2.5;
        sp_bg.extend_from_slice(&unweighted_rms_norm(&vb, INKLING_RMS_EPS));
        sp_br.push(r % 2);
    }
    let sp_rep = evaluate_conformal_diode_repo_cv(
        &StateMatrix::try_new("spp", 40, d_cv, sp_pos).unwrap(),
        &sp_pr,
        &StateMatrix::try_new("spn", 40, d_cv, sp_neg).unwrap(),
        &sp_nr,
        &StateMatrix::try_new("spb", 400, d_cv, sp_bg).unwrap(),
        &sp_br,
        &DiodeTargets::default(),
        DEFAULT_CONFORMAL_ALPHA,
    )
    .unwrap();
    assert!(
        !sp_rep.gate1_conformal_passed,
        "flipped per-repo shortcut must fail LRO-CV Gate-1"
    );

    let (mut p_d, mut qb_d, mut qg_d) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..99 {
        let syn = [1.0 - 3e-12, 1e-12, 1e-12, 1e-12];
        p_d.extend_from_slice(&syn);
        qb_d.extend_from_slice(&syn);
        qg_d.extend_from_slice(&syn);
    }
    p_d.extend_from_slice(&[0.25; 4]);
    qb_d.extend_from_slice(&[0.45, 0.15, 0.20, 0.20]);
    qg_d.extend_from_slice(&[0.255, 0.245, 0.250, 0.250]);
    let p_m = StateMatrix::try_new("pm", 100, 4, p_d).unwrap();
    let bad_kl = shannon_entropy_weighted_kl_from_probs(
        &p_m,
        &StateMatrix::try_new("qb", 100, 4, qb_d).unwrap(),
        DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    )
    .unwrap();
    assert!(
        bad_kl.unweighted_mean_kl_nats < DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS
            && bad_kl.kl_h_nats > 0.08
            && !bad_kl.within_budget
    );
    assert!(
        shannon_entropy_weighted_kl_from_probs(
            &p_m,
            &StateMatrix::try_new("qg", 100, 4, qg_d).unwrap(),
            DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS
        )
        .unwrap()
        .within_budget
    );
    let bl = rng.randn_mat(8, 12, 1.5);
    assert!(
        shannon_entropy_weighted_kl_from_logits(
            &bl,
            &bl,
            Some(INKLING_LOGIT_SOFTCAP),
            DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS
        )
        .unwrap()
        .kl_h_nats
            < 1e-14
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 36, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn vovk_conformal_threshold_proptest(
        n_bg in 200usize..420,
        alpha_milli in 3usize..=5,
        seed in 1u64..10_000,
    ) {
        let mut rng = DetRng::new(seed);
        let alpha = (alpha_milli as f64) * 0.001;
        let bg_scores: Vec<f64> = (0..n_bg).map(|_| -9.5 + rng.randn() * 0.35).collect();
        let pos_scores: Vec<f64> = (0..24).map(|_| 6.8 + rng.randn() * 0.25).collect();
        let conf = SplitConformalThreshold::calibrate(&bg_scores, Some(&pos_scores), alpha, false).unwrap();
        let m = n_bg + 1;
        let expected_fpr = ((m - conf.rank_index_1based.min(m)) as f64) / (m as f64);
        prop_assert!((conf.certified_fpr_bound - expected_fpr).abs() < 1e-15);
        if m as f64 * alpha >= 1.0 {
            prop_assert!(conf.verify_gate1().is_ok());
            prop_assert_eq!(conf.empirical_tpr, Some(1.0));
        }
    }
}

#[test]
fn root_cause_2_multidepth_15_token_isa_norm268_anisotropic_embed_norm_softcap_and_zero_carrier_skew()
 {
    let isa_bounds = verify_exo_isa_in_bounds().unwrap();
    assert_eq!(isa_bounds.cloned_channels.len(), 12);
    assert_eq!(isa_bounds.native_channel, ExoChannel::Python);
    assert_eq!(isa_bounds.cloned_roles.len(), 2);
    assert_eq!(ExoRoleEnvelope::Child.donor_token_id(), TOK_MESSAGE_TOOL);
    assert_eq!(ExoRoleEnvelope::Parent.donor_token_id(), TOK_MESSAGE_USER);
    assert_eq!(
        ExoChannel::Fold.embed_donor_token_id(),
        TOK_INVOKE_TOOL_TEXT
    );
    assert_eq!(
        ExoChannel::Fold.unembed_donor_token_id(),
        TOK_INVOKE_TOOL_TEXT
    );

    let mut rng = DetRng::new(1009);
    let raw_2304 = rng.randn_vec(INKLING_HIDDEN_SIZE, 0.37);
    assert!((l2_norm(&project_embed_to_modula_sphere(&raw_2304).unwrap()) - 48.0).abs() < 1e-12);
    assert!((l2_norm(&project_unembed_to_unit_sphere(&raw_2304).unwrap()) - 1.0).abs() < 1e-12);

    // Full padded `INKLING_VOCAB_SIZE = 201_024` with realistic `||norm_w||_2 ≈ 268`,
    // strongly anisotropic `embed_norm_w` (`|w_0| = 1e-6 < 1e-4` guard + `1000x` scale),
    // `-14.0` `{200049 vs 200057}` donor handicap, and `30 * tanh(z/30)` softcapping!
    let d = 48usize;
    let mut embed_data = vec![0.0_f64; INKLING_VOCAB_SIZE * d];
    let mut unembed_data = vec![0.0_f64; INKLING_VOCAB_SIZE * d];
    for row in (0..400).chain(199_998..INKLING_VOCAB_SIZE) {
        let re = project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap();
        let ru = project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap();
        embed_data[row * d..(row + 1) * d].copy_from_slice(&re);
        unembed_data[row * d..(row + 1) * d].copy_from_slice(&ru);
    }
    for row in 400..199_998 {
        let col = row % d;
        embed_data[row * d + col] = (d as f64).sqrt();
        unembed_data[row * d + col] = -0.35;
    }

    // Realistic `||norm_w||_2 == 268.0`:
    let raw_nw: Vec<f64> = (0..d)
        .map(|j| 1.0 + 0.15 * ((j % 7) as f64 - 3.0))
        .collect();
    let nw_scale = 268.0 / l2_norm(&raw_nw);
    let norm_w: Vec<f64> = raw_nw.into_iter().map(|w| w * nw_scale).collect();
    assert!((l2_norm(&norm_w) - 268.0).abs() < 1e-9);

    // Anisotropic `embed_norm_w`: coord 0 is near-singular `1e-6` (`< 1e-4` guard!), coord 1 is `50.0`, rest span `[0.05, 8.0]`:
    let mut embed_norm_w: Vec<f64> = (0..d).map(|j| 0.05 + 0.18 * (j as f64)).collect();
    embed_norm_w[0] = 1e-6;
    embed_norm_w[1] = 50.0;

    let mut cursor_axis = vec![0.0_f64; d];
    cursor_axis[2] = 3.0;
    let mut bg_axis = vec![0.0_f64; d];
    bg_axis[3] = 3.0;
    let mut v_depth = vec![0.0_f64; d];
    v_depth[4] = 2.6;

    // Set unit-sphere donors `200049` and `200057` so their softcapped logits on `y_cursor_ref` differ by ~14 logits:
    let y_cursor_ref = weighted_rms_norm(&cursor_axis, &norm_w, INKLING_RMS_EPS).unwrap();
    let mu_hat = normalize_unit_vec(&y_cursor_ref).unwrap();
    let mut perp_seed = vec![0.0_f64; d];
    perp_seed[30] = 1.0;
    let perp_a = normalize_unit_vec(
        &(0..d)
            .map(|j| perp_seed[j] - dot_f64(&perp_seed, &mu_hat) * mu_hat[j])
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for (tok_id, alpha_d) in [
        (TOK_INVOKE_TOOL_JSON, -0.04_f64),
        (TOK_INVOKE_TOOL_TEXT, -0.10_f64),
    ] {
        let p_sc = (1.0 - alpha_d * alpha_d).sqrt();
        for j in 0..d {
            unembed_data[(tok_id as usize) * d + j] = p_sc * perp_a[j] + alpha_d * mu_hat[j];
        }
    }

    let embed_w = StateMatrix::try_new("ew", INKLING_VOCAB_SIZE, d, embed_data).unwrap();
    let unembed_w = StateMatrix::try_new("uw", INKLING_VOCAB_SIZE, d, unembed_data).unwrap();

    let tint_ch: BTreeMap<ExoChannel, Vec<u32>> = ExoChannel::ALL
        .into_iter()
        .enumerate()
        .map(|(i, ch)| (ch, vec![50 + (2 * i as u32), 51 + (2 * i as u32)]))
        .collect();
    let tint_ro: BTreeMap<ExoRoleEnvelope, Vec<u32>> = ExoRoleEnvelope::ALL
        .into_iter()
        .enumerate()
        .map(|(i, r)| (r, vec![200 + (2 * i as u32)]))
        .collect();

    let mut ch_dirs = BTreeMap::new();
    for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
        let mut dir = vec![0.0_f64; d];
        dir[6 + idx] = 2.5;
        ch_dirs.insert(ch, dir);
    }

    let depth_levels = [
        (IsaDepthBucket::Turn1, -1.0_f64),
        (IsaDepthBucket::Turn4, 0.0_f64),
        (IsaDepthBucket::Turn7Plus, 1.25_f64),
    ];
    let (mut h_pos_map, mut depth_buckets_by_ch, mut group_ids_by_ch) =
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for ch in ExoChannel::ALL {
        let (mut rows, mut buckets, mut groups) = (
            Vec::with_capacity(18 * d),
            Vec::with_capacity(18),
            Vec::with_capacity(18),
        );
        for grp in 0..6usize {
            for &(bucket, d_mult) in &depth_levels {
                for j in 0..d {
                    rows.push(
                        cursor_axis[j] + ch_dirs[&ch][j] + d_mult * v_depth[j] + rng.randn() * 0.06,
                    );
                }
                buckets.push(bucket);
                groups.push(grp);
            }
        }
        h_pos_map.insert(ch, StateMatrix::try_new("md_pos", 18, d, rows).unwrap());
        depth_buckets_by_ch.insert(ch, buckets);
        group_ids_by_ch.insert(ch, groups);
    }
    let mut bg_rows = Vec::with_capacity(180 * d);
    for r in 0..180 {
        let d_mult = depth_levels[r % 3].1;
        for j in 0..d {
            bg_rows.push(bg_axis[j] + d_mult * v_depth[j] + rng.randn() * 0.12);
        }
    }
    let h_bg = StateMatrix::try_new("md_bg", 180, d, bg_rows).unwrap();

    // Neutral Turn-1 carrier states (`y_neut`):
    let mut carrier_rows = Vec::with_capacity(48 * d);
    for _ in 0..48 {
        for &c_val in cursor_axis.iter().take(d) {
            carrier_rows.push(c_val + rng.randn() * 0.04);
        }
    }
    let carrier_states = StateMatrix::try_new("md_carrier", 48, d, carrier_rows).unwrap();

    let probe = probe_h_final_channel_separability(
        &h_pos_map,
        Some(&norm_w),
        Some(&group_ids_by_ch),
        1e-2,
        INKLING_RMS_EPS,
    )
    .unwrap();
    assert!((probe.cv_top1_acc - 1.0).abs() < 1e-12);

    let mut md_meta = MultiDepthVocabMetadata::new(depth_buckets_by_ch);
    md_meta.group_ids_by_channel = Some(group_ids_by_ch);
    let patches = compile_exo_isa_vocab_patches_multidepth(
        &embed_w,
        &unembed_w,
        &tint_ch,
        &tint_ro,
        Some(&h_pos_map),
        Some(&h_bg),
        Some(&norm_w),
        Some(&embed_norm_w),
        Some(&carrier_states),
        Some(&md_meta),
        &VocabIsaCompileOptions::default(),
    )
    .unwrap();
    assert_eq!(patches.len(), 15);

    let mut ch_unembed = BTreeMap::new();
    let mut role_patches = Vec::new();
    for vp in &patches {
        verify_modula_vocab_patch_norms(
            &VocabRowPatchSpec {
                token_id: safetensors_surgeon::ExoPatchableTokenId::try_new(vp.token_id).unwrap(),
                embed_row: vp.embed_row.clone(),
                unembed_row: vp.unembed_row.clone(),
            },
            d,
            1e-5,
        )
        .unwrap();
        // Near-singular `|embed_norm_w[0]| = 1e-6 < 1e-4` must be guarded to `0.0` on all 14 cloned tokens:
        if vp.token_id != ExoChannel::Python.token_id() {
            assert_eq!(vp.embed_row[0], 0.0);
        }
        if let Some(ch_name) = vp.label.strip_prefix("channel:") {
            let ch = ExoChannel::parse_flexible(ch_name).unwrap();
            let u_f64: Vec<f64> = vp
                .unembed_row
                .as_ref()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            ch_unembed.insert(ch, u_f64);
        } else {
            role_patches.push(vp);
        }
    }
    assert_eq!((ch_unembed.len(), role_patches.len()), (13, 2));
    for rp in &role_patches {
        assert!(
            rp.unembed_row.is_none(),
            "role tokens 200042/200044 must keep unembed_row == None"
        );
        if rp.token_id == ExoRoleEnvelope::Child.token_id() {
            assert_eq!(rp.donor_token_id, TOK_MESSAGE_TOOL);
        } else if rp.token_id == ExoRoleEnvelope::Parent.token_id() {
            assert_eq!(rp.donor_token_id, TOK_MESSAGE_USER);
        }
    }

    // Verify `0.0` (`< 1e-5` post-`f32` serialization!) neutral-carrier softcapped logit skew across ALL 13 opcodes!
    let mut y_neut_mean = vec![0.0_f64; d];
    for r in 0..carrier_states.nrows() {
        let yn = weighted_rms_norm(carrier_states.row(r), &norm_w, INKLING_RMS_EPS).unwrap();
        for j in 0..d {
            y_neut_mean[j] += yn[j] / (carrier_states.nrows() as f64);
        }
    }
    let softcap = |z: f64| INKLING_LOGIT_SOFTCAP * (z / INKLING_LOGIT_SOFTCAP).tanh();
    let ch_soft_logits: Vec<f64> = ch_unembed
        .values()
        .map(|u| softcap(dot_f64(&y_neut_mean, u)))
        .collect();
    let max_sc = ch_soft_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let min_sc = ch_soft_logits.iter().copied().fold(f64::INFINITY, f64::min);
    let carrier_skew = max_sc - min_sc;
    assert!(
        carrier_skew < 2e-5,
        "expected ~0.0 neutral-carrier skew across all 13 ExoChannel opcodes (only f32 rounding), got {carrier_skew:.6e}"
    );

    // Verify exact softcapped joint softmax partition conservation against `{200049, 200057}`:
    let z_don_json = softcap(dot_f64(
        &y_neut_mean,
        unembed_w.row(TOK_INVOKE_TOOL_JSON as usize),
    ));
    let z_don_text = softcap(dot_f64(
        &y_neut_mean,
        unembed_w.row(TOK_INVOKE_TOOL_TEXT as usize),
    ));
    let max_d = z_don_json.max(z_don_text);
    let lse_donors = max_d + ((z_don_json - max_d).exp() + (z_don_text - max_d).exp()).ln();
    let lse_isa = max_sc
        + ch_soft_logits
            .iter()
            .map(|&z| (z - max_sc).exp())
            .sum::<f64>()
            .ln();
    assert!(
        (lse_isa - lse_donors).abs() < 1e-4,
        "lse_isa={lse_isa} vs lse_donors={lse_donors}"
    );

    // Verify 13/13 held-out top-1 accuracy under `30 * tanh(z/30)` across Turn 1 / 4 / 7+ depth drift:
    for target_ch in ExoChannel::ALL {
        for d_mult in [-1.6_f64, 0.0, 1.8] {
            for _ in 0..6 {
                let h: Vec<f64> = (0..d)
                    .map(|j| {
                        cursor_axis[j]
                            + ch_dirs[&target_ch][j]
                            + d_mult * v_depth[j]
                            + rng.randn() * 0.06
                    })
                    .collect();
                let y = weighted_rms_norm(&h, &norm_w, INKLING_RMS_EPS).unwrap();
                let pred = ExoChannel::ALL
                    .into_iter()
                    .max_by(|a, b| {
                        softcap(dot_f64(&y, &ch_unembed[a]))
                            .total_cmp(&softcap(dot_f64(&y, &ch_unembed[b])))
                    })
                    .unwrap();
                assert_eq!(pred, target_ch);
            }
        }
    }

    // Zero-resize `safetensors_surgeon::inkling::patch_inkling_tokenizer_dir` check:
    let tok_tmp = tempfile::tempdir().unwrap();
    let (tok_in, tok_out) = (tok_tmp.path().join("in"), tok_tmp.path().join("out"));
    std::fs::create_dir_all(&tok_in).unwrap();
    let added: Vec<serde_json::Value> = (199_998..INKLING_UNPADDED_VOCAB_SIZE as u32)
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
    let dec: serde_json::Map<String, serde_json::Value> = added
        .iter()
        .map(|item| {
            (
                item["id"].as_u64().unwrap().to_string(),
                serde_json::json!({"content": item["content"], "special": true}),
            )
        })
        .collect();
    std::fs::write(
        tok_in.join("tokenizer.json"),
        serde_json::json!({"added_tokens": added, "model": {"vocab": {"hello": 0}}}).to_string(),
    )
    .unwrap();
    std::fs::write(
        tok_in.join("tokenizer_config.json"),
        serde_json::json!({"vocab_size": INKLING_UNPADDED_VOCAB_SIZE, "added_tokens_decoder": dec})
            .to_string(),
    )
    .unwrap();
    let specs = canonical_exo_isa_tokenizer_rewrite_specs().unwrap();
    let rewritten =
        safetensors_surgeon::inkling::patch_inkling_tokenizer_dir(&tok_in, &tok_out, &specs)
            .unwrap();
    assert_eq!(rewritten.len(), 14);
    assert!(!rewritten.contains_key(&(TOK_IMAGE_PLACEHOLDER as usize)));
}

#[test]
fn full_stack_pass_bifurcated_k_div_manifest_and_law7_mxfp8_alcoves() {
    let mut rng = DetRng::new(509);
    let d = 64usize; // divisible by 32 for MXFP8
    let site = |l: usize, v: usize| LoopSiteCoord::new(LayerIndex::new(l), VisitIndex::new(v));

    assert_eq!(CorePassRegime::TelegraphP12.pass_scale(), [1.0, 1.0, 0.0]);
    assert_eq!(CorePassRegime::ReadoutP3.pass_scale(), [0.0, 0.0, 1.0]);
    assert!(
        CorePassRegime::TelegraphP12
            .validate_core_site(site(17, 2))
            .is_err()
    );
    assert!(
        CorePassRegime::ReadoutP3
            .validate_core_site(site(17, 1))
            .is_err()
    );
    assert!(
        FullStackSiteDisposition::Coda
            .validate_site(site(20, 0))
            .is_err()
    );
    assert_eq!(
        first_token_divergence(&[10, 20, 30, 40], &[10, 20, 99, 40]),
        Some(2)
    );

    let mut pairs = Vec::new();
    for pair_idx in 0..8usize {
        let tok_p = vec![100, 101, 102, 200_056, 300 + pair_idx as u32];
        let tok_f = vec![100, 101, 102, 200_057, 400 + pair_idx as u32];
        let (mut sp_rows, mut sf_rows) = (Vec::with_capacity(5 * d), Vec::with_capacity(5 * d));
        for k in 0..3 {
            let mut row = rng.randn_vec(d, 0.05);
            row[if k < 2 { 20 } else { 4 }] = if k < 2 { 5.0 } else { 2.8 };
            let normed = unweighted_rms_norm(&row, INKLING_RMS_EPS);
            sp_rows.extend_from_slice(&normed);
            sf_rows.extend_from_slice(&normed);
        }
        for _ in 3..5 {
            let (mut rp, mut rf) = (rng.randn_vec(d, 0.05), rng.randn_vec(d, 0.05));
            rp[5] = 2.8;
            rf[6] = 2.8;
            sp_rows.extend_from_slice(&unweighted_rms_norm(&rp, INKLING_RMS_EPS));
            sf_rows.extend_from_slice(&unweighted_rms_norm(&rf, INKLING_RMS_EPS));
        }
        pairs.push(CounterfactualSiblingPair {
            tokens_pass: tok_p,
            tokens_fail: tok_f,
            states_pass: StateMatrix::try_new("sp", 5, d, sp_rows).unwrap(),
            states_fail: StateMatrix::try_new("sf", 5, d, sf_rows).unwrap(),
            repo_group_id: pair_idx % 4,
        });
    }
    let split = distill_counterfactual_siblings_at_k_div(&pairs).unwrap();
    assert_eq!(split.k_divs, vec![3; 8]);
    assert!(
        (0..split.post_divergence_pass.nrows())
            .all(|r| split.post_divergence_pass.row(r)[20].abs() < 0.85)
    );

    let make_cluster = |rng: &mut DetRng, n: usize, coord: usize| -> StateMatrix {
        let mut data = Vec::with_capacity(n * d);
        for _ in 0..n {
            let mut v = rng.randn_vec(d, 0.05);
            v[0] += 3.2;
            v[coord] += 3.0;
            data.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
        }
        StateMatrix::try_new("cl", n, d, data).unwrap()
    };
    let (x_bg, x_neg) = (
        make_cluster(&mut rng, 120, 48),
        make_cluster(&mut rng, 24, 1),
    );
    let mut wd = vec![0.0_f64; d];
    wd[22..30].fill(0.45);
    let mut obligations = vec![
        InklingFullStackSiteObligation::role_slot(
            ExoRoleStance::Coordinator,
            site(15, 0),
            FullStackSiteDisposition::Core(CorePassRegime::TelegraphP12),
            make_cluster(&mut rng, 24, 8),
            x_neg.clone(),
            x_bg.clone(),
            None,
            None,
            wd.clone(),
            Some(8),
            true,
        ),
        InklingFullStackSiteObligation::role_slot(
            ExoRoleStance::Implementer,
            site(17, 2),
            FullStackSiteDisposition::Core(CorePassRegime::ReadoutP3),
            make_cluster(&mut rng, 24, 10),
            x_neg.clone(),
            x_bg.clone(),
            None,
            None,
            wd.clone(),
            Some(8),
            true,
        ),
    ];
    obligations.extend(
        InklingFullStackSiteObligation::tier2_from_counterfactual_pairs(
            ExoChannel::Fold,
            &pairs,
            site(23, 0),
            FullStackSiteDisposition::Coda,
            wd.clone(),
            x_bg.clone(),
            Some((
                site(16, 1),
                FullStackSiteDisposition::Core(CorePassRegime::TelegraphP12),
                x_neg.clone(),
                x_bg.clone(),
                wd,
            )),
            Some(8),
            true,
        )
        .unwrap(),
    );
    let mut base_rb = vec![-0.045_f64; 128];
    base_rb[10..26].fill(-0.0020);
    for &q in &[4usize, 8, 33, 39, 56, 78, 113, 122] {
        base_rb[q] = -0.50;
    }
    let mut routers = BTreeMap::new();
    for l_idx in [15usize, 16, 17, 22, 23] {
        let mut rw_d = Vec::with_capacity(128 * d);
        for _ in 0..128 {
            rw_d.extend_from_slice(&rng.randn_vec(d, 0.08));
        }
        routers.insert(
            l_idx,
            (
                StateMatrix::try_new("rw", 128, d, rw_d).unwrap(),
                base_rb.clone(),
            ),
        );
    }
    let fs_compiled = compile_inkling_full_stack_exo_manifest(
        &InklingFullStackExoRecipe::new(d, 64, obligations),
        Vec::new(),
        Some(&routers),
    )
    .unwrap();
    assert_eq!(
        fs_compiled.manifest.banks
            [&WireBankKey(CartridgeBank::ExoRole(ExoRoleStance::Coordinator))][&site(15, 0)][0]
            .pass_scale,
        PASS_SCALE_TELEGRAPH_P12
    );
    assert_eq!(
        fs_compiled.manifest.banks
            [&WireBankKey(CartridgeBank::ExoRole(ExoRoleStance::Implementer))][&site(17, 2)][0]
            .pass_scale,
        PASS_SCALE_READOUT_P3
    );
    assert!(
        fs_compiled
            .manifest
            .banks
            .contains_key(&WireBankKey(CartridgeBank::ExoPlan(ExoChannel::Fold)))
    );
    assert!(
        fs_compiled
            .manifest
            .banks
            .contains_key(&WireBankKey(CartridgeBank::ExoPayload(ExoChannel::Fold)))
    );
    assert!(
        !fs_compiled
            .manifest
            .banks
            .contains_key(&WireBankKey(CartridgeBank::OrientTrunk))
    );
    assert_eq!(
        WireSiteCartridgeManifestJson::from_json_str(
            &fs_compiled.manifest.to_json_pretty().unwrap()
        )
        .unwrap(),
        fs_compiled.manifest
    );

    // Law-7 `L23.{4, 39, 56, 122}` Biorthogonal Quartet + `L22.e113` `MXFP8` roundtrip (`tensor_byte_delta == 0`):
    let (base_rw, _) = &routers[&23];
    let x_green = make_cluster(&mut rng, 32, 1);
    let safe_coords: Vec<usize> = (10..d)
        .filter(|c| !EMPIRICAL_OUTLIER_COORDS.contains(c))
        .collect();
    let quartet_rooms: [AlcoveRoomObligation; 4] = std::array::from_fn(|q_idx| {
        let mut wdq = vec![0.0_f64; d];
        wdq[safe_coords[q_idx]] = 1.5;
        AlcoveRoomObligation::from_verified_alcove(
            L23_LAW7_QUARTET_ALCOVES[q_idx],
            make_cluster(&mut rng, 28, 2 + q_idx),
            wdq,
        )
    });
    let mut bad_q = quartet_rooms.clone();
    bad_q[0].expert_index = ExpertIndex::try_from(5).unwrap();
    assert!(compile_law7_l23_quartet(&bad_q, &x_green, &x_bg, base_rw, &base_rb).is_err());
    let quartet =
        compile_law7_l23_quartet(&quartet_rooms, &x_green, &x_bg, base_rw, &base_rb).unwrap();
    assert!(quartet.audit.law7_passed && quartet.audit.max_off_diagonal_crosstalk_rate == 0.0);

    let mut wd_creek = vec![0.0_f64; d];
    wd_creek[safe_coords[4]] = 1.4;
    let creek = compile_biorthogonal_layer_alcoves(
        LayerIndex::new(22),
        64,
        &[AlcoveRoomObligation::from_verified_alcove(
            VerifiedQuietAlcove::L22Expert113,
            make_cluster(&mut rng, 28, 7),
            wd_creek,
        )],
        &x_green,
        &x_bg,
        base_rw,
        &base_rb,
        &StaticRouterOptions::default(),
    )
    .unwrap();
    let mut all_alcoves = creek.alcoves;
    all_alcoves.extend(quartet.alcoves);
    let alcove_plan = build_inkling_alcove_patch_plan(d, all_alcoves, &[]).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let (in_dir, out_dir) = (tmp.path().join("in"), tmp.path().join("out"));
    std::fs::create_dir_all(&in_dir).unwrap();
    let (gu_q, gu_sc) = quantize_mxfp8_1x32(&vec![0.02_f32; 128 * 128 * d]).unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(&vec![-0.01_f32; 128 * d * 64]).unwrap();
    let mut raw_tensors = Vec::new();
    for l in [22usize, 23] {
        raw_tensors.extend([
            (
                format!("model.llm.layers.{l}.mlp.gate.weight"),
                Dtype::BF16,
                vec![128, d],
                bf16_bytes(base_rw.as_slice()),
            ),
            (
                format!("model.llm.layers.{l}.mlp.gate.bias"),
                Dtype::F32,
                vec![128],
                f32_bytes(&base_rb),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
                Dtype::F8_E4M3,
                vec![128, 128, d],
                gu_q.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w13_weight_scale"),
                Dtype::U8,
                vec![128, 128, d / 32],
                gu_sc.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w2_weight"),
                Dtype::F8_E4M3,
                vec![128, d, 64],
                dn_q.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w2_weight_scale"),
                Dtype::U8,
                vec![128, d, 2],
                dn_sc.clone(),
            ),
        ]);
    }
    write_safetensors_items(&in_dir.join("model.safetensors"), &raw_tensors);
    let receipt = apply_checkpoint_patch(
        &in_dir,
        &out_dir,
        &alcove_plan.into_patch_plan(&in_dir).unwrap(),
    )
    .unwrap();
    assert_eq!(receipt.tensor_byte_delta, 0);
    let st_bytes = std::fs::read(out_dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&st_bytes).unwrap();
    let dn_l23 = dequantize_mxfp8_1x32(
        st.tensor("model.llm.layers.23.mlp.experts.w2_weight")
            .unwrap()
            .data(),
        st.tensor("model.llm.layers.23.mlp.experts.w2_weight_scale")
            .unwrap()
            .data(),
    )
    .unwrap();
    assert_eq!(dn_l23[4 * d * 64], 0.0);
}

#[test]
fn inkling_tml_raw_and_hf_skeleton_extraction_unpadded_f8_vocab_and_simulation() {
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.attn_queries.0").as_deref(),
        Some("model.layers.1.attention_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.output_query").as_deref(),
        Some("model.final_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.mlp_sconv.weight").as_deref(),
        Some("model.layers.5.post_mlp_convolution.conv1d.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.6.controllers.mlp.gain_weight")
            .as_deref(),
        Some("model.layers.6.mlp_message_gate.message_gate_proj.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.visual.backbone.layers.0.ln_1.weight"),
        None
    );

    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("tml_raw_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    let (d, base_e, moe_inter, unpadded_vocab, padded_vocab) =
        (64usize, 16usize, 32usize, 120usize, 160usize);
    let mut rng = DetRng::new(0x7A12_A404);
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": d, "moe_intermediate_size": moe_inter, "num_hidden_layers": 24,
                "n_routed_experts": base_e, "num_experts_per_tok": 8, "conv_kernel_size": 4,
                "vocab_size": padded_vocab, "unpadded_vocab_size": unpadded_vocab
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut unembed_f8 = vec![encode_f8_e4m3fn(0.25); unpadded_vocab * d];
    unembed_f8.extend(std::iter::repeat_n(
        0x7fu8,
        (padded_vocab - unpadded_vocab) * d,
    ));
    let (q_mlp_vec, kv_vec) = (rng.randn_vec(24 * d, 0.25), rng.randn_vec(24 * d, 0.25));
    let mut shard1: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.llm.embed.weight".into(),
            Dtype::BF16,
            vec![padded_vocab, d],
            bf16_bytes(&rng.randn_vec(padded_vocab * d, 0.2)),
        ),
        (
            "model.llm.unembed.weight".into(),
            Dtype::F8_E4M3,
            vec![padded_vocab, d],
            unembed_f8,
        ),
        (
            "model.llm.norm.weight".into(),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ),
        (
            "model.llm.embed_norm.weight".into(),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ),
        (
            "model.llm.attn_res.output_query".into(),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.3)),
        ),
        (
            "model.llm.middle_cycle_cross_pass_queries".into(),
            Dtype::F32,
            vec![24, d],
            f32_bytes(&q_mlp_vec),
        ),
        (
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            Dtype::F32,
            vec![24, d],
            f32_bytes(&kv_vec),
        ),
    ];
    for l in 0..24usize {
        if l < 23 {
            let qr = if (l + 1) % 6 == 5 { 3 } else { 1 };
            shard1.push((
                format!("model.llm.attn_res.attn_queries.{l}"),
                Dtype::F32,
                if qr == 1 { vec![d] } else { vec![qr, d] },
                f32_bytes(&rng.randn_vec(qr * d, 0.3)),
            ));
        }
        shard1.push((
            format!("model.llm.attn_res.mlp_queries.{l}"),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.3)),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.mlp_norm.weight"),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.attn_norm.weight"),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.attn_sconv.weight"),
            Dtype::F32,
            vec![d, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
            Dtype::F32,
            vec![d, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.mlp.gate.weight"),
            Dtype::F32,
            vec![base_e, d],
            f32_bytes(&rng.randn_vec(base_e * d, 0.25)),
        ));
        shard1.push((
            format!("model.llm.layers.{l}.mlp.gate.bias"),
            Dtype::F32,
            vec![base_e],
            f32_bytes(&vec![-0.02; base_e]),
        ));
    }
    write_safetensors_items(&ckpt_dir.join("model-00001-of-00002.safetensors"), &shard1);

    let mut weight_map = serde_json::Map::new();
    for (k, _, _, _) in &shard1 {
        weight_map.insert(
            k.clone(),
            serde_json::json!("model-00001-of-00002.safetensors"),
        );
    }
    for l in 0..24usize {
        weight_map.insert(
            format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
            serde_json::json!("model-00002-of-00002.safetensors"),
        );
        weight_map.insert(
            format!("model.llm.layers.{l}.mlp.experts.w2_weight"),
            serde_json::json!("model-00002-of-00002.safetensors"),
        );
    }
    std::fs::write(
        ckpt_dir.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    let skel_path = tmp.path().join("tml_raw_skeleton.safetensors");
    let receipt = extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    assert_eq!(
        receipt.vocab_metadata.source_key_layout,
        SkeletonKeyLayout::TmlRaw
    );
    assert_eq!(
        receipt.vocab_metadata.lm_head_shape,
        vec![unpadded_vocab, d]
    );
    assert_eq!(
        (
            receipt.num_router_layers,
            receipt.num_shortconv_kernels,
            receipt.expert_tensors_skipped
        ),
        (24, 48, 48)
    );

    let skeleton = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();
    let msg_bank = skeleton
        .reader_query_bank
        .message_input_queries
        .as_ref()
        .unwrap();
    assert_eq!(msg_bank.nrows(), 48);
    assert!((msg_bank.row(0)[0] - f64::from(q_mlp_vec[0] as f32)).abs() < 1e-6);

    let site = LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(0));
    let causal_q = collect_causal_downstream_queries(&skeleton.reader_query_bank, site, true)
        .unwrap()
        .unwrap();
    let q_vecs: Vec<Vec<f64>> = (0..causal_q.nrows())
        .map(|r| causal_q.row(r).to_vec())
        .collect();
    let ortho_delta = project_orthogonal_two_pass(
        &rng.randn_vec(d, 1.0),
        &q_vecs,
        &EMPIRICAL_OUTLIER_COORDS,
        1e-12,
    )
    .unwrap();
    let sconv17 = &skeleton.post_mlp_sconv[&17];
    let w_down: Vec<f64> = (0..d)
        .map(|i| ortho_delta[i] / sconv17.cursor_gain_at(i))
        .collect();
    let sim_spec = SkeletonSurgerySpec {
        sites: vec![SkeletonSiteAuditSpec {
            label: "L17_p0_tml_raw".into(),
            site,
            replaced_expert_index: Some(4),
            router_row: Some(rng.unit_vec(d)),
            router_bias: Some(-0.15),
            w_gate: rng.unit_vec(d),
            w_up: rng.unit_vec(d),
            w_down,
            post_conv_calibrated: false,
            include_cross_loop_messages: true,
            x_pos_rows: None,
            x_bg_rows: None,
        }],
        nullspace_tol: DEFAULT_SKELETON_NULLSPACE_TOL,
        eps_bg: 0.005,
        top_k_override: None,
    };
    let report = simulate_surgery_against_skeleton(&skeleton, &sim_spec).unwrap();
    assert!(report.passed && report.max_causal_reader_abs_cos < 1e-12);

    // Falsifier: deadlocked `-8.0` router bias + unprojected `final_input.query` leak fails closed:
    let mut bad_spec = sim_spec;
    bad_spec.sites[0].router_bias = Some(-8.0);
    bad_spec.sites[0].w_down = skeleton.reader_query_bank.final_input_query.row(0).to_vec();
    let bad_rep = simulate_surgery_against_skeleton(&skeleton, &bad_spec).unwrap();
    assert!(
        !bad_rep.passed
            && !bad_rep.sites[0].causal_nullspace_passed
            && bad_rep.sites[0]
                .router_bias_audit
                .as_ref()
                .unwrap()
                .is_deadlocked
    );
}

#[test]
fn p0_2_single_row_kdiv_siblings_bg_precursor_dedup_and_zero_free_h_final_append() {
    use portia_compiler_inkling::d1_bundle::merge_episode_d1_bundle_into_root;
    use portia_compiler_inkling::{
        D1AppendBundleRequest, D1IncomingAnchor, D1StatesTensors, append_or_upsert_d1_bundle,
        load_hydrated_d1_bundle,
    };
    use portia_core::exo::{
        D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ExoAnchorKind, TrajectoryRole,
    };
    use portia_core::{AnchorId, AnchorParent, ExoRoleStance, TokenId};

    let tmp = tempfile::tempdir().unwrap();
    let d = 32usize;

    // 1. Single-row `KDiv` siblings (`parent_anchor == Root`) + dense 2-offset `[KDivPreCursor, KDiv]`
    //    with distinct vectors + guard against duplicated `KDivPreCursor == KDiv` entering `bg_idxs`:
    let make_vec = |seed_shift: usize, sign: f32| -> Vec<f32> {
        (0..d)
            .map(|c| {
                let phase = ((c + seed_shift) % 7) as f32 * 0.15 + 0.6;
                sign * phase
            })
            .collect()
    };
    let v_pass = make_vec(0, 1.5);
    let v_fail = make_vec(0, -1.5);
    let v_distinct_pre: Vec<f32> = (0..d)
        .map(|c| if c % 2 == 0 { 1.1 } else { -1.1 })
        .collect();

    // Build a 7-anchor D1 bundle:
    // - 0, 1: standalone `Root` single-row `KDiv` pass/fail siblings (`first_token_divergence == Some(0)`)
    // - 2, 3, 4, 5: dense 2-offset `[KDivPreCursor, KDiv]` pass/fail siblings where `anchor 2` (`KDivPreCursor`)
    //   intentionally duplicates `v_pass` (`anchor 3`), while `anchor 4` (`KDivPreCursor`) has distinct `v_distinct_pre`!
    //   Also include a genuine `TurnOpenThink` row `anchor 6` so disjoint `bg_idxs` remains non-empty while
    //   verifying `anchor 2` (`v_pass`) is NEVER admitted into `bg_idxs`!
    let v_open_bg: Vec<f32> = (0..d)
        .map(|c| if c % 3 == 0 { -0.9 } else { 0.45 })
        .collect();
    let all_vecs = [
        v_pass.clone(),         // 0: Root single-row KDiv pass
        v_fail.clone(),         // 1: Root single-row KDiv fail
        v_pass.clone(), // 2: KDivPreCursor with cloned `v_pass` (must be excluded from bg_idxs!)
        v_pass.clone(), // 3: KDiv pass
        v_distinct_pre.clone(), // 4: KDivPreCursor with distinct vector
        v_fail.clone(), // 5: KDiv fail
        v_open_bg.clone(), // 6: TurnOpenThink background
    ];
    let flat_mlp: Vec<f32> = all_vecs.iter().flat_map(|r| r.iter().copied()).collect();
    let flat_res = flat_mlp.clone();
    let hf_full: Vec<f32> = (0..(7 * d)).map(|i| 0.5 + (i as f32) * 0.01).collect();

    let bdir = tmp.path().join("p0_2_bundle");
    let mut init_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("fresh-vault-1".into()),
                task_id: Some("bandit-incremental-cache-control".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                trajectory_role: Some("cf_sibling:0".into()),
                channel: Some("edit".into()),
                emitted_token_id: Some(200050),
                h0_pass: Some(true),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                run_id: Some("fresh-vault-1".into()),
                task_id: Some("bandit-incremental-cache-control".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                trajectory_role: Some("cf_sibling:1".into()),
                channel: Some("bash".into()),
                emitted_token_id: Some(200049),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(2),
                parent_anchor_id: Some(6),
                run_id: Some("dense-2".into()),
                task_id: Some("happy-dom-101".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(2),
                tok_idx: Some(10),
                anchor_kind: Some("k_div_pre_cursor".into()),
                trajectory_role: Some("cf_sibling:0".into()),
                channel: Some("edit".into()),
                emitted_token_id: Some(100),
                h0_pass: Some(true),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(3),
                parent_anchor_id: Some(2),
                run_id: Some("dense-2".into()),
                task_id: Some("happy-dom-101".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(2),
                tok_idx: Some(11),
                anchor_kind: Some("k_div".into()),
                trajectory_role: Some("cf_sibling:0".into()),
                channel: Some("edit".into()),
                emitted_token_id: Some(201),
                h0_pass: Some(true),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(4),
                parent_anchor_id: Some(6),
                run_id: Some("dense-2".into()),
                task_id: Some("happy-dom-101".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(2),
                tok_idx: Some(10),
                anchor_kind: Some("k_div_pre_cursor".into()),
                trajectory_role: Some("cf_sibling:1".into()),
                channel: Some("edit".into()),
                emitted_token_id: Some(100),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(5),
                parent_anchor_id: Some(4),
                run_id: Some("dense-2".into()),
                task_id: Some("happy-dom-101".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(2),
                tok_idx: Some(11),
                anchor_kind: Some("k_div".into()),
                trajectory_role: Some("cf_sibling:1".into()),
                channel: Some("edit".into()),
                emitted_token_id: Some(202),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(6),
                run_id: Some("dense-2".into()),
                task_id: Some("happy-dom-101".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(0),
                tok_idx: Some(0),
                anchor_kind: Some("turn_open_think".into()),
                trajectory_role: Some("primary".into()),
                channel: Some("content_text".into()),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
        ],
        upsert_existing_ids: false,
        ..D1AppendBundleRequest::default()
    };
    init_req.states = Some(
        D1StatesTensors::from_f32_slices(vec![41_i16], 7, d, &flat_mlp, &flat_res, Some(&hf_full))
            .unwrap(),
    );
    append_or_upsert_d1_bundle(&bdir, &init_req).unwrap();

    let (loaded_anchors, hydrated) = load_hydrated_d1_bundle(&bdir).unwrap();
    assert!(hydrated.h_final_row(0).unwrap().is_some());

    let compiled = compile_inkling_from_d1_bundle(
        &loaded_anchors,
        &hydrated,
        None,
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(41),
            compile_vocab_isa: false,
            allow_unverified_gate1: true,
            ..D1BundleCompileOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        compiled.k_div_pairs_distilled, 2,
        "both Root single-row KDiv pair and ChildOf KDiv pair must distill cleanly"
    );
    let slot_bundle = compiled.slot_bundles.values().next().unwrap();
    assert!(
        slot_bundle.diagnostics.min_pos_gate > 2.5,
        "duplicated KDivPreCursor vector must be excluded from bg_idxs so min_pos_gate does not self-cancel (got {})",
        slot_bundle.diagnostics.min_pos_gate
    );
    assert!(
        slot_bundle.diagnostics.max_bg_abs_act < 0.05,
        "max_bg_abs_act must remain near zero without positive contamination (got {})",
        slot_bundle.diagnostics.max_bg_abs_act
    );

    // 2. Also verify dense 2-offset `[KDivPreCursor, KDiv]` when BOTH pass and fail pre-cursors carry distinct states:
    let dense_anchors = vec![
        D1AnchorRecord {
            anchor_id: AnchorId::new(0),
            parent_anchor_id: AnchorParent::Root,
            run_id: "r-dense".into(),
            task_id: "bandit-incremental-cache-control".into(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".into(),
            actor_id: "root".into(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 0,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
            episode_verdict: EpisodeH0Verdict::Failed,
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(1),
            parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(0)),
            run_id: "r-dense".into(),
            task_id: "bandit-incremental-cache-control".into(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".into(),
            actor_id: "root".into(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::KDivPreCursor,
            emitted_token_id: Some(TokenId::new(90)),
            episode_verdict: EpisodeH0Verdict::Passed,
            trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(2),
            parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(1)),
            run_id: "r-dense".into(),
            task_id: "bandit-incremental-cache-control".into(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".into(),
            actor_id: "root".into(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::KDiv,
            emitted_token_id: Some(TokenId::new(201)),
            episode_verdict: EpisodeH0Verdict::Passed,
            trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(3),
            parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(0)),
            run_id: "r-dense".into(),
            task_id: "bandit-incremental-cache-control".into(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".into(),
            actor_id: "root".into(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::KDivPreCursor,
            emitted_token_id: Some(TokenId::new(90)),
            episode_verdict: EpisodeH0Verdict::Failed,
            trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 1 },
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(4),
            parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(3)),
            run_id: "r-dense".into(),
            task_id: "bandit-incremental-cache-control".into(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".into(),
            actor_id: "root".into(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::KDiv,
            emitted_token_id: Some(TokenId::new(202)),
            episode_verdict: EpisodeH0Verdict::Failed,
            trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 1 },
            ..D1AnchorRecord::default()
        },
    ];
    let dense_dir = tmp.path().join("dense_bundle");
    let dense_vecs: Vec<f32> = [
        v_open_bg.clone(),
        v_distinct_pre.clone(),
        v_pass.clone(),
        v_distinct_pre.clone(),
        v_fail.clone(),
    ]
    .iter()
    .flat_map(|r| r.iter().copied())
    .collect();
    let dense_st =
        D1StatesTensors::from_f32_slices(vec![41_i16], 5, d, &dense_vecs, &dense_vecs, None)
            .unwrap();
    portia_compiler_inkling::write_d1_bundle(&dense_dir, &dense_anchors, &dense_st, &[], &[])
        .unwrap();
    let (_, dense_hyd) = load_hydrated_d1_bundle(&dense_dir).unwrap();
    let dense_compiled = compile_inkling_from_d1_bundle(
        &dense_anchors,
        &dense_hyd,
        None,
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(41),
            compile_vocab_isa: false,
            allow_unverified_gate1: true,
            ..D1BundleCompileOptions::default()
        },
    )
    .unwrap();
    assert_eq!(dense_compiled.k_div_pairs_distilled, 1);

    // 3. B10 per-anchor `h_final_present` preservation: appending a sibling row with `h_final_bf16 = None`
    //    onto `bdir` (which had `Some(hf_full)` across rows 0..7) MUST preserve rows 0..7 with
    //    `h_final_present = [true; 7] ++ [false]` (`0` whole-column drop, `0` unmasked zero-padding!).
    let mut append_no_hf = D1AppendBundleRequest {
        anchors: vec![D1IncomingAnchor {
            parent_anchor_id: Some(6),
            run_id: Some("dense-2".into()),
            task_id: Some("happy-dom-101".into()),
            arm: Some("stock".into()),
            habitat: Some("swe".into()),
            actor_id: Some("root".into()),
            turn_seq: Some(3),
            anchor_kind: Some("k_div".into()),
            trajectory_role: Some("cf_sibling:2".into()),
            channel: Some("bash".into()),
            emitted_token_id: Some(200049),
            h0_pass: Some(false),
            ..D1IncomingAnchor::default()
        }],
        upsert_existing_ids: false,
        ..D1AppendBundleRequest::default()
    };
    append_no_hf.states =
        Some(D1StatesTensors::from_f32_slices(vec![41_i16], 1, d, &v_fail, &v_fail, None).unwrap());
    let paths_after = append_or_upsert_d1_bundle(&bdir, &append_no_hf).unwrap();
    let raw_after =
        D1StatesTensors::read_from_safetensors_path(&paths_after.states_safetensors).unwrap();
    assert!(
        raw_after.h_final_bf16.is_some(),
        "appending h_final=None onto existing Some(h_final) must preserve measured h_final rows"
    );
    let mut expected_mask = vec![true; 7];
    expected_mask.push(false);
    assert_eq!(raw_after.h_final_present, Some(expected_mask));
    let (_, hyd_after) = load_hydrated_d1_bundle(&bdir).unwrap();
    for r in 0..7 {
        assert!(hyd_after.h_final_row(r).unwrap().is_some());
    }
    assert!(
        hyd_after.h_final_row(7).unwrap().is_none(),
        "unmeasured sibling row 7 must remain missing via h_final_present[7] == false"
    );

    // Same invariant across `merge_episode_d1_bundle_into_root`:
    let root_merge = tmp.path().join("root_merge_hf");
    let stage1 = tmp.path().join("stage1_with_hf");
    let stage2 = tmp.path().join("stage2_no_hf");
    let st_with_hf = D1StatesTensors::from_f32_slices(
        vec![41_i16],
        1,
        d,
        &v_pass,
        &v_pass,
        Some(&vec![1.25_f32; d]),
    )
    .unwrap();
    let st_without_hf =
        D1StatesTensors::from_f32_slices(vec![41_i16], 1, d, &v_fail, &v_fail, None).unwrap();
    portia_compiler_inkling::write_d1_bundle(&stage1, &dense_anchors[..1], &st_with_hf, &[], &[])
        .unwrap();
    portia_compiler_inkling::write_d1_bundle(
        &stage2,
        &dense_anchors[..1],
        &st_without_hf,
        &[],
        &[],
    )
    .unwrap();
    merge_episode_d1_bundle_into_root(&stage1, &root_merge).unwrap();
    let (merged_paths, _) = merge_episode_d1_bundle_into_root(&stage2, &root_merge).unwrap();
    let merged_st =
        D1StatesTensors::read_from_safetensors_path(&merged_paths.states_safetensors).unwrap();
    assert_eq!(merged_st.n_anchors, 2);
    assert!(merged_st.h_final_bf16.is_some());
    assert_eq!(merged_st.h_final_present, Some(vec![true, false]));
    let (_, merged_hyd) = load_hydrated_d1_bundle(&root_merge).unwrap();
    let hf0 = merged_hyd.h_final_row(0).unwrap().expect("row 0 measured");
    assert!((hf0[0] - 1.25).abs() < 1e-2);
    assert!(merged_hyd.h_final_row(1).unwrap().is_none());
}

#[test]
fn d1_bundle_suite_pinned_generation_manifest_sha256_and_zero_leak_lock_table() {
    use portia_compiler_inkling::d1_bundle::{
        acquire_d1_bundle_lock, inproc_d1_lock_table_entries_under, inproc_d1_lock_table_live_len,
        read_d1_anchors_parquet, read_d1_states_safetensors, validate_d1_bundle_dir,
    };
    use portia_compiler_inkling::{
        D1AnchorRecord, D1StatesTensors, load_hydrated_d1_bundle, resolve_d1_bundle_read_paths,
        write_d1_bundle,
    };
    use portia_core::exo::{D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ExoAnchorKind};
    use portia_core::{AnchorId, AnchorParent, ExoRoleStance};

    let tmp = tempfile::tempdir().unwrap();
    let bdir = tmp.path().join("suite_d1_gen_pin");
    let d = 16usize;

    let build_gen = |h0: bool, base: f32| {
        let anchors: Vec<D1AnchorRecord> = (0..4usize)
            .map(|i| D1AnchorRecord {
                anchor_id: AnchorId::new(i as u64),
                parent_anchor_id: if i == 0 {
                    AnchorParent::Root
                } else {
                    AnchorParent::ChildOf(AnchorId::new(0))
                },
                run_id: "suite-run".into(),
                task_id: format!("suite-task-{i}"),
                arm: D1ExperimentArm::Patch,
                habitat: "swe".into(),
                actor_id: "root".into(),
                role_stance: ExoRoleStance::Implementer,
                turn_seq: i as u32,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
                episode_verdict: if h0 {
                    EpisodeH0Verdict::Passed
                } else {
                    EpisodeH0Verdict::Failed
                },
                ..D1AnchorRecord::default()
            })
            .collect();
        let vals: Vec<f32> = (0..(4 * d)).map(|k| base + (k as f32) * 0.5).collect();
        let st = D1StatesTensors::from_f32_slices(vec![41_i16], 4, d, &vals, &vals, None).unwrap();
        (anchors, st)
    };

    let (a1, s1) = build_gen(false, 10.0);
    write_d1_bundle(&bdir, &a1, &s1, &[], &[]).unwrap();
    let pinned1 = resolve_d1_bundle_read_paths(&bdir);
    assert!(
        !pinned1
            .anchors_parquet
            .components()
            .any(|c| c.as_os_str() == "current")
    );

    let (a2, s2) = build_gen(true, 90.0);
    write_d1_bundle(&bdir, &a2, &s2, &[], &[]).unwrap();

    // Reading pinned Gen-1 paths after Gen-2 rotation yields self-consistent Gen-1 data:
    let g1_anchors = read_d1_anchors_parquet(&pinned1.anchors_parquet).unwrap();
    let g1_states = read_d1_states_safetensors(&pinned1.states_safetensors).unwrap();
    assert!(
        g1_anchors
            .iter()
            .all(|r| r.effective_h0_pass() == Some(false))
    );
    assert_eq!(g1_states.mlp_in_bf16, s1.mlp_in_bf16);

    // Current bundle validates and hydrates Gen-2:
    let rep2 = validate_d1_bundle_dir(&bdir).unwrap();
    assert_eq!(rep2.n_anchors, 4);
    let (g2_anchors, g2_hyd) = load_hydrated_d1_bundle(&bdir).unwrap();
    assert!(
        g2_anchors
            .iter()
            .all(|r| r.effective_h0_pass() == Some(true))
    );
    assert!((g2_hyd.mlp_in_flat[0] - 90.0).abs() < 1e-2);

    // Tampering 1 byte in Gen-2 `states.safetensors` fails closed on SHA-256 mismatch:
    let pinned2 = resolve_d1_bundle_read_paths(&bdir);
    let mut raw_bytes = std::fs::read(&pinned2.states_safetensors).unwrap();
    let tail = raw_bytes.len() - 1;
    raw_bytes[tail] ^= 0x80;
    std::fs::write(&pinned2.states_safetensors, &raw_bytes).unwrap();
    assert!(validate_d1_bundle_dir(&bdir).is_err());
    assert!(load_hydrated_d1_bundle(&bdir).is_err());

    // Zero-leak lock-table evacuation across 100 transient directories:
    for i in 0..100usize {
        let _g = acquire_d1_bundle_lock(&tmp.path().join(format!("lock_{i}"))).unwrap();
    }
    assert_eq!(inproc_d1_lock_table_entries_under(tmp.path()), 0);
    for _ in 0..400 {
        if inproc_d1_lock_table_live_len() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(inproc_d1_lock_table_live_len(), 0);
}

#[test]
fn astra_b13_strict_predecision_orient_measured_coda_emitted_slot_and_law7_vocab_guards() {
    use portia_compiler_inkling::{
        AlcoveRoomObligation, D1AlcoveOptions, D1AlcoveSelection, D1AnchorRecord,
        D1BundleCompileOptions, D1ReadoutCertificate, DiodeTargets, FullStackSiteDisposition,
        HydratedInklingSkeleton, HydratedLabStatesBundle, InklingFullStackExoRecipe,
        InklingFullStackSiteObligation, SparseVocabTable, StaticRouterOptions, VerifiedQuietAlcove,
        VocabIsaCompileOptions, VocabRowSource, compile_biorthogonal_layer_alcoves,
        compile_exo_isa_vocab_patches_multidepth, compile_inkling_from_d1_bundle,
        compile_inkling_full_stack_exo_manifest, compile_quiet_alcoves_from_d1_bundle,
        extract_inkling_skeleton, project_embed_to_modula_sphere, project_unembed_to_unit_sphere,
    };
    use portia_core::coords::{LayerIndex, LoopSiteCoord, TokenOffset, VisitIndex};
    use portia_core::exo::{
        D1AnchorKind, EpisodeH0Verdict, ExoAnchorKind, ExoChannel, ExoRoleEnvelope,
        INKLING_UNPADDED_VOCAB_SIZE, TrajectoryRole,
    };
    use portia_core::{AnchorId, AnchorParent, CartridgeBank, ExoRoleStance, TokenId};
    use safetensors::Dtype;
    use safetensors_surgeon::quantize_mxfp8_1x32;
    use std::collections::BTreeMap;

    let tmp = tempfile::tempdir().unwrap();
    let d = 32usize;
    let ckpt_dir = tmp.path().join("b13_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "hidden_size": d,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 24,
            "n_routed_experts": 16,
            "num_experts_per_tok": 8,
            "vocab_size": 256,
            "unpadded_vocab_size": 256
        })
        .to_string(),
    )
    .unwrap();
    let mut rng = DetRng::new(0xB130_2026);
    let (gu_q, gu_sc) = quantize_mxfp8_1x32(&vec![0.01_f32; 16 * 64 * d]).unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(&vec![-0.01_f32; 16 * d * 32]).unwrap();
    let mut base_rw = Vec::with_capacity(16 * d);
    for e in 0..16usize {
        let mut r = vec![0.0_f64; d];
        r[e % d] = 1.0;
        base_rw.extend_from_slice(&r);
    }
    let base_rb = vec![0.0_f64; 16];
    let mut ckpt_items: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.llm.embed.weight".into(),
            Dtype::BF16,
            vec![256, d],
            bf16_bytes(&rng.randn_vec(256 * d, 0.2)),
        ),
        (
            "model.llm.unembed.weight".into(),
            Dtype::BF16,
            vec![256, d],
            bf16_bytes(&rng.randn_vec(256 * d, 0.2)),
        ),
        (
            "model.llm.norm.weight".into(),
            Dtype::BF16,
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ),
        (
            "model.llm.embed_norm.weight".into(),
            Dtype::BF16,
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ),
        (
            "model.final_input.norm.weight".into(),
            Dtype::BF16,
            vec![d],
            bf16_bytes(&vec![1.25; d]),
        ),
        (
            "model.llm.attn_res.output_query".into(),
            Dtype::BF16,
            vec![d],
            bf16_bytes(&rng.randn_vec(d, 0.2)),
        ),
    ];
    for l in 0..24usize {
        if l < 23 {
            let qr = if (l + 1) % 6 == 5 { 3 } else { 1 };
            ckpt_items.push((
                format!("model.llm.attn_res.attn_queries.{l}"),
                Dtype::BF16,
                if qr == 1 { vec![d] } else { vec![qr, d] },
                bf16_bytes(&rng.randn_vec(qr * d, 0.2)),
            ));
        }
        ckpt_items.push((
            format!("model.llm.attn_res.mlp_queries.{l}"),
            Dtype::BF16,
            vec![d],
            bf16_bytes(&rng.randn_vec(d, 0.2)),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
            Dtype::BF16,
            vec![d, 4],
            bf16_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.attn_sconv.weight"),
            Dtype::BF16,
            vec![d, 4],
            bf16_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.gate.weight"),
            Dtype::BF16,
            vec![16, d],
            bf16_bytes(&base_rw),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.gate.bias"),
            Dtype::F32,
            vec![16],
            f32_bytes(&base_rb),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
            Dtype::F8_E4M3,
            vec![16, 64, d],
            gu_q.clone(),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.experts.w13_weight_scale"),
            Dtype::U8,
            vec![16, 64, d / 32],
            gu_sc.clone(),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.experts.w2_weight"),
            Dtype::F8_E4M3,
            vec![16, d, 32],
            dn_q.clone(),
        ));
        ckpt_items.push((
            format!("model.llm.layers.{l}.mlp.experts.w2_weight_scale"),
            Dtype::U8,
            vec![16, d, 1],
            dn_sc.clone(),
        ));
    }
    write_safetensors_items(&ckpt_dir.join("model.safetensors"), &ckpt_items);
    let skel_path = tmp.path().join("b13_skel.safetensors");
    extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    let skel = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();
    assert!(skel.final_input_norm_weight.is_some());

    let mut anchors = Vec::new();
    let mut mlp_flat = Vec::new();
    let mut res_flat = Vec::new();
    let mut hf_flat = Vec::new();

    // Build 2 disjoint repos with pre-divergence cursors (`k=0`, `KDivPreCursor`) + post-divergence `KDiv` (`k=1`),
    // PLUS distinct failed-episode pre-decision cursors so `OrientTrunk` fits strictly on `k <= k_div - 1`:
    for (repo_i, prefix) in ["alpha-repo", "beta-repo"].into_iter().enumerate() {
        for rep in 0..3usize {
            let base = anchors.len() as u64;
            let tid = format!("{prefix}-{}", 10 + rep);
            // 0: pass pre-cursor (k=0)
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base),
                parent_anchor_id: AnchorParent::Root,
                run_id: format!("run-{repo_i}-{rep}"),
                task_id: tid.clone(),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::KDivPreCursor,
                tok_idx: TokenOffset::new(4),
                channel: "content_text".into(),
                episode_verdict: EpisodeH0Verdict::Passed,
                emitted_token_id: Some(TokenId::new(400)),
                ..D1AnchorRecord::default()
            });
            // 1: pass post-div (k=1) — leaked strong signal on coord 7 that OrientTrunk MUST NOT use!
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base + 1),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base)),
                run_id: format!("run-{repo_i}-{rep}"),
                task_id: tid.clone(),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::KDiv,
                tok_idx: TokenOffset::new(5),
                channel: "edit".into(),
                episode_verdict: EpisodeH0Verdict::Passed,
                emitted_token_id: Some(TokenId::new(ExoChannel::Edit.token_id())),
                ..D1AnchorRecord::default()
            });
            // 2: sibling fail pre-cursor (shared prefix k=0)
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base + 2),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base)),
                run_id: format!("run-{repo_i}-{rep}"),
                task_id: tid.clone(),
                trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::KDivPreCursor,
                tok_idx: TokenOffset::new(4),
                channel: "content_text".into(),
                episode_verdict: EpisodeH0Verdict::Failed,
                emitted_token_id: Some(TokenId::new(400)),
                ..D1AnchorRecord::default()
            });
            // 3: sibling fail post-div (k=1)
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base + 3),
                parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(base + 2)),
                run_id: format!("run-{repo_i}-{rep}"),
                task_id: tid.clone(),
                trajectory_role: TrajectoryRole::CounterfactualSibling { sibling_idx: 0 },
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::KDiv,
                tok_idx: TokenOffset::new(5),
                channel: "bash".into(),
                episode_verdict: EpisodeH0Verdict::Failed,
                emitted_token_id: Some(TokenId::new(ExoChannel::Bash.token_id())),
                ..D1AnchorRecord::default()
            });
            // 4: distinct failed-episode pre-decision hinge (`CotEndHandoff`)
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(base + 4),
                parent_anchor_id: AnchorParent::Root,
                run_id: format!("fail-ep-{repo_i}-{rep}"),
                task_id: tid,
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 1,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
                tok_idx: TokenOffset::new(4),
                channel: "content_text".into(),
                episode_verdict: EpisodeH0Verdict::Failed,
                emitted_token_id: Some(TokenId::new(401)),
                ..D1AnchorRecord::default()
            });

            let mut shared_pre_m = rng.randn_vec(d, 0.04);
            shared_pre_m[0] += 2.2;
            shared_pre_m[3] += 3.2; // true pre-decision readiness axis = coord 3
            let shared_pre_norm = unweighted_rms_norm(&shared_pre_m, INKLING_RMS_EPS);
            let mut shared_pre_r = rng.randn_vec(d, 0.04);
            shared_pre_r[3] += 2.5;

            for local in 0..5usize {
                let (m_norm, r_vec) = match local {
                    0 | 2 => (shared_pre_norm.clone(), shared_pre_r.clone()),
                    1 => {
                        // Post-divergence pass lies ONLY on coord 7 (orthogonal to coord 3!):
                        let mut m = rng.randn_vec(d, 0.04);
                        m[0] += 2.2;
                        m[7] += 3.5;
                        let mut r = rng.randn_vec(d, 0.04);
                        r[7] += 2.8;
                        (unweighted_rms_norm(&m, INKLING_RMS_EPS), r)
                    }
                    3 => {
                        let mut m = rng.randn_vec(d, 0.04);
                        m[0] += 2.2;
                        m[7] -= 3.5;
                        let mut r = rng.randn_vec(d, 0.04);
                        r[7] -= 2.8;
                        (unweighted_rms_norm(&m, INKLING_RMS_EPS), r)
                    }
                    _ => {
                        // Distinct failed pre-decision hinge on -coord 3:
                        let mut m = rng.randn_vec(d, 0.04);
                        m[0] += 2.2;
                        m[3] -= 3.2;
                        let mut r = rng.randn_vec(d, 0.04);
                        r[3] -= 2.5;
                        (unweighted_rms_norm(&m, INKLING_RMS_EPS), r)
                    }
                };
                for _vs in [45usize, 47] {
                    mlp_flat.extend_from_slice(&m_norm);
                    res_flat.extend_from_slice(&r_vec);
                }
                hf_flat.extend_from_slice(&r_vec);
            }
        }
        for bg_i in 0..200usize {
            let aid = anchors.len() as u64;
            anchors.push(D1AnchorRecord {
                anchor_id: AnchorId::new(aid),
                parent_anchor_id: AnchorParent::Root,
                run_id: "bg".into(),
                task_id: format!("{prefix}-bg-{bg_i}"),
                trajectory_role: TrajectoryRole::PrimaryEpisode,
                role_stance: ExoRoleStance::Implementer,
                turn_seq: 0,
                anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
                episode_verdict: EpisodeH0Verdict::Pending,
                ..D1AnchorRecord::default()
            });
            let mut m = rng.randn_vec(d, 0.05);
            m[0] += 2.2;
            m[11] += 2.9;
            let mn = unweighted_rms_norm(&m, INKLING_RMS_EPS);
            let rv = rng.randn_vec(d, 0.05);
            for _vs in [45usize, 47] {
                mlp_flat.extend_from_slice(&mn);
                res_flat.extend_from_slice(&rv);
            }
            hf_flat.extend_from_slice(&rv);
        }
    }

    let states_full = HydratedLabStatesBundle {
        n_anchors: anchors.len(),
        n_sites: 2,
        site_visits: vec![45, 47],
        hidden_size: d,
        mlp_in_flat: mlp_flat,
        resid_post_flat: res_flat,
        h_final_flat: Some(hf_flat),
        h_final_present: Some(vec![true; anchors.len()]),
        final_input_alpha_flat: Some(vec![0.38_f64; anchors.len()]),
        final_input_alpha_cols: 1,
        final_input_alpha_present: Some(vec![true; anchors.len()]),
    };

    // B13.1: Default `OrientTrunk` fits strictly on pre-divergence cursor states (`coord 3`),
    // NOT post-divergence `KDiv` states (`coord 7`), and rejects post-divergence-only bundles!
    let orient_out = compile_inkling_from_d1_bundle(
        &anchors,
        &states_full,
        Some(&skel),
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::OrientTrunk,
            target_visit_step: Some(47),
            compile_vocab_isa: false,
            capture_sha256: Some("deadbeef".repeat(8)),
            ..D1BundleCompileOptions::default()
        },
    )
    .expect("OrientTrunk pre-decision compile must succeed");
    assert!(orient_out.gate1_certified);
    assert_eq!(
        orient_out
            .manifest
            .header
            .as_ref()
            .and_then(|h| h.capture_sha256.as_deref()),
        Some("deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef")
    );
    let orient_bundle = orient_out.slot_bundles.values().next().unwrap();
    assert!(orient_bundle.diagnostics.deployed_slot_passed);
    let mut pure_post_probe = vec![0.0_f64; d];
    pure_post_probe[0] = 2.2;
    pure_post_probe[7] = 3.5;
    let pure_post_norm = unweighted_rms_norm(&pure_post_probe, INKLING_RMS_EPS);
    let wg_orient: Vec<f64> = orient_bundle.slots[0]
        .w_gate
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    assert!(
        dot_f64(&pure_post_norm, &wg_orient) < 0.0,
        "OrientTrunk gate must NOT fire on pure post-divergence coord-7 probe"
    );

    // Stripping pre-cursor rows so only `KDiv` post-divergence pairs remain MUST fail closed for `OrientTrunk`:
    let mut post_only_anchors = anchors.clone();
    for a in &mut post_only_anchors {
        if a.episode_verdict != EpisodeH0Verdict::Pending {
            a.anchor_kind = D1AnchorKind::KDiv;
        }
    }
    assert!(
        compile_inkling_from_d1_bundle(
            &post_only_anchors,
            &states_full,
            Some(&skel),
            &D1BundleCompileOptions {
                target_bank: CartridgeBank::OrientTrunk,
                target_visit_step: Some(47),
                compile_vocab_isa: false,
                ..D1BundleCompileOptions::default()
            },
        )
        .is_err(),
        "OrientTrunk must reject bundles containing only post-divergence KDiv supervision"
    );

    // B13.2: Missing `h_final_present` or missing `final_input_alpha` MUST fail closed when
    // `allow_unverified_gate1 == false`, and tag `AnalyticalSiteEstimate` when `allow_unverified_gate1 == true`:
    let mut states_missing_hf = states_full.clone();
    states_missing_hf.h_final_present.as_mut().unwrap()[0] = false;
    assert!(
        compile_inkling_from_d1_bundle(
            &anchors,
            &states_missing_hf,
            Some(&skel),
            &D1BundleCompileOptions {
                target_bank: CartridgeBank::OrientTrunk,
                target_visit_step: Some(47),
                compile_vocab_isa: false,
                allow_unverified_gate1: false,
                ..D1BundleCompileOptions::default()
            },
        )
        .is_err(),
        "missing h_final_present on readout anchor must fail closed"
    );
    assert!(
        compile_quiet_alcoves_from_d1_bundle(
            &anchors,
            &states_missing_hf,
            &skel,
            D1AlcoveOptions {
                alcoves: D1AlcoveSelection::Selected(&[VerifiedQuietAlcove::L21Expert8]),
                ..Default::default()
            },
        )
        .is_err(),
        "certified alcove compile must fail closed when h_final_present is false"
    );

    let mut states_no_alpha = states_full.clone();
    states_no_alpha.final_input_alpha_flat = None;
    states_no_alpha.final_input_alpha_cols = 0;
    states_no_alpha.final_input_alpha_present = None;
    assert!(
        compile_inkling_from_d1_bundle(
            &anchors,
            &states_no_alpha,
            Some(&skel),
            &D1BundleCompileOptions {
                target_bank: CartridgeBank::OrientTrunk,
                target_visit_step: Some(47),
                compile_vocab_isa: false,
                allow_unverified_gate1: false,
                ..D1BundleCompileOptions::default()
            },
        )
        .is_err(),
        "missing final_input_alpha must fail closed on certified Gate-1 compile"
    );
    let smoke_out = compile_inkling_from_d1_bundle(
        &anchors,
        &states_no_alpha,
        Some(&skel),
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::OrientTrunk,
            target_visit_step: Some(47),
            compile_vocab_isa: false,
            allow_unverified_gate1: true,
            ..D1BundleCompileOptions::default()
        },
    )
    .expect("smoke allow_unverified_gate1=true permits AnalyticalSiteEstimate");
    assert!(!smoke_out.gate1_certified);
    assert!(matches!(
        smoke_out.readout_certificate,
        D1ReadoutCertificate::AnalyticalSiteEstimate { .. }
    ));

    // B13.3: `compile_inkling_full_stack_exo_manifest` MUST reject inserting an obligation whose
    // deployed slot fails positive/background/negative checks (`x_pos == x_bg`):
    let xp_clash = StateMatrix::try_new("xp_clash", 4, d, vec![0.25_f64; 4 * d]).unwrap();
    let xn_clash = StateMatrix::try_new("xn_clash", 4, d, vec![-0.25_f64; 4 * d]).unwrap();
    let mut wd_ok = vec![0.0_f64; d];
    wd_ok[2] = 1.0;
    let bad_ob = InklingFullStackSiteObligation {
        obligation_id: "bad_bg_clash".into(),
        bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
        site: LoopSiteCoord::new(LayerIndex::new(23), VisitIndex::new(0)),
        disposition: FullStackSiteDisposition::Coda,
        diode: DiodeTargets::default(),
        x_pos: xp_clash.clone(),
        x_neg: xn_clash,
        x_bg: xp_clash.clone(), // identical to x_pos -> violates max_bg_abs_act!
        x_pos_other_passes: None,
        pos_group_ids: Some(vec![0, 0, 1, 1]),
        neg_group_ids: Some(vec![0, 0, 1, 1]),
        bg_group_ids: Some(vec![0, 0, 1, 1]),
        pair_midpoints: None,
        readout_w_down: wd_ok.clone(),
        dynamic_outlier_k: None,
        post_conv_calibrated: true,
    };
    let bad_recipe = InklingFullStackExoRecipe::new(d, 32, vec![bad_ob]);
    assert!(
        compile_inkling_full_stack_exo_manifest(&bad_recipe, Vec::new(), None).is_err(),
        "compile_inkling_full_stack_exo_manifest must refuse inserting failing deployed slot"
    );

    // B13.4 (alcove): Law-7 crosstalk failure (`two rooms given identical x_pos`) MUST fail closed:
    let (brw21, brb21) = skel.routers.get(&21).unwrap();
    let mut mod_rb21 = brb21.clone();
    mod_rb21[8] = -0.45;
    mod_rb21[9] = -0.45;
    let room_a = AlcoveRoomObligation::from_verified_alcove(
        VerifiedQuietAlcove::L21Expert8,
        xp_clash.clone(),
        wd_ok.clone(),
    );
    let mut room_b = room_a.clone();
    room_b.expert_index = portia_core::ExpertIndex::try_from(9).unwrap();
    assert!(
        compile_biorthogonal_layer_alcoves(
            LayerIndex::new(21),
            32,
            &[room_a, room_b],
            &StateMatrix::try_new("xg_ok", 4, d, vec![-0.3_f64; 4 * d]).unwrap(),
            &StateMatrix::try_new("xb_ok", 4, d, vec![0.05_f64; 4 * d]).unwrap(),
            brw21,
            &mod_rb21,
            &StaticRouterOptions::quiet_alcove(),
        )
        .is_err(),
        "compile_biorthogonal_layer_alcoves must fail closed when Law-7 crosstalk predicate fails"
    );

    // B13.4 (vocab_isa): When `y_bg == carrier_states` and donor mass forces positive carrier logit
    // above `bg_logit_ceiling`, `compile_exo_isa_vocab_patches_multidepth` MUST fail closed rather
    // than returning an angle that breaks either neutral donor mass or background ceiling:
    let mut se_map = BTreeMap::new();
    let mut su_map = BTreeMap::new();
    for tid in 0..80u32 {
        se_map.insert(
            tid,
            project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap(),
        );
        su_map.insert(
            tid,
            project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap(),
        );
    }
    for tid in 199_998..(INKLING_UNPADDED_VOCAB_SIZE as u32) {
        se_map.insert(
            tid,
            project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap(),
        );
        su_map.insert(
            tid,
            project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap(),
        );
    }
    let sparse_e = SparseVocabTable::try_new(d, INKLING_UNPADDED_VOCAB_SIZE, se_map).unwrap();
    let sparse_u = SparseVocabTable::try_new(d, INKLING_UNPADDED_VOCAB_SIZE, su_map).unwrap();
    let tint_ch: BTreeMap<ExoChannel, Vec<u32>> = ExoChannel::ALL
        .into_iter()
        .enumerate()
        .map(|(i, ch)| (ch, vec![10 + i as u32]))
        .collect();
    let tint_ro: BTreeMap<ExoRoleEnvelope, Vec<u32>> = ExoRoleEnvelope::ALL
        .into_iter()
        .enumerate()
        .map(|(i, ro)| (ro, vec![40 + i as u32]))
        .collect();
    let mut aligned_carrier = Vec::with_capacity(8 * d);
    let u_don_ref = sparse_u.get_row(200_049).unwrap();
    for _ in 0..8 {
        aligned_carrier.extend_from_slice(&u_don_ref.iter().map(|&v| v * 8.0).collect::<Vec<_>>());
    }
    let carrier_clash = StateMatrix::try_new("carrier_clash", 8, d, aligned_carrier).unwrap();
    let mut h_pos_13 = BTreeMap::new();
    for (ci, ch) in ExoChannel::ALL.into_iter().enumerate() {
        let mut rows = Vec::with_capacity(4 * d);
        for _ in 0..4 {
            let mut r = vec![0.0_f64; d];
            r[ci % d] = 3.0;
            rows.extend_from_slice(&r);
        }
        h_pos_13.insert(ch, StateMatrix::try_new("hp_ch", 4, d, rows).unwrap());
    }
    let strict_vocab_opts = VocabIsaCompileOptions {
        bg_logit_ceiling: -15.0,
        ..VocabIsaCompileOptions::default()
    };
    assert!(
        compile_exo_isa_vocab_patches_multidepth(
            &sparse_e,
            &sparse_u,
            &tint_ch,
            &tint_ro,
            Some(&h_pos_13),
            Some(&carrier_clash), // identical to positive-logit neutral carrier!
            Some(&skel.final_norm_weight),
            Some(&skel.embed_norm_weight),
            Some(&carrier_clash),
            None,
            &strict_vocab_opts,
        )
        .is_err(),
        "infeasible simultaneous neutral donor mass + background ceiling must fail closed"
    );
}

#[test]
fn exo_isa_reserved_slots_and_wire_profile_embed_donors() {
    use portia_compiler_inkling::vocab_isa::compile_exo_isa_vocab_patches_multidepth_for_profile;
    use portia_compiler_inkling::{SparseVocabTable, UNUSED_IN_BOUNDS_TOKEN_IDS};
    use portia_core::exo::ExoWireProfile;

    // `P2-1`: the `3` real audio control tokens are no longer reclaimable ISA slots.
    assert_eq!(UNUSED_IN_BOUNDS_TOKEN_IDS.len(), 41);
    for reserved in [200_020u32, 200_023, 200_043, TOK_IMAGE_PLACEHOLDER] {
        assert!(
            !UNUSED_IN_BOUNDS_TOKEN_IDS.contains(&reserved),
            "reserved token {reserved} must not be listed as a free unused slot"
        );
    }
    let report = verify_exo_isa_in_bounds().unwrap();
    assert_eq!(report.cloned_channels.len(), 12);
    assert_eq!(report.native_channel, ExoChannel::Python);
    assert_eq!(report.cloned_roles.len(), 2);

    // `P0-2`: donor selection per wire profile.
    for ch in ExoChannel::ALL {
        assert_eq!(
            ch.embed_donor_token_id_for_profile(ExoWireProfile::LegacyJson),
            ch.embed_donor_token_id()
        );
        assert_eq!(
            ch.embed_donor_token_id_for_profile(ExoWireProfile::NativeSympathetic),
            TOK_INVOKE_TOOL_TEXT
        );
    }
    for ch in ExoChannel::ALL {
        let expected_legacy = if ch.uses_json_payload() {
            TOK_INVOKE_TOOL_JSON
        } else {
            TOK_INVOKE_TOOL_TEXT
        };
        assert_eq!(
            ch.embed_donor_token_id_for_profile(ExoWireProfile::LegacyJson),
            expected_legacy,
            "LegacyJson donor mismatch on {ch}"
        );
    }

    // `P0-2`: compiled ISA embedding patches follow the selected donor set.
    let d = 8usize;
    let mut rng = DetRng::new(20_241);
    let tint_ch: BTreeMap<ExoChannel, Vec<u32>> = ExoChannel::ALL
        .into_iter()
        .enumerate()
        .map(|(i, ch)| (ch, vec![50 + (2 * i as u32), 51 + (2 * i as u32)]))
        .collect();
    let tint_ro: BTreeMap<ExoRoleEnvelope, Vec<u32>> = ExoRoleEnvelope::ALL
        .into_iter()
        .enumerate()
        .map(|(i, r)| (r, vec![200 + (2 * i as u32)]))
        .collect();
    let mut ids: Vec<u32> = ExoChannel::ALL.iter().map(|c| c.token_id()).collect();
    ids.extend(ExoRoleEnvelope::ALL.iter().map(|r| r.token_id()));
    ids.extend([TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT]);
    ids.extend([TOK_MESSAGE_USER, TOK_MESSAGE_MODEL, TOK_MESSAGE_TOOL]);
    ids.extend(tint_ch.values().flatten().copied());
    ids.extend(tint_ro.values().flatten().copied());
    ids.sort_unstable();
    ids.dedup();
    let mut rows: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for tid in ids {
        rows.insert(
            tid,
            project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap(),
        );
    }
    let sparse = SparseVocabTable::try_new(d, INKLING_UNPADDED_VOCAB_SIZE, rows).unwrap();
    let mut carrier_rows = Vec::with_capacity(4 * d);
    for _ in 0..4 {
        carrier_rows.extend_from_slice(&rng.randn_vec(d, 0.5));
    }
    let carrier = StateMatrix::try_new("profile_carrier", 4, d, carrier_rows).unwrap();
    let options = VocabIsaCompileOptions {
        conserve_donor_mass: false,
        conserve_joint_mass: false,
        ..VocabIsaCompileOptions::default()
    };
    let compile = |profile: ExoWireProfile| {
        compile_exo_isa_vocab_patches_multidepth_for_profile(
            &sparse,
            &sparse,
            &tint_ch,
            &tint_ro,
            None,
            Some(&carrier),
            None,
            None,
            Some(&carrier),
            None,
            &options,
            profile,
        )
        .unwrap()
    };
    let legacy = compile(ExoWireProfile::LegacyJson);
    let native = compile(ExoWireProfile::NativeSympathetic);
    assert_eq!(legacy.len(), 15);
    assert_eq!(native.len(), 15);

    let by_token = |patches: &[WireVocabChannelPatchJson]| {
        patches
            .iter()
            .map(|p| (p.token_id, (p.embed_row.clone(), p.unembed_row.clone())))
            .collect::<BTreeMap<u32, (Vec<f32>, Option<Vec<f32>>)>>()
    };
    let (legacy_rows, native_rows) = (by_token(&legacy), by_token(&native));
    let mut text_draw_channels = 0usize;
    for ch in ExoChannel::ALL {
        let tid = ch.token_id();
        let (l_embed, l_unembed) = legacy_rows.get(&tid).unwrap();
        let (n_embed, n_unembed) = native_rows.get(&tid).unwrap();
        // Untied unembed donors stay `200_049` on the `11` JSON channels in both profiles.
        assert_eq!(l_unembed, n_unembed, "unembed row drift on {ch}");
        if ch.uses_json_payload() {
            assert_ne!(
                l_embed, n_embed,
                "NativeSympathetic must re-draw {ch} from 200_057"
            );
        } else {
            assert_eq!(
                l_embed, n_embed,
                "{ch} already draws from 200_057 in LegacyJson"
            );
        }
        if ch.embed_donor_token_id_for_profile(ExoWireProfile::NativeSympathetic)
            == TOK_INVOKE_TOOL_TEXT
        {
            text_draw_channels += 1;
        }
    }
    assert_eq!(text_draw_channels, 13);
    let legacy_json_channels = ExoChannel::ALL
        .into_iter()
        .filter(|ch| {
            ch.embed_donor_token_id_for_profile(ExoWireProfile::LegacyJson) == TOK_INVOKE_TOOL_JSON
        })
        .count();
    assert_eq!(legacy_json_channels, 11);
}

#[test]
fn rung1_q2_zener_fisher_window_q3_pass_aware_104_reader_nullspace_and_q4_mxfp8_w2_polish_suite() {
    use portia_compiler_inkling::{
        AlcoveHabitatPolicy, D1AlcoveOptions, D1AlcoveReadout, D1AlcoveSelection,
        DEFAULT_BEHAVIORAL_QUIET_ALCOVES, DEFAULT_ZENER_FISHER_GATE_POS, HydratedLabStatesBundle,
        InklingDormantAlcoveSpec, MAX_ZENER_FISHER_GATE_POS, MIN_ZENER_FISHER_GATE_POS,
        MarginDeficitFit, MarginDeficitSolution, QuietAlcoveObligation, RUNG1_MXFP8_QUIET_ALCOVES,
        compile_quiet_alcoves_from_d1_bundle, compile_upstream_quiet_alcoves,
        fit_two_slot_zener_margin_deficit, quantize_and_polish_mxfp8_w2,
        roundtrip_mxfp8_1x32_row_f32, site_feeds_cross_loop_messages,
        verify_zener_slot_entry_monotonic_ramp,
    };
    use portia_core::exo::{D1AnchorKind, EpisodeH0Verdict, ExoAnchorKind, TrajectoryRole};
    use portia_core::{AnchorId, AnchorParent, TokenOffset};

    // ── Q2: Zener softcap Fisher window (`g_pos in [0.8, 4.2]`, default `3.4`) & monotonic 2-slot ramp ──
    let def_diode = DiodeTargets::default();
    assert!((def_diode.gate_pos - 3.4).abs() < 1e-12);
    assert_eq!(
        (
            MIN_ZENER_FISHER_GATE_POS,
            DEFAULT_ZENER_FISHER_GATE_POS,
            MAX_ZENER_FISHER_GATE_POS
        ),
        (0.8, 3.4, 4.2)
    );
    assert!(def_diode.verify().is_ok());
    for ok_g in [0.8, 1.5, 3.4, 4.2] {
        let dt = DiodeTargets {
            gate_pos: ok_g,
            min_pos_gate_cv: 0.8_f64.min(ok_g),
            ..DiodeTargets::default()
        };
        assert!(
            dt.verify().is_ok(),
            "gate_pos={ok_g} inside [0.8, 4.2] must verify"
        );
    }
    for bad_g in [0.0, 0.79, 4.21, 7.0, 8.0, f64::NAN] {
        let dt = DiodeTargets {
            gate_pos: bad_g,
            ..DiodeTargets::default()
        };
        assert!(
            dt.verify().is_err(),
            "gate_pos={bad_g} outside [0.8, 4.2] with gate_softcap=4.0 must fail closed"
        );
    }

    let ramp_in = StateMatrix::from_rows(
        "ramp_in",
        &[
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ],
    )
    .unwrap();
    let ramp_grad = StateMatrix::from_rows("ramp_grad", &vec![vec![1.0; 4]; 3]).unwrap();
    let MarginDeficitSolution::Fitted { entry: ramp2, .. } = fit_two_slot_zener_margin_deficit(
        MarginDeficitFit {
            receiver_inputs: &ramp_in,
            margin_cotangents: &ramp_grad,
            predecessor_margins: &[-1.5, 0.2, 1.8],
            target_margin: 1.0,
            protected_queries: &[],
            masked_coords: &[],
        },
        0,
        DEFAULT_PASS_SCALE,
    )
    .unwrap() else {
        panic!("expected fitted 2-slot Zener entry");
    };
    assert_eq!(ramp2.w_gate.len(), 2);
    verify_zener_slot_entry_monotonic_ramp(&ramp2, &ramp_in, &ramp_grad, &[2.5, 0.8, 0.0]).unwrap();
    let mut anti_hinge = ramp2.clone();
    for row in &mut anti_hinge.w_down {
        row[1] = -row[0];
    }
    assert!(
        verify_zener_slot_entry_monotonic_ramp(&anti_hinge, &ramp_in, &ramp_grad, &[2.5, 0.8, 0.0])
            .is_err()
    );

    // ── Q3: Pass-aware `104`-reader (`56` BlockAttnRes + `48` MessageAttnRes) nullspace (`visit_idx < 30`) ──
    let mut rng = DetRng::new(0x1040_2304);
    let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    for l in 6..18 {
        assert!(site_feeds_cross_loop_messages(
            topo,
            LoopSiteCoord::new(LayerIndex::new(l), VisitIndex::new(0))
        ));
        assert!(site_feeds_cross_loop_messages(
            topo,
            LoopSiteCoord::new(LayerIndex::new(l), VisitIndex::new(1))
        ));
        assert!(!site_feeds_cross_loop_messages(
            topo,
            LoopSiteCoord::new(LayerIndex::new(l), VisitIndex::new(2))
        ));
    }
    for coda_l in 18..24 {
        assert!(!site_feeds_cross_loop_messages(
            topo,
            LoopSiteCoord::from_layer(LayerIndex::new(coda_l))
        ));
    }

    // Build a 24-layer skeleton with 48 MessageAttnRes rows and verify `simulate_surgery_against_skeleton`
    // enforces MessageAttnRes orthogonality on Pass 0/1 even when `include_cross_loop_messages` is false:
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("q3_q4_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    let d_s = 64usize;
    let base_e = 128usize;
    let moe_i = 32usize;
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": d_s,
                "moe_intermediate_size": moe_i,
                "num_hidden_layers": 24,
                "n_routed_experts": base_e,
                "num_experts_per_tok": 8,
                "conv_kernel_size": 4,
                "vocab_size": 128,
                "unpadded_vocab_size": 128
            }
        })
        .to_string(),
    )
    .unwrap();
    let mut base_rb = vec![-0.02_f64; base_e];
    for &qe in &[4usize, 8, 33, 78, 113] {
        base_rb[qe] = -0.45;
    }
    let mut items: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            Dtype::BF16,
            vec![128, d_s],
            bf16_bytes(&rng.randn_vec(128 * d_s, 0.2)),
        ),
        (
            "lm_head.weight".into(),
            Dtype::BF16,
            vec![128, d_s],
            bf16_bytes(&rng.randn_vec(128 * d_s, 0.2)),
        ),
        (
            "model.norm.weight".into(),
            Dtype::F32,
            vec![d_s],
            f32_bytes(&vec![1.0; d_s]),
        ),
        (
            "model.final_input.query".into(),
            Dtype::F32,
            vec![d_s],
            f32_bytes(&rng.randn_vec(d_s, 0.3)),
        ),
        (
            "model.message_input.query".into(),
            Dtype::F32,
            vec![12, 4, d_s],
            f32_bytes(&rng.randn_vec(48 * d_s, 0.25)),
        ),
        (
            "model.layers.23.self_attn.sink_proj.weight".into(),
            Dtype::F32,
            vec![16, d_s],
            f32_bytes(&rng.randn_vec(16 * d_s, 0.2)),
        ),
        (
            "model.layers.23.self_attn.o_proj.gate_proj.weight".into(),
            Dtype::F32,
            vec![64, d_s],
            f32_bytes(&rng.randn_vec(64 * d_s, 0.2)),
        ),
    ];
    for l in 0..24usize {
        if l > 0 {
            let qr = if l % 6 == 5 { 3 } else { 1 };
            items.push((
                format!("model.layers.{l}.attention_input.query"),
                Dtype::F32,
                if qr == 1 { vec![d_s] } else { vec![qr, d_s] },
                f32_bytes(&rng.randn_vec(qr * d_s, 0.25)),
            ));
        }
        items.push((
            format!("model.layers.{l}.mlp_input.query"),
            Dtype::F32,
            vec![d_s],
            f32_bytes(&rng.randn_vec(d_s, 0.25)),
        ));
        items.push((
            format!("model.layers.{l}.post_attention_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d_s, 1, 4],
            f32_bytes(&rng.randn_vec(d_s * 4, 0.1)),
        ));
        let sconv_unit: Vec<f64> = (0..d_s)
            .flat_map(|_| [0.0, 0.0, 0.0, 5.0_f64.sqrt() - 1.0])
            .collect();
        items.push((
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d_s, 1, 4],
            f32_bytes(&sconv_unit),
        ));
        items.push((
            format!("model.layers.{l}.mlp.gate.weight"),
            Dtype::F32,
            vec![base_e, d_s],
            f32_bytes(&rng.randn_vec(base_e * d_s, 0.15)),
        ));
        items.push((
            format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
            Dtype::F32,
            vec![base_e],
            f32_bytes(&base_rb),
        ));
    }
    write_safetensors_items(&ckpt_dir.join("model.safetensors"), &items);
    let skel_path = tmp.path().join("q3_q4_skel.safetensors");
    extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    let skel = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();

    // Unprojected message_input leak on `17@1` (`visit_idx = 29 < 30`) MUST fail `simulate_surgery_against_skeleton`
    // even when caller passed `include_cross_loop_messages: false` (`17@1` has `0` same-pass depthwise readers, only the `48` MessageAttnRes readers!):
    let msg_row0 = skel
        .reader_query_bank
        .message_input_queries
        .as_ref()
        .unwrap()
        .row(0)
        .to_vec();
    let leak_spec = SkeletonSurgerySpec {
        sites: vec![SkeletonSiteAuditSpec {
            label: "unprojected_p1_msg_leak".into(),
            site: LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(1)),
            replaced_expert_index: None,
            router_row: None,
            router_bias: None,
            w_gate: rng.unit_vec(d_s),
            w_up: rng.unit_vec(d_s),
            w_down: msg_row0.clone(),
            post_conv_calibrated: true,
            include_cross_loop_messages: false,
            x_pos_rows: None,
            x_bg_rows: None,
        }],
        nullspace_tol: 1e-6,
        eps_bg: 0.005,
        top_k_override: None,
    };
    let leak_rep = simulate_surgery_against_skeleton(&skel, &leak_spec).unwrap();
    assert!(
        !leak_rep.passed && !leak_rep.sites[0].causal_nullspace_passed,
        "Pass 1 (17@1, v29 < 30) must enforce 48-row MessageAttnRes nullspace in simulate.rs"
    );
    assert_eq!(leak_rep.sites[0].causal_reader_count, 48);

    // ── Q4: Rung-1 `MXFP8`-only quiet alcoves (`L20..22`) + `1x32` `MXFP8` `E4M3` `w2` nullspace polish ──
    assert_eq!(
        RUNG1_MXFP8_QUIET_ALCOVES,
        [
            VerifiedQuietAlcove::L20Expert33,
            VerifiedQuietAlcove::L21Expert8,
            VerifiedQuietAlcove::L22Expert113,
        ]
    );
    assert_eq!(DEFAULT_BEHAVIORAL_QUIET_ALCOVES, RUNG1_MXFP8_QUIET_ALCOVES);

    // Reject NVFP4 `L18.{e4, e78}` (`layer < 20`) up front across planning, alcove fitting, and D1 bundle selection:
    let dummy_x = StateMatrix::from_rows("dx", &vec![vec![0.2; d_s]; 8]).unwrap();
    for nvfp4_alcove in [
        VerifiedQuietAlcove::L18Expert4,
        VerifiedQuietAlcove::L18Expert78,
    ] {
        let qob = QuietAlcoveObligation::new(nvfp4_alcove, dummy_x.clone(), vec![0.1; d_s]);
        assert!(
            compile_upstream_quiet_alcoves(
                moe_i,
                &[qob],
                &BTreeMap::from([(18, dummy_x.clone())]),
                &BTreeMap::from([(18, dummy_x.clone())]),
                &skel.routers,
                Some(&skel.post_mlp_sconv),
                Some(&skel.reader_query_bank),
                AlcoveHabitatPolicy::UpstreamQuietOnly,
            )
            .is_err(),
            "NVFP4 alcove {nvfp4_alcove:?} must fail closed up front at compile_upstream_quiet_alcoves"
        );
        assert!(
            build_inkling_alcove_patch_plan(
                d_s,
                vec![InklingDormantAlcoveSpec::single_slot(
                    nvfp4_alcove.layer_index(),
                    nvfp4_alcove.expert_index(),
                    vec![0.1; d_s],
                    -0.2,
                    vec![0.1; d_s],
                    vec![0.1; d_s],
                    vec![0.1; d_s],
                )],
                &[],
            )
            .is_err(),
            "NVFP4 alcove {nvfp4_alcove:?} must fail closed up front at build_inkling_alcove_patch_plan"
        );
    }

    // D1 bundle with both `visit 42` (`L18` NVFP4) and `visit 44` (`L20` MXFP8):
    // - `FirstAvailableQuiet` skips `L18` and selects `L20.e33` cleanly!
    // - `Selected(&[L18Expert4])` fails closed up front!
    let d1_anchors = vec![
        D1AnchorRecord {
            anchor_id: AnchorId::new(0),
            parent_anchor_id: AnchorParent::Root,
            run_id: "q4".into(),
            task_id: "repo-a-1".into(),
            trajectory_role: TrajectoryRole::PrimaryEpisode,
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
            tok_idx: TokenOffset::new(4),
            episode_verdict: EpisodeH0Verdict::Passed,
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(1),
            parent_anchor_id: AnchorParent::Root,
            run_id: "q4".into(),
            task_id: "repo-b-1".into(),
            trajectory_role: TrajectoryRole::PrimaryEpisode,
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
            tok_idx: TokenOffset::new(4),
            episode_verdict: EpisodeH0Verdict::Failed,
            ..D1AnchorRecord::default()
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(2),
            parent_anchor_id: AnchorParent::Root,
            run_id: "q4".into(),
            task_id: "repo-b-bg".into(),
            trajectory_role: TrajectoryRole::PrimaryEpisode,
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 0,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
            tok_idx: TokenOffset::new(1),
            episode_verdict: EpisodeH0Verdict::Pending,
            ..D1AnchorRecord::default()
        },
    ];
    let mut mlp_3 = Vec::new();
    let mut res_3 = Vec::new();
    for a_i in 0..3usize {
        let mut m = vec![0.02_f64; d_s];
        m[0] = 2.0;
        m[4 + a_i] = 3.0;
        let mn = unweighted_rms_norm(&m, INKLING_RMS_EPS);
        let mut r = vec![0.01_f64; d_s];
        for k in 16..d_s {
            let amp = 0.6 + 0.07 * ((k - 16) as f64);
            r[k] = if a_i == 0 { amp } else { -amp };
        }
        for _vs in [42usize, 44] {
            mlp_3.extend_from_slice(&mn);
            res_3.extend_from_slice(&r);
        }
    }
    let d1_st = HydratedLabStatesBundle {
        n_anchors: 3,
        n_sites: 2,
        site_visits: vec![42, 44],
        hidden_size: d_s,
        mlp_in_flat: mlp_3,
        resid_post_flat: res_3,
        h_final_flat: None,
        h_final_present: None,
        final_input_alpha_flat: None,
        final_input_alpha_cols: 0,
        final_input_alpha_present: None,
    };
    assert!(
        compile_quiet_alcoves_from_d1_bundle(
            &d1_anchors,
            &d1_st,
            &skel,
            D1AlcoveOptions {
                alcoves: D1AlcoveSelection::Selected(&[VerifiedQuietAlcove::L18Expert4]),
                readout: D1AlcoveReadout::AllowAnalytical,
                ..Default::default()
            },
        )
        .is_err(),
        "explicitly selecting L18Expert4 must fail closed up front"
    );
    let default_alcove_out = compile_quiet_alcoves_from_d1_bundle(
        &d1_anchors,
        &d1_st,
        &skel,
        D1AlcoveOptions {
            alcoves: D1AlcoveSelection::FirstAvailableQuiet,
            readout: D1AlcoveReadout::AllowAnalytical,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(default_alcove_out.plan.alcoves.len(), 1);
    assert_eq!(default_alcove_out.plan.alcoves[0].layer_index.get(), 20);
    assert_eq!(
        default_alcove_out.plan.alcoves[0].expert_index.as_usize(),
        33
    );
    assert!(default_alcove_out.skeleton_simulation.passed);

    // Full-width `d = 2304` `quantize_and_polish_mxfp8_w2` test:
    // Verify fixed-E8M0 `±1` `E4M3` polish crushes post-dequantization forbidden-subspace leak
    // across `AttnRes` readers + `W_U`, keeps `EMPIRICAL_OUTLIER_COORDS` (`d_2027`) at exact `0.0`,
    // and round-trips bit-identically through `safetensors_surgeon` `MXFP8` `1x32`!
    let d_full = INKLING_HIDDEN_SIZE;
    let readers_2304: Vec<Vec<f64>> = (0..8).map(|_| rng.randn_vec(d_full, 0.5)).collect();
    let wu_2304 = rng.randn_mat(24, d_full, 0.4);
    let sconv_gains_2304: Vec<f64> = (0..d_full)
        .map(|i| 0.45 + 0.15 * (((i * 13) % 7) as f64))
        .collect();
    let mut all_forb = readers_2304.clone();
    for r in 0..wu_2304.nrows() {
        all_forb.push(wu_2304.row(r).to_vec());
    }
    let raw_dir = rng.randn_vec(d_full, 0.8);
    let delta_orth =
        project_orthogonal_two_pass(&raw_dir, &all_forb, &EMPIRICAL_OUTLIER_COORDS, 1e-12).unwrap();
    let w2_preconv: Vec<f64> = (0..d_full)
        .map(|i| {
            if EMPIRICAL_OUTLIER_COORDS.contains(&i) {
                0.0
            } else {
                delta_orth[i] / sconv_gains_2304[i]
            }
        })
        .collect();
    let polish_rec = quantize_and_polish_mxfp8_w2(
        &[w2_preconv],
        Some(&sconv_gains_2304),
        &readers_2304,
        Some(&wu_2304),
        &EMPIRICAL_OUTLIER_COORDS,
        2,
    )
    .unwrap();
    assert!(
        polish_rec.code_updates > 0
            && polish_rec.post_polish_forbidden_leak_l2
                < polish_rec.pre_polish_forbidden_leak_l2 * 0.05,
        "2-sweep E4M3 polish must cut MXFP8 forbidden leak >20x: pre={:.3e} -> post={:.3e} (updates={})",
        polish_rec.pre_polish_forbidden_leak_l2,
        polish_rec.post_polish_forbidden_leak_l2,
        polish_rec.code_updates
    );
    let w2_deq = &polish_rec.dequantized_w2_cols[0];
    for &c in &EMPIRICAL_OUTLIER_COORDS {
        assert_eq!(
            w2_deq[c], 0.0,
            "outlier coordinate {c} (incl. d_2027) must remain exact 0.0"
        );
    }
    for r in 0..d_full {
        let rt = roundtrip_mxfp8_1x32_row_f32(&[w2_deq[r]], "test_idempotence").unwrap();
        assert_eq!(
            rt[0].to_bits(),
            w2_deq[r].to_bits(),
            "polished w2[{r}] must round-trip bit-identically through safetensors_surgeon 1x32 MXFP8"
        );
    }
}

#[test]
fn w0_gadget_linker_public_surface_composes_into_alcove_patch_plan() {
    use portia_compiler_inkling::{
        SWA_EXIT_ANTITILT_LAYERS, W0AlcoveTarget, W0AttentionValveMode,
        W0DirectGeodesicAntitiltOptions, W0JopRouterRepointOptions, W0TwoPortAndOptions,
        W0VoronoiFrameOptions, build_inkling_alcove_patch_plan_with_l23_antitilt,
        compile_w0_direct_geodesic_head_antitilt, compile_w0_jop_router_repoint,
        compile_w0_two_port_and_alcove, synthesize_w0_router_voronoi_frame,
    };
    use std::collections::BTreeSet;

    let d = 64usize;
    let mut rng = DetRng::new(0x7061_D6E7);
    let rw = rng.randn_mat(128, d, 1.0 / (d as f64).sqrt());
    let mut rb: Vec<f64> = (0..128)
        .map(|e| -0.06 + 0.12 * (e as f64 / 128.0))
        .collect();
    rb[61] = -0.38;

    let g = rng.unit_vec(d);
    let u_raw = rng.unit_vec(d);
    let u = project_orthogonal_two_pass(&u_raw, std::slice::from_ref(&g), &[], 1e-12).unwrap();
    let u = normalize_unit_vec(&u).unwrap();
    let readout = rng.unit_vec(d);
    let antenna = rng.unit_vec(d);
    let readers: Vec<Vec<f64>> = (0..3).map(|_| rng.unit_vec(d)).collect();

    let (alcove_spec, alcove_audit) = compile_w0_two_port_and_alcove(
        W0AlcoveTarget::CertifiedDeepVault {
            layer_index: LayerIndex::new(20),
            expert_index: ExpertIndex::try_new(61).unwrap(),
            max_base_bias: -0.25,
        },
        &g,
        &u,
        &readout,
        1.5,
        &rw,
        &rb,
        None,
        &readers,
        None,
        Some(&antenna),
        &W0TwoPortAndOptions::default(),
    )
    .expect("2-port AND Species-A vault");
    assert!(alcove_audit.truth_table_certified);
    assert!(alcove_audit.target_antenna_dot.unwrap() >= 0.0);

    let (x_bg, vor_rec) = synthesize_w0_router_voronoi_frame(
        &rw,
        &rb,
        &BTreeSet::new(),
        &[],
        &W0VoronoiFrameOptions::default(),
    )
    .expect("voronoi");
    assert_eq!(vor_rec.excluded_vault_count, 1);

    let sink_proj = rng.randn_mat(8, d, 0.25);
    let o_gate_proj = rng.randn_mat(64, d, 0.25);
    assert_eq!(SWA_EXIT_ANTITILT_LAYERS, [5, 11, 17, 23]);
    let (l23_valve, l23_rec) = compile_w0_direct_geodesic_head_antitilt(
        &sink_proj,
        &o_gate_proj,
        &rng.unit_vec(d),
        &x_bg,
        &[],
        &W0DirectGeodesicAntitiltOptions {
            layer_index: 23,
            target_heads: vec![1, 3],
            valve_mode: W0AttentionValveMode::CoupledBoth,
            sink_angle_deg: 2.0,
            o_gate_angle_deg: 2.0,
            enforce_unit_sphere: true,
        },
    )
    .expect("L23 valve");
    assert_eq!(l23_rec.qk_perturbation_l2, 0.0);

    let plan = build_inkling_alcove_patch_plan_with_l23_antitilt(
        d,
        vec![alcove_spec],
        &[],
        Some(l23_valve.into_surgeon_spec()),
    )
    .expect("patch plan");
    assert_eq!(plan.alcoves.len(), 1);
    assert!(plan.l23_attention_patch.is_some());

    let (jop_spec, jop_audit) = compile_w0_jop_router_repoint(
        LayerIndex::new(17),
        ExpertIndex::try_new(61).unwrap(),
        &g,
        Some(&u),
        &rw,
        &rb,
        &W0JopRouterRepointOptions::default(),
    )
    .expect("L17 JOP repoint");
    assert_eq!(jop_spec.layer_index.get(), 17);
    assert!(jop_audit.jop_certified);
}
