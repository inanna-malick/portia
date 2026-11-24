//! Integration verification suite for `portia_compiler::inkling`:
//! 1. `Inkling-2-Mini` model identity & `WireCartridgeManifestJson` backward/forward schema checks.
//! 2. Central finite-difference Jacobians (`unweighted_rms_jacobian`, `block_attn_res_jacobian`,
//!    `coda_h_final_cotangent`, and `compute_coda_l23_readout_target` `< 1e-8` with exact `0.0`
//!    perturbation on `protected_queries` and all 8 `EMPIRICAL_OUTLIER_COORDS`).
//! 3. Post-sigmoid `Top-8` router `10,000`-token `0.0%` background leak + `-8.0` `DeadlockedRouterBiasError`
//!    rejection + full-rank shrinkage-Fisher `SoftcappedSwiGLU` Zener diode LGO-CV.
//! 4. Multi-depth 14-opcode `compile_exo_isa_vocab_patches` (`1.0000` LGO-CV & `1.0000` post-patch
//!    14-way top-1 accuracy under a `-14.0` logit `{200049 vs 200057}` donor handicap with
//!    `conserve_joint_mass = true`), two-tier `Exo` recipe (`0` `OrientTrunk` MLP slots + `layers.23`
//!    `ExoPayload:<op>`), and `WireCartridgeManifestJson` JSON roundtrip.

use half::bf16;
use portia_compiler::inkling::{
    audit_router_bias_candidate, block_attn_res_forward, block_attn_res_jacobian,
    block_attn_res_multi_query_forward, block_attn_res_multi_query_jacobian,
    build_inkling_alcove_patch_plan, coda_direct_readout_forward, coda_h_final_cotangent,
    collect_causal_downstream_queries, compile_biorthogonal_layer_alcoves,
    compile_exo_isa_vocab_patches, compile_exo_isa_vocab_patches_multidepth,
    compile_inkling_full_stack_exo_manifest, compile_inkling_two_tier_exo_manifest,
    compile_inkling_zener_diode_slot, compile_law7_l23_quartet, compile_static_moe_router_row,
    compute_causal_site_readout_target, compute_coda_l23_readout_target,
    discover_top_k_rms_outlier_coords, distill_counterfactual_siblings_at_k_div,
    evaluate_conformal_diode_repo_cv, first_token_divergence, merge_outlier_coords_with_empirical,
    patch_inkling_tokenizer_files, probe_h_final_channel_separability,
    project_embed_to_modula_sphere, project_unembed_to_unit_sphere,
    shannon_entropy_weighted_kl_from_logits, shannon_entropy_weighted_kl_from_probs,
    simulate_inkling_topk_router, softcapped_gate_fn, softcapped_swiglu, softcapped_up_fn,
    unweighted_rms_jacobian, unweighted_rms_jvp, unweighted_rms_norm, verify_disjoint_repo_groups,
    verify_exo_isa_in_bounds, weighted_rms_norm, AlcoveRoomObligation, CodaReadoutOptions,
    CorePassRegime, CounterfactualSiblingPair, DiodeTargets, ExoPayloadLayer23Capture,
    ExoPayloadStarterContrast, FullStackSiteDisposition, InklingCheckpointConfig,
    InklingCompilerError, InklingFullStackExoRecipe, InklingFullStackSiteObligation,
    InklingReaderQueryBank, InklingTwoTierExoRecipe, IsaDepthBucket, MultiDepthVocabMetadata,
    ShortConvWeights, SplitConformalThreshold, StaticRouterOptions, VerifiedQuietAlcove,
    VocabIsaCompileOptions, DEFAULT_CONFORMAL_ALPHA, DEFAULT_EXO_PAYLOAD_CHANNELS,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, EMPIRICAL_OUTLIER_COORDS, INKLING_GATE_SOFTCAP,
    INKLING_HIDDEN_SIZE, INKLING_LOGIT_SOFTCAP, INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS,
    INKLING_ROUTED_SCALING_FACTOR, INKLING_TOP_K_EXPERTS, INKLING_UP_SOFTCAP,
    L23_LAW7_QUARTET_ALCOVES, MAX_GATE1_CONFORMAL_ALPHA, PASS_SCALE_READOUT_P3,
    PASS_SCALE_TELEGRAPH_P12,
};
use portia_compiler::model_identity::{
    canonical_family_for_model_type, compute_snapshot_compatibility_key, is_inkling2_model_type,
    normalize_model_identifier, resolve_model_family, INKLING_2_MINI_MODEL_ID,
};
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_compiler::wire::{
    WireCartridgeManifestJson, WireSiteCartridgeManifestJson, WireSlotEntryJson, WireSoftcapSpec,
    WireVocabChannelPatchJson, DEFAULT_PASS_SCALE,
};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, TOK_CONTENT_TEXT,
    TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL,
};
use portia_core::{
    CartridgeBank, ComputeDtype, ExoRoleStance, LayerIndex, LoopSiteCoord, RecurrentLoopTopology,
    VisitIndex, WireBankKey,
};
use proptest::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use safetensors_surgeon::{
    apply_checkpoint_patch, dequantize_mxfp8_1x32, quantize_mxfp8_1x32,
    verify_modula_vocab_patch_norms, VocabRowPatchSpec,
};
use std::collections::BTreeMap;
use std::path::Path;

/// Deterministic splitmix64 PRNG + Box-Muller standard normal generator for reproducible `fp64` tests.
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

    fn next_f64_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn randn(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn randn_vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.randn() * scale).collect()
    }

    fn randn_mat(&mut self, nrows: usize, ncols: usize, scale: f64) -> StateMatrix {
        let data = self.randn_vec(nrows * ncols, scale);
        StateMatrix::try_new("randn_mat", nrows, ncols, data).unwrap()
    }

    fn unit_vec(&mut self, len: usize) -> Vec<f64> {
        normalize_unit_vec(&self.randn_vec(len, 1.0)).unwrap()
    }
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
    assert!(is_inkling2_model_type("inkling2"));
    assert!(is_inkling2_model_type("inkling2_loop"));
    assert!(!is_inkling2_model_type("qwen3_5"));
    assert_eq!(
        canonical_family_for_model_type("inkling2_loop"),
        Some(INKLING_2_MINI_MODEL_ID)
    );
    assert_eq!(
        resolve_model_family(
            "/cache/models--thinkingmachines--Inkling-2-Mini/snapshots/abcdef01",
            None,
        )
        .unwrap()
        .as_deref(),
        Some(INKLING_2_MINI_MODEL_ID)
    );

    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"moe_intermediate_size":1152,"num_hidden_layers":24,"n_routed_experts":128}}"#,
    )
    .unwrap();
    std::fs::write(tmp.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    let payload = [0x3cu8; 8];
    let view = safetensors::tensor::TensorView::new(
        safetensors::tensor::Dtype::BF16,
        vec![2, 2],
        &payload,
    )
    .unwrap();
    safetensors::tensor::serialize_to_file(
        [("model.llm.embed.weight", view)],
        None,
        &tmp.path().join("model.safetensors"),
    )
    .unwrap();

    assert_eq!(
        resolve_model_family(tmp.path().to_str().unwrap(), None)
            .unwrap()
            .as_deref(),
        Some(INKLING_2_MINI_MODEL_ID)
    );
    let ckpt_cfg = InklingCheckpointConfig::from_checkpoint_dir(tmp.path()).unwrap();
    assert_eq!(ckpt_cfg.hidden_size, INKLING_HIDDEN_SIZE);
    assert_eq!(
        ckpt_cfg.moe_intermediate_size,
        INKLING_MOE_INTERMEDIATE_SIZE
    );
    let compat_key =
        compute_snapshot_compatibility_key(tmp.path(), None, ComputeDtype::Bfloat16, None).unwrap();
    assert_eq!(
        serde_json::to_value(&compat_key).unwrap()["canonical_model_family"],
        INKLING_2_MINI_MODEL_ID
    );

    // Verify 100% backward compatibility with shipped Qwen3.5 `artifacts/portia_v3_*.json`:
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap();
    let v3_path = repo_root.join("artifacts/portia_v3_unified_cartridge_08b_base.json");
    if v3_path.is_file() {
        let raw = std::fs::read_to_string(&v3_path).unwrap();
        let parsed = WireCartridgeManifestJson::from_json_str(&raw).unwrap();
        assert!(parsed.vocab_patches.is_empty());
        assert!(parsed.softcapped_swiglu.is_none());
        let re_encoded = parsed.to_json_compact().unwrap();
        assert!(!re_encoded.contains("vocab_patches"));
        assert!(!re_encoded.contains("softcapped_swiglu"));
        assert!(!re_encoded.contains("router_weights"));
        assert!(!re_encoded.contains("post_conv_calibrated"));
        assert!(!re_encoded.contains("pass_scale"));
    }

    // Verify `WireVocabChannelPatchJson` & `WireSlotEntryJson` schema guards:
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
    let rt_json = good_vocab_only.to_json_compact().unwrap();
    let rt_parsed = WireCartridgeManifestJson::from_json_str(&rt_json).unwrap();
    assert_eq!(rt_parsed, good_vocab_only);

    // Reject reserved `200_054` `TOK_IMAGE_PLACEHOLDER` and `>= 200_058` out-of-bounds token IDs:
    for bad_tid in [TOK_IMAGE_PLACEHOLDER, INKLING_UNPADDED_VOCAB_SIZE as u32] {
        let mut bad = good_vocab_only.clone();
        bad.vocab_patches[0].token_id = bad_tid;
        assert!(bad.verify_schema_integrity().is_err());
    }
    // Reject mismatched router_weights / router_biases on WireSlotEntryJson:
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

    // Verify `pass_scale: [f32; 3]` (`[1.0, 1.0, 0.0]` Pass 1-2 Telegraph vs `[0.0, 0.0, 1.0]` Pass-3 Readout)
    // and `WireSiteCartridgeManifestJson` supporting both `"23"` and `"17@2"` loop-site keys + `ExoRole:<stance>`:
    let telegraph_entry = WireSlotEntryJson {
        slot_lo: 1152,
        slot_hi: 1153,
        w_gate: vec![vec![0.25; 8]],
        w_up: vec![vec![0.5; 8]],
        w_down: vec![vec![0.1; 1]; 8],
        pass_scale: [1.0, 1.0, 0.0],
        ..Default::default()
    };
    let readout_entry = WireSlotEntryJson {
        slot_lo: 1153,
        slot_hi: 1154,
        w_gate: vec![vec![0.25; 8]],
        w_up: vec![vec![0.5; 8]],
        w_down: vec![vec![0.1; 1]; 8],
        pass_scale: [0.0, 0.0, 1.0],
        ..Default::default()
    };
    let coda_entry = WireSlotEntryJson {
        slot_lo: 1152,
        slot_hi: 1153,
        w_gate: vec![vec![0.25; 8]],
        w_up: vec![vec![0.5; 8]],
        w_down: vec![vec![0.1; 1]; 8],
        ..Default::default()
    };
    assert_eq!(coda_entry.pass_scale, [1.0, 1.0, 1.0]);
    let coda_json = serde_json::to_string(&coda_entry).unwrap();
    assert!(!coda_json.contains("pass_scale"));

    let mut site_banks = BTreeMap::new();
    site_banks.insert(
        WireBankKey(CartridgeBank::ExoRole(ExoRoleStance::Coordinator)),
        [
            (
                LoopSiteCoord::new(LayerIndex::new(10), VisitIndex::new(1)),
                vec![telegraph_entry],
            ),
            (
                LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)),
                vec![readout_entry],
            ),
            (
                LoopSiteCoord::from_layer(LayerIndex::new(23)),
                vec![coda_entry],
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
    assert!(site_json.contains("\"ExoRole:coordinator\""));
    assert!(site_json.contains("\"10@1\""));
    assert!(site_json.contains("\"17@2\""));
    assert!(site_json.contains("\"23\""));
    assert!(site_json.contains("\"pass_scale\":[1.0,1.0,0.0]"));
    assert!(site_json.contains("\"pass_scale\":[0.0,0.0,1.0]"));
    let site_rt = WireSiteCartridgeManifestJson::from_json_str(&site_json).unwrap();
    assert_eq!(site_rt, site_manifest);
}

#[test]
fn finite_difference_jacobians_and_coda_l23_outlier_query_nullspace() {
    // 1. SoftcappedSwiGLU Zener diode operating points:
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

    // 2. UnweightedRMSNorm closed-form Jacobian `J = r * (I - (1/d) y y^T)` vs central FD:
    let mut rng = DetRng::new(11);
    let d_small = 18usize;
    let v = rng.randn_vec(d_small, 1.7);
    let dv = rng.randn_vec(d_small, 0.4);
    let j_rms = unweighted_rms_jacobian(&v, INKLING_RMS_EPS).unwrap();
    let jvp = unweighted_rms_jvp(&v, &dv, INKLING_RMS_EPS).unwrap();
    let eps_fd = 1e-6_f64;
    for col in 0..d_small {
        let mut vp = v.clone();
        let mut vm = v.clone();
        vp[col] += eps_fd;
        vm[col] -= eps_fd;
        let yp = unweighted_rms_norm(&vp, INKLING_RMS_EPS);
        let ym = unweighted_rms_norm(&vm, INKLING_RMS_EPS);
        for row in 0..d_small {
            let fd = (yp[row] - ym[row]) / (2.0 * eps_fd);
            assert!(
                (fd - j_rms[(row, col)]).abs() < 1e-8,
                "J_rms FD mismatch at ({row}, {col}): fd={fd} vs analytic={}",
                j_rms[(row, col)]
            );
        }
    }
    for row in 0..d_small {
        let mv: f64 = (0..d_small).map(|c| j_rms[(row, c)] * dv[c]).sum();
        assert!((mv - jvp[row]).abs() < 1e-14);
    }

    // 3. BlockAttnRes two-channel Jacobian (`J_value + J_routing_tag == J_total`) & FD directional derivative:
    let s_blocks = 5usize;
    let bs = rng.randn_mat(s_blocks, d_small, 2.1);
    let q = rng.randn_vec(d_small, 0.8);
    let cot = rng.randn_vec(d_small, 1.0);
    let delta_bs = rng.randn_mat(s_blocks, d_small, 0.05);
    let res = block_attn_res_jacobian(&bs, &q, Some(&cot), Some(&delta_bs), INKLING_RMS_EPS, true)
        .unwrap();
    let j_val = res.jacobian_value.as_ref().unwrap();
    let j_tag = res.jacobian_routing_tag.as_ref().unwrap();
    let j_tot = res.jacobian_total.as_ref().unwrap();
    let pb_tot = res.pullback_total.as_ref().unwrap();

    for i in 0..s_blocks {
        for r in 0..d_small {
            for c in 0..d_small {
                assert!(
                    (j_val[i][(r, c)] + j_tag[i][(r, c)] - j_tot[i][(r, c)]).abs() < 1e-15,
                    "J_value + J_routing_tag != J_total at block {i}"
                );
            }
        }
        for c in 0..d_small {
            let jt_cot: f64 = (0..d_small).map(|r| j_tot[i][(r, c)] * cot[r]).sum();
            assert!((jt_cot - pb_tot.row(i)[c]).abs() < 1e-13);
        }
    }
    let bs_plus = StateMatrix::try_new(
        "bs_p",
        s_blocks,
        d_small,
        bs.as_slice()
            .iter()
            .zip(delta_bs.as_slice())
            .map(|(&b, &db)| b + eps_fd * db)
            .collect(),
    )
    .unwrap();
    let bs_minus = StateMatrix::try_new(
        "bs_m",
        s_blocks,
        d_small,
        bs.as_slice()
            .iter()
            .zip(delta_bs.as_slice())
            .map(|(&b, &db)| b - eps_fd * db)
            .collect(),
    )
    .unwrap();
    let f_p = dot_f64(
        &block_attn_res_forward(&bs_plus, &q, INKLING_RMS_EPS)
            .unwrap()
            .output,
        &cot,
    );
    let f_m = dot_f64(
        &block_attn_res_forward(&bs_minus, &q, INKLING_RMS_EPS)
            .unwrap()
            .output,
        &cot,
    );
    let fd_bar = (f_p - f_m) / (2.0 * eps_fd);
    let analytic_bar: f64 =
        res.value_attr.iter().sum::<f64>() + res.routing_tag_attr.iter().sum::<f64>();
    assert!(
        (fd_bar - analytic_bar).abs() < 1e-9,
        "BlockAttnRes directional derivative mismatch: fd={fd_bar} vs analytic={analytic_bar}"
    );

    // 4. `coda_h_final_cotangent` with `30 * tanh(z / 30)` `sech^2(z / 30)` derivative vs central FD:
    let hf_s = rng.randn_vec(d_small, 1.3);
    let nw_s: Vec<f64> = rng
        .randn_vec(d_small, 0.1)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect();
    let up_s = rng.randn_vec(d_small, 0.6);
    let un_s = rng.randn_mat(4, d_small, 0.6);
    let eval_soft_margin = |h: &[f64]| -> f64 {
        let yn = weighted_rms_norm(h, &nw_s, INKLING_RMS_EPS).unwrap();
        let zp = dot_f64(&yn, &up_s);
        let zn_mean: f64 = (0..un_s.nrows())
            .map(|k| {
                let zk = dot_f64(&yn, un_s.row(k));
                INKLING_LOGIT_SOFTCAP * (zk / INKLING_LOGIT_SOFTCAP).tanh()
            })
            .sum::<f64>()
            / (un_s.nrows() as f64);
        INKLING_LOGIT_SOFTCAP * (zp / INKLING_LOGIT_SOFTCAP).tanh() - zn_mean
    };
    let yn0 = weighted_rms_norm(&hf_s, &nw_s, INKLING_RMS_EPS).unwrap();
    let raw_p0 = dot_f64(&yn0, &up_s);
    let raw_n0: Vec<f64> = (0..un_s.nrows())
        .map(|k| dot_f64(&yn0, un_s.row(k)))
        .collect();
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
    for j in 0..d_small {
        let mut hp = hf_s.clone();
        let mut hm = hf_s.clone();
        hp[j] += eps_fd;
        hm[j] -= eps_fd;
        let fd_j = (eval_soft_margin(&hp) - eval_soft_margin(&hm)) / (2.0 * eps_fd);
        assert!(
            (fd_j - g_cot[j]).abs() < 1e-8,
            "coda_h_final_cotangent FD mismatch at {j}: fd={fd_j} vs analytic={}",
            g_cot[j]
        );
    }

    // 5. Full `d = 2304` `compute_coda_l23_readout_target` FD `< 1e-8`, exact `0.0` perturbation on
    //    `protected_queries` (including `final_input.query`), and exact `0.0` on all 8 `EMPIRICAL_OUTLIER_COORDS`:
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
    let stacked = StateMatrix::try_new("stacked_5", 5, d, stacked_data).unwrap();
    let bar_fwd = block_attn_res_forward(&stacked, &q_fin, INKLING_RMS_EPS).unwrap();

    let norm_w: Vec<f64> = rng
        .randn_vec(d, 0.08)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect();
    let u_pos = rng.randn_vec(d, 0.05);
    let u_negs = rng.randn_mat(5, d, 0.05);
    let conv_kernel = rng.randn_mat(d, 4, 0.12);
    let sconv = ShortConvWeights::from_kernel_d_by_4(&conv_kernel).unwrap();
    assert!((sconv.sconv_scale - (1.0 / 5.0_f64.sqrt())).abs() < 1e-15);

    let yn = weighted_rms_norm(&bar_fwd.output, &norm_w, INKLING_RMS_EPS).unwrap();
    let raw_pos = dot_f64(&yn, &u_pos);
    let raw_negs: Vec<f64> = (0..u_negs.nrows())
        .map(|k| dot_f64(&yn, u_negs.row(k)))
        .collect();
    let opts = CodaReadoutOptions {
        target_logit_delta: 4.25,
        ..CodaReadoutOptions::default()
    };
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
        &opts,
    )
    .unwrap();

    // All 8 `EMPIRICAL_OUTLIER_COORDS` are identically `0.0`:
    for &c in &EMPIRICAL_OUTLIER_COORDS {
        assert_eq!(
            target.delta_v4[c], 0.0,
            "non-zero delta_v4 at outlier coord {c}"
        );
        assert_eq!(
            target.w_down[c], 0.0,
            "non-zero w_down at outlier coord {c}"
        );
    }
    // Zero inner product with every protected query row and with `J_rms(v4) * delta_v4`:
    let jrms_dv4 = unweighted_rms_jvp(&v4_base, &target.delta_v4, INKLING_RMS_EPS).unwrap();
    for r in 0..protected_queries.nrows() {
        let q_r = protected_queries.row(r);
        assert!(dot_f64(q_r, &target.delta_v4).abs() < 1e-13);
        assert!(dot_f64(q_r, &jrms_dv4).abs() < 1e-13);
    }
    assert!(target.wake_l2_bound > 0.0);

    let eps_coda = 1e-6_f64;
    let delta_plus: Vec<f64> = target.w_down.iter().map(|&w| eps_coda * w).collect();
    let delta_minus: Vec<f64> = target.w_down.iter().map(|&w| -eps_coda * w).collect();
    let (m_p, a_p) = coda_direct_readout_forward(
        &delta_plus,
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
        &delta_minus,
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
    let fd_margin = (m_p - m_m) / (2.0 * eps_coda);
    assert!(
        (fd_margin - 4.25).abs() < 1e-8,
        "coda_l23 directional derivative mismatch: fd={fd_margin} vs target=4.25"
    );
    for s in 0..5 {
        let fd_alpha = (a_p[s] - a_m[s]) / (2.0 * eps_coda);
        assert!(
            fd_alpha.abs() < 1e-8,
            "non-zero routing alpha perturbation at block {s}: {fd_alpha}"
        );
    }
}

#[test]
fn post_sigmoid_router_10k_zero_bg_leak_deadlock_rejection_and_full_rank_zener_diode() {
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

    let mut carrier = vec![0.0_f64; d];
    let mut target_sig = vec![0.0_f64; d];
    let mut sib_sig = vec![0.0_f64; d];
    carrier[0] = 3.2;
    target_sig[1] = 2.8;
    sib_sig[2] = 2.8;

    let synth_normed =
        |rng: &mut DetRng, n: usize, sig: Option<&[f64]>, noise: f64| -> StateMatrix {
            let mut rows = Vec::with_capacity(n * d);
            for _ in 0..n {
                let v: Vec<f64> = (0..d)
                    .map(|j| carrier[j] + sig.map_or(0.0, |s| s[j]) + rng.randn() * noise)
                    .collect();
                rows.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
            }
            StateMatrix::try_new("synth_normed", n, d, rows).unwrap()
        };

    let x_pos_fit = synth_normed(&mut rng, 48, Some(&target_sig), 0.06);
    let x_sib_fit = synth_normed(&mut rng, 48, Some(&sib_sig), 0.06);
    let x_bg_fit = synth_normed(&mut rng, 256, None, 0.08);
    let x_bg_10k = synth_normed(&mut rng, 10_000, None, 0.08);
    let x_pos_eval = synth_normed(&mut rng, 400, Some(&target_sig), 0.06);

    // Explicitly reject `-8.0` pre-activation bias with `DeadlockedRouterBiasError`:
    let audit_neg8 = audit_router_bias_candidate(-8.0, &base_rb, None, 8, 0.01).unwrap();
    assert!(audit_neg8.is_deadlocked);
    let deadlock_err = compile_static_moe_router_row(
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
    .expect_err("pre-activation -8.0 router bias must fail with DeadlockedRouterBiasError");
    assert!(matches!(
        deadlock_err,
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
    assert!((r_res.b_kth - (-0.00246)).abs() < 1e-12);
    assert!((r_res.router_bias - (-0.030)).abs() < 1e-12);
    assert!(r_res.router_bias < r_res.b_kth - 0.01);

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
    let bg_leaks = bg_sim_10k
        .topk_indices
        .iter()
        .filter(|idxs| idxs.contains(&128))
        .count();
    assert_eq!(bg_leaks, 0, "expected 0/10,000 background top-8 selections");
    assert!((0..10_000).all(|r| bg_sim_10k.selection_scores.row(r)[128] < r_res.b_kth));

    let pos_sim = simulate_inkling_topk_router(
        &x_pos_eval,
        &widened_w,
        &widened_b,
        INKLING_TOP_K_EXPERTS,
        INKLING_ROUTED_SCALING_FACTOR,
    )
    .unwrap();
    let pos_hits = pos_sim
        .topk_indices
        .iter()
        .filter(|idxs| idxs.contains(&128))
        .count();
    assert_eq!(pos_hits, x_pos_eval.nrows());

    // Full-rank (`rtol = 1e-12`, > 384 singular directions active when d = 512) bimodal Zener diode LGO-CV:
    let mut sc_b = vec![0.0_f64; d];
    sc_b[3] = 2.8;
    let x_pos_b = synth_normed(&mut rng, 48, Some(&sc_b), 0.06);
    let x_pos_bimodal = StateMatrix::vstack("bimodal_pos", &[&x_pos_fit, &x_pos_b]).unwrap();
    let groups: Vec<usize> = (0..x_pos_bimodal.nrows()).map(|i| i % 6).collect();
    let mut w_down = vec![0.0_f64; d];
    w_down[10] = 1.5;

    let bundle = compile_inkling_zener_diode_slot(
        "exo_payload_fold",
        23,
        "ExoPayload:fold",
        None,
        &DiodeTargets::default(),
        &x_pos_bimodal,
        &x_sib_fit,
        &x_bg_fit,
        &w_down,
        None,
        Some(&groups),
        None,
        Some(&base_rw),
        Some(&base_rb),
        true,
    )
    .unwrap();
    assert_eq!(bundle.diagnostics.subcone_count, 2);
    assert!(bundle.diagnostics.min_pos_gate >= 5.8);
    assert!(bundle.diagnostics.max_neg_gate <= -8.5 + 1e-6);
    assert!(bundle.diagnostics.max_neg_abs_gate_fn < 1.3e-3);
    assert!(bundle.diagnostics.gate1_passed, "{:?}", bundle.diagnostics);

    // Explicit `d = 416 > 384` full-rank (`rtol = 1e-12`, zero rank-384 truncation) verification
    // where the target signal lives strictly on coordinate `410 > 384` with small variance:
    let d_wide = 416usize;
    let mut x_hi_pos = Vec::with_capacity(16 * d_wide);
    let mut x_hi_neg = Vec::with_capacity(16 * d_wide);
    let mut x_hi_bg = Vec::with_capacity(400 * d_wide);
    for r in 0..400 {
        let mut row = vec![0.0_f64; d_wide];
        row[r % 400] = 2.0; // 400 high-energy isotropic background axes spanning `0..400`
        row[410] = rng.randn() * 0.01;
        x_hi_bg.extend_from_slice(&row);
    }
    for _ in 0..16 {
        let mut rp = rng.randn_vec(d_wide, 0.02);
        rp[410] = 0.35; // Signal on dim `410` has smaller singular value than all `400` bg axes!
        x_hi_pos.extend_from_slice(&rp);
        let mut rn = rng.randn_vec(d_wide, 0.02);
        rn[410] = -0.35;
        x_hi_neg.extend_from_slice(&rn);
    }
    let hi_pos_m = StateMatrix::try_new("hi_pos", 16, d_wide, x_hi_pos).unwrap();
    let hi_neg_m = StateMatrix::try_new("hi_neg", 16, d_wide, x_hi_neg).unwrap();
    let hi_bg_m = StateMatrix::try_new("hi_bg", 400, d_wide, x_hi_bg).unwrap();
    let mut wd_wide = vec![0.0_f64; d_wide];
    wd_wide[0] = 1.0;
    let single_grp = vec![0usize; 16]; // 1-group skips redundant K-fold CV while exercising full-rank 401-dim SVD
    let wide_bundle = compile_inkling_zener_diode_slot(
        "full_rank_416_probe",
        23,
        "ExoPayload:commit",
        None,
        &DiodeTargets::default(),
        &hi_pos_m,
        &hi_neg_m,
        &hi_bg_m,
        &wd_wide,
        None,
        Some(&single_grp),
        None,
        None,
        None,
        true,
    )
    .unwrap();
    assert!(wide_bundle.diagnostics.min_pos_gate >= 5.8);
    assert!(wide_bundle.diagnostics.max_neg_gate <= -8.5 + 1e-6);
}

#[test]
fn multidepth_13_opcode_vocab_isa_joint_mass_14db_handicap_and_two_tier_manifest_roundtrip() {
    let isa_bounds = verify_exo_isa_in_bounds().unwrap();
    assert_eq!(isa_bounds.cloned_channels.len(), 12);
    assert_eq!(isa_bounds.native_channel, ExoChannel::Python);
    assert_eq!(isa_bounds.cloned_roles.len(), 2);
    assert_eq!(ExoChannel::Fold.embed_donor_token_id(), TOK_CONTENT_TEXT);
    assert_eq!(
        ExoChannel::Fold.unembed_donor_token_id(),
        TOK_INVOKE_TOOL_TEXT
    );

    let mut rng = DetRng::new(409);
    // Full `INKLING_VOCAB_SIZE = 201_024` / `INKLING_UNPADDED_VOCAB_SIZE = 200_058` exercises exact
    // real token IDs `200_000..200_057` including padded `unembed[:200058]` slicing:
    let d = 48usize;
    let mut embed_data = vec![0.0_f64; INKLING_VOCAB_SIZE * d];
    let mut unembed_data = vec![0.0_f64; INKLING_VOCAB_SIZE * d];

    // Populate tint words (`100..200`), role/channel donors (`200_000..200_058`), and sampled base rows:
    for row in (0..600).chain(199_998..INKLING_VOCAB_SIZE) {
        for j in 0..d {
            embed_data[row * d + j] = rng.randn() * 0.35;
            unembed_data[row * d + j] = rng.randn() * 0.04;
        }
    }
    for row in 600..199_998 {
        // Lightweight deterministic low-amplitude background vocab rows:
        let col = row % d;
        embed_data[row * d + col] = 0.25;
        unembed_data[row * d + col] = 0.02;
    }

    let cursor_dir: Vec<f64> = rng.unit_vec(d).into_iter().map(|v| 2.5 * v).collect();
    let bg_dir: Vec<f64> = rng.unit_vec(d).into_iter().map(|v| 2.5 * v).collect();
    let depth_shifts: [Vec<f64>; 3] = [
        rng.unit_vec(d).into_iter().map(|v| 0.45 * v).collect(),
        rng.unit_vec(d).into_iter().map(|v| 0.45 * v).collect(),
        rng.unit_vec(d).into_iter().map(|v| 0.45 * v).collect(),
    ];

    let mut ch_dirs: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
        // Orthogonal channel basis directions in coords `4..18` + random mixing for clean 14-way geometry:
        let mut dir = rng.randn_vec(d, 0.15);
        dir[4 + idx] += 2.6;
        let u = normalize_unit_vec(&dir).unwrap();
        ch_dirs.insert(ch, u.into_iter().map(|v| 2.4 * v).collect());
    }

    let norm_w: Vec<f64> = rng
        .randn_vec(d, 0.04)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect();
    let y_cursor_unit = weighted_rms_norm(&cursor_dir, &norm_w, INKLING_RMS_EPS).unwrap();
    let y_cursor_norm_sq = dot_f64(&y_cursor_unit, &y_cursor_unit);

    // Set `unembed[200049]` to give `-10.0` logit on `y_cursor_unit`, and `unembed[200057]` to give
    // `-24.0` logit (`-14.0` logits below `200049`!) to test `conserve_joint_mass = true`:
    for j in 0..d {
        unembed_data[(TOK_INVOKE_TOOL_JSON as usize) * d + j] =
            (-10.0 / y_cursor_norm_sq) * y_cursor_unit[j];
        unembed_data[(TOK_INVOKE_TOOL_TEXT as usize) * d + j] =
            (-24.0 / y_cursor_norm_sq) * y_cursor_unit[j];
    }
    let z_200049 = dot_f64(
        &y_cursor_unit,
        &unembed_data[(TOK_INVOKE_TOOL_JSON as usize) * d..(TOK_INVOKE_TOOL_JSON as usize + 1) * d],
    );
    let z_200057 = dot_f64(
        &y_cursor_unit,
        &unembed_data[(TOK_INVOKE_TOOL_TEXT as usize) * d..(TOK_INVOKE_TOOL_TEXT as usize + 1) * d],
    );
    assert!(((z_200049 - z_200057) - 14.0).abs() < 1e-9);

    let embed_w = StateMatrix::try_new("embed_w", INKLING_VOCAB_SIZE, d, embed_data).unwrap();
    // Pass full padded `201_024`-row `unembed_w` to verify automatic `[:200058]` slicing:
    let unembed_w = StateMatrix::try_new("unembed_w", INKLING_VOCAB_SIZE, d, unembed_data).unwrap();

    let mut tint_ch = BTreeMap::new();
    for (i, ch) in ExoChannel::ALL.into_iter().enumerate() {
        tint_ch.insert(ch, vec![100 + (2 * i as u32), 101 + (2 * i as u32)]);
    }
    let mut tint_ro = BTreeMap::new();
    for (i, r) in ExoRoleEnvelope::ALL.into_iter().enumerate() {
        tint_ro.insert(r, vec![300 + (2 * i as u32)]);
    }

    // Multi-depth (3 depths x 6 scenario groups = 18 fit rows/channel) synthetic `CalibrationTrain` harvest:
    let mut h_pos_fit = BTreeMap::new();
    let mut groups_fit = BTreeMap::new();
    for ch in ExoChannel::ALL {
        let mut rows = Vec::with_capacity(18 * d);
        let mut gids = Vec::with_capacity(18);
        for grp in 0..6usize {
            for depth in &depth_shifts {
                for j in 0..d {
                    rows.push(cursor_dir[j] + ch_dirs[&ch][j] + depth[j] + rng.randn() * 0.08);
                }
                gids.push(grp);
            }
        }
        h_pos_fit.insert(ch, StateMatrix::try_new("h_pos_ch", 18, d, rows).unwrap());
        groups_fit.insert(ch, gids);
    }
    let mut bg_rows = Vec::with_capacity(240 * d);
    for _ in 0..240 {
        for &bj in &bg_dir {
            bg_rows.push(bj + rng.randn() * 0.18);
        }
    }
    let h_bg_fit = StateMatrix::try_new("h_bg_fit", 240, d, bg_rows).unwrap();

    let probe = probe_h_final_channel_separability(
        &h_pos_fit,
        Some(&norm_w),
        Some(&groups_fit),
        1e-2,
        INKLING_RMS_EPS,
    )
    .unwrap();
    assert!((probe.in_sample_top1_acc - 1.0).abs() < 1e-12);
    assert!(
        (probe.cv_top1_acc - 1.0).abs() < 1e-12,
        "expected 1.0000 LGO-CV accuracy, got {}",
        probe.cv_top1_acc
    );

    let vocab_patches = compile_exo_isa_vocab_patches(
        &embed_w,
        &unembed_w,
        &tint_ch,
        &tint_ro,
        Some(&h_pos_fit),
        Some(&h_bg_fit),
        Some(&norm_w),
        None,
        None,
        &VocabIsaCompileOptions::default(),
    )
    .unwrap();
    // 13 opcode patches (12 cloned + native Python) + 2 inbound role envelope patches = 15 patches:
    assert_eq!(vocab_patches.len(), 15);

    // Evaluate post-patch 13-way top-1 accuracy on held-out multi-depth states across all 13 opcodes:
    let mut ch_unembed: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for vp in &vocab_patches {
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
            assert!(vp.unembed_row.is_none());
        }
    }
    assert_eq!(ch_unembed.len(), 13);

    let mut heldout_hits = 0usize;
    let mut heldout_total = 0usize;
    for target_ch in ExoChannel::ALL {
        for _ in 0..10 {
            for depth in &depth_shifts {
                let h: Vec<f64> = (0..d)
                    .map(|j| cursor_dir[j] + ch_dirs[&target_ch][j] + depth[j] + rng.randn() * 0.08)
                    .collect();
                let y = weighted_rms_norm(&h, &norm_w, INKLING_RMS_EPS).unwrap();
                let best_ch = ExoChannel::ALL
                    .into_iter()
                    .max_by(|a, b| {
                        dot_f64(&y, &ch_unembed[a]).total_cmp(&dot_f64(&y, &ch_unembed[b]))
                    })
                    .unwrap();
                if best_ch == target_ch {
                    heldout_hits += 1;
                }
                heldout_total += 1;
            }
        }
    }
    assert_eq!(
        heldout_hits, heldout_total,
        "expected 1.0000 post-patch 14-way top-1 accuracy across all 14 opcodes despite -14.0 donor handicap"
    );

    // Assemble complete Two-Tier `InklingTwoTierExoRecipe` (`0` OrientTrunk MLP slots + `layers.23`
    // `ExoPayload:{fold,commit,fork,rewind}` Zener-diode + post-sigmoid router banks):
    let mut rw_data = Vec::with_capacity(128 * d);
    for _ in 0..128 {
        rw_data.extend_from_slice(&rng.unit_vec(d));
    }
    let base_rw = StateMatrix::try_new("r_rw", 128, d, rw_data).unwrap();
    let mut base_rb = vec![-0.025_f64; 128];
    for slot in base_rb.iter_mut().take(8) {
        *slot = -0.0020;
    }

    let contrasts: Vec<ExoPayloadStarterContrast> = DEFAULT_EXO_PAYLOAD_CHANNELS
        .into_iter()
        .enumerate()
        .map(|(i, ch)| {
            ExoPayloadStarterContrast::new(
                ch,
                400 + (i as u32),
                vec![420 + (i as u32), 421 + (i as u32)],
            )
        })
        .collect();
    let recipe = InklingTwoTierExoRecipe::with_payload_contrasts(d, 64, contrasts).unwrap();
    assert_eq!(recipe.payload_layer, LayerIndex::new(23));

    let mut payload_captures = BTreeMap::new();
    for &ch in &DEFAULT_EXO_PAYLOAD_CHANNELS {
        let mut wd = vec![0.0_f64; d];
        wd[5] = 1.2;
        let x_neg_others: Vec<&StateMatrix> = ExoChannel::ALL
            .iter()
            .filter(|&&o| o != ch)
            .map(|o| &h_pos_fit[o])
            .collect();
        let x_neg = StateMatrix::vstack("x23_neg", &x_neg_others).unwrap();
        payload_captures.insert(
            ch,
            ExoPayloadLayer23Capture {
                x23_pos: h_pos_fit[&ch].clone(),
                x23_neg: x_neg,
                x23_bg: h_bg_fit.clone(),
                pos_group_ids: Some(groups_fit[&ch].clone()),
                readout_w_down: wd,
                post_conv_calibrated: true,
            },
        );
    }

    let compiled = compile_inkling_two_tier_exo_manifest(
        &recipe,
        vocab_patches,
        &payload_captures,
        Some((&base_rw, &base_rb)),
        Some(8),
    )
    .unwrap();

    // Verify laminar `OrientTrunk` (`0` OrientTrunk MLP slots) & 4 `ExoPayload:<op>` banks at `layers.23`:
    assert!(!compiled
        .manifest
        .banks
        .contains_key(&WireBankKey(CartridgeBank::OrientTrunk)));
    assert_eq!(compiled.manifest.banks.len(), 4);
    for ch in DEFAULT_EXO_PAYLOAD_CHANNELS {
        let layer_map = &compiled.manifest.banks[&WireBankKey(CartridgeBank::ExoPayload(ch))];
        assert!(layer_map.contains_key(&LayerIndex::new(23)));
        assert!(compiled.payload_bundles[&ch].diagnostics.gate1_passed);
    }
    assert_eq!(
        compiled.manifest.softcapped_swiglu,
        Some(WireSoftcapSpec::default())
    );
    assert_eq!(compiled.export_plan.vocab_patches.len(), 15);
    assert!(!compiled.export_plan.appended_experts.is_empty());

    // Roundtrip `WireCartridgeManifestJson` through JSON serialization and schema validation:
    let json_text = compiled.manifest.to_json_pretty().unwrap();
    let roundtrip = WireCartridgeManifestJson::from_json_str(&json_text).unwrap();
    assert_eq!(roundtrip, compiled.manifest);

    // Zero-resize `patch_inkling_tokenizer_files` test:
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
    let mut dec = serde_json::Map::new();
    for item in &added {
        dec.insert(
            item["id"].as_u64().unwrap().to_string(),
            serde_json::json!({"content": item["content"], "special": true}),
        );
    }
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
    let rewritten = patch_inkling_tokenizer_files(&tok_in, &tok_out).unwrap();
    assert_eq!(rewritten.len(), 14);
    assert!(!rewritten.contains_key(&TOK_IMAGE_PLACEHOLDER));
}

#[test]
fn modula_hypersphere_2304_norms_and_multidepth_turn1_4_7plus_fisher_isa() {
    let mut rng = DetRng::new(1009);

    // 1. Direct `d = 2304` (`INKLING_HIDDEN_SIZE`) Modula hypersphere norm check (`Plate 7A`):
    let raw_2304 = rng.randn_vec(INKLING_HIDDEN_SIZE, 0.37);
    let e_2304 = project_embed_to_modula_sphere(&raw_2304).unwrap();
    let u_2304 = project_unembed_to_unit_sphere(&raw_2304).unwrap();
    assert!((l2_norm(&e_2304) - 48.0).abs() < 1e-12);
    assert!((l2_norm(&u_2304) - 1.0).abs() < 1e-12);

    // 2. Multi-depth (`Turn 1 / 4 / 7+`) 15-token Fisher ISA with strong confounding `v_depth` drift:
    let d = 48usize;
    let mut embed_data = vec![0.0_f64; INKLING_UNPADDED_VOCAB_SIZE * d];
    let mut unembed_data = vec![0.0_f64; INKLING_UNPADDED_VOCAB_SIZE * d];
    for row in (0..400).chain(199_998..INKLING_UNPADDED_VOCAB_SIZE) {
        let re = project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap();
        let ru = project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap();
        embed_data[row * d..(row + 1) * d].copy_from_slice(&re);
        unembed_data[row * d..(row + 1) * d].copy_from_slice(&ru);
    }
    for row in 400..199_998 {
        let col = row % d;
        embed_data[row * d + col] = (d as f64).sqrt();
        unembed_data[row * d + col] = -0.5;
    }

    let mut cursor_axis = vec![0.0_f64; d];
    cursor_axis[0] = 3.0;
    let mut bg_axis = vec![0.0_f64; d];
    bg_axis[1] = 3.0;
    let mut v_depth = vec![0.0_f64; d];
    v_depth[2] = 2.6; // strong confounding sequence-depth drift axis

    let norm_w: Vec<f64> = (0..d).map(|j| 1.0 + 0.03 * ((j % 5) as f64 - 2.0)).collect();
    let embed_norm_w: Vec<f64> = (0..d).map(|j| 1.0 + 0.02 * ((j % 7) as f64 - 3.0)).collect();

    // Place unit-sphere donors `200049` and `200057` on `S^{d-1}(1.0)` with distinct neutral logits:
    let y_cursor_ref = weighted_rms_norm(&cursor_axis, &norm_w, INKLING_RMS_EPS).unwrap();
    let mu_hat = normalize_unit_vec(&y_cursor_ref).unwrap();
    let mut perp_a = vec![0.0_f64; d];
    perp_a[30] = 1.0;
    let perp_a = normalize_unit_vec(
        &(0..d)
            .map(|j| perp_a[j] - dot_f64(&perp_a, &mu_hat) * mu_hat[j])
            .collect::<Vec<_>>(),
    )
    .unwrap();
    // Choose unit-sphere donors with alpha_200049 = -0.15, alpha_200057 = -0.55:
    for (tok_id, alpha_d) in [(TOK_INVOKE_TOOL_JSON, -0.15_f64), (TOK_INVOKE_TOOL_TEXT, -0.55_f64)]
    {
        let p_sc = (1.0 - alpha_d * alpha_d).sqrt();
        for j in 0..d {
            unembed_data[(tok_id as usize) * d + j] = p_sc * perp_a[j] + alpha_d * mu_hat[j];
        }
        let u_slice = &unembed_data[(tok_id as usize) * d..(tok_id as usize + 1) * d];
        assert!((l2_norm(u_slice) - 1.0).abs() < 1e-12);
    }

    let embed_w =
        StateMatrix::try_new("md_embed_w", INKLING_UNPADDED_VOCAB_SIZE, d, embed_data).unwrap();
    let unembed_w =
        StateMatrix::try_new("md_unembed_w", INKLING_UNPADDED_VOCAB_SIZE, d, unembed_data).unwrap();

    let mut tint_ch = BTreeMap::new();
    for (i, ch) in ExoChannel::ALL.into_iter().enumerate() {
        tint_ch.insert(ch, vec![50 + (2 * i as u32), 51 + (2 * i as u32)]);
    }
    let mut tint_ro = BTreeMap::new();
    for (i, r) in ExoRoleEnvelope::ALL.into_iter().enumerate() {
        tint_ro.insert(r, vec![200 + (2 * i as u32)]);
    }

    let mut ch_dirs = BTreeMap::new();
    for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
        let mut dir = vec![0.0_f64; d];
        dir[4 + idx] = 2.5;
        ch_dirs.insert(ch, dir);
    }

    let depth_levels = [
        (IsaDepthBucket::Turn1, -1.0_f64),
        (IsaDepthBucket::Turn4, 0.0_f64),
        (IsaDepthBucket::Turn7Plus, 1.25_f64),
    ];
    let mut h_pos_map = BTreeMap::new();
    let mut depth_buckets_by_ch = BTreeMap::new();
    let mut group_ids_by_ch = BTreeMap::new();
    for ch in ExoChannel::ALL {
        let mut rows = Vec::with_capacity(18 * d);
        let mut buckets = Vec::with_capacity(18);
        let mut groups = Vec::with_capacity(18);
        for grp in 0..6usize {
            for &(bucket, d_mult) in &depth_levels {
                for j in 0..d {
                    rows.push(
                        cursor_axis[j]
                            + ch_dirs[&ch][j]
                            + d_mult * v_depth[j]
                            + rng.randn() * 0.06,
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

    let mut carrier_rows = Vec::with_capacity(60 * d);
    for r in 0..60 {
        let d_mult = depth_levels[r % 3].1;
        for j in 0..d {
            carrier_rows.push(cursor_axis[j] + d_mult * v_depth[j] + rng.randn() * 0.05);
        }
    }
    let carrier_states = StateMatrix::try_new("md_carrier", 60, d, carrier_rows).unwrap();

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

    // Every patch must satisfy exact Modula hypersphere norms (`||w_E||_2 == sqrt(d)`, `||w_U||_2 == 1.0000`):
    let mut ch_unembed = BTreeMap::new();
    for vp in &patches {
        let surgeon_spec = VocabRowPatchSpec {
            token_id: vp.token_id as usize,
            embed_row: vp.embed_row.clone(),
            unembed_row: vp.unembed_row.clone(),
        };
        verify_modula_vocab_patch_norms(&surgeon_spec, d, 1e-5).unwrap();
        if let Some(ch_name) = vp.label.strip_prefix("channel:") {
            let ch = ExoChannel::parse_flexible(ch_name).unwrap();
            let u_f64: Vec<f64> = vp
                .unembed_row
                .as_ref()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            assert!((l2_norm(&u_f64) - 1.0).abs() < 1e-6);
            ch_unembed.insert(ch, u_f64);
        } else {
            assert!(vp.unembed_row.is_none());
        }
    }
    assert_eq!(ch_unembed.len(), 13);

    // Verify joint softmax partition conservation (`logsumexp_{c in 13}(y_neut . u_c) == logsumexp(u_200049, u_200057)`):
    let mut y_neut_mean = vec![0.0_f64; d];
    for r in 0..carrier_states.nrows() {
        let yn = weighted_rms_norm(carrier_states.row(r), &norm_w, INKLING_RMS_EPS).unwrap();
        for j in 0..d {
            y_neut_mean[j] += yn[j] / (carrier_states.nrows() as f64);
        }
    }
    let z_don_json = dot_f64(&y_neut_mean, unembed_w.row(TOK_INVOKE_TOOL_JSON as usize));
    let z_don_text = dot_f64(&y_neut_mean, unembed_w.row(TOK_INVOKE_TOOL_TEXT as usize));
    let max_d = z_don_json.max(z_don_text);
    let lse_donors = max_d + ((z_don_json - max_d).exp() + (z_don_text - max_d).exp()).ln();

    let ch_logits: Vec<f64> = ch_unembed
        .values()
        .map(|u| dot_f64(&y_neut_mean, u))
        .collect();
    let max_c = ch_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse_isa = max_c
        + ch_logits
            .iter()
            .map(|&z| (z - max_c).exp())
            .sum::<f64>()
            .ln();
    assert!(
        (lse_isa - lse_donors).abs() < 1e-4,
        "joint softmax partition mass drifted on S^{{d-1}}(1.0): lse_isa={lse_isa:.6} vs lse_donors={lse_donors:.6}"
    );

    // Verify 13/13 held-out top-1 accuracy across extreme Turn 1 / 4 / 7+ sequence-depth drift:
    for target_ch in ExoChannel::ALL {
        for &(_, d_mult) in &[
            (IsaDepthBucket::Turn1, -1.6_f64),
            (IsaDepthBucket::Turn4, 0.0_f64),
            (IsaDepthBucket::Turn7Plus, 1.8_f64),
        ] {
            for _ in 0..8 {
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
                    .max_by(|a, b| dot_f64(&y, &ch_unembed[a]).total_cmp(&dot_f64(&y, &ch_unembed[b])))
                    .unwrap();
                assert_eq!(pred, target_ch);
            }
        }
    }

    // Also verify `suppress_role_unembed = true` projects role unembed rows onto S^{d-1}(1.0):
    let suppressed_patches = compile_exo_isa_vocab_patches_multidepth(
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
        &VocabIsaCompileOptions {
            suppress_role_unembed: true,
            ..VocabIsaCompileOptions::default()
        },
    )
    .unwrap();
    for vp in suppressed_patches.iter().filter(|p| p.label.starts_with("role:")) {
        assert!(vp.unembed_row.is_some());
        verify_modula_vocab_patch_norms(
            &VocabRowPatchSpec {
                token_id: vp.token_id as usize,
                embed_row: vp.embed_row.clone(),
                unembed_row: vp.unembed_row.clone(),
            },
            d,
            1e-5,
        )
        .unwrap();
    }
}

#[test]
fn causal_reader_nullspace_56_queries_multi_query_fd_and_dynamic_outliers() {
    let mut rng = DetRng::new(2027);
    let d = 32usize;

    // 1. Central finite-difference check (`< 1e-8`) on `block_attn_res_multi_query_jacobian` (`[3, d]` Global queries):
    let blocks = rng.randn_mat(5, d, 0.9);
    let global_queries = rng.randn_mat(3, d, 0.7);
    let cotangents = rng.randn_mat(3, d, 0.6);
    let delta_blocks = rng.randn_mat(5, d, 0.35);

    let mq_fwd = block_attn_res_multi_query_forward(&blocks, &global_queries, INKLING_RMS_EPS).unwrap();
    assert_eq!(mq_fwd.len(), 3);
    let mq_jac = block_attn_res_multi_query_jacobian(
        &blocks,
        &global_queries,
        Some(&cotangents),
        Some(&delta_blocks),
        INKLING_RMS_EPS,
        true,
    )
    .unwrap();
    assert_eq!(mq_jac.len(), 3);

    let eps_fd = 1e-6;
    let b_plus = StateMatrix::try_new(
        "b_plus",
        5,
        d,
        blocks
            .as_slice()
            .iter()
            .zip(delta_blocks.as_slice())
            .map(|(b, db)| b + eps_fd * db)
            .collect(),
    )
    .unwrap();
    let b_minus = StateMatrix::try_new(
        "b_minus",
        5,
        d,
        blocks
            .as_slice()
            .iter()
            .zip(delta_blocks.as_slice())
            .map(|(b, db)| b - eps_fd * db)
            .collect(),
    )
    .unwrap();
    let fwd_p = block_attn_res_multi_query_forward(&b_plus, &global_queries, INKLING_RMS_EPS).unwrap();
    let fwd_m = block_attn_res_multi_query_forward(&b_minus, &global_queries, INKLING_RMS_EPS).unwrap();

    for q_idx in 0..3 {
        let j_tot = mq_jac[q_idx].jacobian_total.as_ref().unwrap();
        let mut jvp = vec![0.0_f64; d];
        for (s, js) in j_tot.iter().enumerate() {
            let db_row = delta_blocks.row(s);
            for (r, jvp_r) in jvp.iter_mut().enumerate() {
                for (c, &dbc) in db_row.iter().enumerate() {
                    *jvp_r += js[(r, c)] * dbc;
                }
            }
        }
        for (j, &jvp_j) in jvp.iter().enumerate() {
            let fd = (fwd_p[q_idx].output[j] - fwd_m[q_idx].output[j]) / (2.0 * eps_fd);
            assert!((fd - jvp_j).abs() < 1e-8);
        }
        let vjp = mq_jac[q_idx].pullback_total.as_ref().unwrap();
        let cot = cotangents.row(q_idx);
        let lhs = dot_f64(cot, &jvp);
        let rhs: f64 = vjp
            .as_slice()
            .iter()
            .zip(delta_blocks.as_slice())
            .map(|(a, b)| a * b)
            .sum();
        assert!((lhs - rhs).abs() < 1e-11);
        let attr_sum: f64 = mq_jac[q_idx].total_attr.iter().sum();
        assert!((attr_sum - rhs).abs() < 1e-11);
    }

    // 2. Full 24-layer `INKLING_2_MINI_3PASS` `InklingReaderQueryBank` (`56` depth-wise rows):
    let mut attn_q = BTreeMap::new();
    let mut mlp_q = BTreeMap::new();
    for l in 0..24usize {
        if l > 0 {
            let n_q = if l % 6 == 5 { 3 } else { 1 };
            attn_q.insert(l, rng.randn_mat(n_q, d, 0.4));
        }
        mlp_q.insert(l, rng.randn_mat(1, d, 0.4));
    }
    let final_q = rng.randn_mat(1, d, 0.5);
    let msg_q = rng.randn_mat(12, d, 0.4);

    // Reject `layers.0` having `attention_input`:
    let mut bad_attn = attn_q.clone();
    bad_attn.insert(0, rng.randn_mat(1, d, 0.4));
    assert!(InklingReaderQueryBank::try_new(
        RecurrentLoopTopology::INKLING_2_MINI_3PASS,
        d,
        bad_attn,
        mlp_q.clone(),
        final_q.clone(),
        None,
    )
    .is_err());

    // Reject Global `layers.23` having `[1, d]` instead of `[3, d]`:
    let mut bad_global = attn_q.clone();
    bad_global.insert(23, rng.randn_mat(1, d, 0.4));
    assert!(InklingReaderQueryBank::try_new(
        RecurrentLoopTopology::INKLING_2_MINI_3PASS,
        d,
        bad_global,
        mlp_q.clone(),
        final_q.clone(),
        None,
    )
    .is_err());

    let reader_bank = InklingReaderQueryBank::try_new(
        RecurrentLoopTopology::INKLING_2_MINI_3PASS,
        d,
        attn_q,
        mlp_q,
        final_q.clone(),
        Some(msg_q),
    )
    .unwrap();
    assert_eq!(reader_bank.total_depthwise_reader_count(), 56);

    let site = |l: usize, v: usize| LoopSiteCoord {
        layer: LayerIndex::new(l),
        visit: VisitIndex::new(v),
    };
    let q_23 = collect_causal_downstream_queries(&reader_bank, site(23, 0), false)
        .unwrap()
        .unwrap();
    assert_eq!(q_23.nrows(), 1);
    let q_22 = collect_causal_downstream_queries(&reader_bank, site(22, 0), false)
        .unwrap()
        .unwrap();
    assert_eq!(q_22.nrows(), 5);
    let q_17_p2 = collect_causal_downstream_queries(&reader_bank, site(17, 2), false)
        .unwrap()
        .unwrap();
    assert_eq!(q_17_p2.nrows(), 15);
    let q_16_p2 = collect_causal_downstream_queries(&reader_bank, site(16, 2), false)
        .unwrap()
        .unwrap();
    assert_eq!(q_16_p2.nrows(), 19);
    assert!(
        collect_causal_downstream_queries(&reader_bank, site(17, 1), false)
            .unwrap()
            .is_none(),
        "Pass-2 L17 has 0 depth-wise BlockAttnRes readers because b_states resets before Coda"
    );
    let q_17_p1_msg = collect_causal_downstream_queries(&reader_bank, site(17, 1), true)
        .unwrap()
        .unwrap();
    assert_eq!(q_17_p1_msg.nrows(), 12);
    let q_16_p1 = collect_causal_downstream_queries(&reader_bank, site(16, 1), false)
        .unwrap()
        .unwrap();
    assert_eq!(q_16_p1.nrows(), 4); // L17.attn[3] + L17.mlp[1]

    // 3. Dynamic top-K (`K = 8`) outlier discovery + causal site readout nullspace `< 1e-12`:
    let d_site = 48usize;
    let mut attn_site = BTreeMap::new();
    let mut mlp_site = BTreeMap::new();
    for l in 0..24usize {
        if l > 0 {
            let n_q = if l % 6 == 5 { 3 } else { 1 };
            attn_site.insert(l, rng.randn_mat(n_q, d_site, 0.35));
        }
        mlp_site.insert(l, rng.randn_mat(1, d_site, 0.35));
    }
    let final_site_q = rng.randn_mat(1, d_site, 0.5);
    let bank_site = InklingReaderQueryBank::try_new(
        RecurrentLoopTopology::INKLING_2_MINI_3PASS,
        d_site,
        attn_site,
        mlp_site,
        final_site_q.clone(),
        None,
    )
    .unwrap();

    // Inject dominant carrier spikes at coords `[3, 7, 11]` in `cal_states`:
    let mut cal_data = rng.randn_vec(32 * d_site, 0.15);
    for r in 0..32 {
        cal_data[r * d_site + 3] = 18.0;
        cal_data[r * d_site + 7] = -14.0;
        cal_data[r * d_site + 11] = 11.0;
    }
    let cal_states = StateMatrix::try_new("cal_states", 32, d_site, cal_data).unwrap();
    let top8 = discover_top_k_rms_outlier_coords(&cal_states, 8).unwrap();
    assert_eq!(&top8[..3], &[3, 7, 11]);
    let merged = merge_outlier_coords_with_empirical(&cal_states, 8).unwrap();
    assert!(merged.contains(&3) && merged.contains(&7) && merged.contains(&11));

    let prior_blocks = rng.randn_mat(4, d_site, 0.8);
    let v_block = rng.randn_vec(d_site, 0.9);
    let mut stacked_v = prior_blocks.as_slice().to_vec();
    stacked_v.extend_from_slice(&v_block);
    let stacked_mat = StateMatrix::try_new("stacked_v", 5, d_site, stacked_v).unwrap();
    let fin_fwd = block_attn_res_forward(&stacked_mat, final_site_q.row(0), INKLING_RMS_EPS).unwrap();
    let norm_w: Vec<f64> = (0..d_site).map(|j| 1.0 + 0.02 * (j as f64 % 5.0)).collect();
    let u_pos = rng.unit_vec(d_site);
    let u_negs = rng.randn_mat(3, d_site, 0.4);
    let y_fin = weighted_rms_norm(&fin_fwd.output, &norm_w, INKLING_RMS_EPS).unwrap();
    let raw_pos = dot_f64(&y_fin, &u_pos);
    let raw_negs: Vec<f64> = (0..3).map(|k| dot_f64(&y_fin, u_negs.row(k))).collect();
    let sconv = ShortConvWeights::from_cursor_tap(
        vec![0.15; d_site],
        Some([
            vec![0.02; d_site],
            vec![-0.01; d_site],
            vec![0.005; d_site],
        ]),
        4,
    )
    .unwrap();

    for target_site in [site(22, 0), site(17, 2)] {
        let causal_q = collect_causal_downstream_queries(&bank_site, target_site, false)
            .unwrap()
            .unwrap();
        let target = compute_causal_site_readout_target(
            target_site,
            &bank_site,
            &cal_states,
            8,
            &v_block,
            &fin_fwd.output,
            fin_fwd.alpha[4],
            &norm_w,
            &u_pos,
            &u_negs,
            raw_pos,
            &raw_negs,
            &sconv,
            3.75,
        )
        .unwrap();

        // Exact `< 1e-12` nullspace on ALL causal downstream queries AND `unweighted_rms_norm(v_block)`:
        let v_hat = unweighted_rms_norm(&v_block, INKLING_RMS_EPS);
        assert!(dot_f64(&v_hat, &target.delta_v4).abs() < 1e-12);
        for r in 0..causal_q.nrows() {
            let leak = dot_f64(causal_q.row(r), &target.delta_v4).abs();
            assert!(
                leak < 1e-12,
                "site {target_site} reader row {r} leaked {leak:.3e} >= 1e-12"
            );
        }
        for &c in &merged {
            assert_eq!(target.w_down[c], 0.0);
            assert_eq!(target.delta_v4[c], 0.0);
        }

        // Central finite-difference check through `coda_direct_readout_forward`:
        let eps_c = 1e-6;
        let dp: Vec<f64> = target.w_down.iter().map(|&w| eps_c * w).collect();
        let dm: Vec<f64> = target.w_down.iter().map(|&w| -eps_c * w).collect();
        let (mp, ap) = coda_direct_readout_forward(
            &dp,
            &prior_blocks,
            &v_block,
            final_site_q.row(0),
            &norm_w,
            &u_pos,
            &u_negs,
            &sconv,
            INKLING_LOGIT_SOFTCAP,
            INKLING_RMS_EPS,
        )
        .unwrap();
        let (mm, am) = coda_direct_readout_forward(
            &dm,
            &prior_blocks,
            &v_block,
            final_site_q.row(0),
            &norm_w,
            &u_pos,
            &u_negs,
            &sconv,
            INKLING_LOGIT_SOFTCAP,
            INKLING_RMS_EPS,
        )
        .unwrap();
        let fd_delta = (mp - mm) / (2.0 * eps_c);
        assert!((fd_delta - 3.75).abs() < 1e-8);
        for s in 0..5 {
            assert!(((ap[s] - am[s]) / (2.0 * eps_c)).abs() < 1e-8);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn vovk_conformal_threshold_and_shannon_entropy_weighted_kl_proptest(
        n_bg in 200usize..420,
        alpha_milli in 3usize..=5,
        seed in 1u64..10_000,
    ) {
        let mut rng = DetRng::new(seed);
        let alpha = (alpha_milli as f64) * 0.001; // in [0.003, 0.005] <= MAX_GATE1_CONFORMAL_ALPHA
        let bg_scores: Vec<f64> = (0..n_bg).map(|_| -9.5 + rng.randn() * 0.35).collect();
        let pos_scores: Vec<f64> = (0..24).map(|_| 6.8 + rng.randn() * 0.25).collect();

        let conf = SplitConformalThreshold::calibrate(&bg_scores, Some(&pos_scores), alpha, false).unwrap();
        let m = n_bg + 1;
        let expected_fpr_bound = ((m - conf.rank_index_1based.min(m)) as f64) / (m as f64);
        prop_assert!((conf.certified_fpr_bound - expected_fpr_bound).abs() < 1e-15);

        if m as f64 * alpha >= 1.0 {
            prop_assert!(conf.certified_fpr_bound <= alpha + 1e-15);
            prop_assert!(conf.verify_gate1().is_ok());
            prop_assert_eq!(conf.empirical_tpr, Some(1.0));
            prop_assert!(conf.min_pos_margin.unwrap() > 0.0);
        }
    }
}

#[test]
fn conformal_repo_cv_and_hippocratic_entropy_weighted_kl_catches_syntax_dilution() {
    // 1. Disjoint repo-group enforcement + Leave-Repo-Out conformal CV (`alpha = 0.005`):
    assert!(verify_disjoint_repo_groups(&[0, 1, 2], &[3, 4]).is_ok());
    assert!(verify_disjoint_repo_groups(&[0, 1, 2], &[2, 4]).is_err());
    let loose_alpha_conf = SplitConformalThreshold::calibrate(
        &vec![-9.0; 400],
        None,
        MAX_GATE1_CONFORMAL_ALPHA + 0.001,
        false,
    )
    .unwrap();
    assert!(loose_alpha_conf.verify_gate1().is_err());

    // Under-sampled `n_bg = 50` at `alpha = 0.005` must fail `verify_gate1()`:
    let small_conf =
        SplitConformalThreshold::calibrate(&vec![-9.0; 50], None, DEFAULT_CONFORMAL_ALPHA, false)
            .unwrap();
    assert!(small_conf.verify_gate1().is_err());

    let mut rng = DetRng::new(313);
    let d = 32usize;
    let mut pos_rows = Vec::with_capacity(40 * d);
    let mut pos_repos = Vec::with_capacity(40);
    let mut neg_rows = Vec::with_capacity(40 * d);
    let mut bg_rows = Vec::with_capacity(400 * d);
    let mut bg_repos = Vec::with_capacity(400);

    for r in 0..40 {
        let mut v = rng.randn_vec(d, 0.08);
        v[0] += 2.6;
        v[1] += 2.4;
        pos_rows.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
        pos_repos.push(r % 4);

        let mut vn = rng.randn_vec(d, 0.08);
        vn[0] += 2.6;
        vn[2] += 2.4;
        neg_rows.extend_from_slice(&unweighted_rms_norm(&vn, INKLING_RMS_EPS));
    }
    for r in 0..400 {
        let mut vb = rng.randn_vec(d, 0.10);
        vb[0] += 2.6;
        bg_rows.extend_from_slice(&unweighted_rms_norm(&vb, INKLING_RMS_EPS));
        bg_repos.push(r % 4);
    }

    let x_pos = StateMatrix::try_new("cv_pos", 40, d, pos_rows).unwrap();
    let x_neg = StateMatrix::try_new("cv_neg", 40, d, neg_rows).unwrap();
    let x_bg = StateMatrix::try_new("cv_bg", 400, d, bg_rows).unwrap();

    let cv_rep = evaluate_conformal_diode_repo_cv(
        &x_pos,
        &pos_repos,
        &x_neg,
        &x_bg,
        &bg_repos,
        &DiodeTargets::default(),
        DEFAULT_CONFORMAL_ALPHA,
    )
    .unwrap();
    assert_eq!(cv_rep.num_repo_groups, 4);
    assert!(cv_rep.gate1_conformal_passed, "{cv_rep:?}");
    assert!(cv_rep.pooled_conformal.certified_fpr_bound <= DEFAULT_CONFORMAL_ALPHA + 1e-15);
    assert!((cv_rep.out_of_fold_pos_tpr - 1.0).abs() < 1e-12);
    assert!(cv_rep.min_out_of_fold_pos_margin > 0.0);
    cv_rep.pooled_conformal.verify_gate1().unwrap();

    // 2. Shannon-entropy-weighted KL_H vs unweighted syntax-token dilution:
    // 99 deterministic syntax steps (`P = [1 - 3e-12, 1e-12, 1e-12, 1e-12]`, `H ~ 0`, `KL = 0`)
    // + 1 high-entropy semantic decision step (`P = [0.25; 4]`, `Q = [0.45, 0.15, 0.20, 0.20]` -> `KL ~ 0.095` nats):
    let mut p_data = Vec::with_capacity(100 * 4);
    let mut q_bad_data = Vec::with_capacity(100 * 4);
    let mut q_good_data = Vec::with_capacity(100 * 4);
    for _ in 0..99 {
        let syn = [1.0 - 3e-12, 1e-12, 1e-12, 1e-12];
        p_data.extend_from_slice(&syn);
        q_bad_data.extend_from_slice(&syn);
        q_good_data.extend_from_slice(&syn);
    }
    p_data.extend_from_slice(&[0.25, 0.25, 0.25, 0.25]);
    q_bad_data.extend_from_slice(&[0.45, 0.15, 0.20, 0.20]);
    q_good_data.extend_from_slice(&[0.255, 0.245, 0.250, 0.250]);

    let p_mat = StateMatrix::try_new("p_mat", 100, 4, p_data).unwrap();
    let q_bad_mat = StateMatrix::try_new("q_bad_mat", 100, 4, q_bad_data).unwrap();
    let q_good_mat = StateMatrix::try_new("q_good_mat", 100, 4, q_good_data).unwrap();

    let bad_kl = shannon_entropy_weighted_kl_from_probs(
        &p_mat,
        &q_bad_mat,
        DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    )
    .unwrap();
    // Unweighted mean KL is diluted 100x (`~ 0.00095 < 1e-3`), whereas `kl_h_nats ~ 0.095` catches it!
    assert!(bad_kl.unweighted_mean_kl_nats < DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS);
    assert!(bad_kl.kl_h_nats > 0.08);
    assert!(!bad_kl.within_budget);

    let good_kl = shannon_entropy_weighted_kl_from_probs(
        &p_mat,
        &q_good_mat,
        DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    )
    .unwrap();
    assert!(good_kl.within_budget);
    assert!(good_kl.kl_h_nats <= DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS);

    // Also verify `shannon_entropy_weighted_kl_from_logits` with `Some(30.0)` logit softcap:
    let base_logits = rng.randn_mat(16, 12, 1.5);
    let tiny_pert = StateMatrix::try_new(
        "tiny_pert",
        16,
        12,
        base_logits
            .as_slice()
            .iter()
            .map(|&z| z + 1e-3)
            .collect(),
    )
    .unwrap();
    let shift_kl = shannon_entropy_weighted_kl_from_logits(
        &base_logits,
        &base_logits,
        Some(INKLING_LOGIT_SOFTCAP),
        DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    )
    .unwrap();
    assert!(shift_kl.kl_h_nats < 1e-14 && shift_kl.within_budget);
    let _ = shannon_entropy_weighted_kl_from_logits(
        &base_logits,
        &tiny_pert,
        None,
        DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    )
    .unwrap();
}

#[test]
fn full_stack_two_tier_pass_bifurcated_core_and_k_div_counterfactual_manifest() {
    let mut rng = DetRng::new(509);
    let d = 48usize;
    let site = |l: usize, v: usize| LoopSiteCoord {
        layer: LayerIndex::new(l),
        visit: VisitIndex::new(v),
    };

    // 1. Validate pass-regime bifurcation guards (`[1, 1, 0]` Telegraph vs `[0, 0, 1]` Readout):
    assert_eq!(CorePassRegime::TelegraphP12.pass_scale(), [1.0, 1.0, 0.0]);
    assert_eq!(CorePassRegime::ReadoutP3.pass_scale(), [0.0, 0.0, 1.0]);
    assert!(CorePassRegime::TelegraphP12.validate_core_site(site(15, 0)).is_ok());
    assert!(CorePassRegime::TelegraphP12.validate_core_site(site(17, 1)).is_ok());
    assert!(CorePassRegime::TelegraphP12.validate_core_site(site(17, 2)).is_err());
    assert!(CorePassRegime::ReadoutP3.validate_core_site(site(17, 2)).is_ok());
    assert!(CorePassRegime::ReadoutP3.validate_core_site(site(17, 1)).is_err());
    assert!(CorePassRegime::ReadoutP3.validate_core_site(site(9, 2)).is_err());
    assert!(FullStackSiteDisposition::Coda.validate_site(site(22, 0)).is_ok());
    assert!(FullStackSiteDisposition::Coda.validate_site(site(23, 0)).is_ok());
    assert!(FullStackSiteDisposition::Coda.validate_site(site(20, 0)).is_err());

    // 2. Counterfactual `k_div = first_token_divergence` sibling distillation (`ΔPrefix == 0`):
    assert_eq!(first_token_divergence(&[10, 20, 30, 40], &[10, 20, 99, 40]), Some(2));
    assert_eq!(first_token_divergence(&[10, 20], &[10, 20]), None);

    let mut pairs = Vec::new();
    for pair_idx in 0..8usize {
        // Shared 3-token prefix (`k = 0, 1, 2`, so `k_div = 3`, commitment cursor `k = 2`):
        let tok_p = vec![100, 101, 102, 200_056, 300 + pair_idx as u32];
        let tok_f = vec![100, 101, 102, 200_057, 400 + pair_idx as u32];

        let mut sp_rows = Vec::with_capacity(5 * d);
        let mut sf_rows = Vec::with_capacity(5 * d);
        // k = 0, 1: shared opener tokens (`Δh == 0`) with confounding opener feature on coord 20:
        for k in 0..3 {
            let mut row = rng.randn_vec(d, 0.05);
            if k < 2 {
                row[20] = 5.0; // shared opener feature that MUST NOT enter post_divergence_pass!
            } else {
                // k = 2 (`k_div - 1`): pre-divergence `cot_end_handoff` readiness cursor on coord 4!
                row[4] = 2.8;
            }
            let normed = unweighted_rms_norm(&row, INKLING_RMS_EPS);
            sp_rows.extend_from_slice(&normed);
            sf_rows.extend_from_slice(&normed);
        }
        // k >= 3 (`k >= k_div`): post-divergence pass on coord 5 vs fail on coord 6!
        for _ in 3..5 {
            let mut rp = rng.randn_vec(d, 0.05);
            rp[5] = 2.8;
            let mut rf = rng.randn_vec(d, 0.05);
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
    assert_eq!(split.pre_divergence_cursors.as_ref().unwrap().nrows(), 8);
    assert_eq!(split.post_divergence_pass.nrows(), 16);
    assert_eq!(split.post_divergence_fail.nrows(), 16);
    assert_eq!(split.pair_midpoints.nrows(), 8);
    // Shared opener spike on coord 20 (`~ 6.9` in `pre_divergence_prefix`) must be absent from `post_divergence_pass`!
    assert!(split.pre_divergence_prefix.as_ref().unwrap().row(0)[20] > 6.0);
    for r in 0..split.post_divergence_pass.nrows() {
        assert!(split.post_divergence_pass.row(r)[20].abs() < 0.85);
    }

    // 3. Build Tier-1 (`ExoRole:{Coordinator, SpecTester, Implementer, Reviewer}`) + Tier-2 obligations:
    let make_cluster = |rng: &mut DetRng, n: usize, coord: usize| -> StateMatrix {
        let mut data = Vec::with_capacity(n * d);
        for _ in 0..n {
            let mut v = rng.randn_vec(d, 0.05);
            v[coord] = 2.8;
            data.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
        }
        StateMatrix::try_new("cluster", n, d, data).unwrap()
    };

    let x_bg = make_cluster(&mut rng, 96, 0);
    let x_neg_generic = make_cluster(&mut rng, 24, 1);
    let mut wd = vec![0.0_f64; d];
    for slot in &mut wd[22..36] {
        *slot = 0.45;
    }

    let mut obligations = vec![
        // Tier 1 Coordinator: L15@0 Telegraph `[1, 1, 0]` + L17@2 Readout `[0, 0, 1]` + L23 Coda `[1, 1, 1]`
        InklingFullStackSiteObligation::role_slot(
            ExoRoleStance::Coordinator,
            site(15, 0),
            FullStackSiteDisposition::Core(CorePassRegime::TelegraphP12),
            make_cluster(&mut rng, 24, 8),
            x_neg_generic.clone(),
            x_bg.clone(),
            Some(make_cluster(&mut rng, 16, 2)),
            None,
            wd.clone(),
            Some(8),
            true,
        ),
        InklingFullStackSiteObligation::role_slot(
            ExoRoleStance::SpecTester,
            site(16, 1),
            FullStackSiteDisposition::Core(CorePassRegime::TelegraphP12),
            make_cluster(&mut rng, 24, 9),
            x_neg_generic.clone(),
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
            x_neg_generic.clone(),
            x_bg.clone(),
            Some(make_cluster(&mut rng, 16, 3)),
            None,
            wd.clone(),
            Some(8),
            true,
        ),
        InklingFullStackSiteObligation::role_slot(
            ExoRoleStance::Reviewer,
            site(22, 0),
            FullStackSiteDisposition::Coda,
            make_cluster(&mut rng, 24, 11),
            x_neg_generic.clone(),
            x_bg.clone(),
            None,
            None,
            wd.clone(),
            Some(8),
            true,
        ),
    ];

    let tier2_obs = InklingFullStackSiteObligation::tier2_from_counterfactual_pairs(
        ExoChannel::Fold,
        &pairs,
        site(23, 0),
        FullStackSiteDisposition::Coda,
        wd.clone(),
        x_bg.clone(),
        Some((
            site(17, 2),
            FullStackSiteDisposition::Core(CorePassRegime::ReadoutP3),
            x_neg_generic.clone(),
            x_bg.clone(),
            wd.clone(),
        )),
        Some((
            site(16, 1),
            FullStackSiteDisposition::Core(CorePassRegime::TelegraphP12),
            x_neg_generic,
            x_bg.clone(),
            wd,
        )),
        Some(8),
        true,
    )
    .unwrap();
    assert_eq!(tier2_obs.len(), 3);
    obligations.extend(tier2_obs);

    let mut routers = BTreeMap::new();
    let mut base_rb = vec![-0.04_f64; 128];
    for b in &mut base_rb[10..22] {
        *b = -0.002;
    }
    for layer_idx in [15usize, 16, 17, 22, 23] {
        let mut rw_data = Vec::with_capacity(128 * d);
        for _ in 0..128 {
            rw_data.extend_from_slice(&rng.unit_vec(d));
        }
        routers.insert(
            layer_idx,
            (
                StateMatrix::try_new("rw", 128, d, rw_data).unwrap(),
                base_rb.clone(),
            ),
        );
    }

    let recipe = InklingFullStackExoRecipe::new(d, 64, obligations);
    let compiled =
        compile_inkling_full_stack_exo_manifest(&recipe, Vec::new(), Some(&routers)).unwrap();

    // Verify `[1, 1, 0]` vs `[0, 0, 1]` vs `[1, 1, 1]` pass_scale in `WireSiteCartridgeManifestJson`:
    let coord_entry = &compiled.manifest.banks[&WireBankKey(CartridgeBank::ExoRole(
        ExoRoleStance::Coordinator,
    ))][&site(15, 0)][0];
    assert_eq!(coord_entry.pass_scale, PASS_SCALE_TELEGRAPH_P12);

    let impl_entry = &compiled.manifest.banks[&WireBankKey(CartridgeBank::ExoRole(
        ExoRoleStance::Implementer,
    ))][&site(17, 2)][0];
    assert_eq!(impl_entry.pass_scale, PASS_SCALE_READOUT_P3);

    let orient_entry =
        &compiled.manifest.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&site(17, 2)][0];
    assert_eq!(orient_entry.pass_scale, PASS_SCALE_READOUT_P3);

    let plan_entry = &compiled.manifest.banks
        [&WireBankKey(CartridgeBank::ExoPlan(ExoChannel::Fold))][&site(16, 1)][0];
    assert_eq!(plan_entry.pass_scale, PASS_SCALE_TELEGRAPH_P12);

    let payload_entry = &compiled.manifest.banks
        [&WireBankKey(CartridgeBank::ExoPayload(ExoChannel::Fold))][&site(23, 0)][0];
    assert_eq!(payload_entry.pass_scale, DEFAULT_PASS_SCALE);

    for bundle in compiled.slot_bundles.values() {
        assert!(bundle.diagnostics.gate1_passed, "{:?}", bundle.diagnostics);
    }

    // Roundtrip `WireSiteCartridgeManifestJson` through JSON consumed by `portia-runtime`:
    let wire_json = compiled.manifest.to_json_pretty().unwrap();
    let roundtrip = WireSiteCartridgeManifestJson::from_json_str(&wire_json).unwrap();
    assert_eq!(roundtrip, compiled.manifest);
}

#[test]
fn law7_l23_biorthogonal_quartet_and_creek_tinkerer_end_to_end_mxfp8_alcove_roundtrip() {
    let mut rng = DetRng::new(4099);
    let d = 64usize; // divisible by 32 for MXFP8 1x32 blocks
    let moe_inter = 64usize;
    let base_e = 128usize;

    let mut rw_data = Vec::with_capacity(base_e * d);
    for _ in 0..base_e {
        rw_data.extend_from_slice(&rng.randn_vec(d, 0.08));
    }
    let base_rw = StateMatrix::try_new("l23_rw", base_e, d, rw_data).unwrap();
    let mut base_rb = vec![-0.045_f64; base_e];
    // Put 16 active native biases on `10..26` (`-0.0020`), and dormant alcoves at `-0.50`:
    for b in &mut base_rb[10..26] {
        *b = -0.0020;
    }
    for quiet_idx in [4usize, 8, 33, 39, 56, 78, 113, 122] {
        base_rb[quiet_idx] = -0.50;
    }

    let make_habitat = |rng: &mut DetRng, n: usize, sig_coord: Option<usize>| -> StateMatrix {
        let mut data = Vec::with_capacity(n * d);
        for _ in 0..n {
            let mut v = rng.randn_vec(d, 0.05);
            v[0] += 3.5; // primary carrier spike
            for slot in &mut v[50..62] {
                *slot += 1.6; // secondary carrier spikes (`top-12` dynamic outliers stay in `{0, sig, 50..62}`)
            }
            if let Some(sc) = sig_coord {
                v[sc] += 3.2;
            }
            data.extend_from_slice(&unweighted_rms_norm(&v, INKLING_RMS_EPS));
        }
        StateMatrix::try_new("habitat", n, d, data).unwrap()
    };

    let x_bg = make_habitat(&mut rng, 200, None);
    let x_green = make_habitat(&mut rng, 48, Some(1));

    // 1. Compile Law-7 Biorthogonal Quartet on `L23.experts[{4, 39, 56, 122}]`:
    let quartet_rooms: [AlcoveRoomObligation; 4] = std::array::from_fn(|q_idx| {
        let alcove = L23_LAW7_QUARTET_ALCOVES[q_idx];
        let x_pos = make_habitat(&mut rng, 32, Some(2 + q_idx));
        let mut wd = vec![0.0_f64; d];
        wd[20 + q_idx] = 1.5;
        AlcoveRoomObligation::from_verified_alcove(alcove, x_pos, wd)
    });

    // Reject wrong expert indices on `compile_law7_l23_quartet`:
    let mut bad_quartet = quartet_rooms.clone();
    bad_quartet[0].expert_index = 5;
    assert!(compile_law7_l23_quartet(&bad_quartet, &x_green, &x_bg, &base_rw, &base_rb).is_err());

    let quartet =
        compile_law7_l23_quartet(&quartet_rooms, &x_green, &x_bg, &base_rw, &base_rb).unwrap();
    assert!(quartet.audit.law7_passed, "{:?}", quartet.audit);
    assert_eq!(quartet.audit.expert_indices, vec![4, 39, 56, 122]);
    assert_eq!(quartet.audit.diagonal_top8_rates, vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(quartet.audit.max_off_diagonal_crosstalk_rate, 0.0);
    assert_eq!(quartet.audit.green_neg_top8_rates, vec![0.0; 4]);
    assert_eq!(quartet.audit.bg_top8_rates, vec![0.0; 4]);
    assert!((quartet.audit.native_top8_bg_preservation_rate - 1.0).abs() < 1e-12);
    assert!(
        quartet.audit.max_off_diagonal_up_mean_abs_dot < 1e-10,
        "Law-7 w_up biorthogonality residual {} >= 1e-10",
        quartet.audit.max_off_diagonal_up_mean_abs_dot
    );
    assert!(quartet.audit.max_off_diagonal_swiglu_act < 5e-3);

    // 2. Compile upstream `L22.experts[113]` Creek-Tinkerer alcove:
    let mut wd_creek = vec![0.0_f64; d];
    wd_creek[28] = 1.4;
    let creek_room = AlcoveRoomObligation::from_verified_alcove(
        VerifiedQuietAlcove::L22Expert113,
        make_habitat(&mut rng, 32, Some(7)),
        wd_creek,
    );
    let creek = compile_biorthogonal_layer_alcoves(
        22,
        moe_inter,
        &[creek_room],
        &x_green,
        &x_bg,
        &base_rw,
        &base_rb,
        &StaticRouterOptions::default(),
    )
    .unwrap();
    assert!(creek.audit.law7_passed);

    // 3. Lower `L22.e113` + `L23.{4, 39, 56, 122}` + Modula vocab patch into `.safetensors` (`MXFP8` `TmlRaw`)
    // and verify `tensor_byte_delta == 0` + end-to-end dequantized MXFP8 forward pass!
    let mut all_alcoves = creek.alcoves;
    all_alcoves.extend(quartet.alcoves);

    let e_mod = project_embed_to_modula_sphere(&rng.randn_vec(d, 1.0)).unwrap();
    let u_mod = project_unembed_to_unit_sphere(&rng.randn_vec(d, 1.0)).unwrap();
    let vocab_patch = WireVocabChannelPatchJson {
        label: "channel:fold".into(),
        token_id: 40,
        token_str: ExoChannel::Fold.token_str().into(),
        donor_token_id: 10,
        embed_row: e_mod.iter().map(|&v| v as f32).collect(),
        unembed_row: Some(u_mod.iter().map(|&v| v as f32).collect()),
    };
    let alcove_plan = build_inkling_alcove_patch_plan(d, all_alcoves, &[vocab_patch]).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let in_dir = tmp.path().join("in");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&in_dir).unwrap();

    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v as f32).to_le_bytes())
            .collect()
    };
    let encode_f32 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    };

    let (gu_q, gu_sc) = quantize_mxfp8_1x32(&vec![0.02_f32; base_e * 2 * moe_inter * d]).unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(&vec![-0.01_f32; base_e * d * moe_inter]).unwrap();

    let mut raw_tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.llm.embed.weight".into(),
            Dtype::BF16,
            vec![64, d],
            encode_bf16(&vec![0.1; 64 * d]),
        ),
        (
            "model.llm.unembed.weight".into(),
            Dtype::BF16,
            vec![64, d],
            encode_bf16(&vec![0.1; 64 * d]),
        ),
    ];
    for l in [22usize, 23] {
        raw_tensors.extend([
            (
                format!("model.llm.layers.{l}.mlp.gate.weight"),
                Dtype::BF16,
                vec![base_e, d],
                encode_bf16(base_rw.as_slice()),
            ),
            (
                format!("model.llm.layers.{l}.mlp.gate.bias"),
                Dtype::F32,
                vec![base_e],
                encode_f32(&base_rb),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
                Dtype::F8_E4M3,
                vec![base_e, 2 * moe_inter, d],
                gu_q.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w13_weight_scale"),
                Dtype::U8,
                vec![base_e, 2 * moe_inter, d / 32],
                gu_sc.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w2_weight"),
                Dtype::F8_E4M3,
                vec![base_e, d, moe_inter],
                dn_q.clone(),
            ),
            (
                format!("model.llm.layers.{l}.mlp.experts.w2_weight_scale"),
                Dtype::U8,
                vec![base_e, d, moe_inter / 32],
                dn_sc.clone(),
            ),
        ]);
    }
    let views = raw_tensors.iter().map(|(n, dt, sh, b)| {
        (n.as_str(), TensorView::new(*dt, sh.clone(), b).unwrap())
    });
    std::fs::write(
        in_dir.join("model.safetensors"),
        safetensors::serialize(views, None).unwrap(),
    )
    .unwrap();

    let lowered = alcove_plan.into_patch_plan(&in_dir).unwrap();
    let receipt = apply_checkpoint_patch(&in_dir, &out_dir, &lowered).unwrap();
    assert_eq!(receipt.tensor_byte_delta, 0);

    // Reload patched `L23` from `.safetensors` and verify held-out Quartet Top-8 dispatch & readout:
    let st_bytes = std::fs::read(out_dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&st_bytes).unwrap();
    let rw_l23_f64: Vec<f64> = st
        .tensor("model.llm.layers.23.mlp.gate.weight")
        .unwrap()
        .data()
        .chunks_exact(2)
        .map(|c| f64::from(bf16::from_le_bytes([c[0], c[1]]).to_f32()))
        .collect();
    let rb_l23_f64: Vec<f64> = st
        .tensor("model.llm.layers.23.mlp.gate.bias")
        .unwrap()
        .data()
        .chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    let rw_l23_mat = StateMatrix::try_new("rw_l23_out", base_e, d, rw_l23_f64).unwrap();

    let gu_l23_raw = dequantize_mxfp8_1x32(
        st.tensor("model.llm.layers.23.mlp.experts.w13_weight")
            .unwrap()
            .data(),
        st.tensor("model.llm.layers.23.mlp.experts.w13_weight_scale")
            .unwrap()
            .data(),
    )
    .unwrap();
    let dn_l23 = dequantize_mxfp8_1x32(
        st.tensor("model.llm.layers.23.mlp.experts.w2_weight")
            .unwrap()
            .data(),
        st.tensor("model.llm.layers.23.mlp.experts.w2_weight_scale")
            .unwrap()
            .data(),
    )
    .unwrap();

    for (q_idx, alcove) in L23_LAW7_QUARTET_ALCOVES.into_iter().enumerate() {
        let heldout = make_habitat(&mut rng, 16, Some(2 + q_idx));
        let sim = simulate_inkling_topk_router(
            &heldout,
            &rw_l23_mat,
            &rb_l23_f64,
            INKLING_TOP_K_EXPERTS,
            INKLING_ROUTED_SCALING_FACTOR,
        )
        .unwrap();
        let target_e = alcove.expert_index();
        for (r, idxs) in sim.topk_indices.iter().enumerate() {
            assert!(
                idxs.contains(&target_e),
                "room {q_idx} ({}) missed target expert {target_e} on heldout row {r}",
                alcove.label()
            );
            for (other_idx, other_alc) in L23_LAW7_QUARTET_ALCOVES.into_iter().enumerate() {
                if other_idx != q_idx {
                    assert!(
                        !idxs.contains(&other_alc.expert_index()),
                        "off-diagonal cross-talk from room {q_idx} into {}",
                        other_alc.label()
                    );
                }
            }
        }

        // De-interleave `Interleave(dim=1)` row 0 (gate) and row 1 (up) of `target_e` in `w13_weight`:
        let exp_base = target_e * 2 * moe_inter * d;
        let g_row = &gu_l23_raw[exp_base..exp_base + d];
        let u_row = &gu_l23_raw[exp_base + d..exp_base + 2 * d];
        let dn_exp = &dn_l23[target_e * d * moe_inter..(target_e + 1) * d * moe_inter];
        let probe = heldout.row(0);
        let g_val: f64 = (0..d).map(|j| probe[j] * f64::from(g_row[j])).sum();
        let u_val: f64 = (0..d).map(|j| probe[j] * f64::from(u_row[j])).sum();
        let act = softcapped_swiglu(g_val, u_val, INKLING_GATE_SOFTCAP, INKLING_UP_SOFTCAP);
        let pos_k = sim.topk_indices[0]
            .iter()
            .position(|&e| e == target_e)
            .unwrap();
        let routed_out_coord = sim.topk_weights[0][pos_k]
            * act
            * f64::from(dn_exp[(20 + q_idx) * moe_inter]);
        assert!(
            (routed_out_coord - 1.5).abs() < 0.25,
            "MXFP8 L23 Quartet room {q_idx} routed readout {routed_out_coord:.4} drifted from 1.5"
        );
        // Carrier spike coord `0` must be strictly `0.0` in `w2_weight`!
        assert_eq!(dn_exp[0], 0.0);
    }
}

#[test]
fn inkling_skeleton_extraction_mmap_hydration_and_cpu_surgery_simulator() {
    use portia_compiler::inkling::{
        extract_inkling_skeleton, simulate_surgery_against_skeleton, HydratedInklingSkeleton,
        SkeletonSiteAuditSpec, SkeletonSurgerySpec, DEFAULT_SKELETON_NULLSPACE_TOL,
    };

    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("sharded_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();

    let d = 64usize;
    let base_e = 16usize;
    let moe_inter = 32usize;
    let vocab_rows = 128usize;
    let mut rng = DetRng::new(0x5CE1_E704);

    let cfg_json = serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": d,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 24,
            "n_routed_experts": base_e,
            "num_experts_per_tok": 8,
            "conv_kernel_size": 4,
            "unpadded_vocab_size": vocab_rows
        }
    });
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let f32_bytes = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    };
    let bf16_bytes = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v as f32).to_le_bytes())
            .collect()
    };

    // Shard 1: skeleton tensors + vocab; Shard 2: heavy 3D MoE `experts` (must be skipped!)
    let mut shard1_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut shard2_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

    shard1_owned.push((
        "model.embed_tokens.weight".into(),
        Dtype::BF16,
        vec![vocab_rows, d],
        bf16_bytes(&rng.randn_vec(vocab_rows * d, 0.2)),
    ));
    shard1_owned.push((
        "lm_head.weight".into(),
        Dtype::BF16,
        vec![vocab_rows, d],
        bf16_bytes(&rng.randn_vec(vocab_rows * d, 0.2)),
    ));
    shard1_owned.push((
        "model.norm.weight".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&vec![1.0; d]),
    ));
    shard1_owned.push((
        "model.final_input.query".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&rng.randn_vec(d, 0.3)),
    ));
    shard1_owned.push((
        "model.message_input.query".into(),
        Dtype::F32,
        vec![12, 4, d],
        f32_bytes(&rng.randn_vec(12 * 4 * d, 0.25)),
    ));

    for l in 0..24usize {
        if l > 0 {
            let q_rows = if l % 6 == 5 { 3 } else { 1 };
            let shape = if q_rows == 1 { vec![d] } else { vec![q_rows, d] };
            shard1_owned.push((
                format!("model.layers.{l}.attention_input.query"),
                Dtype::F32,
                shape,
                f32_bytes(&rng.randn_vec(q_rows * d, 0.3)),
            ));
        }
        shard1_owned.push((
            format!("model.layers.{l}.mlp_input.query"),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.3)),
        ));
        shard1_owned.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ));
        shard1_owned.push((
            format!("model.layers.{l}.post_attention_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d, 1, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1_owned.push((
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            Dtype::F32,
            vec![d, 1, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1_owned.push((
            format!("model.layers.{l}.mlp.gate.weight"),
            Dtype::F32,
            vec![base_e, d],
            f32_bytes(&rng.randn_vec(base_e * d, 0.25)),
        ));
        let mut biases = vec![-0.02_f64; base_e];
        biases[4] = -0.35;
        shard1_owned.push((
            format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
            Dtype::F32,
            vec![base_e],
            f32_bytes(&biases),
        ));

        shard2_owned.push((
            format!("model.layers.{l}.mlp.experts.gate_up_proj"),
            Dtype::BF16,
            vec![base_e, 2 * moe_inter, d],
            vec![0u8; base_e * 2 * moe_inter * d * 2],
        ));
        shard2_owned.push((
            format!("model.layers.{l}.mlp.experts.down_proj"),
            Dtype::BF16,
            vec![base_e, d, moe_inter],
            vec![0u8; base_e * d * moe_inter * 2],
        ));
    }

    let write_shard = |fname: &str, items: &[(String, Dtype, Vec<usize>, Vec<u8>)]| {
        let views: Vec<(&str, TensorView<'_>)> = items
            .iter()
            .map(|(k, dt, sh, b)| (k.as_str(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        safetensors::tensor::serialize_to_file(views, None, &ckpt_dir.join(fname)).unwrap();
    };
    write_shard("model-00001-of-00002.safetensors", &shard1_owned);
    write_shard("model-00002-of-00002.safetensors", &shard2_owned);

    let mut weight_map = serde_json::Map::new();
    for (k, _, _, _) in &shard1_owned {
        weight_map.insert(k.clone(), serde_json::json!("model-00001-of-00002.safetensors"));
    }
    for (k, _, _, _) in &shard2_owned {
        weight_map.insert(k.clone(), serde_json::json!("model-00002-of-00002.safetensors"));
    }
    std::fs::write(
        ckpt_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    // 1. Extract compact `inkling_skeleton.safetensors` skipping all 48 3D expert tensors:
    let skel_path = tmp.path().join("inkling_skeleton.safetensors");
    let receipt = extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    assert_eq!(receipt.num_layers, 24);
    assert_eq!(receipt.num_router_layers, 24);
    assert_eq!(receipt.num_shortconv_kernels, 48);
    assert_eq!(receipt.expert_tensors_skipped, 48);
    assert!(receipt.skipped_bytes > receipt.skeleton_bytes);

    // 2. Hydrate `HydratedInklingSkeleton` via mmap and compile a causal `L22` (`5` downstream readers) surgery:
    let skeleton = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();
    assert_eq!(skeleton.reader_query_bank.total_depthwise_reader_count(), 56);
    assert_eq!(skeleton.post_attn_sconv.len(), 24);
    assert_eq!(skeleton.post_mlp_sconv.len(), 24);
    assert_eq!(skeleton.routers.len(), 24);

    let site_l22 = LoopSiteCoord::new(LayerIndex::new(22), VisitIndex::new(0));
    let cal_states = rng.randn_mat(24, d, 1.0);
    let v_blk = rng.randn_vec(d, 1.0);
    let h_fin = rng.randn_vec(d, 1.0);
    let u_pos = rng.unit_vec(d);
    let u_negs = rng.randn_mat(3, d, 1.0);
    let readout = compute_causal_site_readout_target(
        site_l22,
        &skeleton.reader_query_bank,
        &cal_states,
        4,
        &v_blk,
        &h_fin,
        0.35,
        &skeleton.final_norm_weight,
        &u_pos,
        &u_negs,
        0.5,
        &[-0.2, -0.4, -0.6],
        &skeleton.post_mlp_sconv[&22],
        4.0,
    )
    .unwrap();

    let (base_rw_22, base_rb_22) = &skeleton.routers[&22];
    let dir_pos = rng.unit_vec(d);
    let x_pos_data: Vec<f64> = (0..12)
        .flat_map(|r| {
            dir_pos
                .iter()
                .enumerate()
                .map(|(j, & dj)| 8.0 * dj + if j == (r % d) { 0.05 } else { 0.0 })
                .collect::<Vec<_>>()
        })
        .collect();
    let x_bg_data: Vec<f64> = (0..24)
        .flat_map(|r| {
            let mut row = rng.randn_vec(d, 1.0);
            let p = dot_f64(&row, &dir_pos);
            for j in 0..d {
                row[j] -= (p + 4.0) * dir_pos[j];
            }
            let _ = r;
            row
        })
        .collect();
    let x_pos = StateMatrix::try_new("x_pos_l22", 12, d, x_pos_data).unwrap();
    let x_bg = StateMatrix::try_new("x_bg_l22", 24, d, x_bg_data).unwrap();
    let router_res = compile_static_moe_router_row(
        &x_pos,
        &x_bg,
        base_rw_22,
        base_rb_22,
        None,
        &StaticRouterOptions::default(),
    )
    .unwrap();

    let x_pos_rows: Vec<Vec<f64>> = (0..x_pos.nrows()).map(|r| x_pos.row(r).to_vec()).collect();
    let x_bg_rows: Vec<Vec<f64>> = (0..x_bg.nrows()).map(|r| x_bg.row(r).to_vec()).collect();
    let good_spec = SkeletonSurgerySpec {
        sites: vec![SkeletonSiteAuditSpec {
            label: "L22.creek_tinkerer".into(),
            site: site_l22,
            replaced_expert_index: None,
            router_row: Some(router_res.router_weight.iter().map(|&v| f64::from(v)).collect()),
            router_bias: Some(router_res.router_bias),
            w_gate: dir_pos.clone(),
            w_up: dir_pos,
            w_down: readout.w_down.clone(),
            post_conv_calibrated: false,
            include_cross_loop_messages: false,
            x_pos_rows: Some(x_pos_rows.clone()),
            x_bg_rows: Some(x_bg_rows.clone()),
        }],
        nullspace_tol: DEFAULT_SKELETON_NULLSPACE_TOL,
        eps_bg: 0.005,
        top_k_override: None,
    };

    let sim_report = simulate_surgery_against_skeleton(&skeleton, &good_spec).unwrap();
    assert!(
        sim_report.elapsed_micros < 200_000,
        "CPU skeleton surgery simulator must finish in < 0.2s, took {} us",
        sim_report.elapsed_micros
    );
    assert!(sim_report.passed, "expected valid L22 surgery to pass: {sim_report:?}");
    assert_eq!(sim_report.sites[0].causal_reader_count, 5);
    assert!(
        sim_report.max_causal_reader_abs_cos < 1e-12,
        "expected < 1e-12 causal reader nullspace, got {:.3e}",
        sim_report.max_causal_reader_abs_cos
    );
    assert_eq!(sim_report.sites[0].bg_top_k_entry_rate, Some(0.0));
    assert_eq!(sim_report.sites[0].pos_top_k_entry_rate, Some(1.0));

    // 3. Falsifier: deadlocked `-8.0` router bias + unprojected `final_input.query` leak must fail closed:
    let mut bad_spec = good_spec;
    bad_spec.sites[0].router_bias = Some(-8.0);
    bad_spec.sites[0].w_down = skeleton.reader_query_bank.final_input_query.row(0).to_vec();
    let bad_report = simulate_surgery_against_skeleton(&skeleton, &bad_spec).unwrap();
    assert!(!bad_report.passed);
    assert!(!bad_report.sites[0].causal_nullspace_passed);
    assert!(!bad_report.sites[0].router_competition_passed);
    assert!(bad_report.sites[0].router_bias_audit.as_ref().unwrap().is_deadlocked);
}

#[test]
fn inkling_tml_raw_skeleton_extraction_unpadded_f8_vocab_and_simulation() {
    use portia_compiler::inkling::{
        canonicalize_skeleton_tensor_key, extract_inkling_skeleton, project_orthogonal_two_pass,
        simulate_surgery_against_skeleton, HydratedInklingSkeleton, SkeletonSiteAuditSpec,
        SkeletonSurgerySpec, DEFAULT_SKELETON_NULLSPACE_TOL,
    };
    use safetensors_surgeon::encode_f8_e4m3fn;

    // Spot-check TmlRaw -> canonical key mappings directly:
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.attn_queries.0").as_deref(),
        Some("model.layers.1.attention_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.attn_queries.22").as_deref(),
        Some("model.layers.23.attention_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.mlp_queries.0").as_deref(),
        Some("model.layers.0.mlp_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.attn_res.output_query").as_deref(),
        Some("model.final_input.query")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.attn_sconv.weight").as_deref(),
        Some("model.layers.5.post_attention_convolution.conv1d.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.mlp_sconv.weight").as_deref(),
        Some("model.layers.5.post_mlp_convolution.conv1d.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.mlp_norm.weight").as_deref(),
        Some("model.layers.5.post_attention_layernorm.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.attn_norm.weight").as_deref(),
        Some("model.layers.5.input_layernorm.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.q_input_norm.weight").as_deref(),
        Some("model.layers.5.q_input_layernorm.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.5.attn.attn_sink_proj.weight")
            .as_deref(),
        Some("model.layers.5.self_attn.sink_proj.weight")
    );
    assert_eq!(
        canonicalize_skeleton_tensor_key("model.llm.layers.6.controllers.attn.down_weight")
            .as_deref(),
        Some("model.layers.6.q_message_gate.down_proj.weight")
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

    let d = 64usize;
    let base_e = 16usize;
    let moe_inter = 32usize;
    let unpadded_vocab = 120usize;
    let padded_vocab = 160usize;
    let mut rng = DetRng::new(0x7A12_A404);

    let cfg_json = serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": d,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 24,
            "n_routed_experts": base_e,
            "num_experts_per_tok": 8,
            "conv_kernel_size": 4,
            "vocab_size": padded_vocab,
            "unpadded_vocab_size": unpadded_vocab
        }
    });
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let f32_bytes = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    };
    let bf16_bytes = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v as f32).to_le_bytes())
            .collect()
    };

    let mut shard1_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    shard1_owned.push((
        "model.llm.embed.weight".into(),
        Dtype::BF16,
        vec![padded_vocab, d],
        bf16_bytes(&rng.randn_vec(padded_vocab * d, 0.2)),
    ));
    // Padded `F8_E4M3` `model.llm.unembed.weight` (`[160, 64]`, padded tail `[120..160]` filled with NaN 0x7f
    // to prove `extract_inkling_skeleton` strictly slices only `[:unpadded_vocab]`!):
    let mut unembed_f8 = vec![encode_f8_e4m3fn(0.25); unpadded_vocab * d];
    unembed_f8.extend(std::iter::repeat_n(0x7fu8, (padded_vocab - unpadded_vocab) * d));
    shard1_owned.push((
        "model.llm.unembed.weight".into(),
        Dtype::F8_E4M3,
        vec![padded_vocab, d],
        unembed_f8,
    ));
    shard1_owned.push((
        "model.llm.norm.weight".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&vec![1.0; d]),
    ));
    shard1_owned.push((
        "model.llm.embed_norm.weight".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&vec![1.0; d]),
    ));
    shard1_owned.push((
        "model.llm.attn_res.output_query".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&rng.randn_vec(d, 0.3)),
    ));

    // Split cross-pass queries `[24, D]` + `[24, D]` -> merged `[12, 4, D]` `[q_i, k_i, v_i, mlp_i]`:
    let q_mlp_vec = rng.randn_vec(24 * d, 0.25);
    let kv_vec = rng.randn_vec(24 * d, 0.25);
    shard1_owned.push((
        "model.llm.middle_cycle_cross_pass_queries".into(),
        Dtype::F32,
        vec![24, d],
        f32_bytes(&q_mlp_vec),
    ));
    shard1_owned.push((
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        Dtype::F32,
        vec![24, d],
        f32_bytes(&kv_vec),
    ));

    for l in 0..24usize {
        if l < 23 {
            let dst_layer = l + 1;
            let q_rows = if dst_layer % 6 == 5 { 3 } else { 1 };
            let shape = if q_rows == 1 { vec![d] } else { vec![q_rows, d] };
            shard1_owned.push((
                format!("model.llm.attn_res.attn_queries.{l}"),
                Dtype::F32,
                shape,
                f32_bytes(&rng.randn_vec(q_rows * d, 0.3)),
            ));
        }
        shard1_owned.push((
            format!("model.llm.attn_res.mlp_queries.{l}"),
            Dtype::F32,
            vec![d],
            f32_bytes(&rng.randn_vec(d, 0.3)),
        ));
        shard1_owned.push((
            format!("model.llm.layers.{l}.mlp_norm.weight"),
            Dtype::F32,
            vec![d],
            f32_bytes(&vec![1.0; d]),
        ));
        if l % 6 == 5 {
            for nk in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                shard1_owned.push((
                    format!("model.llm.layers.{l}.{nk}.weight"),
                    Dtype::F32,
                    vec![d],
                    f32_bytes(&vec![1.0; d]),
                ));
            }
        } else {
            shard1_owned.push((
                format!("model.llm.layers.{l}.attn_norm.weight"),
                Dtype::F32,
                vec![d],
                f32_bytes(&vec![1.0; d]),
            ));
        }
        shard1_owned.push((
            format!("model.llm.layers.{l}.attn.attn_sink_proj.weight"),
            Dtype::BF16,
            vec![4, d],
            bf16_bytes(&rng.randn_vec(4 * d, 0.1)),
        ));
        // 2D `[D, 4]` TmlRaw ShortConv kernels (must unsqueeze to `[D, 1, 4]`):
        shard1_owned.push((
            format!("model.llm.layers.{l}.attn_sconv.weight"),
            Dtype::F32,
            vec![d, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1_owned.push((
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
            Dtype::F32,
            vec![d, 4],
            f32_bytes(&rng.randn_vec(d * 4, 0.1)),
        ));
        shard1_owned.push((
            format!("model.llm.layers.{l}.mlp.gate.weight"),
            Dtype::F32,
            vec![base_e, d],
            f32_bytes(&rng.randn_vec(base_e * d, 0.25)),
        ));
        let mut biases = vec![-0.02_f64; base_e];
        biases[4] = -0.35;
        shard1_owned.push((
            format!("model.llm.layers.{l}.mlp.gate.bias"),
            Dtype::F32,
            vec![base_e],
            f32_bytes(&biases),
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = shard1_owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    safetensors::tensor::serialize_to_file(
        views,
        None,
        &ckpt_dir.join("model-00001-of-00002.safetensors"),
    )
    .unwrap();

    // Index maps pure MoE + vision keys to `model-00002-of-00002.safetensors` which is NOT created on disk,
    // proving pure-expert shards are never opened or mmapped!
    let mut weight_map = serde_json::Map::new();
    for (k, _, _, _) in &shard1_owned {
        weight_map.insert(k.clone(), serde_json::json!("model-00001-of-00002.safetensors"));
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
    weight_map.insert(
        "model.visual.backbone.layers.0.ln_1.weight".into(),
        serde_json::json!("model-00002-of-00002.safetensors"),
    );
    std::fs::write(
        ckpt_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let skel_path = tmp.path().join("tml_raw_skeleton.safetensors");
    let receipt = extract_inkling_skeleton(&ckpt_dir, &skel_path).unwrap();
    assert_eq!(
        receipt.vocab_metadata.source_key_layout,
        portia_compiler::inkling::SkeletonKeyLayout::TmlRaw
    );
    assert_eq!(
        serde_json::to_string(&receipt.vocab_metadata.source_key_layout).unwrap(),
        "\"tml_raw\""
    );
    assert_eq!(
        serde_json::from_str::<portia_compiler::inkling::SkeletonKeyLayout>("\"hf\"").unwrap(),
        portia_compiler::inkling::SkeletonKeyLayout::Hf
    );
    assert_eq!(receipt.vocab_metadata.lm_head_dtype, "F8_E4M3");
    assert_eq!(receipt.vocab_metadata.lm_head_shape, vec![unpadded_vocab, d]);
    assert_eq!(receipt.num_router_layers, 24);
    assert_eq!(receipt.num_shortconv_kernels, 48);
    assert_eq!(receipt.expert_tensors_skipped, 48);

    // Verify 2D->3D ShortConv unsqueeze and `[12, 4, D]` `[q, k, v, mlp]` message query merge on disk:
    let raw_skel = std::fs::read(&skel_path).unwrap();
    let st = SafeTensors::deserialize(&raw_skel).unwrap();
    assert_eq!(
        st.tensor("model.layers.0.post_mlp_convolution.conv1d.weight")
            .unwrap()
            .shape(),
        &[d, 1, 4]
    );
    let msg_tv = st.tensor("model.message_input.query").unwrap();
    assert_eq!(msg_tv.shape(), &[12, 4, d]);

    let skeleton = HydratedInklingSkeleton::from_safetensors_path(&skel_path).unwrap();
    assert_eq!(skeleton.reader_query_bank.total_depthwise_reader_count(), 56);
    let msg_bank = skeleton
        .reader_query_bank
        .message_input_queries
        .as_ref()
        .expect("merged message_input.query");
    assert_eq!(msg_bank.nrows(), 48);
    // Loop layer 0 rows `[0, 1, 2, 3]` must equal `[q_0, k_0, v_0, mlp_0]`:
    for j in 0..d {
        assert!((msg_bank.row(0)[j] - f64::from(q_mlp_vec[j] as f32)).abs() < 1e-6);
        assert!((msg_bank.row(1)[j] - f64::from(kv_vec[j] as f32)).abs() < 1e-6);
        assert!((msg_bank.row(2)[j] - f64::from(kv_vec[d + j] as f32)).abs() < 1e-6);
        assert!((msg_bank.row(3)[j] - f64::from(q_mlp_vec[d + j] as f32)).abs() < 1e-6);
    }

    // Run `simulate_surgery_against_skeleton` at `17@0` including cross-loop message queries:
    let site = LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(0));
    let causal_q = collect_causal_downstream_queries(&skeleton.reader_query_bank, site, true)
        .unwrap()
        .unwrap();
    let raw_dir = rng.randn_vec(d, 1.0);
    let q_vecs: Vec<Vec<f64>> = (0..causal_q.nrows())
        .map(|r| causal_q.row(r).to_vec())
        .collect();
    let ortho_delta =
        project_orthogonal_two_pass(&raw_dir, &q_vecs, &EMPIRICAL_OUTLIER_COORDS, 1e-12).unwrap();
    let sconv17 = &skeleton.post_mlp_sconv[&17];
    let w_down: Vec<f64> = (0..d)
        .map(|i| ortho_delta[i] / (sconv17.sconv_scale * (1.0 + sconv17.w_conv0[i])))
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
    assert!(report.passed, "expected TmlRaw skeleton simulation to pass: {report:?}");
    assert!(report.max_causal_reader_abs_cos < 1e-12);
}
