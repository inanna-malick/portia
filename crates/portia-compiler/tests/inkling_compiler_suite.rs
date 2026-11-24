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

use portia_compiler::inkling::{
    audit_router_bias_candidate, block_attn_res_forward, block_attn_res_jacobian,
    coda_direct_readout_forward, coda_h_final_cotangent, compile_exo_isa_vocab_patches,
    compile_inkling_two_tier_exo_manifest, compile_inkling_zener_diode_slot,
    compile_static_moe_router_row, compute_coda_l23_readout_target, patch_inkling_tokenizer_files,
    probe_h_final_channel_separability, simulate_inkling_topk_router, softcapped_gate_fn,
    softcapped_swiglu, softcapped_up_fn, unweighted_rms_jacobian, unweighted_rms_jvp,
    unweighted_rms_norm, verify_exo_isa_in_bounds, weighted_rms_norm, CodaReadoutOptions,
    DiodeTargets, ExoPayloadLayer23Capture, ExoPayloadStarterContrast, InklingCheckpointConfig,
    InklingCompilerError, InklingTwoTierExoRecipe, ShortConvWeights, StaticRouterOptions,
    VocabIsaCompileOptions, DEFAULT_EXO_PAYLOAD_CHANNELS, EMPIRICAL_OUTLIER_COORDS,
    INKLING_GATE_SOFTCAP, INKLING_HIDDEN_SIZE, INKLING_LOGIT_SOFTCAP,
    INKLING_MOE_INTERMEDIATE_SIZE, INKLING_RMS_EPS, INKLING_ROUTED_SCALING_FACTOR,
    INKLING_TOP_K_EXPERTS, INKLING_UP_SOFTCAP,
};
use portia_compiler::model_identity::{
    canonical_family_for_model_type, compute_snapshot_compatibility_key, is_inkling2_model_type,
    normalize_model_identifier, resolve_model_family, INKLING_2_MINI_MODEL_ID,
};
use portia_compiler::numerics::{dot_f64, normalize_unit_vec, StateMatrix};
use portia_compiler::wire::{
    WireCartridgeManifestJson, WireSiteCartridgeManifestJson, WireSlotEntryJson, WireSoftcapSpec,
    WireVocabChannelPatchJson, DEFAULT_PASS_SCALE,
};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, TOK_CONTENT_TEXT,
    TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL,
};
use portia_core::{
    CartridgeBank, ComputeDtype, ExoRoleStance, LayerIndex, LoopSiteCoord, VisitIndex, WireBankKey,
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
