//! Adversarial non-mocked `[control]` vs `[witness]` integration suite for Wave `2F` / Brick `2F3`
//! (`wsm_wave2f_strict_cursors_and_native_guard_suite`):
//! 1. Strict pre-divergence cursor precedence (`use_strict_pre_divergence_cursors: true`):
//!    validated `sibling_pairs` pre-divergence rows (`pre_div`) take precedence over unvalidated
//!    sidecar/top-level `positive_activations`, `activations.<l>`, and `negative_activations`
//!    (unless per-obligation `ob.{positive,negative}_activations` explicitly overrides).
//! 2. Zero-gamma midpoint covariance bypass (`sibling_cov_gamma == 0.0`): pre-only `sibling_pairs`
//!    (`post_divergence_pos_mean: None`, `post_divergence_neg_mean: None`) compile cleanly with
//!    unconditioned `raw_dir` without triggering `EmptyMatrix`, while `sibling_cov_gamma > 0.0`
//!    and `DevGuard` contamination still fail closed.
//! 3. `NativeSlotReplace` held-out `guard_activations` isolation: automatic dormant-slot selection
//!    ranks slots strictly on `on_cal ∪ off_mat` (excluding `guard_activations`) and audits the
//!    selected slot's ablation delta against `max_allowed_ablation_delta_l2` on `guard_activations`
//!    afterward, failing closed when slot `6` (`0.0` on fit/off vs slot `7` small `< max_allowed`)
//!    spikes above `max_allowed_ablation_delta_l2` on held-out `guard_activations`.
//! 4. Native `label_permuted` parameter-delta norm matching (`||W_new - W_orig[sj]||_F`): both
//!    active and permuted Frobenius edit norms are measured as parameter deltas against the
//!    selected native checkpoint slot `W_orig[sj]` (`(b_g, b_u, b_d)`) rather than raw `||W||_F`.

use half::bf16;
use portia_compiler::cartridge_compile::compile_category_v2_bundle;
use portia_compiler::concolic::label_permuted::{
    LabelPermutedControlReceipt, LabelPermutedValidity, TwinFamilyFitGroup,
};
use portia_compiler::discovery::sibling_cov::{
    GuardSideObservation, PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation,
    StrictPreDecisionPair,
};
use portia_compiler::export_safetensors::WireNativeMlpReplaceSpecJson;
use portia_compiler::ir::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind, Locus,
    LoweredCircuitPlan, Organ, PlanTopologyWitness, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{
    dot_f64, l2_norm, write_f64_row_matrices_sidecar, StateMatrix,
};
use portia_compiler::solvers::conic::carrier::eval_deployed_bf16_swiglu_column;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::protocol::LayerHookPoint;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
    RmsNormWeightConvention,
};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const CFG_SHA: &str = "7777777777777777777777777777777777777777777777777777777777777777";
const TOK_SHA: &str = "8888888888888888888888888888888888888888888888888888888888888888";

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0_f64; d];
    v[idx] = 1.0;
    v
}

fn q_bf16(v: f64) -> f64 {
    bf16::from_f64(v).to_f64()
}

fn qwen3_topo(num_layers: usize) -> PlanTopologyWitness {
    PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(
            "Qwen/Qwen3-4B-Base",
            CFG_SHA,
            TOK_SHA,
            ComputeDtype::Bfloat16,
            None,
        )
        .expect("valid Qwen3 compatibility key"),
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        query_layout: QueryLayout::Plain,
        layer_attention_kinds: vec![LayerAttentionKind::FullGqa; num_layers],
        tie_word_embeddings: true,
        passthrough_rotary_dim: 0,
    }
}

fn widened_plan(num_layers: usize, circuit: portia_compiler::ir::Circuit) -> LoweredCircuitPlan {
    LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(qwen3_topo(num_layers)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(circuit),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    }
}

fn assert_infeasible_lp_receipt(
    lp_out: &Path,
    rcpt_path: &Path,
) -> Vec<LabelPermutedControlReceipt> {
    assert!(
        !lp_out.exists(),
        "non-deployable label_permuted control MUST NOT leave {} on disk",
        lp_out.display()
    );
    assert!(
        rcpt_path.is_file(),
        "expected infeasible control receipt at {}",
        rcpt_path.display()
    );
    let raw = std::fs::read_to_string(rcpt_path).expect("read infeasible_receipt.json");
    assert!(
        WireCartridgeManifestJson::from_json_str(&raw).is_err(),
        "infeasible_receipt.json must never parse as a deployable WireCartridgeManifestJson"
    );
    let val: Value = serde_json::from_str(&raw).expect("parse infeasible_receipt.json");
    assert_eq!(
        val.get("deployable_manifest"),
        Some(&Value::Bool(false)),
        "infeasible_receipt.json must set deployable_manifest == false: {val}"
    );
    let rcpts_val = val
        .get("label_permuted_receipts")
        .cloned()
        .or_else(|| val.get("label_permuted_receipt").cloned().map(|r| json!([r])))
        .expect("expected label_permuted_receipts in infeasible_receipt.json");
    serde_json::from_value(rcpts_val).expect("deserialize Vec<LabelPermutedControlReceipt>")
}

#[allow(clippy::type_complexity)]
fn write_custom_mini_qwen_ckpt(
    root: &Path,
    tag: &str,
    d: usize,
    m: usize,
    layer_weights: &[(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, f64)],
) -> (PathBuf, Vec<Value>) {
    let ckpt_dir = root.join(format!("mini_qwen_{tag}"));
    std::fs::create_dir_all(&ckpt_dir).expect("create ckpt_dir");
    let n_layers = layer_weights.len();
    let hq = 2usize;
    let hkv = 1usize;
    let hd = d / 2;
    let vocab = 151_936usize;

    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "_name_or_path": "Qwen/Qwen3-4B-Base",
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": n_layers,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": hd,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        }))
        .expect("serialize config.json"),
    )
    .expect("write config.json");

    std::fs::write(
        ckpt_dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&json!({
            "version": "1.0",
            "model": { "vocab": {} },
            "added_tokens": [
                { "id": 151643, "content": "<|endoftext|>", "special": true },
                { "id": 151644, "content": "<|im_start|>", "special": true },
                { "id": 151645, "content": "<|im_end|>", "special": true },
                { "id": 151657, "content": "<tool_call>", "special": false },
                { "id": 151658, "content": "</tool_call>", "special": false },
                { "id": 151659, "content": "<|fim_prefix|>", "special": true },
                { "id": 151660, "content": "<|fim_middle|>", "special": true },
                { "id": 151661, "content": "<|fim_suffix|>", "special": true },
                { "id": 151662, "content": "<|fim_pad|>", "special": true },
                { "id": 151663, "content": "<|repo_name|>", "special": true },
                { "id": 151664, "content": "<|file_sep|>", "special": true },
                { "id": 151665, "content": "<tool_response>", "special": false },
                { "id": 151666, "content": "</tool_response>", "special": false }
            ]
        }))
        .expect("serialize tokenizer.json"),
    )
    .expect("write tokenizer.json");

    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
            .collect()
    };

    let embed_bytes = vec![0u8; vocab * d * 2];
    let norm_vec = vec![q_bf16(1.0); d];
    let norm_d = encode_bf16(&norm_vec);
    let norm_hd = encode_bf16(&vec![1.0; hd]);
    let zeros_q = encode_bf16(&vec![0.0; hq * hd * d]);
    let zeros_kv = encode_bf16(&vec![0.0; hkv * hd * d]);

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed_bytes),
        ("model.norm.weight".into(), vec![d], norm_d.clone()),
    ];
    let mut block_jsons = Vec::with_capacity(n_layers);

    for (l, (wg_in, wu_in, wdc_in, max_allowed)) in layer_weights.iter().enumerate() {
        let wg: Vec<Vec<f64>> = wg_in
            .iter()
            .map(|r| r.iter().map(|&v| q_bf16(v)).collect())
            .collect();
        let wu: Vec<Vec<f64>> = wu_in
            .iter()
            .map(|r| r.iter().map(|&v| q_bf16(v)).collect())
            .collect();
        let wdc: Vec<Vec<f64>> = wdc_in
            .iter()
            .map(|r| r.iter().map(|&v| q_bf16(v)).collect())
            .collect();
        let mut wdr = vec![vec![0.0_f64; m]; d];
        for r in 0..d {
            for s in 0..m {
                wdr[r][s] = wdc[s][r];
            }
        }

        let pfx = format!("model.layers.{l}");
        raw_tensors.push((format!("{pfx}.input_layernorm.weight"), vec![d], norm_d.clone()));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![d],
            norm_d.clone(),
        ));
        raw_tensors.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![hq * hd, d],
            zeros_q.clone(),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![hkv * hd, d],
            zeros_kv.clone(),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![hkv * hd, d],
            zeros_kv.clone(),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![d, hq * hd],
            zeros_q.clone(),
        ));

        let g_flat: Vec<f64> = wg.iter().flatten().copied().collect();
        let u_flat: Vec<f64> = wu.iter().flatten().copied().collect();
        let d_flat: Vec<f64> = wdr.iter().flatten().copied().collect();
        raw_tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], encode_bf16(&g_flat)));
        raw_tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], encode_bf16(&u_flat)));
        raw_tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], encode_bf16(&d_flat)));

        block_jsons.push(json!({
            "layer_idx": l,
            "post_attn_norm_weight": norm_vec,
            "w_gate": wg,
            "w_up": wu,
            "w_down_cols": wdc,
            "w_down_raw": wdr,
            "max_allowed_ablation_delta_l2": *max_allowed,
        }));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::BF16, sh.clone(), b).expect("valid TensorView"),
            )
        })
        .collect();
    serialize_to_file(views, None, &ckpt_dir.join("model.safetensors"))
        .expect("serialize model.safetensors");

    (ckpt_dir, block_jsons)
}

fn slot_delta_frob(
    rep: &WireNativeMlpReplaceSpecJson,
    sp: usize,
    d: usize,
    b_g: &[f64],
    b_u: &[f64],
    b_d: &[f64],
) -> f64 {
    let k = rep.slot_indices.len();
    let mut sq = 0.0_f64;
    for c in 0..d {
        let dg = f64::from(rep.gate_rows[sp * d + c]) - b_g[c];
        let du = f64::from(rep.up_rows[sp * d + c]) - b_u[c];
        let dd = f64::from(rep.down_cols[c * k + sp]) - b_d[c];
        sq += dg * dg + du * du + dd * dd;
    }
    sq.sqrt()
}

#[test]
fn strict_pre_divergence_cursors_override_opposing_sidecar_activations() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    // Sidecar aggregate rows (`sidecar_pos`, `sidecar_neg`, plus `activations.0`) directly oppose
    // the validated `sibling_pairs` pre-divergence cursors (`pre_div_pos == sidecar_neg`,
    // `pre_div_neg == sidecar_pos`):
    // - If `top_pos` or `activations.0` beats `pre_div.0`, the compiled diode fires on `sidecar_pos`
    //   and silences `pre_div_pos`.
    // - If `top_neg` beats or stacks with `pre_div.1`, `on` and `off` collide (`pre_div_pos == sidecar_neg`),
    //   making the diode infeasible!
    let sidecar_pos: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = 32.0;
            r[2] = -64.0;
            r[14] = j;
            r
        })
        .collect();
    let sidecar_neg: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = -64.0;
            r[2] = 32.0;
            r[14] = j;
            r
        })
        .collect();
    let sidecar_bg: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            let mut r = vec![0.0_f64; d];
            r[3] = -128.0 - (i as f64) * 8.0;
            r
        })
        .collect();
    let prot_rows = vec![unit_vec(d, 0)];
    let norm_row = vec![vec![1.0_f64; d]];

    let sidecar_path = tmp.path().join("opposing_sidecar.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar_path,
        &BTreeMap::from([
            ("positive_activations".to_string(), sidecar_pos.as_slice()),
            ("activations".to_string(), sidecar_pos.as_slice()),
            ("activations.0".to_string(), sidecar_pos.as_slice()),
            ("negative_activations".to_string(), sidecar_neg.as_slice()),
            ("background_activations".to_string(), sidecar_bg.as_slice()),
            ("protected_subspace_rows".to_string(), prot_rows.as_slice()),
            ("geometry.norm_weight".to_string(), norm_row.as_slice()),
        ]),
    )
    .expect("write opposing sidecar");
    let (mut binding_rcpt, _) =
        bind_and_verify_activation_sidecar(&sidecar_path, None, None).expect("bind sidecar");
    binding_rcpt.sidecar_rel_path = "opposing_sidecar.safetensors".to_string();

    let pre_div_pos = sidecar_neg.clone();
    let pre_div_neg = sidecar_pos.clone();
    let sibling_pairs: Vec<SiblingPairObservation> = (0..2)
        .map(|i| {
            let mut post_p = vec![0.0_f64; d];
            post_p[10] = if i == 0 { 1.0 } else { -1.0 };
            let mut post_n = vec![0.0_f64; d];
            post_n[10] = if i == 0 { 0.5 } else { -0.5 };
            SiblingPairObservation {
                pair_id: format!("strict_pair_{i}"),
                world_weight: 1.0,
                layer_idx: Some(0),
                hook_point: Some(LayerHookPoint::PreMlpNormalized),
                capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                    offset: 2,
                    positive: pre_div_pos[i].clone(),
                    negative: pre_div_neg[i].clone(),
                }),
                post_means: Some(PostDivergenceMeanPair {
                    positive: post_p,
                    negative: post_n,
                }),
            }
        })
        .collect();

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let mut plan = widened_plan(1, rot);
    plan.sidecar_bindings = vec![binding_rcpt.clone()];

    let mk_spec = |strict_cursors: bool| -> Value {
        json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 1,
            "activations_safetensors": "opposing_sidecar.safetensors",
            "activations_safetensors_sha256": binding_rcpt.raw_safetensors_sha256,
            "activations_logical_sha256": binding_rcpt.logical_capture_sha256,
            "sibling_pairs": sibling_pairs,
            "sibling_cov_gamma": 1.0,
            "use_strict_pre_divergence_cursors": strict_cursors,
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "target_layer": 0,
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
        })
    };

    // 1. [control A — `use_strict_pre_divergence_cursors: false`]:
    // Fits aggregate sidecar `positive_activations` (`sidecar_pos`) and silences `sidecar_neg`.
    let ctrl_spec_path = tmp.path().join("non_strict_sidecar_spec.json");
    let ctrl_out_path = tmp.path().join("non_strict_sidecar_out.json");
    std::fs::write(
        &ctrl_spec_path,
        serde_json::to_vec_pretty(&mk_spec(false)).unwrap(),
    )
    .unwrap();
    let ctrl_bundle = compile_category_v2_bundle(&ctrl_spec_path, false, &ctrl_out_path)
        .expect("non-strict sidecar control must compile");
    let ctrl_entry = &ctrl_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    for r in &sidecar_pos {
        let ev = ctrl_entry.eval_gates_acts_and_delta_h(r).unwrap();
        assert!(
            ev.pre_silu_gates[0] >= 0.5 && l2_norm(&ev.delta_h) > 1e-3,
            "non-strict control must fire on sidecar_pos, got gate={}",
            ev.pre_silu_gates[0]
        );
    }
    for r in &sidecar_neg {
        let ev = ctrl_entry.eval_gates_acts_and_delta_h(r).unwrap();
        assert!(
            ev.pre_silu_gates[0] <= -97.5 && l2_norm(&ev.delta_h) <= 1e-12,
            "non-strict control must silence sidecar_neg (== pre_div_pos), got gate={}",
            ev.pre_silu_gates[0]
        );
    }

    // 2. [witness — `use_strict_pre_divergence_cursors: true`]:
    // Validated `sibling_pairs` pre-divergence cursors (`pre_div_pos` / `pre_div_neg`) MUST take
    // precedence over sidecar `positive_activations`, `activations.0`, and `negative_activations`.
    let wit_spec_path = tmp.path().join("strict_sidecar_spec.json");
    let wit_out_path = tmp.path().join("strict_sidecar_out.json");
    std::fs::write(
        &wit_spec_path,
        serde_json::to_vec_pretty(&mk_spec(true)).unwrap(),
    )
    .unwrap();
    let wit_bundle = compile_category_v2_bundle(&wit_spec_path, false, &wit_out_path)
        .expect("strict pre-divergence mode must override opposing sidecar top_pos/top_neg");
    assert!(wit_bundle.bisimulation_holds);
    assert!(wit_bundle.exact_bf16_zero_verified);

    let wit_entry = &wit_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    for r in &pre_div_pos {
        let ev = wit_entry.eval_gates_acts_and_delta_h(r).unwrap();
        assert!(
            ev.pre_silu_gates[0] >= 0.5 && l2_norm(&ev.delta_h) > 1e-3,
            "strict pre-divergence mode MUST fire on sibling_pairs pre_divergence_pos_row, got gate={}",
            ev.pre_silu_gates[0]
        );
    }
    let pre_neg_mat = StateMatrix::from_rows("pre_div_neg", &pre_div_neg).unwrap();
    let wit_wg: Vec<bf16> = wit_entry.w_gate[0].iter().map(|&v| bf16::from_f32(v)).collect();
    let wit_wu: Vec<bf16> = wit_entry.w_up[0].iter().map(|&v| bf16::from_f32(v)).collect();
    let wit_wd: Vec<bf16> = wit_entry.w_down.iter().map(|r| bf16::from_f32(r[0])).collect();
    let (leak_l2, zero_frac, max_neg_gate) =
        eval_deployed_bf16_swiglu_column(&pre_neg_mat, &wit_wg, &wit_wu, &wit_wd).unwrap();
    assert!(
        leak_l2 == 0.0 && (zero_frac - 1.0).abs() <= 1e-12 && max_neg_gate <= -97.5,
        "strict pre-divergence mode MUST enforce exact bf16 zero on sibling_pairs pre_divergence_neg_row (opposing sidecar_pos): leak={leak_l2}, zero_frac={zero_frac}, max_gate={max_neg_gate}"
    );

    // 3. [control B — explicit per-obligation `ob.{positive,negative}_activations` override]:
    // Per-obligation overrides retain highest priority ahead of `pre_div`.
    let mut ob_override_spec = mk_spec(true);
    ob_override_spec["slot_obligations"] = json!([{
        "obligation_id": "explicit_ob_override",
        "layer_idx": 0,
        "positive_activations": sidecar_pos,
        "negative_activations": sidecar_neg,
        "target_readout_vector": unit_vec(d, 4),
        "write_scale": 0.25,
        "require_exact_bf16_zero": true,
    }]);
    let ob_spec_path = tmp.path().join("ob_override_spec.json");
    let ob_out_path = tmp.path().join("ob_override_out.json");
    std::fs::write(
        &ob_spec_path,
        serde_json::to_vec_pretty(&ob_override_spec).unwrap(),
    )
    .unwrap();
    let ob_bundle = compile_category_v2_bundle(&ob_spec_path, false, &ob_out_path)
        .expect("explicit per-obligation activations must override pre_div");
    let ob_entry = &ob_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    for r in &sidecar_pos {
        let ev = ob_entry.eval_gates_acts_and_delta_h(r).unwrap();
        assert!(ev.pre_silu_gates[0] >= 0.5);
    }
}

#[test]
fn zero_sibling_cov_gamma_succeeds_on_pre_only_sibling_pairs_without_empty_matrix() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    let mut readout = vec![0.0_f64; d];
    readout[4] = 0.6;
    readout[5] = 0.8;

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: readout.clone(),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = widened_plan(1, rot);

    let pos_rows: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = 4.0;
            r[14] = j;
            r
        })
        .collect();
    let neg_rows: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = -128.0;
            r[14] = j;
            r
        })
        .collect();
    let bg_rows = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = -136.0;
        r
    }];

    // Pre-only `CalibrationFit` sibling pairs (`post_divergence_*_mean == None`).
    let pre_only_pairs: Vec<SiblingPairObservation> = (0..2)
        .map(|i| SiblingPairObservation {
            pair_id: format!("pre_only_cal_{i}"),
            world_weight: 1.0,
            layer_idx: Some(0),
            hook_point: Some(LayerHookPoint::PreMlpNormalized),
            capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                offset: 0,
                positive: pos_rows[i].clone(),
                negative: neg_rows[i].clone(),
            }),
            post_means: None,
        })
        .collect();

    let mk_spec = |gamma: f64, pairs: &[SiblingPairObservation], strict: bool, inline_pos: bool| -> Value {
        let mut v = json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 1,
            "background_activations": bg_rows,
            "sibling_pairs": pairs,
            "sibling_cov_gamma": gamma,
            "use_strict_pre_divergence_cursors": strict,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "target_layer": 0,
            "target_readout_vector": readout,
            "write_scale": 0.25,
        });
        if inline_pos {
            v["positive_activations"] = json!(pos_rows);
            v["negative_activations"] = json!(neg_rows);
        }
        v
    };

    // 1. [control A — `sibling_cov_gamma == 1.0` (> 0.0) on pre-only `sibling_pairs`]:
    // `G_pair` fitting legitimately requires post-divergence midpoints when `gamma > 0.0` and MUST fail closed.
    let pos_gamma_path = tmp.path().join("pre_only_gamma_pos_spec.json");
    let pos_gamma_out = tmp.path().join("pre_only_gamma_pos_out.json");
    std::fs::write(
        &pos_gamma_path,
        serde_json::to_vec_pretty(&mk_spec(1.0, &pre_only_pairs, true, false)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&pos_gamma_path, false, &pos_gamma_out).is_err(),
        "sibling_cov_gamma > 0.0 with pre-only sibling_pairs (post_divergence_*_mean: None) must fail closed"
    );
    assert!(!pos_gamma_out.exists());

    // 2. [witness — `sibling_cov_gamma == 0.0` on the exact same pre-only `sibling_pairs`]:
    // Must skip `condition_readout_with_sibling_cov` (`EmptyMatrix`), keep `cond_dir == raw_dir`,
    // and compile cleanly!
    let zero_gamma_path = tmp.path().join("pre_only_gamma_zero_spec.json");
    let zero_gamma_out = tmp.path().join("pre_only_gamma_zero_out.json");
    std::fs::write(
        &zero_gamma_path,
        serde_json::to_vec_pretty(&mk_spec(0.0, &pre_only_pairs, true, false)).unwrap(),
    )
    .unwrap();
    let zero_bundle = compile_category_v2_bundle(&zero_gamma_path, false, &zero_gamma_out)
        .expect("sibling_cov_gamma == 0.0 with pre-only sibling_pairs must succeed without EmptyMatrix");
    assert!(zero_bundle.bisimulation_holds);
    assert!(zero_bundle.exact_bf16_zero_verified);

    let entry = &zero_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    let wd: Vec<f64> = (0..d).map(|r| f64::from(entry.w_down[r][0])).collect();
    let wd_cos = dot_f64(&wd, &readout) / (l2_norm(&wd) * l2_norm(&readout));
    assert!(
        wd_cos >= 0.999,
        "sibling_cov_gamma == 0.0 must preserve unconditioned raw_dir readout (cos >= 0.999), got {wd_cos}"
    );

    // 3. [control B — `DevGuard` rejection preserved]:
    // - `DevGuard`-only pair with `sibling_cov_gamma > 0.0` still fails closed (`wsm_e2e` `:950` contract).
    // - `DevGuard`-only pair with `sibling_cov_gamma == 0.0` AND `use_strict_pre_divergence_cursors: true`
    //   also fails closed (`0` `CalibrationFit` pairs — `DevGuard` never leaks into `ob_fit_pairs`).
    let dev_only_pairs = vec![SiblingPairObservation {
        pair_id: "dev_guard_pre_only".to_string(),
        world_weight: 1.0,
        layer_idx: Some(0),
        hook_point: Some(LayerHookPoint::PreMlpNormalized),
        capture: SiblingCapture::DevGuard {
            offset: Some(0),
            observations: GuardSideObservation::Both {
                positive: pos_rows[0].clone(),
                negative: neg_rows[0].clone(),
            },
        },
        post_means: Some(PostDivergenceMeanPair {
            positive: unit_vec(d, 4),
            negative: vec![0.0_f64; d],
        }),
    }];
    let dev_gamma_pos_path = tmp.path().join("dev_only_gamma_pos_spec.json");
    std::fs::write(
        &dev_gamma_pos_path,
        serde_json::to_vec_pretty(&mk_spec(5.0, &dev_only_pairs, false, true)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(
            &dev_gamma_pos_path,
            false,
            &tmp.path().join("dev_only_gamma_pos_out.json")
        )
        .is_err(),
        "DevGuard-only sibling_pairs with sibling_cov_gamma > 0.0 must still fail closed"
    );

    let dev_strict_zero_path = tmp.path().join("dev_only_strict_zero_spec.json");
    std::fs::write(
        &dev_strict_zero_path,
        serde_json::to_vec_pretty(&mk_spec(0.0, &dev_only_pairs, true, false)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(
            &dev_strict_zero_path,
            false,
            &tmp.path().join("dev_only_strict_zero_out.json")
        )
        .is_err(),
        "strict pre-divergence mode with only DevGuard pairs must fail closed without leaking DevGuard into fit"
    );
}

#[test]
fn native_slot_replace_excludes_held_out_guard_from_slot_selection_and_fails_closed_on_guard_spike() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let max_allowed = 0.25_f64;

    // Layer 0 native MLP block (`m = 8`):
    // - Slots `0..6`: active trunk slots on `pos_e1` (`write_l2 ≈ 128 >> 0.25`).
    // - Slot `6`: `wg[6] = 2*e_9`, `wu[6] = 2*e_9`, `wdc[6] = 2*e_5`:
    //   * Exact `0.0` ablation delta on `on_cal` (`pos_e1`) and `off_mat` (`neg_e1`, `bg_e1`),
    //     because `x[9] == 0.0` across all fit/off rows!
    //   * Spikes to `write_l2 ≈ 127.96 >> 0.25` ONLY on `spiking_guard` (`+4*e_1 + 4*e_9`)!
    // - Slot `7`: `wg[7] = 0.5*e_1`, `wu[7] = 0.25*e_1`, `wdc[7] = 0.03125*e_6`:
    //   * Small non-zero fit ablation delta `≈ 0.055 < 0.25` on BOTH `pos_e1` AND `spiking_guard`!
    //
    // Any implementation that leaks `guard_activations` into `cal_r` during automatic slot ranking
    // secretly demotes slot `6` (`127.96`) behind slot `7` (`0.055`) and falsely succeeds on slot `7`!
    let mut wg = vec![vec![0.0_f64; d]; m];
    let mut wu = vec![vec![0.0_f64; d]; m];
    let mut wdc = vec![vec![0.0_f64; d]; m];
    for s in 0..6 {
        wg[s][1] = 2.0;
        wu[s][1] = 2.0;
        wdc[s][4] = 2.0;
    }
    wg[6][9] = 2.0;
    wu[6][9] = 2.0;
    wdc[6][5] = 2.0;

    wg[7][1] = 0.5;
    wu[7][1] = 0.25;
    wdc[7][6] = 0.03125;

    let (ckpt_dir, block_jsons) = write_custom_mini_qwen_ckpt(
        tmp.path(),
        "native_guard_isolation",
        d,
        m,
        &[(wg, wu, wdc, max_allowed)],
    );

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::NativeSlotReplace,
        },
        topology: Some(PlanTopologyWitness {
            compatibility: compute_snapshot_compatibility_key(
                &ckpt_dir,
                Some("Qwen/Qwen3-4B-Base"),
                ComputeDtype::Bfloat16,
                None,
            )
            .expect("ckpt compat"),
            tie_word_embeddings: true,
            ..qwen3_topo(1)
        }),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(rot),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let pos_e1: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = 4.0;
            r[14] = j;
            r
        })
        .collect();
    let neg_e1: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = -128.0;
            r[14] = j;
            r
        })
        .collect();
    let bg_e1 = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = -136.0;
        r
    }];
    let safe_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = 4.0;
        r
    }];
    let spiking_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = 4.0;
        r[9] = 4.0;
        r
    }];

    let mk_spec = |guard: &[Vec<f64>], explicit_slot: Option<usize>| -> Value {
        let mut ob = json!({
            "obligation_id": "native_guard_iso_ob0",
            "layer_idx": 0,
            "positive_activations": pos_e1,
            "negative_activations": neg_e1,
            "background_activations": bg_e1,
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        });
        if let Some(s) = explicit_slot {
            ob["explicit_native_slot_index"] = json!(s);
        }
        json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "guard_activations": guard,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "native_mlp_blocks": block_jsons,
            "slot_obligations": [ob],
        })
    };

    // 1. [control A — `safe_guard` (`x[9] == 0.0`), automatic slot selection]:
    // Fit/off ranking chooses slot `6` (`0.0` < slot `7`'s `0.055`) and passes `safe_guard` audit.
    let safe_spec_path = tmp.path().join("native_safe_guard_spec.json");
    let safe_out_path = tmp.path().join("native_safe_guard_out.json");
    std::fs::write(
        &safe_spec_path,
        serde_json::to_vec_pretty(&mk_spec(&safe_guard, None)).unwrap(),
    )
    .unwrap();
    let safe_bundle = compile_category_v2_bundle(&safe_spec_path, false, &safe_out_path)
        .expect("safe_guard control must select slot 6 and succeed");
    assert_eq!(safe_bundle.native_replaced_slots, 1);
    let safe_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&safe_out_path).unwrap()).unwrap();
    let safe_reps: Vec<WireNativeMlpReplaceSpecJson> =
        serde_json::from_value(safe_doc["native_slot_replacements"].clone()).unwrap();
    assert_eq!(
        safe_reps[0].slot_indices,
        vec![6],
        "automatic fit/off ranking MUST choose slot 6 (0.0 ablation) ahead of slot 7 (~0.055)"
    );

    // 2. [control B — `explicit_native_slot_index: Some(7)` on `spiking_guard`]:
    // Proves slot `7` (`~0.055 <= 0.25` everywhere) IS feasible on `spiking_guard` if selected.
    let exp7_spec_path = tmp.path().join("native_explicit_slot7_spec.json");
    let exp7_out_path = tmp.path().join("native_explicit_slot7_out.json");
    std::fs::write(
        &exp7_spec_path,
        serde_json::to_vec_pretty(&mk_spec(&spiking_guard, Some(7))).unwrap(),
    )
    .unwrap();
    let exp7_bundle = compile_category_v2_bundle(&exp7_spec_path, false, &exp7_out_path)
        .expect("explicit slot 7 must pass both fit/off and spiking_guard ablation (< 0.25)");
    assert_eq!(exp7_bundle.native_replaced_slots, 1);

    // 3. [witness — automatic selection (`None`) on `spiking_guard` (`+4*e_1 + 4*e_9`)]:
    // Automatic selection MUST rank strictly on `on_cal ∪ off_mat` (choosing slot `6`, NOT dodging
    // to slot `7` by peeking at `guard_activations`) and MUST FAIL CLOSED when auditing slot `6`
    // against `max_allowed_ablation_delta_l2` (`0.25`) on held-out `spiking_guard`!
    let spike_spec_path = tmp.path().join("native_spike_guard_spec.json");
    let spike_out_path = tmp.path().join("native_spike_guard_out.json");
    std::fs::write(
        &spike_spec_path,
        serde_json::to_vec_pretty(&mk_spec(&spiking_guard, None)).unwrap(),
    )
    .unwrap();
    let spike_res = compile_category_v2_bundle(&spike_spec_path, false, &spike_out_path);
    assert!(
        spike_res.is_err(),
        "NativeSlotReplace MUST select slot 6 on fit/off without peeking at guard_activations and fail closed on held-out guard ablation spike"
    );
    assert!(
        !spike_out_path.exists(),
        "failed held-out native guard ablation audit must not write deployable manifest"
    );
}

#[test]
fn native_label_permuted_matches_parameter_delta_frobenius_norm_against_checkpoint_slot() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    // `O(d)`-isometric 2-family stratum (`T_k: e_{2+k} -> -e_{2+k}`):
    // - Raw replacement norms are identically equal (`||W_perm||_F == ||W_real||_F`, raw ratio == `1.0`).
    // - On REAL labels, `w_gate_real` and `w_up_real` have `w_2 == w_3 > 0` (`W_real · (e_2 + e_3) > 0`).
    // - On ANY 50% family reversal, `w_2 + w_3 == 0` (`W_perm · (e_2 + e_3) == 0`).
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut twin_groups = Vec::new();
    for (k, fam_id) in ["fam_delta_0", "fam_delta_1"].iter().enumerate() {
        let mut t_rows = Vec::new();
        let mut l_rows = Vec::new();
        for jitter in [-0.125_f64, 0.125] {
            let mut tr = vec![0.0_f64; d];
            tr[1] = -24.0;
            tr[2 + k] = 40.0;
            tr[6] = -8.0;
            tr[7] = -8.0;
            tr[14] = jitter;
            t_rows.push(tr.clone());
            pos.push(tr);

            let mut lr = vec![0.0_f64; d];
            lr[1] = -24.0;
            lr[2 + k] = -40.0;
            lr[6] = -8.0;
            lr[7] = -8.0;
            lr[14] = jitter;
            l_rows.push(lr.clone());
            neg.push(lr);
        }
        twin_groups.push(TwinFamilyFitGroup {
            family_id: (*fam_id).to_string(),
            stratum_key: "discourse:delta".to_string(),
            target_arm_states: StateMatrix::from_rows("t_delta", &t_rows).expect("t_delta"),
            lookalike_arm_states: StateMatrix::from_rows("l_delta", &l_rows).expect("l_delta"),
        });
    }
    let bg_e6: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            let mut r = vec![0.0_f64; d];
            r[6] = 64.0 + (i as f64) * 8.0;
            r
        })
        .collect();
    let pos0_off_e7: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            let mut r = vec![0.0_f64; d];
            r[7] = 64.0 + (i as f64) * 8.0;
            r
        })
        .collect();

    let run_native_lp = |tag: &str, b_g6: Vec<f64>, b_u6: Vec<f64>, b_d6: Vec<f64>| {
        let mut wg = vec![vec![0.0_f64; d]; m];
        let mut wu = vec![vec![0.0_f64; d]; m];
        let mut wdc = vec![vec![0.0_f64; d]; m];
        for s in 0..m {
            if s == 6 {
                wg[s] = b_g6.iter().map(|&v| q_bf16(v)).collect();
                wu[s] = b_u6.iter().map(|&v| q_bf16(v)).collect();
                wdc[s] = b_d6.iter().map(|&v| q_bf16(v)).collect();
            } else {
                // Active trunk slots on `bg_e6` (`+64*e_6`) -> `write_l2 >> 0.25`, forcing slot `6`.
                wg[s][6] = 2.0;
                wu[s][6] = 2.0;
                wdc[s][4] = 2.0;
            }
        }
        let (ckpt_dir, block_jsons) =
            write_custom_mini_qwen_ckpt(tmp.path(), tag, d, m, &[(wg.clone(), wu.clone(), wdc.clone(), 0.25)]);

        let rot = Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: unit_vec(d, 8),
            angle: ChordalAngleRad::new(0.25),
        });
        let plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::NativeSlotReplace,
            },
            topology: Some(PlanTopologyWitness {
                compatibility: compute_snapshot_compatibility_key(
                    &ckpt_dir,
                    Some("Qwen/Qwen3-4B-Base"),
                    ComputeDtype::Bfloat16,
                    None,
                )
                .expect("ckpt compat"),
                tie_word_embeddings: true,
                ..qwen3_topo(1)
            }),
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: Some(rot),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };

        let spec_path = tmp.path().join(format!("{tag}_spec.json"));
        let act_out = tmp.path().join(format!("{tag}_act.json"));
        let lp_out = tmp.path().join(format!("{tag}_lp.json"));
        let rcpt_out = tmp.path().join(format!("{tag}_lp.infeasible_receipt.json"));
        let spec = json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "pos0_activations": pos0_off_e7,
            "pos0_is_off_state": true,
            "positive_activations": pos,
            "negative_activations": neg,
            "background_activations": bg_e6,
            "twin_family_groups": twin_groups,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "native_mlp_blocks": block_jsons,
            "target_layer": 0,
            "target_readout_vector": unit_vec(d, 8),
            "write_scale": 0.25,
            "emit_label_permuted_out": lp_out,
            "control_seed": 20261126_u64,
        });
        std::fs::write(&spec_path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
        let bundle = compile_category_v2_bundle(&spec_path, false, &act_out)
            .unwrap_or_else(|e| panic!("{tag}: compile_category_v2_bundle failed: {e:#}"));
        (bundle, act_out, lp_out, rcpt_out, wg[6].clone(), wu[6].clone(), wdc[6].clone())
    };

    // 1. [witness A — non-zero dormant `W_orig[6]` with `b_g = 1.0*(e_2 + e_3)`, `b_u = 0`, `b_d = 1.5*e_8`]:
    // - Because `b_u == 0`, `(b_u · x) == 0.0` identically across all calibration rows (`0.0` ablation delta),
    //   even with BOTH `b_g` and `b_d` non-zero!
    // - Raw replacement ratio `||W_perm||_F / ||W_real||_F == 1.0000`, whereas true parameter-delta
    //   ratio `||W_perm - W_orig[6]||_F / ||W_real - W_orig[6]||_F` is strictly `> 1.05` inside `[0.50, 2.00]`.
    let mut bg_mod = vec![0.0_f64; d];
    bg_mod[2] = 1.0;
    bg_mod[3] = 1.0;
    let mut bd_mod = vec![0.0_f64; d];
    bd_mod[8] = 1.5;

    let (mod_bundle, mod_act_out, mod_lp_out, _, bg6, bu6, bd6) =
        run_native_lp("native_lp_mod_delta", bg_mod, vec![0.0_f64; d], bd_mod);
    assert_eq!(
        mod_bundle.label_permuted_out_json.as_deref(),
        Some(mod_lp_out.as_path()),
        "moderate non-zero dormant W_orig[6] within [0.50, 2.00] delta ratio must emit ActiveValidControl"
    );

    let act_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&mod_act_out).unwrap()).unwrap();
    let act_reps: Vec<WireNativeMlpReplaceSpecJson> =
        serde_json::from_value(act_doc["native_slot_replacements"].clone()).unwrap();
    assert_eq!(act_reps[0].slot_indices, vec![6]);

    let lp_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&mod_lp_out).unwrap()).unwrap();
    let lp_reps: Vec<WireNativeMlpReplaceSpecJson> =
        serde_json::from_value(lp_doc["native_slot_replacements"].clone()).unwrap();
    assert_eq!(lp_reps[0].slot_indices, vec![6]);

    let lp_rcpt_val = &lp_doc["label_permuted_receipt"];
    let lp_rcpt: LabelPermutedControlReceipt =
        serde_json::from_value(lp_rcpt_val.clone()).expect("deserialize LabelPermutedControlReceipt");
    assert_eq!(lp_rcpt.validity, LabelPermutedValidity::ActiveValidControl);

    let zeros = vec![0.0_f64; d];
    let real_raw_frob = slot_delta_frob(&act_reps[0], 0, d, &zeros, &zeros, &zeros);
    let perm_raw_frob = slot_delta_frob(&lp_reps[0], 0, d, &zeros, &zeros, &zeros);
    let raw_ratio = perm_raw_frob / real_raw_frob;

    let real_delta_frob = slot_delta_frob(&act_reps[0], 0, d, &bg6, &bu6, &bd6);
    let perm_delta_frob = slot_delta_frob(&lp_reps[0], 0, d, &bg6, &bu6, &bd6);
    let expected_delta_ratio = perm_delta_frob / real_delta_frob;

    if let Some(rf) = lp_rcpt_val.get("real_edit_frob_norm").and_then(Value::as_f64) {
        assert!(
            (rf - real_delta_frob).abs() <= 1e-5,
            "real_edit_frob_norm ({rf}) must match ||W_real - W_orig[6]||_F ({real_delta_frob}), not raw ||W_real||_F ({real_raw_frob})"
        );
    }
    if let Some(pf) = lp_rcpt_val.get("permuted_edit_frob_norm").and_then(Value::as_f64) {
        assert!(
            (pf - perm_delta_frob).abs() <= 1e-5,
            "permuted_edit_frob_norm ({pf}) must match ||W_perm - W_orig[6]||_F ({perm_delta_frob}), not raw ||W_perm||_F ({perm_raw_frob})"
        );
    }
    assert!(
        (raw_ratio - expected_delta_ratio).abs() > 0.04,
        "test fixture must separate raw ratio ({raw_ratio}) from parameter-delta ratio ({expected_delta_ratio})"
    );
    assert!(
        (lp_rcpt.edit_norm_ratio_perm_over_real - expected_delta_ratio).abs() <= 1e-5,
        "native label_permuted edit_norm_ratio_perm_over_real ({:.6}) MUST match ||W_perm - W_orig[6]||_F / ||W_real - W_orig[6]||_F ({expected_delta_ratio:.6}), NOT raw ||W_perm||_F / ||W_real||_F ({raw_ratio:.6})",
        lp_rcpt.edit_norm_ratio_perm_over_real
    );

    // 2. [witness B — dormant `W_orig[6]` set to `(w_gate_real, w_up_real, 0)`]:
    // - `b_d == 0` keeps slot `6` at exact `0.0` ablation delta.
    // - `||W_real - W_orig[6]||_F == ||w_down_real||_2 == 0.25`, while `||W_perm - W_orig[6]||_F >> 2.0`,
    //   so true parameter-delta ratio `> 2.0` (`InconclusiveInert`!), whereas buggy raw `||W||_F`
    //   gives `ratio == 1.0` and falsely publishes a deployable control manifest!
    let wg_real: Vec<f64> = act_reps[0].gate_rows.iter().map(|&v| f64::from(v)).collect();
    let wu_real: Vec<f64> = act_reps[0].up_rows.iter().map(|&v| f64::from(v)).collect();
    let (near_real_bundle, _, near_real_lp_out, near_real_rcpt_out, nr_bg, nr_bu, nr_bd) =
        run_native_lp("native_lp_near_real_inert", wg_real, wu_real, vec![0.0_f64; d]);
    assert!(
        near_real_bundle.label_permuted_out_json.is_none(),
        "when ||W_real - W_orig[6]||_F shrinks so delta ratio > 2.0, native label_permuted MUST classify as InconclusiveInert (not pass on raw ||W||_F == 1.0)"
    );
    let near_real_rcpts = assert_infeasible_lp_receipt(&near_real_lp_out, &near_real_rcpt_out);
    assert_eq!(near_real_rcpts[0].validity, LabelPermutedValidity::InconclusiveInert);
    let exp_near_real_ratio = slot_delta_frob(&lp_reps[0], 0, d, &nr_bg, &nr_bu, &nr_bd)
        / slot_delta_frob(&act_reps[0], 0, d, &nr_bg, &nr_bu, &nr_bd);
    assert!(exp_near_real_ratio > 2.0);
    assert!(
        (near_real_rcpts[0].edit_norm_ratio_perm_over_real - exp_near_real_ratio).abs() <= 1e-5,
        "near-real infeasible receipt ratio ({:.6}) must equal parameter-delta ratio ({exp_near_real_ratio:.6})",
        near_real_rcpts[0].edit_norm_ratio_perm_over_real
    );

    // 3. [witness C — symmetric reverse: dormant `W_orig[6]` set to `(w_gate_perm, w_up_perm, 0)`]:
    // - `||W_perm - W_orig[6]||_F == 0.25`, while `||W_real - W_orig[6]||_F >> 2.0`, so true
    //   parameter-delta ratio `< 0.50` (`InconclusiveInert`!), catching implementations that update
    //   `ob_real_frob` without updating `p_norm`!
    let wg_perm: Vec<f64> = lp_reps[0].gate_rows.iter().map(|&v| f64::from(v)).collect();
    let wu_perm: Vec<f64> = lp_reps[0].up_rows.iter().map(|&v| f64::from(v)).collect();
    let (near_perm_bundle, _, near_perm_lp_out, near_perm_rcpt_out, np_bg, np_bu, np_bd) =
        run_native_lp("native_lp_near_perm_inert", wg_perm, wu_perm, vec![0.0_f64; d]);
    assert!(
        near_perm_bundle.label_permuted_out_json.is_none(),
        "when ||W_perm - W_orig[6]||_F shrinks so delta ratio < 0.50, native label_permuted MUST classify as InconclusiveInert"
    );
    let near_perm_rcpts = assert_infeasible_lp_receipt(&near_perm_lp_out, &near_perm_rcpt_out);
    assert_eq!(near_perm_rcpts[0].validity, LabelPermutedValidity::InconclusiveInert);
    let exp_near_perm_ratio = slot_delta_frob(&lp_reps[0], 0, d, &np_bg, &np_bu, &np_bd)
        / slot_delta_frob(&act_reps[0], 0, d, &np_bg, &np_bu, &np_bd);
    assert!(exp_near_perm_ratio < 0.50);
    assert!(
        (near_perm_rcpts[0].edit_norm_ratio_perm_over_real - exp_near_perm_ratio).abs() <= 1e-5,
        "near-perm infeasible receipt ratio ({:.6}) must equal parameter-delta ratio ({exp_near_perm_ratio:.6})",
        near_perm_rcpts[0].edit_norm_ratio_perm_over_real
    );
}
