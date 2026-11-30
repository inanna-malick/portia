//! Adversarial non-mocked `[control]` vs `[witness]` integration suite for Wave `2E` / Brick `2E3`
//! (`wsm_wave2e_disjoint_guard_and_control_suite`):
//! 1. Held-out `guard_activations` and `SiblingObservationSplit::DevGuard` `pre_divergence_pos_row`
//!    are strictly disjoint from `solve_bf16_diode` training (`0` secret refit on `pos ∪ guard`) and
//!    enforce `g_min_g >= 0.5` post-`bf16` (failing closed on both `g == 0.0` orthogonal guards and
//!    `0.0 < g < 0.5` subthreshold guards, while passing aligned `g >= 0.5` controls with `0` guard
//!    coordinate leakage into `w_gate` / `w_up`).
//! 2. `emit_label_permuted_out` shares identical non-label constraints with the active compile arm
//!    (`background_activations`, off-state and on-state `pos0_activations`, and `guard_activations`)
//!    and requires `LabelPermutedValidity::ActiveValidControl` across ALL obligations—removing any
//!    existing `emit_label_permuted_out` file and writing `<stem>.infeasible_receipt.json`
//!    (`"deployable_manifest": false`) whenever any obligation produces `InconclusiveInert` or
//!    violates held-out `guard_activations`.

use half::bf16;
use portia_compiler::cartridge_compile::compile_category_v2_bundle;
use portia_compiler::concolic::label_permuted::{
    LabelPermutedControlReceipt, LabelPermutedValidity, TwinFamilyFitGroup,
};
use portia_compiler::discovery::sibling_cov::{
    GuardSideObservation, PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation,
    StrictPreDecisionPair,
};
use portia_compiler::ir::{
    CircuitDomainSpec, CircuitPlacementKind, Locus, LoweredCircuitPlan, Organ, PlanTopologyWitness,
    StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{l2_norm, StateMatrix};
use portia_compiler::solvers::conic::carrier::eval_deployed_bf16_swiglu_column;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::protocol::LayerHookPoint;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
    RmsNormWeightConvention,
};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const CFG_SHA: &str = "5555555555555555555555555555555555555555555555555555555555555555";
const TOK_SHA: &str = "6666666666666666666666666666666666666666666666666666666666666666";

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0_f64; d];
    v[idx] = 1.0;
    v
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

fn parse_manifest_or_nested(val: &Value) -> WireCartridgeManifestJson {
    if val.get("base_intermediate_size").is_some() {
        WireCartridgeManifestJson::from_json_str(&val.to_string())
            .expect("parse top-level WireCartridgeManifestJson")
    } else if let Some(inner) = val.get("manifest").or_else(|| val.get("cartridge")) {
        WireCartridgeManifestJson::from_json_str(&inner.to_string())
            .expect("parse nested WireCartridgeManifestJson")
    } else {
        panic!("expected WireCartridgeManifestJson at top-level or under `manifest`: {val}");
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
    assert!(
        val.get("permanent_static")
            .is_none_or(|v| v.as_object().is_some_and(serde_json::Map::is_empty)),
        "infeasible_receipt.json must never carry permanent_static weights"
    );
    assert!(
        val.get("native_slot_replacements").is_none(),
        "infeasible_receipt.json must never carry native_slot_replacements"
    );
    let rcpts_val = val
        .get("label_permuted_receipts")
        .cloned()
        .or_else(|| val.get("label_permuted_receipt").cloned().map(|r| json!([r])))
        .expect("expected label_permuted_receipts in infeasible_receipt.json");
    serde_json::from_value(rcpts_val).expect("deserialize Vec<LabelPermutedControlReceipt>")
}

fn mini_qwen_ckpt_with_dormant_slots(
    root: &Path,
    tag: &str,
    d: usize,
    m: usize,
    dormant_slots: &[usize],
) -> (PathBuf, [Value; 2]) {
    let ckpt_dir = root.join(format!("mini_qwen_{tag}"));
    std::fs::create_dir_all(&ckpt_dir).expect("create ckpt_dir");
    let n_layers = 2usize;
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

    let q_bf16 = |v: f64| bf16::from_f64(v).to_f64();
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
    let mut block_jsons: [Value; 2] = [Value::Null, Value::Null];

    for l in 0..n_layers {
        let mut wg = vec![vec![0.0_f64; d]; m];
        let mut wu = vec![vec![0.0_f64; d]; m];
        let mut wdc = vec![vec![0.0_f64; d]; m];
        for s in 0..m {
            if dormant_slots.contains(&s) {
                // Zero column in w_down guarantees exact 0.0 ablation delta across all calibration rows.
                wg[s][0] = q_bf16(2.0 + (s as f64) * 0.5);
                wu[s][0] = q_bf16(1.0);
            } else {
                wg[s][1] = q_bf16(4.0);
                wu[s][1] = q_bf16(2.0);
                wdc[s][4 + l] = q_bf16(2.0);
            }
        }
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
        raw_tensors.push((format!("{pfx}.self_attn.q_proj.weight"), vec![hq * hd, d], zeros_q.clone()));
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
        raw_tensors.push((format!("{pfx}.self_attn.o_proj.weight"), vec![d, hq * hd], zeros_q.clone()));

        let g_flat: Vec<f64> = wg.iter().flatten().copied().collect();
        let u_flat: Vec<f64> = wu.iter().flatten().copied().collect();
        let d_flat: Vec<f64> = wdr.iter().flatten().copied().collect();
        raw_tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], encode_bf16(&g_flat)));
        raw_tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], encode_bf16(&u_flat)));
        raw_tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], encode_bf16(&d_flat)));

        block_jsons[l] = json!({
            "layer_idx": l,
            "post_attn_norm_weight": norm_vec,
            "w_gate": wg,
            "w_up": wu,
            "w_down_cols": wdc,
            "w_down_raw": wdr,
            "max_allowed_ablation_delta_l2": 0.25,
        });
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

#[test]
fn held_out_guard_activations_never_refit_and_enforce_half_gate_floor() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = widened_plan(1, rot.clone());

    // `pos_e1` and `off_e1` have exact `0.0` projection along `e_9`.
    // Fit on `pos_e1` vs `off_e1` alone sets `w_gate ≈ (203/256) * e_1` (`w_gate[9] == 0.0`).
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
    let bg_e1: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            let mut r = vec![0.0_f64; d];
            r[1] = -136.0 - (i as f64) * 4.0;
            r
        })
        .collect();
    let pos0_off_e1: Vec<Vec<f64>> = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = -128.0;
        r
    }];
    let orth_guard_e9: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[9] = 4.0;
            r[15] = j;
            r
        })
        .collect();

    let mk_spec = |pos: &[Vec<f64>], guard: &[Vec<f64>]| -> Value {
        json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 1,
            "pos0_activations": pos0_off_e1,
            "pos0_is_off_state": true,
            "positive_activations": pos,
            "negative_activations": neg_e1,
            "background_activations": bg_e1,
            "guard_activations": guard,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "target_layer": 0,
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
            "control_seed": 20261126_u64,
        })
    };

    // 0. [refit-feasibility oracle]: Prove directly on the live solver that IF `orth_guard_e9`
    // WERE stacked onto `positive_activations` (`pos ∪ guard`), the diode WOULD solve cleanly
    // with `g >= 0.5` on `orth_guard_e9`.
    let mut pos_union_guard = pos_e1.clone();
    pos_union_guard.extend(orth_guard_e9.iter().cloned());
    let oracle_spec_path = tmp.path().join("oracle_pos_union_guard_spec.json");
    std::fs::write(
        &oracle_spec_path,
        serde_json::to_vec_pretty(&mk_spec(&pos_union_guard, &[])).unwrap(),
    )
    .unwrap();
    let oracle_bundle = compile_category_v2_bundle(
        &oracle_spec_path,
        false,
        &tmp.path().join("oracle_pos_union_guard_out.json"),
    )
    .expect("pos_e1 union orth_guard_e9 must be feasible when legitimately in positive_activations");
    let oracle_entry = &oracle_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    for gr in &orth_guard_e9 {
        let ev = oracle_entry.eval_gates_acts_and_delta_h(gr).unwrap();
        assert!(
            ev.pre_silu_gates[0] >= 0.5,
            "oracle union fit must achieve g >= 0.5 on orth_guard_e9, got {}",
            ev.pre_silu_gates[0]
        );
    }

    // 1. [control 1 — aligned guard sharing +4*e_1 plus orthogonal +4*e_9]:
    // Succeeds WITHOUT refitting on `guard_activations` (`w_gate[9] == 0.0`, `w_up[9] == 0.0`).
    let aligned_guard: Vec<Vec<f64>> = [-0.125_f64, 0.125]
        .into_iter()
        .map(|j| {
            let mut r = vec![0.0_f64; d];
            r[1] = 4.0;
            r[9] = 4.0;
            r[15] = j;
            r
        })
        .collect();
    let ctrl_spec_path = tmp.path().join("ctrl_aligned_guard_spec.json");
    let ctrl_out_path = tmp.path().join("ctrl_aligned_guard_out.json");
    std::fs::write(
        &ctrl_spec_path,
        serde_json::to_vec_pretty(&mk_spec(&pos_e1, &aligned_guard)).unwrap(),
    )
    .unwrap();
    let ctrl_bundle = compile_category_v2_bundle(&ctrl_spec_path, false, &ctrl_out_path)
        .expect("aligned guard sharing +e_1 must pass held-out validation without refit");
    assert!(ctrl_bundle.bisimulation_holds);
    let ctrl_entry = &ctrl_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    assert!(
        ctrl_entry.w_gate[0][9].abs() <= 1e-6 && ctrl_entry.w_up[0][9].abs() <= 1e-6,
        "held-out guard coordinate e_9 must never leak into trained weights: w_gate[9]={}, w_up[9]={}",
        ctrl_entry.w_gate[0][9],
        ctrl_entry.w_up[0][9]
    );
    for gr in &aligned_guard {
        let ev = ctrl_entry.eval_gates_acts_and_delta_h(gr).unwrap();
        assert!(ev.pre_silu_gates[0] >= 0.5);
    }

    // 2. [control 2 — above-threshold guard (+1.0*e_1 + 4.0*e_9 => g ≈ 0.79 >= 0.5)]:
    let above_half_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = 1.0;
        r[9] = 4.0;
        r
    }];
    let ctrl_half_path = tmp.path().join("ctrl_above_half_guard_spec.json");
    std::fs::write(
        &ctrl_half_path,
        serde_json::to_vec_pretty(&mk_spec(&pos_e1, &above_half_guard)).unwrap(),
    )
    .unwrap();
    let ctrl_half_bundle = compile_category_v2_bundle(
        &ctrl_half_path,
        false,
        &tmp.path().join("ctrl_above_half_guard_out.json"),
    )
    .expect("guard with g >= 0.5 without refit must pass");
    let ctrl_half_entry = &ctrl_half_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    assert!(ctrl_half_entry.w_gate[0][9].abs() <= 1e-6);

    // 3. [witness 1 — WidenedMlp orthogonal held-out guard_activations (`g == 0.0 < 0.5`)]:
    // Fit on `pos_e1` vs `off_e1` gets `g == 0.0` on `orth_guard_e9`, whereas secret refitting on
    // `pos_e1 ∪ orth_guard_e9` was proven feasible in Step 0. Must FAIL CLOSED!
    let wit_orth_path = tmp.path().join("wit_orth_guard_spec.json");
    let wit_orth_out = tmp.path().join("wit_orth_guard_out.json");
    std::fs::write(
        &wit_orth_path,
        serde_json::to_vec_pretty(&mk_spec(&pos_e1, &orth_guard_e9)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&wit_orth_path, false, &wit_orth_out).is_err(),
        "orthogonal held-out guard_activations (g == 0.0 < 0.5) MUST fail closed instead of refitting"
    );
    assert!(
        !wit_orth_out.exists(),
        "failed held-out guard compile must not write manifest"
    );

    // 4. [witness 2 — positive-yet-subthreshold held-out guard (`0.0 < g ≈ 0.20 < 0.5`)]:
    // Catches implementations that remove the refit block yet leave the post-fit audit at `g <= 0.0`.
    let sub_half_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = 0.25;
        r[9] = 4.0;
        r
    }];
    let wit_sub_path = tmp.path().join("wit_sub_half_guard_spec.json");
    let wit_sub_out = tmp.path().join("wit_sub_half_guard_out.json");
    std::fs::write(
        &wit_sub_path,
        serde_json::to_vec_pretty(&mk_spec(&pos_e1, &sub_half_guard)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&wit_sub_path, false, &wit_sub_out).is_err(),
        "held-out guard_activations with 0.0 < g < 0.5 must fail closed (req_min_pos = 0.5)"
    );
    assert!(!wit_sub_out.exists());

    // 5. [witness 3 — NativeSlotReplace orthogonal held-out guard_activations]:
    let (ckpt_dir, block_jsons) =
        mini_qwen_ckpt_with_dormant_slots(tmp.path(), "guard_native", d, m, &[6, 7]);
    let native_plan = LoweredCircuitPlan {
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
            ..qwen3_topo(2)
        }),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(rot),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };
    let mut native_wit_spec = mk_spec(&pos_e1, &orth_guard_e9);
    native_wit_spec["lowered_circuit_plan_v2"] = json!(native_plan);
    native_wit_spec["widened_slots"] = json!(0);
    native_wit_spec["native_mlp_blocks"] = json!([block_jsons[0]]);
    let native_wit_path = tmp.path().join("wit_native_orth_guard_spec.json");
    let native_wit_out = tmp.path().join("wit_native_orth_guard_out.json");
    std::fs::write(
        &native_wit_path,
        serde_json::to_vec_pretty(&native_wit_spec).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&native_wit_path, false, &native_wit_out).is_err(),
        "NativeSlotReplace with orthogonal held-out guard_activations must fail closed"
    );
    assert!(!native_wit_out.exists());
}

#[test]
fn dev_guard_sibling_pairs_stay_disjoint_from_diode_fit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = widened_plan(1, rot);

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

    // Two `CalibrationFit` sibling pairs varying only along `e_11` (leaving `e_4` readout untouched).
    let mk_cal_pair = |id: &str, nuis: f64| -> SiblingPairObservation {
        let mut post_p = vec![0.0_f64; d];
        post_p[4] = 2.0;
        post_p[11] = nuis;
        let mut post_n = vec![0.0_f64; d];
        post_n[4] = -2.0;
        post_n[11] = nuis;
        SiblingPairObservation {
            pair_id: id.to_string(),
            world_weight: 1.0,
            layer_idx: Some(0),
            hook_point: Some(LayerHookPoint::PreMlpNormalized),
            capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                offset: 1,
                positive: pos_e1[0].clone(),
                negative: neg_e1[0].clone(),
            }),
            post_means: Some(PostDivergenceMeanPair {
                positive: post_p,
                negative: post_n,
            }),
        }
    };

    let mk_dev_guard_pair = |pos_row: Vec<f64>| -> SiblingPairObservation {
        SiblingPairObservation {
            pair_id: "dev_guard_holdout".to_string(),
            world_weight: 1.0,
            layer_idx: Some(0),
            hook_point: Some(LayerHookPoint::PreMlpNormalized),
            capture: SiblingCapture::DevGuard {
                offset: Some(1),
                observations: GuardSideObservation::Both {
                    positive: pos_row,
                    negative: neg_e1[0].clone(),
                },
            },
            post_means: Some(PostDivergenceMeanPair {
                positive: unit_vec(d, 4),
                negative: vec![0.0_f64; d],
            }),
        }
    };

    let mk_spec = |dev_pos_row: Vec<f64>| -> Value {
        let pairs = vec![
            mk_cal_pair("cal_0", 3.0),
            mk_cal_pair("cal_1", -3.0),
            mk_dev_guard_pair(dev_pos_row),
        ];
        json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 1,
            "positive_activations": pos_e1,
            "negative_activations": neg_e1,
            "background_activations": bg_e1,
            "sibling_pairs": pairs,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "target_layer": 0,
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
        })
    };

    // 1. [control]: `DevGuard` `pre_divergence_pos_row` shares `+4.0*e_1` (plus unseen `+4.0*e_9`).
    let mut aligned_dev_row = vec![0.0_f64; d];
    aligned_dev_row[1] = 4.0;
    aligned_dev_row[9] = 4.0;
    let ctrl_path = tmp.path().join("dev_guard_ctrl_spec.json");
    std::fs::write(
        &ctrl_path,
        serde_json::to_vec_pretty(&mk_spec(aligned_dev_row)).unwrap(),
    )
    .unwrap();
    let ctrl_bundle =
        compile_category_v2_bundle(&ctrl_path, false, &tmp.path().join("dev_guard_ctrl_out.json"))
            .expect("DevGuard row aligned along +e_1 must succeed without refitting");
    let ctrl_entry = &ctrl_bundle.manifest.permanent_static[&LayerIndex::new(0)][0];
    assert!(
        ctrl_entry.w_gate[0][9].abs() <= 1e-6 && ctrl_entry.w_up[0][9].abs() <= 1e-6,
        "DevGuard pre_divergence_pos_row must stay 100% held-out from diode training"
    );

    // Each held-out sign must independently reach its corresponding guard audit.
    for (good_side, missing_side, rejected_row) in [
        (
            "pre_divergence_pos_row",
            "pre_divergence_neg_row",
            neg_e1[0].clone(),
        ),
        (
            "pre_divergence_neg_row",
            "pre_divergence_pos_row",
            pos_e1[0].clone(),
        ),
    ] {
        let mut one_side = mk_spec(pos_e1[0].clone());
        let guard = &mut one_side["sibling_pairs"][2];
        guard[missing_side] = Value::Null;
        guard["k_div"] = Value::Null;
        let path = tmp.path().join(format!("guard_{good_side}.json"));
        let out = tmp.path().join(format!("compiled_{good_side}.json"));
        std::fs::write(&path, serde_json::to_vec(&one_side).unwrap()).unwrap();
        compile_category_v2_bundle(&path, false, &out).expect("aligned one-sided guard");
        one_side["sibling_pairs"][2][good_side] = json!(rejected_row);
        std::fs::write(&path, serde_json::to_vec(&one_side).unwrap()).unwrap();
        let rejected_out = tmp.path().join(format!("rejected_{good_side}.json"));
        assert!(
            compile_category_v2_bundle(&path, false, &rejected_out).is_err(),
            "{good_side}"
        );
        assert!(!rejected_out.exists());
    }

    // 2. [witness A]: Orthogonal `DevGuard` `pre_divergence_pos_row` (`+4.0*e_9`, `g == 0.0 < 0.5`)
    // MUST fail closed instead of refitting on `DevGuard`!
    let mut orth_dev_row = vec![0.0_f64; d];
    orth_dev_row[9] = 4.0;
    let wit_orth_path = tmp.path().join("dev_guard_wit_orth_spec.json");
    let wit_orth_out = tmp.path().join("dev_guard_wit_orth_out.json");
    std::fs::write(
        &wit_orth_path,
        serde_json::to_vec_pretty(&mk_spec(orth_dev_row)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&wit_orth_path, false, &wit_orth_out).is_err(),
        "orthogonal DevGuard pre_divergence_pos_row must fail closed without refitting"
    );
    assert!(!wit_orth_out.exists());

    // 3. [witness B]: Subthreshold `DevGuard` `pre_divergence_pos_row` (`+0.25*e_1 + 4.0*e_9`, `0.0 < g < 0.5`).
    let mut sub_dev_row = vec![0.0_f64; d];
    sub_dev_row[1] = 0.25;
    sub_dev_row[9] = 4.0;
    let wit_sub_path = tmp.path().join("dev_guard_wit_sub_spec.json");
    let wit_sub_out = tmp.path().join("dev_guard_wit_sub_out.json");
    std::fs::write(
        &wit_sub_path,
        serde_json::to_vec_pretty(&mk_spec(sub_dev_row)).unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&wit_sub_path, false, &wit_sub_out).is_err(),
        "subthreshold DevGuard pre_divergence_pos_row (0.0 < g < 0.5) must fail closed"
    );
    assert!(!wit_sub_out.exists());
}

#[test]
fn label_permuted_shares_background_pos0_and_guard_constraints() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 8),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = widened_plan(1, rot);

    // Construct an `O(d)`-isometric 2-family stratum (`T_k: e_{2+k} -> -e_{2+k}`):
    // Every twin row carries `-24*e_1 - 8*e_6 - 8*e_7` while `bg` sits along `+64*e_6` and
    // off-state `pos0` sits along `+64*e_7`.
    // - If `bg` (`+e_6`) or off-`pos0` (`+e_7`) is omitted from `perm_neg`, minimum-norm QP
    //   sets `w_6 > 0` / `w_7 > 0` (`g > +25` on `bg` / `pos0`, massive SwiGLU leak!).
    // - When `bg` and off-`pos0` are shared into `perm_neg`, `T_k` preserves all constraints
    //   isometrically (`edit_norm_ratio == 1.0`, `fit_firing_ratio == 1.0`, `ActiveValidControl`)
    //   and enforces exact `bf16` zero (`g <= -100`, `delta_h == 0`) on `bg` and off-`pos0`.
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut twin_groups = Vec::new();
    for (k, fam_id) in ["fam_iso_0", "fam_iso_1"].iter().enumerate() {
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
            stratum_key: "discourse:iso".to_string(),
            target_arm_states: StateMatrix::from_rows("t_iso", &t_rows).expect("t_iso"),
            lookalike_arm_states: StateMatrix::from_rows("l_iso", &l_rows).expect("l_iso"),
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
    // Guard aligned along `-16*e_6` (`g >= 0.5` and `u > 0` on BOTH real and permuted without refit).
    let shared_ok_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[6] = -16.0;
        r
    }];

    // 1. [control A — off-state `bg` (`+e_6`), off-state `pos0` (`+e_7`), and compatible `guard`]:
    let ctrl_lp_out = tmp.path().join("iso_ctrl_lp.json");
    let ctrl_act_out = tmp.path().join("iso_ctrl_act.json");
    let base_spec = json!({
        "lowered_circuit_plan_v2": plan,
        "model_family": "Qwen/Qwen3-4B-Base",
        "base_intermediate_size": m,
        "widened_slots": 1,
        "pos0_activations": pos0_off_e7,
        "pos0_is_off_state": true,
        "positive_activations": pos,
        "negative_activations": neg,
        "background_activations": bg_e6,
        "guard_activations": shared_ok_guard,
        "twin_family_groups": twin_groups,
        "protected_subspace_rows": [unit_vec(d, 0)],
        "norm_weight": vec![1.0_f64; d],
        "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
        "target_layer": 0,
        "target_readout_vector": unit_vec(d, 8),
        "write_scale": 0.25,
        "emit_label_permuted_out": ctrl_lp_out,
        "control_seed": 20261126_u64,
    });
    let ctrl_spec_path = tmp.path().join("iso_ctrl_spec.json");
    std::fs::write(&ctrl_spec_path, serde_json::to_vec_pretty(&base_spec).unwrap()).unwrap();

    let ctrl_bundle = compile_category_v2_bundle(&ctrl_spec_path, false, &ctrl_act_out)
        .expect("compile isometric active + label_permuted bundle");
    assert_eq!(
        ctrl_bundle.label_permuted_out_json.as_deref(),
        Some(ctrl_lp_out.as_path()),
        "valid ActiveValidControl label_permuted must emit manifest"
    );
    let lp_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&ctrl_lp_out).unwrap()).unwrap();
    let lp_rcpt: LabelPermutedControlReceipt =
        serde_json::from_value(lp_val["label_permuted_receipt"].clone())
            .expect("deserialize label_permuted_receipt");
    assert_eq!(lp_rcpt.validity, LabelPermutedValidity::ActiveValidControl);

    let lp_manifest = parse_manifest_or_nested(&lp_val);
    let lp_entry = &lp_manifest.permanent_static[&LayerIndex::new(0)][0];
    let lp_wg_bf16: Vec<bf16> = lp_entry.w_gate[0].iter().map(|&v| bf16::from_f32(v)).collect();
    let lp_wu_bf16: Vec<bf16> = lp_entry.w_up[0].iter().map(|&v| bf16::from_f32(v)).collect();
    let lp_wd_bf16: Vec<bf16> = lp_entry.w_down.iter().map(|r| bf16::from_f32(r[0])).collect();

    let bg_mat = StateMatrix::from_rows("bg_e6", &bg_e6).expect("bg_e6");
    let (bg_bf16_leak, bg_zero_frac, bg_max_gate) =
        eval_deployed_bf16_swiglu_column(&bg_mat, &lp_wg_bf16, &lp_wu_bf16, &lp_wd_bf16)
            .expect("eval_deployed_bf16_swiglu_column on bg_e6");
    assert!(
        bg_bf16_leak == 0.0 && (bg_zero_frac - 1.0).abs() <= 1e-12 && bg_max_gate <= -100.0,
        "deployed bf16 label_permuted must be exact 0.0 on background_activations (+e_6): leak={bg_bf16_leak}, zero_frac={bg_zero_frac}, max_gate={bg_max_gate}"
    );
    for bg_row in &bg_e6 {
        let ev = lp_entry
            .eval_gates_acts_and_delta_h(bg_row)
            .expect("eval label_permuted on background_activations");
        assert!(
            ev.pre_silu_gates[0] <= -100.0 && l2_norm(&ev.delta_h) <= 1e-12,
            "label_permuted manifest MUST silence background_activations (+e_6): got gate={}, leak_l2={}",
            ev.pre_silu_gates[0],
            l2_norm(&ev.delta_h)
        );
    }

    let p0_off_mat = StateMatrix::from_rows("pos0_off_e7", &pos0_off_e7).expect("pos0_off_e7");
    let (p0_bf16_leak, p0_zero_frac, p0_max_gate) =
        eval_deployed_bf16_swiglu_column(&p0_off_mat, &lp_wg_bf16, &lp_wu_bf16, &lp_wd_bf16)
            .expect("eval_deployed_bf16_swiglu_column on pos0_off_e7");
    assert!(
        p0_bf16_leak == 0.0 && (p0_zero_frac - 1.0).abs() <= 1e-12 && p0_max_gate <= -100.0,
        "deployed bf16 label_permuted must be exact 0.0 on off-state pos0_activations (+e_7): leak={p0_bf16_leak}, zero_frac={p0_zero_frac}, max_gate={p0_max_gate}"
    );
    for p0_row in &pos0_off_e7 {
        let ev = lp_entry
            .eval_gates_acts_and_delta_h(p0_row)
            .expect("eval label_permuted on off-state pos0_activations");
        assert!(
            ev.pre_silu_gates[0] <= -100.0 && l2_norm(&ev.delta_h) <= 1e-12,
            "label_permuted manifest MUST silence off-state pos0_activations (+e_7): got gate={}, leak_l2={}",
            ev.pre_silu_gates[0],
            l2_norm(&ev.delta_h)
        );
    }
    for gr in &shared_ok_guard {
        let ev = lp_entry.eval_gates_acts_and_delta_h(gr).unwrap();
        assert!(ev.pre_silu_gates[0] >= 0.5);
    }

    // 2. [control B — on-state `pos0_activations` (`pos0_is_off_state == false`, along `+32*e_10`)]:
    // `e_10` is orthogonal to `twin_family_groups`, so `label_permuted` fires `g >= 0.5` on `pos0`
    // ONLY when `pos0_opt_mat` is genuinely forwarded into the permuted solve.
    let on_pos0_e10 = vec![{
        let mut r = vec![0.0_f64; d];
        r[10] = 32.0;
        r
    }];
    let on_pos0_lp_out = tmp.path().join("iso_on_pos0_lp.json");
    let mut on_pos0_spec = base_spec.clone();
    on_pos0_spec["pos0_is_off_state"] = json!(false);
    on_pos0_spec["pos0_activations"] = json!(on_pos0_e10);
    on_pos0_spec["emit_label_permuted_out"] = json!(on_pos0_lp_out);
    let on_pos0_spec_path = tmp.path().join("iso_on_pos0_spec.json");
    std::fs::write(
        &on_pos0_spec_path,
        serde_json::to_vec_pretty(&on_pos0_spec).unwrap(),
    )
    .unwrap();
    let on_pos0_bundle = compile_category_v2_bundle(
        &on_pos0_spec_path,
        false,
        &tmp.path().join("iso_on_pos0_act.json"),
    )
    .expect("compile with on-state pos0_activations");
    assert_eq!(
        on_pos0_bundle.label_permuted_out_json.as_deref(),
        Some(on_pos0_lp_out.as_path())
    );
    let on_pos0_lp_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&on_pos0_lp_out).unwrap()).unwrap();
    let on_pos0_lp_manifest = parse_manifest_or_nested(&on_pos0_lp_val);
    let on_pos0_lp_entry = &on_pos0_lp_manifest.permanent_static[&LayerIndex::new(0)][0];
    let ev_p0 = on_pos0_lp_entry
        .eval_gates_acts_and_delta_h(&on_pos0_e10[0])
        .unwrap();
    assert!(
        ev_p0.pre_silu_gates[0] >= 0.5 && l2_norm(&ev_p0.delta_h) > 1e-6,
        "label_permuted must include on-state pos0_activations (pos0_is_off_state=false): got gate={}",
        ev_p0.pre_silu_gates[0]
    );

    // 3. [witness — guard-violating `label_permuted`]:
    // `guard_row = +20*e_2 + 20*e_3 - 4*e_1 + 4*e_9`:
    // - On the active arm (`w_2 == w_3 > 0`), `guard_row · w_gate > +30 >= 0.5` and `u > 0` (passes!).
    // - On ANY 50% family reversal (`w_2 + w_3 == 0`), `20*(w_2 + w_3) == 0` so `guard_row · w_gate < 0`
    //   without refit, while `+4*e_9` would allow a secret refit if refitting had not been removed!
    // Must NOT publish `guard_viol_lp.json` (even if a stale file existed beforehand) and MUST write
    // `guard_viol_lp.infeasible_receipt.json` with `deployable_manifest == false`.
    let asym_guard = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = -4.0;
        r[2] = 20.0;
        r[3] = 20.0;
        r[9] = 4.0;
        r
    }];
    let guard_viol_lp_out = tmp.path().join("guard_viol_lp.json");
    let guard_viol_rcpt_path = tmp.path().join("guard_viol_lp.infeasible_receipt.json");
    std::fs::write(&guard_viol_lp_out, b"{\"stale\":true}").expect("seed stale lpo file");

    let mut guard_viol_spec = base_spec;
    guard_viol_spec["guard_activations"] = json!(asym_guard);
    guard_viol_spec["emit_label_permuted_out"] = json!(guard_viol_lp_out);
    let guard_viol_spec_path = tmp.path().join("guard_viol_spec.json");
    let guard_viol_act_out = tmp.path().join("guard_viol_act.json");
    std::fs::write(
        &guard_viol_spec_path,
        serde_json::to_vec_pretty(&guard_viol_spec).unwrap(),
    )
    .unwrap();

    let guard_viol_bundle =
        compile_category_v2_bundle(&guard_viol_spec_path, false, &guard_viol_act_out)
            .expect("active arm passes asym_guard while label_permuted fails closed to receipt");
    assert!(guard_viol_act_out.is_file());
    assert!(guard_viol_bundle.bisimulation_holds);
    assert!(
        guard_viol_bundle.label_permuted_out_json.is_none(),
        "guard-violating label_permuted must set label_permuted_out_json = None"
    );
    let viol_rcpts = assert_infeasible_lp_receipt(&guard_viol_lp_out, &guard_viol_rcpt_path);
    assert_eq!(viol_rcpts.len(), 1);
    assert_eq!(
        viol_rcpts[0].validity,
        LabelPermutedValidity::InconclusiveInfeasible
    );
}

#[test]
fn label_permuted_inconclusive_inert_writes_infeasible_receipt_and_never_publishes_manifest() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;

    // Construct a 2-family stratum where:
    // - On the REAL labels, both families separate cleanly along `e_1` (`+4*e_1` vs `-128*e_1`),
    //   yielding tiny `real_edit_frob ≈ 1.3`.
    // - On ANY 50% family reversal, `e_1` cancels across the swapped pair while the per-family
    //   orthogonal coordinates `±1.0*e_{2+k}` remain linearly separable (`ps_opt == Some(slot)`!)
    //   yet by Cauchy-Schwarz require `||w_gate_perm||_2 >= 72.0` (`edit_norm_ratio > 2.0`),
    //   forcing `LabelPermutedValidity::InconclusiveInert`!
    let mut inert_pos = Vec::new();
    let mut inert_neg = Vec::new();
    let mut inert_groups = Vec::new();
    for (k, fam_id) in ["fam_inert_0", "fam_inert_1"].iter().enumerate() {
        let mut t_rows = Vec::new();
        let mut l_rows = Vec::new();
        for jitter in [-0.0625_f64, 0.0625] {
            let mut tr = vec![0.0_f64; d];
            tr[1] = 4.0;
            tr[2 + k] = 1.0;
            tr[14] = jitter;
            t_rows.push(tr.clone());
            inert_pos.push(tr);

            let mut lr = vec![0.0_f64; d];
            lr[1] = -128.0;
            lr[2 + k] = -1.0;
            lr[14] = jitter;
            l_rows.push(lr.clone());
            inert_neg.push(lr);
        }
        inert_groups.push(TwinFamilyFitGroup {
            family_id: (*fam_id).to_string(),
            stratum_key: "discourse:inert".to_string(),
            target_arm_states: StateMatrix::from_rows("t_inert", &t_rows).expect("t_inert"),
            lookalike_arm_states: StateMatrix::from_rows("l_inert", &l_rows).expect("l_inert"),
        });
    }
    let inert_bg = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = -136.0;
        r
    }];

    // 1. [witness A — Single-obligation WidenedMlp producing `InconclusiveInert`]:
    let single_rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let single_plan = widened_plan(1, single_rot);
    let single_lp_out = tmp.path().join("inert_single_lp.json");
    let single_rcpt_path = tmp.path().join("inert_single_lp.infeasible_receipt.json");
    std::fs::write(&single_lp_out, b"{\"stale\":true}").expect("seed stale single_lp_out");

    let single_spec = json!({
        "lowered_circuit_plan_v2": single_plan,
        "model_family": "Qwen/Qwen3-4B-Base",
        "base_intermediate_size": m,
        "widened_slots": 1,
        "positive_activations": inert_pos,
        "negative_activations": inert_neg,
        "background_activations": inert_bg,
        "twin_family_groups": inert_groups,
        "protected_subspace_rows": [unit_vec(d, 0)],
        "norm_weight": vec![1.0_f64; d],
        "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
        "target_layer": 0,
        "target_readout_vector": unit_vec(d, 4),
        "write_scale": 0.25,
        "emit_label_permuted_out": single_lp_out,
        "control_seed": 20261126_u64,
    });
    let single_spec_path = tmp.path().join("inert_single_spec.json");
    let single_act_out = tmp.path().join("inert_single_act.json");
    std::fs::write(
        &single_spec_path,
        serde_json::to_vec_pretty(&single_spec).unwrap(),
    )
    .unwrap();

    let single_bundle = compile_category_v2_bundle(&single_spec_path, false, &single_act_out)
        .expect("active compile succeeds while InconclusiveInert label_permuted writes receipt");
    assert!(single_act_out.is_file());
    assert!(
        single_bundle.label_permuted_out_json.is_none(),
        "InconclusiveInert control MUST NOT return Some(label_permuted_out_json)"
    );
    let single_rcpts = assert_infeasible_lp_receipt(&single_lp_out, &single_rcpt_path);
    assert_eq!(single_rcpts.len(), 1);
    assert_eq!(
        single_rcpts[0].validity,
        LabelPermutedValidity::InconclusiveInert,
        "expected feasible-yet-norm-exploded permuted fit to classify as InconclusiveInert: {:?}",
        single_rcpts[0]
    );
    assert!(single_rcpts[0].edit_norm_ratio_perm_over_real > 2.0);

    // 2. [witness B — 2-obligation (`ob_0` ActiveValidControl + `ob_1` InconclusiveInert) across
    // both `WidenedMlp` and `NativeSlotReplace`]:
    // Catches implementations that inspect only `lp_rcpts[0]` instead of ALL obligations.
    let mut valid_pos = Vec::new();
    let mut valid_neg = Vec::new();
    let mut all_groups = Vec::new();
    for (k, fam_id) in ["fam_valid_0", "fam_valid_1"].iter().enumerate() {
        let mut tr = vec![0.0_f64; d];
        tr[1] = -24.0;
        tr[5 + k] = 40.0;
        tr[8] = -8.0;
        valid_pos.push(tr.clone());

        let mut lr = vec![0.0_f64; d];
        lr[1] = -24.0;
        lr[5 + k] = -40.0;
        lr[8] = -8.0;
        valid_neg.push(lr.clone());

        all_groups.push(TwinFamilyFitGroup {
            family_id: (*fam_id).to_string(),
            stratum_key: "discourse:valid".to_string(),
            target_arm_states: StateMatrix::from_rows("t_val", &[tr]).expect("t_val"),
            lookalike_arm_states: StateMatrix::from_rows("l_val", &[lr]).expect("l_val"),
        });
    }
    all_groups.extend(inert_groups);
    let valid_bg = vec![{
        let mut r = vec![0.0_f64; d];
        r[8] = 64.0;
        r
    }];

    let c0 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let c1 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: unit_vec(d, 9),
        angle: ChordalAngleRad::new(0.25),
    });
    let (ckpt_dir, block_jsons) =
        mini_qwen_ckpt_with_dormant_slots(tmp.path(), "inert_2ob", d, m, &[6, 7]);

    for (tag, placement, ws, native_opt) in [
        (
            "widened_2ob",
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            1usize,
            None,
        ),
        (
            "native_2ob",
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::NativeSlotReplace,
            },
            0usize,
            Some(block_jsons),
        ),
    ] {
        let two_plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement,
            topology: Some(PlanTopologyWitness {
                compatibility: compute_snapshot_compatibility_key(
                    &ckpt_dir,
                    Some("Qwen/Qwen3-4B-Base"),
                    ComputeDtype::Bfloat16,
                    None,
                )
                .expect("ckpt compat"),
                tie_word_embeddings: true,
                ..qwen3_topo(2)
            }),
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: Some(c0.clone().and(c1.clone())),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };

        let lp_out = tmp.path().join(format!("{tag}_lp.json"));
        let rcpt_path = tmp.path().join(format!("{tag}_lp.infeasible_receipt.json"));
        std::fs::write(&lp_out, b"{\"stale\":true}").expect("seed stale 2ob lp_out");

        let mut two_spec = json!({
            "lowered_circuit_plan_v2": two_plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": ws,
            "twin_family_groups": all_groups,
            "protected_subspace_rows": [unit_vec(d, 0)],
            "norm_weight": vec![1.0_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "emit_label_permuted_out": lp_out,
            "control_seed": 20261126_u64,
            "slot_obligations": [
                {
                    "obligation_id": "ob_0_valid",
                    "layer_idx": 0,
                    "stratum": "discourse:valid",
                    "positive_activations": valid_pos,
                    "negative_activations": valid_neg,
                    "background_activations": valid_bg,
                    "target_readout_vector": unit_vec(d, 4),
                    "write_scale": 0.25,
                    "require_exact_bf16_zero": true,
                },
                {
                    "obligation_id": "ob_1_inert",
                    "layer_idx": 1,
                    "stratum": "discourse:inert",
                    "positive_activations": inert_pos,
                    "negative_activations": inert_neg,
                    "background_activations": inert_bg,
                    "target_readout_vector": unit_vec(d, 9),
                    "write_scale": 0.25,
                    "require_exact_bf16_zero": true,
                }
            ]
        });
        if let Some(nb) = native_opt {
            two_spec["native_mlp_blocks"] = json!(nb);
        }

        let spec_path = tmp.path().join(format!("{tag}_spec.json"));
        let act_out = tmp.path().join(format!("{tag}_act.json"));
        std::fs::write(&spec_path, serde_json::to_vec_pretty(&two_spec).unwrap()).unwrap();

        let bundle = compile_category_v2_bundle(&spec_path, false, &act_out)
            .unwrap_or_else(|e| panic!("{tag}: active 2-ob compile failed: {e:#}"));
        assert!(act_out.is_file());
        assert!(
            bundle.label_permuted_out_json.is_none(),
            "{tag}: 2-ob compile with ob_1 InconclusiveInert must set label_permuted_out_json = None"
        );
        let rcpts = assert_infeasible_lp_receipt(&lp_out, &rcpt_path);
        assert_eq!(rcpts.len(), 2, "{tag}: expected 2 per-obligation receipts");
        assert_eq!(rcpts[0].validity, LabelPermutedValidity::ActiveValidControl);
        assert_eq!(rcpts[1].validity, LabelPermutedValidity::InconclusiveInert);
    }
}
