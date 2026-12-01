//! End-to-end non-mocked integration suite for Brick `2C2` (`wsm_e2e_category_compile_and_export_suite`):
//! - `cartridge_compile::category_v2::{is_category_v2_compile_input, compile_category_v2_bundle}`:
//!   `LoweredCircuitPlan` (`portia-circuit-plan-v2`) validation guards, `.safetensors` activation
//!   sidecar hydration + `SidecarBindingReceipt` tamper detection, `sibling_cov` nuisance
//!   conditioning, `Qwen3` (`DirectWeight`) vs `Qwen3.5` (`OnePlusOffset`) `norm_weight` scaling,
//!   `-100.0` exact `bf16` zero SwiGLU diodes, and emitted `sham_c1`, `label_permuted`, and
//!   `slot_ablation` control artifacts.
//! - `concolic::sham_c1` & `NativeSlotReplace`: additive `W_0 + DeltaW_sham` native-slot sham
//!   construction preserving base `W_0` coordinates in `Q_prot` with matched `||DeltaW||_2` and
//!   true active-delta orthogonality `|cos(DeltaW_sham, DeltaW_active)|`.
//! - `export_safetensors`: manifest-driven `--native-slot-replace` export directly from emitted
//!   JSON (`widened_slots == 0`, empty `options.native_slot_edits`, `vocab_patches: []`,
//!   `tensor_byte_delta == 0`, Qwen3 FIM rows `151659..=151664` preserved bit-exact) and strict
//!   `ZeroWidenIdentity` rejection of `vocab_patches` and `projected_dense_edits`.

#[path = "../checkpoint/qwen3_tokenizer.rs"]
mod qwen3_tokenizer;

use half::bf16;
use portia_compiler::cartridge_compile::{
    compile_category_v2_bundle, is_category_v2_compile_input,
};
use portia_compiler::concolic::label_permuted::TwinFamilyFitGroup;
use portia_compiler::discovery::sibling_cov::{
    PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation, StrictPreDecisionPair,
};
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
    ExportSafetensorsOptions, ProjectedDenseEditSpec, QwenExportPlacement,
};
use portia_compiler::ir::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind, HostSpan, Locus,
    LoweredCircuitPlan, Organ, PlanTopologyWitness, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{
    dot_f64, l2_norm, silu_f64, subspace::OrthonormalSubspace, write_f64_row_matrices_sidecar,
    StateMatrix,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
    RmsNormWeightConvention,
};
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use safetensors_surgeon::DenseDeltaSource2D;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

const CFG_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const TOK_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";

#[derive(Debug, Clone, Deserialize)]
struct NativeSlotReplaceEntryDto {
    layer_index: usize,
    slot_indices: Vec<usize>,
    gate_rows: Vec<f32>,
    up_rows: Vec<f32>,
    down_cols: Vec<f32>,
}

struct CategoryFixtureData {
    pos0: Vec<Vec<f64>>,
    pos: Vec<Vec<f64>>,
    neg: Vec<Vec<f64>>,
    bg: Vec<Vec<f64>>,
    guard: Vec<Vec<f64>>,
    protected_rows: Vec<Vec<f64>>,
    twin_groups: Vec<TwinFamilyFitGroup>,
    sibling_pairs: Vec<SiblingPairObservation>,
}

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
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

fn qwen35_topo(num_layers: usize) -> PlanTopologyWitness {
    let kinds = (0..num_layers)
        .map(|l| {
            if l % 4 == 3 {
                LayerAttentionKind::FullGqa
            } else {
                LayerAttentionKind::GatedDeltaNet
            }
        })
        .collect();
    PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B-Base",
            CFG_SHA,
            TOK_SHA,
            ComputeDtype::Bfloat16,
            None,
        )
        .expect("valid Qwen3.5 compatibility key"),
        rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
        query_layout: QueryLayout::InterleavedOutputGate,
        layer_attention_kinds: kinds,
        tie_word_embeddings: true,
        passthrough_rotary_dim: 4,
    }
}

/// Build a 16-D synthetic category dataset where:
/// - `e_0` is protected (`protected_rows`),
/// - `e_1 = +15.0` on `pos`, `neg`, `pos0`, `guard` (and `-15.0` on `bg`), keeping native dormant
///   slots with `w_gate = [6.0, -4.0, 0, ...]` at `w_gate . x = -60.0` (`SiLU` underflow),
/// - `e_2 = +12.0` on `pos` vs `-12.0` on `neg` and `-14.0` on `pos0`, giving clean `bf16` `-100`
///   separation when `pos0_is_off_state == true`,
/// - Each of the 4 twin families across 2 strata carries an orthogonal family axis `6 + 2*k` so
///   50%-reversed `label_permuted` fits remain linearly separable (`ActiveValidControl`),
/// - `sibling_pairs` inject strong midpoint nuisance variance along `e_5` while keeping `e_4` clean.
fn build_category_fixture_data(d: usize) -> CategoryFixtureData {
    assert!(d >= 16);
    let protected_rows = vec![unit_vec(d, 0)];
    let strata = [
        ("fam_a1", "discourse:alpha"),
        ("fam_a2", "discourse:alpha"),
        ("fam_b1", "discourse:beta"),
        ("fam_b2", "discourse:beta"),
    ];
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut twin_groups = Vec::new();

    for (k, (fam_id, stratum_key)) in strata.iter().enumerate() {
        let mut t_rows = Vec::new();
        let mut l_rows = Vec::new();
        for r in 0..2 {
            let mut tr = vec![0.0; d];
            tr[1] = 15.0;
            tr[2] = 12.0;
            tr[6 + 2 * k] = 10.0;
            tr[14 + r] = 0.25;
            t_rows.push(tr.clone());
            pos.push(tr);

            let mut lr = vec![0.0; d];
            lr[1] = 15.0;
            lr[2] = -12.0;
            lr[6 + 2 * k] = -10.0;
            lr[14 + r] = 0.25;
            l_rows.push(lr.clone());
            neg.push(lr);
        }
        twin_groups.push(TwinFamilyFitGroup {
            family_id: (*fam_id).to_string(),
            stratum_key: (*stratum_key).to_string(),
            target_arm_states: StateMatrix::from_rows("target_arm", &t_rows).expect("target_arm"),
            lookalike_arm_states: StateMatrix::from_rows("lookalike_arm", &l_rows)
                .expect("lookalike_arm"),
        });
    }

    let bg: Vec<Vec<f64>> = (0..4)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = -15.0;
            row[2] = -10.0 - (r as f64);
            row[7 + r] = 0.5;
            row
        })
        .collect();

    let pos0: Vec<Vec<f64>> = (0..2)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = 15.0;
            row[2] = -14.0 - (r as f64);
            row
        })
        .collect();

    let guard: Vec<Vec<f64>> = (0..2)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = 15.0;
            row[2] = 12.0;
            row[14 + r] = 0.125;
            row
        })
        .collect();

    let sibling_pairs: Vec<SiblingPairObservation> = [24.0_f64, -24.0, 12.0]
        .into_iter()
        .enumerate()
        .map(|(i, nuis)| {
            let mut pre_pos = vec![0.0; d];
            pre_pos[1] = 15.0;
            pre_pos[2] = 12.0;
            pre_pos[6 + i] = 4.0;
            let mut pre_neg = vec![0.0; d];
            pre_neg[1] = 15.0;
            pre_neg[2] = -12.0;
            pre_neg[6 + i] = -4.0;

            let mut post_pos = vec![0.0; d];
            post_pos[4] = 2.0;
            post_pos[5] = nuis;
            let mut post_neg = vec![0.0; d];
            post_neg[4] = -2.0;
            post_neg[5] = nuis;

            SiblingPairObservation {
                pair_id: format!("sib_{i}"),
                world_weight: 1.0 + (i as f64) * 0.5,
                layer_idx: None,
                hook_point: None,
                capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                    offset: 1,
                    positive: pre_pos,
                    negative: pre_neg,
                }),
                post_means: Some(PostDivergenceMeanPair {
                    positive: post_pos,
                    negative: post_neg,
                }),
            }
        })
        .collect();

    CategoryFixtureData {
        pos0,
        pos,
        neg,
        bg,
        guard,
        protected_rows,
        twin_groups,
        sibling_pairs,
    }
}

/// Build a real 2-layer `Qwen3` (`model_type = "qwen3"`, tied embeddings, Qwen3 tool & FIM tokens
/// `151643..=151666`) `.safetensors` checkpoint directory on disk and return
/// `(ckpt_dir, layer1_native_mlp_spec_json, layer1_w_gate, layer1_w_up, layer1_w_down_cols)`.
#[allow(clippy::type_complexity)]
fn build_qwen3_ckpt(
    root: &Path,
    d: usize,
    m: usize,
    all_slots_active: bool,
    max_allowed_ablation_delta_l2: f64,
) -> (
    PathBuf,
    Value,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
) {
    let ckpt_dir = root.join(if all_slots_active {
        "qwen3_ckpt_all_active"
    } else {
        "qwen3_ckpt_dormant_tail"
    });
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

    qwen3_tokenizer::write(&ckpt_dir);

    let q_bf16 = |v: f64| bf16::from_f64(v).to_f64();
    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
            .collect()
    };

    let mut embed_bytes = vec![0u8; vocab * d * 2];
    for r in 0..64usize {
        let row = encode_bf16(&(0..d).map(|c| ((r + c + 1) as f64) * 0.03125).collect::<Vec<_>>());
        embed_bytes[r * d * 2..(r + 1) * d * 2].copy_from_slice(&row);
    }
    let tc_open = encode_bf16(&vec![0.125; d]);
    let tc_rest = encode_bf16(&vec![-0.25; d]);
    embed_bytes[151_657 * d * 2..151_658 * d * 2].copy_from_slice(&tc_open);
    for id in [151_658usize, 151_665, 151_666] {
        embed_bytes[id * d * 2..(id + 1) * d * 2].copy_from_slice(&tc_rest);
    }
    for fim_id in 151_659usize..=151_664 {
        let fim_row = encode_bf16(&vec![(fim_id - 151_658) as f64 * 0.125; d]);
        embed_bytes[fim_id * d * 2..(fim_id + 1) * d * 2].copy_from_slice(&fim_row);
    }

    let det = |len: usize, seed: usize| -> Vec<u8> {
        let vals: Vec<f64> = (0..len)
            .map(|i| ((((i * 13 + seed * 29 + 3) % 41) as f64) - 20.0) * 0.03125)
            .collect();
        encode_bf16(&vals)
    };
    let post_norm_vec: Vec<f64> = vec![q_bf16(0.75); d];
    let norm_d = encode_bf16(&post_norm_vec);
    let norm_hd = encode_bf16(&vec![1.0; hd]);

    let mut l1_w_gate = vec![vec![0.0_f64; d]; m];
    let mut l1_w_up = vec![vec![0.0_f64; d]; m];
    let mut l1_w_down_cols = vec![vec![0.0_f64; d]; m];
    for s in 0..m {
        if all_slots_active || s < m.saturating_sub(2) {
            // Active native slots: strong positive firing on calibration `x[1] = +15.0`.
            l1_w_gate[s][1] = q_bf16(4.0);
            l1_w_up[s][1] = q_bf16(2.0);
            l1_w_down_cols[s][4] = q_bf16(1.5);
        } else {
            // Dormant tail slots (`m - 2`, `m - 1`): `w_gate . x = -60.0` (`write_l2 < 1e-20`),
            // while carrying substantial nonzero base weights along `e_0` (`protected_rows`) so
            // additive `W_0 + DeltaW_sham` is sharply distinguishable from zero-overwrite.
            l1_w_gate[s][0] = q_bf16(6.0);
            l1_w_gate[s][1] = q_bf16(-4.0);
            l1_w_up[s][0] = q_bf16(6.0);
            l1_w_down_cols[s][0] = q_bf16(3.0);
        }
    }
    let mut l1_w_down_raw = vec![vec![0.0_f64; m]; d];
    for r in 0..d {
        for s in 0..m {
            l1_w_down_raw[r][s] = l1_w_down_cols[s][r];
        }
    }

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed_bytes),
        ("model.norm.weight".into(), vec![d], norm_d.clone()),
    ];
    for l in 0..n_layers {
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
            det(hq * hd * d, 10 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 20 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 30 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![d, hq * hd],
            det(d * hq * hd, 40 + l),
        ));
        if l == 1 {
            let g_flat: Vec<f64> = l1_w_gate.iter().flatten().copied().collect();
            let u_flat: Vec<f64> = l1_w_up.iter().flatten().copied().collect();
            let d_flat: Vec<f64> = l1_w_down_raw.iter().flatten().copied().collect();
            raw_tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], encode_bf16(&g_flat)));
            raw_tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], encode_bf16(&u_flat)));
            raw_tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], encode_bf16(&d_flat)));
        } else {
            raw_tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], det(m * d, 50 + l)));
            raw_tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], det(m * d, 60 + l)));
            raw_tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], det(d * m, 70 + l)));
        }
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

    let native_block_json = json!({
        "layer_idx": 1,
        "post_attn_norm_weight": post_norm_vec,
        "w_gate": l1_w_gate,
        "w_up": l1_w_up,
        "w_down_cols": l1_w_down_cols,
        "w_down_raw": l1_w_down_raw,
        "max_allowed_ablation_delta_l2": max_allowed_ablation_delta_l2,
    });

    (ckpt_dir, native_block_json, l1_w_gate, l1_w_up, l1_w_down_cols)
}

fn read_shard_bf16_bits_and_f64(
    ckpt_dir: &Path,
    tensor_name: &str,
) -> (Vec<usize>, Vec<u16>, Vec<f64>) {
    let bytes = std::fs::read(ckpt_dir.join("model.safetensors")).expect("read model.safetensors");
    let archive = SafeTensors::deserialize(&bytes).expect("deserialize model.safetensors");
    let view = archive.tensor(tensor_name).expect("find tensor in shard");
    assert_eq!(view.dtype(), Dtype::BF16);
    let shape = view.shape().to_vec();
    let bits: Vec<u16> = view
        .data()
        .chunks_exact(2)
        .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
        .collect();
    let vals: Vec<f64> = bits.iter().map(|&b| bf16::from_bits(b).to_f64()).collect();
    (shape, bits, vals)
}

fn flatten_manifest_slots(manifest: &WireCartridgeManifestJson) -> Vec<f64> {
    let mut flat = Vec::new();
    for entries in manifest
        .permanent_static
        .values()
        .chain(manifest.banks.values().flat_map(|m| m.values()))
    {
        for e in entries {
            let d = e.w_down.len();
            for s in 0..e.slot_span() {
                flat.extend(e.w_gate[s].iter().map(|&v| f64::from(v)));
                flat.extend(e.w_up[s].iter().map(|&v| f64::from(v)));
                for r in 0..d {
                    flat.push(f64::from(e.w_down[r][s]));
                }
            }
        }
    }
    flat
}

fn parse_manifest_or_nested(val: &Value) -> WireCartridgeManifestJson {
    if val.get("base_intermediate_size").is_some() {
        WireCartridgeManifestJson::from_json_str(&val.to_string()).expect("parse top-level manifest")
    } else if let Some(inner) = val.get("manifest").or_else(|| val.get("cartridge")) {
        WireCartridgeManifestJson::from_json_str(&inner.to_string()).expect("parse nested manifest")
    } else {
        panic!("expected WireCartridgeManifestJson at top-level or under `manifest`: {val}");
    }
}

fn parse_native_replacements(val: &Value) -> Vec<NativeSlotReplaceEntryDto> {
    let arr_val = val
        .get("native_slot_replacements")
        .or_else(|| val.get("manifest").and_then(|m| m.get("native_slot_replacements")))
        .expect("expected `native_slot_replacements` JSON array");
    serde_json::from_value(arr_val.clone()).expect("deserialize `native_slot_replacements`")
}

fn find_f64_field(val: &Value, key: &str) -> Option<f64> {
    match val {
        Value::Object(map) => {
            if let Some(v) = map.get(key).and_then(Value::as_f64) {
                return Some(v);
            }
            map.values().find_map(|child| find_f64_field(child, key))
        }
        Value::Array(items) => items.iter().find_map(|child| find_f64_field(child, key)),
        _ => None,
    }
}

#[test]
fn category_v2_input_detection_and_validation_guards() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16;
    let fx = build_category_fixture_data(d);

    let legacy_sql_path = tmp.path().join("legacy_sql.json");
    std::fs::write(&legacy_sql_path, serde_json::to_vec(&json!({ "status": "activations" })).unwrap())
        .unwrap();
    assert!(!is_category_v2_compile_input(&legacy_sql_path).expect("detect legacy sql"));

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.28),
    });
    let plan_no_topo = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: None,
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        circuit: Some(rot.clone()),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    // [witness 1]: Non-ZeroWidenIdentity plan with `topology == None` fails closed when
    // `allow_synthetic_fixture_targets == false`, and succeeds when `true`.
    let no_topo_spec_path = tmp.path().join("no_topo_spec.json");
    std::fs::write(
        &no_topo_spec_path,
        serde_json::to_vec_pretty(&json!({
            "lowered_circuit_plan_v2": plan_no_topo,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 1,
            "pos0_activations": fx.guard,
            "pos0_is_off_state": false,
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "target_layer": 1,
            "target_readout_vector": unit_vec(d, 4),
            "norm_weight": vec![1.0_f64; d],
            "write_scale": 0.25,
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(is_category_v2_compile_input(&no_topo_spec_path).expect("detect nested v2 plan"));
    assert!(
        compile_category_v2_bundle(&no_topo_spec_path, false, &tmp.path().join("out_no_topo_bad.json"))
            .is_err(),
        "missing topology must fail closed when allow_synthetic_fixture_targets == false"
    );
    let ok_synth = compile_category_v2_bundle(
        &no_topo_spec_path,
        true,
        &tmp.path().join("out_no_topo_ok.json"),
    )
    .expect("allow_synthetic_fixture_targets == true permits synthetic fixture without topology");
    assert_eq!(ok_synth.widened_slots, 1);

    // [witness 2]: Non-ZeroWidenIdentity plan with `circuit == None` and no obligations fails closed.
    let no_circuit_path = tmp.path().join("no_circuit_spec.json");
    std::fs::write(
        &no_circuit_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
            "placement": CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            "topology": qwen3_topo(2),
            "domain_spec": CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            "circuit": Value::Null,
            "slot_obligations": [],
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "base_intermediate_size": 8,
            "widened_slots": 1,
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(is_category_v2_compile_input(&no_circuit_path).expect("detect flat v2 plan"));
    assert!(
        compile_category_v2_bundle(&no_circuit_path, false, &tmp.path().join("out_no_circ.json"))
            .is_err(),
        "non-ZeroWidenIdentity v2 plan without circuit or slot obligations must fail closed"
    );

    // [witness 3]: Dynamic runtime bank inside `StaticHfSafetensors` fails closed.
    let dyn_on_static_path = tmp.path().join("dyn_on_static_spec.json");
    std::fs::write(
        &dyn_on_static_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
            "placement": CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            "topology": qwen3_topo(2),
            "domain_spec": CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: false,
            },
            "circuit": rot.mounted_on(HostSpan::orient_trunk()),
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "pos0_activations": fx.guard,
            "target_layer": 1,
            "target_readout_vector": unit_vec(d, 4),
            "base_intermediate_size": 8,
            "widened_slots": 1,
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&dyn_on_static_path, false, &tmp.path().join("out_dyn_bad.json"))
            .is_err(),
        "DynamicBank mount inside StaticHfSafetensors must fail closed"
    );
}

#[test]
fn e2e_widened_category_v2_sidecar_sibling_cov_rmsnorm_and_controls() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16;
    let fx = build_category_fixture_data(d);

    // 1. Write `.safetensors` activation sidecar and bind cryptographic raw + logical SHA-256 (`R2-23`).
    let sidecar_path = tmp.path().join("category_acts.safetensors");
    let norm_row = vec![vec![1.0_f64; d]];
    write_f64_row_matrices_sidecar(
        &sidecar_path,
        &BTreeMap::from([
            ("positive_activations".to_string(), fx.pos.as_slice()),
            ("negative_activations".to_string(), fx.neg.as_slice()),
            ("background_activations".to_string(), fx.bg.as_slice()),
            ("pos0_activations".to_string(), fx.pos0.as_slice()),
            ("guard_activations".to_string(), fx.guard.as_slice()),
            ("protected_subspace_rows".to_string(), fx.protected_rows.as_slice()),
            ("geometry.norm_weight".to_string(), norm_row.as_slice()),
        ]),
    )
    .expect("write sidecar");
    let (mut binding_rcpt, _) =
        bind_and_verify_activation_sidecar(&sidecar_path, None, None).expect("bind sidecar");
    binding_rcpt.sidecar_rel_path = "category_acts.safetensors".to_string();

    let mut promote = vec![0.0_f64; d];
    promote[4] = 1.0;
    promote[5] = 2.0; // `e_5` carries heavy sibling nuisance variance in `fx.sibling_pairs`!
    let suppress = vec![0.0_f64; d];

    let c1 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: promote.clone(),
        angle: ChordalAngleRad::new(0.26),
    });
    let c2 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: promote.clone(),
        angle: ChordalAngleRad::new(0.24),
    });
    let plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 2 },
        },
        topology: Some(qwen3_topo(2)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(c1.and(c2)),
        capture_stages: Vec::new(),
        sidecar_bindings: vec![binding_rcpt.clone()],
    };

    let sham_out = tmp.path().join("widened_sham_c1.json");
    let perm_out = tmp.path().join("widened_label_permuted.json");
    let abl_dir = tmp.path().join("widened_ablations");
    let active_out = tmp.path().join("widened_active.json");
    let spec_path = tmp.path().join("widened_sidecar_spec.json");

    let spec_val = json!({
        "lowered_circuit_plan_v2": plan,
        "model_family": "Qwen/Qwen3-4B-Base",
        "base_intermediate_size": 8,
        "widened_slots": 2,
        "activations_safetensors": "category_acts.safetensors",
        "activations_safetensors_sha256": binding_rcpt.raw_safetensors_sha256,
        "activations_logical_sha256": binding_rcpt.logical_capture_sha256,
        "pos0_is_off_state": true,
        "sibling_pairs": fx.sibling_pairs,
        "sibling_cov_gamma": 12.0,
        "sibling_max_nuisance_rank": 2,
        "twin_family_groups": fx.twin_groups,
        "target_layer": 1,
        "promote_unembed": promote,
        "suppress_unembed": suppress,
        "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
        "write_scale": 0.25,
        "emit_sham_c1_out": sham_out,
        "emit_label_permuted_out": perm_out,
        "emit_slot_ablations_dir": abl_dir,
        "control_seed": 20261126_u64,
    });
    std::fs::write(&spec_path, serde_json::to_vec_pretty(&spec_val).unwrap()).unwrap();

    let bundle = compile_category_v2_bundle(&spec_path, false, &active_out)
        .expect("compile_category_v2_bundle widened with sidecar & controls");
    assert_eq!(bundle.widened_slots, 2);
    assert_eq!(bundle.native_replaced_slots, 0);
    assert!(bundle.exact_bf16_zero_verified);
    assert_eq!(bundle.out_json, active_out);
    assert_eq!(bundle.sham_c1_out_json.as_deref(), Some(sham_out.as_path()));
    assert_eq!(bundle.label_permuted_out_json.as_deref(), Some(perm_out.as_path()));
    assert!(!bundle.slot_ablation_out_jsons.is_empty());

    let parsed_active = WireCartridgeManifestJson::from_json_str(
        &std::fs::read_to_string(&active_out).expect("read active_out"),
    )
    .expect("valid WireCartridgeManifestJson");
    assert_eq!(parsed_active, bundle.manifest);
    parsed_active
        .verify_compiled_circuit_integrity()
        .expect("compiled circuit integrity");

    // Verify exact `-100` `bf16` zero across all off-state rows (`neg`, `bg`, `pos0`) and `Q_prot` nullspace.
    let l1_entries = &parsed_active.permanent_static[&LayerIndex::new(1)];
    for entry in l1_entries {
        for s in 0..entry.slot_span() {
            let wg: Vec<f64> = entry.w_gate[s]
                .iter()
                .map(|&v| bf16::from_f32(v).to_f64())
                .collect();
            let wu: Vec<f64> = entry.w_up[s]
                .iter()
                .map(|&v| bf16::from_f32(v).to_f64())
                .collect();
            let wd: Vec<f64> = (0..d)
                .map(|r| bf16::from_f32(entry.w_down[r][s]).to_f64())
                .collect();
            assert!(
                wd[0].abs() <= 1e-4,
                "w_down leaked into protected coordinate e_0: {}",
                wd[0]
            );
            assert!(
                wg[0].abs() <= 1e-4,
                "w_gate leaked into protected coordinate e_0: {}",
                wg[0]
            );

            for off_row in fx.neg.iter().chain(fx.bg.iter()).chain(fx.pos0.iter()) {
                let x_q: Vec<f64> = off_row.iter().map(|&v| bf16::from_f64(v).to_f64()).collect();
                let g_bf16 = bf16::from_f64(dot_f64(&wg, &x_q));
                let silu_bf16 = bf16::from_f64(silu_f64(g_bf16.to_f64()));
                let u_bf16 = bf16::from_f64(dot_f64(&wu, &x_q));
                let act_bf16 = bf16::from_f64(silu_bf16.to_f64() * u_bf16.to_f64());
                assert!(
                    g_bf16.to_f64() <= -97.5,
                    "expected off-state gate <= -97.5 (-100 target), got {}",
                    g_bf16.to_f64()
                );
                assert_eq!(
                    act_bf16.to_f64(),
                    0.0,
                    "off-state bf16 SwiGLU activation must underflow to exact 0.0"
                );
            }
            for on_row in &fx.pos {
                let x_q: Vec<f64> = on_row.iter().map(|&v| bf16::from_f64(v).to_f64()).collect();
                let g = dot_f64(&wg, &x_q);
                assert!(g >= 2.0, "positive row must fire strongly, got g={g}");
            }
        }
    }

    // Verify emitted `sham_c1_out_json`, `label_permuted_out_json`, and `slot_ablation_out_jsons`.
    let sham_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&sham_out).expect("read sham_out")).unwrap();
    let sham_manifest = parse_manifest_or_nested(&sham_json);
    let active_flat = flatten_manifest_slots(&parsed_active);
    let sham_flat = flatten_manifest_slots(&sham_manifest);
    let active_frob = l2_norm(&active_flat);
    let sham_frob = l2_norm(&sham_flat);
    assert!(
        (sham_frob - active_frob).abs() <= 0.03 * active_frob,
        "sham Frobenius norm {sham_frob} drifted from active {active_frob}"
    );
    let cos_active_sham = (dot_f64(&active_flat, &sham_flat) / (active_frob * sham_frob)).abs();
    assert!(
        cos_active_sham <= 0.05,
        "sham_c1 must be orthogonal to active intervention, got |cos|={cos_active_sham}"
    );
    if let Some(rcpt_cos) = find_f64_field(&sham_json, "max_cosine_with_active") {
        assert!(rcpt_cos.abs() <= 1e-4, "sham receipt max_cosine_with_active={rcpt_cos}");
    }

    let perm_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&perm_out).expect("read perm_out")).unwrap();
    let perm_manifest = parse_manifest_or_nested(&perm_json);
    let perm_flat = flatten_manifest_slots(&perm_manifest);
    assert!(l2_norm(&perm_flat) > 0.1 * active_frob);
    assert_ne!(perm_manifest, parsed_active);

    for abl_path in &bundle.slot_ablation_out_jsons {
        assert!(abl_path.starts_with(&abl_dir));
        assert!(abl_path.is_file());
        let abl_val: Value =
            serde_json::from_str(&std::fs::read_to_string(abl_path).unwrap()).unwrap();
        assert!(abl_val.is_object());
    }

    // 2. Sibling covariance conditioning suppresses nuisance `e_5` vs unconditioned (`gamma = 0`).
    let uncond_spec_path = tmp.path().join("widened_uncond_spec.json");
    let mut uncond_val = spec_val.clone();
    uncond_val["sibling_pairs"] = json!([]);
    uncond_val["sibling_cov_gamma"] = json!(0.0);
    uncond_val["emit_sham_c1_out"] = Value::Null;
    uncond_val["emit_label_permuted_out"] = Value::Null;
    uncond_val["emit_slot_ablations_dir"] = Value::Null;
    std::fs::write(&uncond_spec_path, serde_json::to_vec_pretty(&uncond_val).unwrap()).unwrap();
    let uncond_bundle = compile_category_v2_bundle(
        &uncond_spec_path,
        false,
        &tmp.path().join("widened_uncond.json"),
    )
    .expect("compile unconditioned");
    let ratio_e5_over_e4 = |m: &WireCartridgeManifestJson| -> f64 {
        let e = &m.permanent_static[&LayerIndex::new(1)][0];
        let w4 = f64::from(e.w_down[4][0]).abs().max(1e-9);
        let w5 = f64::from(e.w_down[5][0]).abs();
        w5 / w4
    };
    assert!(
        ratio_e5_over_e4(&bundle.manifest) < ratio_e5_over_e4(&uncond_bundle.manifest),
        "sibling_cov must attenuate high-variance midpoint nuisance axis e_5 relative to e_4"
    );

    // 3. `Qwen3` (`DirectWeight`) vs `Qwen3.5` (`OnePlusOffset`) `norm_weight` readout convention.
    let mut norm_test_vec = vec![1.0_f64; d];
    norm_test_vec[3] = 0.0; // DirectWeight -> scale 0.0; OnePlusOffset -> scale 1.0 + 0.0 = 1.0!
    norm_test_vec[4] = 1.0;
    let mut prom_34 = vec![0.0_f64; d];
    prom_34[3] = 1.0;
    prom_34[4] = 1.0;

    let run_convention = |topo: PlanTopologyWitness, conv: RmsNormWeightConvention, tag: &str| {
        let p = LoweredCircuitPlan {
            fitting: None,
            bank_routing: None,
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            topology: Some(topo),
            domain_spec: CircuitDomainSpec::CategoryReduction {
                stratum_filter: None,
                require_exact_bf16_zero: false,
            },
            circuit: Some(Locus::new().drives(Organ::ResidualRotation {
                layer: LayerIndex::new(1),
                target_dir: prom_34.clone(),
                angle: ChordalAngleRad::new(0.25),
            })),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        let sp = tmp.path().join(format!("conv_{tag}_spec.json"));
        let op = tmp.path().join(format!("conv_{tag}_out.json"));
        let fam = p
            .topology
            .as_ref()
            .unwrap()
            .compatibility
            .canonical_model_family()
            .to_string();
        std::fs::write(
            &sp,
            serde_json::to_vec_pretty(&json!({
                "lowered_circuit_plan_v2": p,
                "model_family": fam,
                "base_intermediate_size": 8,
                "widened_slots": 1,
                "pos0_activations": fx.guard,
                "pos0_is_off_state": false,
                "positive_activations": fx.pos,
                "negative_activations": fx.neg,
                "background_activations": fx.bg,
                "target_layer": 1,
                "promote_unembed": prom_34,
                "suppress_unembed": vec![0.0_f64; d],
                "norm_weight": norm_test_vec,
                "rmsnorm_convention": conv,
                "write_scale": 0.25,
            }))
            .unwrap(),
        )
        .unwrap();
        compile_category_v2_bundle(&sp, false, &op).expect("compile convention")
    };

    let q3_out = run_convention(qwen3_topo(2), RmsNormWeightConvention::DirectWeight, "qwen3");
    let q35_out = run_convention(qwen35_topo(4), RmsNormWeightConvention::OnePlusOffset, "qwen35");
    let q3_w3 = f64::from(q3_out.manifest.permanent_static[&LayerIndex::new(1)][0].w_down[3][0]).abs();
    let q35_w3 =
        f64::from(q35_out.manifest.permanent_static[&LayerIndex::new(1)][0].w_down[3][0]).abs();
    assert!(q3_w3 < 1e-4, "Qwen3 DirectWeight with norm_weight[3]=0 must zero coord 3, got {q3_w3}");
    assert!(
        q35_w3 > 0.20,
        "Qwen3.5 OnePlusOffset with norm_weight[3]=0 must apply (1+0)=1 on coord 3, got {q35_w3}"
    );

    // 4. [witness]: Sidecar byte-tamper & `DevGuard` sibling pair both fail closed.
    let mut dev_guard_val = uncond_val;
    let mut guard = serde_json::to_value(&fx.sibling_pairs[0]).unwrap();
    guard["split"] = "dev_guard".into();
    dev_guard_val["sibling_pairs"] = json!([guard]);
    dev_guard_val["sibling_cov_gamma"] = json!(5.0);
    let dev_guard_spec = tmp.path().join("dev_guard_bad.json");
    std::fs::write(&dev_guard_spec, serde_json::to_vec_pretty(&dev_guard_val).unwrap()).unwrap();
    assert!(
        compile_category_v2_bundle(&dev_guard_spec, false, &tmp.path().join("dev_guard_out.json"))
            .is_err(),
        "DevGuard sibling pair must fail closed in G_pair fitting"
    );

    // Bind both organs through the public file compiler. Select L1 from L0 and L1
    // candidates and verify the same decision accompanies every emitted control.
    let mut measured = spec_val.clone();
    let topology = json!({"prelude_layers": 2, "loop_layers": 0, "loop_passes": 1, "coda_layers": 0});
    measured["widened_slots"] = json!(4);
    measured["lowered_circuit_plan_v2"]["placement"]["static_mode"]["widened_slots"] = json!(4);
    measured["checkpoint_revision"] = json!("placement-fixture");
    for (i,role) in ["readability","actuator_transmission"].into_iter().enumerate() {
        let name = format!("profile_{i}");
        let w = &mut measured["lowered_circuit_plan_v2"]["circuit"]["Parallel"][i]["Wire"];
        w["leaf_name"] = json!(name);
        w["organ"]["ResidualRotation"]["layer"] = json!(0);
        w["placement"] = json!({"kind":"profile_guided","role":role,"constraint":{"topology":topology,"first":0,"last":1}});
    }
    let circuit: portia_compiler::Circuit = serde_json::from_value(measured["lowered_circuit_plan_v2"]["circuit"].clone()).unwrap();
    let requests = circuit.placement_measurement_requests(serde_json::from_value(topology.clone()).unwrap(), 4, None).unwrap();
    let observations: Vec<_> = requests.probes.into_iter().map(|probe| {
        let measurement = match probe.role {
            portia_compiler::ir::OrganRole::Readability => {
                let row=json!({"positive_projection": if probe.site.layer.get()==0 {-1.0} else {2.0}, "negative_projection":0.0});
                json!({"kind":"readability","readout_sha256":"d".repeat(64),"worlds":{"fit":row,"guard":row}})
            }
            portia_compiler::ir::OrganRole::ActuatorTransmission => {
                let row=json!({"stock_margin":0.0,"turn_margin":if probe.site.layer.get()==0 {-2.0} else {3.0},"sham_margin":0.0});
                json!({"kind":"actuator_transmission","angle_rad":4.0_f64.to_radians(),"promote_token":2,"suppress_token":1,
                    "readout_sha256":"e".repeat(64),"motor_executable_sha256":"f".repeat(64),"worlds":{"fit":row,"guard":row}})
            }
        };
        json!({"probe":probe,"upstream_executable_sha256":null,"measurement":measurement})
    }).collect();
    measured["placement_measurements"] = json!({"topology":topology, "observations":observations,
        "source":{"checkpoint_revision":"placement-fixture","hook":"pre_mlp_normalized","registration_sha256":"a".repeat(64),
            "worlds_sha256":"b".repeat(64),"fit_worlds":["fit"],"guard_worlds":["guard"]}});

    let mpath=tmp.path().join("profile.json");
    std::fs::write(&mpath,serde_json::to_vec(&measured).unwrap()).unwrap();
    let err=compile_category_v2_bundle(&mpath,false,&active_out).unwrap_err();
    assert!(format!("{err:#}").contains("requires physical slot-group captures"));

    // Ordinary single-slot controls still consume layer-specific RMSNorm and decision captures.
    measured.as_object_mut().unwrap().remove("placement_measurements");
    for i in 0..2 {
        let wire=&mut measured["lowered_circuit_plan_v2"]["circuit"]["Parallel"][i]["Wire"];
        wire["organ"]["ResidualRotation"]["layer"]=json!(i);
        wire.as_object_mut().unwrap().remove("placement");
    }
    let options = measured.as_object_mut().unwrap();
    for key in ["activations_safetensors", "activations_safetensors_sha256", "activations_logical_sha256",
                "emit_sham_c1_out", "emit_label_permuted_out", "emit_slot_ablations_dir",
                "twin_family_groups", "sibling_pairs", "sibling_cov_gamma"] {
        options.remove(key);
    }
    measured["lowered_circuit_plan_v2"]["sidecar_bindings"] = json!([]);
    measured["norm_weight_by_layer"] = json!({"0":vec![1.; d], "1":vec![0.8; d]});
    measured["twin_family_groups_by_layer"] = json!({"0":fx.twin_groups, "1":fx.twin_groups});
    measured["emit_label_permuted_out"] = json!(perm_out);
    measured["slot_obligations"] = json!((0..2).map(|layer| json!({
        "obligation_id":format!("profile_{layer}"), "layer_idx":layer, "pos0_activations":fx.pos0,
        "positive_activations":fx.pos, "negative_activations":fx.neg, "background_activations":fx.bg,
        "promote_unembed":promote, "suppress_unembed":suppress
    })).collect::<Vec<_>>());
    std::fs::write(&mpath, serde_json::to_vec(&measured).unwrap()).unwrap();
    let both = compile_category_v2_bundle(&mpath, false, &active_out).unwrap();
    assert_eq!(both.manifest.permanent_static.keys().map(|k| k.get()).collect::<Vec<_>>(), [0,1]);
    let perm: Value = serde_json::from_slice(&std::fs::read(&perm_out).unwrap()).unwrap();
    assert_eq!(parse_manifest_or_nested(&perm).placement_profile, both.manifest.placement_profile);
    measured["positive_activations"] = json!(fx.pos);
    std::fs::write(&mpath, serde_json::to_vec(&measured).unwrap()).unwrap();
    let err = compile_category_v2_bundle(&mpath, false, &active_out).unwrap_err();
    assert!(format!("{err:#}").contains("layer-tagged fit"));
    measured.as_object_mut().unwrap().remove("positive_activations");
    measured["norm_weight_by_layer"].as_object_mut().unwrap().remove("1");
    std::fs::write(&mpath, serde_json::to_vec(&measured).unwrap()).unwrap();
    let err = compile_category_v2_bundle(&mpath, false, &active_out).unwrap_err();
    assert!(format!("{err:#}").contains("norm_weight for selected layer 1"));

    let mut sc_bytes = std::fs::read(&sidecar_path).unwrap();
    let last_idx = sc_bytes.len() - 1;
    sc_bytes[last_idx] ^= 0x01;
    std::fs::write(&sidecar_path, &sc_bytes).unwrap();
    assert!(
        compile_category_v2_bundle(&spec_path, false, &tmp.path().join("tampered_out.json"))
            .is_err(),
        "tampered activation sidecar must fail SidecarBindingReceipt verification"
    );
}

#[test]
fn e2e_native_slot_replace_additive_sham_and_safetensors_export() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_category_fixture_data(d);
    let (ckpt_dir, native_block_json, base_w_gate, base_w_up, base_w_down_cols) =
        build_qwen3_ckpt(tmp.path(), d, m, false, 0.25);

    let (_, orig_l0_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.0.mlp.gate_proj.weight");
    let (_, orig_l1_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.1.mlp.gate_proj.weight");
    let (_, orig_l1_up_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.1.mlp.up_proj.weight");
    let (_, orig_l1_down_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.1.mlp.down_proj.weight");
    let (_, orig_embed_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.embed_tokens.weight");

    let plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::NativeSlotReplace,
        },
        topology: Some(PlanTopologyWitness {
            compatibility: portia_compiler::model_identity::compute_snapshot_compatibility_key(
                &ckpt_dir,
                Some("Qwen/Qwen3-4B-Base"),
                ComputeDtype::Bfloat16,
                None,
            )
            .expect("real checkpoint compatibility key"),
            tie_word_embeddings: false,
            ..qwen3_topo(2)
        }),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(
            Locus::new()
                .drives(Organ::ResidualRotation {
                    layer: LayerIndex::new(1),
                    target_dir: unit_vec(d, 4),
                    angle: ChordalAngleRad::new(0.28),
                })
                .and(Locus::new().drives(Organ::ResidualRotation {
                    layer: LayerIndex::new(1),
                    target_dir: unit_vec(d, 3),
                    angle: ChordalAngleRad::new(0.25),
                })),
        ),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let obligations = json!([
        {
            "obligation_id": "cat_slot_a",
            "layer_idx": 1,
            "mount": Value::Null,
            "stratum": "discourse:alpha",
            "pos0_activations": fx.pos0,
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "target_readout_vector": unit_vec(d, 4),
            "promote_unembed": Value::Null,
            "suppress_unembed": Value::Null,
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
            "explicit_native_slot_index": Value::Null,
        },
        {
            "obligation_id": "cat_slot_b",
            "layer_idx": 1,
            "mount": Value::Null,
            "stratum": "discourse:beta",
            "pos0_activations": fx.pos0,
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "target_readout_vector": unit_vec(d, 3),
            "promote_unembed": Value::Null,
            "suppress_unembed": Value::Null,
            "write_scale": 0.20,
            "require_exact_bf16_zero": true,
            "explicit_native_slot_index": Value::Null,
        }
    ]);

    let native_out = tmp.path().join("native_bundle.json");
    let native_sham_out = tmp.path().join("native_sham_c1.json");
    let native_perm_out = tmp.path().join("native_label_permuted.json");
    let native_abl_dir = tmp.path().join("native_ablations");
    let native_spec_path = tmp.path().join("native_spec.json");

    std::fs::write(
        &native_spec_path,
        serde_json::to_vec_pretty(&json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "pos0_activations": fx.pos0,
            "pos0_is_off_state": true,
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "guard_activations": fx.guard,
            "twin_family_groups": fx.twin_groups,
            "protected_subspace_rows": fx.protected_rows,
            "norm_weight": vec![0.75_f64; d],
            "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
            "slot_obligations": obligations,
            "native_mlp_blocks": [native_block_json],
            "vocab_patches": [],
            "emit_sham_c1_out": native_sham_out,
            "emit_label_permuted_out": native_perm_out,
            "emit_slot_ablations_dir": native_abl_dir,
            "control_seed": 9001_u64,
        }))
        .unwrap(),
    )
    .unwrap();

    let out = compile_category_v2_bundle(&native_spec_path, false, &native_out)
        .expect("compile_category_v2_bundle NativeSlotReplace");
    assert_eq!(out.widened_slots, 0);
    assert_eq!(out.native_replaced_slots, 2);
    assert!(out.exact_bf16_zero_verified);
    assert_eq!(out.sham_c1_out_json.as_deref(), Some(native_sham_out.as_path()));
    assert_eq!(out.label_permuted_out_json.as_deref(), Some(native_perm_out.as_path()));
    assert!(!out.slot_ablation_out_jsons.is_empty());

    let raw_bundle_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&native_out).unwrap()).unwrap();
    assert_eq!(raw_bundle_val["widened_slots"].as_u64(), Some(0));
    assert!(
        raw_bundle_val
            .get("vocab_patches")
            .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)),
        "native-slot manifest must not require dummy vocab_patches"
    );
    assert!(
        raw_bundle_val.get("native_slot_replacements").is_some(),
        "emitted bundle must serialize top-level `native_slot_replacements`"
    );

    let active_repls = parse_native_replacements(&raw_bundle_val);
    assert_eq!(active_repls.len(), 1);
    let act_l1 = &active_repls[0];
    assert_eq!(act_l1.layer_index, 1);
    assert_eq!(act_l1.slot_indices.len(), 2);
    for &s in &act_l1.slot_indices {
        assert!(
            s == 6 || s == 7,
            "ablation certificate must select dormant slots {{6, 7}}, got slot {s}"
        );
    }

    // Verify true active-delta orthogonality & additive `W_0 + DeltaW_sham` in `native_sham_c1.json`.
    let sham_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&native_sham_out).unwrap()).unwrap();
    let sham_repls = parse_native_replacements(&sham_val);
    assert_eq!(sham_repls.len(), 1);
    let sham_l1 = &sham_repls[0];
    assert_eq!(sham_l1.layer_index, 1);
    assert_eq!(sham_l1.slot_indices, act_l1.slot_indices);

    let k = act_l1.slot_indices.len();
    let mut delta_active = Vec::with_capacity(3 * k * d);
    let mut delta_sham = Vec::with_capacity(3 * k * d);
    for (i, &slot_idx) in act_l1.slot_indices.iter().enumerate() {
        for c in 0..d {
            let g0 = base_w_gate[slot_idx][c];
            let u0 = base_w_up[slot_idx][c];
            let d0 = base_w_down_cols[slot_idx][c];
            let ga = f64::from(act_l1.gate_rows[i * d + c]);
            let ua = f64::from(act_l1.up_rows[i * d + c]);
            let da = f64::from(act_l1.down_cols[c * k + i]);
            let gs = f64::from(sham_l1.gate_rows[i * d + c]);
            let us = f64::from(sham_l1.up_rows[i * d + c]);
            let ds = f64::from(sham_l1.down_cols[c * k + i]);

            delta_active.extend_from_slice(&[ga - g0, ua - u0, da - d0]);
            delta_sham.extend_from_slice(&[gs - g0, us - u0, ds - d0]);
        }

        // Base `W_0` had `e_0 = +6.0` on `gate`/`up` and `+3.0` on `down`, while `e_0` is in
        // `protected_subspace_rows` (`DeltaW_sham[0] == 0`): `W_0 + DeltaW_sham` must preserve `W_0[0]`!
        assert!(
            (f64::from(sham_l1.gate_rows[i * d]) - 6.0).abs() <= 1e-3,
            "sham gate_rows[0]={} overwrote W_0[0]=6.0 instead of adding W_0 + DeltaW_sham",
            sham_l1.gate_rows[i * d]
        );
        assert!(
            (f64::from(sham_l1.up_rows[i * d]) - 6.0).abs() <= 1e-3,
            "sham up_rows[0]={} overwrote W_0[0]=6.0 instead of adding W_0 + DeltaW_sham",
            sham_l1.up_rows[i * d]
        );
        assert!(
            (f64::from(sham_l1.down_cols[i]) - 3.0).abs() <= 1e-3,
            "sham down_cols[0]={} overwrote W_0[0]=3.0 instead of adding W_0 + DeltaW_sham",
            sham_l1.down_cols[i]
        );
    }

    let norm_da = l2_norm(&delta_active);
    let norm_ds = l2_norm(&delta_sham);
    assert!(norm_da > 1.0, "expected substantial active delta norm, got {norm_da}");
    assert!(
        (norm_ds - norm_da).abs() <= 0.03 * norm_da,
        "||DeltaW_sham||_2 ({norm_ds}) must match ||DeltaW_active||_2 ({norm_da})"
    );
    let delta_cos = (dot_f64(&delta_active, &delta_sham) / (norm_da * norm_ds)).abs();
    assert!(
        delta_cos <= 1e-3,
        "DeltaW_sham must be orthogonal to DeltaW_active, got |cos|={delta_cos}"
    );
    if let Some(rcpt_cos) = find_f64_field(&sham_val, "max_cosine_with_active") {
        assert!(
            rcpt_cos <= 1e-5,
            "ShamC1 receipt max_cosine_with_active must be <= 1e-5, got {rcpt_cos}"
        );
    }

    // Export emitted `native_bundle.json` directly via `--native-slot-replace` (`options.native_slot_edits == []`!).
    let exported_dir = tmp.path().join("exported_qwen3_native");
    let export_rcpt = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &native_out,
        &exported_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("export NativeSlotReplace directly from JSON manifest with widened_slots == 0");
    assert_eq!(export_rcpt.placement_kind, "native_slot_replace");
    assert_eq!(export_rcpt.patch_receipt.tensor_byte_delta, 0);

    let (sh_g, exp_l1_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&exported_dir, "model.layers.1.mlp.gate_proj.weight");
    let (sh_u, exp_l1_up_bits, _) =
        read_shard_bf16_bits_and_f64(&exported_dir, "model.layers.1.mlp.up_proj.weight");
    let (sh_d, exp_l1_down_bits, _) =
        read_shard_bf16_bits_and_f64(&exported_dir, "model.layers.1.mlp.down_proj.weight");
    let (_, exp_l0_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&exported_dir, "model.layers.0.mlp.gate_proj.weight");
    let (_, exp_embed_bits, _) =
        read_shard_bf16_bits_and_f64(&exported_dir, "model.embed_tokens.weight");

    assert_eq!(sh_g, vec![m, d]);
    assert_eq!(sh_u, vec![m, d]);
    assert_eq!(sh_d, vec![d, m]);
    assert_eq!(exp_l0_gate_bits, orig_l0_gate_bits, "layer 0 must be bit-identical");
    assert_eq!(
        exp_embed_bits, orig_embed_bits,
        "embed_tokens (including Qwen3 FIM rows 151659..=151664) must be bit-identical"
    );

    for slot in 0..m {
        if let Some(pos_idx) = act_l1.slot_indices.iter().position(|&s| s == slot) {
            for c in 0..d {
                assert_eq!(
                    exp_l1_gate_bits[slot * d + c],
                    bf16::from_f32(act_l1.gate_rows[pos_idx * d + c]).to_bits()
                );
                assert_eq!(
                    exp_l1_up_bits[slot * d + c],
                    bf16::from_f32(act_l1.up_rows[pos_idx * d + c]).to_bits()
                );
                assert_eq!(
                    exp_l1_down_bits[c * m + slot],
                    bf16::from_f32(act_l1.down_cols[c * k + pos_idx]).to_bits()
                );
            }
        } else {
            assert_eq!(
                &exp_l1_gate_bits[slot * d..(slot + 1) * d],
                &orig_l1_gate_bits[slot * d..(slot + 1) * d],
                "untouched native slot {slot} gate_proj must be bit-identical"
            );
            assert_eq!(
                &exp_l1_up_bits[slot * d..(slot + 1) * d],
                &orig_l1_up_bits[slot * d..(slot + 1) * d],
                "untouched native slot {slot} up_proj must be bit-identical"
            );
            for c in 0..d {
                assert_eq!(
                    exp_l1_down_bits[c * m + slot],
                    orig_l1_down_bits[c * m + slot],
                    "untouched native slot {slot} down_proj col must be bit-identical"
                );
            }
        }
    }

    // Sham control manifest also exports directly via `--native-slot-replace` (`tensor_byte_delta == 0`).
    let exported_sham_dir = tmp.path().join("exported_qwen3_native_sham");
    let sham_export_rcpt = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &native_sham_out,
        &exported_sham_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("export sham NativeSlotReplace manifest directly from disk");
    assert_eq!(sham_export_rcpt.patch_receipt.tensor_byte_delta, 0);

    // [witness]: When all native slots are strongly active (`max_allowed_ablation_delta_l2 = 0.01`),
    // `compile_category_v2_bundle` must fail closed instead of overwriting active neurons.
    let (_, active_block_json, _, _, _) = build_qwen3_ckpt(tmp.path(), d, m, true, 0.01);
    let infeas_spec_path = tmp.path().join("native_infeasible_spec.json");
    std::fs::write(
        &infeas_spec_path,
        serde_json::to_vec_pretty(&json!({
            "lowered_circuit_plan_v2": plan,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "pos0_activations": fx.pos0,
            "pos0_is_off_state": true,
            "positive_activations": fx.pos,
            "negative_activations": fx.neg,
            "background_activations": fx.bg,
            "slot_obligations": obligations,
            "native_mlp_blocks": [active_block_json],
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        compile_category_v2_bundle(&infeas_spec_path, false, &tmp.path().join("infeas_out.json"))
            .is_err(),
        "infeasible native slot ablation must fail closed"
    );
}

#[test]
fn zero_widen_identity_rejects_vocab_patches_and_projected_dense_edits() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let (ckpt_dir, _, _, _, _) = build_qwen3_ckpt(tmp.path(), d, m, false, 0.25);
    let (_, orig_embed_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.embed_tokens.weight");
    let (_, orig_l1_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.1.mlp.gate_proj.weight");

    // [control 1]: Standalone `export_zero_widen_checkpoint` (+4 slots) appends exact 0x0000 bf16 zeros.
    let zw_direct_dir = tmp.path().join("zw_direct_4");
    let zw_direct_rcpt = export_zero_widen_checkpoint(
        &ckpt_dir,
        &zw_direct_dir,
        NonZeroUsize::new(4).unwrap(),
        true,
    )
    .expect("export_zero_widen_checkpoint");
    assert_eq!(zw_direct_rcpt.placement_kind, "zero_widen_identity");

    // [control 2]: Manifest-backed `QwenExportPlacement::ZeroWidenIdentity` with empty `vocab_patches`
    // and empty `projected_dense_edits` succeeds with strictly zero delta everywhere.
    let clean_zw_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-4B-Base".to_string()),
        base_intermediate_size: m,
        widened_slots: 4,
        ..Default::default()
    };
    let clean_zw_path = tmp.path().join("clean_zw_cart.json");
    std::fs::write(&clean_zw_path, clean_zw_cart.to_json_compact().unwrap()).unwrap();

    let zw_clean_dir = tmp.path().join("zw_manifest_clean_4");
    let zw_clean_rcpt = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &clean_zw_path,
        &zw_clean_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
            ..Default::default()
        },
    )
    .expect("pure ZeroWidenIdentity without aux edits must succeed");
    assert_eq!(zw_clean_rcpt.placement_kind, "zero_widen_identity");

    let (zw_g_shape, zw_l1_gate_bits, _) =
        read_shard_bf16_bits_and_f64(&zw_clean_dir, "model.layers.1.mlp.gate_proj.weight");
    let (_, zw_embed_bits, _) =
        read_shard_bf16_bits_and_f64(&zw_clean_dir, "model.embed_tokens.weight");
    assert_eq!(zw_g_shape, vec![m + 4, d]);
    assert_eq!(&zw_l1_gate_bits[..m * d], &orig_l1_gate_bits[..]);
    assert!(zw_l1_gate_bits[m * d..].iter().all(|&b| b == 0));
    assert_eq!(zw_embed_bits, orig_embed_bits);

    // [witness 1]: Non-empty `vocab_patches` (even on a legal tool token `151657`) MUST fail closed
    // under `ZeroWidenIdentity`, without publishing `out_dir`.
    let mut vocab_zw_cart = clean_zw_cart.clone();
    vocab_zw_cart.vocab_patches = vec![WireVocabChannelPatchJson {
        label: "tool_call_open".to_string(),
        token_id: 151_657,
        token_str: "<tool_call>".to_string(),
        donor_token_id: 12,
        embed_row: vec![0.375_f32; d],
        unembed_row: None,
    }];
    let vocab_zw_path = tmp.path().join("vocab_zw_cart.json");
    std::fs::write(&vocab_zw_path, vocab_zw_cart.to_json_compact().unwrap()).unwrap();

    let out_bad_vocab = tmp.path().join("zw_bad_vocab_out");
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &vocab_zw_path,
            &out_bad_vocab,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                ..Default::default()
            },
        )
        .is_err(),
        "ZeroWidenIdentity must reject non-empty cart.vocab_patches"
    );
    assert!(!out_bad_vocab.exists());

    // [witness 2]: Non-empty `projected_dense_edits` MUST fail closed under `ZeroWidenIdentity`.
    let dense_edit = ProjectedDenseEditSpec {
        tensor_name: "model.layers.1.self_attn.o_proj.weight".to_string(),
        rows: d,
        cols: d,
        source: DenseDeltaSource2D::LowRankFactors {
            rank: NonZeroUsize::new(1).unwrap(),
            left_rows_by_rank: vec![0.25_f32; d],
            right_rank_by_cols: vec![0.25_f32; d],
        },
        protected_input_subspace: OrthonormalSubspace::empty(d),
    };
    let out_bad_dense = tmp.path().join("zw_bad_dense_out");
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &clean_zw_path,
            &out_bad_dense,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                projected_dense_edits: vec![dense_edit.clone()],
                ..Default::default()
            },
        )
        .is_err(),
        "ZeroWidenIdentity must reject non-empty projected_dense_edits"
    );
    assert!(!out_bad_dense.exists());

    // [witness 3]: Both `vocab_patches` and `projected_dense_edits` populated fails closed.
    let out_bad_both = tmp.path().join("zw_bad_both_out");
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &vocab_zw_path,
            &out_bad_both,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                projected_dense_edits: vec![dense_edit],
                ..Default::default()
            },
        )
        .is_err()
    );
    assert!(!out_bad_both.exists());
}
