//! Adversarial non-mocked integration suite for Wave `2D` / Brick `2D3`
//! (`wsm_wave2d_control_purity_and_receipts_suite`):
//! 1. Layer- & hook-point-scoped `SiblingPairObservation` serde round-trips, per-obligation
//!    `layer_idx` filtering, and fail-closed rejection when `sibling_pairs` exist for other
//!    layers only (`0` matching `ob.layer_idx`).
//! 2. Multi-obligation `label_permuted` controls: all compiled obligations are permuted when
//!    feasible, and if ANY obligation's label-permuted solve is infeasible, active weights are
//!    NEVER written to `label_permuted_out_json` (`None` + `<stem>.infeasible_receipt.json` or `Err`).
//! 3. Multi-layer / multi-slot `slot_ablation`: every `(rep_idx, k_idx)` ablation manifest retains
//!    ALL layers and slots in `wire_reps`, restoring ONLY `(rep_idx, k_idx)` back to base `W_0`.
//! 4. Replacement `vocab_patches` in `sham_c1`: requires `base_vocab_rows` (failing closed when
//!    missing) and emits `W_base[tid] + DeltaW_sham` with matched `||DeltaW_sham||_2`,
//!    `|cos(DeltaW_sham, DeltaW_active)| <= 5e-6`, and `Q_prot` orthogonality (never active copy
//!    and never `[0.0; d]`).
//! 5. Real post-`bf16` receipt margins (`min_positive_gate_pre_silu`, `max_negative_gate_pre_silu`,
//!    `min_positive_chordal_cosine < 1.0`, `max_negative_swiglu_leak_l2`), `guard_mat` & `pos0_mat`
//!    carrier enforcement inside `compile_bf16_zero_slot` / `compile_one_category_slot`, and native
//!    ablation certification on the exact final `s_idxs` (`explicit_native_slot_index`).
//! 6. Explicit `base_intermediate_size` enforcement (`0` silent `3072` fallback), atomic JSON
//!    writes (`0` leftover temp files), `ZeroWidenIdentity` `"zero_widen_identity"` receipt kind,
//!    empty `ActiveWiden { widened_slots: 0 }` rejection, and `"projected_dense_edits"` manifest
//!    deserialization when `options.projected_dense_edits.is_empty()`.

#[path = "support/native_fixture.rs"]
mod native_fixture;
use native_fixture::{realize_fixture, realize_fixture_at};
use portia_compiler::cartridge_compile as native_api;
#[path = "checkpoint/qwen3_tokenizer.rs"]
mod qwen3_tokenizer;

use half::bf16;

use portia_compiler::concolic::label_permuted::TwinFamilyFitGroup;
use portia_compiler::discovery::sibling_cov::{SiblingObservationSplit, SiblingPairObservation};
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
    ExportSafetensorsOptions, QwenExportPlacement,
};
use portia_compiler::ir::{
    CircuitDomainSpec, CircuitPlacementKind, Locus, LoweredCircuitPlan, Organ, PlanTopologyWitness,
    StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_compiler::wire::{WireCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::relay::protocol::LayerHookPoint;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
    RmsNormWeightConvention,
};
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

const CFG_SHA: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const TOK_SHA: &str = "4444444444444444444444444444444444444444444444444444444444444444";

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct NativeSlotReplaceEntryDto {
    layer_index: usize,
    slot_indices: Vec<usize>,
    gate_rows: Vec<f32>,
    up_rows: Vec<f32>,
    down_cols: Vec<f32>,
}

struct BaseFixture {
    pos0: Vec<Vec<f64>>,
    pos: Vec<Vec<f64>>,
    neg: Vec<Vec<f64>>,
    bg: Vec<Vec<f64>>,
    guard: Vec<Vec<f64>>,
    protected_rows: Vec<Vec<f64>>,
    twin_groups: Vec<TwinFamilyFitGroup>,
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

fn build_base_fixture(d: usize) -> BaseFixture {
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

    BaseFixture {
        pos0,
        pos,
        neg,
        bg,
        guard,
        protected_rows,
        twin_groups,
    }
}

fn fixture_header(
    plan: &LoweredCircuitPlan,
    base_inter: Option<usize>,
    widened_slots: Option<usize>,
    fx: &BaseFixture,
) -> Value {
    let mut obj = json!({
        "lowered_circuit_plan_v2": plan,
        "model_family": "Qwen/Qwen3-4B-Base",
        "pos0_is_off_state": true,
        "protected_subspace_rows": fx.protected_rows,
        "rmsnorm_convention": RmsNormWeightConvention::DirectWeight,
        "write_scale": 0.25,
        "control_seed": 20261126_u64,
    });
    if let Some(bi) = base_inter {
        obj["base_intermediate_size"] = json!(bi);
    }
    if let Some(ws) = widened_slots {
        obj["widened_slots"] = json!(ws);
    }
    obj
}

fn v2_spec_json(
    plan: &LoweredCircuitPlan,
    d: usize,
    base_inter: Option<usize>,
    widened_slots: Option<usize>,
    fx: &BaseFixture,
) -> Value {
    let mut spec = fixture_header(plan, base_inter, widened_slots, fx);
    spec["pos0_activations"] = json!(fx.pos0);
    spec["positive_activations"] = json!(fx.pos);
    spec["negative_activations"] = json!(fx.neg);
    spec["background_activations"] = json!(fx.bg);
    spec["guard_activations"] = json!(fx.guard);
    spec["norm_weight"] = json!(vec![1.0_f64; d]);
    spec
}

// Both fixture hosts observe the same synthetic examples. Each positive holdout
// is observed at the selected layer and remains outside the fitting population.
fn two_layer_spec(
    plan: &LoweredCircuitPlan,
    d: usize,
    base_inter: usize,
    widened_slots: usize,
    fx: &BaseFixture,
    mut obligations: Value,
) -> Value {
    let mut spec = fixture_header(plan, Some(base_inter), Some(widened_slots), fx);
    for obligation in obligations.as_array_mut().unwrap() {
        obligation["positive_activations"] = json!(fx.pos);
        obligation["negative_activations"] = json!(fx.neg);
        obligation["pos0_activations"] = json!(fx.pos0);
        obligation["background_activations"] = json!(fx.bg);
    }
    spec["slot_obligations"] = obligations;
    if widened_slots > 0 {
        spec["norm_weight_by_layer"] = json!({"0": vec![1.0_f64; d], "1": vec![1.0_f64; d]});
    }
    let mut guards = Vec::new();
    for layer in [0, 1] {
        for (index, row) in fx.guard.iter().enumerate() {
            guards.push(json!({
                "pair_id": format!("holdout_l{layer}_{index}"),
                "layer_idx": layer,
                "hook_point": LayerHookPoint::PreMlpNormalized,
                "split": SiblingObservationSplit::DevGuard,
                "world_weight": 1.0,
                "pre_divergence_pos_row": row,
            }));
        }
    }
    spec["sibling_pairs"] = json!(guards);
    // The control fixtures have no paired post-divergence covariance samples.
    spec["sibling_cov_gamma"] = json!(0.0);
    spec
}

fn eval_bf16_margins(
    manifest: &WireCartridgeManifestJson,
    pos_rows: &[Vec<f64>],
    off_rows: &[Vec<f64>],
    expected_unit_dir: &[f64],
) -> (f64, f64, f64, f64) {
    let mut min_pos_g = f64::INFINITY;
    let mut max_neg_g = f64::NEG_INFINITY;
    let mut max_neg_leak = 0.0_f64;
    let mut min_pos_cos = f64::INFINITY;

    for entries in manifest.permanent_static.values() {
        for entry in entries {
            for pr in pos_rows {
                let ev = entry
                    .eval_gates_acts_and_delta_h(pr)
                    .expect("eval_gates_acts_and_delta_h on pos");
                for &g in &ev.pre_silu_gates {
                    min_pos_g = min_pos_g.min(g);
                }
                let dh_norm = l2_norm(&ev.delta_h);
                assert!(dh_norm > 1e-9, "positive row delta_h must be non-zero");
                let cos = dot_f64(&ev.delta_h, expected_unit_dir) / dh_norm;
                min_pos_cos = min_pos_cos.min(cos);
            }
            for orow in off_rows {
                let ev = entry
                    .eval_gates_acts_and_delta_h(orow)
                    .expect("eval_gates_acts_and_delta_h on off");
                for &g in &ev.pre_silu_gates {
                    max_neg_g = max_neg_g.max(g);
                }
                max_neg_leak = max_neg_leak.max(l2_norm(&ev.delta_h));
            }
        }
    }
    (min_pos_g, max_neg_g, max_neg_leak, min_pos_cos)
}

#[allow(clippy::type_complexity)]
fn mini_qwen_ckpt(
    root: &Path,
    tag: &str,
    d: usize,
    m: usize,
    l0_dormant: &[usize],
    l1_dormant: &[usize],
    max_allowed_ablation_delta_l2: f64,
) -> (
    PathBuf,
    [Value; 2],
    [Vec<Vec<f64>>; 2],
    [Vec<Vec<f64>>; 2],
    [Vec<Vec<f64>>; 2],
) {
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

    qwen3_tokenizer::write(&ckpt_dir);

    let q_bf16 = |v: f64| bf16::from_f64(v).to_f64();
    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
            .collect()
    };

    let mut embed_bytes = vec![0u8; vocab * d * 2];
    for r in 0..32usize {
        let row = encode_bf16(&(0..d).map(|c| ((r + c + 1) as f64) * 0.0625).collect::<Vec<_>>());
        embed_bytes[r * d * 2..(r + 1) * d * 2].copy_from_slice(&row);
    }
    let mut base_tc_row = vec![0.0_f64; d];
    base_tc_row[0] = q_bf16(5.0);
    base_tc_row[1] = q_bf16(-2.0);
    base_tc_row[2] = q_bf16(0.5);
    embed_bytes[151_657 * d * 2..151_658 * d * 2].copy_from_slice(&encode_bf16(&base_tc_row));
    let tc_rest = encode_bf16(&vec![-0.25; d]);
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
    let post_norm_vec: Vec<f64> = vec![q_bf16(1.0); d];
    let norm_d = encode_bf16(&post_norm_vec);
    let norm_hd = encode_bf16(&vec![1.0; hd]);

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed_bytes),
        ("model.norm.weight".into(), vec![d], norm_d.clone()),
    ];

    let dormant_sets = [l0_dormant, l1_dormant];
    let mut block_jsons: [Value; 2] = [Value::Null, Value::Null];
    let mut all_gate: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    let mut all_up: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    let mut all_down_cols: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];

    for l in 0..n_layers {
        let mut wg = vec![vec![0.0_f64; d]; m];
        let mut wu = vec![vec![0.0_f64; d]; m];
        let mut wdc = vec![vec![0.0_f64; d]; m];
        for s in 0..m {
            if dormant_sets[l].contains(&s) {
                // Distinct dyadic bf16-exact base weights per `(layer, slot)` while keeping
                // `w_gate . x = -60.0` on calibration (`x[1] = +15.0`, `x[0] = 0.0`).
                let tag_val = q_bf16(3.0 + (l as f64) * 1.5 + (s as f64) * 0.5);
                wg[s][0] = tag_val;
                wg[s][1] = q_bf16(-4.0);
                wu[s][0] = q_bf16(tag_val + 1.0);
                wdc[s][0] = q_bf16(1.5 + (l as f64) + (s as f64) * 0.25);
            } else {
                // Strongly active native slots (`w_gate . x = +60.0` on `x[1] = +15.0`).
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
        let g_flat: Vec<f64> = wg.iter().flatten().copied().collect();
        let u_flat: Vec<f64> = wu.iter().flatten().copied().collect();
        let d_flat: Vec<f64> = wdr.iter().flatten().copied().collect();
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![m, d],
            encode_bf16(&g_flat),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![m, d],
            encode_bf16(&u_flat),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![d, m],
            encode_bf16(&d_flat),
        ));

        block_jsons[l] = json!({
            "layer_idx": l,
            "post_attn_norm_weight": post_norm_vec,
            "w_gate": wg,
            "w_up": wu,
            "w_down_cols": wdc,
            "w_down_raw": wdr,
            "max_allowed_ablation_delta_l2": max_allowed_ablation_delta_l2,
        });
        all_gate[l] = wg;
        all_up[l] = wu;
        all_down_cols[l] = wdc;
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

    (ckpt_dir, block_jsons, all_gate, all_up, all_down_cols)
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

#[test]
fn sibling_obs_serde_and_layer_filter_fails_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let fx = build_base_fixture(d);

    // 1. Serde backward compatibility (`None` omitted) & round-trip of `layer_idx` + `hook_point`.
    let legacy_json = json!({
        "pair_id": "sib_legacy",
        "split": SiblingObservationSplit::CalibrationFit,
        "world_weight": 1.0,
        "k_div": 1,
        "pre_divergence_pos_row": unit_vec(d, 1),
        "pre_divergence_neg_row": unit_vec(d, 2),
        "post_divergence_pos_mean": unit_vec(d, 4),
        "post_divergence_neg_mean": unit_vec(d, 5),
    });
    let legacy_obs: SiblingPairObservation =
        serde_json::from_value(legacy_json).expect("deserialize legacy SiblingPairObservation");
    let legacy_rt = serde_json::to_value(&legacy_obs).expect("re-serialize legacy obs");
    assert!(
        legacy_rt.get("layer_idx").is_none(),
        "default None layer_idx must be omitted on serialize"
    );
    assert!(
        legacy_rt.get("hook_point").is_none(),
        "default None hook_point must be omitted on serialize"
    );

    let hook_val =
        serde_json::to_value(LayerHookPoint::PreMlpNormalized).expect("serialize LayerHookPoint");
    let scoped_json = json!({
        "pair_id": "sib_scoped_l1",
        "split": SiblingObservationSplit::CalibrationFit,
        "world_weight": 1.25,
        "k_div": 1,
        "layer_idx": 1,
        "hook_point": hook_val,
        "pre_divergence_pos_row": unit_vec(d, 1),
        "pre_divergence_neg_row": unit_vec(d, 2),
        "post_divergence_pos_mean": unit_vec(d, 4),
        "post_divergence_neg_mean": unit_vec(d, 5),
    });
    let scoped_obs: SiblingPairObservation =
        serde_json::from_value(scoped_json).expect("deserialize scoped SiblingPairObservation");
    let scoped_rt = serde_json::to_value(&scoped_obs).expect("re-serialize scoped obs");
    assert_eq!(
        scoped_rt.get("layer_idx").and_then(Value::as_u64),
        Some(1),
        "SiblingPairObservation must preserve layer_idx across serde"
    );
    assert_eq!(
        scoped_rt.get("hook_point"),
        Some(&hook_val),
        "SiblingPairObservation must preserve hook_point across serde"
    );

    // 2. Per-obligation `layer_idx` filtering: Layer 0 pairs carry heavy `e_5` nuisance while
    // Layer 1 pairs vary only along orthogonal `e_7` (`0` `e_5` variance).
    let mut prom = vec![0.0_f64; d];
    prom[4] = 1.0;
    prom[5] = 2.0;

    let c0 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: prom.clone(),
        angle: ChordalAngleRad::new(0.25),
    });
    let c1 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: prom.clone(),
        angle: ChordalAngleRad::new(0.25),
    });
    let plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(qwen3_topo(2)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(c0.and(c1)),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let mk_pair = |id: &str, layer_opt: Option<usize>, nuis_axis: usize, nuis_val: f64| -> Value {
        let mut pre_p = vec![0.0_f64; d];
        pre_p[1] = 15.0;
        pre_p[2] = 12.0;
        let mut pre_n = vec![0.0_f64; d];
        pre_n[1] = 15.0;
        pre_n[2] = -12.0;
        let mut post_p = vec![0.0_f64; d];
        post_p[4] = 2.0;
        post_p[nuis_axis] = nuis_val;
        let mut post_n = vec![0.0_f64; d];
        post_n[4] = -2.0;
        post_n[nuis_axis] = nuis_val;
        let mut p = json!({
            "pair_id": id,
            "split": "calibration_fit",
            "world_weight": 1.0,
            "k_div": 1,
            "hook_point": hook_val,
            "pre_divergence_pos_row": pre_p,
            "pre_divergence_neg_row": pre_n,
            "post_divergence_pos_mean": post_p,
            "post_divergence_neg_mean": post_n,
        });
        if let Some(l) = layer_opt {
            p["layer_idx"] = json!(l);
        }
        p
    };

    let obligations = json!([
        {
            "obligation_id": "ob_l0",
            "layer_idx": 0,
            "promote_unembed": prom,
            "suppress_unembed": vec![0.0_f64; d],
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "ob_l1",
            "layer_idx": 1,
            "promote_unembed": prom,
            "suppress_unembed": vec![0.0_f64; d],
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        }
    ]);
    let mut scoped_spec = two_layer_spec(&plan, d, 8, 1, &fx, obligations);
    scoped_spec["sibling_cov_gamma"] = json!(16.0);
    scoped_spec["sibling_max_nuisance_rank"] = json!(2);
    scoped_spec["sibling_pairs"].as_array_mut().unwrap().extend([
        mk_pair("l0_a", Some(0), 5, 24.0),
        mk_pair("l0_b", Some(0), 5, -24.0),
        mk_pair("l0_c", Some(0), 5, 12.0),
        mk_pair("l1_a", Some(1), 7, 6.0),
        mk_pair("l1_b", Some(1), 7, -6.0),
    ]);
    let scoped_spec_path = tmp.path().join("scoped_sib_spec.json");
    std::fs::write(
        &scoped_spec_path,
        serde_json::to_vec_pretty(&scoped_spec).unwrap(),
    )
    .unwrap();
    let scoped_out = realize_fixture(
        &scoped_spec_path,
        false,
        &tmp.path().join("scoped_sib_out.json"),
    )
    .expect("compile with layer-scoped sibling_pairs");

    let ratio_5_4 = |m: &WireCartridgeManifestJson, layer: usize| -> f64 {
        let e = &m.permanent_static[&LayerIndex::new(layer)][0];
        let w4 = f64::from(e.w_down[4][0]).abs().max(1e-9);
        let w5 = f64::from(e.w_down[5][0]).abs();
        w5 / w4
    };
    let r_l0 = ratio_5_4(&scoped_out.manifest, 0);
    let r_l1 = ratio_5_4(&scoped_out.manifest, 1);
    assert!(
        r_l0 < 0.35,
        "Layer 0 obligation must attenuate its own layer-0 e_5 nuisance, got w5/w4={r_l0}"
    );
    assert!(
        r_l1 > 1.75,
        "Layer 1 obligation must NOT consume Layer 0 sibling_pairs (expected ~2.0, got {r_l1})"
    );

    // A multi-layer fit cannot assign untagged covariance rows to a measured host.
    let mut global_spec = scoped_spec.clone();
    global_spec["sibling_pairs"] = json!([
        mk_pair("glob_a", None, 5, 24.0),
        mk_pair("glob_b", None, 5, -24.0),
    ]);
    let global_spec_path = tmp.path().join("global_sib_spec.json");
    std::fs::write(
        &global_spec_path,
        serde_json::to_vec_pretty(&global_spec).unwrap(),
    )
    .unwrap();
    let global_error = realize_fixture(
        &global_spec_path,
        false,
        &tmp.path().join("global_sib_out.json"),
    )
    .unwrap_err();
    assert!(
        format!("{global_error:#}").contains("requires layer-tagged twin families and sibling captures"),
        "unexpected error for unscoped sibling captures: {global_error:#}"
    );

    // 3. [witness]: When `sibling_pairs` are supplied for Layer 0 ONLY and `0` match `ob_l1` (`layer_idx == 1`),
    // `realize_fixture` MUST fail closed.
    let mut mismatch_spec = scoped_spec;
    mismatch_spec["sibling_pairs"] = json!([
        mk_pair("only_l0_a", Some(0), 5, 24.0),
        mk_pair("only_l0_b", Some(0), 5, -24.0),
    ]);
    let mismatch_path = tmp.path().join("mismatch_sib_spec.json");
    std::fs::write(
        &mismatch_path,
        serde_json::to_vec_pretty(&mismatch_spec).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &mismatch_path,
            false,
            &tmp.path().join("mismatch_sib_out.json")
        )
        .is_err(),
        "obligation on layer 1 must fail closed when sibling_pairs exist for layer 0 only"
    );
}

#[test]
fn label_permuted_multi_ob_infeasible_never_writes_active() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);

    let c0 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(0),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });
    let c1 = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: unit_vec(d, 3),
        angle: ChordalAngleRad::new(0.22),
    });
    let widened_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(qwen3_topo(2)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(c0.clone().and(c1.clone())),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let two_obs = json!([
        {
            "obligation_id": "ob_alpha_l0",
            "layer_idx": 0,
            "stratum": "discourse:alpha",
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "ob_beta_l1",
            "layer_idx": 1,
            "stratum": "discourse:beta",
            "target_readout_vector": unit_vec(d, 3),
            "write_scale": 0.22,
            "require_exact_bf16_zero": true,
        }
    ]);

    // 1. [control]: Feasible 2-obligation `label_permuted` permutes ALL obligations across BOTH layers.
    let feas_lp_out = tmp.path().join("feas_lp.json");
    let feas_act_out = tmp.path().join("feas_act.json");
    let mut feas_spec = two_layer_spec(&widened_plan, d, m, 1, &fx, two_obs.clone());
    feas_spec["twin_family_groups_by_layer"] = json!({"0": fx.twin_groups[..2], "1": fx.twin_groups[2..]});
    feas_spec["emit_label_permuted_out"] = json!(feas_lp_out);
    let feas_spec_path = tmp.path().join("feas_lp_spec.json");
    std::fs::write(&feas_spec_path, serde_json::to_vec_pretty(&feas_spec).unwrap()).unwrap();

    let feas_bundle = realize_fixture(&feas_spec_path, false, &feas_act_out)
        .expect("compile feasible 2-obligation label_permuted");
    assert_eq!(
        feas_bundle.label_permuted_out_json.as_deref(),
        Some(feas_lp_out.as_path())
    );
    let feas_lp_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&feas_lp_out).unwrap()).unwrap();
    let feas_lp_manifest = parse_manifest_or_nested(&feas_lp_val);
    assert!(
        feas_lp_manifest
            .permanent_static
            .contains_key(&LayerIndex::new(0))
            && feas_lp_manifest
                .permanent_static
                .contains_key(&LayerIndex::new(1)),
        "feasible multi-obligation label_permuted must emit permuted slots for ALL obligations (layers 0 & 1)"
    );
    assert_ne!(
        feas_lp_manifest.permanent_static[&LayerIndex::new(0)],
        feas_bundle.manifest.permanent_static[&LayerIndex::new(0)]
    );
    assert_ne!(
        feas_lp_manifest.permanent_static[&LayerIndex::new(1)],
        feas_bundle.manifest.permanent_static[&LayerIndex::new(1)],
        "obligation #1 (layer 1) in label_permuted must NEVER retain active slot weights"
    );

    // 2. [witness A — WidenedMlp]: Stratum `discourse:alpha` (`ob_0`) has separable twin families,
    // while `discourse:beta` (`ob_1`) has identical target/lookalike rows across its two twin
    // families so ANY 50% family reversal yields `perm_pos == perm_neg` (strictly infeasible!).
    let mut infeas_groups = vec![fx.twin_groups[0].clone(), fx.twin_groups[1].clone()];
    let ident_t = StateMatrix::from_rows("ident_t", &[fx.pos[0].clone(), fx.pos[1].clone()])
        .expect("ident_t");
    let ident_l = StateMatrix::from_rows("ident_l", &[fx.neg[0].clone(), fx.neg[1].clone()])
        .expect("ident_l");
    for fam_id in ["fam_collide_1", "fam_collide_2"] {
        infeas_groups.push(TwinFamilyFitGroup {
            family_id: fam_id.to_string(),
            stratum_key: "discourse:beta".to_string(),
            target_arm_states: ident_t.clone(),
            lookalike_arm_states: ident_l.clone(),
        });
    }

    let infeas_lp_out = tmp.path().join("widened_ctrl_lp.json");
    let infeas_rcpt_expected = tmp.path().join("widened_ctrl_lp.infeasible_receipt.json");
    let infeas_act_out = tmp.path().join("widened_infeas_act.json");
    let mut infeas_spec = feas_spec;
    infeas_spec["twin_family_groups_by_layer"] = json!({"0": infeas_groups[..2], "1": infeas_groups[2..]});
    infeas_spec["emit_label_permuted_out"] = json!(infeas_lp_out);
    let infeas_spec_path = tmp.path().join("infeas_lp_spec.json");
    std::fs::write(
        &infeas_spec_path,
        serde_json::to_vec_pretty(&infeas_spec).unwrap(),
    )
    .unwrap();

    match realize_fixture(&infeas_spec_path, false, &infeas_act_out) {
        Ok(bundle) => {
            assert!(
                bundle.label_permuted_out_json.is_none(),
                "infeasible label_permuted must set label_permuted_out_json = None"
            );
            assert!(
                !infeas_lp_out.exists(),
                "infeasible label_permuted MUST NOT write manifest to label_permuted_out_json"
            );
            assert!(
                infeas_rcpt_expected.is_file(),
                "expected non-manifest receipt at {}",
                infeas_rcpt_expected.display()
            );
            let raw_rcpt = std::fs::read_to_string(&infeas_rcpt_expected).unwrap();
            let rcpt_val: Value = serde_json::from_str(&raw_rcpt).expect("valid infeasible JSON");
            assert!(
                rcpt_val
                    .get("permanent_static")
                    .is_none_or(|v| v.as_object().is_some_and(|o| o.is_empty())),
                "infeasible receipt must never carry permanent_static slot weights"
            );
            assert!(
                WireCartridgeManifestJson::from_json_str(&raw_rcpt).is_err(),
                "infeasible receipt must not parse as a deployable WireCartridgeManifestJson"
            );
        }
        Err(_) => {
            assert!(
                !infeas_lp_out.exists(),
                "even on Err, label_permuted_out_json on disk must NEVER exist with active weights"
            );
        }
    }

    // 3. [witness B — NativeSlotReplace]: Same guarantee holds under NativeSlotReplace.
    let (ckpt_dir, block_jsons, _, _, _) =
        mini_qwen_ckpt(tmp.path(), "lp_native", d, m, &[6, 7], &[6, 7], 0.25);
    let native_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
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
        circuit: Some(c0.and(c1)),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };
    let native_lp_out = tmp.path().join("native_ctrl_lp.json");
    let native_infeas_rcpt = tmp.path().join("native_ctrl_lp.infeasible_receipt.json");
    let mut native_infeas_spec = two_layer_spec(&native_plan, d, m, 0, &fx, two_obs);
    native_infeas_spec["native_mlp_blocks"] = json!(block_jsons);
    native_infeas_spec["twin_family_groups_by_layer"] = infeas_spec["twin_family_groups_by_layer"].clone();
    native_infeas_spec["emit_label_permuted_out"] = json!(native_lp_out);
    let native_infeas_path = tmp.path().join("native_infeas_lp_spec.json");
    std::fs::write(
        &native_infeas_path,
        serde_json::to_vec_pretty(&native_infeas_spec).unwrap(),
    )
    .unwrap();

    match realize_fixture(
        &native_infeas_path,
        false,
        &tmp.path().join("native_infeas_act.json"),
    ) {
        Ok(bundle) => {
            assert!(bundle.label_permuted_out_json.is_none());
            assert!(!native_lp_out.exists());
            assert!(native_infeas_rcpt.is_file());
            let rcpt_val: Value =
                serde_json::from_str(&std::fs::read_to_string(&native_infeas_rcpt).unwrap())
                    .unwrap();
            assert!(
                rcpt_val.get("native_slot_replacements").is_none(),
                "infeasible receipt must never carry native_slot_replacements"
            );
        }
        Err(_) => {
            assert!(!native_lp_out.exists());
        }
    }
}

#[test]
fn slot_ablation_multi_layer_multi_slot_preserves_all_others() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);

    // Layer 0 dormant slots: `[6, 7]`; Layer 1 dormant slots: `[5, 7]` (4 total slots across 2 layers).
    let (ckpt_dir, block_jsons, base_gate, base_up, base_down_cols) =
        mini_qwen_ckpt(tmp.path(), "ablate_2x2", d, m, &[6, 7], &[5, 7], 0.25);

    let c_all = Locus::new()
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: unit_vec(d, 3),
            angle: ChordalAngleRad::new(0.26),
        })
        .and(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: unit_vec(d, 4),
            angle: ChordalAngleRad::new(0.24),
        }))
        .and(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: unit_vec(d, 5),
            angle: ChordalAngleRad::new(0.25),
        }))
        .and(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: unit_vec(d, 6),
            angle: ChordalAngleRad::new(0.22),
        }));

    let plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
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
        circuit: Some(c_all),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let abl_dir = tmp.path().join("native_2x2_ablations");
    let active_out = tmp.path().join("native_2x2_active.json");
    let obligations = json!([
        {
            "obligation_id": "l0_s0",
            "layer_idx": 0,
            "target_readout_vector": unit_vec(d, 3),
            "write_scale": 0.26,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "l0_s1",
            "layer_idx": 0,
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.24,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "l1_s0",
            "layer_idx": 1,
            "target_readout_vector": unit_vec(d, 5),
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "l1_s1",
            "layer_idx": 1,
            "target_readout_vector": unit_vec(d, 6),
            "write_scale": 0.22,
            "require_exact_bf16_zero": true,
        }
    ]);
    let mut spec = two_layer_spec(&plan, d, m, 0, &fx, obligations);
    spec["native_mlp_blocks"] = json!(block_jsons);
    spec["emit_slot_ablations_dir"] = json!(abl_dir);
    let spec_path = tmp.path().join("native_2x2_spec.json");
    std::fs::write(&spec_path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();

    let bundle = realize_fixture_at(&spec_path, false, &active_out, Some(&ckpt_dir))
        .expect("compile 2-layer x 2-slot NativeSlotReplace");
    assert_eq!(bundle.native_replaced_slots, 4);
    assert_eq!(
        bundle.slot_ablation_out_jsons.len(),
        4,
        "2 layers x 2 slots must emit 4 individual slot-ablation manifests"
    );

    let act_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&active_out).unwrap()).unwrap();
    let act_reps = parse_native_replacements(&act_val);
    assert_eq!(act_reps.len(), 2, "active manifest must have 2 layer entries");
    assert_eq!(act_reps[0].layer_index, 0);
    assert_eq!(act_reps[0].slot_indices, vec![6, 7]);
    assert_eq!(act_reps[1].layer_index, 1);
    assert_eq!(act_reps[1].slot_indices, vec![5, 7]);

    let mut ablated_coords_seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    for abl_path in &bundle.slot_ablation_out_jsons {
        let ab_val: Value =
            serde_json::from_str(&std::fs::read_to_string(abl_path).unwrap()).unwrap();
        let ab_reps = parse_native_replacements(&ab_val);
        assert_eq!(
            ab_reps.len(),
            2,
            "slot_ablation manifest {} must preserve ALL layers (got {} layers)",
            abl_path.display(),
            ab_reps.len()
        );

        let mut restored_here: Vec<(usize, usize)> = Vec::new();
        let mut active_preserved = 0usize;
        for (rep_idx, (act_r, ab_r)) in act_reps.iter().zip(&ab_reps).enumerate() {
            assert_eq!(ab_r.layer_index, act_r.layer_index);
            assert_eq!(ab_r.slot_indices, act_r.slot_indices);
            let l = act_r.layer_index;
            let k = act_r.slot_indices.len();
            for (k_idx, &sj) in act_r.slot_indices.iter().enumerate() {
                let g_ab = &ab_r.gate_rows[k_idx * d..(k_idx + 1) * d];
                let u_ab = &ab_r.up_rows[k_idx * d..(k_idx + 1) * d];
                let d_ab: Vec<f32> = (0..d).map(|c| ab_r.down_cols[c * k + k_idx]).collect();

                let g_act = &act_r.gate_rows[k_idx * d..(k_idx + 1) * d];
                let u_act = &act_r.up_rows[k_idx * d..(k_idx + 1) * d];
                let d_act: Vec<f32> = (0..d).map(|c| act_r.down_cols[c * k + k_idx]).collect();

                let g_base: Vec<f32> = base_gate[l][sj].iter().map(|&v| v as f32).collect();
                let u_base: Vec<f32> = base_up[l][sj].iter().map(|&v| v as f32).collect();
                let d_base: Vec<f32> = base_down_cols[l][sj].iter().map(|&v| v as f32).collect();

                assert_ne!(g_act, g_base.as_slice(), "active slot ({rep_idx},{k_idx}) must differ from W_0");

                if g_ab == g_base.as_slice()
                    && u_ab == u_base.as_slice()
                    && d_ab == d_base.as_slice()
                {
                    restored_here.push((l, sj));
                } else if g_ab == g_act && u_ab == u_act && d_ab == d_act {
                    active_preserved += 1;
                } else {
                    panic!(
                        "slot (layer={l}, sj={sj}) in {} matched neither W_0 nor active weights",
                        abl_path.display()
                    );
                }
            }
        }
        assert_eq!(
            restored_here.len(),
            1,
            "each ablation manifest must restore EXACTLY 1 (layer, slot) to W_0, got {restored_here:?}"
        );
        assert_eq!(
            active_preserved, 3,
            "all other 3 slots across both layers must remain identical to active weights"
        );
        ablated_coords_seen.insert(restored_here[0]);
    }

    let expected_coords: BTreeSet<(usize, usize)> =
        BTreeSet::from([(0, 6), (0, 7), (1, 5), (1, 7)]);
    assert_eq!(
        ablated_coords_seen, expected_coords,
        "slot_ablation suite must cover every (layer_idx, slot_idx) pair once"
    );

    // Export the last ablation manifest (ablating `(1, 7)` -> `k_idx == 1` on Layer 1) to `.safetensors`
    // and verify Layer 0 keeps both active slots while Layer 1 keeps slot 5 active and restores slot 7 to W_0.
    let exp_dir = tmp.path().join("exported_ablation_last");
    let rcpt = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        bundle.slot_ablation_out_jsons.last().unwrap(),
        &exp_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("export multi-layer slot_ablation manifest");
    assert_eq!(rcpt.placement_kind, "native_slot_replace");
    assert_eq!(rcpt.patch_receipt.tensor_byte_delta, 0);
}

#[test]
fn sham_c1_vocab_requires_base_and_emits_w0_plus_orth_delta() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);
    let (ckpt_dir, block_jsons, _, _, _) =
        mini_qwen_ckpt(tmp.path(), "sham_vocab", d, m, &[6, 7], &[6, 7], 0.25);

    // Base donor/checkpoint row `W_base[151657]` carries `e_0 = +5.0` (`e_0` is in `Q_prot`!)
    // and `e_1 = -2.0`, `e_2 = +0.5`. Active patch adds `delta_active` strictly in `Q_prot^\perp`.
    let mut w_base = vec![0.0_f64; d];
    w_base[0] = 5.0;
    w_base[1] = -2.0;
    w_base[2] = 0.5;

    let mut delta_active = vec![0.0_f64; d];
    delta_active[3] = 1.5;
    delta_active[4] = -2.0; // `||delta_active||_2 == 2.5`
    let active_embed_f32: Vec<f32> = w_base
        .iter()
        .zip(&delta_active)
        .map(|(&b, &da)| (b + da) as f32)
        .collect();

    let vocab_patch = WireVocabChannelPatchJson {
        label: "tool_call_open".to_string(),
        token_id: 151_657,
        token_str: "<tool_call>".to_string(),
        donor_token_id: 12,
        embed_row: active_embed_f32.clone(),
        unembed_row: None,
    };

    let rot = Locus::new().drives(Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: unit_vec(d, 4),
        angle: ChordalAngleRad::new(0.25),
    });

    for (mode_tag, placement, native_blocks_opt) in [
        (
            "widened",
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            None,
        ),
        (
            "native",
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::NativeSlotReplace,
            },
            Some(block_jsons.clone()),
        ),
    ] {
        let plan = LoweredCircuitPlan {
            fitting: None,
            bank_routing: None,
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
            circuit: Some(rot.clone()),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };

        let ws = usize::from(native_blocks_opt.is_none());
        let mut base_spec = v2_spec_json(&plan, d, Some(m), Some(ws), &fx);
        base_spec["target_layer"] = json!(1);
        base_spec["target_readout_vector"] = json!(unit_vec(d, 4));
        base_spec["vocab_patches"] = json!([vocab_patch]);
        if let Some(nb) = native_blocks_opt {
            base_spec["native_mlp_blocks"] = json!(nb);
        }

        // 1. [witness]: `emit_sham_c1_out` with non-empty `vocab_patches` WITHOUT `base_vocab_rows` MUST fail closed!
        let missing_sham_out = tmp.path().join(format!("{mode_tag}_missing_base_sham.json"));
        let mut no_base_spec = base_spec.clone();
        no_base_spec["emit_sham_c1_out"] = json!(missing_sham_out);
        let no_base_path = tmp.path().join(format!("{mode_tag}_no_base_spec.json"));
        std::fs::write(
            &no_base_path,
            serde_json::to_vec_pretty(&no_base_spec).unwrap(),
        )
        .unwrap();
        assert!(
            realize_fixture(
                &no_base_path,
                false,
                &tmp.path().join(format!("{mode_tag}_no_base_act.json")),
            )
            .is_err(),
            "{mode_tag}: sham_c1 with non-empty vocab_patches and missing base_vocab_rows must fail closed"
        );
        assert!(
            !missing_sham_out.exists(),
            "{mode_tag}: failed sham compile must not write sham_c1_out"
        );

        // Also fail closed when `base_vocab_rows` is present for an unrelated token ID only (`12`, missing `151657`).
        let mut wrong_tid_spec = no_base_spec;
        wrong_tid_spec["base_vocab_rows"] = json!({ "12": w_base });
        let wrong_tid_path = tmp.path().join(format!("{mode_tag}_wrong_tid_spec.json"));
        std::fs::write(
            &wrong_tid_path,
            serde_json::to_vec_pretty(&wrong_tid_spec).unwrap(),
        )
        .unwrap();
        assert!(
            realize_fixture(
                &wrong_tid_path,
                false,
                &tmp.path().join(format!("{mode_tag}_wrong_tid_act.json")),
            )
            .is_err(),
            "{mode_tag}: sham_c1 missing base_vocab_rows[&vp.token_id] must fail closed"
        );

        // 2. [control]: With `base_vocab_rows["151657"] = w_base`, `sham_c1` emits `W_base + DeltaW_sham`.
        let ok_sham_out = tmp.path().join(format!("{mode_tag}_ok_sham.json"));
        let ok_act_out = tmp.path().join(format!("{mode_tag}_ok_act.json"));
        let mut ok_spec = base_spec;
        ok_spec["emit_sham_c1_out"] = json!(ok_sham_out);
        ok_spec["base_vocab_rows"] = json!({ "151657": w_base });
        let ok_spec_path = tmp.path().join(format!("{mode_tag}_ok_spec.json"));
        std::fs::write(&ok_spec_path, serde_json::to_vec_pretty(&ok_spec).unwrap()).unwrap();

        let bundle = realize_fixture(&ok_spec_path, false, &ok_act_out)
            .unwrap_or_else(|e| panic!("{mode_tag}: compile with base_vocab_rows failed: {e:#}"));
        assert_eq!(bundle.sham_c1_out_json.as_deref(), Some(ok_sham_out.as_path()));

        let sham_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&ok_sham_out).unwrap()).unwrap();
        let sham_manifest = parse_manifest_or_nested(&sham_val);
        assert_eq!(sham_manifest.vocab_patches.len(), 1);
        let sham_vp = &sham_manifest.vocab_patches[0];
        assert_eq!(sham_vp.token_id, 151_657);
        assert_ne!(
            sham_vp.embed_row, active_embed_f32,
            "{mode_tag}: sham vocab_patches MUST NEVER copy active embed_row verbatim"
        );

        let w_sham: Vec<f64> = sham_vp.embed_row.iter().map(|&v| f64::from(v)).collect();
        assert!(
            l2_norm(&w_sham) > 4.0,
            "{mode_tag}: sham vocab_patches MUST NEVER zero out row to [0.0; d]"
        );
        // `e_0` is in `protected_subspace_rows` (`DeltaW_sham[0] == 0`), so `W_sham[0]` MUST preserve `W_base[0] = 5.0`!
        assert!(
            (w_sham[0] - 5.0).abs() <= 1e-5,
            "{mode_tag}: W_sham[0]={} failed to preserve W_base[0]=5.0 along Q_prot (emitted raw DeltaW instead of W_base + DeltaW_sham?)",
            w_sham[0]
        );

        let delta_sham: Vec<f64> = w_sham.iter().zip(&w_base).map(|(&ws_i, &wb_i)| ws_i - wb_i).collect();
        let target_norm = l2_norm(&delta_active);
        let sham_delta_norm = l2_norm(&delta_sham);
        assert!(
            (sham_delta_norm - target_norm).abs() <= 1e-4,
            "{mode_tag}: ||DeltaW_sham||_2 ({sham_delta_norm}) != ||vp.embed_row - W_base||_2 ({target_norm})"
        );
        let cos = (dot_f64(&delta_sham, &delta_active) / (sham_delta_norm * target_norm)).abs();
        assert!(
            cos <= 1e-6 + 5e-7,
            "{mode_tag}: |cos(DeltaW_sham, DeltaW_active)| = {cos} exceeded orthogonality ceiling"
        );
        assert!(
            delta_sham[0].abs() <= 1e-6,
            "{mode_tag}: DeltaW_sham leaked into Q_prot e_0: {}",
            delta_sham[0]
        );
    }
}

#[test]
fn real_post_bf16_receipts_guard_pos0_and_exact_s_idxs_cert() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);

    // 1. Real post-`bf16` receipt margins (`0` placeholder `1.0` cosine or `0.0` non-exact leak):
    // Construct a unit readout direction `u` near half-ULP in `bf16` (`192.49 / 256` on `e_4`,
    // `sqrt(1 - b^2)` on `e_3`) so `cos(bf16(u), u)` is strictly `< 1.0 - 1e-6` while `>= 0.9999`.
    let b = 192.49_f64 / 256.0;
    let a = (1.0 - b * b).sqrt();
    let mut tilted_raw = vec![0.0_f64; d];
    tilted_raw[3] = a;
    tilted_raw[4] = b;
    let tilted_unit = normalize_unit_vec(&tilted_raw).expect("unit tilted readout");

    let plan_soft_off = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(qwen3_topo(2)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        circuit: Some(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: tilted_unit.clone(),
            angle: ChordalAngleRad::new(0.25),
        })),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let mut soft_spec = v2_spec_json(&plan_soft_off, d, Some(m), Some(1), &fx);
    soft_spec["target_layer"] = json!(1);
    soft_spec["target_readout_vector"] = json!(tilted_unit);
    let soft_spec_path = tmp.path().join("soft_receipt_spec.json");
    std::fs::write(&soft_spec_path, serde_json::to_vec_pretty(&soft_spec).unwrap()).unwrap();

    let soft_bundle = realize_fixture(
        &soft_spec_path,
        false,
        &tmp.path().join("soft_receipt_out.json"),
    )
    .expect("compile soft-off widened slot");
    assert!(soft_bundle.bisimulation_holds);
    let rcpt = soft_bundle
        .manifest
        .bisimulation_receipt
        .as_ref()
        .expect("bisimulation_receipt present");

    let mut off_all = Vec::new();
    off_all.extend(fx.pos0.iter().cloned());
    off_all.extend(fx.neg.iter().cloned());
    off_all.extend(fx.bg.iter().cloned());
    let (emp_min_pg, emp_max_ng, emp_max_leak, emp_min_cos) =
        eval_bf16_margins(&soft_bundle.manifest, &fx.pos, &off_all, &tilted_unit);

    assert!(
        rcpt.min_positive_chordal_cosine < 1.0 - 5e-7,
        "min_positive_chordal_cosine={} must be real post-bf16 cosine (< 1.0), NOT placeholder 1.0",
        rcpt.min_positive_chordal_cosine
    );
    assert!(
        (rcpt.min_positive_chordal_cosine - emp_min_cos).abs() <= 5e-4,
        "receipt min_positive_chordal_cosine ({}) drifted from empirical post-bf16 ({emp_min_cos})",
        rcpt.min_positive_chordal_cosine
    );
    assert!(
        (rcpt.min_positive_gate_pre_silu - emp_min_pg).abs() <= 5e-2,
        "receipt min_positive_gate_pre_silu ({}) vs empirical ({emp_min_pg})",
        rcpt.min_positive_gate_pre_silu
    );
    assert!(
        (rcpt.max_negative_gate_pre_silu - emp_max_ng).abs() <= 5e-2,
        "receipt max_negative_gate_pre_silu ({}) vs empirical ({emp_max_ng})",
        rcpt.max_negative_gate_pre_silu
    );
    assert!(
        rcpt.max_negative_swiglu_leak_l2 > 0.0
            && (rcpt.max_negative_swiglu_leak_l2 - emp_max_leak).abs() <= 5e-3,
        "receipt max_negative_swiglu_leak_l2 ({}) vs empirical ({emp_max_leak})",
        rcpt.max_negative_swiglu_leak_l2
    );

    // 2. `guard_mat` and `pos0_mat` (`pos0_is_off_state == false`) passed into `compile_bf16_zero_slot`
    // / `compile_one_category_slot`:
    // [witness 2a]: Contradictory `guard_activations = -pos` MUST fail closed even when `off_mat` is non-empty!
    let plan_exact = LoweredCircuitPlan {
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        ..plan_soft_off
    };
    let anti_pos: Vec<Vec<f64>> = fx
        .pos
        .iter()
        .map(|r| r.iter().map(|&v| -v).collect())
        .collect();

    let mut bad_guard_spec = v2_spec_json(&plan_exact, d, Some(m), Some(1), &fx);
    bad_guard_spec["target_layer"] = json!(1);
    bad_guard_spec["target_readout_vector"] = json!(unit_vec(d, 4));
    bad_guard_spec["guard_activations"] = json!(anti_pos);
    let bad_guard_path = tmp.path().join("bad_guard_spec.json");
    std::fs::write(
        &bad_guard_path,
        serde_json::to_vec_pretty(&bad_guard_spec).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &bad_guard_path,
            false,
            &tmp.path().join("bad_guard_out.json"),
        )
        .is_err(),
        "contradictory guard_activations = -pos must fail closed inside compile_bf16_zero_slot"
    );

    // [witness 2b]: Contradictory `pos0_activations = -pos` when `pos0_is_off_state == false` MUST fail closed!
    let mut bad_pos0_spec = v2_spec_json(&plan_exact, d, Some(m), Some(1), &fx);
    bad_pos0_spec["target_layer"] = json!(1);
    bad_pos0_spec["target_readout_vector"] = json!(unit_vec(d, 4));
    bad_pos0_spec["pos0_is_off_state"] = json!(false);
    bad_pos0_spec["pos0_activations"] = json!(anti_pos);
    let bad_pos0_path = tmp.path().join("bad_pos0_spec.json");
    std::fs::write(
        &bad_pos0_path,
        serde_json::to_vec_pretty(&bad_pos0_spec).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &bad_pos0_path,
            false,
            &tmp.path().join("bad_pos0_out.json"),
        )
        .is_err(),
        "contradictory pos0_activations = -pos (with pos0_is_off_state=false) must fail closed"
    );

    // [control 2c]: Feasible `guard_activations` + `pos0_activations` (`pos0_is_off_state == false`)
    // that oppose `pos` along `e_3` (`pos` has `e_3 = +20`, `guard`/`pos0` have `e_3 = -20`, all share
    // `e_2 = +14` while `off` has `e_2 = -14`) compile cleanly and fire positively on `guard` & `pos0`!
    let mut split_pos = fx.pos.clone();
    for r in &mut split_pos {
        r[2] = 14.0;
        r[3] = 20.0;
    }
    let mut split_guard = vec![vec![0.0_f64; d]; 2];
    for (i, r) in split_guard.iter_mut().enumerate() {
        r[1] = 15.0;
        r[2] = 14.0;
        r[3] = -20.0;
        r[14 + i] = 0.25;
    }
    let mut ok_gp_spec = v2_spec_json(&plan_exact, d, Some(m), Some(1), &fx);
    ok_gp_spec["target_layer"] = json!(1);
    ok_gp_spec["target_readout_vector"] = json!(unit_vec(d, 4));
    ok_gp_spec["positive_activations"] = json!(split_pos);
    ok_gp_spec["pos0_is_off_state"] = json!(false);
    ok_gp_spec["pos0_activations"] = json!(split_guard);
    ok_gp_spec["guard_activations"] = json!(split_guard);
    let ok_gp_path = tmp.path().join("ok_gp_spec.json");
    std::fs::write(&ok_gp_path, serde_json::to_vec_pretty(&ok_gp_spec).unwrap()).unwrap();
    let ok_gp_bundle =
        realize_fixture(&ok_gp_path, false, &tmp.path().join("ok_gp_out.json"))
            .expect("compile guarded exact-zero slot");
    let gp_entry = &ok_gp_bundle.manifest.permanent_static[&LayerIndex::new(1)][0];
    for gr in &split_guard {
        let ev = gp_entry.eval_gates_acts_and_delta_h(gr).unwrap();
        assert!(
            ev.pre_silu_gates[0] >= 0.5,
            "compiled bf16 zero-slot must also fire positively on guard/pos0 carrier rows, got g={}",
            ev.pre_silu_gates[0]
        );
    }

    // 3. [witness]: Native-slot ablation certification MUST check the exact final `s_idxs`
    // (`explicit_native_slot_index: Some(0)` pointing at a strongly active native slot MUST fail closed
    // even when dormant slots `[6, 7]` exist in the same layer!).
    let (ckpt_dir, block_jsons, _, _, _) =
        mini_qwen_ckpt(tmp.path(), "exact_s_idxs", d, m, &[6, 7], &[6, 7], 0.25);
    let native_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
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
        circuit: Some(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: unit_vec(d, 4),
            angle: ChordalAngleRad::new(0.25),
        })),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let mut active_slot0_spec = v2_spec_json(&native_plan, d, Some(m), Some(0), &fx);
    active_slot0_spec["native_mlp_blocks"] = json!([block_jsons[1]]);
    active_slot0_spec["slot_obligations"] = json!([{
        "obligation_id": "force_hot_slot_0",
        "layer_idx": 1,
        "target_readout_vector": unit_vec(d, 4),
        "write_scale": 0.25,
        "require_exact_bf16_zero": true,
        "explicit_native_slot_index": 0,
    }]);
    let active_slot0_path = tmp.path().join("force_hot_slot0_spec.json");
    std::fs::write(
        &active_slot0_path,
        serde_json::to_vec_pretty(&active_slot0_spec).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &active_slot0_path,
            false,
            &tmp.path().join("force_hot_slot0_out.json"),
        )
        .is_err(),
        "explicit_native_slot_index=0 targeting an active neuron must fail ablation certification"
    );

    // [control]: `explicit_native_slot_index: 7` (dormant slot) passes certification and targets slot `7`.
    let mut dormant_slot7_spec = active_slot0_spec;
    dormant_slot7_spec["slot_obligations"][0]["explicit_native_slot_index"] = json!(7);
    let dormant_slot7_path = tmp.path().join("force_dormant_slot7_spec.json");
    let dormant_slot7_out = tmp.path().join("force_dormant_slot7_out.json");
    std::fs::write(
        &dormant_slot7_path,
        serde_json::to_vec_pretty(&dormant_slot7_spec).unwrap(),
    )
    .unwrap();
    realize_fixture(&dormant_slot7_path, false, &dormant_slot7_out)
        .expect("explicit_native_slot_index=7 on dormant slot must succeed");
    let s7_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&dormant_slot7_out).unwrap()).unwrap();
    let s7_reps = parse_native_replacements(&s7_val);
    assert_eq!(s7_reps[0].slot_indices, vec![7]);
}

#[test]
fn missing_base_inter_and_export_placement_guards() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);

    // 1. [witness]: Omitting `base_intermediate_size` (with `topology: None` and `native_mlp_blocks: []`)
    // MUST fail closed instead of silently defaulting to `3072`.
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
        circuit: Some(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: unit_vec(d, 4),
            angle: ChordalAngleRad::new(0.25),
        })),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };
    let mut no_inter_spec = v2_spec_json(&plan_no_topo, d, None, Some(1), &fx);
    no_inter_spec["allow_synthetic_fixture_targets"] = json!(true);
    no_inter_spec["target_layer"] = json!(1);
    no_inter_spec["target_readout_vector"] = json!(unit_vec(d, 4));
    let no_inter_path = tmp.path().join("no_base_inter_spec.json");
    std::fs::write(
        &no_inter_path,
        serde_json::to_vec_pretty(&no_inter_spec).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &no_inter_path,
            true,
            &tmp.path().join("no_base_inter_out.json")
        )
        .is_err(),
        "missing base_intermediate_size without topology/native blocks must fail closed (0 silent 3072 fallback)"
    );

    let zw_plan_no_topo = LoweredCircuitPlan {
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots: 2 },
        },
        circuit: None,
        ..plan_no_topo
    };
    let zw_no_inter_path = tmp.path().join("zw_no_base_inter_spec.json");
    std::fs::write(
        &zw_no_inter_path,
        serde_json::to_vec_pretty(&json!({
            "lowered_circuit_plan_v2": zw_plan_no_topo,
            "model_family": "Qwen/Qwen3-4B-Base",
            "allow_synthetic_fixture_targets": true,
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &zw_no_inter_path,
            true,
            &tmp.path().join("zw_no_base_inter_out.json"),
        )
        .is_err(),
        "ZeroWidenIdentity missing base_intermediate_size must fail closed"
    );

    // 2. Atomic JSON output directory hygiene (`0` leftover temp files after bundle emission).
    let atomic_dir = tmp.path().join("atomic_bundle_dir");
    std::fs::create_dir_all(&atomic_dir).unwrap();
    let zw_ok_path = tmp.path().join("zw_with_base_inter_spec.json");
    std::fs::write(
        &zw_ok_path,
        serde_json::to_vec_pretty(&json!({
            "lowered_circuit_plan_v2": zw_plan_no_topo,
            "model_family": "Qwen/Qwen3-4B-Base",
            "base_intermediate_size": m,
            "allow_synthetic_fixture_targets": true,
        }))
        .unwrap(),
    )
    .unwrap();
    let zw_out_json = atomic_dir.join("zw_manifest.json");
    let zw_bundle =
        realize_fixture(&zw_ok_path, true, &zw_out_json).expect("ZeroWidenIdentity ok");
    assert_eq!(zw_bundle.placement_kind, "zero_widen_identity");
    let entries_in_atomic: Vec<PathBuf> = std::fs::read_dir(&atomic_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(
        entries_in_atomic,
        vec![zw_out_json.clone()],
        "atomic write must leave zero temporary files alongside output JSON"
    );

    // 3. `export_safetensors` placement guards & `"projected_dense_edits"` manifest deserialization.
    let (ckpt_dir, _, _, _, _) =
        mini_qwen_ckpt(tmp.path(), "export_guards", d, m, &[6, 7], &[6, 7], 0.25);
    let (_, orig_l1_oproj_bits, orig_l1_oproj_f64) =
        read_shard_bf16_bits_and_f64(&ckpt_dir, "model.layers.1.self_attn.o_proj.weight");

    // 3a. `ZeroWidenIdentity` receipt placement_kind == `"zero_widen_identity"`.
    let zw_ckpt_out = tmp.path().join("zw_ckpt_2");
    let zw_rcpt =
        export_zero_widen_checkpoint(&ckpt_dir, &zw_ckpt_out, NonZeroUsize::new(2).unwrap(), true)
            .expect("export_zero_widen_checkpoint");
    assert_eq!(zw_rcpt.placement_kind, "zero_widen_identity");

    // 3b. `ActiveWiden { widened_slots: 0 }` with empty `vocab_patches` and empty `projected_dense_edits`
    // MUST be rejected without publishing `out_dir`.
    let empty_aw0_cart = json!({
        "model_id": "Qwen/Qwen3-4B-Base",
        "base_intermediate_size": m,
        "widened_slots": 0,
        "banks": {},
        "permanent_static": {},
        "vocab_patches": [],
    });
    let empty_aw0_path = tmp.path().join("empty_aw0.json");
    std::fs::write(
        &empty_aw0_path,
        serde_json::to_vec_pretty(&empty_aw0_cart).unwrap(),
    )
    .unwrap();
    let bad_aw0_dir = tmp.path().join("bad_aw0_out");
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &empty_aw0_path,
            &bad_aw0_dir,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ActiveWiden { widened_slots: 0 }),
                ..Default::default()
            },
        )
        .is_err(),
        "ActiveWiden {{ widened_slots: 0 }} without vocab_patches or projected_dense_edits must fail closed"
    );
    assert!(!bad_aw0_dir.exists());

    // 3c. `ActiveWiden { widened_slots: 0 }` WITH `vocab_patches` succeeds.
    let mut vocab_aw0_cart = empty_aw0_cart.clone();
    vocab_aw0_cart["vocab_patches"] = json!([{
        "label": "tool_call_open",
        "token_id": 151_657_u32,
        "token_str": "<tool_call>",
        "donor_token_id": 12_u32,
        "embed_row": vec![0.25_f32; d],
    }]);
    let vocab_aw0_path = tmp.path().join("vocab_aw0.json");
    std::fs::write(
        &vocab_aw0_path,
        serde_json::to_vec_pretty(&vocab_aw0_cart).unwrap(),
    )
    .unwrap();
    let ok_vocab_aw0_dir = tmp.path().join("ok_vocab_aw0_out");
    let ok_vocab_rcpt = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &vocab_aw0_path,
        &ok_vocab_aw0_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ActiveWiden { widened_slots: 0 }),
            ..Default::default()
        },
    )
    .expect("ActiveWiden { widened_slots: 0 } with non-empty vocab_patches must succeed");
    assert_eq!(ok_vocab_rcpt.placement_kind, "active_widen");
    assert_eq!(ok_vocab_rcpt.patch_receipt.tensor_byte_delta, 0);

    // 3d. Deserializing `"projected_dense_edits"` from `cartridge_json` when `options.projected_dense_edits.is_empty()`:
    // First, malformed `"projected_dense_edits"` on `vocab_aw0_cart` MUST fail closed (proving manifest field is parsed!).
    let mut malformed_dense_cart = vocab_aw0_cart;
    malformed_dense_cart["projected_dense_edits"] = json!("not_a_dense_edit_list");
    let malformed_dense_path = tmp.path().join("malformed_dense_cart.json");
    std::fs::write(
        &malformed_dense_path,
        serde_json::to_vec_pretty(&malformed_dense_cart).unwrap(),
    )
    .unwrap();
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &malformed_dense_path,
            &tmp.path().join("malformed_dense_out"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ActiveWiden { widened_slots: 0 }),
                ..Default::default()
            },
        )
        .is_err(),
        "malformed cartridge_json[\"projected_dense_edits\"] must fail closed when options.projected_dense_edits.is_empty()"
    );

    // Second, valid `"projected_dense_edits"` in `cartridge_json` (with `vocab_patches: []`, `widened_slots: 0`,
    // and `options.projected_dense_edits.is_empty()`) succeeds under `ActiveWiden { widened_slots: 0 }`,
    // applies right-orthogonal `Q_prot` projection (`e_0` column preserved!), and is REJECTED under `ZeroWidenIdentity`.
    let q_e0 = OrthonormalSubspace::from_row_space_svd(
        "q_e0",
        &StateMatrix::from_rows("q_e0", &[unit_vec(d, 0)]).unwrap(),
        1e-7,
        1,
    )
    .unwrap();
    let q_val = serde_json::to_value(&q_e0).unwrap();
    let l_vec = vec![0.5_f32; d];
    let r_vec = vec![0.5_f32; d];
    let mat_vec = vec![0.25_f32; d * d];
    let t_name = "model.layers.1.self_attn.o_proj.weight";

    let candidate_edits = [
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "source": { "kind": "low_rank_factors", "rank": 1, "left_rows_by_rank": l_vec, "right_rank_by_cols": r_vec },
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "source": { "low_rank_factors": { "rank": 1, "left_rows_by_rank": l_vec, "right_rank_by_cols": r_vec } },
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "source": { "LowRankFactors": { "rank": 1, "left_rows_by_rank": l_vec, "right_rank_by_cols": r_vec } },
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "source": { "type": "low_rank_factors", "rank": 1, "left_rows_by_rank": l_vec, "right_rank_by_cols": r_vec },
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "source": { "rank": 1, "left_rows_by_rank": l_vec, "right_rank_by_cols": r_vec },
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "rank": 1,
            "left_rows_by_rank": l_vec,
            "right_rank_by_cols": r_vec,
            "protected_input_subspace": q_val,
        }),
        json!({
            "tensor_name": t_name,
            "rows": d,
            "cols": d,
            "delta_row_major": mat_vec,
            "protected_input_subspace": q_val,
        }),
    ];

    let mut matched_cart_path: Option<(PathBuf, PathBuf)> = None;
    for (idx, edit_json) in candidate_edits.iter().enumerate() {
        let mut cand_cart = empty_aw0_cart.clone();
        cand_cart["projected_dense_edits"] = json!([edit_json]);
        let cand_path = tmp.path().join(format!("dense_cand_{idx}.json"));
        let cand_out = tmp.path().join(format!("dense_cand_out_{idx}"));
        std::fs::write(&cand_path, serde_json::to_vec_pretty(&cand_cart).unwrap()).unwrap();
        if let Ok(rcpt) = export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &cand_path,
            &cand_out,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ActiveWiden { widened_slots: 0 }),
                ..Default::default()
            },
        ) {
            assert_eq!(rcpt.placement_kind, "active_widen");
            assert_eq!(rcpt.patch_receipt.tensor_byte_delta, 0);
            matched_cart_path = Some((cand_path, cand_out));
            break;
        }
    }

    let (winning_dense_cart_path, winning_dense_out_dir) = matched_cart_path.expect(
        "export_safetensors must deserialize `projected_dense_edits` from cartridge_json when options.projected_dense_edits.is_empty()",
    );

    let (_, new_l1_oproj_bits, new_l1_oproj_f64) =
        read_shard_bf16_bits_and_f64(&winning_dense_out_dir, t_name);
    assert_ne!(
        new_l1_oproj_bits, orig_l1_oproj_bits,
        "manifest projected_dense_edits must mutate target tensor {t_name}"
    );
    // Column 0 (`e_0` input coordinate in `Q_prot`) must have zero additive delta (`Delta * e_0 == 0`).
    for r in 0..d {
        assert_eq!(
            new_l1_oproj_bits[r * d],
            orig_l1_oproj_bits[r * d],
            "row {r} col 0 leaked into protected input subspace e_0 ({} -> {})",
            orig_l1_oproj_f64[r * d],
            new_l1_oproj_f64[r * d]
        );
    }

    // And `ZeroWidenIdentity` MUST reject that exact `cartridge_json` carrying `"projected_dense_edits"`!
    let mut zw_with_dense: Value =
        serde_json::from_str(&std::fs::read_to_string(&winning_dense_cart_path).unwrap()).unwrap();
    zw_with_dense["widened_slots"] = json!(4);
    let zw_with_dense_path = tmp.path().join("zw_with_manifest_dense.json");
    std::fs::write(
        &zw_with_dense_path,
        serde_json::to_vec_pretty(&zw_with_dense).unwrap(),
    )
    .unwrap();
    let zw_bad_out = tmp.path().join("zw_manifest_dense_bad_out");
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &zw_with_dense_path,
            &zw_bad_out,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                ..Default::default()
            },
        )
        .is_err(),
        "ZeroWidenIdentity must reject projected_dense_edits deserialized from cartridge_json"
    );
    assert!(!zw_bad_out.exists());
}

#[test]
fn b11_reverse_layer_slot_ablation_order_and_base_triplet_witness() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;
    let m = 8usize;
    let fx = build_base_fixture(d);

    let (ckpt_dir, block_jsons, base_gate, base_up, base_down_cols) =
        mini_qwen_ckpt(tmp.path(), "b11_host", d, m, &[6, 7], &[5, 7], 0.25);

    // Declare obligations in REVERSE layer order: obligation 0 on Layer 1, obligation 1 on Layer 0.
    let c_rev = Locus::new()
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: unit_vec(d, 4),
            angle: ChordalAngleRad::new(0.25),
        })
        .and(Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(0),
            target_dir: unit_vec(d, 3),
            angle: ChordalAngleRad::new(0.22),
        }));

    let rev_obs = json!([
        {
            "obligation_id": "first_on_l1",
            "layer_idx": 1,
            "stratum": "discourse:alpha",
            "target_readout_vector": unit_vec(d, 4),
            "write_scale": 0.25,
            "require_exact_bf16_zero": true,
        },
        {
            "obligation_id": "second_on_l0",
            "layer_idx": 0,
            "stratum": "discourse:beta",
            "target_readout_vector": unit_vec(d, 3),
            "write_scale": 0.22,
            "require_exact_bf16_zero": true,
        }
    ]);

    // 1. NativeSlotReplace: verify reverse-layer `slot_ablation_0` -> `first_on_l1` (Layer 1)
    // and `slot_ablation_1` -> `second_on_l0` (Layer 0), plus `expected_base_triplet_sha256` on
    // active, sham_c1, label_permuted, and slot_ablation manifests.
    let native_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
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
        circuit: Some(c_rev.clone()),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let nat_abl_dir = tmp.path().join("b11_nat_abl");
    let nat_sham_out = tmp.path().join("b11_nat_sham.json");
    let nat_lp_out = tmp.path().join("b11_nat_lp.json");
    let nat_act_out = tmp.path().join("b11_nat_act.json");
    let mut nat_spec = two_layer_spec(&native_plan, d, m, 0, &fx, rev_obs.clone());
    nat_spec["native_mlp_blocks"] = json!(block_jsons);
    nat_spec["twin_family_groups_by_layer"] = json!({"0": fx.twin_groups[2..], "1": fx.twin_groups[..2]});
    nat_spec["emit_slot_ablations_dir"] = json!(nat_abl_dir);
    nat_spec["emit_sham_c1_out"] = json!(nat_sham_out);
    nat_spec["emit_label_permuted_out"] = json!(nat_lp_out);
    let nat_spec_path = tmp.path().join("b11_nat_spec.json");
    std::fs::write(&nat_spec_path, serde_json::to_vec_pretty(&nat_spec).unwrap()).unwrap();

    let nat_bundle = realize_fixture_at(&nat_spec_path, false, &nat_act_out, Some(&ckpt_dir))
        .expect("compile reverse-layer NativeSlotReplace");
    assert_eq!(nat_bundle.slot_ablation_out_jsons.len(), 2);

    // Every emitted native manifest must record 64-char hex `expected_base_triplet_sha256` per layer.
    let mut manifests_to_check = vec![
        nat_act_out.clone(),
        nat_sham_out.clone(),
        nat_bundle.slot_ablation_out_jsons[0].clone(),
        nat_bundle.slot_ablation_out_jsons[1].clone(),
    ];
    if let Some(ref lp_p) = nat_bundle.label_permuted_out_json {
        manifests_to_check.push(lp_p.clone());
    }
    for m_path in &manifests_to_check {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(m_path).unwrap()).unwrap();
        let reps = v
            .get("native_slot_replacements")
            .and_then(Value::as_array)
            .expect("native_slot_replacements array");
        assert_eq!(reps.len(), 2);
        for r in reps {
            let sha = r
                .get("expected_base_triplet_sha256")
                .and_then(Value::as_str)
                .unwrap_or("");
            assert_eq!(
                sha.len(),
                64,
                "missing 64-hex expected_base_triplet_sha256 in {}",
                m_path.display()
            );
        }
    }

    let ab0_val: Value = serde_json::from_str(
        &std::fs::read_to_string(&nat_bundle.slot_ablation_out_jsons[0]).unwrap(),
    )
    .unwrap();
    let ab1_val: Value = serde_json::from_str(
        &std::fs::read_to_string(&nat_bundle.slot_ablation_out_jsons[1]).unwrap(),
    )
    .unwrap();
    assert_eq!(ab0_val["obligation_id"], "first_on_l1");
    assert_eq!(ab0_val["layer_idx"], 1);
    let phys_l1 = ab0_val["physical_slot"].as_u64().expect("physical_slot") as usize;
    assert!(
        [5, 7].contains(&phys_l1),
        "Layer 1 physical_slot must be one of [5, 7], got {phys_l1}"
    );
    assert_eq!(ab1_val["obligation_id"], "second_on_l0");
    assert_eq!(ab1_val["layer_idx"], 0);
    let phys_l0 = ab1_val["physical_slot"].as_u64().expect("physical_slot") as usize;
    assert!(
        [6, 7].contains(&phys_l0),
        "Layer 0 physical_slot must be one of [6, 7], got {phys_l0}"
    );

    // Verify `slot_ablation_0` restores Layer 1 (`phys_l1`) to `W_0` while keeping Layer 0 active!
    let ab0_reps = parse_native_replacements(&ab0_val);
    let l1_rep = ab0_reps.iter().find(|r| r.layer_index == 1).unwrap();
    assert_eq!(l1_rep.slot_indices, vec![phys_l1]);
    let g_base_l1: Vec<f32> = base_gate[1][phys_l1].iter().map(|&v| v as f32).collect();
    let u_base_l1: Vec<f32> = base_up[1][phys_l1].iter().map(|&v| v as f32).collect();
    let d_base_l1: Vec<f32> = base_down_cols[1][phys_l1]
        .iter()
        .map(|&v| v as f32)
        .collect();
    assert_eq!(l1_rep.gate_rows, g_base_l1);
    assert_eq!(l1_rep.up_rows, u_base_l1);
    assert_eq!(l1_rep.down_cols, d_base_l1);

    // Export succeeds on matching host `ckpt_dir`...
    let ok_exp = tmp.path().join("b11_ok_exp");
    export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &nat_bundle.slot_ablation_out_jsons[0],
        &ok_exp,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("export on matching host checkpoint must succeed");

    // ...and FAILS CLOSED on the exact B11 witness: supply zero as the native base down column
    // for `phys_l1` while keeping `ckpt_dir`'s exact `CheckpointCompatibilityKey`, then export
    // onto `ckpt_dir` where the physical checkpoint column is nonzero!
    let mut witness_blocks = block_jsons.clone();
    witness_blocks[1]["w_down_cols"][phys_l1] = json!(vec![0.0_f64; d]);
    for row in witness_blocks[1]["w_down_raw"].as_array_mut().unwrap() {
        row[phys_l1] = json!(0.0_f64);
    }
    let mut witness_spec = nat_spec.clone();
    witness_spec["native_mlp_blocks"] = json!(witness_blocks);
    let witness_abl_dir = tmp.path().join("b11_witness_abl");
    witness_spec["emit_slot_ablations_dir"] = json!(witness_abl_dir);
    witness_spec.as_object_mut().unwrap().remove("emit_sham_c1_out");
    witness_spec
        .as_object_mut()
        .unwrap()
        .remove("emit_label_permuted_out");
    let witness_spec_path = tmp.path().join("b11_witness_spec.json");
    std::fs::write(
        &witness_spec_path,
        serde_json::to_vec_pretty(&witness_spec).unwrap(),
    )
    .unwrap();
    let witness_bundle = realize_fixture_at(
        &witness_spec_path,
        false,
        &tmp.path().join("b11_witness_act.json"),
        Some(&ckpt_dir),
    )
    .expect("compile B11 zero-down-col witness");

    let bad_exp = tmp.path().join("b11_bad_exp");
    let bad_err = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &witness_bundle.slot_ablation_out_jsons[0],
        &bad_exp,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .unwrap_err();
    let bad_msg = format!("{bad_err:#}");
    assert!(
        bad_msg.contains("expected_base_triplet_sha256"),
        "mismatched pre-edit host triplet must fail closed with witness error, got: {bad_msg}"
    );
    assert!(!bad_exp.exists());

    // 2. WidenedMlp: reverse-layer `slot_ablation_0` -> `first_on_l1` (Layer 1 zeroed, Layer 0 active).
    let wid_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(qwen3_topo(2)),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(c_rev),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };
    let wid_abl_dir = tmp.path().join("b11_wid_abl");
    let wid_act_out = tmp.path().join("b11_wid_act.json");
    let mut wid_spec = two_layer_spec(&wid_plan, d, m, 1, &fx, rev_obs);
    wid_spec["emit_slot_ablations_dir"] = json!(wid_abl_dir);
    let wid_spec_path = tmp.path().join("b11_wid_spec.json");
    std::fs::write(&wid_spec_path, serde_json::to_vec_pretty(&wid_spec).unwrap()).unwrap();

    let wid_bundle = realize_fixture(&wid_spec_path, false, &wid_act_out)
        .expect("compile reverse-layer WidenedMlp");
    assert_eq!(wid_bundle.slot_ablation_out_jsons.len(), 2);
    let wid_ab0_val: Value = serde_json::from_str(
        &std::fs::read_to_string(&wid_bundle.slot_ablation_out_jsons[0]).unwrap(),
    )
    .unwrap();
    assert_eq!(wid_ab0_val["obligation_id"], "first_on_l1");
    assert_eq!(wid_ab0_val["layer_idx"], 1);
    assert_eq!(wid_ab0_val["physical_slot"], m as u64);
    let wid_ab0_manifest = parse_manifest_or_nested(&wid_ab0_val);
    assert!(
        wid_ab0_manifest.permanent_static[&LayerIndex::new(1)][0]
            .w_gate[0]
            .iter()
            .all(|&v| v == 0.0),
        "widened slot_ablation_0 must zero Layer 1 (obligation 0)"
    );
    assert!(
        wid_ab0_manifest.permanent_static[&LayerIndex::new(0)][0]
            .w_gate[0]
            .iter()
            .any(|&v| v != 0.0),
        "widened slot_ablation_0 must preserve Layer 0 (obligation 1)"
    );
}
