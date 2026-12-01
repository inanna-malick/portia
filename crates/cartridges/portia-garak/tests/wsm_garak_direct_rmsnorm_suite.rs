//! Blinded `2B3b` Integration & Property Suite for `portia-garak` `RmsNormWeightConvention`
//! (`DirectWeight` `s = w` vs `OnePlusOffset` `s = 1 + w`) across `readout`, `readout_ds`,
//! `recipe::geom`, `.safetensors` `Qwen3` checkpoint mmap, and shipped `garak_08b` wire artifacts.

use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{LayerIndex, RmsNormWeightConvention};
use portia_garak::concolic::{compile_garak_organ_recipe, compile_garak_v2_cartridge};
use portia_garak::readout::downstream_block_from_spec;
use portia_garak::{
    resolve_garak_readout_payload, resolve_garak_readouts, GarakCalibratedAngles,
    GarakCompileInputSpec, GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec, GarakGqaLayerSpec,
    GarakOrganRecipe, GarakReadoutSpec, GarakRecipeCompileSpec, GarakSolverError, GarakStagePlan,
    GarakTraceReadoutSpec, PointerStageInput, StageInput,
};
use proptest::prelude::*;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::TempDir;

mod common;
fn contrast_binding() -> portia_garak::GarakContrastBinding {
    let mut binding = common::contrast_binding();
    binding.checkpoint = portia_core::CheckpointCompatibilityKey::new(
        "Qwen/Qwen3-0.6B-Base", &"a".repeat(64), &"b".repeat(64), portia_core::ComputeDtype::Bfloat16, None
    ).unwrap();
    binding
}
use common::{build_mmap_audit_splits, build_rich_organ_splits};

fn with_opt_convention(mut obj: Value, conv: Option<&str>) -> Value {
    if let Some(c) = conv {
        obj.as_object_mut()
            .expect("JSON object")
            .insert("rmsnorm_convention".into(), Value::String(c.into()));
    }
    obj
}

fn parse_spec<T: DeserializeOwned>(val: Value) -> Result<T, serde_json::Error> {
    serde_json::from_value(val)
}

#[allow(clippy::too_many_arguments)]
fn build_compact_readout_json(
    w_u_rows: &BTreeMap<String, Vec<f64>>,
    final_norm_weight: &[f64],
    post_attn_norm_weight: &[f64],
    anti_no_gate_top: &[Vec<f64>],
    anti_no_up_top: &[Vec<f64>],
    anti_act_gate_top: &[Vec<f64>],
    anti_act_up_top: &[Vec<f64>],
    conv: Option<&str>,
) -> Value {
    with_opt_convention(
        json!({
            "kind": "compact_head_anti_echo",
            "contrast_binding": contrast_binding(),
            "w_u_rows": w_u_rows,
            "final_norm_weight": final_norm_weight,
            "post_attn_norm_weight": post_attn_norm_weight,
            "anti_no_gate_top": anti_no_gate_top,
            "anti_no_up_top": anti_no_up_top,
            "anti_act_gate_top": anti_act_gate_top,
            "anti_act_up_top": anti_act_up_top,
        }),
        conv,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_full_ds_readout_json(
    w_u_rows: &BTreeMap<String, Vec<f64>>,
    final_norm_weight: &[f64],
    post_attn_norm_weight: &[f64],
    w_gate: &[Vec<f64>],
    w_up: &[Vec<f64>],
    w_down: &[Vec<f64>],
    top_k: usize,
    conv: Option<&str>,
) -> Value {
    with_opt_convention(
        json!({
            "kind": "full_downstream_mlp",
            "contrast_binding": contrast_binding(),
            "w_u_rows": w_u_rows,
            "final_norm_weight": final_norm_weight,
            "post_attn_norm_weight": post_attn_norm_weight,
            "w_gate": w_gate,
            "w_up": w_up,
            "w_down": w_down,
            "top_k": top_k,
        }),
        conv,
    )
}

fn build_trace_readout_json(
    token_weights: &BTreeMap<String, f64>,
    w_u_rows: &BTreeMap<String, Vec<f64>>,
    final_norm_weight: &[f64],
    post_attn_norm_weight: &[f64],
    anti_trace_gate_top: &[Vec<f64>],
    anti_trace_up_top: &[Vec<f64>],
    conv: Option<&str>,
) -> Value {
    with_opt_convention(
        json!({
            "contrast_binding": contrast_binding(),
            "token_weights": token_weights,
            "w_u_rows": w_u_rows,
            "final_norm_weight": final_norm_weight,
            "post_attn_norm_weight": post_attn_norm_weight,
            "anti_trace_gate_top": anti_trace_gate_top,
            "anti_trace_up_top": anti_trace_up_top,
        }),
        conv,
    )
}

fn build_ds_mlp_spec(
    layer_idx: usize,
    post_attn_norm_weight: &[f64],
    w_gate: &[Vec<f64>],
    w_up: &[Vec<f64>],
    w_down: &[Vec<f64>],
    conv: Option<&str>,
) -> Result<GarakDownstreamMlpSpec, serde_json::Error> {
    parse_spec(with_opt_convention(
        json!({
            "layer_idx": layer_idx,
            "post_attn_norm_weight": post_attn_norm_weight,
            "w_gate": w_gate,
            "w_up": w_up,
            "w_down": w_down,
        }),
        conv,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_gqa_spec(
    layer_idx: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    input_layernorm_weight: &[f64],
    q_norm_weight: &[f64],
    k_norm_weight: &[f64],
    w_q_proj: &[Vec<f64>],
    w_k_proj: &[Vec<f64>],
    w_v_proj: &[Vec<f64>],
    conv: Option<&str>,
) -> Result<GarakGqaLayerSpec, serde_json::Error> {
    parse_spec(with_opt_convention(
        json!({
            "layer_idx": layer_idx,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "rotary_dim": rotary_dim,
            "input_layernorm_weight": input_layernorm_weight,
            "q_norm_weight": q_norm_weight,
            "k_norm_weight": k_norm_weight,
            "w_q_proj": w_q_proj,
            "w_k_proj": w_k_proj,
            "w_v_proj": w_v_proj,
        }),
        conv,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_deltanet_spec(
    upstream_mlp_layer: usize,
    layer_idx: usize,
    num_heads: usize,
    input_layernorm_weight: &[f64],
    w_a_proj: &[Vec<f64>],
    w_b_proj: &[Vec<f64>],
    a_log: &[f64],
    dt_bias: &[f64],
    conv: Option<&str>,
) -> Result<GarakDeltaNetLayerSpec, serde_json::Error> {
    parse_spec(with_opt_convention(
        json!({
            "upstream_mlp_layer": upstream_mlp_layer,
            "layer_idx": layer_idx,
            "num_heads": num_heads,
            "input_layernorm_weight": input_layernorm_weight,
            "w_a_proj": w_a_proj,
            "w_b_proj": w_b_proj,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "flush_heads": [0, 1],
            "lock_heads": [2],
            "theta_deltanet": 0.26,
        }),
        conv,
    ))
}

fn sample_contrast_w_u_rows(d: usize) -> BTreeMap<String, Vec<f64>> {
    let mut out = BTreeMap::new();
    for (idx, &tid) in contrast_binding().token_ids.iter().enumerate() {
        let mut row = vec![0.0; d];
        row[idx % d] = 1.25;
        row[(idx * 3 + 5) % d] = -0.55;
        row[(idx + 9) % d] = 0.40;
        out.insert(tid.to_string(), row);
    }
    out
}

/// Independent reference model (`Oracle ⊥ Production`) computing `(v_no, v_act)` under `conv`.
fn reference_project_out(rows: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for r in rows {
        let mut q = r.clone();
        for b in &basis {
            let proj = dot_f64(&q, b);
            for (qi, &bi) in q.iter_mut().zip(b) {
                *qi -= proj * bi;
            }
        }
        if let Some(u) = normalize_unit_vec(&q) {
            basis.push(u);
        }
    }
    let mut out = v.to_vec();
    for _pass in 0..2 {
        for b in &basis {
            let proj = dot_f64(&out, b);
            for (oi, &bi) in out.iter_mut().zip(b) {
                *oi -= proj * bi;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn reference_compact_readouts(
    conv: RmsNormWeightConvention,
    w_u_rows: &BTreeMap<String, Vec<f64>>,
    final_norm: &[f64],
    post_attn_norm: &[f64],
    no_gate: &[Vec<f64>],
    no_up: &[Vec<f64>],
    act_gate: &[Vec<f64>],
    act_up: &[Vec<f64>],
) -> (Vec<f64>, Vec<f64>) {
    let d = final_norm.len();
    let eff = |tid: u32| -> Vec<f64> {
        w_u_rows[&tid.to_string()]
            .iter()
            .zip(final_norm)
            .map(|(&u, &w)| u * conv.effective_gain(w))
            .collect()
    };
    let (r2665, r9175, r332) = (eff(2665), eff(9175), eff(332));
    let (r1206, r9764, r27775) = (eff(1206), eff(9764), eff(27775));
    let (r50821, r760, r8160) = (eff(50821), eff(760), eff(8160));
    let vn: Vec<f64> = (0..d)
        .map(|j| {
            let c = (r1206[j] + r9764[j] + r27775[j]) / 3.0;
            r2665[j] - 0.6 * r9175[j] - 0.5 * r332[j] - 0.3 * c
        })
        .collect();
    let va: Vec<f64> = (0..d)
        .map(|j| {
            let c = (r760[j] + r8160[j] + r1206[j] + r9175[j]) * 0.25;
            r50821[j] - 0.5 * r332[j] - 0.4 * c
        })
        .collect();
    let scale_rows = |g: &[Vec<f64>], u: &[Vec<f64>]| -> Vec<Vec<f64>> {
        g.iter()
            .chain(u.iter())
            .map(|row| {
                row.iter()
                    .zip(post_attn_norm)
                    .map(|(&x, &w)| x * conv.effective_gain(w))
                    .collect::<Vec<f64>>()
            })
            .filter(|r| l2_norm(r) > 1e-12)
            .collect()
    };
    let vn_p = reference_project_out(&scale_rows(no_gate, no_up), &vn);
    let va_p = reference_project_out(&scale_rows(act_gate, act_up), &va);
    (
        normalize_unit_vec(&vn_p).expect("unit vn"),
        normalize_unit_vec(&va_p).expect("unit va"),
    )
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    l2_norm(&diff)
}

/// Dyadic scale pattern (`k / 8.0`) so `s` and `s - 1.0` are IEEE-754 exact in both `f32` and `f64`.
fn anisotropic_dyadic_scales(len: usize) -> Vec<f64> {
    const CYCLE: [f64; 4] = [0.625, 1.375, 0.75, 1.25];
    (0..len).map(|i| CYCLE[i % CYCLE.len()]).collect()
}

fn shift_to_offset_raw(effective_scales: &[f64]) -> Vec<f64> {
    effective_scales
        .iter()
        .map(|&s| RmsNormWeightConvention::OnePlusOffset.raw_from_effective_gain(s))
        .collect()
}

#[test]
fn serde_default_omitted_matches_one_plus_offset_and_direct_weight_roundtrips_and_rejects_bogus() {
    let d = 16;
    let w_u_rows = sample_contrast_w_u_rows(d);
    let final_norm = anisotropic_dyadic_scales(d);
    let post_norm: Vec<f64> = (0..d).map(|i| if i % 2 == 0 { 0.5 } else { 1.75 }).collect();

    let mut anti_g = vec![0.0; d];
    anti_g[0] = 0.6;
    anti_g[1] = 0.8;
    let mut anti_u = vec![0.0; d];
    anti_u[2] = 0.7;
    anti_u[3] = -0.5;
    let gates = vec![anti_g];
    let ups = vec![anti_u];

    let tok_weights = BTreeMap::from([
        ("2665".into(), -0.5),
        ("9175".into(), -0.5),
        ("760".into(), 1.0),
    ]);

    let make_with_trace = |conv: Option<&str>| -> GarakReadoutSpec {
        let base = build_compact_readout_json(
            &w_u_rows,
            &final_norm,
            &post_norm,
            &gates,
            &ups,
            &gates,
            &ups,
            conv,
        );
        let trace = build_trace_readout_json(
            &tok_weights,
            &w_u_rows,
            &final_norm,
            &post_norm,
            &gates,
            &ups,
            conv,
        );
        parse_spec(json!({ "kind": "with_trace", "base": base, "trace": trace })).unwrap()
    };

    let spec_omitted = make_with_trace(None);
    let spec_offset = make_with_trace(Some(RmsNormWeightConvention::OnePlusOffset.as_str()));
    let spec_direct = make_with_trace(Some(RmsNormWeightConvention::DirectWeight.as_str()));

    assert_eq!(spec_omitted, spec_offset, "omitted rmsnorm_convention must default to OnePlusOffset");
    assert_ne!(spec_direct, spec_offset, "DirectWeight must be distinct from OnePlusOffset");

    let out_omitted = resolve_garak_readout_payload(&spec_omitted).unwrap();
    let out_offset = resolve_garak_readout_payload(&spec_offset).unwrap();
    let out_direct = resolve_garak_readout_payload(&spec_direct).unwrap();
    assert_eq!(out_omitted, out_offset);
    assert!(l2_diff(&out_direct.v_no, &out_offset.v_no) > 0.05);
    assert!(l2_diff(&out_direct.v_act, &out_offset.v_act) > 0.05);
    assert!(
        l2_diff(
            out_direct.v_trace.as_ref().unwrap(),
            out_offset.v_trace.as_ref().unwrap()
        ) > 0.05
    );

    // JSON roundtrip preserves DirectWeight semantics (`Serialize -> Deserialize`):
    let rt_json = serde_json::to_string(&spec_direct).unwrap();
    let rt_spec: GarakReadoutSpec = serde_json::from_str(&rt_json).unwrap();
    assert_eq!(rt_spec, spec_direct);
    assert_eq!(resolve_garak_readout_payload(&rt_spec).unwrap(), out_direct);

    // Every wired spec struct must reject an unknown convention tag rather than ignoring the key:
    assert!(parse_spec::<GarakReadoutSpec>(build_compact_readout_json(
        &w_u_rows,
        &final_norm,
        &post_norm,
        &gates,
        &ups,
        &gates,
        &ups,
        Some("bogus_convention"),
    ))
    .is_err());
    assert!(parse_spec::<GarakReadoutSpec>(build_full_ds_readout_json(
        &w_u_rows,
        &final_norm,
        &post_norm,
        &gates,
        &ups,
        &vec![vec![0.1; 1]; d],
        1,
        Some("bogus_convention"),
    ))
    .is_err());
    assert!(parse_spec::<GarakTraceReadoutSpec>(build_trace_readout_json(
        &tok_weights,
        &w_u_rows,
        &final_norm,
        &post_norm,
        &gates,
        &ups,
        Some("bogus_convention"),
    ))
    .is_err());
    assert!(build_ds_mlp_spec(5, &post_norm, &gates, &ups, &vec![vec![0.1; 1]; d], Some("bogus_convention")).is_err());
    assert!(build_gqa_spec(
        3,
        2,
        1,
        4,
        2,
        &post_norm,
        &[1.0; 4],
        &[1.0; 4],
        &vec![vec![0.0; d]; 16],
        &vec![vec![0.0; d]; 4],
        &vec![vec![0.0; d]; 4],
        Some("bogus_convention"),
    )
    .is_err());
    assert!(build_deltanet_spec(
        1,
        2,
        4,
        &post_norm,
        &vec![vec![0.1; d]; 4],
        &vec![vec![0.1; d]; 4],
        &[0.4; 4],
        &[0.1; 4],
        Some("bogus_convention"),
    )
    .is_err());
}

#[test]
fn zero_and_minus_one_norm_weights_discriminate_direct_vs_offset_conventions() {
    let d = 16;
    let w_u_rows = sample_contrast_w_u_rows(d);
    let zeros = vec![0.0; d];
    let ones = vec![1.0; d];
    let empty_rows: Vec<Vec<f64>> = Vec::new();

    // 1. `w = 0`: `OnePlusOffset` gives unit scale `s = 1`, whereas `DirectWeight` gives `s = 0` -> DegenerateDirection!
    let compact_zero_offset: GarakReadoutSpec = parse_spec(build_compact_readout_json(
        &w_u_rows,
        &zeros,
        &zeros,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        Some("one_plus_offset"),
    ))
    .unwrap();
    assert!(resolve_garak_readouts(&compact_zero_offset, Some(d)).is_ok());

    let compact_zero_direct: GarakReadoutSpec = parse_spec(build_compact_readout_json(
        &w_u_rows,
        &zeros,
        &ones,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        Some("direct_weight"),
    ))
    .unwrap();
    assert!(matches!(
        resolve_garak_readouts(&compact_zero_direct, Some(d)),
        Err(GarakSolverError::DegenerateDirection { .. })
    ));

    let full_zero_direct: GarakReadoutSpec = parse_spec(build_full_ds_readout_json(
        &w_u_rows,
        &zeros,
        &ones,
        &vec![vec![0.2; d]; 2],
        &vec![vec![0.2; d]; 2],
        &vec![vec![0.2; 2]; d],
        1,
        Some("direct_weight"),
    ))
    .unwrap();
    assert!(matches!(
        resolve_garak_readouts(&full_zero_direct, Some(d)),
        Err(GarakSolverError::DegenerateDirection { .. })
    ));

    let tok_weights = BTreeMap::from([
        ("2665".into(), -0.5),
        ("9175".into(), -0.5),
        ("760".into(), 1.0),
    ]);
    let trace_zero_direct: GarakReadoutSpec = parse_spec(json!({
        "kind": "with_trace",
        "base": { "kind": "precomputed", "v_no": vec![1.0; d], "v_act": vec![1.0; d] },
        "trace": build_trace_readout_json(
            &tok_weights,
            &w_u_rows,
            &zeros,
            &ones,
            &empty_rows,
            &empty_rows,
            Some("direct_weight"),
        ),
    }))
    .unwrap();
    assert!(matches!(
        resolve_garak_readout_payload(&trace_zero_direct),
        Err(GarakSolverError::DegenerateDirection { .. })
    ));

    // 2. `w = -1.0` on coordinate 0: `OnePlusOffset` (`1 + (-1) = 0`) kills axis 0, while `DirectWeight` flips sign!
    let mut w_minus_one = vec![0.5; d];
    w_minus_one[0] = -1.0;
    let mut only_2665 = BTreeMap::new();
    for &tid in &contrast_binding().token_ids {
        let mut r = vec![0.0; d];
        if tid == 2665 {
            r[0] = 2.0;
            r[1] = 1.0;
        } else if tid == 50821 {
            r[2] = 2.0;
            r[3] = 1.0;
        }
        only_2665.insert(tid.to_string(), r);
    }
    let spec_m1_offset: GarakReadoutSpec = parse_spec(build_compact_readout_json(
        &only_2665,
        &w_minus_one,
        &ones,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        Some("one_plus_offset"),
    ))
    .unwrap();
    let spec_m1_direct: GarakReadoutSpec = parse_spec(build_compact_readout_json(
        &only_2665,
        &w_minus_one,
        &ones,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        &empty_rows,
        Some("direct_weight"),
    ))
    .unwrap();
    let (vn_off, _) = resolve_garak_readouts(&spec_m1_offset, Some(d)).unwrap();
    let (vn_dir, _) = resolve_garak_readouts(&spec_m1_direct, Some(d)).unwrap();
    assert!(vn_off[0].abs() < 1e-12, "1 + (-1) must zero coordinate 0 under OnePlusOffset");
    assert!(
        (vn_dir[0] - (-2.0 / (4.25_f64).sqrt())).abs() < 1e-12,
        "DirectWeight must scale coordinate 0 by -1.0 (got {})",
        vn_dir[0]
    );
}

#[test]
fn full_downstream_mlp_top_k_selection_and_oracle_match_direct_weight_convention() {
    let d = 16;
    let mut w_u_rows = BTreeMap::new();
    for &tid in &contrast_binding().token_ids {
        w_u_rows.insert(tid.to_string(), vec![0.0; d]);
    }
    // `no` suppressor score in `FullDownstreamMlp` uses `dir = r9175 + r332 - 2 * r2665`:
    // Place `r9175` on axis 0 and `r332` on axis 1; `r2665` on axes 12 & 13; `r50821` on axes 14 & 15.
    w_u_rows.get_mut("9175").unwrap()[0] = 1.0;
    w_u_rows.get_mut("332").unwrap()[1] = 1.0;
    w_u_rows.get_mut("2665").unwrap()[12] = 1.0;
    w_u_rows.get_mut("2665").unwrap()[13] = 1.0;
    w_u_rows.get_mut("50821").unwrap()[14] = 1.0;
    w_u_rows.get_mut("50821").unwrap()[15] = 1.0;

    // Choose `final_norm` so:
    // - Under `DirectWeight` (`s = w`): `s[0] = 3.0`, `s[1] = -0.8` -> neuron 0 (`w_down[0][0] = 1.0`) wins `top_k = 1`!
    // - Under `OnePlusOffset` (`s = 1 + w`): `s[0] = 4.0`, `s[1] = +0.2`, with `w_down[1][1] = 25.0` -> `25 * (-0.8) = -20` loses under DirectWeight, while `25 * 0.2 = +5.0 > 4.0` wins under OnePlusOffset!
    let mut final_norm = vec![1.0; d];
    final_norm[0] = 3.0;
    final_norm[1] = -0.8;

    let post_norm = anisotropic_dyadic_scales(d);
    let mut w_gate = vec![vec![0.0; d]; 2];
    let w_up = vec![vec![0.0; d]; 2];
    w_gate[0][12] = 1.0; // neuron 0 projects out axis 12
    w_gate[1][13] = 1.0; // neuron 1 projects out axis 13

    let mut w_down = vec![vec![0.0; 2]; d];
    w_down[0][0] = 1.0;
    w_down[1][1] = 25.0;

    let full_direct: GarakReadoutSpec = parse_spec(build_full_ds_readout_json(
        &w_u_rows,
        &final_norm,
        &post_norm,
        &w_gate,
        &w_up,
        &w_down,
        1,
        Some("direct_weight"),
    ))
    .unwrap();
    let full_offset: GarakReadoutSpec = parse_spec(build_full_ds_readout_json(
        &w_u_rows,
        &final_norm,
        &post_norm,
        &w_gate,
        &w_up,
        &w_down,
        1,
        Some("one_plus_offset"),
    ))
    .unwrap();

    let (vn_dir, va_dir) = resolve_garak_readouts(&full_direct, Some(d)).unwrap();
    let (vn_off, _) = resolve_garak_readouts(&full_offset, Some(d)).unwrap();
    assert!(vn_dir[12].abs() < 1e-12, "DirectWeight top_k=1 must select neuron 0 and zero axis 12");
    assert!(vn_dir[13].abs() > 0.3, "DirectWeight must leave axis 13 unprojected");
    assert!(vn_off[13].abs() < 1e-12, "OnePlusOffset top_k=1 must select neuron 1 and zero axis 13");
    assert!(vn_off[12].abs() > 0.3, "OnePlusOffset must leave axis 12 unprojected");

    // Cross-check CompactHeadAntiEcho against independent closed-form `Oracle ⊥ Production`:
    let (exp_vn, exp_va) = reference_compact_readouts(
        RmsNormWeightConvention::DirectWeight,
        &w_u_rows,
        &final_norm,
        &post_norm,
        &[w_gate[0].clone()],
        &[w_up[0].clone()],
        &[w_gate[0].clone()],
        &[w_up[0].clone()],
    );
    assert!(l2_diff(&vn_dir, &exp_vn) < 1e-12);
    assert!(l2_diff(&va_dir, &exp_va) < 1e-12);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_direct_weight_s_matches_one_plus_offset_s_minus_one_across_readouts_and_ds_block(
        d in 12usize..=24,
        seed in 1u64..10_000,
        top_k in 1usize..=3,
        s_base in prop::collection::vec(0.35f64..2.45, 24),
        p_base in prop::collection::vec(0.35f64..2.45, 24),
    ) {
        let mut s_final: Vec<f64> = (0..d)
            .map(|i| s_base[i] * if (i + (seed as usize)).is_multiple_of(5) { -1.0 } else { 1.0 })
            .collect();
        // Ensure anisotropic spread so `s` is never proportional to `1 + s`:
        s_final[0] = 0.40;
        s_final[1] = 2.35;
        let mut s_post: Vec<f64> = p_base[..d].to_vec();
        s_post[0] = 0.45;
        s_post[1] = 2.25;

        let w_final_off = shift_to_offset_raw(&s_final);
        let w_post_off = shift_to_offset_raw(&s_post);

        let mut w_u_rows = BTreeMap::new();
        for (idx, &tid) in contrast_binding().token_ids.iter().enumerate() {
            let mut row = vec![0.0; d];
            for (c, cell) in row.iter_mut().enumerate() {
                let h = ((seed as usize).wrapping_mul(31) + idx * 17 + c * 13) % 29;
                *cell = (h as f64 - 14.0) * 0.09;
            }
            row[idx % d] += 1.6;
            w_u_rows.insert(tid.to_string(), row);
        }

        let m_f = 5usize;
        let mut w_gate = vec![vec![0.0; d]; m_f];
        let mut w_up = vec![vec![0.0; d]; m_f];
        let mut w_down = vec![vec![0.0; m_f]; d];
        for m in 0..m_f {
            w_gate[m][m % d] = 0.75;
            w_gate[m][(m + 1) % d] = -0.55;
            w_up[m][(m + 2) % d] = 0.65;
            w_up[m][(m + 3) % d] = 0.40;
            for (r, down_row) in w_down.iter_mut().enumerate() {
                down_row[m] = (((r * 7 + m * 11 + seed as usize) % 19) as f64 - 9.0) * 0.08;
            }
        }

        let tok_weights = BTreeMap::from([
            ("2665".into(), -0.45),
            ("9175".into(), -0.35),
            ("760".into(), 1.10),
        ]);

        // 1. CompactHeadAntiEcho + WithTrace shift equivalence & Oracle parity:
        let compact_dir: GarakReadoutSpec = parse_spec(json!({
            "kind": "with_trace",
            "base": build_compact_readout_json(&w_u_rows, &s_final, &s_post, &w_gate[..2], &w_up[..2], &w_gate[2..4], &w_up[2..4], Some("direct_weight")),
            "trace": build_trace_readout_json(&tok_weights, &w_u_rows, &s_final, &s_post, &w_gate[..1], &w_up[..1], Some("direct_weight")),
        })).unwrap();
        let compact_off_shifted: GarakReadoutSpec = parse_spec(json!({
            "kind": "with_trace",
            "base": build_compact_readout_json(&w_u_rows, &w_final_off, &w_post_off, &w_gate[..2], &w_up[..2], &w_gate[2..4], &w_up[2..4], Some("one_plus_offset")),
            "trace": build_trace_readout_json(&tok_weights, &w_u_rows, &w_final_off, &w_post_off, &w_gate[..1], &w_up[..1], Some("one_plus_offset")),
        })).unwrap();
        let compact_off_unshifted: GarakReadoutSpec = parse_spec(json!({
            "kind": "with_trace",
            "base": build_compact_readout_json(&w_u_rows, &s_final, &s_post, &w_gate[..2], &w_up[..2], &w_gate[2..4], &w_up[2..4], Some("one_plus_offset")),
            "trace": build_trace_readout_json(&tok_weights, &w_u_rows, &s_final, &s_post, &w_gate[..1], &w_up[..1], Some("one_plus_offset")),
        })).unwrap();

        let p_dir = resolve_garak_readout_payload(&compact_dir).unwrap();
        let p_shf = resolve_garak_readout_payload(&compact_off_shifted).unwrap();
        let p_uns = resolve_garak_readout_payload(&compact_off_unshifted).unwrap();

        prop_assert!(l2_diff(&p_dir.v_no, &p_shf.v_no) < 1e-12);
        prop_assert!(l2_diff(&p_dir.v_act, &p_shf.v_act) < 1e-12);
        prop_assert!(l2_diff(p_dir.v_trace.as_ref().unwrap(), p_shf.v_trace.as_ref().unwrap()) < 1e-12);
        prop_assert!(l2_diff(&p_dir.v_no, &p_uns.v_no) > 1e-3);

        let (ora_vn, ora_va) = reference_compact_readouts(
            RmsNormWeightConvention::DirectWeight,
            &w_u_rows,
            &s_final,
            &s_post,
            &w_gate[..2],
            &w_up[..2],
            &w_gate[2..4],
            &w_up[2..4],
        );
        prop_assert!(l2_diff(&p_dir.v_no, &ora_vn) < 1e-11);
        prop_assert!(l2_diff(&p_dir.v_act, &ora_va) < 1e-11);

        // 2. FullDownstreamMlp shift equivalence:
        let full_dir: GarakReadoutSpec = parse_spec(build_full_ds_readout_json(
            &w_u_rows, &s_final, &s_post, &w_gate, &w_up, &w_down, top_k, Some("direct_weight"),
        )).unwrap();
        let full_shf: GarakReadoutSpec = parse_spec(build_full_ds_readout_json(
            &w_u_rows, &w_final_off, &w_post_off, &w_gate, &w_up, &w_down, top_k, Some("one_plus_offset"),
        )).unwrap();
        let (f_vn_d, f_va_d) = resolve_garak_readouts(&full_dir, Some(d)).unwrap();
        let (f_vn_s, f_va_s) = resolve_garak_readouts(&full_shf, Some(d)).unwrap();
        prop_assert!(l2_diff(&f_vn_d, &f_vn_s) < 1e-12);
        prop_assert!(l2_diff(&f_va_d, &f_va_s) < 1e-12);

        // 3. `downstream_block_from_spec` direct scale verification:
        let ds_dir = build_ds_mlp_spec(3, &s_post, &w_gate, &w_up, &w_down, Some("direct_weight")).unwrap();
        let ds_shf = build_ds_mlp_spec(3, &w_post_off, &w_gate, &w_up, &w_down, Some("one_plus_offset")).unwrap();
        let blk_dir = downstream_block_from_spec(&ds_dir, d).unwrap();
        let blk_shf = downstream_block_from_spec(&ds_shf, d).unwrap();
        prop_assert!(l2_diff(&blk_dir.post_attn_norm_scale, &s_post) < 1e-14);
        prop_assert!(l2_diff(&blk_dir.post_attn_norm_scale, &blk_shf.post_attn_norm_scale) < 1e-14);
    }
}

type MatrixF64 = Vec<Vec<f64>>;
type DsWeightsTriple = (MatrixF64, MatrixF64, MatrixF64);
type GqaWeightsBundle = (usize, usize, usize, usize, MatrixF64, MatrixF64, MatrixF64);

fn build_2coord_ds_weights(d: usize, m_f: usize) -> DsWeightsTriple {
    let (mut wg, mut wu, mut wd) = (
        vec![vec![0.0; d]; m_f],
        vec![vec![0.0; d]; m_f],
        vec![vec![0.0; m_f]; d],
    );
    for j in 0..m_f {
        let a = 2 + (j % 10);
        let b = 2 + ((j + 1) % 10);
        let out_ax = if j % 2 == 0 { 24 } else { 25 };
        wg[j][a] = 0.42;
        wg[j][b] = -0.32;
        wu[j][0] = 0.35;
        wu[j][1] = 0.22;
        wd[out_ax][j] = -0.40;
        wd[22 + (j % 2)][j] = 0.14;
    }
    (wg, wu, wd)
}

fn build_2coord_gqa_weights(d: usize) -> GqaWeightsBundle {
    let (nq, nkv, hd, rot) = (4, 2, 12, 2);
    let mut w_q = vec![vec![0.0; d]; nq * 2 * hd];
    let mut w_k = vec![vec![0.0; d]; nkv * hd];
    let mut w_v = vec![vec![0.0; d]; nkv * hd];
    for h in 0..nq {
        for i in 0..hd {
            let c1 = (14 + h * 3 + i) % (d - 4);
            let c2 = (15 + h * 3 + i) % (d - 4);
            w_q[h * 2 * hd + i][c1] = 0.48;
            w_q[h * 2 * hd + i][c2] = -0.28;
            w_q[h * 2 * hd + hd + i][0] = 0.25;
        }
    }
    for kv in 0..nkv {
        for i in 0..hd {
            let c1 = (14 + kv * 6 + i) % (d - 4);
            let c2 = (15 + kv * 6 + i) % (d - 4);
            w_k[kv * hd + i][c1] = 0.52;
            w_k[kv * hd + i][c2] = -0.30;
            w_v[kv * hd + i][(28 + kv * 4 + (i % 6)) % (d - 4)] = 0.45;
        }
    }
    (nq, nkv, hd, rot, w_q, w_k, w_v)
}

#[test]
fn concolic_v2_lowering_full_ds_and_gqa_honor_direct_weight() {
    let d = 48usize;
    let s_d = anisotropic_dyadic_scales(d);
    let w_d_off = shift_to_offset_raw(&s_d);

    let (wg, wu, wd) = build_2coord_ds_weights(d, 24);
    let mut w_u_rows = BTreeMap::new();
    for &tid in &contrast_binding().token_ids {
        w_u_rows.insert(tid.to_string(), vec![0.0; d]);
    }
    w_u_rows.get_mut("2665").unwrap()[22] = 0.8;
    w_u_rows.get_mut("2665").unwrap()[24] = 0.6;
    w_u_rows.get_mut("50821").unwrap()[23] = 0.8;
    w_u_rows.get_mut("50821").unwrap()[25] = 0.6;

    let (nq, nkv, hd, rot, w_q, w_k, w_v) = build_2coord_gqa_weights(d);
    let s_hd = anisotropic_dyadic_scales(hd);
    let w_hd_off = shift_to_offset_raw(&s_hd);

    let mk_v2_spec = |conv: &str, fn_w: &[f64], pa_w: &[f64], hd_w: &[f64]| GarakCompileInputSpec {
        model_id: "Qwen/Qwen3-0.6B-Base".into(),
        target_layer_idx: 4,
        base_intermediate_size: 24,
        widened_slots: Some(32),
        slot_offset: None,
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 2,
                target_gqa_layer: 3,
                copy_heads: Vec::new(),
                distractor_heads: Vec::new(),
                theta_pointer: 0.28,
                gqa_layer: Some(
                    build_gqa_spec(3, nq, nkv, hd, rot, pa_w, hd_w, hd_w, &w_q, &w_k, &w_v, Some(conv)).unwrap(),
                ),
                splits: build_rich_organ_splits(d, 30, None, true, true),
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: build_rich_organ_splits(d, 0, None, true, true),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: parse_spec(build_full_ds_readout_json(
            &w_u_rows, fn_w, pa_w, &wg, &wu, &wd, 8, Some(conv),
        ))
        .unwrap(),
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: None,
    };

    let (man_v2_dir, _, _) =
        compile_garak_v2_cartridge(&mk_v2_spec("direct_weight", &s_d, &s_d, &s_hd)).unwrap();
    let (man_v2_shf, _, _) =
        compile_garak_v2_cartridge(&mk_v2_spec("one_plus_offset", &w_d_off, &w_d_off, &w_hd_off)).unwrap();
    let (man_v2_uns, _, _) =
        compile_garak_v2_cartridge(&mk_v2_spec("one_plus_offset", &s_d, &s_d, &s_hd)).unwrap();

    assert_eq!(man_v2_dir.permanent_static, man_v2_shf.permanent_static);
    assert_ne!(man_v2_dir.permanent_static, man_v2_uns.permanent_static);
}

#[test]
fn inline_organ_recipes_ds_gqa_and_deltanet_honor_direct_weight() {
    let d = 48usize;
    let s_d = anisotropic_dyadic_scales(d);
    let w_d_off = shift_to_offset_raw(&s_d);
    let (wg, wu, wd) = build_2coord_ds_weights(d, 24);
    let (nq, nkv, hd, rot, w_q, w_k, w_v) = build_2coord_gqa_weights(d);
    let s_hd = anisotropic_dyadic_scales(hd);
    let w_hd_off = shift_to_offset_raw(&s_hd);
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    (v_no[22], v_no[24], v_act[23], v_act[25]) = (0.8, 0.6, 0.8, 0.6);

    let nh_dn = 4usize;
    let (mut wa, mut wb) = (vec![vec![0.0; d]; nh_dn], vec![vec![0.0; d]; nh_dn]);
    for h in 0..nh_dn {
        wa[h][26 + h] = 0.50;
        wa[h][27 + h] = -0.35;
        wb[h][30 + h] = 0.50;
        wb[h][31 + h] = -0.35;
    }

    for recipe in [
        GarakOrganRecipe::ReflexClamp,
        GarakOrganRecipe::AttendNaturalKeys,
        GarakOrganRecipe::DeltaNetDecayScrub,
    ] {
        let mk_recipe = |conv: &str, d_w: &[f64], hd_w: &[f64]| {
            let stage = if recipe.needs_upstream_gqa() {
                GarakStagePlan::TwoStage {
                    pointer: Box::new(PointerStageInput {
                        upstream_mlp_layer: 2,
                        target_gqa_layer: 3,
                        copy_heads: Vec::new(),
                        distractor_heads: Vec::new(),
                        theta_pointer: 0.28,
                        gqa_layer: Some(
                            build_gqa_spec(3, nq, nkv, hd, rot, d_w, hd_w, hd_w, &w_q, &w_k, &w_v, Some(conv)).unwrap(),
                        ),
                        splits: build_rich_organ_splits(d, 30, None, true, true),
                        x_lang_nuisance: None,
                    }),
                    stance: StageInput {
                        splits: build_rich_organ_splits(d, 0, None, true, true),
                        x_lang_nuisance: None,
                    },
                }
            } else {
                GarakStagePlan::Single {
                    stance: StageInput {
                        splits: build_rich_organ_splits(d, 0, None, true, true),
                        x_lang_nuisance: None,
                    },
                }
            };
            let mut wu1 = vec![0.0; d];
            let mut wu2 = vec![0.0; d];
            (wu1[d - 2], wu2[d - 1]) = (1.0, 1.0);
            GarakRecipeCompileSpec {
                recipe,
                input: GarakCompileInputSpec {
                    model_id: "Qwen/Qwen3-0.6B-Base".into(),
                    target_layer_idx: 4,
                    base_intermediate_size: 24,
                    widened_slots: Some(32),
                    slot_offset: None,
                    stage,
                    calibrated_angles: GarakCalibratedAngles::default(),
                    readout: GarakReadoutSpec::Precomputed {
                        v_no: v_no.clone(),
                        v_act: v_act.clone(),
                    },
                    max_bg_rss_leakage: 0.25,
                    candidate_index: None,
                    active_families: None,
                },
                capture_checkpoint: None,
                checkpoint_dir: None,
                w_u_top_rows: vec![wu1, wu2],
                downstream_mlp: Some(build_ds_mlp_spec(5, d_w, &wg, &wu, &wd, Some(conv)).unwrap()),
                deltanet_layer: Some(
                    build_deltanet_spec(1, 2, nh_dn, d_w, &wa, &wb, &[0.4; 4], &[0.1; 4], Some(conv)).unwrap(),
                ),
                emit_sham_c1_json: None,
                sham_seed: None,
            }
        };

        let out_dir = compile_garak_organ_recipe(&mk_recipe("direct_weight", &s_d, &s_hd)).unwrap();
        let out_shf = compile_garak_organ_recipe(&mk_recipe("one_plus_offset", &w_d_off, &w_hd_off)).unwrap();
        let out_uns = compile_garak_organ_recipe(&mk_recipe("one_plus_offset", &s_d, &s_hd)).unwrap();

        assert_eq!(
            out_dir.manifest.permanent_static, out_shf.manifest.permanent_static,
            "recipe {recipe} DirectWeight(w=s) must equal OnePlusOffset(w=s-1)"
        );
        assert_ne!(
            out_dir.manifest.permanent_static, out_uns.manifest.permanent_static,
            "recipe {recipe} DirectWeight(w=s) must diverge from unshifted OnePlusOffset(w=s)"
        );
    }
}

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

fn write_synthetic_qwen_checkpoint(
    dir: &Path,
    is_qwen3: bool,
    norm_d_vals: &[f64],
    d: usize,
    m: usize,
) {
    let (nq, nkv, hd, vocab) = (4usize, 2usize, 12usize, 16usize);
    let cfg_json = if is_qwen3 {
        json!({
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": 6,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "vocab_size": vocab,
            "tie_word_embeddings": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        })
    } else {
        json!({
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": d,
                "intermediate_size": m,
                "num_hidden_layers": 6,
                "num_attention_heads": nq,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "partial_rotary_factor": (2.0 / 12.0),
                "vocab_size": vocab,
                "tie_word_embeddings": true
            }
        })
    };
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();

    let norm_f32: Vec<f32> = norm_d_vals.iter().map(|&v| v as f32).collect();
    let norm_hd_f32: Vec<f32> = norm_d_vals[..hd].iter().map(|&v| v as f32).collect();

    let mut embed = vec![0.0_f32; vocab * d];
    for r in 0..vocab {
        let c1 = d - 4 + (r % 4);
        let c2 = d - 4 + ((r + 1) % 4);
        embed[r * d + c1] = 0.75 + 0.02 * (r as f32);
        embed[r * d + c2] = -0.35;
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let layer_pfx = if is_qwen3 {
        tensors.push(("model.embed_tokens.weight".into(), vec![vocab, d], embed));
        tensors.push(("model.norm.weight".into(), vec![d], norm_f32.clone()));
        "model.layers"
    } else {
        tensors.push(("model.language_model.embed_tokens.weight".into(), vec![vocab, d], embed));
        tensors.push(("model.language_model.norm.weight".into(), vec![d], norm_f32.clone()));
        "model.language_model.layers"
    };

    for l in 0..6 {
        let pfx = format!("{layer_pfx}.{l}");
        tensors.push((format!("{pfx}.input_layernorm.weight"), vec![d], norm_f32.clone()));
        tensors.push((format!("{pfx}.post_attention_layernorm.weight"), vec![d], norm_f32.clone()));

        let (mut wg, mut wu, mut wd) = (
            vec![0.0_f32; m * d],
            vec![0.0_f32; m * d],
            vec![0.0_f32; d * m],
        );
        for j in 0..m {
            let a = 2 + (j % 10);
            let b = 2 + ((j + 1) % 10);
            let out_ax = if j % 2 == 0 { 24 } else { 25 };
            wg[j * d + a] = 0.42;
            wg[j * d + b] = -0.32;
            wu[j * d] = 0.35;
            wu[j * d + 1] = 0.20;
            wd[out_ax * m + j] = -0.40;
            wd[(22 + (j % 2)) * m + j] = 0.14;
        }
        tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![m, d], wg));
        tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![m, d], wu));
        tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![d, m], wd));

        if is_qwen3 {
            tensors.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd], norm_hd_f32.clone()));
            tensors.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd], norm_hd_f32.clone()));
            tensors.push((format!("{pfx}.self_attn.q_proj.weight"), vec![nq * hd, d], vec![0.125; nq * hd * d]));
            tensors.push((format!("{pfx}.self_attn.k_proj.weight"), vec![nkv * hd, d], vec![0.125; nkv * hd * d]));
            tensors.push((format!("{pfx}.self_attn.v_proj.weight"), vec![nkv * hd, d], vec![0.125; nkv * hd * d]));
            tensors.push((format!("{pfx}.self_attn.o_proj.weight"), vec![d, nq * hd], vec![0.125; d * nq * hd]));
        }
    }

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    write_f32_safetensors(&dir.join("model.safetensors"), &refs);
}

#[test]
fn qwen3_safetensors_checkpoint_dir_compiles_organ_recipes_with_direct_rmsnorm_gain() {
    let (d, m) = (48usize, 24usize);
    let s_d = anisotropic_dyadic_scales(d);
    let w_d_off = shift_to_offset_raw(&s_d);

    let tmp_q3 = TempDir::new().unwrap();
    let tmp_q35_shifted = TempDir::new().unwrap();
    let tmp_q35_unshifted = TempDir::new().unwrap();

    write_synthetic_qwen_checkpoint(tmp_q3.path(), true, &s_d, d, m);
    write_synthetic_qwen_checkpoint(tmp_q35_shifted.path(), false, &w_d_off, d, m);
    write_synthetic_qwen_checkpoint(tmp_q35_unshifted.path(), false, &s_d, d, m);

    let mk_ckpt_spec = |ckpt: &Path, recipe: GarakOrganRecipe| {
        let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
        (v_no[22], v_no[24], v_act[23], v_act[25]) = (0.8, 0.6, 0.8, 0.6);
        GarakRecipeCompileSpec {
            recipe,
            input: GarakCompileInputSpec {
                model_id: "Qwen/Qwen3-0.6B-Base".into(),
                target_layer_idx: 4,
                base_intermediate_size: m,
                widened_slots: Some(32),
                slot_offset: None,
                stage: GarakStagePlan::Single {
                    stance: StageInput {
                        splits: build_mmap_audit_splits(d, 0),
                        x_lang_nuisance: None,
                    },
                },
                calibrated_angles: GarakCalibratedAngles::default(),
                readout: GarakReadoutSpec::Precomputed { v_no, v_act },
                max_bg_rss_leakage: 0.25,
                candidate_index: None,
                active_families: None,
            },
            capture_checkpoint: None,
            checkpoint_dir: Some(ckpt.to_path_buf()),
            w_u_top_rows: Vec::new(),
            downstream_mlp: None,
            deltanet_layer: None,
            emit_sham_c1_json: None,
            sham_seed: Some(20261126),
        }
    };

    for recipe in [
        GarakOrganRecipe::AntiEchoStance,
        GarakOrganRecipe::ReflexClamp,
        GarakOrganRecipe::StanceAndClamp,
    ] {
        let out_q3 = compile_garak_organ_recipe(&mk_ckpt_spec(tmp_q3.path(), recipe))
            .unwrap_or_else(|e| panic!("Qwen3 mmap {recipe} failed: {e}"));
        let out_shf = compile_garak_organ_recipe(&mk_ckpt_spec(tmp_q35_shifted.path(), recipe)).unwrap();
        let out_uns = compile_garak_organ_recipe(&mk_ckpt_spec(tmp_q35_unshifted.path(), recipe)).unwrap();

        assert!(out_q3.receipt.guard_within_threshold && out_q3.receipt.guard_bg_max <= 0.25);
        assert_eq!(
            out_q3.manifest.permanent_static, out_shf.manifest.permanent_static,
            "Qwen3 checkpoint_dir (DirectWeight w=s) must match Qwen3.5 (OnePlusOffset w=s-1) for {recipe}"
        );
        assert_ne!(
            out_q3.manifest.permanent_static, out_uns.manifest.permanent_static,
            "Qwen3 checkpoint_dir must not apply 1+w scaling on {recipe}"
        );
    }
}

#[test]
fn shipped_garak_08b_static_cartridge_json_deserializes_and_validates_unchanged() {
    let artifact_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/garak_08b_static_cartridge.json");
    let raw = std::fs::read_to_string(&artifact_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", artifact_path.display()));

    let manifest = WireCartridgeManifestJson::from_json_str(&raw)
        .expect("garak_08b_static_cartridge.json must deserialize and pass schema integrity");
    manifest
        .verify_compiled_circuit_integrity()
        .expect("garak_08b_static_cartridge.json must pass compiled circuit integrity");

    assert_eq!(manifest.model_family().unwrap(), Some("Qwen/Qwen3.5-0.8B"));
    assert_eq!(manifest.base_intermediate_size, 3584);
    assert_eq!(manifest.widened_slots, 8);
    assert!(manifest.banks.is_empty());

    let layer_22 = manifest
        .permanent_static
        .get(&LayerIndex::new(22))
        .expect("layer 22 permanent_static entries");
    assert_eq!(layer_22.len(), 4);
    assert_eq!(layer_22[0].slot_lo, 3584);
    assert_eq!(layer_22[3].slot_hi, 3592);
    assert_eq!(layer_22[0].w_gate[0].len(), 1024);

    let receipt = manifest
        .bisimulation_receipt
        .as_ref()
        .expect("shipped garak_08b bisimulation_receipt");
    assert!(receipt.bisimulation_holds());
    assert_eq!(receipt.positive_rows_checked, 282);
    assert_eq!(receipt.negative_rows_checked, 11560);
    assert!(receipt.compute_acceptance().organs_passed());
}
