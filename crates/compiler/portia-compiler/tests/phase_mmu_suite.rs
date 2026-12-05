//! Integration & invariant suite for `portia_compiler::phase_mmu` rescued primitives:
//! `synthesize_joint_kv_4color_codebook` and `compile_intra_phase_cursor_slot`.

use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, rms_norm_slice, StateMatrix};
use portia_compiler::phase_mmu::{
    compile_intra_phase_cursor_slot, synthesize_joint_kv_4color_codebook, IntraPhaseCursorCapture,
    PhaseMmuSegment,
};
use portia_compiler::solvers::V2SolverConfig;

fn build_two_kv_group_gqa(d: usize) -> GqaPointerLayer {
    let (num_q_heads, num_kv_heads, head_dim, rotary_dim) = (4usize, 2usize, 32usize, 8usize);
    let mut wq_rows = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut wk_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut wv_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];
    for g in 0..num_kv_heads {
        for i in 0..head_dim {
            wv_rows[g * head_dim + i][(g * head_dim + i) % 64] = 1.3;
            wk_rows[g * head_dim + i][80 + ((g * 7 + i) % 48)] = 1.25;
        }
    }
    for h in 0..num_q_heads {
        let g = h / 2;
        for i in 0..head_dim {
            wq_rows[h * 2 * head_dim + i][80 + ((g * 7 + i) % 48)] = 1.25;
            wq_rows[h * 2 * head_dim + head_dim + i][80 + ((h * 11 + i) % 48)] = 1.1;
        }
    }
    GqaPointerLayer {
        layer_idx: 19,
        hidden_dim: d,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        input_norm_scale: vec![1.0; d],
        q_norm_scale: vec![1.0; head_dim],
        k_norm_scale: vec![1.0; head_dim],
        w_q_proj: StateMatrix::from_rows("wq", &wq_rows).unwrap(),
        w_k_proj: StateMatrix::from_rows("wk", &wk_rows).unwrap(),
        w_v_proj: StateMatrix::from_rows("wv", &wv_rows).unwrap(),
    }
}

#[test]
fn joint_kv_4color_codebook_and_intra_phase_cursor_slot_hold_submerged_invariants() {
    let (d, head_dim) = (128usize, 32usize);
    let mut wu_rows = vec![vec![0.0; d]; 16];
    for i in 0..16 {
        wu_rows[i][64 + i] = 2.0;
    }
    let q_wu = OrthonormalSubspace::from_row_space_svd(
        "wu16",
        &StateMatrix::from_rows("wu", &wu_rows).unwrap(),
        1e-5,
        16,
    )
    .unwrap();
    let gqa = build_two_kv_group_gqa(d);
    let q_sub = gqa
        .build_submerged_forbidden_basis(Some(&q_wu), gqa.w_v_proj.nrows())
        .unwrap();
    let mut cursor_ref = vec![0.0; d];
    cursor_ref[82] = 2.0;

    let codebook =
        synthesize_joint_kv_4color_codebook(&gqa, &[0, 2], &[1, 3], &cursor_ref, &q_sub).unwrap();
    assert!(codebook.max_submerged_leakage < 1e-12);
    for a in 0..4 {
        for b in (a + 1)..4 {
            assert!(dot_f64(&codebook.write_key_tags[a], &codebook.write_key_tags[b]).abs() < 1e-10);
        }
    }

    let base_tok = vec![0.1; d];
    let tag = |seg: PhaseMmuSegment| -> Vec<f64> {
        base_tok
            .iter()
            .zip(&codebook.write_key_tags[seg as usize])
            .map(|(&x, &t)| x + 3.0 * t)
            .collect()
    };
    let k_obs = rms_norm_slice(&tag(PhaseMmuSegment::VerifiedObservation), &gqa.input_norm_scale, 1e-6);
    let k_usr = rms_norm_slice(&tag(PhaseMmuSegment::UserPresupposition), &gqa.input_norm_scale, 1e-6);
    let k_thk = rms_norm_slice(&tag(PhaseMmuSegment::EphemeralScratchpad), &gqa.input_norm_scale, 1e-6);
    let q_cur: Vec<f64> = base_tok
        .iter()
        .zip(&codebook.read_query_selectors[PhaseMmuSegment::VerifiedObservation as usize])
        .map(|(&x, &q)| x + 3.0 * q)
        .collect();
    let q_in = rms_norm_slice(&q_cur, &gqa.input_norm_scale, 1e-6);
    let proj = |mat: &StateMatrix, x: &[f64]| -> Vec<f64> {
        (0..head_dim).map(|i| dot_f64(mat.row(i), x)).collect()
    };
    let q0 = proj(&gqa.w_q_proj, &q_in);
    assert!(dot_f64(&q0, &proj(&gqa.w_k_proj, &k_obs)) > dot_f64(&q0, &proj(&gqa.w_k_proj, &k_usr)) + 0.4);
    assert!(dot_f64(&q0, &proj(&gqa.w_k_proj, &k_obs)) > dot_f64(&q0, &proj(&gqa.w_k_proj, &k_thk)) + 0.4);

    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for r in 0..4 {
        let mut xp = vec![0.05 * (r as f64); d];
        xp[0] = 3.0;
        xp[4] = 4.5;
        pos.push(xp);
        for k in 0..5 {
            let mut xn = vec![0.03 * ((r + k) as f64); d];
            xn[0] = 3.0;
            xn[8 + k] = 3.5;
            neg.push(xn);
        }
    }
    let capture = IntraPhaseCursorCapture {
        on_cursor_pre_mlp: StateMatrix::from_rows("on", &pos).unwrap(),
        off_cursor_pre_mlp: StateMatrix::from_rows("off", &neg).unwrap(),
    };
    let compiled = compile_intra_phase_cursor_slot(
        "obs_write",
        0,
        &capture,
        12.0,
        &codebook.write_key_tags[PhaseMmuSegment::VerifiedObservation as usize],
        1.8,
        None,
        &V2SolverConfig::default(),
    )
    .unwrap();
    assert!(compiled.min_pos_gate_bf16 > 2.0);
    assert!(compiled.max_neg_gate_bf16 <= -6.0);
    assert!(compiled.min_pos_chordal_cosine > 0.99);
}
