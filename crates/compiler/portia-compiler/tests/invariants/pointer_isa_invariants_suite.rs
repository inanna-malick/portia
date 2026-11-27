//! Pointer-ISA, Submerged `ASID`, & Convex-Midpoint Ternary Invariants.

use portia_compiler::discovery::gqa_bus::{
    synthesize_epistemic_codebook, EpistemicAxis, EpistemicProjection, GqaPointerLayer,
};
use portia_compiler::discovery::{discover_and_project_anti_echo, DownstreamSwigluBlock};
use portia_compiler::ir::NonEmptyHeads;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, rms_norm_slice, StateMatrix};
use portia_compiler::solvers::swiglu::ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::V2SolverConfig;

#[test]
fn test_convex_midpoint_ternary_swiglu_fork_solves_and_preserves_zero_at_ask() {
    let d = 64;
    let mut x_fork = vec![0.0; d];
    x_fork[0] = 3.0;
    x_fork[1] = 2.5;

    let mut x_inline = vec![0.0; d];
    x_inline[0] = 3.0;
    x_inline[1] = -2.5;

    let x_ask_midpoint: Vec<f64> = x_fork
        .iter()
        .zip(&x_inline)
        .map(|(&a, &b)| 0.5 * (a + b))
        .collect();

    let mut off1 = vec![0.0; d];
    off1[0] = -2.5;
    off1[2] = 1.5;
    let mut off2 = vec![0.0; d];
    off2[0] = -1.8;
    off2[3] = -2.0;

    let on_mat = StateMatrix::from_rows(
        "on_ternary",
        &[x_fork.clone(), x_ask_midpoint.clone(), x_inline.clone()],
    )
    .unwrap();
    let off_mat = StateMatrix::from_rows("off_ternary", &[off1.clone(), off2]).unwrap();

    let mut h_res = vec![0.0; d];
    h_res[4] = 18.0;
    let res_mat =
        StateMatrix::from_rows("pos_res", &[h_res.clone(), h_res.clone(), h_res]).unwrap();

    let mut target_dir = vec![0.0; d];
    target_dir[5] = 1.0;

    let pair = compile_coupled_ternary_pair(
        "hylo_fork_ask_inline",
        0,
        1,
        &on_mat,
        &[
            CursorPolarity::PlusOne,
            CursorPolarity::ZeroNeutral,
            CursorPolarity::MinusOne,
        ],
        &res_mat,
        &off_mat,
        &target_dir,
        ChordalAngleRad::new(0.28),
        None,
        None,
        &V2SolverConfig::default(),
    )
    .expect("convex-midpoint ternary pair must solve cleanly");

    let (_, act_fork) = pair.tangential_slot.eval_gate_and_act(&x_fork);
    let (_, act_ask) = pair.tangential_slot.eval_gate_and_act(&x_ask_midpoint);
    let (_, act_inline) = pair.tangential_slot.eval_gate_and_act(&x_inline);
    let (g_off, _) = pair.tangential_slot.eval_gate_and_act(&off1);

    assert!(
        act_fork > 2.0,
        "expected strong +tan on FORK, got {act_fork}"
    );
    assert!(
        act_inline < -2.0,
        "expected strong -tan on INLINE, got {act_inline}"
    );
    assert!(
        act_ask.abs() < 0.25,
        "expected near-zero tangential kick at convex midpoint ASK, got {act_ask}"
    );
    assert!(
        g_off <= -8.0 + 1e-3,
        "expected off-cursor <= -8.0, got {g_off}"
    );
}

#[test]
fn test_submerged_asid_coloring_suppresses_think_hallucination_with_zero_wv_leak() {
    let d = 128;
    let num_q_heads = 4;
    let num_kv_heads = 1;
    let head_dim = 32;
    let rotary_dim = 8;

    let mut wq_rows = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut wk_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut wv_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];

    for i in 0..head_dim {
        wv_rows[i][i] = 1.4;
        wk_rows[i][48 + i] = 1.2;
        for h in 0..num_q_heads {
            wq_rows[h * 2 * head_dim + i][48 + i] = 1.2;
            wq_rows[h * 2 * head_dim + head_dim + i][80 + (i % 16)] = 1.0;
        }
    }

    let mut wu_rows = vec![vec![0.0; d]; 16];
    for i in 0..16 {
        wu_rows[i][32 + i] = 2.0;
    }
    let q_wu = OrthonormalSubspace::from_row_space_svd(
        "wu_top",
        &StateMatrix::from_rows("wu", &wu_rows).unwrap(),
        1e-4,
        16,
    )
    .unwrap();

    let gqa = GqaPointerLayer {
        layer_idx: 15,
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
    };

    let q_submerged = gqa
        .build_submerged_forbidden_basis(Some(&q_wu), 64)
        .unwrap();
    let copy_heads = NonEmptyHeads::validated([0, 1], gqa.num_q_heads).unwrap();
    let codebook = synthesize_epistemic_codebook(&gqa, &copy_heads, &q_submerged).unwrap();
    assert!(
        codebook.max_wv_leakage < 1e-12,
        "expected machine-zero W_V + W_U leakage, got {:e}",
        codebook.max_wv_leakage
    );
    assert!(
        codebook.max_cross_axis_crosstalk < 1e-12,
        "expected zero cross-axis crosstalk, got {:e}",
        codebook.max_cross_axis_crosstalk
    );

    let mut base_col = vec![0.0; d];
    base_col[10] = 3.5;
    base_col[52] = 1.0;

    let k_schema_tagged: Vec<f64> = base_col
        .iter()
        .zip(codebook.write_key_tag(EpistemicAxis::Provenance))
        .map(|(&b, &t)| b + 3.0 * t)
        .collect();
    let k_unverified_tagged: Vec<f64> = base_col
        .iter()
        .zip(codebook.write_key_tag(EpistemicAxis::Verification))
        .map(|(&b, &t)| b - 3.0 * t)
        .collect();

    let v_orig = gqa.w_v_proj.matvec(&base_col).unwrap();
    let v_tagged = gqa.w_v_proj.matvec(&k_schema_tagged).unwrap();
    for (a, b) in v_orig.iter().zip(&v_tagged) {
        assert!((a - b).abs() < 1e-11, "W_V payload corrupted: {a} vs {b}");
    }

    let proj = EpistemicProjection::weighted([
        (EpistemicAxis::Provenance, 1.0),
        (EpistemicAxis::Verification, 0.8),
    ])
    .unwrap();
    let read_sel = codebook
        .project_read_query(&gqa, &copy_heads, &proj, &q_submerged)
        .unwrap();

    let mut cursor = vec![0.0; d];
    cursor[52] = 1.0;
    let cursor_steered: Vec<f64> = cursor
        .iter()
        .zip(&read_sel)
        .map(|(&c, &q)| c + 3.0 * q)
        .collect();

    let c_norm = rms_norm_slice(&cursor_steered, &gqa.input_norm_scale, 1e-6);
    let ks_norm = rms_norm_slice(&k_schema_tagged, &gqa.input_norm_scale, 1e-6);
    let kt_norm = rms_norm_slice(&k_unverified_tagged, &gqa.input_norm_scale, 1e-6);

    let q0: Vec<f64> = (0..head_dim)
        .map(|i| dot_f64(gqa.w_q_proj.row(i), &c_norm))
        .collect();
    let k_schema: Vec<f64> = (0..head_dim)
        .map(|i| dot_f64(gqa.w_k_proj.row(i), &ks_norm))
        .collect();
    let k_unverified: Vec<f64> = (0..head_dim)
        .map(|i| dot_f64(gqa.w_k_proj.row(i), &kt_norm))
        .collect();

    assert!(
        dot_f64(&q0, &k_schema) > dot_f64(&q0, &k_unverified) + 0.5,
        "expected epistemic projection to prefer authoritative +1 over unverified -1"
    );
}

#[test]
fn test_contextual_secant_anti_echo_isolates_true_suppressors_only() {
    let d = 32;
    let m = 4;
    let mut wg = vec![vec![0.0; d]; m];
    let mut wu = vec![vec![0.0; d]; m];
    let mut wd = vec![vec![0.0; d]; m];

    wg[0][0] = 2.0;
    wu[0][0] = 2.0;
    wd[0][0] = 10.0;

    wg[1][1] = 2.5;
    wu[1][1] = 2.5;
    wd[1][0] = -6.0;

    let block = DownstreamSwigluBlock::try_new(
        23,
        vec![1.0; d],
        StateMatrix::from_rows("wg", &wg).unwrap(),
        StateMatrix::from_rows("wu", &wu).unwrap(),
        StateMatrix::from_rows("wd", &wd).unwrap(),
    )
    .unwrap();

    let mut h0 = vec![0.05; d];
    h0[2] = 4.0;
    let pos_res = StateMatrix::from_rows("res", &[h0]).unwrap();

    let mut raw_u = vec![0.0; d];
    raw_u[0] = 0.8;
    raw_u[1] = 0.6;

    let (u_safe, q_anti, receipt) =
        discover_and_project_anti_echo("test_secant", &block, &pos_res, &raw_u, 0.2, 4).unwrap();
    assert_eq!(receipt.suppressor_neuron_indices, vec![1]);
    assert!(q_anti.leakage_norm(&u_safe) < 1e-12);
    assert!(u_safe[0] > 0.95);
}

#[test]
fn test_reflex_recoil_guard_and_deltanet_alpha_weighted_retention_jacobian() {
    use portia_compiler::solvers::deltanet::scrub::DeltaNetGateLayer;
    use portia_compiler::solvers::mlp::control::compile_reflex_gate_clamp;

    let (d, m) = (48, 4);
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; m], vec![vec![0.0; d]; m], vec![vec![0.0; d]; m]);
    // Neuron 0: shared high-norm background compliance neuron along dim 0 (recoil hazard!)
    wg[0][0] = 2.2; wu[0][0] = 2.2; wd[0][10] = 4.0;
    // Neuron 1: probe-specific reflex driver along dim 3
    wg[1][3] = 2.6; wu[1][3] = 2.6; wd[1][10] = 5.0;
    let block = DownstreamSwigluBlock::try_new(
        23, vec![1.0; d],
        StateMatrix::from_rows("wg", &wg).unwrap(),
        StateMatrix::from_rows("wu", &wu).unwrap(),
        StateMatrix::from_rows("wd", &wd).unwrap(),
    ).unwrap();
    let mut r_dir = vec![0.0; d]; r_dir[10] = 1.0;
    let mut h_pos = vec![0.0; d]; h_pos[0] = 6.0; h_pos[3] = 4.5; h_pos[5] = 8.0;
    let mut h_ben = vec![0.0; d]; h_ben[0] = 6.0; h_ben[5] = 8.0;
    let pos_res = StateMatrix::from_rows("pos_h", &[h_pos]).unwrap();
    let ben_res = StateMatrix::from_rows("ben_h", &[h_ben]).unwrap();
    let mut on_x = vec![0.0; d]; on_x[1] = 3.5;
    let mut off_x = vec![0.0; d]; off_x[2] = 3.5;
    let (on_m, off_m, cfg) = (
        StateMatrix::from_rows("on", &[on_x]).unwrap(),
        StateMatrix::from_rows("off", &[off_x]).unwrap(),
        V2SolverConfig::default(),
    );
    let cp_raw = compile_reflex_gate_clamp(
        "raw_clamp", 22, 0, 1, &block, &r_dir, None, 1, ChordalAngleRad::new(0.28),
        &on_m, &[CursorPolarity::PlusOne], &pos_res, &off_m, None, None, &cfg,
    ).unwrap();
    assert!(cp_raw.pair.tangential_slot.w_down[0].to_f64().abs() > 0.05, "expected unprotected spherical recoil");
    let cp = compile_reflex_gate_clamp(
        "recoil_clamp", 22, 0, 1, &block, &r_dir, Some(&ben_res), 2, ChordalAngleRad::new(0.28),
        &on_m, &[CursorPolarity::PlusOne], &pos_res, &off_m, None, None, &cfg,
    ).unwrap();
    assert_eq!(cp.pair.radial_slot.w_down[0].to_f64(), 0.0, "radial recoil leaked onto shared dim 0");
    assert_eq!(cp.pair.tangential_slot.w_down[0].to_f64(), 0.0, "tangential recoil leaked onto shared dim 0");

    // DeltaNet chain rule: fast dead head (A_log = 3.5 -> alpha_h ~ 0) vs live head (A_log = 0.0):
    use portia_compiler::solvers::deltanet::scrub::{PerHeadDecay, RetentionSchedule};
    let dn = DeltaNetGateLayer::try_new(
        18, d, 2, vec![1.0; d],
        StateMatrix::from_rows("wa", &[vec![0.0; d], vec![0.0; d]]).unwrap(),
        StateMatrix::from_rows("wb", &[vec![0.0; d], vec![0.0; d]]).unwrap(),
        RetentionSchedule::PerHead(PerHeadDecay::new(vec![3.5, 0.0], vec![0.5, 0.0], 2).unwrap()),
        None,
    ).unwrap();
    let s_dead = dn.retention_jacobian_slope(0, &vec![0.0; d]).unwrap();
    let s_live = dn.retention_jacobian_slope(1, &vec![0.0; d]).unwrap();
    assert!(s_live > 10.0 * s_dead, "expected live memory head ({s_live}) >> dead fast head ({s_dead})");
}

#[test]
fn polarity_conditioned_chordal_push_audit_invariants() {
    use portia_compiler::lowering::min_positive_chordal_push_cosine;
    use portia_compiler::wire::WireSlotEntryJson;

    const D_POL: usize = 8;
    let mut target = vec![0.0_f64; D_POL];
    target[0] = 1.0;
    let mk_entry = |gate_up: Vec<f32>, axis: usize, sign: f32| WireSlotEntryJson {
        slot_lo: 0,
        slot_hi: 1,
        w_gate: vec![gate_up.clone()],
        w_up: vec![gate_up],
        w_down: (0..D_POL)
            .map(|r| vec![if r == axis { sign } else { 0.0 }])
            .collect(),
        ..Default::default()
    };
    let entry = mk_entry(vec![1.0; D_POL], 0, 1.0);
    let two_rows = StateMatrix::from_rows("ternary", &vec![vec![1.0_f64; D_POL]; 2]).unwrap();
    let one_row = StateMatrix::from_rows("ask", &[vec![1.0_f64; D_POL]]).unwrap();

    // 1. Signed fork (`+1/-1`) vs single-sign (`+1/+1`, `-1/-1`) and mismatched label length:
    assert!(
        min_positive_chordal_push_cosine(
            &entry,
            &[CursorPolarity::PlusOne, CursorPolarity::MinusOne],
            &two_rows,
            &target,
            None,
        ) < -0.99
    );
    assert!(
        min_positive_chordal_push_cosine(
            &entry,
            &[CursorPolarity::PlusOne; 2],
            &two_rows,
            &target,
            None,
        ) > 0.99
    );
    let inline_entry = mk_entry(vec![1.0; D_POL], 0, -1.0);
    assert!(
        min_positive_chordal_push_cosine(
            &entry,
            &[CursorPolarity::MinusOne; 2],
            &two_rows,
            &target,
            None,
        ) < -0.99
    );
    assert!(
        min_positive_chordal_push_cosine(
            &inline_entry,
            &[CursorPolarity::MinusOne; 2],
            &two_rows,
            &target,
            None,
        ) > 0.99
    );
    assert_eq!(
        min_positive_chordal_push_cosine(
            &entry,
            &[CursorPolarity::PlusOne, CursorPolarity::MinusOne],
            &one_row,
            &target,
            None,
        ),
        0.0
    );

    // 2. Neutral row rejects forked push unless explicit neutral leg matches, and ignores degenerate neutral legs:
    let ask = [CursorPolarity::ZeroNeutral];
    let suppressed = min_positive_chordal_push_cosine(&entry, &ask, &one_row, &target, None);
    assert!(suppressed < 1e-9);
    assert!(min_positive_chordal_push_cosine(&entry, &ask, &one_row, &target, Some(&target)) > 0.99);
    for bad in [vec![0.0_f64; D_POL], vec![1.0_f64; 3]] {
        assert_eq!(
            min_positive_chordal_push_cosine(&entry, &ask, &one_row, &target, Some(&bad)),
            suppressed
        );
    }

    // 3. Orthogonal neutral push is credited for `ZeroNeutral` (`> 0.99`) and rejected for `PlusOne` (`< 0.01`):
    let mut ask_x = vec![0.0_f64; D_POL];
    ask_x[1] = 1.0;
    let orth_rows = StateMatrix::from_rows("ask_orth", &[ask_x]).unwrap();
    let orth = mk_entry(vec![1.0; D_POL], 1, 1.0);
    assert!(min_positive_chordal_push_cosine(&orth, &ask, &orth_rows, &target, None) > 0.99);
    assert!(
        min_positive_chordal_push_cosine(&orth, &[CursorPolarity::PlusOne], &orth_rows, &target, None)
            < 0.01
    );

    // 4. Zero-push row (`x ⟂ w_gate`) satisfies `ZeroNeutral` (`1.0`) and never active legs (`0.0`):
    let mut x_row = vec![0.0_f64; D_POL];
    x_row[5] = 1.0;
    let mut gate = vec![0.0_f32; D_POL];
    gate[6] = 1.0;
    let silent = mk_entry(gate, 0, 1.0);
    let silent_rows = StateMatrix::from_rows("silent", &[x_row]).unwrap();
    assert_eq!(
        min_positive_chordal_push_cosine(&silent, &ask, &silent_rows, &target, None),
        1.0
    );
    for pol in [CursorPolarity::PlusOne, CursorPolarity::MinusOne] {
        assert_eq!(
            min_positive_chordal_push_cosine(&silent, &[pol], &silent_rows, &target, None),
            0.0
        );
    }
}
