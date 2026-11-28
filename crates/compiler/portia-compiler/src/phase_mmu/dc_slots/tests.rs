use super::*;

#[test]
fn strict_dc_slot_and_exact_bf16_zero_slot_enforce_pos0_and_subnormal_silence() {
    let d = 8;
    let mut x0 = vec![0.0_f64; d];
    x0[0] = -0.44 * 484.0;
    x0[1] = (1.0_f64 - 0.44 * 0.44).sqrt() * 484.0;
    let pos0 = StateMatrix::from_rows("pos0", &[x0]).expect("pos0");
    let fit = StateMatrix::from_rows(
        "fit",
        &[
            vec![123.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![123.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )
    .expect("fit");
    let mut dir = vec![0.0_f64; d];
    dir[4] = 1.0;

    let (strict_slot, cert) = compile_strict_dc_slot(
        "strict_dc_test",
        0,
        &pos0,
        &fit,
        None,
        None,
        100.0,
        &dir,
        4.0,
        0.25,
    )
    .expect("strict dc slot");
    assert!(cert.worst_pos0_margin_bf16 > 0.0);
    let (g0, a0) = strict_slot.eval_gate_and_act(pos0.row(0));
    assert!(g0 >= 3.9 && a0 > 0.0);

    let on_st = StateMatrix::from_rows(
        "on",
        &[
            vec![10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![10.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        ],
    )
    .expect("on");
    let off_st = StateMatrix::from_rows(
        "off",
        &[
            vec![-10.0, 48.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 12.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )
    .expect("off");

    let zero_slot = compile_bf16_zero_slot(
        "bf16_zero_test",
        0,
        &on_st,
        &off_st,
        50.0,
        &dir,
        0.2,
        None,
        &V2SolverConfig::default(),
        ExactBf16ZeroConfig::default(),
    )
    .expect("exact bf16 zero slot");
    let (off_l2, zero_frac, max_g) = eval_deployed_bf16_swiglu_column(
        &off_st,
        &zero_slot.w_gate,
        &zero_slot.w_up,
        &zero_slot.w_down,
    )
    .expect("eval off");
    assert_eq!(off_l2, 0.0);
    assert_eq!(zero_frac, 1.0);
    assert!(max_g <= -100.0);
}

#[test]
fn one_sided_gate_margin_avoids_band_pinch_and_compensates_post_silu_up() {
    let d = 16;
    let mut dir = vec![0.0_f64; d];
    dir[6] = 1.0;

    // Row 0 has 1x causal signal (+12 along e_0); Row 1 has 2.5x causal signal (+30 along e_0).
    // Two-sided band clamps both near +3.2; one-sided margin >= 35 lets Row 1 exceed +80 freely
    // while compensating w_up per row so deployed bf16 write L2 stays matched to target_mag!
    let mut r0 = vec![0.0_f64; d];
    r0[0] = 12.0;
    r0[2] = 4.0;
    let mut r1 = vec![0.0_f64; d];
    r1[0] = 30.0;
    r1[3] = 4.0;
    let on_st = StateMatrix::from_rows("on_onesided", &[r0, r1]).expect("on");

    let mut n0 = vec![0.0_f64; d];
    n0[0] = -12.0;
    n0[1] = 20.0;
    let mut n1 = vec![0.0_f64; d];
    n1[1] = 25.0;
    let off_st = StateMatrix::from_rows("off_onesided", &[n0, n1]).expect("off");

    let ctrl = compile_bf16_zero_slot(
        "ctrl_twosided",
        0,
        &on_st,
        &off_st,
        420.0,
        &dir,
        0.20,
        None,
        &V2SolverConfig::default(),
        ExactBf16ZeroConfig::default(),
    )
    .expect("ctrl slot");
    let (g_ctrl_1, _) = ctrl.eval_gate_and_act(on_st.row(1));
    assert!(g_ctrl_1 < 6.0, "two-sided band pinched g_ctrl_1={g_ctrl_1}");

    let wit = compile_bf16_zero_slot_with_options(
        "wit_onesided",
        0,
        &on_st,
        &off_st,
        420.0,
        &dir,
        0.20,
        None,
        &V2SolverConfig::default(),
        ExactBf16ZeroConfig::default(),
        Bf16ZeroSlotOptions {
            min_positive_gate_margin: Some(35.0),
            universal_positive_w_up_carrier: false,
        },
    )
    .expect("one-sided slot");

    let (g_wit_0, act_wit_0) = wit.eval_gate_and_act(on_st.row(0));
    let (g_wit_1, act_wit_1) = wit.eval_gate_and_act(on_st.row(1));
    assert!(g_wit_0 >= 34.5, "expected g_wit_0 >= 34.5, got {g_wit_0}");
    assert!(
        g_wit_1 > 75.0,
        "expected un-pinched g_wit_1 > 75.0, got {g_wit_1}"
    );
    // Target write mag = 0.20 * 420.0 = 84.0; both rows stay tightly compensated near 84.0!
    assert!(
        (act_wit_0 - 84.0).abs() <= 15.0 && (act_wit_1 - 84.0).abs() <= 15.0,
        "expected post-SiLU compensated acts near 84.0, got ({act_wit_0:.2}, {act_wit_1:.2})"
    );

    let (off_l2, zero_frac, max_g) =
        eval_deployed_bf16_swiglu_column(&off_st, &wit.w_gate, &wit.w_up, &wit.w_down)
            .expect("eval off");
    assert_eq!(off_l2, 0.0);
    assert_eq!(zero_frac, 1.0);
    assert!(max_g <= -100.0);
}

#[test]
fn universal_positive_w_up_carrier_eliminates_silu_trough_sign_inversion_false_fires() {
    let d = 8;
    // Common RMSNorm carrier axis `x[1] = 20.0 > 0` across both `on` and `off`, while `x[0]` flips sign!
    let on_st = StateMatrix::from_rows(
        "on_trough",
        &[
            vec![10.0, 20.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![10.0, 20.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )
    .expect("on_st");
    let off_st = StateMatrix::from_rows(
        "off_trough",
        &[
            vec![-30.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-30.0, 20.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )
    .expect("off_st");
    let mut dir = vec![0.0_f64; d];
    dir[5] = 1.0;

    let ctrl = compile_bf16_zero_slot_with_options(
        "ctrl_no_univ_up",
        0,
        &on_st,
        &off_st,
        100.0,
        &dir,
        0.25,
        None,
        &V2SolverConfig::default(),
        ExactBf16ZeroConfig::default(),
        Bf16ZeroSlotOptions {
            min_positive_gate_margin: Some(12.0),
            universal_positive_w_up_carrier: false,
        },
    )
    .expect("ctrl");

    let wit = compile_bf16_zero_slot_with_options(
        "wit_univ_up",
        0,
        &on_st,
        &off_st,
        100.0,
        &dir,
        0.25,
        None,
        &V2SolverConfig::default(),
        ExactBf16ZeroConfig::default(),
        Bf16ZeroSlotOptions {
            min_positive_gate_margin: Some(12.0),
            universal_positive_w_up_carrier: true,
        },
    )
    .expect("wit");

    // Verify `w_up_bf16 · x > 0` across ALL `on` and `off` rows on `[witness]`:
    for st in [&on_st, &off_st] {
        for r in 0..st.nrows() {
            let u_proj: f64 = st
                .row(r)
                .iter()
                .zip(wit.w_up.iter())
                .map(|(&x, &w)| bf16::from_f64(x).to_f64() * w.to_f64())
                .sum();
            assert!(u_proj > 0.0, "expected universal w_up · x > 0, got {u_proj}");
        }
    }

    // Interpolate an unseen convex blend `x(t) = (1 - t) * on[0] + t * off[0]` landing in the
    // `SiLU` negative trough (`g_wit ∈ [-3.0, -0.5]`, `SiLU(g_wit) < 0`):
    let find_trough_act = |slot: &CompiledSlotBf16| -> f64 {
        let mut chosen = None;
        for step in 1..1000 {
            let t = (step as f64) / 1000.0;
            let x: Vec<f64> = on_st
                .row(0)
                .iter()
                .zip(off_st.row(0))
                .map(|(&a, &b)| (1.0 - t) * a + t * b)
                .collect();
            let (g, act) = slot.eval_gate_and_act(&x);
            if (-2.5..=-0.6).contains(&g) {
                chosen = Some(act);
                break;
            }
        }
        chosen.expect("convex interpolation must cross SiLU trough [-2.5, -0.6]")
    };
    let act_wit_trough = find_trough_act(&wit);
    assert!(
        act_wit_trough <= 0.0,
        "witness universal positive w_up carrier must NEVER produce +w_down false fire in SiLU trough, got {act_wit_trough}"
    );
    let _ = ctrl;
}
