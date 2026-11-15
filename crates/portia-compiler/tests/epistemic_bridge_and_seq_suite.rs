//! `EpistemicBus` Leaf Fusion & Causal `Seq` (`then` / `>>`) Invariant Suite (`epistemic_bridge_and_seq_suite`):
//! Tests `EpistemicBus` leaf fusion, `.stamp` + `.stamp_neg` across banks, 3-case co-mounted
//! reader-cursor inhibition (`<= -8.0`), `UnstampedEpistemicAxis` / `UnreadEpistemicBus` /
//! `DuplicateCoMountedEpistemicStamp`, `EpistemicBridgeAudit`, and `Seq` staged provenance.

use portia_compiler::discovery::gqa_bus::{EpistemicAxis, EpistemicProjection, GqaPointerLayer};
use portia_compiler::ir::{
    Axis, EpistemicBus, GqaWindow, HostSpan, Locus, NonEmptyHeads, Organ,
};
use portia_compiler::lowering::{
    compile_circuit, AxisCapture, CaptureRegistry, ModelGeometryTables, RuleCaptureData,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{dot_f64, StateMatrix};
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::{CursorPolarity, TernaryPolarity, V2CompilerError};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, NonEmptyLiterals, PrefillSegmentKind,
};

fn synthetic_geom(d: usize) -> ModelGeometryTables {
    let (num_q, num_kv, head_dim, rotary_dim) = (4usize, 1usize, 32usize, 8usize);
    let mut wq = vec![vec![0.0; d]; 2 * num_q * head_dim];
    let mut wk = vec![vec![0.0; d]; num_kv * head_dim];
    let mut wv = vec![vec![0.0; d]; num_kv * head_dim];
    for i in 0..head_dim {
        wv[i][i] = 1.4;
        wk[i][40 + i] = 1.25;
        for h in 0..num_q {
            wq[h * 2 * head_dim + i][40 + i] = 1.25;
            wq[h * 2 * head_dim + head_dim + i][80 + (i % 16)] = 1.0;
        }
    }
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        ..Default::default()
    };
    geom.gqa_layers.insert(
        15,
        GqaPointerLayer {
            layer_idx: 15,
            hidden_dim: d,
            num_q_heads: num_q,
            num_kv_heads: num_kv,
            head_dim,
            rotary_dim,
            input_norm_scale: vec![1.0; d],
            q_norm_scale: vec![1.0; head_dim],
            k_norm_scale: vec![1.0; head_dim],
            w_q_proj: StateMatrix::from_rows("wq", &wq).unwrap(),
            w_k_proj: StateMatrix::from_rows("wk", &wk).unwrap(),
            w_v_proj: StateMatrix::from_rows("wv", &wv).unwrap(),
        },
    );
    geom
}

fn axis_row(d: usize, coord: usize, val: f64) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[coord] = val;
    v
}

#[test]
fn epistemic_bus_enforces_stamped_projection_unread_and_duplicate_co_mounted_invariants() {
    assert!(GqaWindow::before_gqa(LayerIndex::new(0)).is_err());
    assert!(GqaWindow::qwen35_window(LayerIndex::new(14), 24).is_err());
    let win = GqaWindow::qwen35_window(LayerIndex::new(15), 24).unwrap();
    assert_eq!(win.upstream_mlp(), LayerIndex::new(14));
    assert!(NonEmptyHeads::try_new(std::iter::empty()).is_err());
    assert!(NonEmptyHeads::try_new([1, 1]).is_err());
    let heads = NonEmptyHeads::try_new([0, 1]).unwrap();

    let d = 128;
    let geom = synthetic_geom(d);
    let r_loc = Locus::new();
    let s_loc = Locus::new();
    let reg = CaptureRegistry::new();

    // 1. Reader with zero stamps -> `UnstampedEpistemicAxis`:
    let bus_no_stamp = EpistemicBus::new(win, heads.clone());
    let only_reader = bus_no_stamp.read(
        EpistemicAxis::Provenance,
        r_loc,
        ChordalAngleRad::new(0.28),
    );
    assert!(matches!(
        compile_circuit(&only_reader, &reg, &geom),
        Err(V2CompilerError::UnstampedEpistemicAxis { ref axis, .. }) if axis == "Provenance"
    ));

    // 2. Dangling stamp with zero readers -> `UnreadEpistemicBus`:
    let bus_no_read = EpistemicBus::new(win, heads.clone());
    let only_stamp = bus_no_read.stamp(
        EpistemicAxis::Provenance,
        s_loc,
        ChordalAngleRad::new(0.28),
    );
    assert!(matches!(
        compile_circuit(&only_stamp, &reg, &geom),
        Err(V2CompilerError::UnreadEpistemicBus { .. })
    ));

    // 3. Operator algebra reading an unstamped axis -> `UnstampedEpistemicAxis`:
    let bus_alg = EpistemicBus::new(win, heads.clone());
    let proj_alg = EpistemicAxis::Provenance - 0.8 * EpistemicAxis::Verification;
    let partial_bus = bus_alg
        .stamp(EpistemicAxis::Provenance, s_loc, ChordalAngleRad::new(0.28))
        .and(
            bus_alg
                .try_read(proj_alg, r_loc, ChordalAngleRad::new(0.28))
                .unwrap(),
        );
    assert!(matches!(
        compile_circuit(&partial_bus, &reg, &geom),
        Err(V2CompilerError::UnstampedEpistemicAxis { ref axis, .. }) if axis == "Verification"
    ));

    // 4. Duplicate co-mounted stamps on the same `(axis, trigger)` -> `DuplicateCoMountedEpistemicStamp`:
    let bus_dup = EpistemicBus::new(win, heads.clone());
    let dup_stamps = bus_dup
        .stamp(EpistemicAxis::Provenance, s_loc, ChordalAngleRad::new(0.28))
        .and(bus_dup.stamp_neg(EpistemicAxis::Provenance, s_loc, ChordalAngleRad::new(0.28)))
        .and(bus_dup.read(EpistemicAxis::Provenance, r_loc, ChordalAngleRad::new(0.28)));
    assert!(matches!(
        compile_circuit(&dup_stamps, &reg, &geom),
        Err(V2CompilerError::DuplicateCoMountedEpistemicStamp { .. })
    ));

    // 5. Same-trigger self-inhibiting stamp+reader conflict -> `SelfInhibitingStampReaderConflict`:
    let bus_self = EpistemicBus::new(win, heads);
    let self_conflict = bus_self
        .stamp(EpistemicAxis::Provenance, s_loc, ChordalAngleRad::new(0.28))
        .and(bus_self.read(EpistemicAxis::Provenance, s_loc, ChordalAngleRad::new(0.28)));
    assert!(matches!(
        compile_circuit(&self_conflict, &reg, &geom),
        Err(V2CompilerError::SelfInhibitingStampReaderConflict { .. })
    ));
}

#[test]
fn cursor_polarity_serde_boundary_accepts_ternary_and_rejects_out_of_range() {
    let ok: Vec<TernaryPolarity> = serde_json::from_str("[-1, 0, 1]").unwrap();
    assert_eq!(
        ok,
        vec![
            CursorPolarity::MinusOne,
            CursorPolarity::ZeroNeutral,
            CursorPolarity::PlusOne,
        ]
    );
    assert_eq!(serde_json::to_string(&ok).unwrap(), "[-1,0,1]");
    assert!(serde_json::from_str::<CursorPolarity>("2").is_err());
    assert!(serde_json::from_str::<CursorPolarity>("-2").is_err());
    assert!(EpistemicProjection::axis(EpistemicAxis::Provenance, 0.0).is_err());
}

#[test]
fn bus_fusion_supports_disjoint_prefill_stamp_neg_and_inhibits_co_mounted_reader_cursors() {
    let d = 128;
    let geom = synthetic_geom(d);
    let win = GqaWindow::qwen35_window(LayerIndex::new(15), 24).unwrap();
    let heads = NonEmptyHeads::try_new([0, 1]).unwrap();
    let bus = EpistemicBus::new(win, heads);

    let mut x_plus = axis_row(d, 96, 4.0);
    x_plus[97] = 2.5;
    let mut x_minus = axis_row(d, 96, 4.0);
    x_minus[97] = -2.5;
    let x_zero: Vec<f64> = x_plus
        .iter()
        .zip(&x_minus)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let x_schema = axis_row(d, 94, 4.2);
    let x_user = axis_row(d, 95, 4.2);
    let x_reader_cursor = axis_row(d, 99, 4.5);
    let x_bg = axis_row(d, 100, 3.5);
    let h_res = axis_row(d, 110, 18.0);

    let stamp_axis = Axis::new();
    let schema_loc = Locus::new();
    let user_loc = Locus::new();
    let reader_locus = Locus::new();
    let mut reg = CaptureRegistry::new();
    reg.bind_axis(
        stamp_axis,
        AxisCapture::try_new(
            win.upstream_mlp(),
            StateMatrix::from_rows("stamp_inline", &[x_plus.clone(), x_zero, x_minus]).unwrap(),
            vec![
                CursorPolarity::PlusOne,
                CursorPolarity::ZeroNeutral,
                CursorPolarity::MinusOne,
            ],
            StateMatrix::from_rows("stamp_res", &[h_res.clone(), h_res.clone(), h_res.clone()])
                .unwrap(),
            StateMatrix::from_rows("stamp_off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        )
        .unwrap(),
    );
    reg.bind_locus_slice(
        schema_loc,
        win.upstream_mlp(),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("schema_on", &[x_schema]).unwrap(),
            StateMatrix::from_rows("schema_res", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("schema_off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus_slice(
        user_loc,
        win.upstream_mlp(),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("user_on", &[x_user]).unwrap(),
            StateMatrix::from_rows("user_res", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("user_off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus_slice(
        reader_locus,
        win.upstream_mlp(),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("reader_on", std::slice::from_ref(&x_reader_cursor)).unwrap(),
            StateMatrix::from_rows("reader_res", &[h_res]).unwrap(),
            StateMatrix::from_rows("reader_off", &[x_plus, x_bg]).unwrap(),
            V2SolverConfig::default(),
        ),
    );

    // Cross-bank `.stamp` (`Prefill:Schema`) + `.stamp_neg` (`Prefill:User`) + `PermanentStatic` inline stamp!
    let ang = ChordalAngleRad::new(0.28);
    let schema_span = HostSpan::prefill_segment(PrefillSegmentKind::Schema);
    let user_span = HostSpan::prefill_segment(PrefillSegmentKind::User);
    let trunk_span = HostSpan::dynamic_bank(CartridgeBank::OrientTrunk);
    let proj = EpistemicAxis::Provenance + 0.8 * EpistemicAxis::Verification;
    let bridge_circuit = bus
        .stamp(EpistemicAxis::Verification, stamp_axis, ang)
        .and(bus.stamp(EpistemicAxis::Provenance, schema_loc, ang).mounted_on(schema_span))
        .and(bus.stamp_neg(EpistemicAxis::Provenance, user_loc, ang).mounted_on(user_span))
        .and(bus.try_read(proj, reader_locus, ang).unwrap().mounted_on(trunk_span))
        .scoped("verif_bus");

    let compiled = compile_circuit(&bridge_circuit, &reg, &geom).unwrap();
    assert_eq!(compiled.epistemic_bridges.len(), 1);
    let audit = &compiled.epistemic_bridges[0];
    assert!(audit.min_matched_qk_gain > 0.0);
    assert!(audit.max_wv_leakage < 1e-6);
    assert!(audit.max_post_bf16_wv_leakage < 5e-3);
    assert!(audit.max_cross_axis_crosstalk < 1e-9);

    let static_entries = &compiled.manifest.permanent_static[&LayerIndex::new(14)];
    assert_eq!(static_entries.len(), 1);
    for gate_row in &static_entries[0].w_gate {
        let g_vec: Vec<f64> = gate_row.iter().map(|&v| f64::from(v)).collect();
        let g_at_reader_cursor = dot_f64(&g_vec, &x_reader_cursor);
        assert!(
            g_at_reader_cursor <= -7.95,
            "PermanentStatic stamp gate must be clamped <= -8.0 on OrientTrunk reader cursor, got {g_at_reader_cursor}"
        );
    }
}

#[test]
fn seq_enforces_causal_order_and_staged_provenance_while_parallel_accepts_trunk_on_arrival() {
    let d = 128;
    let geom = synthetic_geom(d);
    let win = GqaWindow::qwen35_window(LayerIndex::new(15), 24).unwrap();
    let bus = EpistemicBus::new(win, NonEmptyHeads::try_new([0, 1]).unwrap());
    let h_res = axis_row(d, 110, 18.0);
    let x_bg = axis_row(d, 102, 3.5);

    let s_l14 = Locus::new();
    let r_l14 = Locus::new();
    let stance_loc = Locus::new();

    let bridge = bus
        .stamp(EpistemicAxis::Verification, s_l14, ChordalAngleRad::new(0.25))
        .and(bus.read(EpistemicAxis::Verification, r_l14, ChordalAngleRad::new(0.25)))
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .scoped("b_l14");

    let stance_l22 = stance_loc
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(22),
            target_dir: axis_row(d, 115, 1.0),
            angle: ChordalAngleRad::new(0.30),
        })
        .mounted_on(
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
                Mode::Abstain,
                GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                    " ABSTAIN".to_string(),
                    std::iter::empty(),
                )),
            ),
        )
        .named("stance_l22");

    let mk_cap = |coord: usize| {
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on", &[axis_row(d, coord, 4.2)]).unwrap(),
            StateMatrix::from_rows("res", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        )
    };
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(s_l14, LayerIndex::new(14), mk_cap(96));
    reg.bind_locus_slice(
        r_l14,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on_r", &[axis_row(d, 98, 4.2)]).unwrap(),
            StateMatrix::from_rows("res_r", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("off_r", &[axis_row(d, 96, 4.2), x_bg.clone()]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus_slice(stance_loc, LayerIndex::new(22), mk_cap(100));

    assert!(compile_circuit(&bridge.clone().and(stance_l22.clone()), &reg, &geom).is_ok());
    assert!(matches!(
        compile_circuit(&stance_l22.clone().then(bridge.clone()), &reg, &geom),
        Err(V2CompilerError::NonCausalSequentialOrder { .. })
    ));
    let seq_prog = bridge.then(stance_l22);
    assert!(matches!(
        compile_circuit(&seq_prog, &reg, &geom),
        Err(V2CompilerError::UnstagedSequentialCapture {
            missing_upstream_layer: 14,
            ..
        })
    ));
    reg.bind_locus_slice(
        stance_loc,
        LayerIndex::new(22),
        mk_cap(100).after_upstream_layers([LayerIndex::new(14)]),
    );
    let ok = compile_circuit(&seq_prog, &reg, &geom).unwrap();
    assert!(ok.manifest.bisimulation_receipt.unwrap().bisimulation_holds());
}
