//! Wave-4 / Round-3 Compositional All-Isometric 6-Organ `Circuit` Algebra & Solver Suite:
//! Verifies `Define ⊥ Compose ⊥ Link` (`Locus` & `Axis` uniformly driving all 6 `SO(d)` `Organ`s),
//! `recursion::Collapsible` catamorphism, `1-to-many` & cross-layer `CaptureRegistry` fibers,
//! `DeltaNetControl` (`WriteShield`, `DecayScrub` with `A_log`/`dt_bias`), and sign-fixed
//! contrastive `ReflexGateClamp` (including `(up < 0, down_dot < 0)` positive reflex drivers!).

use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::ir::{
    Axis, Circuit, CircuitFrame, DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget, HostSpan,
    Locus, Organ,
};
use portia_compiler::lowering::{
    compile_circuit, AxisCapture, CaptureRegistry, ModelGeometryTables, RuleCaptureData,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::clarabel_ternary::CursorPolarity;
use portia_compiler::solvers::deltanet_control::DeltaNetControlAuditKind;
use portia_compiler::solvers::deltanet_scrub::DeltaNetGateLayer;
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::V2CompilerError;
use portia_core::hylo::CollapsibleExt;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, NonEmptyLiterals};

fn prng(seed: u64, r: usize, c: usize) -> f64 {
    let mut z = seed
        ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((c as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn cursor_mat(d: usize, n: usize, active: Option<(usize, f64)>, seed: u64) -> StateMatrix {
    let flat: Vec<f64> = (0..n * d)
        .map(|k| {
            let (r, c) = (k / d, k % d);
            if Some(c) == active.map(|(ax, _)| ax) {
                active.unwrap().1 + 0.03 * prng(seed + 7, r, c)
            } else if c == 0 {
                5.5
            } else if c >= 40 {
                0.05 * prng(seed, r, c)
            } else {
                0.0
            }
        })
        .collect();
    StateMatrix::try_new("w4_cursor", n, d, flat).unwrap()
}

fn count_raw_leaf_slots(circuit: &Circuit) -> usize {
    circuit.collapse_frames(|frame| match frame {
        CircuitFrame::Wire(w) => w.required_slot_span(),
        CircuitFrame::Parallel(a, b) | CircuitFrame::Seq(a, b) => a + b,
        CircuitFrame::Inhibit { high, low } => high + low,
        CircuitFrame::Mounted { inner, .. } | CircuitFrame::Scoped { inner, .. } => inner,
    })
}

#[test]
fn linker_enforces_unlinked_and_wrong_layer_guards_and_bipolar_axis_drives_control_organs() {
    let d = 96usize;
    let mut wa = vec![vec![0.0; d]; 4];
    let mut wb = vec![vec![0.0; d]; 4];
    for h in 0..4 {
        wa[h][44 + h] = 1.4;
        wb[h][50 + h] = 1.4;
    }
    let mut wg = vec![vec![0.0; d]; 8];
    let mut wu = vec![vec![0.0; d]; 8];
    let mut wd = vec![vec![0.0; d]; 8];
    for m in 0..8 {
        wg[m][70 + m] = 1.8;
        // Neurons 0..2 have `(up > 0, down > 0)` and Neurons 2..4 have `(up < 0, down < 0)`:
        // BOTH push `+reflex_dir` (`act_m * d_m > 0`)! Contrastive cotangent scoring must catch BOTH!
        wu[m][70 + m] = if (2..4).contains(&m) { -1.5 } else { 1.5 };
        wd[m][80 + (m % 2)] = if m < 2 {
            3.0
        } else if m < 4 {
            -3.0
        } else {
            -1.0
        };
    }
    let mut wu_rows = vec![vec![0.0; d]; 4];
    for i in 0..4 {
        wu_rows[i][88 + i] = 2.0;
    }
    let q_wu = OrthonormalSubspace::from_row_space_svd(
        "wu4",
        &StateMatrix::from_rows("wu", &wu_rows).unwrap(),
        1e-6,
        4,
    )
    .unwrap();

    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        w_u_top_basis: Some(q_wu),
        ..Default::default()
    };
    geom.deltanet_layers.insert(
        18,
        DeltaNetGateLayer::try_new(
            18,
            d,
            4,
            vec![1.0; d],
            StateMatrix::from_rows("wa", &wa).unwrap(),
            StateMatrix::from_rows("wb", &wb).unwrap(),
            portia_compiler::RetentionSchedule::PerHead(
                portia_compiler::PerHeadDecay::new(
                    vec![0.2, 0.9, 0.1, 0.0],
                    vec![0.1, 0.2, 0.0, 0.0],
                    4,
                )
                .unwrap(),
            ),
            None,
        )
        .unwrap(),
    );
    geom.downstream_mlps.insert(
        23,
        DownstreamSwigluBlock::try_new(
            23,
            vec![1.0; d],
            StateMatrix::from_rows("wg", &wg).unwrap(),
            StateMatrix::from_rows("wu", &wu).unwrap(),
            StateMatrix::from_rows("wd", &wd).unwrap(),
        )
        .unwrap(),
    );

    let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(18)).unwrap();
    // Bipolar `Axis` driving `WriteShield` (`+1` shields untrusted input, `-1` boosts trusted write)!
    let trust_axis = Axis::new();
    let shield_organ = Organ::DeltaNetControl {
        window: dn_win,
        actuation: DeltaNetActuation::WriteShield {
            shield_heads: vec![0, 1],
        },
        angle: ChordalAngleRad::new(0.32),
    };
    let scrub_organ = Organ::DeltaNetControl {
        window: dn_win,
        actuation: DeltaNetActuation::DecayScrub {
            flush_heads: vec![0, 1],
            lock_heads: vec![2],
        },
        angle: ChordalAngleRad::new(0.32),
    };

    let mlp_tgt = DownstreamMlpTarget::adjacent_after(LayerIndex::new(22));
    let mut reflex_dir = vec![0.0; d];
    reflex_dir[80] = 1.0;
    let benign_locus = Locus::new();
    let clamp_organ = Organ::ReflexGateClamp {
        target: mlp_tgt,
        reflex_readout_dir: reflex_dir,
        benign_contrast: Some(benign_locus),
        top_k_neurons: 4,
        angle: ChordalAngleRad::new(0.34),
    };

    let guard_locus = Locus::new();
    let stage_l17 = trust_axis
        .drives(shield_organ)
        .and(guard_locus.drives(scrub_organ));
    let stage_l22 = guard_locus.drives(clamp_organ);
    let span = HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
        Mode::Write,
        GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
            " WRITE".to_string(),
            std::iter::empty(),
        )),
    );
    let circuit = stage_l17
        .then(stage_l22)
        .mounted_on(span)
        .scoped("wave4_guard");

    // Every leaf is an isometric 2-slot `SO(d)` rotation (`3 * 2 = 6` slots), round-trippable over JSON:
    assert_eq!(count_raw_leaf_slots(&circuit), 6);
    let wire_json = serde_json::to_string(&circuit).unwrap();
    let round_circuit: Circuit = serde_json::from_str(&wire_json).unwrap();
    assert_eq!(count_raw_leaf_slots(&round_circuit), 6);

    // Fail-closed #1: empty registry -> `UnlinkedTrigger`:
    let mut reg = CaptureRegistry::new();
    assert!(matches!(
        compile_circuit(&circuit, &reg, &geom),
        Err(V2CompilerError::UnlinkedTrigger { layer: 17, .. })
    ));

    let off = cursor_mat(d, 16, None, 90);
    let mut res_row = vec![0.0; d];
    res_row[2] = 12.0;
    res_row[70..74].fill(3.0);
    let pos_res = StateMatrix::from_rows("res", &vec![res_row.clone(); 4]).unwrap();

    let mut benign_row = vec![0.0; d];
    benign_row[2] = 12.0;
    let benign_res = StateMatrix::from_rows("benign_res", &vec![benign_row; 4]).unwrap();

    let (mut xp, mut xm) = (vec![0.0; d], vec![0.0; d]);
    (xp[0], xp[8], xp[9]) = (5.5, 4.8, 2.5);
    (xm[0], xm[8], xm[9]) = (5.5, 4.8, -2.5);
    let x0: Vec<f64> = xp.iter().zip(&xm).map(|(a, b)| 0.5 * (a + b)).collect();
    let axis_cap_l17 = AxisCapture::try_new(
        LayerIndex::new(17),
        StateMatrix::from_rows("trust_on", &[xp, x0, xm]).unwrap(),
        vec![
            CursorPolarity::PlusOne,
            CursorPolarity::ZeroNeutral,
            CursorPolarity::MinusOne,
        ],
        StateMatrix::from_rows("trust_res", &vec![res_row; 3]).unwrap(),
        off.clone(),
        V2SolverConfig::default(),
    )
    .unwrap();
    let cap_guard = RuleCaptureData::standard_positive(
        cursor_mat(d, 4, Some((4, 4.8)), 11),
        pos_res,
        off.clone(),
        V2SolverConfig::default(),
    );
    let cap_benign = RuleCaptureData::standard_positive(
        cursor_mat(d, 4, Some((6, 4.8)), 22),
        benign_res,
        off,
        V2SolverConfig::default(),
    );

    // Fail-closed #2: bind `trust_axis` & `guard_locus` ONLY at L17 -> L22 triggers `WrongLayerCapture`:
    reg.bind_axis(trust_axis, axis_cap_l17);
    reg.bind_locus_slice(guard_locus, LayerIndex::new(17), cap_guard.clone());
    assert!(matches!(
        compile_circuit(&circuit, &reg, &geom),
        Err(V2CompilerError::WrongLayerCapture {
            requested_layer: 22,
            ..
        })
    ));

    // Bind staged L22 fibers + benign contrast slice -> compiles cleanly!
    reg.bind_locus_slice(
        guard_locus,
        LayerIndex::new(22),
        cap_guard.after_upstream_layers([LayerIndex::new(17)]),
    );
    reg.bind_locus_slice(
        benign_locus,
        LayerIndex::new(22),
        cap_benign.after_upstream_layers([LayerIndex::new(17)]),
    );

    let out = compile_circuit(&circuit, &reg, &geom).unwrap();
    assert!(
        out.manifest
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .bisimulation_holds()
    );
    assert!(out.manifest.mode_grammars.contains_key(&Mode::Write));
    assert_eq!(out.deltanet_controls.len(), 2);
    assert_eq!(out.reflex_clamps.len(), 1);

    for dn_aud in &out.deltanet_controls {
        assert!(dn_aud.wu_leakage_norm < 5e-3);
        match &dn_aud.detail {
            DeltaNetControlAuditKind::WriteShield {
                max_shield_head_db,
                max_alpha_crosstalk,
                max_unshielded_beta_crosstalk,
            } => {
                assert!(*max_shield_head_db < -0.2);
                assert!(*max_alpha_crosstalk < 5e-3);
                assert!(*max_unshielded_beta_crosstalk < 5e-2);
            }
            DeltaNetControlAuditKind::DecayScrub {
                min_flush_head_da,
                max_lock_head_da,
                max_beta_crosstalk,
            } => {
                assert!(*min_flush_head_da > 0.2);
                assert!(*max_lock_head_da < -0.05);
                assert!(*max_beta_crosstalk < 5e-2);
            }
        }
    }
    let rc_aud = &out.reflex_clamps[0];
    // Verify BOTH `(up > 0, down > 0)` (0) and `(up < 0, down < 0)` (2) reflex drivers were clamped!
    assert!(rc_aud.clamped_neuron_indices.contains(&0));
    assert!(rc_aud.clamped_neuron_indices.contains(&2));
    assert!(rc_aud.mean_gate_delta_on_clamped < -0.05);
    assert!(rc_aud.direct_reflex_dir_leak < 5e-3);
    assert!(rc_aud.wu_leakage_norm < 5e-3);
    assert!(rc_aud.mean_downstream_reflex_suppression > 0.0);
}
