//! Wave-6 unit tests for `GqaPointerLayer::try_new`, `ScopedCircuit` `leak_ceiling`, cancelled
//! audited organs, and linearly separable `ZeroNeutral` norm preservation.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::ir::scope_types::{ScopedCircuit, StaticPermanentScope};
use crate::ir::{Locus, Organ};
use crate::lowering::{
    compile_circuit, compile_scoped_circuit, CaptureRegistry, ModelGeometryTables, RuleCaptureData,
};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::{l2_norm, StateMatrix};
use crate::solvers::clarabel_ternary::{compile_coupled_ternary_pair, CursorPolarity};
use crate::solvers::V2SolverConfig;
use crate::{DeltaNetActuation, DeltaNetGateLayer, DeltaNetWindow, RetentionSchedule, V2CompilerError};
use portia_core::LayerIndex;

#[test]
fn gqa_pointer_layer_try_new_enforces_kv_head_divisibility_and_shapes() {
    let d = 16usize;
    let hd = 4usize;
    let mk = |rows: usize| StateMatrix::from_rows("m", &vec![vec![0.1; d]; rows]).unwrap();

    let ok = GqaPointerLayer::try_new(
        15,
        d,
        4,
        2,
        hd,
        2,
        vec![1.0; d],
        vec![1.0; hd],
        vec![1.0; hd],
        mk(2 * 4 * hd),
        mk(2 * hd),
        mk(2 * hd),
    )
    .expect("divisible GQA head geometry must succeed");
    assert_eq!(ok.kv_group_size(), 2);

    assert!(GqaPointerLayer::try_new(
        15,
        d,
        4,
        0,
        hd,
        2,
        vec![1.0; d],
        vec![1.0; hd],
        vec![1.0; hd],
        mk(2 * 4 * hd),
        mk(hd),
        mk(hd),
    )
    .is_err());

    assert!(GqaPointerLayer::try_new(
        15,
        d,
        3,
        2,
        hd,
        2,
        vec![1.0; d],
        vec![1.0; hd],
        vec![1.0; hd],
        mk(2 * 3 * hd),
        mk(2 * hd),
        mk(2 * hd),
    )
    .is_err());
}

#[test]
fn linearly_separable_zero_neutral_clamps_gate_off_cursor_and_preserves_residual_norm() {
    let d = 24usize;
    let mk_axis = |idx: usize, val: f64| {
        let mut v = vec![0.0_f64; d];
        v[idx] = val;
        v
    };
    let on = StateMatrix::from_rows(
        "on",
        &[mk_axis(0, 5.0), mk_axis(1, 5.0), mk_axis(2, 5.0)],
    )
    .unwrap();
    let polarities = [
        CursorPolarity::PlusOne,
        CursorPolarity::MinusOne,
        CursorPolarity::ZeroNeutral,
    ];
    let h0 = mk_axis(6, 20.0);
    let pos_res = StateMatrix::from_rows("res", &[h0.clone(), h0.clone(), h0.clone()]).unwrap();
    let off = StateMatrix::from_rows("off", &[mk_axis(3, 5.0)]).unwrap();
    let target_dir = mk_axis(8, 1.0);

    let pair = compile_coupled_ternary_pair(
        "sep_zero_neutral",
        0,
        1,
        &on,
        &polarities,
        &pos_res,
        &off,
        &target_dir,
        ChordalAngleRad::new(0.35),
        None,
        None,
        &V2SolverConfig::default(),
    )
    .expect("separable ternary pair must compile");

    let x_neutral = on.row(2);
    let (g_neutral, _) = pair.radial_slot.eval_gate_and_act(x_neutral);
    assert!(
        g_neutral <= -7.95,
        "separable ZeroNeutral must be routed off-cursor (gate <= -7.95), got {g_neutral}"
    );
    let dh_neutral = pair.eval_delta_h(x_neutral);
    assert!(l2_norm(&dh_neutral) < 5e-3);
    let h_after: Vec<f64> = h0.iter().zip(&dh_neutral).map(|(a, b)| a + b).collect();
    assert!((l2_norm(&h_after) - l2_norm(&h0)).abs() < 1e-3);
}

#[test]
fn scoped_circuit_threads_leak_ceiling_and_rejects_cancelled_audited_organ() {
    let d = 64usize;
    let hd = 8usize;
    let mut wq = vec![vec![0.0; d]; 2 * 2 * hd];
    let mut wk = vec![vec![0.0; d]; hd];
    let mut wv = vec![vec![0.0; d]; hd];
    for i in 0..hd {
        wv[i][i] = 1.0;
        wq[i][16 + i] = 1.2;
        wk[i][16 + i] = 1.2;
    }
    let gqa = GqaPointerLayer::try_new(
        15,
        d,
        2,
        1,
        hd,
        0,
        vec![1.0; d],
        vec![1.0; hd],
        vec![1.0; hd],
        StateMatrix::from_rows("wq", &wq).unwrap(),
        StateMatrix::from_rows("wk", &wk).unwrap(),
        StateMatrix::from_rows("wv", &wv).unwrap(),
    )
    .unwrap();
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        base_intermediate_size: 256,
        widened_slot_capacity: 16,
        ..Default::default()
    };
    geom.gqa_layers.insert(15, gqa);

    let mk_vec = |idx: usize, val: f64| {
        let mut v = vec![0.0; d];
        v[idx] = val;
        v
    };
    let (loc_a, loc_b) = (Locus::new(), Locus::new());
    let mut reg = CaptureRegistry::new();
    for (loc, c_on) in [(loc_a, 40usize), (loc_b, 41usize)] {
        let mut off_v = mk_vec(42, 4.0);
        off_v[c_on] = 0.5;
        reg.bind_locus_slice(
            loc,
            LayerIndex::new(14),
            RuleCaptureData::standard_positive(
                StateMatrix::from_rows("on", &[mk_vec(c_on, 5.0)]).unwrap(),
                StateMatrix::from_rows("res", &[mk_vec(48, 20.0)]).unwrap(),
                StateMatrix::from_rows("off", &[off_v]).unwrap(),
                V2SolverConfig::default(),
            ),
        );
    }

    let rot = loc_a.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14),
        target_dir: mk_vec(50, 1.0),
        angle: ChordalAngleRad::new(0.25),
    });
    let scoped_ok = ScopedCircuit::<StaticPermanentScope>::new_static(rot.clone(), 0.08);
    let compiled_ok = compile_scoped_circuit(&scoped_ok, &reg, &geom).unwrap();
    assert_eq!(
        compiled_ok.manifest.bisimulation_receipt.as_ref().unwrap().leak_ceiling,
        0.08
    );
    let scoped_impossible = ScopedCircuit::<StaticPermanentScope>::new_static(rot, 1e-18);
    assert!(compile_scoped_circuit(&scoped_impossible, &reg, &geom).is_err());

    let dn = DeltaNetGateLayer::try_new(
        15,
        d,
        2,
        vec![1.0; d],
        StateMatrix::from_rows("wa", &[mk_vec(30, 1.0), mk_vec(31, 1.0)]).unwrap(),
        StateMatrix::from_rows("wb", &[mk_vec(32, 1.0), mk_vec(33, 1.0)]).unwrap(),
        RetentionSchedule::Uniform,
        None,
    )
    .unwrap();
    geom.deltanet_layers.insert(15, dn);
    let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(15)).unwrap();
    let dn_pos = loc_a.drives(Organ::DeltaNetControl {
        window: dn_win,
        actuation: DeltaNetActuation::WriteShield { shield_heads: vec![0] },
        angle: ChordalAngleRad::new(0.25),
    });
    let dn_neg = loc_a.drives(Organ::DeltaNetControl {
        window: dn_win,
        actuation: DeltaNetActuation::WriteShield { shield_heads: vec![0] },
        angle: ChordalAngleRad::new(-0.25),
    });
    assert!(matches!(
        compile_circuit(&dn_pos.and(dn_neg), &reg, &geom),
        Err(V2CompilerError::DegenerateProjectedTarget { .. })
    ));
}
