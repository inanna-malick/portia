//! Round-3 All-Isometric Algebra, `SubmergedFiberFrame`, Lie $\mathfrak{so}(d)$ Coalescing,
//! `VacuousInhibition`, `SelfLoopNaturalKeyCapture`, `(layer, kv_head, axis)` Collision,
//! Scoped `WireSymbolTable`, & Kleisli `compile_circuit_staged` Invariant Suite.

use portia_compiler::discovery::gqa_bus::{EpistemicAxis, GqaPointerLayer};
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::ir::{
    Circuit, DownstreamMlpTarget, EpistemicBus, GqaWindow, HostSpan, KeySpanLocus, Locus,
    NonEmptyHeads, Organ, PointerActuation, WireSymbolTable,
};
use portia_compiler::lowering::{
    compile_circuit, compile_circuit_staged, CaptureRegistry, KeySpanCapture, ModelGeometryTables,
    RuleCaptureData,
};
use portia_compiler::numerics::sod::{ChordalAngleRad, SubmergedFiberFrame};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, silu_f64, StateMatrix};
use portia_compiler::solvers::clarabel_ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::mlp_control::synthesize_reflex_gate_clamp_generator;
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::V2CompilerError;
use portia_core::{CartridgeBank, LayerIndex};

fn two_kv_group_geom(d: usize) -> ModelGeometryTables {
    let (num_q, num_kv, head_dim, rotary_dim) = (4usize, 2usize, 24usize, 8usize);
    let mut wq = vec![vec![0.0; d]; 2 * num_q * head_dim];
    let mut wk = vec![vec![0.0; d]; num_kv * head_dim];
    let mut wv = vec![vec![0.0; d]; num_kv * head_dim];
    for g in 0..num_kv {
        for i in 0..head_dim {
            wv[g * head_dim + i][g * head_dim + i] = 1.4;
            wk[g * head_dim + i][60 + g * head_dim + i] = 1.25;
        }
    }
    for h in 0..num_q {
        let g = h / 2;
        for i in 0..head_dim {
            wq[h * 2 * head_dim + i][60 + g * head_dim + i] = 1.25;
            wq[h * 2 * head_dim + head_dim + i][112 + (i % 12)] = 1.0;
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

fn basis_vec(d: usize, idx: usize, val: f64) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = val;
    v
}

#[test]
fn submerged_fiber_frame_preserves_exact_norm_with_zero_radial_forbidden_leak_post_bf16() {
    let d = 64usize;
    let mut forb_rows = vec![vec![0.0; d]; 8];
    for (i, row) in forb_rows.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let q_forb = OrthonormalSubspace::from_row_space_svd(
        "forb8",
        &StateMatrix::from_rows("f", &forb_rows).unwrap(),
        1e-6,
        8,
    )
    .unwrap();

    // `h_bar` has a LARGE component inside `Q_forb` (`dims 0..4 = 10.0`) AND free norm outside!
    let mut h_bar = vec![0.0; d];
    h_bar[..4].fill(10.0);
    h_bar[20] = 24.0;
    let mut target = vec![0.0; d];
    target[25] = 1.0;
    let theta = ChordalAngleRad::new(0.35);

    let res = StateMatrix::from_rows("res", std::slice::from_ref(&h_bar)).unwrap();
    let frame =
        SubmergedFiberFrame::construct("fiber_test", &res, &target, theta, Some(&q_forb)).unwrap();
    assert!(q_forb.leakage_norm(&frame.h_radial_hat) < 1e-13);
    assert!(q_forb.leakage_norm(&frame.v_tangent_hat) < 1e-13);

    let (w_rad, w_tan) = (frame.scaled_radial_down(1.0), frame.scaled_tangential_down(1.0));
    let delta: Vec<f64> = w_rad.iter().zip(&w_tan).map(|(a, b)| a + b).collect();
    let h_after: Vec<f64> = h_bar.iter().zip(&delta).map(|(a, b)| a + b).collect();
    assert!((l2_norm(&h_after) - l2_norm(&h_bar)).abs() < 1e-10);
    assert!(q_forb.leakage_norm(&delta) < 1e-12);

    // Verify 1-ULP `bf16` polish keeps BOTH `w_down_rad` and `w_down_tan` ultra-clean!
    let on = StateMatrix::from_rows("on", &[basis_vec(d, 30, 5.0)]).unwrap();
    let off = StateMatrix::from_rows("off", &[basis_vec(d, 31, 4.0)]).unwrap();
    let pair = compile_coupled_ternary_pair(
        "fiber_bf16", 0, 1, &on, &[CursorPolarity::PlusOne], &res, &off,
        &target, theta, None, Some(&q_forb), &V2SolverConfig::default(),
    ).unwrap();
    assert!(pair.post_bf16_forbidden_leak_rad < 5e-4);
    assert!(pair.post_bf16_forbidden_leak_tan < 5e-4);
}

#[test]
fn lie_algebra_coalescing_collapses_9_parallel_fk_leaves_to_2_slots_and_cancels_inverses() {
    let d = 144usize;
    let geom = two_kv_group_geom(d);
    let win = GqaWindow::before_gqa(LayerIndex::new(15)).unwrap();
    let heads = NonEmptyHeads::try_new([0, 1]).unwrap();
    let reader = Locus::new();

    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(reader, LayerIndex::new(14), RuleCaptureData::standard_positive(
        StateMatrix::from_rows("on", &[basis_vec(d, 128, 4.5)]).unwrap(),
        StateMatrix::from_rows("res", &[basis_vec(d, 132, 20.0)]).unwrap(),
        StateMatrix::from_rows("off", &[basis_vec(d, 129, 3.5)]).unwrap(),
        V2SolverConfig::default(),
    ));

    // 1. `M = 9` co-triggered `AttendNaturalKeys` leaves collapse from `18` slots -> `2` slots!
    let mut leaves = Vec::new();
    for m in 0..9usize {
        let key_span = KeySpanLocus::new();
        reg.bind_key_span(key_span, KeySpanCapture::try_new(
            LayerIndex::new(15),
            StateMatrix::from_rows("k_tgt", &[basis_vec(d, 68 + (m % 12), 5.0)]).unwrap(),
            StateMatrix::from_rows("k_bg", &[basis_vec(d, 80 + (m % 8), 3.0)]).unwrap(),
        ).unwrap());
        leaves.push(reader.drives(Organ::SubmergedPointer {
            window: win,
            actuation: PointerActuation::AttendNaturalKeys { symbolic_copy_heads: heads.clone(), key_span },
            angle: ChordalAngleRad::new(0.18),
        }));
    }
    let sql_circuit = Circuit::all(leaves).mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk)).scoped("sql_9_fk");
    let compiled = compile_circuit(&sql_circuit, &reg, &geom).unwrap();
    assert_eq!(compiled.coalesced_groups.len(), 1);
    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    let entries = &compiled.manifest.banks[&orient_key][&LayerIndex::new(14)];
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].slot_hi - entries[0].slot_lo, 2);

    // 2. Exact inverse generators (`+e` and `-e` at equal angle) cancel in `so(d)` -> `0` emitted slots!
    let cancel_circuit = reader.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, 1.0), angle: ChordalAngleRad::new(0.30),
    }).and(reader.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, -1.0), angle: ChordalAngleRad::new(0.30),
    }));
    let cancelled = compile_circuit(&cancel_circuit, &reg, &geom).unwrap();
    assert!(cancelled.manifest.banks.is_empty() && cancelled.manifest.permanent_static.is_empty());

    // 3. Coalesced angle exceeding safe geodesic (`3 * 0.6 = 1.8 > 1.4835`) fails closed!
    let over_circuit = Circuit::all((0..3).map(|_| reader.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, 1.0), angle: ChordalAngleRad::new(0.60),
    })));
    assert!(matches!(compile_circuit(&over_circuit, &reg, &geom), Err(V2CompilerError::CoalescedAngleExceedsSafeGeodesic { .. })));
}

#[test]
fn linker_rejects_vacuous_inhibition_self_loop_keys_and_bus_kv_channel_collisions() {
    let d = 144usize;
    let geom = two_kv_group_geom(d);
    let win = GqaWindow::before_gqa(LayerIndex::new(15)).unwrap();
    let (a, b, c) = (Locus::new(), Locus::new(), Locus::new());
    let key_span = KeySpanLocus::new();

    // 1. `VacuousInhibition` when `.inhibits(...)` spans disjoint banks (`OrientTrunk` vs `ModePayload(Read)`):
    let hi = a.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, 1.0), angle: ChordalAngleRad::new(0.25),
    }).mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk));
    let lo = b.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: basis_vec(d, 136, 1.0), angle: ChordalAngleRad::new(0.25),
    }).mounted_on(HostSpan::mode_payload(portia_core::Mode::Read));
    let reg_empty = CaptureRegistry::new();
    assert!(matches!(compile_circuit(&hi.inhibits(lo), &reg_empty, &geom), Err(V2CompilerError::VacuousInhibition { .. })));

    // 2. `SelfLoopNaturalKeyCapture` rejected when `target_key_residuals == pos_residuals`:
    let shared_mat = StateMatrix::from_rows("shared", &[basis_vec(d, 70, 5.0)]).unwrap();
    let mut reg_self = CaptureRegistry::new();
    reg_self.bind_locus_slice(a, LayerIndex::new(14), RuleCaptureData::standard_positive(
        StateMatrix::from_rows("on", &[basis_vec(d, 128, 4.5)]).unwrap(),
        shared_mat.clone(),
        StateMatrix::from_rows("off", &[basis_vec(d, 129, 3.5)]).unwrap(),
        V2SolverConfig::default(),
    ));
    reg_self.bind_key_span(key_span, KeySpanCapture::try_new(
        LayerIndex::new(15), shared_mat, StateMatrix::from_rows("bg", &[basis_vec(d, 72, 3.0)]).unwrap(),
    ).unwrap());
    let ptr_self = a.drives(Organ::SubmergedPointer {
        window: win,
        actuation: PointerActuation::AttendNaturalKeys { symbolic_copy_heads: NonEmptyHeads::try_new([0]).unwrap(), key_span },
        angle: ChordalAngleRad::new(0.25),
    });
    assert!(matches!(compile_circuit(&ptr_self, &reg_self, &geom), Err(V2CompilerError::SelfLoopNaturalKeyCapture { .. })));

    // 3. `(gqa_layer, kv_head, EpistemicAxis)` collision:
    // Q heads `[0, 1]` = KV group 0, Q heads `[2, 3]` = KV group 1.
    // Two buses on the SAME KV group 0 stamping the SAME `Provenance` axis collide:
    let bus_g0_a = EpistemicBus::new(win, NonEmptyHeads::try_new([0]).unwrap());
    let bus_g0_b = EpistemicBus::new(win, NonEmptyHeads::try_new([1]).unwrap());
    let collide = bus_g0_a
        .stamp(EpistemicAxis::Provenance, a, ChordalAngleRad::new(0.25))
        .and(bus_g0_a.read(EpistemicAxis::Provenance, b, ChordalAngleRad::new(0.25)))
        .and(bus_g0_b.stamp(EpistemicAxis::Provenance, c, ChordalAngleRad::new(0.25)))
        .and(bus_g0_b.read(EpistemicAxis::Provenance, b, ChordalAngleRad::new(0.25)));
    assert!(matches!(
        compile_circuit(&collide, &reg_empty, &geom),
        Err(V2CompilerError::EpistemicBusChannelCollision { kv_head: 0, .. })
    ));
}

#[test]
fn scoped_distributivity_symbol_table_isolation_and_staged_kleisli_compile() {
    let d = 144usize;
    let geom = two_kv_group_geom(d);
    let (l1, l2) = (Locus::new(), Locus::new());
    let c1 = l1.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(10), target_dir: basis_vec(d, 130, 1.0), angle: ChordalAngleRad::new(0.25),
    }).named("leaf_a");
    let c2 = l2.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(22), target_dir: basis_vec(d, 131, 1.0), angle: ChordalAngleRad::new(0.25),
    }).named("leaf_b");

    // Scoped `WireSymbolTable` round-trip without global `OnceLock` mutation:
    let mut sym = WireSymbolTable::new();
    let json = sym
        .serialize_circuit_json(&c1.clone().then(c2.clone()).scoped("pkg"))
        .unwrap();
    let round = sym.deserialize_circuit_json(&json).unwrap();
    assert_eq!(round.capture_plan().unwrap().stages.len(), 2);

    // Kleisli staged compilation (`compile_circuit_staged`) runs stage L10 before capturing L22!
    let mut observed_stages = Vec::new();
    let staged = compile_circuit_staged(&round, &geom, |stage, partial, reg| {
        let layer = stage.triggers.iter().next().unwrap().1;
        observed_stages.push((stage.stage_index, layer, partial.is_some()));
        let cap = |coord: usize, up: &[LayerIndex]| {
            RuleCaptureData::standard_positive(
                StateMatrix::from_rows("on", &[basis_vec(d, coord, 4.5)]).unwrap(),
                StateMatrix::from_rows("res", &[basis_vec(d, 135, 20.0)]).unwrap(),
                StateMatrix::from_rows("off", &[basis_vec(d, 136, 3.5)]).unwrap(),
                V2SolverConfig::default(),
            )
            .after_upstream_layers(up.iter().copied())
        };
        if layer == LayerIndex::new(10) {
            reg.bind_locus_slice(l1, LayerIndex::new(10), cap(120, &[]));
        } else {
            reg.bind_locus_slice(l2, LayerIndex::new(22), cap(122, &[LayerIndex::new(10)]));
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(observed_stages, vec![(0, LayerIndex::new(10), false), (1, LayerIndex::new(22), true)]);
    assert!(staged.manifest.bisimulation_receipt.unwrap().bisimulation_holds());
}

#[test]
fn coalesced_stance_and_reflex_clamp_preserves_pythagorean_angle_and_stance_cosine() {
    let d = 144usize;
    let mut geom = two_kv_group_geom(d);
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4]);
    // Neuron 0: shared benign neuron along dim 90; Neuron 1: reflex driver along dim 95 writing `-v_stance` (`-e_135`):
    wg[0][90] = 2.0; wu[0][90] = 2.0; wd[0][135] = -3.0;
    wg[1][95] = 2.6; wu[1][95] = 2.6; wd[1][135] = -5.0;
    let block = DownstreamSwigluBlock::try_new(
        15, vec![1.0; d], StateMatrix::from_rows("wg", &wg).unwrap(),
        StateMatrix::from_rows("wu", &wu).unwrap(), StateMatrix::from_rows("wd", &wd).unwrap(),
    ).unwrap();
    geom.downstream_mlps.insert(15, block.clone());

    let (v_stance, neg_v_stance) = (basis_vec(d, 135, 1.0), basis_vec(d, 135, -1.0));
    let (theta_f, theta_c) = (0.28_f64, 0.16_f64);
    let expected_theta = theta_f.hypot(theta_c); // sqrt(0.28^2 + 0.16^2) ≈ 0.3224903

    let mut h_pos = basis_vec(d, 132, 20.0); h_pos[90] = 4.0; h_pos[95] = 5.0;
    let mut h_ben = basis_vec(d, 132, 20.0); h_ben[90] = 4.0;
    let (pos_res, ben_res) = (
        StateMatrix::from_rows("pos_h", std::slice::from_ref(&h_pos)).unwrap(),
        StateMatrix::from_rows("ben_h", std::slice::from_ref(&h_ben)).unwrap(),
    );
    let gen = synthesize_reflex_gate_clamp_generator(
        "c_gen", &block, &neg_v_stance, &pos_res, Some(&ben_res), 2, None,
    ).unwrap();
    assert!(dot_f64(&gen.unit_dir, &neg_v_stance).abs() < 1e-12, "u_c must be orthogonal to -v_stance");
    assert!(gen.q_forb.leakage_norm(&v_stance) < 1e-12, "exported q_forb must NOT annihilate v_stance");
    let omega_raw: Vec<f64> = v_stance.iter().zip(&gen.unit_dir).map(|(vf, uc)| theta_f * vf + theta_c * uc).collect();
    let omega_perp = gen.q_forb.project_out(&omega_raw);
    assert!((l2_norm(&omega_perp) - expected_theta).abs() < 1e-12);

    let (trig, ben_loc) = (Locus::new(), Locus::new());
    let x_on = basis_vec(d, 128, 4.5);
    let x_off = basis_vec(d, 129, 3.5);
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(trig, LayerIndex::new(14), RuleCaptureData::standard_positive(
        StateMatrix::from_rows("on", std::slice::from_ref(&x_on)).unwrap(), pos_res,
        StateMatrix::from_rows("off", std::slice::from_ref(&x_off)).unwrap(), V2SolverConfig::default(),
    ));
    reg.bind_locus_slice(ben_loc, LayerIndex::new(14), RuleCaptureData::standard_positive(
        StateMatrix::from_rows("b_on", &[basis_vec(d, 130, 4.5)]).unwrap(), ben_res,
        StateMatrix::from_rows("b_off", &[x_off]).unwrap(), V2SolverConfig::default(),
    ));
    let fc_circuit = trig.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(14), target_dir: v_stance.clone(), angle: ChordalAngleRad::new(theta_f),
    }).and(trig.drives(Organ::ReflexGateClamp {
        target: DownstreamMlpTarget::adjacent_after(LayerIndex::new(14)),
        reflex_readout_dir: neg_v_stance, benign_contrast: Some(ben_loc), top_k_neurons: 2,
        angle: ChordalAngleRad::new(theta_c),
    }));
    let out = compile_circuit(&fc_circuit, &reg, &geom).unwrap();
    assert_eq!(out.coalesced_groups.len(), 1);
    let entry = &out.manifest.permanent_static[&LayerIndex::new(14)][0];
    let mut dh = vec![0.0_f64; d];
    for s in 0..2 {
        let g: f64 = entry.w_gate[s].iter().zip(&x_on).map(|(&w, &x)| (w as f64) * x).sum();
        let u: f64 = entry.w_up[s].iter().zip(&x_on).map(|(&w, &x)| (w as f64) * x).sum();
        let act = silu_f64(g) * u;
        for (i, dhi) in dh.iter_mut().enumerate() { *dhi += act * (entry.w_down[i][s] as f64); }
    }
    let h1: Vec<f64> = h_pos.iter().zip(&dh).map(|(a, b)| a + b).collect();
    let coalesced_theta_rad = (dot_f64(&h_pos, &h1) / (l2_norm(&h_pos) * l2_norm(&h1))).clamp(-1.0, 1.0).acos();
    assert!((coalesced_theta_rad - expected_theta).abs() < 5e-3, "got {coalesced_theta_rad}, expected {expected_theta}");
    let stance_cos = dot_f64(&dh, &v_stance) / l2_norm(&dh);
    assert!(stance_cos > 0.75, "expected strong positive stance alignment, got {stance_cos}");
}
