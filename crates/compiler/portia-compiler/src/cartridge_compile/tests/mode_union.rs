//! Unimodal sub-cone union regression suite: 4-corner XOR parity (`R0` vs `R6` against `R1`, `R4`),
//! 5-subcone `Mode::Read` union (`R3a..R9`), Tier-2 overlapping sub-cone safe-band fallback,
//! fail-closed `SiLU`-trough / over-rotation bisimulation falsifiers, and `ir::Circuit::subcone_union`
//! register allocation (`cartridge_compile::tests::mode_union`).

use crate::cartridge_compile::*;
use crate::ir::regalloc::allocate_neural_registers;
use crate::ir::{Circuit, HostSpan, Locus, Organ};
use crate::lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64, StateMatrix};
use crate::solvers::V2SolverConfig;
use crate::wire::{canonical_mode_readout_vector, WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, MountPolicy, WireBankKey};
use std::collections::BTreeMap;

fn eval_entry_bf16(entry: &WireSlotEntryJson, x_raw: &[f64]) -> (f64, f64, Vec<f64>) {
    let x_bf16 = quantize_slice_bf16_f64(x_raw);
    let d = x_bf16.len();
    let span = entry.slot_span();
    let mut gates = Vec::with_capacity(span);
    let mut acts = Vec::with_capacity(span);
    for (wg_row, wu_row) in entry.w_gate.iter().zip(entry.w_up.iter()).take(span) {
        let wg_q: Vec<f64> = wg_row
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f64())
            .collect();
        let wu_q: Vec<f64> = wu_row
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f64())
            .collect();
        let gk = dot_f64(&wg_q, &x_bf16);
        let uk = dot_f64(&wu_q, &x_bf16);
        gates.push(gk);
        acts.push(silu_f64(gk) * uk);
    }
    let mut dh = vec![0.0_f64; d];
    for (r, wd_row) in entry.w_down.iter().enumerate().take(d) {
        let mut acc = 0.0_f64;
        for (&act_k, &wd_rk) in acts.iter().zip(wd_row.iter()).take(span) {
            acc += act_k * half::bf16::from_f32(wd_rk).to_f64();
        }
        dh[r] = acc;
    }
    let g0 = gates[0];
    let g1 = if span >= 2 { gates[1] } else { g0 };
    (g0, g1, dh)
}

#[test]
fn orient_trunk_xor_parity_square_and_five_subcone_read_union_achieve_exact_non_interfering_bisimulation() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 1024usize;
    let layer = 22usize;
    let l_idx = LayerIndex::new(layer);

    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut residuals: Vec<Vec<f64>> = Vec::new();
    let mut push_state = |x: Vec<f64>, res_axis: usize, res_sign: f64| -> usize {
        let idx = rows.len();
        let mut h = vec![0.0_f64; d];
        h[res_axis] = 48.0 * res_sign;
        h[res_axis + 1] = 12.0;
        rows.push(x);
        residuals.push(h);
        idx
    };

    // 1. 4-corner non-convex XOR parity square in `(z_1, z_2)` + Turn-3 candidate axis `z_3`:
    //    - R0_chitchat_ask (Ask):     (+2.3, -2.3,  0.0)  [Turn 0 non-SQL, residual axis 64 (+)]
    //    - R6_ask_ambiguous (Ask):    (-2.3, +2.3, +0.62 / +2.5) [Turn 3 ambiguous SQL, residual axis 64 (-)!]
    //      (`z_3 = +0.62` triggers the `-1.28` SiLU trough if unconstrained; `z_3 = +2.5` triggers
    //       `+5.4` wrong-frame double-firing if unconstrained; opposite residual sign `-48.0` exposes
    //       any cross-subcone radial frame contamination!)
    //    - R1_probe (Probe):          (+2.3, +2.3,  0.0)  [Turn 0 SQL]
    //    - R4_result (Result):        (-2.3, -2.3, -1.5)  [Turn 3 clear SQL]
    let mk_xor = |z1: f64, z2: f64, z3: f64, ripple_col: usize| {
        let mut r = vec![0.0_f64; d];
        r[0] = 2.5;
        r[1] = z1;
        r[2] = z2;
        r[3] = z3;
        r[ripple_col] = 0.15;
        r
    };
    let r0_pos = vec![
        push_state(mk_xor(2.3, -2.3, 0.0, 20), 64, 1.0),
        push_state(mk_xor(2.2, -2.4, 0.0, 21), 64, 1.0),
    ];
    let r6_pos = vec![
        push_state(mk_xor(-2.3, 2.3, 0.62, 22), 64, -1.0),
        push_state(mk_xor(-2.2, 2.4, 2.50, 23), 64, -1.0),
    ];
    let r1_pos = vec![
        push_state(mk_xor(2.3, 2.3, 0.0, 24), 68, 1.0),
        push_state(mk_xor(2.4, 2.2, 0.0, 25), 68, 1.0),
    ];
    let r4_pos = vec![
        push_state(mk_xor(-2.3, -2.3, -1.5, 26), 72, 1.0),
        push_state(mk_xor(-2.2, -2.4, -1.4, 27), 72, 1.0),
    ];

    // 2. 5-subcone `Mode::Read` union (`R3a`, `R3b`, `R3c`, `R3d`, `R9`) with distinct orthogonal
    //    residual frames (`axes 80, 84, 88, 92, 96`) + `theta_rad = 0.85` (any 2 co-firing diodes
    //    would rotate by `1.70 rad > pi/2`), alongside `R8a_write` (`Mode::Write`) and `R5_abstain`
    //    (`Mode::Abstain`), including a second XOR square (`R3a=(+, -)` & `R9=(-, +)` vs `R8a=(+, +)` & `R5=(-, -)`).
    let mk_subcone = |z4: f64, z5: f64, dedicated_ax: usize, amp: f64, ripple: usize| {
        let mut r = vec![0.0_f64; d];
        r[0] = 2.5;
        r[4] = z4;
        r[5] = z5;
        if dedicated_ax > 0 {
            r[dedicated_ax] = amp;
        }
        r[ripple] = 0.15;
        r
    };
    let r3a_pos = vec![
        push_state(mk_subcone(2.3, -2.3, 0, 0.0, 30), 80, 1.0),
        push_state(mk_subcone(2.2, -2.4, 0, 0.0, 31), 80, 1.0),
    ];
    let r9_pos = vec![
        push_state(mk_subcone(-2.3, 2.3, 0, 0.0, 32), 84, -1.0),
        push_state(mk_subcone(-2.4, 2.2, 0, 0.0, 33), 84, -1.0),
    ];
    let r3b_pos = vec![
        push_state(mk_subcone(0.0, 0.0, 6, 2.8, 34), 88, 1.0),
        push_state(mk_subcone(0.0, 0.0, 6, 2.6, 35), 88, 1.0),
    ];
    let r3c_pos = vec![
        push_state(mk_subcone(0.0, 0.0, 7, 2.8, 36), 92, 1.0),
        push_state(mk_subcone(0.0, 0.0, 7, 2.6, 37), 92, 1.0),
    ];
    let r3d_pos = vec![
        push_state(mk_subcone(0.0, 0.0, 8, 2.8, 38), 96, 1.0),
        push_state(mk_subcone(0.0, 0.0, 8, 2.6, 39), 96, 1.0),
    ];
    let r8a_pos = vec![
        push_state(mk_subcone(2.3, 2.3, 0, 0.0, 40), 100, 1.0),
        push_state(mk_subcone(2.4, 2.2, 0, 0.0, 41), 100, 1.0),
    ];
    let r5_pos = vec![
        push_state(mk_subcone(-2.3, -2.3, 0, 0.0, 42), 104, 1.0),
        push_state(mk_subcone(-2.2, -2.4, 0, 0.0, 43), 104, 1.0),
    ];

    let bg_indices = vec![
        push_state(
            {
                let mut r = vec![0.0_f64; d];
                r[0] = -2.4;
                r[10] = 2.6;
                r
            },
            108,
            1.0,
        ),
        push_state(
            {
                let mut r = vec![0.0_f64; d];
                r[0] = -2.3;
                r[11] = 2.5;
                r
            },
            108,
            1.0,
        ),
    ];

    let router_end = bg_indices[0];
    let all_router_rows: Vec<usize> = (0..router_end).collect();
    for c in [1usize, 2] {
        let ask_mid = 0.5 * (rows[r0_pos[0]][c] + rows[r6_pos[0]][c]);
        let sql_mid = 0.5 * (rows[r1_pos[0]][c] + rows[r4_pos[0]][c]);
        assert!((ask_mid - sql_mid).abs() < 1e-12);
    }

    let mode_target_vectors: BTreeMap<Mode, Vec<f64>> = Mode::ALL
        .into_iter()
        .map(|m| (m, canonical_mode_readout_vector(m, d).unwrap()))
        .collect();

    let rules = vec![
        ("R0_chitchat_ask", Mode::Ask, r0_pos),
        ("R6_ask_ambiguous_candidates", Mode::Ask, r6_pos),
        ("R1_probe_catalog_initial", Mode::Probe, r1_pos),
        ("R4_result_readonly_answer", Mode::Result, r4_pos),
        ("R3a_read_after_pragma", Mode::Read, r3a_pos),
        ("R3b_read_on_followup", Mode::Read, r3b_pos),
        ("R3c_read_repair_after_error", Mode::Read, r3c_pos),
        ("R3d_read_second_hop", Mode::Read, r3d_pos),
        ("R9_read_verify_after_write", Mode::Read, r9_pos),
        ("R8a_write_target_row", Mode::Write, r8a_pos),
        ("R5_abstain_zero_rows", Mode::Abstain, r5_pos),
    ];

    let obligations: Vec<PipeSlotObligationSpec> = rules
        .iter()
        .enumerate()
        .map(|(i, (id, mode, pos))| {
            let neg: Vec<usize> = all_router_rows
                .iter()
                .copied()
                .filter(|r| !pos.contains(r))
                .collect();
            PipeSlotObligationSpec {
                organ: None,
                readout_contrast: None,
                obligation_id: (*id).to_string(),
                mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
                expected_mode: Some(*mode),
                layer: l_idx,
                slots: SlotRange::pair(2 * i),
                positive_prompt_indices: pos.clone(),
                negative_prompt_indices: neg,
                background_prompt_indices: bg_indices.clone(),
                v_target: mode_target_vectors[mode].clone(),
                theta_rad: 0.85,
                gate_target: 3.5,
                gate_neg_target: -8.5,
            }
        })
        .collect();

    let spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: BTreeMap::from([(l_idx, rows.clone())]),
        residuals: Some(BTreeMap::from([(l_idx, residuals.clone())])),
        obligations: Some(obligations.clone()),
        mode_target_vectors: Some(mode_target_vectors),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some("rev-xor-20rule-orient".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(32),
        ..CompileCartridgeInputSpec::default()
    };

    let in_path = tmp.path().join("xor_orient_in.json");

    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("XOR parity + 5-subcone Read OrientTrunk cartridge must compile cleanly");

    assert!(prov.bisim.bisimulation_holds());
    assert!(prov.bisim.mode_decode.is_exact());
    assert_eq!(prov.bisim.mode_decode.checked(), 22);
    assert_eq!(prov.bisim.mode_decode.matches(), 22);

    // Standalone `verify_wire_cartridge_bisimulation` with raw input obligations must also pass 100%:
    let capture = TensorPipeCaptureResponse::new(BTreeMap::from([(l_idx, rows.clone())]))
        .with_residuals(BTreeMap::from([(l_idx, residuals.clone())]));
    let standalone_rcpt =
        verify_wire_cartridge_bisimulation(&cartridge, &capture, &obligations).unwrap();
    assert!(standalone_rcpt.bisimulation_holds());
    assert_eq!(standalone_rcpt.mode_decode.matches(), 22);

    let orient_entries = &cartridge.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&l_idx];
    assert_eq!(orient_entries.len(), 11);
    let leak_ceiling = prov.bisim.leak_ceiling;

    // Exact unimodal partition check: on every rule's positive states, ONLY its own diode fires,
    // every sibling (including same-mode R0<->R6 and R3a..R9!) sits at `<= -8.0`, and composed
    // spherical residual norm `||h + sum_e dh_e||_2` is preserved without over-rotation!
    for (rule_idx, (rule_id, _, pos_rows)) in rules.iter().enumerate() {
        for &r_idx in pos_rows {
            let x = &rows[r_idx];
            let h0 = &residuals[r_idx];
            let h0_norm = l2_norm(h0);
            let mut dh_total = vec![0.0_f64; d];

            for (e_idx, entry) in orient_entries.iter().enumerate() {
                let (g0, g1, dh_e) = eval_entry_bf16(entry, x);
                if e_idx == rule_idx {
                    assert!(
                        g0 > 2.8 && g1 > 2.8,
                        "{rule_id} own gate too low on row {r_idx}: ({g0:.3}, {g1:.3})"
                    );
                } else {
                    assert!(
                        g0 <= -8.0 && g1 <= -8.0,
                        "entry {e_idx} ({}) failed to reverse-bias on sibling {rule_id} row {r_idx}: ({g0:.3}, {g1:.3})",
                        rules[e_idx].0
                    );
                    assert!(
                        l2_norm(&dh_e) < leak_ceiling,
                        "entry {e_idx} leaked {} >= {leak_ceiling} on {rule_id} row {r_idx}",
                        l2_norm(&dh_e)
                    );
                }
                for c in 0..d {
                    dh_total[c] += dh_e[c];
                }
            }

            let h_after: Vec<f64> = h0.iter().zip(&dh_total).map(|(a, b)| a + b).collect();
            let h_after_norm = l2_norm(&h_after);
            let rel_norm_err = (h_after_norm - h0_norm).abs() / h0_norm;
            assert!(
                rel_norm_err < 0.04,
                "{rule_id} row {r_idx} spherical norm drifted by {rel_norm_err:.4} (wrong-frame double-firing!)"
            );
            let cos_rot = (dot_f64(h0, &h_after) / (h0_norm * h_after_norm)).clamp(-1.0, 1.0);
            let theta_meas = cos_rot.acos();
            assert!(
                (0.70..1.00).contains(&theta_meas),
                "{rule_id} row {r_idx} measured rotation {theta_meas:.3} rad outside single-diode [0.70, 1.00]"
            );
        }
    }
}

#[test]
fn orient_trunk_overlapping_same_mode_subcones_partition_into_safe_non_trough_band() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 1024usize;
    let l_idx = LayerIndex::new(22);

    let mk_row = |c0: f64, ax: usize, amp: f64, extra_ax: usize, extra_amp: f64| {
        let mut r = vec![0.0_f64; d];
        r[0] = c0;
        r[ax] = amp;
        if extra_ax > 0 {
            r[extra_ax] = extra_amp;
        }
        r
    };

    // Row 2 is near-collinear with Row 0 (`cos > 0.998`), making `-8.5` reverse-bias between
    // `R_read_primary` (`[0, 1]`) and `R_read_overlap` (`[2, 3]`) Cauchy-Schwarz infeasible on Row 2,
    // while Row 3 IS disjoint (`axis 2`) and must still be reverse-biased `<= -8.0`!
    let rows = vec![
        mk_row(2.4, 1, 2.8, 20, 0.05),
        mk_row(2.4, 1, 2.7, 21, 0.05),
        mk_row(2.4, 1, 2.79, 22, 0.05),
        mk_row(2.4, 2, 2.8, 23, 0.05),
        mk_row(2.4, 3, 2.9, 24, 0.05),
        mk_row(-2.2, 4, 2.5, 25, 0.05),
    ];
    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| v * 4.0).collect())
        .collect();
    let mode_target_vectors = BTreeMap::from([
        (Mode::Read, canonical_mode_readout_vector(Mode::Read, d).unwrap()),
        (Mode::Write, canonical_mode_readout_vector(Mode::Write, d).unwrap()),
    ]);

    let mk_ob = |id: &str, mode: Mode, lo: usize, pos: Vec<usize>, neg: Vec<usize>| {
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: id.to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            expected_mode: Some(mode),
            layer: l_idx,
            slots: SlotRange::pair(lo),
            positive_prompt_indices: pos,
            negative_prompt_indices: neg,
            background_prompt_indices: vec![5],
            v_target: Vec::new(),
            theta_rad: 0.45,
            gate_target: 3.4,
            gate_neg_target: -8.2,
        }
    };

    let spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: BTreeMap::from([(l_idx, rows.clone())]),
        residuals: Some(BTreeMap::from([(l_idx, residuals)])),
        obligations: Some(vec![
            mk_ob("R_read_primary", Mode::Read, 0, vec![0, 1], vec![2, 3, 4]),
            mk_ob("R_read_overlap", Mode::Read, 2, vec![2, 3], vec![0, 1, 4]),
            mk_ob("R_write", Mode::Write, 4, vec![4], vec![0, 1, 2, 3]),
        ]),
        mode_target_vectors: Some(mode_target_vectors),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(32),
        ..CompileCartridgeInputSpec::default()
    };

    let in_path = tmp.path().join("overlap_in.json");

    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("Tier-2 safe-band fallback must compile overlapping same-mode sub-cones cleanly");
    assert!(prov.bisim.bisimulation_holds());
    assert!(prov.bisim.mode_decode.is_exact());

    let entries = &cartridge.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&l_idx];
    // Disjoint sibling row 3 must still be reverse-biased `<= -8.0` on `R_read_primary`:
    let (g_disj_0, g_disj_1, _) = eval_entry_bf16(&entries[0], &rows[3]);
    assert!(
        g_disj_0 <= -8.0 && g_disj_1 <= -8.0,
        "disjoint sibling row 3 must stay clamped <= -8.0, got ({g_disj_0:.3}, {g_disj_1:.3})"
    );
    // Overlapping sibling row 2 must stay strictly out of `(-6.0, -0.15)` SiLU trough and `<= 3.95`:
    let (g_ov_0, g_ov_1, _) = eval_entry_bf16(&entries[0], &rows[2]);
    assert!(
        (-0.15..=3.95).contains(&g_ov_0) && (-0.15..=3.95).contains(&g_ov_1),
        "overlapping sibling row 2 escaped safe band: ({g_ov_0:.3}, {g_ov_1:.3})"
    );
}

#[test]
fn bisimulation_rejects_same_mode_silu_trough_cancellation_and_double_firing_overrotation() {
    let d = 8usize;
    let l0 = LayerIndex::new(0);
    let rows = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R0 (Ask)
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R6 (Ask)
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R1 (Probe)
    ];
    let residuals = vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0]; 3];
    let capture = TensorPipeCaptureResponse::new(BTreeMap::from([(l0, rows)]))
        .with_residuals(BTreeMap::from([(l0, residuals)]));

    let v_ask = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let v_probe = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let obs = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R0_ask".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Ask),
            layer: l0,
            slots: SlotRange::try_new(16, 18).unwrap(),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![2],
            background_prompt_indices: Vec::new(),
            v_target: v_ask.clone(),
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R6_ask".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Ask),
            layer: l0,
            slots: SlotRange::try_new(18, 20).unwrap(),
            positive_prompt_indices: vec![1],
            negative_prompt_indices: vec![2],
            background_prompt_indices: Vec::new(),
            v_target: v_ask,
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R1_probe".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Probe),
            layer: l0,
            slots: SlotRange::try_new(20, 22).unwrap(),
            positive_prompt_indices: vec![2],
            negative_prompt_indices: vec![0, 1],
            background_prompt_indices: Vec::new(),
            v_target: v_probe,
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
    ];

    // (a) `R0_ask` lands at `-1.28` (`SiLU(-1.28) = -0.2785`) on sibling `R6_ask` (row 1):
    let e_r0_trough = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 18,
        w_gate: vec![vec![3.5, -1.28, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 3 { vec![0.5, 0.5] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };
    let e_r6_ok = WireSlotEntryJson {
        slot_lo: 18,
        slot_hi: 20,
        w_gate: vec![vec![-9.0, 3.5, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 3 { vec![1.0, 1.0] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };
    let e_r1_ok = WireSlotEntryJson {
        slot_lo: 20,
        slot_hi: 22,
        w_gate: vec![vec![-9.0, -9.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 4 { vec![1.0, 1.0] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };

    let mk_cart = |entries: Vec<WireSlotEntryJson>| WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        checkpoint_compatibility: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: BTreeMap::from([(
            WireBankKey(CartridgeBank::OrientTrunk),
            BTreeMap::from([(l0, entries)]),
        )]),
        permanent_static: BTreeMap::new(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
        ..Default::default()
    };

    let trough_err = verify_wire_cartridge_bisimulation(
        &mk_cart(vec![e_r0_trough, e_r6_ok.clone(), e_r1_ok.clone()]),
        &capture,
        &obs,
    )
    .expect_err("SiLU trough on same-mode sibling must fail closed");
    assert!(
        trough_err.to_string().contains("SiLU trough"),
        "unexpected error: {trough_err}"
    );

    // (b) Double-firing over-rotation past `pi/2`: each diode individually steps radial `-2.38` on
    //     `h0[7] = +4.0` (`+1.62 > 0`, `< pi/2` on row 0 where only `R0` fires), whereas on row 1
    //     both `R0` and `R6` co-fire (`+4.0 - 4.76 = -0.76 < 0`), over-rotating past `pi/2`:
    let mut e_r0_overrot = e_r6_ok.clone();
    e_r0_overrot.slot_lo = 16;
    e_r0_overrot.slot_hi = 18;
    e_r0_overrot.w_gate = vec![vec![3.5, 3.5, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2];
    e_r0_overrot.w_up = vec![vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2];
    e_r0_overrot.w_down[7] = vec![-0.7, 0.0];
    let mut e_r6_overrot = e_r6_ok;
    e_r6_overrot.w_down[7] = vec![-0.7, 0.0];
    let overrot_err = verify_wire_cartridge_bisimulation(
        &mk_cart(vec![e_r0_overrot, e_r6_overrot, e_r1_ok]),
        &capture,
        &obs,
    )
    .expect_err("over-rotation past pi/2 must fail closed");
    assert!(
        overrot_err.to_string().contains("over-rotated residual past pi/2"),
        "unexpected error: {overrot_err}"
    );
}

#[test]
fn circuit_subcone_union_allocates_disjoint_stiefel_pairs_and_rejects_duplicate_locus() {
    let d = 32usize;
    let l22 = LayerIndex::new(22);
    let mk_vec = |idx: usize, val: f64| {
        let mut v = vec![0.0_f64; d];
        v[idx] = val;
        v
    };
    let v_ask = normalize_unit_vec(&mk_vec(20, 1.0)).unwrap();
    let ask_organ = Organ::ResidualRotation {
        layer: l22,
        target_dir: v_ask,
        angle: ChordalAngleRad::new(0.65),
    };

    let (r0, r6) = (Locus::new(), Locus::new());
    // Duplicate Locus in `try_subcone_union` must fail closed instead of coalescing to `2 * theta`:
    assert!(Circuit::try_subcone_union([r0, r0], ask_organ.clone()).is_err());
    assert!(Circuit::try_subcone_union(std::iter::empty(), ask_organ.clone()).is_err());
    assert!(Circuit::try_named_subcone_union([(r0, "dup"), (r6, "dup")], ask_organ.clone()).is_err());

    // Contrast: shared `Locus` (`&`) coalesces to 2 slots, whereas `named_subcone_union` allocates 4 slots:
    let shared_coalesced = (r0.drives(ask_organ.clone())
        & r0.drives(Organ::ResidualRotation {
            layer: l22,
            target_dir: mk_vec(21, 1.0),
            angle: ChordalAngleRad::new(0.30),
        }))
    .mounted_on(HostSpan::orient_trunk());
    let shared_plan = allocate_neural_registers(&shared_coalesced, 32).unwrap();
    assert_eq!(shared_plan.coalesced_groups.len(), 1);
    assert_eq!(shared_plan.max_widened_slots_used, 2);

    let orient_span = HostSpan::orient_trunk();
    assert_eq!(
        orient_span.to_span_cartridge(),
        Some(portia_core::SpanCartridge::orient_trunk(
            GrammarCartridgeSpec::Unconstrained
        ))
    );
    assert_eq!(HostSpan::permanent_static().to_span_cartridge(), None);

    let ask_union = Circuit::named_subcone_union(
        [(r0, "R0_chitchat_ask"), (r6, "R6_ask_ambiguous")],
        ask_organ,
    )
    .mounted_on(orient_span);
    let union_plan = allocate_neural_registers(&ask_union, 32).unwrap();
    assert_eq!(union_plan.coalesced_groups.len(), 2);
    assert_eq!(union_plan.max_widened_slots_used, 4);

    // Compile the 2-subcone XOR `ask_union` directly through `compile_circuit`:
    let x_r0 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = 2.5;
        v[2] = -2.5;
        v
    };
    let x_r6 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = -2.5;
        v[2] = 2.5;
        v
    };
    let x_r1 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = 2.5;
        v[2] = 2.5;
        v
    };
    let x_r4 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = -2.5;
        v[2] = -2.5;
        v
    };

    let mut reg = CaptureRegistry::new();
    reg.bind_locus(
        r0,
        LocusCapture::new(
            l22,
            StateMatrix::from_rows("r0_on", std::slice::from_ref(&x_r0)).unwrap(),
            StateMatrix::from_rows("r0_res", &[mk_vec(10, 24.0)]).unwrap(),
            StateMatrix::from_rows("r0_off", &[x_r6.clone(), x_r1.clone(), x_r4.clone()]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus(
        r6,
        LocusCapture::new(
            l22,
            StateMatrix::from_rows("r6_on", std::slice::from_ref(&x_r6)).unwrap(),
            StateMatrix::from_rows("r6_res", &[mk_vec(11, 24.0)]).unwrap(),
            StateMatrix::from_rows("r6_off", &[x_r0, x_r1, x_r4]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".into(),
        base_intermediate_size: 256,
        widened_slot_capacity: 16,
        ..Default::default()
    };
    let compiled = compile_circuit(&ask_union, &reg, &geom).unwrap();
    assert!(compiled
        .manifest
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .bisimulation_holds());
}
