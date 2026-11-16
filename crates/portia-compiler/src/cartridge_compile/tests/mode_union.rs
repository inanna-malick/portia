//! Root 4A regression suite: same-mode `OrientTrunk` union eliminates friendly-fire dead-zone
//! trenches at midpoints $\frac{1}{2}(\mathbf{x}_a + \mathbf{x}_b)$ while preserving cross-mode and
//! background leak bounds (`cartridge_compile::mode_union_tests`).

use crate::cartridge_compile::*;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64};
use crate::wire::{canonical_mode_readout_vector, WireSlotEntryJson};
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, WireBankKey};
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

fn project_tangent_unit(v: &[f64], u_rad: &[f64]) -> Vec<f64> {
    let rad = dot_f64(v, u_rad);
    let raw: Vec<f64> = v
        .iter()
        .zip(u_rad)
        .map(|(&vi, &ri)| vi - rad * ri)
        .collect();
    normalize_unit_vec(&raw).expect("non-degenerate tangent vector")
}

#[test]
fn orient_trunk_same_mode_subcones_preserve_midpoint_push_and_cross_mode_suppression() {
    let tmp = tempfile::tempdir().unwrap();
    // Test directly at Qwen3.5-0.8B `d_model = 1024` (`base_intermediate_size = 3584`).
    let d = 1024usize;
    let layer = 22usize;
    let l_idx = LayerIndex::new(layer);

    let mk_row = |carrier: f64, ax: usize, amp: f64, ripple: usize| {
        let mut r = vec![0.0_f64; d];
        r[0] = carrier;
        r[ax] = amp;
        r[16 + ripple] = 0.25;
        r
    };

    // Disjoint sub-cones:
    // - rows 0..2: `R_read_a` (`Mode::Read`, axis 1)
    // - rows 2..4: `R_read_b` (`Mode::Read`, axis 2)
    // - rows 4..6: `R_write`  (`Mode::Write`, axis 3)
    // - rows 6..8: background states (axis 4, inverted carrier)
    let rows = vec![
        mk_row(2.4, 1, 2.8, 0),
        mk_row(2.4, 1, 2.6, 1),
        mk_row(2.4, 2, 2.8, 2),
        mk_row(2.4, 2, 2.6, 3),
        mk_row(2.4, 3, 2.9, 4),
        mk_row(2.4, 3, 2.7, 5),
        mk_row(-2.2, 4, 2.5, 6),
        mk_row(-2.2, 4, 2.3, 7),
    ];
    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| v * 4.0).collect())
        .collect();

    let v_read = canonical_mode_readout_vector(Mode::Read, d).unwrap();
    let v_write = canonical_mode_readout_vector(Mode::Write, d).unwrap();
    let mode_target_vectors =
        BTreeMap::from([(Mode::Read, v_read.clone()), (Mode::Write, v_write.clone())]);

    let mk_orient = |id: &str, mode: Mode, slot_lo: usize, pos: Vec<usize>, neg: Vec<usize>| {
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: id.to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            expected_mode: Some(mode),
            layer,
            slots: SlotRange::pair(slot_lo),
            positive_prompt_indices: pos,
            // Intentionally include all other router rows (including same-mode sibling rows!)
            // to prove legacy all-router-row callers also get automatic same-mode union filtering.
            negative_prompt_indices: neg,
            background_prompt_indices: vec![6, 7],
            v_target: Vec::new(),
            theta_rad: 0.65,
            gate_target: 3.5,
            gate_neg_target: -8.5,
        }
    };

    let spec: CompileCartridgeInputSpec = serde_json::from_value(serde_json::json!({
        "status": "activations",
        "activations": { "22": rows },
        "residuals": { "22": residuals },
        "obligations": [
            mk_orient("R_read_a", Mode::Read, 0, vec![0, 1], vec![2, 3, 4, 5]),
            mk_orient("R_read_b", Mode::Read, 2, vec![2, 3], vec![0, 1, 4, 5]),
            mk_orient("R_write", Mode::Write, 4, vec![4, 5], vec![0, 1, 2, 3]),
        ],
        "mode_target_vectors": mode_target_vectors,
        "model_family": "Qwen/Qwen3.5-0.8B-Base",
        "checkpoint_revision": "rev-wave13d-mode-union",
        "base_intermediate_size": 3584,
        "widened_slots": 32,
    }))
    .unwrap();

    let in_path = tmp.path().join("mode_union_in.json");
    let out_path = tmp.path().join("mode_union_out.json");
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let (cartridge, prov) = compile_cartridge_for_tables(
        &in_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_path,
    )
    .expect("OrientTrunk mode-union cartridge must compile and pass bisimulation");

    assert!(prov.bisim.bisimulation_holds());
    assert!(prov.bisim.mode_decode.is_exact());
    let leak_ceiling = prov.bisim.leak_ceiling;

    let orient_entries = &cartridge.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&l_idx];
    assert_eq!(orient_entries.len(), 3, "expected R_read_a, R_read_b, and R_write entries");

    // (a) Midpoint `0.5 * (x_a + x_b)` between disjoint `Mode::Read` sub-cones has ZERO dead-zone trench!
    for &ia in &[0usize, 1] {
        for &ib in &[2usize, 3] {
            let x_mid: Vec<f64> = (0..d).map(|c| 0.5 * (rows[ia][c] + rows[ib][c])).collect();
            let h_mid: Vec<f64> = (0..d)
                .map(|c| 0.5 * (residuals[ia][c] + residuals[ib][c]))
                .collect();
            let u_rad = normalize_unit_vec(&h_mid).unwrap();
            let u_read_tan = project_tangent_unit(&v_read, &u_rad);
            let u_write_tan = project_tangent_unit(&v_write, &u_rad);

            let (ga0, ga1, dh_a) = eval_entry_bf16(&orient_entries[0], &x_mid);
            let (gb0, gb1, dh_b) = eval_entry_bf16(&orient_entries[1], &x_mid);
            let (gw0, gw1, dh_w) = eval_entry_bf16(&orient_entries[2], &x_mid);

            assert!(
                ga0 > 0.5 && ga1 > 0.5 && gb0 > 0.5 && gb1 > 0.5,
                "same-mode Read gates must stay open at midpoint ({ia},{ib}): a=({ga0:.3},{ga1:.3}), b=({gb0:.3},{gb1:.3})"
            );
            assert!(
                gw0 <= -8.0 && gw1 <= -8.0,
                "cross-mode Write gate must stay clamped <= -8.0 at Read midpoint: ({gw0:.3},{gw1:.3})"
            );

            let mut dh_comp = vec![0.0_f64; d];
            for c in 0..d {
                dh_comp[c] = dh_a[c] + dh_b[c] + dh_w[c];
            }
            let comp_rad = dot_f64(&dh_comp, &u_rad);
            let dh_tan: Vec<f64> = (0..d).map(|c| dh_comp[c] - comp_rad * u_rad[c]).collect();
            let tan_norm = l2_norm(&dh_tan);
            assert!(tan_norm > 0.1, "composed tangential push collapsed at midpoint: {tan_norm}");
            let read_cos = dot_f64(&dh_tan, &u_read_tan) / tan_norm;
            let write_cos = dot_f64(&dh_tan, &u_write_tan) / tan_norm;
            assert!(
                read_cos > 0.85 && read_cos > write_cos + 0.5,
                "composed midpoint push must align strongly with Mode::Read: read_cos={read_cos:.4}, write_cos={write_cos:.4}"
            );
        }
    }

    // (b) On `R_write` states (4..6), both `Mode::Read` entries stay clamped and leak < leak_ceiling;
    //     on background states (6..8), every entry and total composed bank leak stay < leak_ceiling.
    for &iw in &[4usize, 5] {
        for read_entry in &orient_entries[..2] {
            let (g0, g1, dh_leak) = eval_entry_bf16(read_entry, &rows[iw]);
            assert!(g0 <= -8.0 && g1 <= -8.0, "Read gate leaked on R_write row {iw}: ({g0}, {g1})");
            assert!(l2_norm(&dh_leak) < leak_ceiling);
        }
    }
    for &ibg in &[6usize, 7] {
        let mut dh_bg_comp = vec![0.0_f64; d];
        for e in orient_entries {
            let (g0, g1, dh_e) = eval_entry_bf16(e, &rows[ibg]);
            assert!(g0 <= -8.0 && g1 <= -8.0, "gate leaked on bg row {ibg}: ({g0}, {g1})");
            assert!(l2_norm(&dh_e) < leak_ceiling);
            for c in 0..d {
                dh_bg_comp[c] += dh_e[c];
            }
        }
        assert!(
            l2_norm(&dh_bg_comp) < leak_ceiling,
            "composed background leak {} >= {leak_ceiling}",
            l2_norm(&dh_bg_comp)
        );
    }
}
