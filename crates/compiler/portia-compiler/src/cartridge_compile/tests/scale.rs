//! End-to-end scale-aware (`d = 1024 / 2048 / 2560`) compile & class-balanced
//! (`20:1` `Probe : Write`) geometry seam tests for `cartridge_compile` (`scale_tests`).

use crate::cartridge_compile::*;
use crate::numerics::stratify::stratified_centroid_prototypes;
use crate::numerics::StateMatrix;
use crate::solvers::conic::scale::{negative_row_budget, positive_row_budget};
use crate::solvers::V2SolverConfig;
use crate::wire::canonical_mode_readout_vector;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const SCALES: [usize; 3] = [1024, 2048, 2560];
const LAYER: usize = 22;

fn nuisance(row: usize, coord: usize, amp: f64) -> f64 {
    let mut h = (row as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (coord as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 31;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 27;
    amp * (((h % 999_983) as f64) / 999_983.0 - 0.5)
}

fn episode_rows(d: usize, n_write: usize, n_probe: usize) -> Vec<Vec<f64>> {
    let mut rows = Vec::with_capacity(n_write + n_probe + 4);
    for r in 0..n_write {
        let mut v = vec![0.0; d];
        v[0] = 3.0;
        v[1] = 2.2 + 0.1 * (r as f64);
        for (c, slot) in v.iter_mut().enumerate().skip(2) {
            *slot = nuisance(r, c, 0.08);
        }
        rows.push(v);
    }
    for r in 0..n_probe {
        let mut v = vec![0.0; d];
        v[0] = 3.0;
        v[1] = -2.0 + 0.12 * ((r % 9) as f64 - 4.0);
        for (c, slot) in v.iter_mut().enumerate().skip(2) {
            *slot = nuisance(1000 + r, c, 0.35);
        }
        rows.push(v);
    }
    for r in 0..4 {
        let mut v = vec![0.0; d];
        v[0] = -2.4;
        v[1] = -1.1;
        for (c, slot) in v.iter_mut().enumerate().skip(2) {
            *slot = nuisance(9000 + r, c, 0.3);
        }
        rows.push(v);
    }
    rows
}

fn obligation(
    id: &str,
    mode: Mode,
    slot_lo: usize,
    pos: Vec<usize>,
    neg: Vec<usize>,
    bg: Vec<usize>,
) -> PipeSlotObligationSpec {
    PipeSlotObligationSpec {
        organ: None,
        readout_contrast: None,
        obligation_id: id.to_string(),
        mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
        expected_mode: Some(mode),
        layer: LayerIndex::new(LAYER),
        slots: SlotRange::pair(slot_lo),
        positive_prompt_indices: pos,
        negative_prompt_indices: neg,
        background_prompt_indices: bg,
        v_target: Vec::new(),
        theta_rad: match mode {
            Mode::Write => 0.74,
            Mode::Probe | Mode::Read | Mode::Ask | Mode::Result | Mode::Abstain => 0.58,
        },
        gate_target: 3.45,
        gate_neg_target: -8.2,
    }
}

pub(super) fn episode_spec(d: usize, n_probe: usize) -> CompileCartridgeInputSpec {
    let rows = episode_rows(d, 3, n_probe);
    let total = rows.len();
    let bg: Vec<usize> = (total - 4..total).collect();
    let write_pos: Vec<usize> = (0..3).collect();
    let probe_pos: Vec<usize> = (3..3 + n_probe).collect();
    let mode_target_vectors = BTreeMap::from([
        (
            Mode::Write,
            canonical_mode_readout_vector(Mode::Write, d).unwrap(),
        ),
        (
            Mode::Probe,
            canonical_mode_readout_vector(Mode::Probe, d).unwrap(),
        ),
    ]);
    let residuals = rows
        .iter()
        .map(|r| r.iter().map(|&v| v * 4.0).collect())
        .collect();
    let layer_idx = LayerIndex::new(LAYER);
    CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        fit_evidence: Default::default(),
        slot_obligations: vec![],
        capture_scope: None,
        placement_measurements: None,
        sibling_pairs: None,
        oracle_decisions: Vec::new(),
        activations_safetensors: None,
        activations_safetensors_sha256: None,
        activations: BTreeMap::from([(layer_idx, rows)]),
        residuals: Some(BTreeMap::from([(layer_idx, residuals)])),
        obligations: Some(vec![
            obligation(
                "read_then_write",
                Mode::Write,
                0,
                write_pos,
                Vec::new(),
                bg.clone(),
            ),
            obligation("schema_probe", Mode::Probe, 2, probe_pos, Vec::new(), bg),
        ]),
        mode_target_vectors: Some(mode_target_vectors),
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        row_trajectory_ids: Vec::new(),
        lowered_circuit_plan: None,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some("rev-scale-test".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(64),
        compiler_weight_geometry: None,
        background_activations: None,
        allow_synthetic_fixture_targets: false,
    }
}

pub(super) fn write_spec(dir: &Path, name: &str, spec: &CompileCartridgeInputSpec) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, serde_json::to_string(spec).unwrap()).unwrap();
    p
}

#[test]
fn compile_geometry_preserves_imbalanced_negatives_for_exact_kkt_active_set() {
    let tmp = tempfile::tempdir().unwrap();
    let spec = episode_spec(1024, 600);
    let path = write_spec(tmp.path(), "imbalanced.json", &spec);
    let prep = crate::cartridge_compile::prepare::prepare_compile_inputs(
        CompileCartridgeInputSpec::read(&path).unwrap(),
        &path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
    )
    .expect("prepare inputs");
    let lowered = crate::cartridge_compile::elaborate::elaborate_circuit_and_geometry(&prep).expect("lower geometry");

    let (w_loc, w_lay) = lowered.loci_by_rule["read_then_write"];
    let write_cap = lowered
        .registry
        .resolve(w_loc.into(), w_lay)
        .expect("write rule capture");
    assert_eq!(
        write_cap.off_cursor_pre_mlp.nrows(),
        600 + 4,
        "all distinct negative/background rows must reach exact KKT active-set cutting planes"
    );
    let (p_loc, p_lay) = lowered.loci_by_rule["schema_probe"];
    let probe_cap = lowered
        .registry
        .resolve(p_loc.into(), p_lay)
        .expect("probe capture");
    assert!(probe_cap.on_cursor_pre_mlp.nrows() <= positive_row_budget(1024));
    let default_cfg = V2SolverConfig::default();
    assert!(write_cap.solver_config.trust_radius > default_cfg.trust_radius);
    assert!(write_cap.solver_config.gamma_within_cov > default_cfg.gamma_within_cov);
    assert!((write_cap.solver_config.g_neg_ceiling + 8.2).abs() < 1e-9);
    assert_eq!(write_cap.solver_config.g_pos_target, 3.45);
    assert_eq!(write_cap.on_cursor_pre_mlp.nrows(), 3, "rare Write rows kept");
}

fn merged_episode_spec(d: usize, n_probe: usize) -> CompileCartridgeInputSpec {
    let mut spec = episode_spec(d, n_probe);
    let total = 3 + n_probe + 4;
    let mut merged_pos: Vec<usize> = (0..3 + n_probe).collect();
    merged_pos.sort_unstable();
    let mut merged = obligation(
        "merged_probe_write",
        Mode::Probe,
        4,
        merged_pos,
        Vec::new(),
        (total - 4..total).collect(),
    );
    merged.v_target = Vec::new();
    spec.obligations = Some({
        let mut obs = spec.obligations.unwrap_or_default();
        obs.push(merged);
        obs
    });
    spec
}

#[test]
fn compile_on_cursor_selection_is_class_balanced_not_uniform() {
    let mut labels: BTreeMap<usize, usize> = BTreeMap::new();
    for r in 0..4800usize {
        labels.insert(r, crate::cartridge_compile::elaborate::on_cursor::STRATUM_SIBLING_MODE_BASE);
    }
    for r in 4800..4820usize {
        labels.insert(r, crate::cartridge_compile::elaborate::on_cursor::STRATUM_SIBLING_MODE_BASE + 3);
    }
    let pos: Vec<usize> = (0..4820).collect();
    let kept = crate::cartridge_compile::elaborate::on_cursor::select_on_cursor_rows(&labels, &pos, positive_row_budget(1024));
    assert!(kept.len() <= positive_row_budget(1024), "budget exceeded");
    let rare: Vec<usize> = kept.iter().copied().filter(|r| *r >= 4800).collect();
    assert_eq!(rare.len(), 20, "rare positive sub-stratum must be retained 100%");
    assert!(kept.contains(&0) && kept.contains(&4799));
    assert_eq!(
        kept,
        crate::cartridge_compile::elaborate::on_cursor::select_on_cursor_rows(&labels, &pos, positive_row_budget(1024))
    );
}

#[test]
fn compile_geometry_keeps_rare_on_cursor_sub_stratum_rows_verbatim() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 1024usize;
    let n_probe = 200usize;
    let spec = merged_episode_spec(d, n_probe);
    let path = write_spec(tmp.path(), "merged_on_cursor.json", &spec);
    let prep = crate::cartridge_compile::prepare::prepare_compile_inputs(
        CompileCartridgeInputSpec::read(&path).unwrap(),
        &path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
    )
    .expect("prepare inputs");
    let lowered = crate::cartridge_compile::elaborate::elaborate_circuit_and_geometry(&prep).expect("lower geometry");

    let (m_loc, m_lay) = lowered.loci_by_rule["merged_probe_write"];
    let merged = lowered
        .registry
        .resolve(m_loc.into(), m_lay)
        .expect("merged capture");
    assert!(merged.on_cursor_pre_mlp.nrows() > 3);
    assert!(merged.on_cursor_pre_mlp.nrows() <= positive_row_budget(d));
    assert!(3 + n_probe > positive_row_budget(d));

    let acts = &prep.capture.activations[&LayerIndex::new(LAYER)];
    let kept: Vec<Vec<f64>> = (0..merged.on_cursor_pre_mlp.nrows())
        .map(|r| merged.on_cursor_pre_mlp.row(r).to_vec())
        .collect();
    for (r, row) in acts.iter().take(3).enumerate() {
        assert!(
            kept.contains(row),
            "rare Write positive row {r} was dropped by on-cursor striding"
        );
    }
}

#[test]
fn compile_scale_configs_remain_feasible_and_calm_across_hidden_dims() {
    for d in SCALES {
        let cfg = V2SolverConfig::for_hidden_dim(d, positive_row_budget(d), negative_row_budget(d));
        assert!(negative_row_budget(d) * 2 == d);
        assert!((positive_row_budget(d) + negative_row_budget(d)) * 3 <= 2 * d);
        assert!(cfg.trust_radius.is_finite() && cfg.gamma_within_cov.is_finite());
        assert!((cfg.g_pos_target - 3.2).abs() < 1e-12);
        assert!((cfg.g_neg_ceiling + 8.0).abs() < 1e-12);

        let mat = StateMatrix::from_rows("scale_probe", &episode_rows(d, 2, 40)).unwrap();
        let strata: Vec<usize> = (0..mat.nrows()).map(|i| if i < 2 { 3 } else { 0 }).collect();
        let proj = stratified_centroid_prototypes(
            "scale_probe_proto",
            &mat,
            &strata,
            negative_row_budget(d),
        )
        .unwrap();
        assert_eq!(proj.matrix.nrows(), mat.nrows(), "inside budget: untouched");
    }
}

#[test]
fn compile_end_to_end_imbalanced_episode_holds_diode_bisimulation() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 1024usize;
    let spec = episode_spec(d, 40);
    let in_path = write_spec(tmp.path(), "e2e_imbalanced.json", &spec);

    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("imbalanced wide-schema episode must compile");

    assert!(prov.bisim.bisimulation_holds());
    assert!(prov.hidden_dim == d);
    assert!(prov.bisim.min_positive_gate_pre_silu >= 3.0);
    assert!(prov.bisim.max_negative_gate_pre_silu <= -7.95);
    assert!(prov.bisim.max_negative_swiglu_leak_l2 < 0.25);
    for entries in cartridge.banks.values().flat_map(|m| m.values()) {
        assert!(!entries.is_empty());
        for e in entries {
            for m in [&e.w_gate, &e.w_up, &e.w_down] {
                assert!(m.iter().flatten().any(|v| v.is_finite() && *v != 0.0));
            }
        }
    }
}
