//! Real captured `Qwen3.5-0.8B` fixture test for `cartridge_compile` (`capture_fixture_tests`).

use crate::cartridge_compile::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn compile_compiles_real_captured_qwen35_08b_astra_verification_payload() {
    let Some(real_path_str) = std::env::var("PORTIA_CAPTURE_FIXTURE_JSON").ok() else {
        return;
    };
    let real_path = std::path::Path::new(&real_path_str);
    if !real_path.exists() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let in_path = if cfg!(debug_assertions) {
        let raw = std::fs::read_to_string(real_path).unwrap();
        let mut spec: CompileCartridgeInputSpec = serde_json::from_str(&raw).unwrap();
        spec.capture_row_banks.clear();
        spec.required_payload_modes.clear();
        if let Some(ref mut obs) = spec.obligations {
            obs.truncate(3);
            let mut keep_rows = BTreeSet::new();
            for ob in obs.iter() {
                keep_rows.extend(&ob.positive_prompt_indices);
                keep_rows.extend(ob.negative_prompt_indices.iter().take(12));
                keep_rows.extend(ob.background_prompt_indices.iter().take(12));
            }
            let remap: BTreeMap<usize, usize> = keep_rows
                .iter()
                .copied()
                .enumerate()
                .map(|(ni, oi)| (oi, ni))
                .collect();
            for rows in spec.activations.values_mut() {
                *rows = keep_rows.iter().map(|&oi| rows[oi].clone()).collect();
            }
            if let Some(ref mut res_map) = spec.residuals {
                for rows in res_map.values_mut() {
                    *rows = keep_rows.iter().map(|&oi| rows[oi].clone()).collect();
                }
            }
            for ob in obs.iter_mut() {
                ob.positive_prompt_indices.retain_mut(|i| {
                    if let Some(&n) = remap.get(i) {
                        *i = n;
                        true
                    } else {
                        false
                    }
                });
                ob.negative_prompt_indices.retain(|i| remap.contains_key(i));
                for i in &mut ob.negative_prompt_indices {
                    *i = remap[i];
                }
                ob.background_prompt_indices
                    .retain(|i| remap.contains_key(i));
                for i in &mut ob.background_prompt_indices {
                    *i = remap[i];
                }
            }
        }
        if let Some(ref mut g) = spec.compiler_weight_geometry {
            if g.vocab_top_k_eigvecs.len() > 16 && g.vocab_top_k_eigvecs[0].len() == 1024 {
                g.vocab_top_k_eigvecs.truncate(16);
            }
        }
        let sliced = tmp.path().join("sliced_real_08b.json");
        std::fs::write(&sliced, serde_json::to_string(&spec).unwrap()).unwrap();
        sliced
    } else {
        real_path.to_path_buf()
    };

    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("v2 compile on real Qwen3.5-0.8B captured activations must succeed");

    assert!(prov.bisim.bisimulation_holds());
    assert_eq!(prov.hidden_dim, 1024);
    cartridge.verify_schema_integrity().unwrap();

    for (layer_k, static_entries) in &cartridge.permanent_static {
        let static_slots: BTreeSet<usize> = static_entries
            .iter()
            .flat_map(|e| e.slot_lo..e.slot_hi)
            .collect();
        for bank_layers in cartridge.banks.values() {
            if let Some(dyn_entries) = bank_layers.get(layer_k) {
                for de in dyn_entries {
                    for s in de.slot_lo..de.slot_hi {
                        assert!(
                            !static_slots.contains(&s),
                            "layer {layer_k} slot {s} collides between permanent_static and dynamic bank"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn read_only_compile_prunes_write_mode_from_explicit_six_mode_oracle_capture_bundle() {
    use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, WireBankKey};

    let unit_vec = |d: usize, idx: usize| -> Vec<f64> {
        let mut v = vec![0.0; d];
        v[idx] = 1.0;
        v
    };
    let d = 24usize;
    let base_inter = 48usize;
    let layer = LayerIndex::new(22);
    let mut activations = Vec::new();
    let mut row_banks = Vec::new();
    let mut obligations = Vec::new();
    let mut named = BTreeMap::new();
    for (idx, mode) in Mode::ALL.into_iter().enumerate() {
        named.insert(mode.as_str().to_owned(), unit_vec(d, idx));
        named.insert((100 + 2 * idx).to_string(), unit_vec(d, 6 + 2 * idx));
        named.insert((101 + 2 * idx).to_string(), unit_vec(d, 7 + 2 * idx));
        activations.push(unit_vec(d, idx));
        row_banks.push(WireBankKey(CartridgeBank::OrientTrunk));
    }
    for (idx, mode) in Mode::ALL.into_iter().enumerate() {
        let neg: Vec<usize> = (0..6).filter(|&j| j != idx).collect();
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: format!("router_{idx}"),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            expected_mode: Some(mode),
            layer: portia_core::LayerIndex::new(22),
            slots: SlotRange::pair(base_inter + 2 * idx),
            positive_prompt_indices: vec![idx],
            negative_prompt_indices: neg,
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: 0.65,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        });
    }
    for (idx, mode) in Mode::ALL.into_iter().enumerate() {
        let pos_row = activations.len();
        let mut p = unit_vec(d, 6 + 2 * idx);
        p[18] = 0.25;
        activations.push(p);
        row_banks.push(WireBankKey(CartridgeBank::ModePayload(mode)));
        let neg_row = activations.len();
        let mut n = unit_vec(d, 7 + 2 * idx);
        n[19] = -0.25;
        activations.push(n);
        row_banks.push(WireBankKey(CartridgeBank::ModePayload(mode)));
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![portia_core::TokenId::new((100 + 2 * idx) as u32)],
                competitor_by_row: Default::default(),
                suppress_token_ids: vec![portia_core::TokenId::new((101 + 2 * idx) as u32)],
                suppress_weight: 0.5,
            }),
            obligation_id: format!("payload_{}", mode.as_str().to_lowercase()),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePayload(mode))),
            expected_mode: Some(mode),
            layer: portia_core::LayerIndex::new(22),
            slots: SlotRange::pair(base_inter + 12),
            positive_prompt_indices: vec![pos_row],
            negative_prompt_indices: vec![neg_row],
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: 0.35,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        });
    }
    let spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        fit_evidence: Default::default(),
        slot_obligations: vec![],
        capture_scope: None,
        placement_measurements: None,
        sibling_pairs: None,
        oracle_decisions: Vec::new(),
        activations_safetensors: None,
        activations_safetensors_sha256: None,
        activations: BTreeMap::from([(layer, activations.clone())]),
        residuals: Some(BTreeMap::from([(layer, activations)])),
        obligations: Some(obligations),
        mode_target_vectors: None,
        required_payload_modes: Mode::ALL.to_vec(),
        capture_row_banks: row_banks,
        row_trajectory_ids: Vec::new(),
        lowered_circuit_plan: None,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: None,
        base_intermediate_size: Some(base_inter),
        widened_slots: Some(32),
        compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
            rmsnorm_convention: Default::default(),
            vocab_top_k_eigvecs: Vec::new(),
            protected_sql_embeddings: Vec::new(),
            norm_weight: vec![0.0; d],
            target_post_attention_layernorm_weight: Vec::new(),
            mean_natural_token_norm: 1.0,
            qk_layer_vectors: BTreeMap::new(),
            deltanet_layer_weights: BTreeMap::new(),
            named_token_unembeddings: named,
            downstream_mlp_anti_echo: None,
        }),
        background_activations: None,
        allow_synthetic_fixture_targets: false,
    };
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("explicit_6mode.json");

    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();
    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadOnly,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("--read-only compile on Explicit 6-mode bundle must prune Mode::Write cleanly");
    assert_eq!(prov.obligation_source, ObligationSource::Explicit);
    assert!(prov.read_only && !prov.active_modes.contains(&Mode::Write));
    assert!(prov.bisim.bisimulation_holds());
    assert!(!cartridge.banks.contains_key(&WireBankKey(CartridgeBank::ModePayload(Mode::Write))));
    for m in [Mode::Probe, Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain] {
        assert!(cartridge.banks.contains_key(&WireBankKey(CartridgeBank::ModePayload(m))));
    }
}
