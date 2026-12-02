//! Unit tests for obligation validation, `CompileSessionMutability` mode pruning, prefill row-bank
//! scopes, and QK geometry extraction (`cartridge_compile::tests::prepare_and_geometry`).

use crate::cartridge_compile::*;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, PrefillSegmentKind, WireBankKey};
use std::collections::BTreeMap;

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

#[test]
fn external_capture_rejects_missing_obligations_and_missing_production_geometry() {
    let tmp = tempfile::tempdir().unwrap();
    let in_missing_path = tmp.path().join("external_no_obs.json");
    let in_obs_path = tmp.path().join("external_with_obs.json");

    let no_obs_json = serde_json::json!({
        "status": "activations",
        "activations": {
            "22": [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        }
    });
    std::fs::write(
        &in_missing_path,
        serde_json::to_string(&no_obs_json).unwrap(),
    )
    .unwrap();
    let err_missing = realize_native_leaves(
        &in_missing_path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
    .expect_err("external capture without obligations must fail");
    assert!(err_missing.to_string().contains("obligations"));

    let d = 8usize;
    let rows = vec![
        vec![2.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![2.0, -2.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-2.0, -1.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0],
    ];
    let with_obs_spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: BTreeMap::from([(LayerIndex::new(22), rows.clone())]),
        residuals: Some(BTreeMap::from([(LayerIndex::new(22), rows)])),
        obligations: Some(vec![
            PipeSlotObligationSpec {
                organ: None,
                readout_contrast: None,
                obligation_id: "orient_read".into(),
                mount: MountTarget::parse("OrientTrunk").unwrap(),
                expected_mode: Some(Mode::Read),
                layer: LayerIndex::new(22),
                slots: SlotRange::pair(0),
                positive_prompt_indices: vec![0],
                negative_prompt_indices: vec![1],
                background_prompt_indices: vec![2],
                v_target: Vec::new(),
                theta_rad: 0.6,
                gate_target: 3.4,
                gate_neg_target: -8.0,
            },
            PipeSlotObligationSpec {
                organ: None,
                readout_contrast: None,
                obligation_id: "orient_write".into(),
                mount: MountTarget::parse("OrientTrunk").unwrap(),
                expected_mode: Some(Mode::Write),
                layer: LayerIndex::new(22),
                slots: SlotRange::pair(2),
                positive_prompt_indices: vec![1],
                negative_prompt_indices: vec![0],
                background_prompt_indices: vec![2],
                v_target: Vec::new(),
                theta_rad: 0.6,
                gate_target: 3.4,
                gate_neg_target: -8.0,
            },
        ]),
        base_intermediate_size: Some(32),
        widened_slots: Some(16),
        ..CompileCartridgeInputSpec::default()
    };
    std::fs::write(&in_obs_path, serde_json::to_string(&with_obs_spec).unwrap()).unwrap();
    let err_geom = realize_native_leaves(
        &in_obs_path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
    .expect_err("production compile without model geometry must fail");
    assert!(err_geom.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    // Under AllowSyntheticFixtures + ReadOnly, Mode::Write is pruned and Mode::Read resolves synthetic target:
    let (ro_cart, ro_prov) = realize_native_leaves(
        &in_obs_path,
        CompileSessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
    .expect("synthetic fixture ReadOnly compile must succeed");
    assert!(ro_prov.read_only);
    assert_eq!(ro_prov.active_modes, CompileSessionMutability::READ_ONLY_MODES);
    assert_eq!(
        ro_cart.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&LayerIndex::new(22)].len(),
        1,
        "Mode::Write router obligation must be pruned under ReadOnly"
    );
    let _ = d;
}

#[test]
fn qk_resolve_directions_applies_qwen35_weight_offset_and_geometry_orthogonality() {
    let d = 16;
    let spec = QkLayerVectorsSpec {
        w_q: Some(vec![unit_vec(d, 0), unit_vec(d, 1)]),
        w_k: Some(vec![vec![0.0; d], vec![0.0; d]]),
        ln_gamma: Some({
            let mut g = vec![0.6; d];
            g[0] = 2.0;
            g[1] = 0.0;
            g
        }),
        k_set: Some(vec![1.0, 1.0]),
        k_where: Some(vec![1.0, -1.0]),
        ..QkLayerVectorsSpec::default()
    };
    let (v_set, _) = spec.resolve_directions(d).unwrap();
    assert!((v_set[0] - 3.0 / 10.0_f64.sqrt()).abs() < 1e-10);
    assert!((v_set[1] - 1.0 / 10.0_f64.sqrt()).abs() < 1e-10);

    let (v_set_direct, _) = spec
        .resolve_directions_with_convention(d, portia_core::RmsNormWeightConvention::DirectWeight)
        .unwrap();
    assert!((v_set_direct[0] - 1.0).abs() < 1e-10);
    assert!(v_set_direct[1].abs() < 1e-10);

    let mut named = BTreeMap::new();
    for (idx, m) in Mode::ALL.into_iter().enumerate() {
        named.insert(m.as_str().to_owned(), unit_vec(d, 4 + idx));
    }
    let sql_emb = vec![unit_vec(d, 2), unit_vec(d, 3)];
    let geom = CompilerWeightGeometrySpec {
        rmsnorm_convention: Default::default(),
        vocab_top_k_eigvecs: Vec::new(),
        protected_sql_embeddings: sql_emb.clone(),
        norm_weight: vec![0.0; d],
        target_post_attention_layernorm_weight: Vec::new(),
        mean_natural_token_norm: 1.0,
        qk_layer_vectors: BTreeMap::new(),
        deltanet_layer_weights: BTreeMap::new(),
        named_token_unembeddings: named,
        downstream_mlp_anti_echo: None,
    };
    let targets = geom.derive_mode_readout_targets().unwrap();
    assert_eq!(targets.len(), 6);
    for v in targets.values() {
        for s in &sql_emb {
            let dot: f64 = v.iter().zip(s).map(|(a, b)| a * b).sum();
            assert!(dot.abs() < 1e-12);
        }
    }
}

#[test]
fn prefill_segment_obligations_accept_both_base_and_matching_prefill_segment_row_banks() {
    let tmp = tempfile::tempdir().unwrap();
    let l22 = LayerIndex::new(22);
    let rows = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let mk_spec = |banks: Vec<WireBankKey>| CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: BTreeMap::from([(l22, rows.clone())]),
        residuals: Some(BTreeMap::from([(l22, rows.clone())])),
        obligations: Some(vec![PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "prefill_schema_stamp".to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(
                CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
            )),
            expected_mode: None,
            layer: LayerIndex::new(22),
            slots: SlotRange::pair(0),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, 1.0, 0.0],
            theta_rad: 0.4,
            gate_target: 3.2,
            gate_neg_target: -8.0,
        }]),
        capture_row_banks: banks,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: Some(16),
        widened_slots: Some(8),
        allow_synthetic_fixture_targets: true,
        ..CompileCartridgeInputSpec::default()
    };

    for ok_banks in [
        vec![WireBankKey(CartridgeBank::Base); 2],
        vec![WireBankKey(CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema)); 2],
    ] {
        let p = tmp.path().join("ok_prefill.json");
        std::fs::write(&p, serde_json::to_string(&mk_spec(ok_banks)).unwrap()).unwrap();
        assert!(crate::cartridge_compile::prepare::prepare_compile_inputs(
            CompileCartridgeInputSpec::read(&p).unwrap(),
            &p,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::AllowSyntheticFixtures,
        )
        .is_ok());
    }

    let wrong_seg = vec![
        WireBankKey(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)),
        WireBankKey(CartridgeBank::Base),
    ];
    let p_bad = tmp.path().join("bad_prefill.json");
    std::fs::write(&p_bad, serde_json::to_string(&mk_spec(wrong_seg)).unwrap()).unwrap();
    assert!(crate::cartridge_compile::prepare::prepare_compile_inputs(
        CompileCartridgeInputSpec::read(&p_bad).unwrap(),
        &p_bad,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
    )
    .is_err());
}

#[test]
fn measured_sql_readouts_use_fit_competitors_and_preserve_independent_nonzero_modes() {
    use portia_core::TokenId;
    use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, EvidenceRow};
    let g = CompilerWeightGeometrySpec {
        norm_weight: vec![0., 0.],
        named_token_unembeddings: [
            ("PROBE", vec![1., 0.]), ("READ", vec![0., 0.]), ("ASK", vec![2., 0.]),
            ("20", vec![0., 0.]), ("21", vec![0., 1.]), ("22", vec![1., 0.]),
        ].into_iter().map(|(key,row)| (key.into(),row)).collect(),
        ..Default::default()
    };
    let template: PipeSlotObligationSpec = serde_json::from_value(serde_json::json!({
        "obligation_id":"payload_left", "bank_name":"ModePayload:Probe", "layer":1, "slot_lo":0,"slot_hi":2,
        "positive_prompt_indices":[0,1], "negative_prompt_indices":[], "v_target":[], "theta_rad":0.5,
        "gate_target":1., "gate_neg_target":-1.,
        "readout_contrast":{"promote_token_ids":[20],"suppress_token_ids":[],"competitor_by_row":{"0":21,"1":22},"suppress_weight":0.6}
    })).unwrap();
    let mode_ob = |mode:Mode| PipeSlotObligationSpec {
        obligation_id:mode.as_str().into(), readout_contrast:None,
        mount:MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
        expected_mode:Some(mode), ..template.clone()
    };
    let mut source = CompileCartridgeInputSpec {
        compiler_weight_geometry:Some(g),
        obligations:Some(vec![template.clone(),mode_ob(Mode::Probe),mode_ob(Mode::Read)]),
        ..Default::default()
    };
    let row = |i,fold| EvidenceRow{world_id:format!("world-{i}"),pack:"original".into(),fold,role:EvidenceRole::Positive,row:i};
    source.fit_evidence.stages.insert("payload_left".into(),vec![row(0,EvidenceFold::Fit),row(1,EvidenceFold::Guard)]);
    let original = serde_json::to_vec(&source).unwrap();
    source.hydrate_fit_readouts(std::path::Path::new("in-memory.json"),None).unwrap();
    let measured = &source.fit_evidence.measured_readouts;
    assert_eq!(measured["payload_left"].direction(), Some([0.,-1.].as_slice()));
    assert_eq!(measured["payload_left"].contrast().unwrap().competitor_by_row,BTreeMap::from([(0,TokenId::new(21))]));
    assert!(measured["PROBE"].direction().is_none());
    assert_eq!(measured["READ"].direction(),Some([-1.,0.].as_slice()));
    assert_eq!(serde_json::to_vec(&source).unwrap(),original);
    let mut extra: CompileCartridgeInputSpec = serde_json::from_slice(&original).unwrap();
    let mut straddled = template.clone();
    straddled.obligation_id = "payload_read_close_0_441".into();
    extra.obligations.as_mut().unwrap().push(straddled);
    let recorded = serde_json::to_vec(&extra).unwrap();
    extra.hydrate_fit_readouts_for(std::path::Path::new("in-memory.json"), None, crate::wire::fitting::CompilationMode::ReleaseSealed,
        |name| name != "payload_read_close_0_441").unwrap();
    assert_eq!(extra.fit_evidence.measured_readouts["payload_left"], measured["payload_left"]);
    assert!(!extra.fit_evidence.measured_readouts.contains_key("payload_read_close_0_441"));
    assert_eq!(serde_json::to_vec(&extra).unwrap(), recorded);
    let mut guard_only: CompileCartridgeInputSpec = serde_json::from_slice(&original).unwrap();
    guard_only.fit_evidence.stages.get_mut("payload_left").unwrap()[0].fold=EvidenceFold::Guard;
    assert!(guard_only.hydrate_fit_readouts(std::path::Path::new("in-memory.json"),None).unwrap_err().to_string().contains("no fit-world competitor"));
}

#[test]
fn guard_only_write_competitors_respect_rapid_selection_and_sealed_custody() -> anyhow::Result<()> {
    use crate::cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole, EvidenceRow, FitProgram, FitSelection, MeasuredSqlReadout,
    };
    use crate::ir::{regalloc::allocate_neural_registers, HostSpan, Locus};
    use crate::lowering::{CaptureBankSpan, CaptureHistory};
    use crate::numerics::sod::ChordalAngleRad;
    use crate::wire::fitting::{CompilationMode, FitOmission};
    use std::path::Path;

    let thought = CartridgeBank::ThinkingStance;
    let write = CartridgeBank::ModePayload(Mode::Write);
    let receiver = |name: &str, bank, layer: usize| {
        Locus::new().rotates_to(layer.into(), vec![], ChordalAngleRad::new(0.1))
            .named(name).mounted_on(HostSpan::dynamic_bank(bank))
    };
    let circuit = receiver("thinking", thought, 0)
        .then(receiver("write_opener", write, 1))
        .then(receiver("thinking_resume", thought, 2));
    let allocation = allocate_neural_registers(&circuit, 8)?;
    let write_group = allocation.allocated_wires.iter()
        .find(|wire| wire.label == "write_opener").unwrap().coalesce_group_id;
    let program = FitProgram { require_all_leaves: true, ..Default::default() };
    let mut source = CompileCartridgeInputSpec {
        compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
            norm_weight: vec![1., 1.],
            named_token_unembeddings: [
                ("20".into(), vec![1., 0.]), ("21".into(), vec![0., 1.]),
            ].into(), ..Default::default()
        }),
        obligations: Some(vec![serde_json::from_value(serde_json::json!({
            "obligation_id":"write_opener", "bank_name":"ModePayload:Write", "layer":1,
            "slot_lo":0, "slot_hi":2, "positive_prompt_indices":[0,1], "negative_prompt_indices":[],
            "v_target":[], "theta_rad":0.1, "gate_target":1., "gate_neg_target":-1.,
            "readout_contrast":{"promote_token_ids":[20], "suppress_token_ids":[],
                "competitor_by_row":{"1":21}, "suppress_weight":1.0}
        }))?]), ..Default::default()
    };
    for (name, bank) in [("thinking", thought), ("write_opener", write), ("thinking_resume", thought)] {
        for (fold, role, row) in [
            (EvidenceFold::Fit, EvidenceRole::Positive, 0),
            (EvidenceFold::Guard, EvidenceRole::Positive, 1),
            (EvidenceFold::Fit, EvidenceRole::Negative, 0),
            (EvidenceFold::Guard, EvidenceRole::Negative, 1),
        ] {
            let label = EvidenceRow {
                world_id: format!("world-{row}"), pack: "original".into(), fold, role, row,
            };
            let histories = &mut source.fit_evidence.physical_histories;
            histories.rows.entry(name.into()).or_default().push(Some(histories.tapes.len()));
            histories.tapes.push(CaptureHistory {
                world_id: label.world_id.clone(), pack: label.pack.clone(), fold, role,
                spans: vec![CaptureBankSpan { requested_bank: bank, bank: CartridgeBank::Base, token_ids: vec![20] }],
                intervention: None,
            });
            source.fit_evidence.stages.entry(name.into()).or_default().push(label);
        }
    }
    let path = Path::new("in-memory.json");
    let stored = serde_json::to_vec(&source)?;
    let observed = &source.fit_evidence.stages["write_opener"];
    assert!(observed.iter().any(|r| r.fold == EvidenceFold::Fit));
    let strict = source.clone().hydrate_fit_readouts(path, None).unwrap_err();
    assert!(strict.to_string().contains("write_opener: no fit-world competitor"));
    let rapid = CompilationMode::WindTunnelRapid;
    source.hydrate_fit_readouts_for(path, None, rapid, |_| true)?;
    assert_eq!(source.fit_evidence.measured_readouts["write_opener"], MeasuredSqlReadout::NoFitCompetitor);
    assert_eq!(serde_json::to_vec(&source)?, stored);

    let selection = |enable: &[&str], disable: &[&str]| FitSelection {
        enable: enable.iter().map(|&s| s.to_owned()).collect(),
        disable: disable.iter().map(|&s| s.to_owned()).collect(),
    };
    for (selected, reason) in [
        (selection(&["ThinkingStance"], &[]), FitOmission::OperatorDisabled),
        (selection(&[], &[write.wire_key()]), FitOmission::OperatorDisabled),
        (selection(&[], &[]), FitOmission::NoFitCompetitor),
        (selection(&["ThinkingStance", "write_opener"], &[]), FitOmission::NoFitCompetitor),
    ] {
        let missing = source.fit_evidence.uninhabited_groups(&program, &circuit, &allocation, rapid, &selected)?;
        assert_eq!(missing, [(write_group, reason)].into());
        let retained = (0..allocation.coalesced_groups.len()).filter(|id| !missing.contains_key(id)).collect();
        let schedule = circuit.capture_plan_for_groups(Some(&retained))?;
        assert_eq!(schedule.stages.iter().map(|s| s.stage_index).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(selected.publication_receipt(&allocation, &program, &missing)?.is_some(), !selected.is_empty());
    }
    let only_write = selection(&["write_opener"], &[]);
    let empty = source.fit_evidence.uninhabited_groups(&program, &circuit, &allocation, rapid, &only_write).unwrap_err();
    assert!(empty.to_string().contains("no valid retained physical receivers") && empty.to_string().contains("NoFitCompetitor"));

    // Even a filter that removes all SQL receivers must authenticate the shared sidecar.
    let tmp = tempfile::tempdir()?;
    let mut tampered: CompileCartridgeInputSpec = serde_json::from_slice(&stored)?;
    let sidecar = tmp.path().join("capture.safetensors");
    let data = [vec![1., 0.]];
    crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
        &sidecar, &[("pre_mlp.1".to_owned(), data.as_slice())].into(),
    )?;
    tampered.activations_safetensors = Some(sidecar);
    tampered.activations_safetensors_sha256 = Some("0".repeat(64));
    let error = tampered.hydrate_fit_readouts_for(path, None, rapid, |_| false).unwrap_err();
    assert!(matches!(error.downcast_ref::<crate::V2CompilerError>(),
        Some(crate::V2CompilerError::SidecarBindingMismatch { .. })));

    for forged in [false, true] {
        let mut bad: CompileCartridgeInputSpec = serde_json::from_slice(&stored)?;
        let rows = bad.fit_evidence.stages.get_mut("write_opener").unwrap();
        if forged {
            rows[0].row = 1;
        } else {
            rows.retain(|r| r.row != 1);
        }
        let err = bad.hydrate_fit_readouts_for(path, None, rapid, |_| true).unwrap_err();
        assert!(err.to_string().contains(if forged { "crosses fit/guard folds" } else { "unregistered competitor row" }));
    }
    Ok(())
}
