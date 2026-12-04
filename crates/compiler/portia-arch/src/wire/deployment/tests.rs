use crate::ir_id::ClipboardSlotId;
use crate::wire as wire_api;
#[path = "../../../tests/support/recurrent_origin.rs"]
mod recurrent_origin;
use super::*;
use crate::wire::fitting::{CompilationMode, CompilationReceipt, FitDisposition, WorldFolds};
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

#[test]
fn qwen_routing_reaches_thinking_and_all_mode_banks_regardless_of_tuning() {
    for family in [
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-4B-Base",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-4B-Base",
    ] {
        let family = portia_core::ModelFamily::parse_flexible(family).unwrap();
        let protocol = BankProtocol::for_family(&family).unwrap();
        assert_eq!(protocol, BankProtocol::QwenPostThinkDirect);
        let expected: BTreeSet<_> = [
            CartridgeBank::Base,
            CartridgeBank::ThinkingStance,
            CartridgeBank::OrientTrunk,
            CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
            CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
        ]
        .into_iter()
        .chain(Mode::ALL.map(CartridgeBank::ModePlan))
        .chain(Mode::ALL.map(CartridgeBank::ModePayload))
        .collect();
        assert_eq!(protocol.reachable_banks(), expected);
    }
}

fn native_checkpoint(dir: &Path) {
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen3","intermediate_size":32}"#,
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    )
    .unwrap();
    let view = TensorView::new(Dtype::BF16, vec![1, 1], &[0, 0]).unwrap();
    serialize_to_file(
        [("model.layers.0.mlp.gate_proj.weight", view)],
        None,
        &dir.join("model.safetensors"),
    )
    .unwrap();
}

fn candidate(dir: &Path, steer: bool) -> WireCartridgeManifestJson {
    let protocol = BankProtocol::QwenPostThinkDirect;
    let steered = if steer {
        BTreeSet::from([CartridgeBank::ThinkingStance])
    } else {
        BTreeSet::new()
    };
    let routes = BankRoutingPlan {
        protocol,
        declared_base_passthrough_banks: protocol
            .reachable_banks()
            .difference(&steered)
            .copied()
            .collect(),
        steered_banks: steered,
    };
    let mut cart = WireCartridgeManifestJson {
        base_intermediate_size: 32,
        widened_slots: usize::from(steer),
        model_id: Some("Qwen/Qwen3.5-0.8B".to_owned()),
        ..Default::default()
    };
    let sha = "a".repeat(64);
    let (mode, packs, stage) = if steer {
        cart.banks.insert(
            CartridgeBank::ThinkingStance.into(),
            BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: 32,
                    slot_hi: 33,
                    w_gate: vec![vec![1.]],
                    w_up: vec![vec![0.75]],
                    w_down: vec![vec![0.5]],
                    ..Default::default()
                }],
            )]),
        );
        let worlds = WorldFolds {
            fit: BTreeSet::from(["math:7".to_owned()]),
            guard: BTreeSet::new(),
        };
        (
            CompilationMode::WindTunnelRapid,
            BTreeMap::from([("math".to_owned(), worlds.clone())]),
            FitDisposition::Fitted { worlds },
        )
    } else {
        (
            CompilationMode::ReleaseSealed,
            BTreeMap::new(),
            FitDisposition::GrammarOnly {
                grammar_sha256: routes.grammar_sha256(&cart.mode_grammars).unwrap(),
            },
        )
    };
    cart.compilation = Some(CompilationReceipt {
        native_origin: None,
        mode,
        plan_sha256: sha.clone(),
        rapid_selection: None,
        fit_knobs_sha256: None,
        capture_sha256: sha.clone(),
        numerical: steer.then_some(crate::wire::fitting::NumericalFitTransaction {
            request_sha256: sha.clone(),
            response_sha256: sha.clone(),
            coefficients_sha256: sha,
        }),
        interference: None,
        executable_sha256: cart.physical_executable_sha256().unwrap(),
        measurements: Default::default(),
        required_packs: BTreeSet::new(),
        packs,
        stages: BTreeMap::from([("phase".to_owned(), stage)]),
    });
    cart.bind_dynamic_bank_release(&routes, InstalledSubstrate::read(dir).unwrap(), None, None)
        .unwrap();
    cart.verify_compiled_circuit_integrity().unwrap();
    cart
}

#[test]
fn archive_routes_are_exhaustive_content_bound_and_round_trip() {
    let dir = tempdir().unwrap();
    native_checkpoint(dir.path());
    let cart = candidate(dir.path(), true);
    let release = cart.bank_release.as_ref().unwrap();
    assert_eq!(
        release.resolve(CartridgeBank::ThinkingStance).unwrap(),
        CartridgeBank::ThinkingStance
    );
    assert_eq!(
        release
            .resolve(CartridgeBank::ModePayload(Mode::Read))
            .unwrap(),
        CartridgeBank::Base
    );
    assert_eq!(
        release.resolve(CartridgeBank::ModePlan(Mode::Read)).unwrap(),
        CartridgeBank::Base
    );
    assert!(release
        .resolve(CartridgeBank::ExoRole(portia_core::ExoRoleStance::Coordinator))
        .is_err());
    let json = cart.to_json_compact().unwrap();
    assert_eq!(
        WireCartridgeManifestJson::from_json_str(&json).unwrap(),
        cart
    );
    let parsed = crate::wire::WireSiteCartridgeManifestJson::from_json_str(&json).unwrap();
    assert_eq!(parsed.bank_release, cart.bank_release);
    assert_eq!(
        parsed.physical_executable_sha256().unwrap(),
        cart.physical_executable_sha256().unwrap()
    );
    for change in [
        "missing",
        "overlap",
        "duplicate",
        "width",
        "weights",
        "replay",
        "payload",
        "receipt",
    ] {
        let mut b = serde_json::to_value(&cart).unwrap();
        match change {
            "missing" => {
                b["bank_release"]["declared_base_passthrough_banks"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            "overlap" => b["bank_release"]["declared_base_passthrough_banks"]
                .as_array_mut()
                .unwrap()
                .push("ThinkingStance".into()),
            "duplicate" => b["bank_release"]["steered_banks"]
                .as_array_mut()
                .unwrap()
                .push("ThinkingStance".into()),
            "width" => b["base_intermediate_size"] = 33.into(),
            "weights" => b["banks"]["ThinkingStance"]["0"][0]["w_down"][0][0] = 0.0.into(),
            "replay" => b["bank_release"]["replay_sha256"] = "f".repeat(64).into(),
            "payload" => {
                b["banks"].as_object_mut().unwrap().clear();
            }
            "receipt" => {
                b.as_object_mut().unwrap().remove("compilation");
            }
            _ => unreachable!(),
        }
        assert!(
            WireCartridgeManifestJson::from_json_str(&b.to_string()).is_err(),
            "{change}"
        );
    }
    let mut identity = candidate(dir.path(), false);
    let mut other_grammar = identity.clone();
    if let Some(FitDisposition::GrammarOnly { grammar_sha256 }) = other_grammar
        .compilation
        .as_mut()
        .unwrap()
        .stages
        .values_mut()
        .next()
    {
        *grammar_sha256 = "b".repeat(64);
    }
    assert!(other_grammar.verify_schema_integrity().is_err());
    identity.compilation.as_mut().unwrap().mode = CompilationMode::WindTunnelRapid;
    assert!(identity.verify_schema_integrity().is_err());
}

#[test]
fn staged_substrate_matches_full_read_and_detects_changed_or_missing_content() {
    use safetensors_surgeon::{apply_checkpoint_patch, CheckpointPatchPlan, OutputStrategy};
    let root = tempdir().unwrap();
    let source = root.path().join("source");
    fs::create_dir(&source).unwrap();
    native_checkpoint(&source);
    let staged = root.path().join("stage");
    let mut plan = CheckpointPatchPlan::default();
    plan.output_strategy = OutputStrategy::ShareUnmodifiedShards;
    let mut patch = apply_checkpoint_patch(&source, &staged, &plan).unwrap();
    let substrate = InstalledSubstrate::from_staged(&staged, &patch).unwrap();
    assert_eq!(substrate, InstalledSubstrate::read(&source).unwrap());
    assert!(patch.shards[0].disposition.is_hardlinked());
    let original = fs::read(source.join("model.safetensors")).unwrap();
    fs::rename(staged.join("model.safetensors"), staged.join("original")).unwrap();
    let mut changed = original.clone();
    *changed.last_mut().unwrap() ^= 1;
    fs::write(staged.join("model.safetensors"), changed).unwrap();
    assert!(substrate.verify_at(&staged).is_err());
    assert_eq!(
        fs::read(source.join("model.safetensors")).unwrap(),
        original
    );
    patch.shards.clear();
    assert!(InstalledSubstrate::from_staged(&staged, &patch).is_err());
    fs::write(source.join("config.json"), r#"{"intermediate_size":31}"#).unwrap();
    assert!(substrate.verify_at(&source).is_err());
    fs::remove_file(source.join("tokenizer.json")).unwrap();
    assert!(InstalledSubstrate::read(&source).is_err());
}

#[test]
fn marked_substrate_requires_exhaustive_shutters_bound_to_actual_phase_rows() {
    use super::recurrent::*;
    use portia_core::CartridgeBank::ThinkingStance;
    let dir = tempdir().unwrap();
    native_checkpoint(dir.path());
    let mut cart = candidate(dir.path(), true);
    let old = cart.bank_release.take().unwrap();
    let slot = crate::ir_id::ClipboardSlotId::new_local();
    let host = RecurrentHost {
        native_source: recurrent_origin::registration(
            cart.compilation.as_ref().unwrap(),
            &old.installed_substrate.sha256,
            &"c".repeat(64),
            slot,
        ),
        protected_siblings: Vec::new(),
        pin_executable_sha256: "c".repeat(64),
        slots: vec![RecurrentHostSlot {
            slot,
            layer: LayerIndex::new(1),
            key_head: 1,
            value_head: 1,
            address: 0,
            phase_roles: BTreeMap::from([(ThinkingStance, ShutterRole::WriteRead)]),
        }],
    };
    let config = dir.path().join("config.json");
    let mut checked: serde_json::Value =
        serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    checked["portia_recurrent_host"] = serde_json::to_value(&host).unwrap();
    fs::write(config, serde_json::to_vec(&checked).unwrap()).unwrap();
    let installed = InstalledSubstrate::read(dir.path()).unwrap();
    assert_eq!(installed.recurrent_host.as_ref(), Some(&host));
    assert_ne!(installed.sha256, old.installed_substrate.sha256);
    assert!(cart
        .bind_dynamic_bank_release(&old.routing, installed.clone(), None, None)
        .is_err());
    let original = recurrent_origin::origin(
        cart.compilation.as_ref().unwrap(),
        &installed,
        &old.installed_substrate.sha256,
    );
    cart.compilation.as_mut().unwrap().native_origin = Some(Box::new(original));
    let layer = LayerIndex::new(0);
    let entry = &cart.banks[&ThinkingStance.into()][&layer][0];
    let driver = ShutterDriver {
        role: ShutterRole::WriteRead,
        layer,
        slot_lo: entry.slot_lo,
        slot_hi: entry.slot_hi,
        coefficients_sha256: shutter_driver_sha256(ThinkingStance, layer, entry).unwrap(),
    };
    let zero = ShutterMetric::try_from(0.).unwrap();
    let gain = ShutterMetric::try_from(1.).unwrap();
    let proof = VerifiedShutterReplay {
        turn_anchors: Default::default(),
        installed_substrate_sha256: installed.sha256.clone(),
        pin_executable_sha256: host.pin_executable_sha256.clone(),
        bank_payloads_sha256: cart.physical_executable_sha256().unwrap(),
        request_sha256: "d".repeat(64),
        raw_rows_sha256: "e".repeat(64),
        runner_sha256: "f".repeat(64),
        probes: old
            .routing
            .protocol
            .reachable_banks()
            .into_iter()
            .map(|bank| ShutterPhaseProof {
                slot,
                bank,
                driver: (bank == ThinkingStance).then(|| driver.clone()),
                write_gain: if bank == ThinkingStance { gain } else { zero },
                read_gain: if bank == ThinkingStance { gain } else { zero },
                off_write_max_abs: zero,
                off_read_max_abs: zero,
                sibling_max_abs: zero,
                disarmed_logits_max_abs: zero,
            })
            .collect(),
    };
    for mutation in ["missing_phase", "wrong_source", "wrong_rows", "leaky_off"] {
        let mut changed = proof.clone();
        match mutation {
            "missing_phase" => {
                changed.probes.pop();
            }
            "wrong_source" => {
                changed.installed_substrate_sha256 = "a".repeat(64);
            }
            "wrong_rows" => {
                changed
                    .probes
                    .iter_mut()
                    .find_map(|p| p.driver.as_mut())
                    .unwrap()
                    .coefficients_sha256 = "f".repeat(64);
            }
            _ => {
                changed
                    .probes
                    .iter_mut()
                    .find(|p| p.bank == CartridgeBank::Base)
                    .unwrap()
                    .off_write_max_abs = gain;
            }
        }
        assert!(
            cart.bind_dynamic_bank_release(
                &old.routing,
                installed.clone(),
                Some(changed),
                None,
            )
            .is_err(),
            "{mutation}"
        );
        assert!(cart.bank_release.is_none());
    }
    // Separate native registers may share the same measured reference. A coincident
    // interval on an ordinary learned shutter, or distinct physical bytes, is insufficient.
    let mut pair = proof.clone();
    let peer = crate::ir_id::ClipboardSlotId::new_local();
    let shared: Vec<_> = pair.probes.iter().cloned().map(|mut p| { p.slot = peer; p }).collect();
    pair.probes.extend(shared);
    let mut physical = cart.clone();
    assert!(super::verify_shutter_drivers(&physical,&pair).is_err());
    let row = &mut physical.banks.get_mut(&ThinkingStance.into()).unwrap().get_mut(&layer).unwrap()[0];
    *row = crate::wire::WireSlotEntryJson {
        slot_lo: 32, slot_hi: 34,
        w_gate: vec![vec![1., 0.], vec![-1., 0.]], w_up: vec![vec![1., 0.], vec![-1., 0.]],
        w_down: vec![vec![0.; 2], vec![0.25; 2]], ..Default::default()
    };
    for d in pair.probes.iter_mut().filter_map(|p| p.driver.as_mut()) {
        d.slot_lo = row.slot_lo;
        d.slot_hi = row.slot_hi;
        d.coefficients_sha256 = shutter_driver_sha256(ThinkingStance,layer,row).unwrap();
    }
    super::verify_shutter_drivers(&physical,&pair).unwrap();
    let alias = pair.probes.iter_mut().rev().find_map(|p| p.driver.as_mut()).unwrap();
    alias.coefficients_sha256 = "0".repeat(64);
    assert!(super::verify_shutter_drivers(&physical,&pair).is_err());
    cart.bind_dynamic_bank_release(&old.routing, installed, Some(proof), None)
        .unwrap();
    let ready = cart.bank_release.as_ref().unwrap();
    assert!(ready.recurrent_shutter_sha256().unwrap().is_some());
    assert_ne!(ready.replay_sha256, old.replay_sha256);
    assert_eq!(
        WireCartridgeManifestJson::from_json_str(&cart.to_json_compact().unwrap()).unwrap(),
        cart
    );
    let mut changed_source = cart.clone();
    changed_source
        .compilation
        .as_mut()
        .unwrap()
        .native_origin
        .as_mut()
        .unwrap()
        .source_manifest_sha256 = "e".repeat(64);
    assert!(changed_source.verify_dynamic_bank_release().is_err());
    let previous = changed_source.bank_release.take().unwrap();
    assert!(changed_source
        .bind_dynamic_bank_release(
            &previous.routing,
            previous.installed_substrate.clone(),
            previous.recurrent_shutters.clone(),
            None,
        )
        .is_err());
    let mut changed_folds = cart.clone();
    let original = changed_folds
        .compilation
        .as_mut()
        .unwrap()
        .native_origin
        .as_mut()
        .unwrap();
    let new_fit_world = "math:19".to_owned();
    original
        .compilation
        .packs
        .get_mut("math")
        .unwrap()
        .fit
        .insert(new_fit_world.clone());
    let FitDisposition::Fitted { worlds } =
        original.compilation.stages.get_mut("native_latch").unwrap()
    else {
        panic!("expected a fitted native register");
    };
    worlds.fit.insert(new_fit_world);
    original.compilation.validate().unwrap();
    changed_folds.bank_release = None;
    assert!(changed_folds
        .bind_dynamic_bank_release(
            &previous.routing,
            previous.installed_substrate.clone(),
            previous.recurrent_shutters.clone(),
            None,
        )
        .is_err());
    let mut unratified = cart.clone();
    unratified.bank_release = None;
    assert!(unratified.verify_dynamic_bank_release().is_err());
    let mut dropped_origin = cart.clone();
    dropped_origin.compilation.as_mut().unwrap().native_origin = None;
    dropped_origin
        .bank_release
        .as_mut()
        .unwrap()
        .native_origin_sha256 = None;
    assert!(dropped_origin.verify_dynamic_bank_release().is_err());
    cart.bank_release.as_mut().unwrap().recurrent_shutters = None;
    assert!(cart.verify_dynamic_bank_release().is_err());
}

#[test]
fn rapid_diagnostic_projects_only_registered_whole_bank_omissions() {
    use crate::wire::fitting::FitOmission;
    use crate::wire::stage_replay::{StageInterferenceReceipt, StageInterferenceReport};

    let tmp = tempdir().unwrap();
    native_checkpoint(tmp.path());
    let mut cart = candidate(tmp.path(), true);
    let original = cart.bank_release.take().unwrap();
    let missing = CartridgeBank::ModePayload(Mode::Ask);
    let mut declared = original.routing.clone();
    assert!(declared.declared_base_passthrough_banks.remove(&missing));
    declared.steered_banks.insert(missing);

    let receipt = cart.compilation.as_mut().unwrap();
    let stage = "sql.ask".to_owned();
    let reason = FitOmission::NoFitNegative;
    receipt.stages.insert(stage.clone(), FitDisposition::Omitted { reason });
    let allocation = "3".repeat(64);
    let history = "4".repeat(64);
    receipt.interference = Some(StageInterferenceReport {
        allocated_groups: 2, omitted_groups: BTreeSet::from([1]), executable_sha256: receipt.executable_sha256.clone(),
        allocation_sha256: allocation.clone(), stages: vec![StageInterferenceReceipt {
            payload_guard_margins: Vec::new(),
            stage_index: 0, receiver_groups: BTreeSet::from([0]), predecessor_groups: BTreeSet::new(),
            deployed_groups: BTreeSet::from([0]), allocation_sha256: allocation.clone(),
            predecessor_executable_sha256: None, deployed_executable_sha256: Some(receipt.executable_sha256.clone()),
            predecessor_history_sha256: history.clone(), deployed_history_sha256: history.clone(),
            predecessor_inputs_sha256: history.clone(), deployed_inputs_sha256: history,
            min_signed_bf16_input_delta: 0., max_signed_bf16_input_delta: 0., max_bf16_input_delta: 0., receiver_bound: 0.,
        }],
    });
    let projection = RapidBankProjection {
        plan_sha256: receipt.plan_sha256.clone(), allocation_sha256: allocation, declared: declared.clone(),
        allocation: Vec::new(),
        omitted_banks: BTreeMap::from([(missing, BTreeMap::from([(1, BTreeMap::from([(stage.clone(), reason)]))]))]),
    };
    let effective = projection.effective_routing().unwrap();
    assert_eq!(effective, original.routing);
    assert!(cart.bind_dynamic_bank_release(&declared, original.installed_substrate.clone(), None, None).is_err());
    assert!(cart.bind_dynamic_bank_release(&effective, original.installed_substrate.clone(), None, None).is_err());
    for change in ["retained", "reason", "allocation", "plan", "sealed", "effective"] {
        let mut bad = cart.clone();
        let mut claimed = projection.clone();
        let mut routed = effective.clone();
        match change {
            "retained" => {
                let stages = claimed.omitted_banks.get_mut(&missing).unwrap().remove(&1).unwrap();
                claimed.omitted_banks.get_mut(&missing).unwrap().insert(0, stages);
            }
            "reason" => {
                claimed.omitted_banks.get_mut(&missing).unwrap().get_mut(&1).unwrap()
                    .insert(stage.clone(), FitOmission::MissingMeasurements);
            }
            "allocation" => claimed.allocation_sha256 = "8".repeat(64),
            "plan" => claimed.plan_sha256 = "9".repeat(64),
            "sealed" => bad.compilation.as_mut().unwrap().mode = CompilationMode::ReleaseSealed,
            "effective" => routed = declared.clone(),
            _ => unreachable!(),
        }
        assert!(bad.bind_dynamic_bank_release(&routed, original.installed_substrate.clone(), None, Some(claimed)).is_err(), "{change}");
        assert!(bad.bank_release.is_none());
    }
    cart.bind_dynamic_bank_release(&effective, original.installed_substrate, None, Some(projection.clone())).unwrap();
    let release = cart.bank_release.as_ref().unwrap();
    assert_ne!(release.replay_sha256, original.replay_sha256);
    assert_eq!(release.resolve(missing).unwrap(), CartridgeBank::Base);
    let decoded = WireCartridgeManifestJson::from_json_str(&cart.to_json_compact().unwrap()).unwrap();
    assert_eq!(decoded.bank_release.unwrap().rapid_projection.as_ref(), Some(&projection));

    let user = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
    let mut shared = projection;
    shared.declared.declared_base_passthrough_banks.remove(&user);
    shared.declared.steered_banks.insert(user);
    shared.omitted_banks.insert(user, shared.omitted_banks[&missing].clone());
    assert!(shared.effective_routing().is_err());
    let driver = serde_json::json!({"kind":"layer0_lexical","tokens":{"x":1}});
    let phases = BTreeMap::from([(missing,recurrent::ShutterRole::WriteRead), (user,recurrent::ShutterRole::ClearOnly)]);
    let clipboard = serde_json::json!({"layer":2,"rail_init":"token0_swi_glu","span_close":driver,"slots":[{
        "id":ClipboardSlotId::new_local(), "phase_roles":phases, "latch":driver, "discharge":driver, "read":driver,
        "readout":{"kind":"physical_vector","direction":[1.]}
    }]});
    let record = |id, mount, resource: String| PhysicalGroupRecord {
        id, members: vec![id], predecessors: Default::default(), mount, layer:2,
        slots:(0,0), inhibitors:Vec::new(), resources:vec![resource],
    };
    shared.allocation = vec![
        record(0, portia_core::MountPolicy::DynamicBank(CartridgeBank::ThinkingStance), "null".into()),
        record(1, portia_core::MountPolicy::PermanentStatic, clipboard.to_string()),
    ];
    shared.allocation_sha256 = PhysicalGroupRecord::allocation_sha256(&shared.allocation).unwrap();
    assert_eq!(shared.effective_routing().unwrap(), effective);
    let mut unrelated = shared.clone();
    let stages = unrelated.omitted_banks[&user][&1].clone();
    unrelated.omitted_banks.get_mut(&user).unwrap().insert(0, stages);
    assert!(unrelated.effective_routing().is_err());
    shared.allocation[1].resources[0] = "null".into();
    assert!(shared.effective_routing().is_err());
}

#[test]
fn conditional_headwind_release_binds_each_physical_pair_and_its_deployed_inputs() {
    use crate::wire::{
        HeadwindAudit, HeadwindReplay, HeadwindTarget, ModeDecodeAudit, ResidualSource,
        WireBisimulationReceipt,
        stage_replay::{StageInterferenceReceipt, StageInterferenceReport},
    };
    use portia_core::{MountPolicy, PhysicalSlotIndex, WireBankKey};
    let dir = tempdir().unwrap();
    native_checkpoint(dir.path());
    let mut cart = candidate(dir.path(), true);
    let routing = cart.bank_release.take().unwrap().routing;
    let bank = CartridgeBank::ThinkingStance;
    let layer = LayerIndex::new(0);
    let pair = |lo| WireSlotEntryJson {
        slot_lo: lo,
        slot_hi: lo + 2,
        w_gate: vec![vec![1.]; 2],
        w_up: vec![vec![0.75]; 2],
        w_down: vec![vec![0.5; 2]],
        ..Default::default()
    };
    cart.widened_slots = 4;
    cart.banks
        .get_mut(&WireBankKey(bank))
        .unwrap()
        .insert(layer, vec![pair(32), pair(34)]);
    let exe = cart.physical_executable_sha256().unwrap();
    let hash = "1".repeat(64);
    let controls = |id, lo| HeadwindAudit {
        target: HeadwindTarget::Conditional {
            mount: MountPolicy::DynamicBank(bank),
            slot_lo: PhysicalSlotIndex::new(lo),
        },
        replay: Some(HeadwindReplay {
            group_id: id,
            native_executable_sha256: exe.clone(),
            native_evidence_sha256: hash.clone(),
            deployed_inputs_sha256: hash.clone(),
        }),
        layer: 0,
        channels: vec![0, 1],
        executable_sha256: exe.clone(),
        evidence_sha256: hash.clone(),
        guard_twin_count: 3,
        guard_background_count: 3,
        min_guard_differential_push: 0.25,
        twin_count: 3,
        background_count: 3,
        differential_push: 0.3,
        max_background_l2: 0.,
        epsilon_bg: 0.01,
    };
    cart.bisimulation_receipt = Some(WireBisimulationReceipt {
        total_leaves_verified: 2,
        positive_rows_checked: 3,
        negative_rows_checked: 3,
        min_positive_gate_pre_silu: 2.,
        max_negative_gate_pre_silu: -8.,
        max_negative_swiglu_leak_l2: 0.,
        leak_ceiling: 0.05,
        min_positive_chordal_cosine: 1.,
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: ResidualSource::ObservedResiduals,
        post_bf16_forbidden_leak_rad: None,
        post_bf16_forbidden_leak_tan: None,
        epistemic_bridges: vec![],
        deltanet_controls: vec![],
        reflex_clamps: vec![],
        margin_assists: vec![],
        headwind_audits: vec![controls(0, 32), controls(1, 34)],
    });
    let signed = cart.compilation.as_mut().unwrap();
    signed.executable_sha256 = exe.clone();
    signed.measurements.insert(
        "phase".into(),
        BTreeMap::from([
            (
                "guard_owned_lower_signed_write".into(),
                0.026177325581395346,
            ),
            ("guard_lower_signed_write".into(), 0.3125787590123457),
        ]),
    );
    signed.interference = Some(StageInterferenceReport {
        executable_sha256: exe,
        allocation_sha256: hash.clone(),
        allocated_groups: 2,
        omitted_groups: BTreeSet::new(),
        stages: vec![StageInterferenceReceipt {
            payload_guard_margins: Vec::new(),
            stage_index: 0,
            receiver_groups: BTreeSet::from([0, 1]),
            predecessor_groups: BTreeSet::new(),
            deployed_groups: BTreeSet::new(),
            allocation_sha256: hash.clone(),
            predecessor_executable_sha256: None,
            deployed_executable_sha256: None,
            predecessor_history_sha256: hash.clone(),
            deployed_history_sha256: hash.clone(),
            predecessor_inputs_sha256: hash.clone(),
            deployed_inputs_sha256: hash,
            min_signed_bf16_input_delta: 0.,
            max_signed_bf16_input_delta: 0.,
            max_bf16_input_delta: 0.,
            receiver_bound: 0.,
        }],
    });
    cart.bind_dynamic_bank_release(
        &routing,
        InstalledSubstrate::read(dir.path()).unwrap(),
        None,
        None,
    )
    .unwrap();
    cart.verify_compiled_circuit_integrity().unwrap();

    let raw = cart.to_json_compact().unwrap();
    let read = WireCartridgeManifestJson::from_json_str(&raw).unwrap();
    assert_eq!(read.compilation, cart.compilation);
    let edited_sha = serde_json::Value::from("9".repeat(64));
    for (pointer, replacement) in [
        (
            "/compilation/measurements/phase/guard_owned_lower_signed_write",
            serde_json::Value::from(0.375),
        ),
        (
            "/compilation/measurements/phase/guard_lower_signed_write",
            0.3125.into(),
        ),
        ("/compilation/numerical/request_sha256", edited_sha.clone()),
        ("/compilation/numerical/response_sha256", edited_sha.clone()),
        ("/compilation/numerical/coefficients_sha256", edited_sha),
        (
            "/compilation/interference/stages/0/receiver_bound",
            0.01.into(),
        ),
    ] {
        let mut edited: serde_json::Value = serde_json::from_str(&raw).unwrap();
        *edited.pointer_mut(pointer).unwrap() = replacement;
        let shaped: WireCartridgeManifestJson = serde_json::from_value(edited.clone()).unwrap();
        shaped.compilation.as_ref().unwrap().validate().unwrap();
        assert_ne!(
            shaped.headwind_audits_sha256().unwrap(),
            cart.headwind_audits_sha256().unwrap()
        );
        assert!(
            WireCartridgeManifestJson::from_json_str(&edited.to_string()).is_err(),
            "{pointer}"
        );
    }

    let mut report = cart
        .compilation
        .as_ref()
        .unwrap()
        .interference
        .clone()
        .unwrap();
    let stage = &mut report.stages[0];
    stage.predecessor_inputs_sha256 = "9".repeat(64);
    assert!(
        report
            .verify(&report.executable_sha256, &report.allocation_sha256)
            .is_err()
    );
    // A distinct deployed mount can physically produce a different receiver matrix.
    let stage = &mut report.stages[0];
    stage.deployed_groups.insert(0);
    stage.deployed_executable_sha256 = Some(report.executable_sha256.clone());
    report
        .verify(&report.executable_sha256, &report.allocation_sha256)
        .unwrap();

    let mut malformed = cart.bank_release.clone().unwrap();
    malformed.headwind_audits_sha256 = Some("invalid".into());
    assert!(malformed.replay_digest().is_err());
    assert!(malformed.verify_commitment().is_err());

    let mut tampered = cart.clone();
    let records = &mut tampered
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits;
    let (a, b) = records.split_at_mut(1);
    std::mem::swap(&mut a[0].target, &mut b[0].target);
    assert!(tampered.verify_headwind_targets().is_ok()); // Both addresses remain occupied.
    assert!(tampered.verify_dynamic_bank_release().is_err());
    tampered = cart.clone();
    tampered
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits
        .pop();
    assert!(tampered.verify_dynamic_bank_release().is_err());

    let record = &cart.bisimulation_receipt.as_ref().unwrap().headwind_audits[0];
    for target in [
        record.target,
        HeadwindTarget::Conditional {
            mount: MountPolicy::PermanentStatic,
            slot_lo: PhysicalSlotIndex::new(34),
        },
        HeadwindTarget::Conditional {
            mount: MountPolicy::DynamicBank(bank),
            slot_lo: PhysicalSlotIndex::new(33),
        },
        HeadwindTarget::NativeProjection,
    ] {
        let mut alternate = cart.clone();
        alternate
            .bisimulation_receipt
            .as_mut()
            .unwrap()
            .headwind_audits[1]
            .target = target;
        assert!(alternate.verify_headwind_targets().is_err());
    }
    let mut overlapping = cart.clone();
    overlapping
        .banks
        .get_mut(&WireBankKey(bank))
        .unwrap()
        .get_mut(&layer)
        .unwrap()[1] = pair(33);
    overlapping
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits[1]
        .target = HeadwindTarget::Conditional {
        mount: MountPolicy::DynamicBank(bank),
        slot_lo: PhysicalSlotIndex::new(33),
    };
    assert!(overlapping.verify_headwind_targets().is_err());

    let mut unpinned = cart.clone();
    unpinned
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits[1]
        .replay
        .as_mut()
        .unwrap()
        .deployed_inputs_sha256 = "b".repeat(64);
    assert!(unpinned.verify_headwind_targets().is_err());

    let mut precursor = cart.clone();
    precursor
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits[0]
        .replay = None;
    assert!(precursor.verify_headwind_targets().is_ok());
    precursor.compilation.as_mut().unwrap().mode = CompilationMode::ReleaseSealed;
    assert!(precursor.verify_headwind_targets().is_err());

    let mut failed = cart.clone();
    failed.bank_release = None;
    failed
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits[0]
        .min_guard_differential_push = 0.;
    assert!(
        failed
            .bind_dynamic_bank_release(
                &routing,
                InstalledSubstrate::read(dir.path()).unwrap(),
                None,
                None
            )
            .is_err()
    );

    let mut old = serde_json::to_value(record).unwrap();
    old.as_object_mut().unwrap().remove("target");
    old["native_projection"] = true.into();
    assert_eq!(
        serde_json::from_value::<HeadwindAudit>(old.clone())
            .unwrap()
            .target,
        HeadwindTarget::NativeProjection
    );
    old["native_projection"] = false.into();
    assert!(serde_json::from_value::<HeadwindAudit>(old).is_err());
}
