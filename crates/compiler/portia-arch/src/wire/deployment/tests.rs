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
    cart.bind_dynamic_bank_release(&routes, InstalledSubstrate::read(dir).unwrap())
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
    assert!(release
        .resolve(CartridgeBank::ModePlan(Mode::Read))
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
        .bind_dynamic_bank_release(&old.routing, installed.clone())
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
            cart.bind_dynamic_bank_release_with_shutters(
                &old.routing,
                installed.clone(),
                Some(changed)
            )
            .is_err(),
            "{mutation}"
        );
        assert!(cart.bank_release.is_none());
    }
    cart.bind_dynamic_bank_release_with_shutters(&old.routing, installed, Some(proof))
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
        .bind_dynamic_bank_release_with_shutters(
            &previous.routing,
            previous.installed_substrate.clone(),
            previous.recurrent_shutters.clone()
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
        .bind_dynamic_bank_release_with_shutters(
            &previous.routing,
            previous.installed_substrate.clone(),
            previous.recurrent_shutters.clone()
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
