use super::super::*;
use half::bf16;
use portia_arch::wire::{
    deployment::{
        recurrent::{ShutterDriver, ShutterRole},
        shutter_driver_sha256, BankProtocol, BankRoutingPlan, InstalledSubstrate,
    },
    DarkReadoutClaim, OmegaDarkFrame, RailCapturePlan, RailConsumerWitness, RailInitPolicy,
};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use portia_tensor_vm::in_weight::{certify_semantic_controls, SemanticControlEvidence};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

pub(in crate::export_safetensors) fn physical(
    dir: &Path,
    mut fitted: WireCartridgeManifestJson,
    witness: &RailConsumerWitness,
    options: &ExportSafetensorsOptions,
    stock: &mut super::super::tests::StockPin,
) {
    let source = dir.join("producer");
    let layer = LayerIndex::new(0);
    let active = CartridgeBank::ModePayload(Mode::Read);
    let mut axis = vec![0.; 32];
    axis[..2].fill(0.5f32.sqrt());
    let phase = OmegaDarkFrame {
        claim: DarkReadoutClaim::CheckedLowLeakage,
        rail: axis,
        wires: vec![],
    };
    let driver = phase_carrier_entry(&source, 96..160, &phase, 32, 1e-5).unwrap();
    let manifest_file = dir.join("shutter-cart.json");
    let install = |m: &WireCartridgeManifestJson, name: &str| {
        std::fs::write(&manifest_file, serde_json::to_vec(m).unwrap()).unwrap();
        export_cartridge_to_safetensors_dir_with_receipt(
            &source,
            &manifest_file,
            &dir.join(name),
            &[],
            true,
            options,
        )
        .unwrap()
    };
    let preview = dir.join("active");
    let materialize =
        || materialize_phase_carrier_preview(&source, &preview, 96..160, &phase, 32, 1e-5, 64);
    let expected = materialize().unwrap();
    assert!(materialize().is_err());
    assert_eq!(InstalledSubstrate::read(&preview).unwrap(), expected);
    let plan = RailCapturePlan {
        guard: Default::default(),
        baseline_checkpoint: "producer".into(),
        producer_checkpoint: "active".into(),
        layer: 1,
        consumer_prefixes: witness.consumer_prefixes.clone(),
        frame: phase.clone(),
        producer_slot_lo: 96,
        probe_count: 32,
        amplitude: 1e-5,
    };
    let scoped_guard = portia_arch::wire::RailGuard::DisarmInstalledReadout {
        slot: fitted.pin_intents[0].slots[0].id,
    };
    let unauthorized = RailCapturePlan {
        guard: scoped_guard,
        ..plan.clone()
    };
    assert!(prepare_rail_capture(&unauthorized, dir)
        .unwrap_err()
        .to_string()
        .contains("registered native slot"));
    let req = prepare_rail_capture(&plan, dir).unwrap();
    std::fs::write(
        dir.join("phase-request.json"),
        serde_json::to_vec(&req).unwrap(),
    )
    .unwrap();
    stock.action("capture_shutter", &[dir]);
    let on: RailConsumerWitness =
        serde_json::from_reader(std::fs::File::open(dir.join("phase-observed.json")).unwrap())
            .unwrap();
    verify_phase_carrier(
        &source,
        &dir.join("active"),
        dir,
        &on,
        LayerIndex::new(1),
        96..160,
        None,
    )
    .unwrap();
    assert!(verify_phase_carrier(
        &source,
        &dir.join("active"),
        dir,
        &on,
        LayerIndex::new(1),
        97..161,
        None,
    )
    .is_err());
    let altered = RailConsumerWitness {
        guard: scoped_guard,
        ..on.clone()
    };
    assert!(super::transport::receiver_rail_capture_layer(dir, &altered)
        .unwrap_err()
        .to_string()
        .contains("scope differs"));
    let err = verify_phase_carrier(
        &source,
        &preview,
        dir,
        &altered,
        LayerIndex::new(1),
        96..160,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("different native register"));
    let load = |w: &RailConsumerWitness| {
        let bytes = std::fs::read(dir.join(&w.capture_file)).unwrap();
        let archive = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        archive
            .tensor("consumer")
            .unwrap()
            .data()
            .chunks_exact(2)
            .map(|x| bf16::from_le_bytes([x[0], x[1]]).to_f32())
            .collect::<Vec<_>>()
    };
    let before = load(witness);
    let after = load(&on);
    let h = 32;
    let spec = &mut fitted.pin_intents[0];
    let id = spec.slots[0].id;
    spec.slots[0]
        .phase_roles
        .insert(active, ShutterRole::WriteRead);
    let RailInitPolicy::FittedSemantic(f) = &mut spec.rail_init else {
        unreachable!()
    };
    let fit = f.slots.get_mut(&id).unwrap();
    fit.phase_roles = spec.slots[0].phase_roles.clone();
    // These rows are a second measurement after switching the genuine phase
    // producer. Keep the original coefficients exactly as the source fit emitted.
    let frame = (0..h * h)
        .map(|k| f32::from(k / h == k % h))
        .collect::<Vec<_>>();
    let mut x = Vec::new();
    let mut targets = Vec::new();
    let mut ids = Vec::new();
    for p in 0..2 {
        for (t, y) in [
            (7, [1., 1., -1., 1.]),
            (1, [1., -1., -1., 1.]),
            (4, [-1., 0., 1., 1.]),
        ] {
            let lo = (p * 96 + t) * h;
            for (src, label) in [(&after, y), (&before, [-1., 0., -1., 1.])] {
                x.extend_from_slice(&src[lo..lo + h]);
                targets.extend(label);
                ids.push((p * 96 + t) as i64);
            }
        }
    }
    let cert = certify_semantic_controls(
        &fit.controls.concat(),
        SemanticControlEvidence {
            hidden: h,
            activations: &x,
            targets: &targets,
            frame: &frame,
            twin_ids: &ids,
            fit_indices: &[0, 1, 2, 3, 4, 5],
            guard_indices: &[6, 7, 8, 9, 10, 11],
        },
    )
    .unwrap();
    fit.control_sha256 = cert.control_sha256;
    fitted.compilation.as_mut().unwrap().executable_sha256 =
        fitted.physical_executable_sha256().unwrap();
    install(&fitted, "shutter-host");
    let actual = dir.join("shutter-host");
    let mut manifest = WireCartridgeManifestJson {
        model_id: Some("custom/qwen3.5".into()),
        base_intermediate_size: 96,
        widened_slots: 64,
        ..Default::default()
    };
    manifest.banks.insert(
        WireBankKey(active),
        BTreeMap::from([(layer, vec![driver.clone()])]),
    );
    let dynamic = dir.join("phase-overlay.json");
    std::fs::write(&dynamic, serde_json::to_vec(&manifest).unwrap()).unwrap();
    stock.action("capture_overlay", &[dir, &actual, &dynamic]);
    let routes = BankProtocol::QwenPostThinkDirect.reachable_banks();
    let steered = BTreeSet::from([active]);
    let routing = BankRoutingPlan {
        protocol: BankProtocol::QwenPostThinkDirect,
        steered_banks: steered.clone(),
        declared_base_passthrough_banks: routes.difference(&steered).copied().collect(),
    };
    let driver = ShutterDriver {
        role: ShutterRole::WriteRead,
        layer,
        slot_lo: driver.slot_lo,
        slot_hi: driver.slot_hi,
        coefficients_sha256: shutter_driver_sha256(active, layer, &driver).unwrap(),
    };
    let prime = |t| json!([{"bank":"Base","tokens":[15]},{"bank":"Prefill:User","tokens":[16]},{"bank":"Base","tokens":[17]},{"bank":"ThinkingStance","tokens":[19]},{"bank":active,"tokens":[t]},{"bank":"Base","tokens":[20]},{"bank":"Prefill:ToolObs","tokens":[8]},{"bank":"Prefill:User","tokens":[16]},{"bank":"Base","tokens":[17]},{"bank":"ThinkingStance","tokens":[19]}]);
    let cases=routes.iter().map(|&b|json!({"slot":id,"bank":b,"driver":(b==active).then_some(&driver),"positive_token":10,"negative_token":11,"prime_open":prime(7),"prime_clear":prime(1),"latch":[7],"clear":[1],"read":[4]})).collect::<Vec<_>>();
    let request = json!({"schema_version":"portia-recurrent-shutter-v1","installed_substrate_sha256":InstalledSubstrate::read(&actual).unwrap().sha256,"bank_payloads_sha256":manifest.physical_executable_sha256().unwrap(),"cases":cases});
    let mut measure =
        |name: &str, m: &WireCartridgeManifestJson, registration: &serde_json::Value| {
            let path = dir.join(format!("{name}.json"));
            let bytes = serde_json::to_vec(registration).unwrap();
            let sum = format!("{:x}", sha2::Sha256::digest(&bytes));
            std::fs::write(&path, &bytes).unwrap();
            shutter_probe::replay_with_stock(&actual, m, &routing, &path, &sum, |args| {
                stock.action("replay_shutter", &args);
                Ok(())
            })
        };
    let proof = measure("shutter-request", &manifest, &request).unwrap();
    let active_proof = proof.probes.iter().find(|p| p.bank == active).unwrap();
    eprintln!("stock shutter: {} phases, signed state {:.6}, signed read {:.6}, greatest inactive write/read {:.8}/{:.8}",proof.probes.len(),active_proof.write_gain.get(),active_proof.read_gain.get(),
        proof.probes.iter().filter(|p|p.driver.is_none()).map(|p|p.off_write_max_abs.get()).fold(0.,f32::max),
        proof.probes.iter().filter(|p|p.driver.is_none()).map(|p|p.off_read_max_abs.get()).fold(0.,f32::max));
    let archive = dir.join(format!("shutter-request.{}.jsonl", proof.raw_rows_sha256));
    let mut timings = 0;
    for line in std::io::BufRead::lines(std::io::BufReader::new(
        std::fs::File::open(archive).unwrap(),
    )) {
        let row: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        if !row["cursor"].is_null() {
            timings += 1;
        }
    }
    assert_eq!(timings, 16);
    let mut incomplete = request.clone();
    for case in incomplete["cases"].as_array_mut().unwrap() {
        for history in ["prime_open", "prime_clear"] {
            case[history][5]["tokens"] = json!([18]);
        }
    }
    let no_close = measure("no-base-close", &manifest, &incomplete).unwrap_err();
    assert!(format!("{no_close:#}").contains("incomplete PostThinkDirect"));
    // Independently enable the real carrier in an unauthorized thinking bank.
    // The prime remains armed, so a read and both opposing writes must now leak.
    let mut leaking = manifest.clone();
    leaking.banks.insert(
        WireBankKey(CartridgeBank::ThinkingStance),
        leaking.banks[&WireBankKey(active)].clone(),
    );
    let mut negative = request.clone();
    negative["bank_payloads_sha256"] = json!(leaking.physical_executable_sha256().unwrap());
    let err = measure("wrong-thinking-bank", &leaking, &negative).unwrap_err();
    assert!(
        format!("{err:#}").contains("activity or containment"),
        "{err:#}"
    );
    // Register a task lifetime on the same fitted head. The user and terminal
    // banks admit the clear event; the tool continuation preserves the state.
    let user = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User);
    let terminal = CartridgeBank::ModePayload(Mode::Abstain);
    let result = CartridgeBank::ModePayload(Mode::Result);
    let scoped = &mut fitted.pin_intents[0];
    for phase in [user, terminal, result] {
        scoped.slots[0]
            .phase_roles
            .insert(phase, ShutterRole::ClearOnly);
    }
    let RailInitPolicy::FittedSemantic(f) = &mut scoped.rail_init else {
        unreachable!()
    };
    f.slots.get_mut(&id).unwrap().phase_roles = scoped.slots[0].phase_roles.clone();
    fitted.compilation.as_mut().unwrap().executable_sha256 =
        fitted.physical_executable_sha256().unwrap();
    install(&fitted, "task-host");
    let task_host = dir.join("task-host");
    let mut anchored = manifest.clone();
    let low = phase_carrier_entry(&source, 96..160, &phase, 32, 0.25e-5).unwrap();
    for b in [user, terminal, result] {
        anchored
            .banks
            .insert(WireBankKey(b), BTreeMap::from([(layer, vec![low.clone()])]));
    }
    let steered = BTreeSet::from([user, terminal, result, active]);
    let task_routes = BankRoutingPlan {
        protocol: routing.protocol,
        declared_base_passthrough_banks: routes.difference(&steered).copied().collect(),
        steered_banks: steered,
    };
    let task_req = |m: &WireCartridgeManifestJson| {
        let mut task = request.clone();
        task["bank_payloads_sha256"] = json!(m.physical_executable_sha256().unwrap());
        task["installed_substrate_sha256"] =
            json!(InstalledSubstrate::read(&task_host).unwrap().sha256);
        task["turn_anchors"] = json!([{
            "slot":id, "body":"status",
            "terminal_sampled_tokens":{
                "Abstain":[58,65,67,74,54,60,54,71,72],
                "Result":[58,65,68,74,54,61,54,62,60,54,63]
            }
        }]);
        for c in task["cases"].as_array_mut().unwrap() {
            for key in ["prime_open", "prime_clear"] {
                let spans = c[key].as_array_mut().unwrap();
                spans[1]["tokens"] = json!([15, 16, 54, 58, 57, 54]);
                spans[7] =
                    json!({"bank":"Prefill:ToolObs","tokens":[15,16,54,55,54,58,54,56,57,54]});
            }
            let b: CartridgeBank = serde_json::from_value(c["bank"].clone()).unwrap();
            if [user, terminal, result].contains(&b) {
                let entry = &m.banks[&WireBankKey(b)][&layer][0];
                c["driver"] = json!(ShutterDriver {
                    role: ShutterRole::ClearOnly,
                    layer,
                    slot_lo: entry.slot_lo,
                    slot_hi: entry.slot_hi,
                    coefficients_sha256: shutter_driver_sha256(b, layer, entry).unwrap()
                });
                c["clear"] = json!([if b == user { 15 } else { 60 }]);
            }
        }
        task
    };
    let mut run_task = |name: &str, m: &WireCartridgeManifestJson| {
        let registration = task_req(m);
        let path = dir.join(format!("{name}.json"));
        let data = serde_json::to_vec(&registration).unwrap();
        let sum = format!("{:x}", sha2::Sha256::digest(&data));
        std::fs::write(&path, data).unwrap();
        shutter_probe::replay_with_stock(&task_host, m, &task_routes, &path, &sum, |args| {
            let timeline: serde_json::Value =
                serde_json::from_reader(std::fs::File::open(args[3])?)?;
            let terminals = &timeline["turn_anchors"][0]["terminals"];
            for (mode, plan_tokens) in [
                (Mode::Abstain, vec![54, 73, 74, 54]),
                (Mode::Result, vec![68, 73, 74, 54]),
            ] {
                let before = terminals[mode.typed_name()]["before_payload"].as_array().unwrap();
                assert_eq!(before.last().unwrap(), &json!({
                    "bank": CartridgeBank::ModePlan(mode), "tokens": plan_tokens
                }));
            }
            let abstain = terminals["Abstain"]["payload_and_seal"].as_array().unwrap();
            assert_eq!(
                abstain[abstain.len() - 2],
                json!({"bank":terminal, "tokens":[69,54,60,54,71]})
            );
            assert_eq!(
                abstain.last().unwrap(),
                &json!({"bank":"Base","tokens":[72,57,54]})
            );
            let result_spans = terminals["Result"]["payload_and_seal"].as_array().unwrap();
            assert_eq!(
                result_spans[result_spans.len() - 2],
                json!({"bank":result, "tokens":[70,54,61,54,62,60,54]})
            );
            assert_eq!(
                result_spans.last().unwrap(),
                &json!({"bank":"Base","tokens":[63,57,54]})
            );
            stock.action("replay_shutter", &args);
            Ok(())
        })
    };
    let proof = run_task("registered-anchors", &anchored).unwrap();
    let a = &proof.turn_anchors[&id];
    for (cursor, bounds) in [("first", &a.first_token), ("end", &a.endpoint)] {
        eprintln!("stock task anchor {cursor} signed state/read {:.7}/{:.7}, tool/sibling drift {:.8}/{:.8}, muted logits {:.8}",
            bounds.signed_state_floor.get(),bounds.signed_read_floor.get(),bounds.retained_state_drift.get(),bounds.sibling_max_abs.get(),bounds.muted_logits_max_abs.get());
    }
    let mut late = proof.clone();
    late.turn_anchors
        .get_mut(&id)
        .unwrap()
        .first_token
        .signed_state_floor = 0f32.try_into().unwrap();
    let config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(task_host.join("config.json")).unwrap())
            .unwrap();
    let host = serde_json::from_value(config["portia_recurrent_host"].clone()).unwrap();
    assert!(late
        .validate(
            &host,
            &task_routes,
            &proof.installed_substrate_sha256,
            &proof.bank_payloads_sha256
        )
        .is_err());
    let mut stale = anchored.clone();
    stale
        .banks
        .get_mut(&WireBankKey(user))
        .unwrap()
        .get_mut(&layer)
        .unwrap()[0]
        .w_down
        .iter_mut()
        .flatten()
        .for_each(|x| *x = 0.);
    assert!(run_task("missed-user-reset", &stale).is_err());
}
