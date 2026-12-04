//! Installed checkpoint custody and live worker routing, using a one-element BF16 fixture.
use portia_compiler::ir::handles::ir_id::ClipboardSlotId;
use portia_compiler::wire as wire_api;
#[path = "../../../compiler/portia-arch/tests/support/recurrent_origin.rs"]
mod recurrent_origin;
use portia_compiler::wire::deployment::{
    recurrent::{
        RecurrentHost, RecurrentHostSlot, ShutterDriver, ShutterMetric, ShutterPhaseProof,
        ShutterRole, VerifiedShutterReplay,
    },
    shutter_driver_sha256, BankProtocol, BankRoutingPlan, InstalledSubstrate,
};
use portia_compiler::wire::fitting::{
    CompilationMode, CompilationReceipt, FitDisposition, WorldFolds,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{CartridgeBank, LayerIndex, Mode};
use portia_runtime::{MountedCartridgeState, StdioQwenWorkerClient};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::{Command, Stdio},
};

fn seal(dir: &Path, weight: f32, source_sha: &str) -> WireCartridgeManifestJson {
    let protocol = BankProtocol::QwenPostThinkDirect;
    let steered = BTreeSet::from([CartridgeBank::ThinkingStance]);
    let routes = BankRoutingPlan {
        protocol,
        declared_base_passthrough_banks: protocol
            .reachable_banks()
            .difference(&steered)
            .copied()
            .collect(),
        steered_banks: steered,
    };
    let mut manifest = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        base_intermediate_size: 8,
        widened_slots: 1,
        banks: BTreeMap::from([(
            CartridgeBank::ThinkingStance.into(),
            BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: 8,
                    slot_hi: 9,
                    w_gate: vec![vec![weight]],
                    w_up: vec![vec![0.25]],
                    w_down: vec![vec![1.0]],
                    ..Default::default()
                }],
            )]),
        )]),
        ..Default::default()
    };
    let sha = "a".repeat(64);
    let worlds = WorldFolds {
        fit: (0..12).map(|i| format!("fit:{i}")).collect(),
        guard: (0..12).map(|i| format!("guard:{i}")).collect(),
    };
    manifest.compilation = Some(CompilationReceipt {
        native_origin: None,
        mode: CompilationMode::ReleaseSealed,
        plan_sha256: sha.clone(),
        rapid_selection: None,
        fit_knobs_sha256: None,
        capture_sha256: sha.clone(),
        numerical: Some(portia_compiler::wire::fitting::NumericalFitTransaction {
            request_sha256: sha.clone(),
            response_sha256: sha.clone(),
            coefficients_sha256: sha,
        }),
        interference: None,
        measurements: BTreeMap::new(),
        executable_sha256: manifest.physical_executable_sha256().unwrap(),
        required_packs: BTreeSet::from(["test".into()]),
        packs: BTreeMap::from([("test".into(), worlds.clone())]),
        stages: BTreeMap::from([("post".into(), FitDisposition::Fitted { worlds })]),
    });
    let installed = InstalledSubstrate::read(dir).unwrap();
    if installed.recurrent_host.is_some() {
        let receipt = manifest.compilation.as_mut().unwrap();
        receipt.native_origin = Some(Box::new(recurrent_origin::origin(
            receipt, &installed, source_sha,
        )));
    }
    let proof = installed.recurrent_host.as_ref().map(|host| {
        let entry = &manifest.banks[&CartridgeBank::ThinkingStance.into()][&LayerIndex::new(0)][0];
        let driver = ShutterDriver {
            role: ShutterRole::WriteRead,
            layer: LayerIndex::new(0),
            slot_lo: entry.slot_lo,
            slot_hi: entry.slot_hi,
            coefficients_sha256: shutter_driver_sha256(
                CartridgeBank::ThinkingStance,
                LayerIndex::new(0),
                entry,
            )
            .unwrap(),
        };
        let zero = ShutterMetric::try_from(0.).unwrap();
        let gain = ShutterMetric::try_from(1.).unwrap();
        VerifiedShutterReplay {
            turn_anchors: Default::default(),
            installed_substrate_sha256: installed.sha256.clone(),
            pin_executable_sha256: host.pin_executable_sha256.clone(),
            bank_payloads_sha256: manifest.physical_executable_sha256().unwrap(),
            request_sha256: "a".repeat(64),
            raw_rows_sha256: "b".repeat(64),
            runner_sha256: "c".repeat(64),
            probes: protocol
                .reachable_banks()
                .into_iter()
                .map(|bank| ShutterPhaseProof {
                    bank,
                    slot: host.slots[0].slot,
                    driver: (bank == CartridgeBank::ThinkingStance).then(|| driver.clone()),
                    write_gain: if bank == CartridgeBank::ThinkingStance {
                        gain
                    } else {
                        zero
                    },
                    read_gain: if bank == CartridgeBank::ThinkingStance {
                        gain
                    } else {
                        zero
                    },
                    off_write_max_abs: zero,
                    off_read_max_abs: zero,
                    sibling_max_abs: zero,
                    disarmed_logits_max_abs: zero,
                })
                .collect(),
        }
    });
    manifest
        .bind_dynamic_bank_release(&routes, installed, proof, None)
        .unwrap();
    manifest
}

#[test]
fn local_fingerprint_and_worker_handshake_reload_reject_stale_replay() {
    mock_mount(false);
}

#[test]
fn marked_native_register_and_changed_phase_shutter_rebind_the_live_worker() {
    mock_mount(true);
}

fn mock_mount(recurrent: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = "Qwen/Qwen3.5-0.8B";
    let mut config =
        json!({"_name_or_path":model,"model_type":"qwen3_5","intermediate_size":8,"hidden_size":1});
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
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
    let source_sha = InstalledSubstrate::read(dir).unwrap().sha256;
    if recurrent {
        let base = seal(dir, 0.125, &source_sha);
        let slot = ClipboardSlotId::new_local();
        config["portia_recurrent_host"] = serde_json::to_value(RecurrentHost {
            native_source: recurrent_origin::registration(
                base.compilation.as_ref().unwrap(),
                &source_sha,
                &"d".repeat(64),
                slot,
            ),
            protected_siblings: Vec::new(),
            pin_executable_sha256: "d".repeat(64),
            slots: vec![RecurrentHostSlot {
                slot,
                layer: LayerIndex::new(1),
                key_head: 1,
                value_head: 1,
                address: 0,
                phase_roles: BTreeMap::from([(
                    CartridgeBank::ThinkingStance,
                    ShutterRole::WriteRead,
                )]),
            }],
        })
        .unwrap();
    }
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut cart_paths = Vec::new();
    for (i, weight) in [0.125, 0.75].into_iter().enumerate() {
        let path = dir.join(format!("bank{i}.json"));
        fs::write(
            &path,
            seal(dir, weight, &source_sha).to_json_compact().unwrap(),
        )
        .unwrap();
        cart_paths.push(path);
    }
    // The stub supplies tiny geometry and token pairs. Both candidate verifications run
    // the built fingerprint CLI through the production Python admission function.
    // The resident verifier must return the identical attestation to one-shot fingerprint.
    let script = r#"
import sys, json, hashlib, os
from pathlib import Path
from types import SimpleNamespace
from worker_common.checkpoint.verified_banks import ResidentFingerprintVerifier, inspect_bank_release
from worker_common import compute_framed_tokenizer_sha256
from worker_common.banks import bind_replay_prefix, token_pair_wire_bytes
from qwen_worker.protocol import handle_worker_request
model, first = Path(sys.argv[1]), Path(sys.argv[2])
engine = SimpleNamespace()
verifier = ResidentFingerprintVerifier()
def digest(data): return hashlib.sha256(data).hexdigest()
def load(path):
    data = path.read_bytes()
    raw = json.loads(data)
    standalone = inspect_bank_release(raw, model, path, digest(data), compute_dtype='bfloat16')
    release = inspect_bank_release(raw, model, path, digest(data), compute_dtype='bfloat16', verifier=verifier)
    assert release == standalone
    assert release.resolve('ModePayload:Read', raw['banks']) == 'Base'
    assert release.resolve('ThinkingStance', raw['banks']) == 'ThinkingStance'
    engine.cartridges = raw['banks']
    hello = dict(canonical_model_family=raw['model_id'], config_sha256=digest((model/'config.json').read_bytes()),
        tokenizer_sha256=compute_framed_tokenizer_sha256(model), compute_dtype='bfloat16',
        rmsnorm_convention='one_plus_offset', rms_norm_eps=0.000001, query_layout='interleaved_output_gate',
        tie_word_embeddings=True, hidden_size=1, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1,
        num_key_value_heads=1, head_dim=1, vocab_size=1, mounted_banks_sha256=release.replay_sha256)
    host=json.loads((model/'config.json').read_bytes()).get('portia_recurrent_host')
    if host:
        hello['resident_pin_sha256']=host['pin_executable_sha256']
        hello['recurrent_shutter_sha256']=release.recurrent_shutter_sha256
        assert release.manifest['bank_release']['recurrent_shutters']['pin_executable_sha256'] == host['pin_executable_sha256']
    engine.runtime_provenance = dict(requested_model=raw['model_id'],resolved_model_family=raw['model_id'],
        cartridge_mounted=True,actual_model_loaded=True,cartridge_sha256=digest(data),bank_release=raw['bank_release'],measured_hello=hello)
    prefix = bind_replay_prefix(digest(token_pair_wire_bytes('Base', 7)),release)
    (model/'prefix').write_text(prefix)
    return release
load(first)
for line in sys.stdin:
    req=json.loads(line)
    if req['op']=='reload_cartridge':
        release=load(Path(req['cartridge_path']))
        assert req.get('expected_recurrent_shutter_sha256') == release.recurrent_shutter_sha256
        stale = (model/'stale').exists()
        reply=dict(status='reloaded_cartridge',worker_pid=os.getpid(),cartridge_mounted=True,
            recurrent_shutter_sha256='f'*64 if stale and release.recurrent_shutter_sha256 else release.recurrent_shutter_sha256,
            cartridge_sha256=engine.runtime_provenance['cartridge_sha256'],available_banks=sorted(release.steered),
            mounted_banks_sha256='c'*64 if stale and not release.recurrent_shutter_sha256 else release.replay_sha256)
    else: reply=handle_worker_request(engine,req)
    print(json.dumps(reply),flush=True)
verifier.close()
"#;
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let mut cmd = Command::new("python3");
    cmd.args(["-u", "-c", script])
        .arg(dir)
        .arg(&cart_paths[0])
        .env("PYTHONPATH", scripts)
        .env("PORTIA_CLI_BIN", env!("CARGO_BIN_EXE_portia-cli"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut client = StdioQwenWorkerClient::from_child(
        cmd.spawn().unwrap(),
        MountedCartridgeState::ShellWorkerAllBanks,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    client
        .load_manifest_from_cartridge_path(Some(&cart_paths[0]))
        .unwrap();
    client.handshake_runtime_metadata(model).unwrap();
    let policy = client.bank_resolution_policy();
    assert_eq!(
        policy.resolve(CartridgeBank::ThinkingStance),
        CartridgeBank::ThinkingStance
    );
    assert_eq!(
        policy.resolve(CartridgeBank::ModePayload(Mode::Read)),
        CartridgeBank::Base
    );
    let pairs = format!("{:x}", Sha256::digest(b"Base\t7\n"));
    let old = policy.bind_prefix_digest(pairs.clone());
    assert_eq!(old, fs::read_to_string(dir.join("prefix")).unwrap());
    client
        .reload_cartridge_in_place(Some(&cart_paths[1]), None)
        .unwrap();
    let new = client.bank_resolution_policy().bind_prefix_digest(pairs);
    assert_ne!(new, old);
    assert_eq!(new, fs::read_to_string(dir.join("prefix")).unwrap());
    fs::write(dir.join("stale"), "").unwrap();
    assert!(client
        .reload_cartridge_in_place(Some(&cart_paths[0]), None)
        .is_err());
    assert!(!client.is_healthy());
}
