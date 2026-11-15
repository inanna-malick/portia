use super::*;
use std::process::Command;

fn write_snapshot_fixture(dir: &Path, payload_byte: u8, tok_body: &str) {
    std::fs::write(
        dir.join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B"}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), tok_body).unwrap();
    let hdr = br#"{"lm_head.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let mut padded_hdr = hdr.to_vec();
    let pad = (8 - (padded_hdr.len() % 8)) % 8;
    padded_hdr.extend(std::iter::repeat_n(b' ', pad));
    let mut bytes = (padded_hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&padded_hdr);
    bytes.extend_from_slice(&[payload_byte; 8]);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

#[test]
fn snapshot_key_detects_in_place_weight_mutation_and_runtime_cartridge_drift() {
    let dir_a = tempfile::tempdir().unwrap();
    assert!(
        compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None)
            .is_err()
    );
    write_snapshot_fixture(dir_a.path(), 0x3f, r#"{"version":"1.0"}"#);
    let key_a =
        compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None)
            .unwrap();
    write_snapshot_fixture(dir_a.path(), 0x40, r#"{"version":"1.0"}"#);
    let key_mut =
        compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None)
            .unwrap();
    assert_ne!(
        key_a.checkpoint_config_sha256(),
        key_mut.checkpoint_config_sha256()
    );

    let (cart_ok, cart_stale) = (dir_a.path().join("ok.json"), dir_a.path().join("stale.json"));
    std::fs::write(
        &cart_ok,
        serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B",
            "base_intermediate_size": 3584,
            "widened_slots": 4,
            "banks": {},
            "checkpoint_compatibility": key_mut
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &cart_stale,
        serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B",
            "base_intermediate_size": 3584,
            "widened_slots": 4,
            "banks": {},
            "checkpoint_compatibility": key_a
        })
        .to_string(),
    )
    .unwrap();
    let prov = inspect_runtime_provenance(
        dir_a.path().to_str().unwrap(),
        &cart_ok,
        &super::super::WorkerLaunchOptions::default(),
    )
    .unwrap();
    assert_eq!(prov.compatibility_key.as_deref(), Some(&key_mut));
    assert!(inspect_runtime_provenance(
        dir_a.path().to_str().unwrap(),
        &cart_stale,
        &super::super::WorkerLaunchOptions::default()
    )
    .is_err());

    let cart_bad = dir_a.path().join("bad_manifest.json");
    std::fs::write(
        &cart_bad,
        r#"{"model_id":"Qwen/Qwen3.5-0.8B","base_intermediate_size":3584,"widened_slots":0,"banks":{}}"#,
    )
    .unwrap();
    assert!(inspect_runtime_provenance(
        dir_a.path().to_str().unwrap(),
        &cart_bad,
        &super::super::WorkerLaunchOptions::default()
    )
    .is_err());
}

#[test]
fn indexed_shard_key_detects_swapped_tensor_header_offsets_with_identical_payload_bytes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B"}"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"s1.safetensors","b":"s1.safetensors"}}"#,
    )
    .unwrap();
    let write_shard = |hdr: &[u8]| {
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr);
        buf.extend_from_slice(&[0x11; 16]);
        std::fs::write(dir.path().join("s1.safetensors"), buf).unwrap();
    };
    write_shard(
        br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#,
    );
    let k1 = compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None)
        .unwrap();
    write_shard(
        br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]},"b":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
    );
    let k2 = compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None)
        .unwrap();
    assert_ne!(k1.checkpoint_config_sha256(), k2.checkpoint_config_sha256());
}

#[test]
fn rust_and_python_checkpoint_compatibility_fingerprint_have_exact_byte_framing_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_snapshot_fixture(dir.path(), 0x3f, "{}");
    let rust_key =
        compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None)
            .unwrap();
    let key_json = serde_json::to_value(&rust_key).unwrap();
    assert_eq!(key_json["canonical_model_family"], "Qwen/Qwen3.5-0.8B");
    assert_eq!(key_json["compute_dtype"], "bfloat16");

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let script_path = repo_root.join("scripts/garak_eval_lib.py");
    let mock_cli = dir.path().join("mock_portia_cli.sh");
    let key_str = serde_json::to_string(&rust_key).unwrap();
    std::fs::write(&mock_cli, format!("#!/bin/sh\nprintf '%s\\n' '{key_str}'\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&mock_cli, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let py_code = r#"
import json, pathlib, runpy, sys
lib = runpy.run_path(sys.argv[1])
snap = pathlib.Path(sys.argv[2])
fp = lib["compute_checkpoint_compatibility_fingerprint"](snap, "bfloat16")
print(json.dumps(fp))
"#;
    let out = Command::new("python3")
        .env("PORTIA_CLI_BIN", &mock_cli)
        .arg("-c")
        .arg(py_code)
        .arg(&script_path)
        .arg(dir.path())
        .output()
        .expect("spawn python3 for checkpoint framing delegation check");
    assert!(
        out.status.success(),
        "python3 exited with {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        parsed["checkpoint_config_sha256"].as_str(),
        Some(rust_key.checkpoint_config_sha256())
    );
    assert_eq!(
        parsed["tokenizer_sha256"].as_str(),
        Some(rust_key.tokenizer_sha256())
    );
    let cart = dir.path().join("py_cart.json");
    std::fs::write(
        &cart,
        serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B",
            "base_intermediate_size": 3584,
            "widened_slots": 4,
            "banks": {},
            "checkpoint_compatibility": parsed
        })
        .to_string(),
    )
    .unwrap();
    let prov = inspect_runtime_provenance(
        dir.path().to_str().unwrap(),
        &cart,
        &super::super::WorkerLaunchOptions::default(),
    )
    .unwrap();
    assert_eq!(prov.compatibility_key.as_deref(), Some(&rust_key));
}

#[test]
fn missing_indexed_weight_shard_and_unreadable_attested_snapshot_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B"}"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"s1.safetensors","b":"missing_s2.safetensors"}}"#,
    )
    .unwrap();
    let hdr = br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let mut padded = hdr.to_vec();
    let pad = (8 - (padded.len() % 8)) % 8;
    padded.extend(std::iter::repeat_n(b' ', pad));
    let mut buf = (padded.len() as u64).to_le_bytes().to_vec();
    buf.extend_from_slice(&padded);
    buf.extend_from_slice(&[0x11; 8]);
    std::fs::write(dir.path().join("s1.safetensors"), buf).unwrap();

    let err = compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None)
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<SnapshotProvenanceError>(),
        Some(SnapshotProvenanceError::MissingWeightShard { shard, .. }) if shard == "missing_s2.safetensors"
    ));

    // When a cartridge carries a compatibility attestation, missing `tokenizer.json` must NOT be
    // swallowed by `.ok()`:
    let dir_att = tempfile::tempdir().unwrap();
    write_snapshot_fixture(dir_att.path(), 0x3f, r#"{"version":"1.0"}"#);
    let key =
        compute_snapshot_compatibility_key(dir_att.path(), None, ComputeDtype::Bfloat16, None)
            .unwrap();
    let cart_att = dir_att.path().join("attested.json");
    std::fs::write(
        &cart_att,
        serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B",
            "base_intermediate_size": 3584,
            "widened_slots": 2,
            "banks": {},
            "checkpoint_compatibility": key,
        })
        .to_string(),
    )
    .unwrap();
    std::fs::remove_file(dir_att.path().join("tokenizer.json")).unwrap();
    let att_err = inspect_runtime_provenance(
        dir_att.path().to_str().unwrap(),
        &cart_att,
        &super::super::WorkerLaunchOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(
        att_err.downcast_ref::<SnapshotProvenanceError>(),
        Some(SnapshotProvenanceError::MissingTokenizerMetadata(_))
    ));
}
