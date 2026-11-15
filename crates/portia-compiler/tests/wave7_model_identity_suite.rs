//! Model identity normalization, conflict rejection, and snapshot mutation detection tests.

use portia_compiler::model_identity::{
    compute_snapshot_compatibility_key, inspect_runtime_provenance, normalize_model_identifier,
    resolve_model_family, ModelIdentityError, WorkerLaunchOptions,
};
use portia_core::ComputeDtype;
use std::path::Path;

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
fn aliases_and_local_provenance_are_explicit() {
    assert_eq!(normalize_model_identifier("0.8b"), "Qwen/Qwen3.5-0.8B");
    assert_eq!(
        normalize_model_identifier("qwen-4b-base"),
        "Qwen/Qwen3.5-4B-Base"
    );
    assert_eq!(
        resolve_model_family(
            "/cache/models--Qwen--Qwen3.5-0.8B-Base/snapshots/abc",
            None
        )
        .unwrap()
        .as_deref(),
        Some("Qwen/Qwen3.5-0.8B-Base")
    );
    let temp = tempfile::tempdir().unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None).unwrap(),
        None
    );
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), Some("0.8b"))
            .unwrap()
            .as_deref(),
        Some("Qwen/Qwen3.5-0.8B")
    );
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B-Base"}"#,
    )
    .unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None)
            .unwrap()
            .as_deref(),
        Some("Qwen/Qwen3.5-0.8B-Base")
    );
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"_name_or_path":"/home/alice/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/0123abcdef"}"#,
    )
    .unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None)
            .unwrap()
            .as_deref(),
        Some("Qwen/Qwen3.5-0.8B-Base")
    );
}

#[test]
fn explicit_model_family_cannot_relabel_a_known_checkpoint() {
    let error = resolve_model_family("0.8b-base", Some("0.8b")).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ModelIdentityError>(),
        Some(ModelIdentityError::ModelFamilyConflict { .. })
    ));
    assert_eq!(
        resolve_model_family("0.8b-base", Some("0.8b-base"))
            .unwrap()
            .as_deref(),
        Some("Qwen/Qwen3.5-0.8B-Base")
    );
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B-Base"}"#,
    )
    .unwrap();
    assert!(resolve_model_family(temp.path().to_str().unwrap(), Some("0.8b")).is_err());
    std::fs::write(
        temp.path().join("portia_model_provenance.json"),
        r#"{"model_family":"Qwen/Qwen3.5-0.8B"}"#,
    )
    .unwrap();
    assert!(resolve_model_family(temp.path().to_str().unwrap(), None).is_err());
    let options = WorkerLaunchOptions {
        model_family: Some("0.8b".into()),
        allow_cartridge_model_mismatch: true,
        ..Default::default()
    };
    assert!(inspect_runtime_provenance("0.8b-base", Path::new("none"), &options).is_err());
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
        &WorkerLaunchOptions::default(),
    )
    .unwrap();
    assert_eq!(prov.compatibility_key.as_deref(), Some(&key_mut));
    assert!(inspect_runtime_provenance(
        dir_a.path().to_str().unwrap(),
        &cart_stale,
        &WorkerLaunchOptions::default()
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
        &WorkerLaunchOptions::default()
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
    let k1 =
        compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None).unwrap();
    write_shard(
        br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]},"b":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
    );
    let k2 =
        compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None).unwrap();
    assert_ne!(k1.checkpoint_config_sha256(), k2.checkpoint_config_sha256());
}
