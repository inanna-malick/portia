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
fn legacy_runtime_identity_fields_are_strings_while_launch_paths_remain_verbatim() {
    use portia_compiler::model_identity::RuntimeProvenance;
    use portia_core::{ModelFamily, QwenTurnWireStyle};

    let snapshot = "/cached/models--Qwen--Qwen3.5-4B/snapshots/rev";
    let raw = serde_json::json!({
        "requested_model": "./checkpoint",
        "resolved_model_path": snapshot,
        "resolved_model_family": "acme/LocalCheckpoint",
        "cartridge_model_family": "2b-base"
    });
    let prov: RuntimeProvenance = serde_json::from_value(raw).unwrap();
    assert_eq!(prov.model_family(), Some("acme/LocalCheckpoint".parse().unwrap()));
    assert_eq!(prov.protocol_family(), Some("4b".parse().unwrap()));
    assert_eq!(prov.qwen_turn_wire_style(), QwenTurnWireStyle::PostThinkDirect);
    let json = serde_json::to_value(&prov).unwrap();
    assert_eq!(json["resolved_model_family"], "acme/LocalCheckpoint");
    assert_eq!(json["cartridge_model_family"], "Qwen/Qwen3.5-2B-Base");
    assert_eq!(json["requested_model"], "./checkpoint");
    assert_eq!(json["resolved_model_path"], snapshot);

    for legacy in ["unknown", "", "/widened/checkpoint"] {
        let historical: RuntimeProvenance = serde_json::from_value(serde_json::json!({
            "requested_model": "inkling",
            "resolved_model_family": legacy,
            "cartridge_model_family": null
        })).unwrap();
        assert_eq!(historical.resolved_model_family, None);
        assert_eq!(historical.model_family(), Some(ModelFamily::Inkling2Mini));
    }
    let local: RuntimeProvenance = serde_json::from_value(serde_json::json!({
        "requested_model": "models/local", "resolved_model_path": "models/local"
    })).unwrap();
    assert_eq!(local.model_family(), None);
    let custom_snapshot: RuntimeProvenance = serde_json::from_value(serde_json::json!({
        "resolved_model_path": "/cache/models--Acme--Finetune/snapshots/rev"
    })).unwrap();
    assert_eq!(custom_snapshot.model_family(), Some("Acme/Finetune".parse().unwrap()));
    for invalid in [serde_json::json!(27), serde_json::json!("Qwen/Qwen3-0.8B")] {
        assert!(serde_json::from_value::<RuntimeProvenance>(serde_json::json!({
            "resolved_model_family": invalid
        })).is_err());
    }
}

#[test]
fn recorded_manifest_aliases_match_and_unknown_labels_require_the_mismatch_override() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("cartridge.json");
    let write_family = |family: &str| {
        let manifest = serde_json::json!({
            "model_id": family, "base_intermediate_size": 16, "widened_slots": 2, "banks": {}
        });
        std::fs::write(&artifact, manifest.to_string()).unwrap();
    };

    write_family("qwen-4b-base");
    let options = WorkerLaunchOptions::default();
    let resolved = inspect_runtime_provenance("4b-base", Some(&artifact), &options).unwrap();
    assert_eq!(resolved.requested_model, "4b-base");
    assert_eq!(resolved.cartridge_model_family, Some("4b-base".parse().unwrap()));
    write_family("local-development-model");
    let error = inspect_runtime_provenance("4b-base", Some(&artifact), &options).unwrap_err();
    assert!(matches!(error.downcast_ref::<ModelIdentityError>(),
        Some(ModelIdentityError::CartridgeModelMismatch { .. })));
    let overridden = WorkerLaunchOptions { allow_cartridge_model_mismatch: true, ..options };
    assert_eq!(inspect_runtime_provenance("4b-base", Some(&artifact), &overridden).unwrap().cartridge_model_family, None);
}

#[test]
fn cartridge_lookup_distinguishes_bundled_files_from_installable_names() {
    use portia_core::{ModelFamily, SqlCartridgeLookup::{IncludeUserInstalled, ShippedOnly}};
    for (family, filename, shipped) in [
        ("08b-base", "08b_base", true), ("2b-base", "2b_base", true),
        ("4b-base", "4b_base", true), ("9b-base", "9b_base", false),
        ("08b", "08b", false), ("2b", "2b", false), ("4b", "4b", false), ("9b", "9b", false),
    ] {
        let family: ModelFamily = family.parse().unwrap();
        let filename = format!("portia_v3_unified_cartridge_{filename}.json");
        assert_eq!(family.default_sql_cartridge_filename(IncludeUserInstalled), Some(filename.as_str()));
        assert_eq!(family.default_sql_cartridge_filename(ShippedOnly), shipped.then_some(filename.as_str()));
    }
    for family in ["27b", "qwen3-4b", "inkling", "acme/LocalCheckpoint"] {
        let family: ModelFamily = family.parse().unwrap();
        assert_eq!(family.default_sql_cartridge_filename(IncludeUserInstalled), None);
    }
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
        .unwrap(),
        Some("Qwen/Qwen3.5-0.8B-Base".parse().unwrap())
    );
    let temp = tempfile::tempdir().unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None).unwrap(),
        None
    );
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), Some("0.8b"))
            .unwrap(),
        Some("Qwen/Qwen3.5-0.8B".parse().unwrap())
    );
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B-Base"}"#,
    )
    .unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None)
            .unwrap(),
        Some("Qwen/Qwen3.5-0.8B-Base".parse().unwrap())
    );
    std::fs::write(
        temp.path().join("config.json"),
        r#"{"_name_or_path":"/home/alice/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/0123abcdef"}"#,
    )
    .unwrap();
    assert_eq!(
        resolve_model_family(temp.path().to_str().unwrap(), None)
            .unwrap(),
        Some("Qwen/Qwen3.5-0.8B-Base".parse().unwrap())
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
            .unwrap(),
        Some("Qwen/Qwen3.5-0.8B-Base".parse().unwrap())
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
    assert!(inspect_runtime_provenance("0.8b-base", None, &options).is_err());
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
        Some(&cart_ok),
        &WorkerLaunchOptions::default(),
    )
    .unwrap();
    assert_eq!(prov.compatibility_key.as_deref(), Some(&key_mut));
    assert!(inspect_runtime_provenance(
        dir_a.path().to_str().unwrap(),
        Some(&cart_stale),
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
        Some(&cart_bad),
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

#[test]
fn checkpoint_provenance_rust_python_byte_framing_parity_and_missing_shard_guards() {
    use portia_compiler::model_identity::SnapshotProvenanceError;
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    write_snapshot_fixture(dir.path(), 0x3f, "{}");
    let rust_key =
        compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None).unwrap();
    let key_json = serde_json::to_value(&rust_key).unwrap();
    assert_eq!(key_json["canonical_model_family"], "Qwen/Qwen3.5-0.8B");
    assert_eq!(key_json["compute_dtype"], "bfloat16");

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors().nth(3)
        .expect("workspace root");
    let script_path = repo_root.join("scripts/garak_lab/scoring/eval_lib.py");
    let mock_cli = dir.path().join("mock_portia_cli.sh");
    let key_str = serde_json::to_string(&rust_key).unwrap();
    std::fs::write(&mock_cli, format!("#!/bin/sh\nprintf '%s\\n' '{key_str}'\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&mock_cli, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let scripts_dir = repo_root.join("scripts");
    let py_code = concat!(
        "import json, pathlib, runpy, sys, types\n",
        "scripts_dir = pathlib.Path(sys.argv[1]).parents[2]\n",
        "pkg = types.ModuleType('worker_common')\n",
        "pkg.__path__ = [str(scripts_dir / 'worker_common')]\n",
        "sys.modules['worker_common'] = pkg\n",
        "lib = runpy.run_path(sys.argv[1])\n",
        "print(json.dumps(lib['compute_checkpoint_compatibility_fingerprint'](pathlib.Path(sys.argv[2]), 'bfloat16')))\n",
    );
    let out = Command::new("python3")
        .env("PORTIA_CLI_BIN", &mock_cli)
        .env("PYTHONPATH", &scripts_dir)
        .args(["-c", py_code])
        .arg(&script_path)
        .arg(dir.path())
        .output()
        .expect("spawn python3");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["checkpoint_config_sha256"].as_str(), Some(rust_key.checkpoint_config_sha256()));
    assert_eq!(parsed["tokenizer_sha256"].as_str(), Some(rust_key.tokenizer_sha256()));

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
        Some(&cart),
        &WorkerLaunchOptions::default(),
    )
    .unwrap();
    assert_eq!(prov.compatibility_key.as_deref(), Some(&rust_key));

    // Missing indexed weight shard & deleted tokenizer metadata fail closed:
    let dir_idx = tempfile::tempdir().unwrap();
    write_snapshot_fixture(dir_idx.path(), 0x11, r#"{"version":"1.0"}"#);
    std::fs::rename(dir_idx.path().join("model.safetensors"), dir_idx.path().join("s1.safetensors")).unwrap();
    std::fs::write(
        dir_idx.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"lm_head.weight":"s1.safetensors","b":"missing_s2.safetensors"}}"#,
    )
    .unwrap();
    let err = compute_snapshot_compatibility_key(dir_idx.path(), None, ComputeDtype::Bfloat16, None)
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<SnapshotProvenanceError>(),
        Some(SnapshotProvenanceError::MissingWeightShard { shard, .. }) if shard == "missing_s2.safetensors"
    ));

    std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
    let att_err = inspect_runtime_provenance(
        dir.path().to_str().unwrap(),
        Some(&cart),
        &WorkerLaunchOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(
        att_err.downcast_ref::<SnapshotProvenanceError>(),
        Some(SnapshotProvenanceError::MissingTokenizerMetadata(_))
    ));
}

#[test]
fn qwen3_family_resolution_model_type_conflict_and_r2_19_measured_hello_witness() {
    use portia_compiler::model_identity::{
        compute_raw_config_and_tokenizer_digests, verify_measured_worker_hello, RuntimeProvenance,
    };
    use portia_core::{MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention};
    use std::collections::BTreeSet;

    // 1. Unprefixed SQL shorthands stay Qwen3.5; explicit Qwen3 scales resolve cleanly:
    assert_eq!(normalize_model_identifier("4b-base"), "Qwen/Qwen3.5-4B-Base");
    assert_eq!(normalize_model_identifier("qwen3-0.6b-base"), "Qwen/Qwen3-0.6B-Base");
    assert_eq!(normalize_model_identifier("qwen3-4b-base"), "Qwen/Qwen3-4B-Base");
    assert_eq!(normalize_model_identifier("Qwen/Qwen3-32B"), "Qwen/Qwen3-32B");

    // Invalid cross-family scale pairs fail closed:
    assert!(resolve_model_family("Qwen/Qwen3-0.8B", None).is_err());
    assert!(resolve_model_family("Qwen/Qwen3.5-0.6B", None).is_err());

    // 2. config.json model_type conflict ("qwen3" vs Qwen3.5 family) fails closed:
    let dir = tempfile::tempdir().unwrap();
    let cfg_json = r#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"tie_word_embeddings":true,"rms_norm_eps":1e-6}"#;
    std::fs::write(dir.path().join("config.json"), cfg_json).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    assert!(resolve_model_family(dir.path().to_str().unwrap(), Some("4b-base")).is_err());
    assert_eq!(
        resolve_model_family(dir.path().to_str().unwrap(), Some("qwen3-0.6b-base"))
            .unwrap(),
        Some("Qwen/Qwen3-0.6B-Base".parse().unwrap())
    );

    // 3. R2-19 MeasuredWorkerHello verification & `measured_witness` serde alias:
    let (cfg_sha, tok_sha) = compute_raw_config_and_tokenizer_digests(dir.path()).unwrap();
    let hello = MeasuredWorkerHello {
        canonical_model_family: "Qwen/Qwen3-0.6B-Base".into(),
        config_sha256: cfg_sha.clone(),
        tokenizer_sha256: tok_sha.clone(),
        compute_dtype: ComputeDtype::Bfloat16,
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        rms_norm_eps: 1e-6,
        query_layout: QueryLayout::Plain,
        tie_word_embeddings: true,
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151_936,
        resident_pin_sha256: None,
        recurrent_shutter_sha256: None,
        mounted_banks_sha256: None,
        eos_token_ids: vec![151_645, 151_643],
        capabilities: BTreeSet::from(["generate_raw_tokens".into(), "inspect_bf16_forward".into()]),
    };

    let expected_prov = RuntimeProvenance {
        requested_model: dir.path().display().to_string(),
        resolved_model_family: Some("Qwen/Qwen3-0.6B-Base".parse().unwrap()),
        ..Default::default()
    };
    verify_measured_worker_hello(&hello, &expected_prov, Some(dir.path())).unwrap();

    // Alias `measured_witness` deserializes cleanly into `RuntimeProvenance.measured_hello`:
    let aliased_json = serde_json::json!({
        "requested_model": "qwen3-0.6b-base",
        "measured_witness": hello,
    });
    let parsed_prov: RuntimeProvenance = serde_json::from_value(aliased_json).unwrap();
    assert_eq!(parsed_prov.measured_hello.as_ref(), Some(&hello));
    let provenance = RuntimeProvenance {
        requested_model: "4b".into(),
        resolved_model_path: Some("/cache/models--Qwen--Qwen3.5-2B/snapshots/rev".into()),
        ..parsed_prov
    };
    let measured = Some("qwen3-0.6b-base".parse().unwrap());
    assert_eq!(provenance.model_family(), measured);
    assert_eq!(provenance.protocol_family(), measured);
    let custom = RuntimeProvenance {
        resolved_model_family: Some("acme/custom".parse().unwrap()),
        ..provenance
    };
    assert_eq!(custom.model_family(), Some("acme/custom".parse().unwrap()));
    assert_eq!(custom.protocol_family(), measured);

    // Wrong norm convention, wrong tie_word_embeddings, or stale config SHA-256 fails closed:
    let mut bad_norm = hello.clone();
    bad_norm.rmsnorm_convention = RmsNormWeightConvention::OnePlusOffset;
    assert!(verify_measured_worker_hello(&bad_norm, &expected_prov, Some(dir.path())).is_err());

    let mut bad_tie = hello.clone();
    bad_tie.tie_word_embeddings = false;
    assert!(verify_measured_worker_hello(&bad_tie, &expected_prov, Some(dir.path())).is_err());

    let mut stale_sha = hello.clone();
    stale_sha.config_sha256 = "f".repeat(64);
    assert!(verify_measured_worker_hello(&stale_sha, &expected_prov, Some(dir.path())).is_err());

    // 4. W1A regressions: HF snapshot paths & config `_name_or_path` with invalid cross-family Qwen
    //    scales (`Qwen3-0.8B`), unprefixed Qwen3-only scales (`0.6b-base`, `8b-base`), Windows `\`
    //    snapshot separators, and fail-closed `verify_measured_worker_hello` on invalid family / corrupt config:
    for bad_input in [
        "/cache/models--Qwen--Qwen3-0.8B/snapshots/0123456789abcdef0123456789abcdef01234567",
        r"C:\cache\models--Qwen--Qwen3-0.8B\snapshots\0123456789abcdef0123456789abcdef01234567",
        "/cache/models--Qwen--Qwen3.5-0.6B-Base/snapshots/abc",
        "0.6b-base",
        "8b-base",
        "32b",
    ] {
        let err = resolve_model_family(bad_input, None).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<ModelIdentityError>(),
                Some(ModelIdentityError::InvalidModelFamily(_))
            ),
            "expected InvalidModelFamily for {bad_input:?}, got {err:?}"
        );
    }
    assert_eq!(
        resolve_model_family(
            r"C:\cache\models--Qwen--Qwen3.5-0.8B-Base\snapshots\abcdef",
            None
        )
        .unwrap(),
        Some("Qwen/Qwen3.5-0.8B-Base".parse().unwrap())
    );

    let bad_cfg_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        bad_cfg_dir.path().join("config.json"),
        r#"{"_name_or_path":"/cache/models--Qwen--Qwen3-0.8B/snapshots/abc"}"#,
    )
    .unwrap();
    let cfg_err = resolve_model_family(bad_cfg_dir.path().to_str().unwrap(), None).unwrap_err();
    assert!(matches!(
        cfg_err.downcast_ref::<ModelIdentityError>(),
        Some(ModelIdentityError::InvalidModelFamily(_))
    ));

    // `verify_measured_worker_hello` must reject `Qwen/Qwen3-0.8B` even under `model_mismatch_override`:
    let mut bad_fam_hello = hello.clone();
    bad_fam_hello.canonical_model_family = "Qwen/Qwen3-0.8B".into();
    let override_prov = RuntimeProvenance {
        model_mismatch_override: true,
        ..expected_prov.clone()
    };
    assert!(verify_measured_worker_hello(&bad_fam_hello, &override_prov, None).is_err());

    // `CustomRepo` measured_hello must check `head_dim` / `num_attention_heads` / `vocab_size` against local `config.json`:
    let mut custom_hello = hello.clone();
    custom_hello.canonical_model_family = "acme/qwen3-06b-custom".into();
    custom_hello.head_dim = 64;
    let custom_prov = RuntimeProvenance {
        requested_model: dir.path().display().to_string(),
        resolved_model_family: Some("acme/qwen3-06b-custom".parse().unwrap()),
        ..Default::default()
    };
    assert!(verify_measured_worker_hello(&custom_hello, &custom_prov, Some(dir.path())).is_err());

    // Corrupt / missing-`model_type` `config.json` fails closed in `verify_measured_worker_hello`:
    let missing_mt_dir = tempfile::tempdir().unwrap();
    let no_mt_cfg = r#"{"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"head_dim":128,"vocab_size":151936}"#;
    std::fs::write(missing_mt_dir.path().join("config.json"), no_mt_cfg).unwrap();
    std::fs::write(missing_mt_dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    let (no_mt_sha, no_mt_tok_sha) =
        compute_raw_config_and_tokenizer_digests(missing_mt_dir.path()).unwrap();
    let mut custom_no_mt_hello = hello;
    custom_no_mt_hello.canonical_model_family = "acme/qwen3-06b-custom".into();
    custom_no_mt_hello.config_sha256 = no_mt_sha;
    custom_no_mt_hello.tokenizer_sha256 = no_mt_tok_sha;
    assert!(verify_measured_worker_hello(
        &custom_no_mt_hello,
        &custom_prov,
        Some(missing_mt_dir.path())
    )
    .is_err());
}
