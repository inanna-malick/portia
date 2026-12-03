use super::write_test_capture_json;
use portia_compiler::cartridge_compile::{
    realize_native_leaves, verify_wire_cartridge_bisimulation, CaptureSource, CaptureStatus,
    CompileCartridgeInputSpec, CompileSessionMutability, MountTarget, ObligationSource,
    PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy, TensorPipeCaptureResponse,
    DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
use crate::*;
use portia_compiler::wire::{ResidualSource, WireCartridgeManifestJson, TOTAL_RESERVED_SLOTS};
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy};
use portia_sql::{DbTarget, SqlxMultiDbBackend};

const TOKENIZER: &[u8] =
    include_bytes!("../../../../../cartridges/portia-sql/tests/fixtures/sql_recipe_tokenizer.json");

const DENSE_4B: &str = r#"{"_name_or_path":"Qwen/Qwen3.5-4B-Base","model_type":"qwen3_5","text_config":{"hidden_size":2560,"num_hidden_layers":32,"intermediate_size":9216}}"#;

// Keep alias resolution and checkpoint lowering offline under deterministic, contiguous vocabularies.
fn fixture_checkpoint(dir: &std::path::Path, family: &str, width: usize, layers: usize, intermediate: usize) {
    let schedule: Vec<_> = (0..layers).map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" }).collect();
    let query_heads = if width.is_multiple_of(8) { 8 } else { 1 };
    let cfg=serde_json::json!({"_name_or_path":family,"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","dtype":"bfloat16","hidden_size":width,"num_attention_heads":query_heads,"num_key_value_heads":1,"head_dim":width/query_heads,"num_hidden_layers":layers,"intermediate_size":intermediate,"layer_types":schedule}});
    std::fs::write(dir.join("config.json"),cfg.to_string()).unwrap();
    // A valid empty safetensors file binds this offline fixture's weight metadata.
    std::fs::write(dir.join("model.safetensors"), [8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}', 32, 32, 32, 32, 32, 32]).unwrap();
    std::fs::write(dir.join("tokenizer.json"),TOKENIZER).unwrap();
}

fn run_compile(out: &std::path::Path, flags: &[&str]) -> anyhow::Result<()> {
    use clap::Parser;
    use std::ffi::OsStr;
    let cli = Cli::try_parse_from(
        ["portia-cli", "compile", "--out-json"]
            .into_iter()
            .map(OsStr::new)
            .chain([out.as_os_str()])
            .chain(flags.iter().map(OsStr::new)),
    )?;
    let Commands::Compile(args) = cli.command else {
        unreachable!()
    };
    let mut args = args;
    let fixture = tempfile::tempdir()?;
    if let Some(model) = &args.model {
        if !std::path::Path::new(model).exists() && args.tokenizer.is_none() {
            if let Ok(portia_core::ModelFamily::Qwen3_5 { .. }) = portia_core::ModelFamily::parse_flexible(model) {
                let family = portia_core::ModelFamily::parse_flexible(model)?.canonical_id();
                let geometry = portia_rpc::resolve_qwen_scale_band(&family).unwrap().geometry();
                fixture_checkpoint(fixture.path(), &family, geometry.hidden_dim, geometry.num_layers, geometry.base_intermediate_size);
                args.tokenizer = Some(fixture.path().join("tokenizer.json"));
            }
        }
    }
    crate::cli_commands::compile_subcommand(&args)
}

#[test]
fn compile_standalone_sql_plans_from_catalog() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("plans/out.json");
    for (model, dim, layer) in [
        ("0.8b-base", 1024, 22),
        ("2b-base", 2048, 22),
        ("Qwen/Qwen3.5-4B-Base", 2560, 30),
        ("9b-base", 4096, 30),
        ("Qwen/Qwen3.5-0.8B", 1024, 22),
    ] {
        run_compile(&out, &["--emit-circuit-plan", "--model", model]).unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!(json["domain_spec"]["d_model"], dim);
        assert_eq!(json["domain_spec"]["target_layer"], layer);
        let framing = if model == "Qwen/Qwen3.5-0.8B" { "post_think_direct" } else { "pre_think_with_plan" };
        assert_eq!(json["domain_spec"]["turn_framing"]["kind"], framing);
        let abstain = json["domain_spec"]["shared_induction_ledges"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ledge| ledge["name"] == "payload_abstain_refusal_step0")
            .unwrap();
        let vocab: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        let vocab = &vocab["model"]["vocab"];
        assert_eq!(abstain["promote_token_id"], vocab["The"]);
        assert_eq!(abstain["suppress_token_ids"], serde_json::json!([vocab["SELECT"],vocab["UPDATE"],vocab["INSERT"],vocab["DELETE"]]));
        assert!(json["domain_spec"]["payload_diodes"]["result_array_open_diode"].is_object());
        let plan: portia_sql::recipes::LoweredSqlCircuitPlan =
            serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(plan).unwrap(), json);
    }
}

#[test]
fn standalone_local_snapshot_and_catalog_plans_match() {
    let dir = tempfile::tempdir().unwrap();
    let snapshot = dir.path().to_str().unwrap();
    let out = dir.path().join("plan.json");
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-4B-Base", 2560, 32, 9216);
    let mut dense: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap();
    dense["text_config"]["model_type"] = "qwen3_5_text".into();
    std::fs::write(dir.path().join("config.json"), dense.to_string()).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER).unwrap();
    run_compile(&out, &["--emit-circuit-plan", "--model", snapshot]).unwrap();
    let local = std::fs::read(&out).unwrap();
    run_compile(&out, &["--emit-circuit-plan", "--model", "4b-base"]).unwrap();
    assert_eq!(local, std::fs::read(&out).unwrap());
}

#[test]
fn standalone_post_checkpoint_uses_the_family_turn_framing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_str().unwrap();
    let out = dir.path().join("plan.json");
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-0.8B", 1024, 24, 3584);
    run_compile(&out, &["--emit-circuit-plan", "--model", path]).unwrap();
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(json["domain_spec"]["turn_framing"]["kind"], "post_think_direct");
    assert_eq!(json["domain_spec"]["d_model"], 1024);

    let dense = serde_json::json!({"_name_or_path":"Qwen/Qwen3-0.6B","model_type":"qwen3","dtype":"bfloat16","hidden_size":32,"num_hidden_layers":3,"intermediate_size":64});
    std::fs::write(dir.path().join("config.json"), dense.to_string()).unwrap();
    run_compile(&out, &["--emit-circuit-plan", "--model", path]).unwrap();
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(json["domain_spec"]["turn_framing"]["kind"], "post_think_direct");
}

#[test]
fn standalone_invalid_snapshot_does_not_replace_plan() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("plan.json");
    std::fs::write(&out, b"keep").unwrap();
    let label = serde_json::json!({"_name_or_path":"Qwen/Qwen3.5-4B-Base"});
    let mut mismatch = label.clone();
    mismatch["model_type"] = "qwen3_5".into();
    mismatch["text_config"] =
        serde_json::json!({"hidden_size":2048,"num_hidden_layers":24,"intermediate_size":6144});
    let moe = |kind: &str| serde_json::from_str(&DENSE_4B.replace("qwen3_5", kind)).unwrap();
    let mut contradictory: serde_json::Value = serde_json::from_str(DENSE_4B).unwrap();
    contradictory["text_config"]["model_type"] = "qwen3_5_moe_text".into();
    let mut malformed = contradictory.clone();
    malformed["text_config"]["model_type"] = serde_json::Value::Null;
    for (config, reason) in [
        (label, "model_type"),
        (mismatch, "geometry"),
        (moe("qwen3_5_moe"), "qwen3_5_moe"),
        (moe("qwen3_5_moe_text"), "qwen3_5_moe_text"),
        (contradictory, "qwen3_5_moe_text"),
        (malformed, "text_config.model_type"),
    ] {
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let err = run_compile(
            &out,
            &[
                "--emit-circuit-plan",
                "--model",
                dir.path().to_str().unwrap(),
            ],
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    }
}

#[test]
fn standalone_plan_never_replaces_a_snapshot_input_or_an_alias() {
    use std::{fs, os::unix::fs::symlink};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let snapshot = root.join("snapshot");
    fs::create_dir(&snapshot).unwrap();
    fixture_checkpoint(&snapshot, "Qwen/Qwen3.5-4B-Base", 2560, 32, 9216);
    fs::rename(snapshot.join("config.json"), root.join("config-blob")).unwrap();
    symlink("../config-blob", snapshot.join("config.json")).unwrap();
    fs::write(snapshot.join("tokenizer.json"), TOKENIZER).unwrap();
    let flags = ["--emit-circuit-plan", "--model", snapshot.to_str().unwrap()];
    run_compile(&root.join("plan.json"), &flags).unwrap();
    let provenance = snapshot.join("portia_model_provenance.json");
    assert!(run_compile(&provenance, &flags)
        .unwrap_err()
        .to_string()
        .contains("different --out-json"));
    assert!(!provenance.exists());
    fs::write(&provenance, r#"{"model_family":"Qwen/Qwen3.5-4B-Base"}"#).unwrap();
    fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
    for name in [
        "config.json",
        "portia_model_provenance.json",
        "tokenizer.json",
    ] {
        let input = snapshot.join(name);
        let bytes = fs::read(&input).unwrap();
        let hard = root.join(format!("hard-{name}"));
        let link = root.join(format!("link-{name}"));
        fs::hard_link(input.canonicalize().unwrap(), &hard).unwrap();
        symlink(&input, &link).unwrap();
        for dest in [&input, &hard, &link] {
            let err = run_compile(dest, &flags).unwrap_err();
            assert!(err.to_string().contains("different --out-json"), "{err:#}");
            assert_eq!(fs::read(dest).unwrap(), bytes);
        }
        assert_eq!(fs::read(&input).unwrap(), bytes);
        assert!(link.is_symlink());
    }
    let explicit = root.join("external-tokenizer");
    fs::write(&explicit, b"{}").unwrap();
    let mut explicit_flags = flags.to_vec();
    explicit_flags.extend(["--tokenizer", explicit.to_str().unwrap()]);
    assert!(run_compile(&explicit, &explicit_flags)
        .unwrap_err()
        .to_string()
        .contains("different --out-json"));
    assert_eq!(fs::read(explicit).unwrap(), b"{}");
}

#[test]
fn standalone_plan_replacement_keeps_old_readers_and_exact_json_bytes() {
    use std::{fs, io::Read};
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("plan.json");
    let flags = ["--emit-circuit-plan", "--model", "4b-base"];
    fs::write(&out, b"previous plan").unwrap();
    let mut reader = fs::File::open(&out).unwrap();
    run_compile(&out, &flags).unwrap();
    let mut previous = Vec::new();
    reader.read_to_end(&mut previous).unwrap();
    assert_eq!(previous, b"previous plan");
    let published = fs::read(&out).unwrap();
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan =
        serde_json::from_slice(&published).unwrap();
    assert_eq!(published, serde_json::to_vec_pretty(&plan).unwrap());
    let not_a_file = dir.path().join("directory");
    fs::create_dir(&not_a_file).unwrap();
    assert!(crate::write_json_bytes_atomic(&not_a_file, b"new").is_err());
    assert!(not_a_file.is_dir());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn compile_without_capture_requires_both_flags_and_supported_model() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.json");
    for (flags, missing) in [
        (&[][..], "--input-json"),
        (&["--emit-circuit-plan"], "--input-json"),
        (&["--model", "4b-base"], "--emit-circuit-plan"),
    ] {
        let err = run_compile(&out, flags).unwrap_err();
        assert!(err.to_string().contains(missing), "{err}");
    }
    assert!(
        run_compile(&out, &["--emit-circuit-plan", "--model", "different/unknown"])
            .unwrap_err()
            .to_string()
            .contains("unsupported --model")
    );
    assert!(!out.exists());
}

#[test]
fn compile_plan_from_capture_preserves_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let capture = dir.path().join("capture.json");
    let out = dir.path().join("out.json");
    let expected = dir.path().join("expected.json");
    let capture_path = capture.to_str().unwrap();
    let flags = ["--input-json", capture_path, "--emit-circuit-plan"];
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-4B-Base", 2, 8, 16);
    let mut header = serde_json::json!({"activations":{"6":[[0.25, 0.5]]}});
    for family in [None, Some("Qwen/Qwen3.5-4B-Base")] {
        if let Some(family) = family {
            header["model_family"] = family.into();
        }
        std::fs::write(&capture, header.to_string()).unwrap();
        portia_sql::recipes::emit_sql_circuit_plan_from_capture_json(&capture, &expected).unwrap();
        let baseline = std::fs::read(&expected).unwrap();
        run_compile(&out, &flags).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), baseline);
    }
}

#[test]
fn capture_plan_preserves_explicit_tokenizer_and_its_aliases() {
    use std::{fs, os::unix::fs::symlink};
    let dir = tempfile::tempdir().unwrap();
    let capture = dir.path().join("capture.json");
    fs::write(&capture, r#"{"activations":{"6":[[0.25,0.5]]}}"#).unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-0.8B-Base", 2, 8, 16);
    let original = TOKENIZER;
    fs::write(&tokenizer, original).unwrap();
    let hard = dir.path().join("hard.json");
    let link = dir.path().join("link.json");
    fs::hard_link(&tokenizer, &hard).unwrap();
    symlink(&tokenizer, &link).unwrap();
    let flags = [
        "--emit-circuit-plan",
        "--input-json",
        capture.to_str().unwrap(),
        "--tokenizer",
        tokenizer.to_str().unwrap(),
    ];
    run_compile(&dir.path().join("plan.json"), &flags).unwrap();
    for out in [&tokenizer, &hard, &link] {
        let err = run_compile(out, &flags).unwrap_err();
        assert!(err.to_string().contains("different --out-json"), "{err:#}");
        assert_eq!(fs::read(&tokenizer).unwrap(), original);
        assert_eq!(fs::read(out).unwrap(), original);
    }
    let decoder = dir.path().join("tokenizer_config.json");
    assert!(run_compile(&decoder, &flags).is_err());
    assert!(!decoder.exists());
    fs::write(&decoder, "{}").unwrap();
    let alias = dir.path().join("decoder-alias.json");
    fs::hard_link(&decoder, &alias).unwrap();
    for out in [&decoder, &alias] {
        assert!(run_compile(out, &flags).is_err());
        assert_eq!(fs::read(out).unwrap(), b"{}");
    }
}

#[test]
fn capture_publication_protects_each_input_alias_and_existing_readers() {
    use std::{fs, io::Read, os::unix::fs::symlink};
    let dir = tempfile::tempdir().unwrap();
    let capture = dir.path().join("capture.json");
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-0.8B-Base", 2, 8, 16);
    let bytes = br#"{"activations":{"6":[[0.25,0.5]]}}"#;
    fs::write(&capture, bytes).unwrap();
    let hard = dir.path().join("hard.json");
    let link = dir.path().join("link.json");
    fs::hard_link(&capture, &hard).unwrap();
    symlink(&capture, &link).unwrap();
    let flags = [
        "--input-json",
        capture.to_str().unwrap(),
        "--emit-circuit-plan",
    ];
    for alias in [&capture, &hard, &link] {
        let error = run_compile(alias, &flags).unwrap_err();
        assert!(error.to_string().contains("aliases input"), "{error:#}");
        assert!(
            portia_sql::recipes::emit_sql_circuit_plan_from_capture_json(&capture, alias).is_err()
        );
        assert_eq!(fs::read(alias).unwrap(), bytes);
    }
    assert!(link.is_symlink());

    let out = dir.path().join("plan.json");
    fs::write(&out, b"previous").unwrap();
    let mut existing = fs::File::open(&out).unwrap();
    run_compile(&out, &flags).unwrap();
    let mut previous = String::new();
    existing.read_to_string(&mut previous).unwrap();
    assert_eq!(previous, "previous");
    let (plan, _) = portia_sql::recipes::sql_circuit_plan_from_capture_json(&capture, None, portia_sql::recipes::CaptureRecipeSelection::Recorded).unwrap();
    assert_eq!(
        fs::read(out).unwrap(),
        serde_json::to_vec_pretty(&plan).unwrap()
    );
}

#[test]
fn capture_export_preserves_the_recorded_router_selection() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let capture = dir.path().join("capture.json");
    let out = dir.path().join("plan.json");
    run_compile(&out, &["--emit-circuit-plan", "--model", "2b-base"]).unwrap();
    let mut recorded: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-2B-Base", 2048, 24, 6144);
    // Worker precision is independent of BF16 checkpoint storage. Replayed CPU captures ran FP32.
    recorded["topology"]["compatibility"]["compute_dtype"] = "float32".into();
    let selection = "exit_speaker_boost_rules";
    let defaults = recorded["domain_spec"]["orient_router"][selection].clone();
    for selection in [serde_json::json!([]), serde_json::json!(["R0_chitchat_ask"])] {
        recorded["domain_spec"]["orient_router"]["exit_speaker_boost_rules"] = selection;
        fs::write(&capture, serde_json::json!({"lowered_circuit_plan": recorded}).to_string()).unwrap();
        run_compile(&out, &["--input-json", capture.to_str().unwrap(), "--emit-circuit-plan"]).unwrap();
        let emitted: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(emitted, recorded);
    }
    let flags = ["--input-json", capture.to_str().unwrap(), "--emit-circuit-plan", "--refresh-sql-recipe"];
    assert!(run_compile(&out, &flags).is_err(), "recipe refresh requires a measured site");
    let layer = recorded["domain_spec"]["target_layer"].as_u64().unwrap();
    let mut measured = serde_json::json!({"lowered_circuit_plan":recorded, "model_family":"Qwen/Qwen3.5-2B-Base"});
    measured["activations"][layer.to_string()] = serde_json::json!([vec![0.0; 2048]]);
    if let Some(aux) = recorded["domain_spec"]["aux_layer"].as_u64() {
        fs::write(&capture, measured.to_string()).unwrap();
        assert!(run_compile(&out, &flags).is_err(), "every requested auxiliary site needs measured rows");
        measured["activations"][aux.to_string()] = serde_json::json!([vec![0.0; 2048], vec![0.0;2048]]);
        fs::write(&capture, measured.to_string()).unwrap();
        assert!(run_compile(&out, &flags).is_err(), "mismatched target/aux physical row counts");
        measured["activations"][aux.to_string()] = serde_json::json!([vec![0.0; 2048]]);
    }
    fs::write(&capture, measured.to_string()).unwrap();
    run_compile(&out, &flags).unwrap();
    let fresh: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(fresh["domain_spec"]["orient_router"][selection], defaults);
    assert_eq!(fresh["topology"], recorded["topology"]);
    recorded["domain_spec"]["orient_router"].as_object_mut().unwrap().remove(selection);
    fs::write(&capture, serde_json::json!({"lowered_circuit_plan": recorded}).to_string()).unwrap();
    assert!(run_compile(&out, &["--input-json", capture.to_str().unwrap(), "--emit-circuit-plan"]).is_err());
}

#[test]
fn tokenizer_mismatches_leave_the_prior_export_intact() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("plan.json");
    let tokenizer = dir.path().join("tokenizer.json");
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-0.8B-Base", 1024, 24, DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE);
    let flags = [
        "--emit-circuit-plan",
        "--model",
        "0.8b-base",
        "--tokenizer",
        tokenizer.to_str().unwrap(),
    ];
    fs::write(&tokenizer, TOKENIZER).unwrap();
    run_compile(&out, &flags).unwrap();
    let previous = fs::read(&out).unwrap();
    // Mutate one active step-zero ledge, text starter and sentence boundary respectively.
    for piece in [" Hold", " Ins", " \n"] {
        let mut spec: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        let vocab = spec["model"]["vocab"].as_object_mut().unwrap();
        let id = vocab.remove(piece).unwrap();
        vocab.insert("wrong".into(), id);
        for token in spec["added_tokens"].as_array_mut().unwrap() {
            if token["content"] == piece { token["content"] = "wrong".into(); }
        }
        fs::write(&tokenizer, spec.to_string()).unwrap();
        let error = run_compile(&out, &flags).unwrap_err();
        assert!(format!("{error:#}").contains("tokenizer.json"), "{error:#}");
        assert_eq!(fs::read(&out).unwrap(), previous);
    }
    fs::write(&tokenizer, b"{}").unwrap();
    assert!(run_compile(&out, &flags).is_err());
    assert_eq!(fs::read(&out).unwrap(), previous);
}

#[test]
fn compile_rejects_model_with_capture_before_opening_files() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("plan.json");
    let missing = dir.path().join("missing.json");
    let mut flags = vec!["--model", "4b-base", "--input-json", missing.to_str().unwrap()];
    for emit in [false, true] {
        if emit {
            flags.push("--emit-circuit-plan");
        }
        let err = run_compile(&out, &flags).unwrap_err().downcast::<clap::Error>().unwrap();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }
    assert!(!out.exists());
}

#[cfg(unix)]
#[test]
fn compile_rejects_non_utf8_out_json_before_writing() {
    use std::{ffi::OsString, os::unix::ffi::OsStringExt};
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join(OsString::from_vec(b"plan-\xff.json".to_vec()));
    let err = run_compile(&out, &["--emit-circuit-plan", "--model", "4b-base"])
        .unwrap_err().downcast::<clap::Error>().unwrap();
    assert_eq!(err.kind(), clap::error::ErrorKind::InvalidUtf8);
    assert!(!out.exists());
}

#[test]
fn native_realization_preserves_original_plan_capture_sha256() {
    use portia_compiler::cartridge_compile::compute_canonical_capture_sha256;
    use portia_sql::recipes::{
        elaborate_sql_scale_circuit_plan, validate_sql_plan, SqlRecipeSnapshot,
    };

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("capture.json");
    write_test_capture_json(&input);
    let mut capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    // The three-layer checkpoint authors an ordinary router without measured motor duties.
    fixture_checkpoint(dir.path(), "Qwen/Qwen3.5-0.8B-Base", 16, 3, 32);
    let checkpoint = SqlRecipeSnapshot::open(dir.path(), Some("Qwen/Qwen3.5-0.8B-Base")).unwrap();
    let plan = elaborate_sql_scale_circuit_plan(&checkpoint.tokenizer, &checkpoint.topology, (&checkpoint.config).into(), None, 2, None, portia_sql::recipes::resolve_recipe_wire_style(Some("Qwen/Qwen3.5-0.8B-Base"))).unwrap();
    let mut wire = serde_json::to_value(plan).unwrap();
    wire["domain_spec"]["aux_layer"] = serde_json::Value::Null;
    wire["domain_spec"]["width_scale"] = serde_json::json!(1);
    capture["lowered_circuit_plan"] = wire;
    let bytes = serde_json::to_vec(&capture).unwrap();
    let expected =
        compute_canonical_capture_sha256(&mut serde_json::from_slice(&bytes).unwrap()).unwrap();
    std::fs::write(&input, bytes).unwrap();

    let policy = TargetReadoutPolicy::AllowSyntheticFixtures;
    let (candidate, _) =
        realize_native_leaves(&input, CompileSessionMutability::ReadWrite, policy, validate_sql_plan)
            .unwrap();
    assert_eq!(
        candidate.header.unwrap().capture_sha256.as_deref(),
        Some(expected.as_str())
    );
    capture["lowered_circuit_plan"] = serde_json::json!({"unrecognized": true});
    std::fs::write(&input, serde_json::to_vec(&capture).unwrap()).unwrap();
    let err = realize_native_leaves(
        &input,
        CompileSessionMutability::ReadWrite,
        policy,
        validate_sql_plan,
    )
    .expect_err("the current domain plan must pass validation before realization");
    assert!(format!("{err:#}").contains("invalid lowered_circuit_plan"));
}

#[test]
fn native_leaves_realize_a_verified_tensor_pipe_candidate() {
    let in_file = tempfile::NamedTempFile::new().unwrap();
    write_test_capture_json(in_file.path());

    // Production geometry gate (`TargetReadoutPolicy::ProductionCheckpointOnly`) must reject synthetic captures:
    let prod_gate_err = realize_native_leaves(
        in_file.path(),
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
    .expect_err(
        "synthetic capture must be rejected when allow_synthetic_fixture_targets is false",
    );
    assert!(prod_gate_err.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    let (cartridge, prov) = realize_native_leaves(
        in_file.path(),
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap();

    cartridge.verify_schema_integrity().unwrap();
    assert!(prov.bisim.bisimulation_holds());
    assert!(
        prov.bisim.min_positive_gate_pre_silu > 2.0,
        "expected min_positive_gate_pre_silu > 2.0, got {}",
        prov.bisim.min_positive_gate_pre_silu
    );
    assert!(
        prov.bisim.max_negative_gate_pre_silu < -5.0,
        "expected max_negative_gate_pre_silu < -5.0, got {}",
        prov.bisim.max_negative_gate_pre_silu
    );
    assert!(
        prov.bisim.min_positive_chordal_cosine > 0.5,
        "expected min_positive_chordal_cosine > 0.5, got {}",
        prov.bisim.min_positive_chordal_cosine
    );
    assert!(
        prov.bisim.max_negative_swiglu_leak_l2 < 0.05,
        "expected max_negative_swiglu_leak_l2 < 0.05, got {}",
        prov.bisim.max_negative_swiglu_leak_l2
    );
    assert_eq!(
        prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_eq!(prov.active_modes.len(), 6);
    assert_eq!(prov.capture_source, CaptureSource::InputJson);
    assert_eq!(prov.obligation_source, ObligationSource::Explicit);
    assert_eq!(prov.hidden_dim, 16);
    let header = cartridge.header.as_ref().unwrap();
    assert_eq!(header.model_family, "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(
        cartridge.base_intermediate_size,
        DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE
    );
    assert_eq!(cartridge.widened_slots, TOTAL_RESERVED_SLOTS);
    assert!(cartridge
        .banks
        .contains_key(&portia_core::WireBankKey(CartridgeBank::OrientTrunk)));
    assert!(
        !cartridge.banks.contains_key(&portia_core::WireBankKey(
            CartridgeBank::ModePayload(Mode::Read)
        )),
        "ModePayload obligations must not be synthesized when payload_target_vectors is None"
    );

    // Verify read-only specialization on a real SQLite DB drops `Mode::Write` while keeping `Mode::Probe` & `Mode::Read`:
    let tmp_db = tempfile::NamedTempFile::new().unwrap();
    {
        let db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(tmp_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        db.execute_raw_setup(
            "CREATE TABLE incidents (id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL, status TEXT NOT NULL);",
        )
        .unwrap();
    }
    crate::compile::validate_target_database(Some(tmp_db.path())).unwrap();
    let (ro_cartridge, ro_prov) = realize_native_leaves(
        in_file.path(),
        CompileSessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap();
    assert!(ro_prov.read_only);
    assert!(ro_prov.active_modes.contains(&Mode::Probe));
    assert!(ro_prov.active_modes.contains(&Mode::Read));
    assert!(!ro_prov.active_modes.contains(&Mode::Write));
    assert!(ro_prov.bisim.bisimulation_holds());
    assert!(ro_prov.bisim.min_positive_gate_pre_silu > 2.0);
    assert!(ro_prov.bisim.max_negative_gate_pre_silu < -5.0);
    assert!(ro_prov.bisim.min_positive_chordal_cosine > 0.5);
    assert!(ro_prov.bisim.max_negative_swiglu_leak_l2 < 0.05);
    assert_eq!(
        ro_prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_ne!(ro_cartridge.banks, cartridge.banks);

    let encoded = ro_cartridge.to_json_compact().unwrap();
    let decoded: WireCartridgeManifestJson = serde_json::from_str(&encoded).unwrap();
    decoded.verify_schema_integrity().unwrap();
    assert_eq!(decoded.widened_slots, ro_cartridge.widened_slots);
    assert_eq!(decoded.banks, ro_cartridge.banks);

    // Falsification test: zeroing `w_down` or negating `w_down` on a compiled cartridge must
    // be rejected by `verify_wire_cartridge_bisimulation`!
    let test_activations = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        vec![
            vec![2.0, 2.2, -0.8, 0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, 2.2, -0.8, -0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -2.2, 1.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )]);
    let test_residuals = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        test_activations[&LayerIndex::new(22)]
            .iter()
            .map(|r| r.iter().map(|&v| v * 4.0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
    )]);
    let test_capture = TensorPipeCaptureResponse::new(test_activations.clone())
        .with_residuals(test_residuals.clone());
    let test_obs = vec![PipeSlotObligationSpec {
        organ: None,
        readout_contrast: None,
        obligation_id: "falsify_w_down_test".to_string(),
        mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
        expected_mode: None,
        layer: portia_core::LayerIndex::new(22),
        slots: SlotRange::pair(0),
        positive_prompt_indices: vec![0, 1],
        negative_prompt_indices: vec![2],
        background_prompt_indices: vec![3],
        v_target: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        theta_rad: 0.65,
        gate_target: 3.4,
        gate_neg_target: -8.0,
    }];
    let falsify_in_file = tempfile::NamedTempFile::new().unwrap();

    let falsify_spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: test_activations,
        residuals: Some(test_residuals),
        obligations: Some(test_obs.clone()),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: Some(DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE),
        widened_slots: Some(TOTAL_RESERVED_SLOTS),
        allow_synthetic_fixture_targets: true,
        ..CompileCartridgeInputSpec::default()
    };
    std::fs::write(
        falsify_in_file.path(),
        serde_json::to_string_pretty(&falsify_spec).unwrap(),
    )
    .unwrap();
    let (valid_cart, _) = realize_native_leaves(
        falsify_in_file.path(),
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap();
    let valid_summary =
        verify_wire_cartridge_bisimulation(&valid_cart, &test_capture, &test_obs).unwrap();
    assert!(valid_summary.bisimulation_holds());
    assert!(valid_summary.min_positive_chordal_cosine > 0.8);
    assert!(valid_summary.max_negative_swiglu_leak_l2 < 0.05);

    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    let mut zeroed_w_down_cart = valid_cart.clone();
    for down_pair in &mut zeroed_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = 0.0;
        down_pair[1] = 0.0;
    }
    let zeroed_err =
        verify_wire_cartridge_bisimulation(&zeroed_w_down_cart, &test_capture, &test_obs)
            .unwrap_err();
    assert!(zeroed_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    let mut negated_w_down_cart = valid_cart.clone();
    for down_pair in &mut negated_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    let negated_err =
        verify_wire_cartridge_bisimulation(&negated_w_down_cart, &test_capture, &test_obs)
            .unwrap_err();
    assert!(negated_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    let mut cancelling_cart = valid_cart;
    let mut cancel_entry = cancelling_cart.banks[&orient_key][&LayerIndex::new(22)][0].clone();
    cancel_entry.slot_lo = 3598;
    cancel_entry.slot_hi = 3600;
    for down_pair in &mut cancel_entry.w_down {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    cancelling_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()
        .push(cancel_entry);
    let cancel_err =
        verify_wire_cartridge_bisimulation(&cancelling_cart, &test_capture, &test_obs);
    assert!(
        cancel_err.is_err(),
        "expected verify_wire_cartridge_bisimulation to reject cancelling entry in same bank/layer"
    );
}

#[test]
fn category_compile_preserves_signed_microturns_and_every_physical_leaf() {
    use portia_compiler::ir::lowered_plan::{
        bind_and_verify_activation_sidecar, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    };
    use portia_compiler::ir::{Circuit, Locus, Organ, WireLeaf};
    use portia_compiler::numerics::{
        activation_sidecar::write_f64_row_matrices_sidecar, sod::ChordalAngleRad,
    };
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let side = temp.path().join("capture.safetensors");
    let axis = |i: usize, x: f64| {
        let mut v = vec![0.; 8];
        v[i] = x;
        v
    };
    let on = vec![axis(0, 5.)];
    let off = vec![axis(1, 5.)];
    let residual = vec![axis(3, 20.)];
    let mut deficient = axis(0, 1.);
    deficient[2] = 1.;
    let mut clear = deficient.clone();
    clear[1] = 1.5;
    let choices = vec![deficient, clear];
    let pivot_res = vec![axis(3, 20.); 2];
    let next = vec![axis(0, 1.)];
    let tensors = std::collections::BTreeMap::from([
        ("rotate.on".into(), on.as_slice()),
        ("rotate.off".into(), off.as_slice()),
        ("rotate.res".into(), residual.as_slice()),
        ("pivot.on".into(), choices.as_slice()),
        ("pivot.off".into(), next.as_slice()),
        ("pivot.res".into(), pivot_res.as_slice()),
    ]);
    write_f64_row_matrices_sidecar(&side, &tensors).unwrap();
    let (mut binding, _) = bind_and_verify_activation_sidecar(&side, None, None).unwrap();
    binding.sidecar_rel_path = "capture.safetensors".into();
    let input = temp.path().join("case.json");
    let output = temp.path().join("out.json");
    let mut spec = json!({
        "schema_version":CIRCUIT_PLAN_V2_SCHEMA_VERSION, "placement":{"placement_kind":"static_hf_safetensors","static_mode":{"static_mode":"widened_mlp","widened_slots":2}},
        "domain_spec":{"domain":"domain_independent"},
        "model_family":"Qwen/Qwen3-0.6B-Base","base_intermediate_size":8,
        "activations_safetensors":"capture.safetensors","sidecar_bindings":[binding],
        "slot_obligations":[
            {"obligation_id":"reader","layer_idx":0,"physical_capture":{"on_cursor_pre_mlp":"rotate.on","off_cursor_pre_mlp":"rotate.off","pivot_residuals":"rotate.res","captured_after_layers":[]}},
            {"obligation_id":"pivot","layer_idx":1,"physical_capture":{"on_cursor_pre_mlp":"pivot.on","off_cursor_pre_mlp":"pivot.off","pivot_residuals":"pivot.res","captured_after_layers":[0],
                "margin_assist":{"native_margin_readout":axis(1,1.),"unit_bias_readout":axis(0,1.),"commitment_readout":axis(2,1.),"target_margin":1.,"saturation_deficit":1.}}}
        ]
    });
    // This checks the in-memory native coefficients on a deliberately small topology.
    // The production default independently checks measured folds and installed checkpoint custody.
    let realize = || -> anyhow::Result<()> {
        let candidate=portia_compiler::cartridge_compile::category_v2::realize_native_category(
            &input,TargetReadoutPolicy::AllowSyntheticFixtures,None)?;
        std::fs::write(&output,serde_json::to_vec(&candidate.manifest)?)?;
        Ok(())
    };
    let set_circuit = |spec: &mut serde_json::Value, declared: Circuit| {
        let mut plan: portia_compiler::ir::LoweredCircuitPlan = serde_json::from_value(spec.clone()).unwrap();
        plan.capture_stages = declared.capture_plan().unwrap().stages;
        plan.circuit = Some(declared);
        let fields = serde_json::to_value(plan).unwrap();
        spec["circuit"] = fields["circuit"].clone();
        spec["capture_stages"] = fields["capture_stages"].clone();
    };
    let mut writes = Vec::new();
    for theta in [0.03, -0.03, 0.015] {
        let first = Circuit::wire(
            WireLeaf::new(
                Locus::new().into(),
                Organ::ResidualRotation {
                    layer: LayerIndex::new(0),
                    angle: ChordalAngleRad::new(theta),
                    target_dir: axis(4, 1.),
                },
            )
            .with_name("reader"),
        );
        let last = Circuit::wire(
            WireLeaf::new(
                Locus::new().into(),
                Organ::MarginAssist {
                    layer: LayerIndex::new(1),
                    angle: ChordalAngleRad::new(4.0_f64.to_radians()),
                    target_dir: axis(5, 1.),
                },
            )
            .with_name("pivot"),
        );
        let declared = first.then(last);
        set_circuit(&mut spec, declared);
        std::fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
        realize().unwrap();
        let manifest =
            WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&output).unwrap())
                .unwrap();
        let receipt = manifest.bisimulation_receipt.as_ref().unwrap();
        assert_eq!(receipt.total_leaves_verified, 2);
        assert_eq!(receipt.margin_assists.len(), 1);
        assert!(receipt.bisimulation_holds());
        let tangent = manifest.permanent_static[&LayerIndex::new(0)][0]
            .eval_delta_h(&on[0])
            .unwrap()[4];
        writes.push(tangent);
        let assist = &manifest.permanent_static[&LayerIndex::new(1)][0];
        assert!(assist.eval_delta_h(&choices[0]).unwrap()[5] > 0.8);
        assert_eq!(assist.eval_delta_h(&next[0]).unwrap(), vec![0.; 8]);
    }
    assert!(writes[0] > 0.3 && writes[1] < -0.3);
    assert!((writes[1] / writes[0] + 1.).abs() < 0.03);
    assert!((writes[2] / writes[0] - 0.5).abs() < 0.03);
    let before = std::fs::read(&output).unwrap();
    let mut lost_digest = spec.clone();
    lost_digest["sidecar_bindings"] = json!([]);
    std::fs::write(&input, serde_json::to_vec(&lost_digest).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("expected activation sidecar digest"));
    let mut wrong_identity = spec.clone();
    wrong_identity["placement"]["static_mode"] =
        json!({"static_mode":"zero_widen_identity","widened_slots":2});
    wrong_identity["slot_obligations"] = json!([]);
    std::fs::write(&input, serde_json::to_vec(&wrong_identity).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("cannot discard a declared circuit"));
    let mut wrong_checkpoint = spec.clone();
    wrong_checkpoint["topology"] = json!({
        "compatibility":{"canonical_model_family":"Qwen/Qwen3-4B-Base",
            "checkpoint_config_sha256":"a".repeat(64),"tokenizer_sha256":"b".repeat(64),
            "compute_dtype":portia_core::ComputeDtype::Bfloat16},
        "rmsnorm_convention":"direct_weight","query_layout":"plain",
        "layer_attention_kinds":["full_gqa","full_gqa"],"tie_word_embeddings":true,"passthrough_rotary_dim":0
    });
    std::fs::write(&input, serde_json::to_vec(&wrong_checkpoint).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("checkpoint topology family"));
    assert_eq!(std::fs::read(&output).unwrap(), before);
    let mut missing_precursor = spec.clone();
    missing_precursor["slot_obligations"][1]["physical_capture"]["captured_after_layers"] =
        json!([]);
    std::fs::write(&input, serde_json::to_vec(&missing_precursor).unwrap()).unwrap();
    assert!(
        realize().is_err(),
        "downstream site accepted an uncaptured predecessor"
    );
    assert_eq!(std::fs::read(&output).unwrap(), before);
    let mut conflicting = spec.clone();
    conflicting["slot_obligations"][1]["target_readout_vector"] = json!(axis(4, 1.));
    std::fs::write(&input, serde_json::to_vec(&conflicting).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("single-slot category inputs"));
    assert_eq!(std::fs::read(&output).unwrap(), before);
    for remaining in [1, 0] {
        spec["slot_obligations"]
            .as_array_mut()
            .unwrap()
            .truncate(remaining);
        std::fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
        assert!(
            format!("{:#}", realize().unwrap_err()).contains("physical_capture")
        );
        assert_eq!(std::fs::read(&output).unwrap(), before);
    }
    let mut mixed_pin = missing_precursor.clone();
    mixed_pin["model_family"] = json!("Qwen/Qwen3.5-0.8B-Base");
    let port = |wire: usize| json!({"kind": "layer0_lexical", "tokens": {(format!("t{wire}")): wire}});
    let clipboard = serde_json::from_value(json!({
        "layer": 0, "rail_init": "direct_native", "span_close": port(4), "slots": [
            {"id": "clipboard#local:1", "latch": port(0), "discharge": port(1), "read": port(5), "readout": {"kind": "physical_vector", "direction": axis(6,0.125)}},
            {"id": "clipboard#local:2", "latch": port(2), "discharge": port(3), "read": port(5), "readout": {"kind": "physical_vector", "direction": axis(7,-0.25)}}
        ]
    }))
    .unwrap();
    let pin = Circuit::wire(
        WireLeaf::new(Locus::new().into(), Organ::PinIntent { clipboard }).with_name("pin"),
    );
    let rotation = Circuit::wire(
        WireLeaf::new(
            Locus::new().into(),
            Organ::ResidualRotation {
                layer: LayerIndex::new(0),
                target_dir: axis(4, 1.),
                angle: ChordalAngleRad::new(0.03),
            },
        )
        .with_name("reader"),
    );
    let declared = pin.and(rotation);
    set_circuit(&mut mixed_pin, declared);
    mixed_pin["slot_obligations"][1] = mixed_pin["slot_obligations"][0].clone();
    mixed_pin["slot_obligations"][1]["obligation_id"] = json!("pin");
    std::fs::write(&input, serde_json::to_vec(&mixed_pin).unwrap()).unwrap();
    realize().unwrap();
    let mixed =
        WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&output).unwrap())
            .unwrap();
    assert_eq!(mixed.pin_intents.len(), 1);
    assert_eq!(mixed.pin_intents[0].slots.len(), 2);
    assert_eq!(mixed.permanent_static[&LayerIndex::new(0)].len(), 1);
    assert_eq!(
        mixed
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .total_leaves_verified,
        1,
        "the compile-time MLP receipt cannot certify the unexported clipboard"
    );
    // The single-slot category backend has the same signed scale contract.
    let mut legacy = json!({
        "schema_version":CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        "placement":{"placement_kind":"static_hf_safetensors","static_mode":{"static_mode":"widened_mlp","widened_slots":1}},
        "domain_spec":{"domain":"domain_independent"},
        "base_intermediate_size":8,"model_family":"Qwen/Qwen3-0.6B-Base",
        "rmsnorm_convention":"direct_weight","norm_weight":vec![1.;8],
        "positive_activations":on,"negative_activations":off,"background_activations":off
    });
    let mut writes = Vec::new();
    for theta in [0.03, -0.03, 0.015] {
        let reader = Circuit::wire(
            WireLeaf::new(
                Locus::new().into(),
                Organ::ResidualRotation {
                    layer: LayerIndex::new(0),
                    angle: ChordalAngleRad::new(theta),
                    target_dir: axis(4, 1.),
                },
            )
            .with_name("reader"),
        );
        legacy["circuit"] = serde_json::to_value(reader).unwrap();
        std::fs::write(&input, serde_json::to_vec(&legacy).unwrap()).unwrap();
        realize().unwrap();
        let cartridge =
            WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&output).unwrap())
                .unwrap();
        writes.push(
            cartridge.permanent_static[&LayerIndex::new(0)][0]
                .eval_delta_h(&on[0])
                .unwrap()[4],
        );
    }
    let mut conflicting = legacy.clone();
    conflicting["slot_obligations"] = json!([{"obligation_id":"reader","layer_idx":0,
        "target_readout_vector":axis(5,1.)}]);
    std::fs::write(&input, serde_json::to_vec(&conflicting).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("direction of declared circuit leaf"));
    let c1: Circuit = serde_json::from_value(legacy["circuit"].clone()).unwrap();
    let c2 = Circuit::wire(
        WireLeaf::new(
            Locus::new().into(),
            Organ::ResidualRotation {
                layer: LayerIndex::new(1),
                target_dir: axis(5, 1.),
                angle: ChordalAngleRad::new(0.03),
            },
        )
        .with_name("sibling"),
    );
    legacy["circuit"] = serde_json::to_value(c1.and(c2)).unwrap();
    legacy["domain_spec"] = json!({"domain":"category_discourse","stratum_filter":"first","require_exact_bf16_zero":false});
    legacy["slot_obligations"] = json!([{"obligation_id":"reader","layer_idx":0,"stratum":"first"},
        {"obligation_id":"sibling","layer_idx":1,"stratum":"second"}]);
    std::fs::write(&input, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert!(format!("{:#}", realize().unwrap_err())
        .contains("would remove a declared circuit leaf"));
    assert!(writes[0] > 0. && writes[1] < 0.);
    assert!((writes[1] / writes[0] + 1.).abs() < 0.03);
    assert!((writes[2] / writes[0] - 0.5).abs() < 0.03);
}
