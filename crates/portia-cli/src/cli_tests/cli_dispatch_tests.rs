use crate::*;
use clap::Parser;
use std::path::{Path, PathBuf};

#[test]
fn resolve_default_worker_command_supports_08b_4b_and_27b_models_and_cartridge_override() {
    let cmd_08b_base = resolve_default_worker_command("0.8b-base", None).unwrap();
    assert!(cmd_08b_base.contains("portia_qwen_stdio_worker.py"));
    assert!(cmd_08b_base.contains("--model-path \"Qwen/Qwen3.5-0.8B-Base\""));
    assert!(cmd_08b_base.contains("portia_v3_unified_cartridge_08b_base.json"));
    assert!(resolve_default_worker_command("0.8b", None)
        .unwrap_err()
        .downcast_ref::<model_identity::ModelIdentityError>()
        .is_some());
    assert!(resolve_default_worker_command("4b", None)
        .unwrap_err()
        .downcast_ref::<model_identity::ModelIdentityError>()
        .is_some());
    let cmd_27b =
        resolve_default_worker_command("Qwen/Qwen3.5-27B-Base", Some(Path::new("NONE"))).unwrap();
    assert!(cmd_27b.contains("portia_qwen_stdio_worker.py"));
    assert!(cmd_27b.contains("--model-path \"Qwen/Qwen3.5-27B-Base\""));
    assert!(!cmd_27b.contains("portia_v3_unified_cartridge_08b.json"));

    let custom_cart = tempfile::NamedTempFile::new().unwrap();
    let cmd_27b_cart =
        resolve_default_worker_command("Qwen/Qwen3.5-27B-Base", Some(custom_cart.path())).unwrap();
    assert!(cmd_27b_cart.contains(custom_cart.path().to_str().unwrap()));
}

#[test]
fn cli_parse_supports_primary_subcommands_and_demo_nesting() {
    let c_run = Cli::try_parse_from([
        "portia-cli",
        "run",
        "--db",
        "examples/alpine_levain.sqlite",
        "--read-only",
        "--summary-only",
        "--max-turns",
        "8",
        "--prompt",
        "Inspect rows.",
    ])
    .unwrap();
    match c_run.command {
        Commands::Run {
            runtime,
            summary_only,
            ..
        } => {
            assert!(runtime.read_only);
            assert!(summary_only);
            assert_eq!(runtime.max_turns, 8);
        }
        _ => panic!("expected Run"),
    }

    use clap::CommandFactory;
    let mut root_cmd = Cli::command();
    let top_help = root_cmd.render_long_help().to_string();
    assert!(top_help.contains("Application Commands (run, inspect, repl, tui, session, rpc):"));
    assert!(top_help.contains("Builder Commands (compile, fingerprint, verify-schedule):"));
    let run_help = root_cmd
        .find_subcommand_mut("run")
        .unwrap()
        .render_long_help()
        .to_string();
    assert!(run_help.contains("Builder & Runtime Overrides:"));
    assert!(run_help.contains("--summary-only"));

    let c_inspect = Cli::try_parse_from([
        "portia-cli",
        "inspect",
        "--db",
        "examples/alpine_levain.sqlite",
    ])
    .unwrap();
    assert!(matches!(c_inspect.command, Commands::Inspect { .. }));

    let c_compile = Cli::try_parse_from([
        "portia-cli",
        "compile",
        "--input-json",
        "/tmp/in.json",
        "--db",
        "examples/alpine_levain.sqlite",
        "--read-only",
        "--out-json",
        "/tmp/out.json",
    ])
    .unwrap();
    assert!(matches!(
        c_compile.command,
        Commands::Compile {
            read_only: true,
            ..
        }
    ));

    // Lab-only subcommands live exclusively in `portia-lab`:
    assert!(Cli::try_parse_from(["portia-cli", "hylo"]).is_err());
    assert!(Cli::try_parse_from(["portia-cli", "nursery", "list-scenarios"]).is_err());
    assert!(Cli::try_parse_from(["portia-cli", "sql-matrix"]).is_err());

    // Plain JSON-RPC 2.0 `rpc` and Unix-socket `session` subcommands parse cleanly:
    let c_rpc = Cli::try_parse_from([
        "portia-cli",
        "rpc",
        "--unix-socket",
        "/tmp/portia-test.sock",
        "--default-model",
        "0.8b-base",
    ])
    .unwrap();
    match c_rpc.command {
        Commands::Rpc {
            stdio,
            unix_socket,
            default_model,
            ..
        } => {
            assert!(!stdio);
            assert_eq!(unix_socket, Some(PathBuf::from("/tmp/portia-test.sock")));
            assert_eq!(default_model, "0.8b-base");
        }
        other => panic!("expected Commands::Rpc, got {other:?}"),
    }

    let c_sess_open = Cli::try_parse_from([
        "portia-cli",
        "session",
        "open",
        "--db",
        "examples/alpine_levain.sqlite",
        "--read-only",
        "--isolate-copy",
        "--confirm-col",
        "policy_decision",
        "--socket",
        "/tmp/portia-test.sock",
    ])
    .unwrap();
    match c_sess_open.command {
        Commands::Session {
            socket,
            action:
                SessionSubcommand::Open {
                    db,
                    read_only,
                    isolate_copy,
                    confirm_columns,
                    ..
                },
        } => {
            assert_eq!(socket, Some(PathBuf::from("/tmp/portia-test.sock")));
            assert_eq!(db, "examples/alpine_levain.sqlite");
            assert!(read_only);
            assert!(isolate_copy);
            assert_eq!(confirm_columns, vec!["policy_decision".to_string()]);
        }
        other => panic!("expected Session Open, got {other:?}"),
    }

    let c_sess_resume = Cli::try_parse_from([
        "portia-cli",
        "session",
        "resume",
        "s-1",
        "--approve",
        "--max-turns",
        "12",
    ])
    .unwrap();
    match c_sess_resume.command {
        Commands::Session {
            action:
                SessionSubcommand::Resume {
                    session_id,
                    approve,
                    max_turns,
                    ..
                },
            ..
        } => {
            assert_eq!(session_id, "s-1");
            assert!(approve);
            assert_eq!(max_turns, Some(12));
        }
        other => panic!("expected Session Resume, got {other:?}"),
    }
}

#[cfg(not(feature = "tui"))]
#[test]
fn headless_build_rejects_tui_subcommand_and_tui_flag_cleanly() {
    let runtime = WorkerRuntimeArgs {
        model: "0.8b-base".to_string(),
        model_family: None,
        allow_cartridge_model_mismatch: false,
        read_only: true,
        max_turns: 4,
        trace_jsonl: None,
        max_write_rows: 10,
        ask_reply: None,
        steward_columns: Vec::new(),
        disambiguate_candidates: false,
        cartridge: None,
        worker_cmd: None,
    };
    let err_tui = crate::cli_commands::tui_subcommand(":memory:", None, runtime.clone(), false, None, None)
        .unwrap_err();
    assert!(err_tui
        .to_string()
        .contains("portia-cli was built without the `tui` Cargo feature"));
    let err_run =
        crate::cli_commands::run_subcommand(":memory:", "SELECT 1", runtime.clone(), false, true)
            .unwrap_err();
    assert!(err_run
        .to_string()
        .contains("portia-cli was built without the `tui` Cargo feature"));
    let err_repl = crate::cli_commands::repl_subcommand(":memory:", runtime, true).unwrap_err();
    assert!(err_repl
        .to_string()
        .contains("portia-cli was built without the `tui` Cargo feature"));
}

#[test]
fn cli_fingerprint_subcommand_parses_dtype_and_emits_compatibility_key_json() {
    use crate::model_identity::compute_snapshot_compatibility_key;
    use portia_core::ComputeDtype;

    assert_eq!(
        parse_fingerprint_dtype("bfloat16").unwrap(),
        ComputeDtype::Bfloat16
    );
    assert_eq!(
        parse_fingerprint_dtype("BF16").unwrap(),
        ComputeDtype::Bfloat16
    );
    assert_eq!(
        parse_fingerprint_dtype("float16").unwrap(),
        ComputeDtype::Float16
    );
    assert_eq!(
        parse_fingerprint_dtype("fp16").unwrap(),
        ComputeDtype::Float16
    );
    assert_eq!(
        parse_fingerprint_dtype("float32").unwrap(),
        ComputeDtype::Float32
    );
    assert_eq!(
        parse_fingerprint_dtype("fp32").unwrap(),
        ComputeDtype::Float32
    );
    assert!(parse_fingerprint_dtype("int8").is_err());

    let parsed = Cli::try_parse_from([
        "portia-cli",
        "fingerprint",
        "--model",
        "/tmp/mock-qwen-ckpt",
        "--dtype",
        "fp16",
        "--model-family",
        "Qwen/Qwen3.5-0.8B-Base",
    ])
    .expect("parse portia-cli fingerprint");
    match parsed.command {
        Commands::Fingerprint {
            model,
            dtype,
            model_family,
        } => {
            assert_eq!(model, PathBuf::from("/tmp/mock-qwen-ckpt"));
            assert_eq!(dtype, "fp16");
            assert_eq!(model_family.as_deref(), Some("Qwen/Qwen3.5-0.8B-Base"));
        }
        other => panic!("expected Commands::Fingerprint, got {other:?}"),
    }

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    let hdr = br#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}} "#;
    let mut shard = Vec::new();
    shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    shard.extend_from_slice(hdr);
    shard.extend_from_slice(&[0u8, 0u8]);
    std::fs::write(dir.path().join("model.safetensors"), shard).unwrap();
    let key = compute_snapshot_compatibility_key(
        dir.path(),
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .unwrap();
    let json_val: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&key).unwrap()).unwrap();
    assert_eq!(json_val["canonical_model_family"], "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(json_val["compute_dtype"], "bfloat16");
    assert!(json_val["checkpoint_config_sha256"].as_str().unwrap().len() == 64);
    assert!(json_val["tokenizer_sha256"].as_str().unwrap().len() == 64);

    // Mutating shard weight bytes must alter `checkpoint_config_sha256`:
    let mut mutated_shard = Vec::new();
    mutated_shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    mutated_shard.extend_from_slice(hdr);
    mutated_shard.extend_from_slice(&[1u8, 2u8]);
    std::fs::write(dir.path().join("model.safetensors"), mutated_shard).unwrap();
    let mutated_key = compute_snapshot_compatibility_key(
        dir.path(),
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .unwrap();
    assert_ne!(
        key.checkpoint_config_sha256(),
        mutated_key.checkpoint_config_sha256()
    );
}
