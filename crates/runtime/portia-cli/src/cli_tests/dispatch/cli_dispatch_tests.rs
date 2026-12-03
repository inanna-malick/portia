use crate::*;
use clap::Parser;
use std::path::{Path, PathBuf};

#[test]
fn resolve_default_worker_command_supports_08b_4b_and_27b_models_and_cartridge_override() {
    let cmd_08b_base = resolve_default_worker_command("0.8b-base", None).unwrap();
    assert!(cmd_08b_base.contains("portia_qwen_stdio_worker.py"));
    assert!(cmd_08b_base.contains("--model-path Qwen/Qwen3.5-0.8B-Base"));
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
    assert!(cmd_27b.contains("--model-path Qwen/Qwen3.5-27B-Base"));
    assert!(!cmd_27b.contains("portia_v3_unified_cartridge_08b.json"));

    let tricky_dir = tempfile::Builder::new()
        .prefix("portia space 'q' $v ")
        .tempdir()
        .unwrap();
    let custom_cart = tricky_dir.path().join("cart file.json");
    std::fs::write(&custom_cart, "{}").unwrap();
    let cmd_27b_cart =
        resolve_default_worker_command("Qwen/Qwen3.5-27B-Base", Some(&custom_cart)).unwrap();
    assert!(cmd_27b_cart.contains("'\\''q'\\''"));
}

#[test]
fn rpc_accepts_hyphen_leading_daemon_option_values() {
    let cli = Cli::try_parse_from([
        "portia-cli",
        "rpc",
        "--unix-socket=-socket",
        "--resolved-default-model=-org/model",
        "--default-cartridge=-cartridge",
        "--worker-cmd=--worker --stdio",
        "--model-family=-org/family",
    ])
    .unwrap();
    let Commands::Rpc {
        unix_socket,
        resolved_default_model,
        default_cartridge,
        worker,
        ..
    } = cli.command
    else {
        panic!("expected rpc command");
    };
    assert_eq!(unix_socket.as_deref(), Some(Path::new("-socket")));
    assert_eq!(
        resolved_default_model.unwrap().worker_model_id(),
        "-org/model"
    );
    assert_eq!(default_cartridge.as_deref(), Some(Path::new("-cartridge")));
    assert_eq!(worker.worker_cmd.as_deref(), Some("--worker --stdio"));
    assert_eq!(worker.model_family.as_deref(), Some("-org/family"));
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
            assert!(runtime.policy.read_only);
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
        Commands::Compile(args) if args.read_only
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
        "--yolo",
        "--isolate-copy",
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
                    policy,
                    ..
                },
        } => {
            assert_eq!(socket, Some(PathBuf::from("/tmp/portia-test.sock")));
            assert_eq!(db, "examples/alpine_levain.sqlite");
            assert!(!policy.read_only);
            assert!(policy.yolo);
            assert!(policy.isolate_copy);
        }
        other => panic!("expected Session Open, got {other:?}"),
    }

    // `--yolo` and `--read-only` are mutually exclusive across `run`, `tui`, and `session open`:
    assert!(Cli::try_parse_from([
        "portia-cli",
        "run",
        "--db",
        ":memory:",
        "--read-only",
        "--yolo",
        "--prompt",
        "SELECT 1;"
    ])
    .is_err());
    assert!(Cli::try_parse_from([
        "portia-cli",
        "session",
        "open",
        "--db",
        ":memory:",
        "--read-only",
        "--yolo"
    ])
    .is_err());

    // `session resume` supports `--approve | --deny | --revise <NOTE>` and rejects conflicts:
    let c_resume_rev = Cli::try_parse_from([
        "portia-cli",
        "session",
        "resume",
        "s-1",
        "--revise",
        "Scope UPDATE to id = 7",
    ])
    .unwrap();
    match c_resume_rev.command {
        Commands::Session {
            action:
                SessionSubcommand::Resume {
                    session_id, revise, ..
                },
            ..
        } => {
            assert_eq!(session_id, "s-1");
            assert_eq!(revise.as_deref(), Some("Scope UPDATE to id = 7"));
        }
        other => panic!("expected Session Resume, got {other:?}"),
    }
    assert!(Cli::try_parse_from([
        "portia-cli",
        "session",
        "resume",
        "s-1",
        "--approve",
        "--revise",
        "nope"
    ])
    .is_err());

    // Stripped legacy flags and redundant `visible_alias` aliases are rejected:
    for removed in [
        vec!["portia-cli", "run", "--db", ":memory:", "--confirm-col", "g", "--prompt", "x"],
        vec!["portia-cli", "run", "--db", ":memory:", "--disambiguate-candidates", "--prompt", "x"],
        vec!["portia-cli", "compile", "--input-json", "/tmp/in.json", "--regime-json", "/tmp/r.json", "--out-json", "/tmp/out.json"],
        vec!["portia-cli", "compile", "--input-json", "/tmp/in.json", "--schema-disclosed", "--out-json", "/tmp/out.json"],
        vec!["portia-cli", "compile", "--input-json", "/tmp/in.json", "--compiler-engine", "v2", "--out-json", "/tmp/out.json"],
        vec!["portia-cli", "compile-garak", "--input-json", "/tmp/in.json", "--compiler-engine", "v2", "--out-json", "/tmp/out.json"],
        vec!["portia-cli", "export-safetensors", "--checkpoint-dir", "/tmp/ckpt", "--cartridge-json", "/tmp/c.json", "--out-dir", "/tmp/out", "--static-only", "--include-bank", "OrientTrunk"],
        vec!["portia-cli", "export-safetensors", "--checkpoint-dir", "/tmp/ckpt", "--cartridge-json", "/tmp/c.json", "--out-dir", "/tmp/out", "--include-bank", "NotABank"],
        vec!["portia-cli", "session", "open", "--db", ":memory:", "--isolate-db-copy"],
        vec!["portia-cli", "session", "resume", "s-1", "--select", "0"],
        vec!["portia-cli", "session", "resume", "s-1", "--choice", "ALLOW"],
        vec!["portia-cli", "session", "resume", "s-1", "--message", "hi"],
        vec!["portia-cli", "session", "inspect", "s-1", "--include-token-ids"],
        vec!["portia-cli", "session", "inspect", "s-1", "--include-captured-norms"],
    ] {
        assert!(
            Cli::try_parse_from(&removed).is_err(),
            "expected removed flag {:?} to fail CLI parse",
            removed
        );
    }

    let c_sess_query = Cli::try_parse_from([
        "portia-cli",
        "session",
        "query",
        "s-1",
        "SELECT COUNT(*) FROM alpine_levain_batches",
    ])
    .unwrap();
    match c_sess_query.command {
        Commands::Session {
            action: SessionSubcommand::Query { session_id, sql },
            ..
        } => {
            assert_eq!(session_id, "s-1");
            assert_eq!(sql, "SELECT COUNT(*) FROM alpine_levain_batches");
        }
        other => panic!("expected Session Query, got {other:?}"),
    }

    // `G_Trust`: `ooda_format` strips ESC (`\x1b`), C0 `< 0x20` (except `\n`/`\t`), `\x7f`, and C1 `\u{0080}..=\u{009f}`:
    let mut hostile_ev = super::make_test_session_event(
        portia_core::Mode::Read,
        "SELECT name FROM evil;\x1b]52;c;cHdu\x07",
        portia_core::relay::TypedTurnAction::ReadQuery {
            sql: "SELECT name FROM evil;".to_string(),
        },
        true,
        0,
    );
    hostile_ev.plan = "Inspect\x1b[31m\x7f\u{009b}2J\tok\nnext".to_string();
    hostile_ev.observation.columns = vec!["col\x1b[2J".to_string()];
    hostile_ev.observation.rows = vec![vec![serde_json::json!(
        "row\x1b]52;c;evil\x07\u{009d}osc\u{009c}\x7f\tclean"
    )]];
    let rendered =
        crate::cli_commands::format_human_readable_session_events(&[hostile_ev]);
    assert!(!rendered.contains('\x1b'));
    assert!(!rendered.contains('\x07'));
    assert!(!rendered.contains('\x7f'));
    assert!(!rendered.contains('\u{009b}'));
    assert!(!rendered.contains('\u{009d}'));
    assert!(rendered.contains("Inspect\tok"));
    assert!(rendered.contains("\"row\\tclean\""));
}

#[cfg(not(feature = "tui"))]
#[test]
fn headless_build_rejects_tui_subcommand_and_tui_flag_cleanly() {
    use crate::cli_commands::{SqlSessionPolicyFlags, WorkerOverrideFlags};
    let runtime = WorkerRuntimeArgs {
        model: "0.8b-base".to_string(),
        policy: SqlSessionPolicyFlags {
            caller: Default::default(),
            isolate_copy: false,
            read_only: true,
            yolo: false,
        },
        worker: WorkerOverrideFlags {
            worker_cmd: None,
            model_family: None,
            allow_cartridge_model_mismatch: false,
        },
        max_turns: 4,
        trace_jsonl: None,
        ask_reply: None,
        cartridge: None,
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
            stage_executable: None,
            stage_forward_checkpoint: None,
            stage_forward_native_checkpoint: None,
            stage_forward_manifest: None,
            model,
            cartridge,
            dtype,
            model_family,
            allow_cartridge_model_mismatch,
            topology,
            placement_evidence,
            placement_evidence_sha256,
        } => {
            assert!(placement_evidence.is_none() && placement_evidence_sha256.is_none());
            assert_eq!(model, Some(PathBuf::from("/tmp/mock-qwen-ckpt")));
            assert_eq!(cartridge, None);
            assert_eq!(dtype, "fp16");
            assert_eq!(model_family.as_deref(), Some("Qwen/Qwen3.5-0.8B-Base"));
            assert!(!allow_cartridge_model_mismatch);
            assert!(!topology);
        }
        other => panic!("expected Commands::Fingerprint, got {other:?}"),
    }

    assert!(ExportBankSelection::try_from_raw_flags(true, &["OrientTrunk".to_string()]).is_err());
    assert!(ExportBankSelection::try_from_raw_flags(false, &["BogusBank".to_string()]).is_err());
    let sel_sub = ExportBankSelection::try_from_raw_flags(
        false,
        &["OrientTrunk".to_string(), "ExoPayload:edit".to_string()],
    )
    .unwrap();
    assert_eq!(
        sel_sub.include_bank_wire_keys(),
        vec!["OrientTrunk".to_string(), "ExoPayload:edit".to_string()]
    );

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

    // `portia-cli fingerprint` inspects both `"17@2"` `WireSiteCartridgeManifestJson` (`Site`)
    // and 2D `WireCartridgeManifestJson` (`Layer`) manifests cleanly via `inspect_cartridge`:
    let site_manifest = portia_compiler::wire::WireSiteCartridgeManifestJson {
        model_id: Some("thinkingmachines/Inkling-2-Mini".to_string()),
        base_intermediate_size: 1024,
        widened_slots: 1,
        banks: std::collections::BTreeMap::from([(
            portia_core::WireBankKey(portia_core::CartridgeBank::ExoPayload(
                portia_core::exo::ExoChannel::Edit,
            )),
            std::collections::BTreeMap::from([(
                portia_core::coords::LoopSiteCoord::new(
                    portia_core::LayerIndex::new(17),
                    portia_core::coords::VisitIndex::new(2),
                ),
                vec![portia_compiler::wire::WireSlotEntryJson {
                    slot_lo: 1024,
                    slot_hi: 1025,
                    w_gate: vec![vec![0.25, -0.5]],
                    w_up: vec![vec![0.1, 0.2]],
                    w_down: vec![vec![0.3], vec![-0.1]],
                    ..Default::default()
                }],
            )]),
        )]),
        ..Default::default()
    };
    let site_manifest_path = dir.path().join("site_17_at_2_cartridge.json");
    std::fs::write(
        &site_manifest_path,
        site_manifest.to_json_pretty().expect("serialize site manifest"),
    )
    .unwrap();

    for (model_arg, cart_arg) in [
        (None, Some(site_manifest_path.as_path())),
        (Some(site_manifest_path.as_path()), None),
    ] {
        let receipt = run_fingerprint(model_arg, cart_arg, "bfloat16", None, false)
            .expect("run_fingerprint must succeed on 17@2 site cartridge manifest");
        match receipt {
            FingerprintReceipt::Cartridge(summary) => {
                assert_eq!(summary.manifest_kind, CartridgeManifestTopologyKind::Site);
                assert!(!summary.provenance.model_mismatch_override);
                assert_eq!(summary.widened_slots, 1);
                assert_eq!(summary.banks, vec!["ExoPayload:edit".to_string()]);
                assert_eq!(summary.coordinates, vec!["17@2".to_string()]);
            }
            other => panic!("expected FingerprintReceipt::Cartridge, got {other:?}"),
        }
    }

    // Mismatched `--model` must fail closed unless `--allow-cartridge-model-mismatch` is true:
    assert!(run_fingerprint(
        Some(Path::new("0.8b-base")),
        Some(site_manifest_path.as_path()),
        "bfloat16",
        None,
        false,
    )
    .is_err());
    match run_fingerprint(
        Some(Path::new("0.8b-base")),
        Some(site_manifest_path.as_path()),
        "bfloat16",
        None,
        true,
    )
    .expect("explicit mismatch override")
    {
        FingerprintReceipt::Cartridge(summary) => {
            assert!(summary.provenance.model_mismatch_override);
        }
        other => panic!("expected Cartridge, got {other:?}"),
    }

    let layer_manifest = portia_compiler::wire::WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: 3584,
        widened_slots: 2,
        banks: std::collections::BTreeMap::from([(
            portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk),
            std::collections::BTreeMap::from([
                (
                    portia_core::LayerIndex::new(2),
                    vec![portia_compiler::wire::WireSlotEntryJson {
                        slot_lo: 3584,
                        slot_hi: 3585,
                        w_gate: vec![vec![0.25, -0.5]],
                        w_up: vec![vec![0.1, 0.2]],
                        w_down: vec![vec![0.3], vec![-0.1]],
                        ..Default::default()
                    }],
                ),
                (
                    portia_core::LayerIndex::new(10),
                    vec![portia_compiler::wire::WireSlotEntryJson {
                        slot_lo: 3585,
                        slot_hi: 3586,
                        w_gate: vec![vec![0.25, -0.5]],
                        w_up: vec![vec![0.1, 0.2]],
                        w_down: vec![vec![0.3], vec![-0.1]],
                        ..Default::default()
                    }],
                ),
            ]),
        )]),
        ..Default::default()
    };
    let layer_manifest_path = dir.path().join("layer_2_10_cartridge.json");
    std::fs::write(
        &layer_manifest_path,
        layer_manifest.to_json_pretty().expect("serialize layer manifest"),
    )
    .unwrap();
    match run_fingerprint(None, Some(&layer_manifest_path), "bfloat16", None, false).unwrap() {
        FingerprintReceipt::Cartridge(summary) => {
            assert_eq!(summary.manifest_kind, CartridgeManifestTopologyKind::Layer);
            assert!(!summary.provenance.model_mismatch_override);
            assert_eq!(summary.banks, vec!["OrientTrunk".to_string()]);
            // Numeric coordinate order (`"2"` before `"10"`, NOT ASCII `"10"` before `"2"`):
            assert_eq!(summary.coordinates, vec!["2".to_string(), "10".to_string()]);
        }
        other => panic!("expected FingerprintReceipt::Cartridge, got {other:?}"),
    }
}

#[test]
fn cli_write_policy_doorway_and_inkling_input_source_fail_closed_invariants() {
    use crate::cli_commands::{InklingCompileInputSource, InklingFullStackManifestSpec};
    use portia_core::{CartridgeBank, LayerIndex, WireBankKey};

    // `export-safetensors --include-bank` parses directly via `WireBankKey`'s `FromStr`:
    let cli_export = Cli::try_parse_from([
        "portia-cli",
        "export-safetensors",
        "--checkpoint-dir",
        "/tmp/ckpt",
        "--cartridge-json",
        "/tmp/cart.json",
        "--out-dir",
        "/tmp/out",
        "--include-bank",
        "OrientTrunk",
        "--include-bank",
        "ExoPayload:edit",
    ])
    .expect("parse include-bank via WireBankKey::FromStr");
    match cli_export.command {
        Commands::ExportSafetensors { include_banks, .. } => {
            assert_eq!(
                include_banks,
                vec![
                    WireBankKey(CartridgeBank::OrientTrunk),
                    WireBankKey(CartridgeBank::ExoPayload(
                        portia_core::exo::ExoChannel::Edit
                    )),
                ]
            );
        }
        other => panic!("expected ExportSafetensors, got {other:?}"),
    }
    assert!(Cli::try_parse_from([
        "portia-cli",
        "export-safetensors",
        "--checkpoint-dir",
        "/tmp/ckpt",
        "--cartridge-json",
        "/tmp/cart.json",
        "--out-dir",
        "/tmp/out",
        "--include-bank",
        "NotARealBank",
    ])
    .is_err());

    // 3. `InklingCompileInputSource` enforces mutually exclusive `--spec-json` vs `--bundle-dir`:
    assert!(InklingCompileInputSource::try_from_cli_flags(
        "compile-manifest",
        Some(PathBuf::from("a.json")),
        Some(PathBuf::from("b_dir")),
        true,
    )
    .is_err());
    assert!(
        InklingCompileInputSource::try_from_cli_flags("compile-manifest", None, None, true).is_err()
    );
    assert_eq!(
        InklingCompileInputSource::try_from_cli_flags(
            "compile-manifest",
            Some(PathBuf::from("a.json")),
            None,
            false,
        )
        .unwrap(),
        InklingCompileInputSource::SpecJson(PathBuf::from("a.json"))
    );

    // 4. `InklingFullStackManifestSpec::routers_by_layer` uses `LayerMap<...>` (`LayerIndex` keys):
    let spec: InklingFullStackManifestSpec = serde_json::from_value(serde_json::json!({
        "routers_by_layer": {
            "23": {
                "router_weight_rows": [[0.1, 0.2]],
                "router_bias": [-1.0]
            }
        }
    }))
    .expect("parse LayerMap routers_by_layer");
    assert!(spec.routers_by_layer.contains_key(&LayerIndex::new(23)));
    // Non-canonical leading-zero key `"023"` is rejected by `keyed_by_layer`:
    assert!(serde_json::from_value::<InklingFullStackManifestSpec>(serde_json::json!({
        "routers_by_layer": {
            "023": {
                "router_weight_rows": [[0.1, 0.2]],
                "router_bias": [-1.0]
            }
        }
    }))
    .is_err());
}
