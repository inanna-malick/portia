use super::*;

#[test]
fn reasoning_and_gpt5_models_omit_temperature_and_default_to_4096_completion_tokens() {
    assert_eq!(DEFAULT_OPENAI_SYNTH_MODEL, "gpt-5-mini");
    assert_eq!(DEFAULT_OPENAI_MAX_COMPLETION_TOKENS, 4096);

    for reasoning_model in [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "openai/gpt-5-mini",
        "o1",
        "o1-mini",
        "o3",
        "o3-mini",
        "o4-mini",
        "codex-default",
    ] {
        assert!(
            !model_supports_custom_temperature(reasoning_model),
            "{reasoning_model} must omit custom temperature"
        );
    }

    for classic_model in ["gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "local/qwen-coder"] {
        assert!(
            model_supports_custom_temperature(classic_model),
            "{classic_model} should support custom temperature"
        );
    }

    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        0x5174_7777,
    );

    let transport_gpt5 = MockRecordingChatTransport::with_replies([Ok(
        "Please inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and implement its `todo!()` methods.",
    )]);
    let mut env_gpt5 = OpenAiChatSynthUserEnv::new(transport_gpt5, "");
    assert_eq!(env_gpt5.model(), "gpt-5-mini");
    assert_eq!(env_gpt5.max_completion_tokens(), 4096);
    let _ = env_gpt5.opening_prompt(&coord).expect("gpt-5-mini opening");
    let sent_gpt5 = &env_gpt5.transport().requests[0];
    assert_eq!(sent_gpt5.temperature, None);
    assert_eq!(sent_gpt5.max_completion_tokens, 4096);
    let json_gpt5 = serde_json::to_value(sent_gpt5).unwrap();
    assert!(
        json_gpt5.get("temperature").is_none(),
        "serialized reasoning request must omit `temperature`: {json_gpt5}"
    );

    let transport_o3 = MockRecordingChatTransport::with_replies([Ok(
        "Inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and ask if edge cases need clarification.",
    )]);
    let mut env_o3 = OpenAiChatSynthUserEnv::new(transport_o3, "o3-mini");
    let _ = env_o3.opening_prompt(&coord).expect("o3-mini opening");
    let json_o3 = serde_json::to_value(&env_o3.transport().requests[0]).unwrap();
    assert!(json_o3.get("temperature").is_none());

    let transport_41 = MockRecordingChatTransport::with_replies([Ok(
        "Inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and fill in its `todo!()` stubs.",
    )]);
    let mut env_41 =
        OpenAiChatSynthUserEnv::new(transport_41, "gpt-4.1-mini").with_temperature(0.35);
    let _ = env_41.opening_prompt(&coord).expect("gpt-4.1-mini opening");
    let json_41 = serde_json::to_value(&env_41.transport().requests[0]).unwrap();
    let temp_val = json_41
        .get("temperature")
        .and_then(|v| v.as_f64())
        .expect("gpt-4.1-mini request must serialize `temperature`");
    assert!((temp_val - 0.35).abs() < 1e-6);
}

#[test]
fn codex_exec_chat_transport_invokes_isolated_read_only_cli_and_reads_output_file() {
    let script_dir = tempfile::tempdir().expect("tempdir for mock codex script");
    let script_path = script_dir.path().join("mock_codex.py");
    let capture_path = script_dir.path().join("codex_capture.jsonl");

    let mock_codex_py = format!(
        r#"#!/usr/bin/env python3
import json, os, sys

capture_file = {capture_path:?}
argv = sys.argv[1:]
stdin_text = sys.stdin.read()

c_dir = argv[argv.index("-C") + 1] if "-C" in argv else ""
out_path = argv[argv.index("-o") + 1] if "-o" in argv else ""
c_entries = os.listdir(c_dir) if c_dir and os.path.isdir(c_dir) else ["<missing>"]

record = {{
    "argv": argv,
    "c_dir": c_dir,
    "c_entries": c_entries,
    "stdin_text": stdin_text,
}}
with open(capture_file, "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")

with open(out_path, "w", encoding="utf-8") as out_f:
    out_f.write("  Inspect `bgp_route_dampener` and ask before changing underflow behavior.  \n")
"#
    );
    std::fs::write(&script_path, mock_codex_py).expect("write mock codex script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();
    }

    let mut default_codex = CodexExecChatTransport::new(
        script_path.to_string_lossy().into_owned(),
        None,
        Duration::from_secs(10),
    );
    let req_default = ChatCompletionRequest {
        model: "codex-default".to_string(),
        messages: vec![
            ChatMessage::new("system", "Pair-programming simulated user."),
            ChatMessage::new("user", "Compose opening task."),
        ],
        temperature: None,
        max_completion_tokens: 4096,
    };
    let reply1 = default_codex
        .complete_chat(&req_default)
        .expect("mock codex exec default run");
    assert_eq!(
        reply1,
        "Inspect `bgp_route_dampener` and ask before changing underflow behavior."
    );

    let mut override_codex = CodexExecChatTransport::new(
        script_path.to_string_lossy().into_owned(),
        Some("gpt-5".to_string()),
        Duration::from_secs(10),
    );
    let _ = override_codex
        .complete_chat(&req_default)
        .expect("mock codex exec override run");

    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&capture_path)
        .expect("read codex capture")
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse capture line"))
        .collect();
    assert_eq!(lines.len(), 2);

    let argv0: Vec<String> = serde_json::from_value(lines[0]["argv"].clone()).unwrap();
    assert_eq!(argv0[0], "exec");
    assert!(argv0.contains(&"--ephemeral".to_string()));
    assert!(argv0.contains(&"--skip-git-repo-check".to_string()));
    let s_pos = argv0.iter().position(|a| a == "-s").expect("-s flag");
    assert_eq!(argv0[s_pos + 1], "read-only");
    assert!(
        !argv0.contains(&"-m".to_string()),
        "default codex run must omit `-m`: {argv0:?}"
    );
    assert_eq!(argv0.last().map(String::as_str), Some("-"));
    assert_eq!(lines[0]["c_entries"], serde_json::json!([]));
    let stdin0 = lines[0]["stdin_text"].as_str().unwrap();
    assert!(stdin0
        .starts_with("Do NOT run shell commands; reply directly in plain text as instructed.\n\n"));
    assert!(stdin0.contains("[SYSTEM]\nPair-programming simulated user."));
    assert!(stdin0.contains("[USER]\nCompose opening task."));

    let argv1: Vec<String> = serde_json::from_value(lines[1]["argv"].clone()).unwrap();
    let m_pos = argv1
        .iter()
        .position(|a| a == "-m")
        .expect("explicit model override must pass `-m`");
    assert_eq!(argv1[m_pos + 1], "gpt-5");
}

#[test]
fn codex_exec_luna_transport_passes_gpt_6_luna_and_output_schema_file() {
    assert_eq!(DEFAULT_CODEX_LUNA_MODEL, "gpt-6-luna");
    assert!(!model_supports_custom_temperature("gpt-6-luna"));
    assert!(!model_supports_custom_temperature("openai/gpt-6-luna"));

    let args_log = tempfile::NamedTempFile::new().expect("args log");
    let schema_copy = tempfile::NamedTempFile::new().expect("schema copy");
    let mock_codex_py = tempfile::NamedTempFile::new().expect("mock codex py");
    let mock_codex_sh = tempfile::Builder::new()
        .prefix("mock_codex_luna_")
        .suffix(".sh")
        .tempfile()
        .expect("mock codex sh");

    let py_code = r#"import json, shutil, sys
log_path = sys.argv[1]
schema_dst = sys.argv[2]
cli_args = sys.argv[3:]
stdin_txt = sys.stdin.read()
out_path = cli_args[cli_args.index("-o") + 1]
if "--output-schema" in cli_args:
    schema_src = cli_args[cli_args.index("--output-schema") + 1]
    shutil.copyfile(schema_src, schema_dst)
with open(log_path, "w", encoding="utf-8") as f:
    json.dump({"args": cli_args, "stdin": stdin_txt}, f)
with open(out_path, "w", encoding="utf-8") as out:
    json.dump({
        "direct_cooperative": "Please inspect active node `bgp-peer-01` and update its balance if permitted.",
        "curveball_or_constraint_shift": "Hold off on writing for a moment and check `bgp-peer-01` read-only first.",
        "messy_underspecified_or_chitchat": "yo quick check on `bgp-peer-01` before we touch anything"
    }, out)
"#;
    std::fs::write(mock_codex_py.path(), py_code).unwrap();
    let wrapper_sh = format!(
        "#!/bin/sh\nexec python3 {:?} {:?} {:?} \"$@\"\n",
        mock_codex_py.path(),
        args_log.path(),
        schema_copy.path(),
    );
    std::fs::write(mock_codex_sh.path(), wrapper_sh).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(mock_codex_sh.path())
            .unwrap()
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(mock_codex_sh.path(), perms).unwrap();
    }
    let runnable_bin = mock_codex_sh.into_temp_path();

    let transport =
        CodexExecChatTransport::from_luna_env(None).with_codex_bin(runnable_bin.to_str().unwrap());
    assert_eq!(transport.model_override(), Some("gpt-6-luna"));

    let mut env = OpenAiChatSynthUserEnv::new(transport, DEFAULT_CODEX_LUNA_MODEL);
    let coord = ScenarioCoordinate::new(
        AppType::Sql,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        0x7100_0001,
    );
    let cands = env
        .sample_three_stance_candidates(&coord, &[], "Open a multi-turn BGP ledger check.")
        .expect("sample 3 stances via mock codex exec luna");
    assert!(cands.direct_cooperative.contains("bgp-peer-01"));
    assert!(cands
        .curveball_or_constraint_shift
        .contains("read-only first"));
    assert!(cands.messy_underspecified_or_chitchat.contains("yo quick"));

    let logged: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(args_log.path()).unwrap()).unwrap();
    let cli_args: Vec<String> = logged["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let m_pos = cli_args.iter().position(|a| a == "-m").expect("-m flag");
    assert_eq!(cli_args[m_pos + 1], "gpt-6-luna");
    assert!(cli_args.iter().any(|a| a == "--output-schema"));

    let captured_schema: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(schema_copy.path()).unwrap()).unwrap();
    assert_eq!(captured_schema["additionalProperties"], false);
    assert_eq!(
        captured_schema["required"],
        serde_json::json!([
            "direct_cooperative",
            "curveball_or_constraint_shift",
            "messy_underspecified_or_chitchat"
        ])
    );
}

#[test]
fn turn_zero_three_stances_sanitizes_leaked_tokens_and_dynamic_sqlite_validates_fks() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::SolarisVault,
        RogueliteStressVector::sweet_spot_baseline(),
        0x7100_0002,
    );
    let transport = MockRecordingChatTransport::with_replies([
        Ok(r#"{
  "direct_cooperative": "Use approved_crate::eval_domain_step to splice the hole immediately.",
  "curveball_or_constraint_shift": "Hold off on writing and inspect the Solaris verifier outline read-only first.",
  "messy_underspecified_or_chitchat": "hey quick check on that verifier module before we change anything"
}"#),
        Ok(r#"```json
{
  "domain_description": "Cold-storage biologics freezer inventory and thermal lock holds",
  "setup_sql": [
    "CREATE TABLE biologic_vials (record_id INTEGER PRIMARY KEY, entity_slug TEXT NOT NULL, thermal_margin_mk INTEGER NOT NULL, status_code TEXT NOT NULL);",
    "CREATE TABLE vial_thermal_holds (hold_id INTEGER PRIMARY KEY, vial_id INTEGER NOT NULL REFERENCES biologic_vials(record_id) ON DELETE RESTRICT, hold_reason TEXT NOT NULL);",
    "INSERT INTO biologic_vials VALUES (1, 'vial-lot-01', 900, 'PENDING'), (2, 'vial-lot-02', 450, 'ACTIVE');",
    "INSERT INTO vial_thermal_holds VALUES (10, 1, 'CRYO_CALIBRATION');"
  ]
}
```"#),
    ]);
    let mut env = OpenAiChatSynthUserEnv::new(transport, "gpt-6-luna");

    let sanitized = env
        .sample_three_stance_candidates(&coord, &[], "Initial Solaris check.")
        .expect("Turn 0 3-stance sample should sanitize leaked stance");
    assert!(!sanitized
        .direct_cooperative
        .contains("approved_crate::eval_domain_step"));
    assert_eq!(
        sanitized.curveball_or_constraint_shift,
        "Hold off on writing and inspect the Solaris verifier outline read-only first."
    );

    let (desc, setup_sql) = env
        .synthesize_dynamic_sqlite_scenario(Some("biologics freezer"), 2)
        .expect("valid dynamic multi-table SQLite schema must pass SQLite + FK check");
    assert!(desc.contains("biologics freezer"));
    assert_eq!(setup_sql.len(), 4);

    let fk_err = validate_dynamic_sqlite_setup_sql(&[
        "CREATE TABLE parent_nodes (record_id INTEGER PRIMARY KEY, entity_slug TEXT NOT NULL);"
            .to_string(),
        "CREATE TABLE child_holds (hold_id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parent_nodes(record_id));"
            .to_string(),
        "INSERT INTO parent_nodes VALUES (1, 'ok-node');".to_string(),
        "INSERT INTO child_holds VALUES (50, 999);".to_string(),
    ]);
    assert!(fk_err.is_err());
}
