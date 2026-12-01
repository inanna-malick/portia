use super::*;
use portia_compiler::ir::{SidecarBindingReceipt, CIRCUIT_PLAN_V2_SCHEMA_VERSION};

#[test]
fn measured_sql_envelope_retains_its_domain_topology_and_bytes_across_tiers() {
    for (family, width, aux, target) in [
        ("Qwen/Qwen3.5-0.8B-Base", 1024, Some(15), 22),
        ("Qwen/Qwen3.5-2B-Base", 2048, None, 22),
        ("Qwen/Qwen3.5-4B-Base", 2560, Some(23), 30),
        ("Qwen/Qwen3.5-9B-Base", 4096, Some(23), 30),
    ] {
        let mut plan = super::tests::test_plan(Some(family), width, aux, target, None).unwrap();
        let receipt = SidecarBindingReceipt {
            sidecar_rel_path: "capture.safetensors".into(),
            raw_safetensors_sha256: "0a".repeat(32),
            logical_capture_sha256: "cd".repeat(32),
        };
        plan.bind_capture_sidecar(receipt.clone()).unwrap();
        let wire = serde_json::to_value(&plan).unwrap();
        assert_eq!(wire["schema_version"], CIRCUIT_PLAN_V2_SCHEMA_VERSION);
        assert_eq!(wire["domain_spec"]["domain"], "sql");
        assert!(wire.get("circuit").is_none());
        assert!(wire["domain_spec"].get("circuit").is_none());
        let decoded: LoweredSqlCircuitPlan = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(decoded, plan);
        assert_eq!(decoded.sidecar_bindings(), &[receipt]);
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("capture.json");
        for (name, corrupt) in [
            ("missing envelope", wire["domain_spec"].clone()),
            ("legacy wrapper", { let mut bad = wire.clone(); bad["domain_spec"] = serde_json::json!({"domain":"sql","legacy_sql_plan":wire["domain_spec"]}); bad }),
            ("external circuit override", { let mut bad = wire.clone(); bad["circuit"] = serde_json::to_value(&plan.circuit).unwrap(); bad }),
            ("wrong domain", { let mut bad = wire.clone(); bad["domain_spec"]["domain"] = "category_reduction".into(); bad }),
            ("stale causal stage count", { let mut bad = wire.clone(); bad["domain_spec"]["causal_stage_count"] = (plan.causal_stage_count + 1).into(); bad }),
            ("incompatible native layout", { let mut bad = wire.clone(); bad["topology"]["query_layout"] = serde_json::to_value(portia_core::QueryLayout::Plain).unwrap(); bad["topology"]["passthrough_rotary_dim"] = 0.into(); bad }),
        ] {
            std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"lowered_circuit_plan":corrupt})).unwrap()).unwrap();
            assert!(read_sql_capture(&path).is_err(), "{name}");
        }
    }
}

#[test]
fn capture_export_checks_raw_and_logical_sidecar_receipts() {
    use portia_compiler::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
    use std::collections::BTreeMap;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let matrix = dir.path().join("measured.safetensors");
    let rows = vec![vec![1.0, -0.0]];
    write_f64_row_matrices_sidecar(&matrix, &BTreeMap::from([("activations.22".into(), rows.as_slice())])).unwrap();
    let actual = portia_compiler::numerics::activation_sidecar::activation_sidecar_digests(&matrix).unwrap();
    let plan = super::tests::test_plan(None, 128, None, 22, None).unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    let mut capture = serde_json::json!({
        "lowered_circuit_plan":plan,
        "activations_safetensors":"measured.safetensors",
        "activations_safetensors_sha256":actual.bytes_sha256,
    });
    let read = |capture: &serde_json::Value| {
        std::fs::write(&path, serde_json::to_vec(capture).unwrap()).unwrap();
        sql_circuit_plan_from_capture_json(&path, Some(&tokenizer), CaptureRecipeSelection::Recorded)
    };
    let (bound, _) = read(&capture).unwrap();
    assert_eq!(bound.sidecar_bindings()[0].logical_capture_sha256, actual.logical_sha256);
    capture["lowered_circuit_plan"] = serde_json::to_value(bound).unwrap();
    assert!(read(&capture).is_ok());
    // The original worker bytes and its activation archive suffice for recorded export after a move.
    let bytes = include_bytes!("../../tests/fixtures/sql_recipe_tokenizer.json");
    let tokenizer_binding = portia_arch::bpe_encoder::TokenizerBinding::publish(&path, bytes).unwrap();
    capture.as_object_mut().unwrap().extend(serde_json::to_value(tokenizer_binding).unwrap().as_object().unwrap().clone());
    std::fs::write(&path, serde_json::to_vec(&capture).unwrap()).unwrap();
    let out = dir.path().join("published-plan.json");
    let published = emit_sql_circuit_plan_from_capture_json(&path, &out).unwrap();
    assert_eq!(serde_json::to_value(published).unwrap(), capture["lowered_circuit_plan"]);
    for input in [matrix.clone(), dir.path().join(capture["effective_tokenizer"].as_str().unwrap())] {
        let link = input.with_extension("hardlink");
        std::fs::hard_link(&input, &link).unwrap();
        assert!(emit_sql_circuit_plan_from_capture_json(&path, &link).is_err());
        assert_eq!(std::fs::read(&input).unwrap(), std::fs::read(&link).unwrap());
    }
    for key in ["logical_capture_sha256", "raw_safetensors_sha256"] {
        let mut changed = capture.clone();
        changed["lowered_circuit_plan"]["sidecar_bindings"][0][key] = "ab".repeat(32).into();
        assert!(read(&changed).is_err(), "forged {key}");
    }
}
