use super::*;
use portia_compiler::ir::{
    CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, PlanTopologyWitness, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, QueryLayout, RmsNormWeightConvention,
};
const DUMMY_CFG_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const DUMMY_TOK_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";
fn qwen_topo(
    family: &str,
    rmsnorm_convention: RmsNormWeightConvention,
    query_layout: QueryLayout,
    layer_attention_kinds: Vec<LayerAttentionKind>,
    passthrough_rotary_dim: usize,
) -> PlanTopologyWitness {
    PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(
            family,
            DUMMY_CFG_SHA,
            DUMMY_TOK_SHA,
            ComputeDtype::Bfloat16,
            None,
        )
        .expect("valid compatibility key"),
        rmsnorm_convention,
        query_layout,
        layer_attention_kinds,
        tie_word_embeddings: true,
        passthrough_rotary_dim,
    }
}

fn qwen3_dense_topo(num_layers: usize) -> PlanTopologyWitness {
    qwen_topo(
        "Qwen/Qwen3-0.6B-Base",
        RmsNormWeightConvention::DirectWeight,
        QueryLayout::Plain,
        vec![LayerAttentionKind::FullGqa; num_layers],
        0,
    )
}

#[test]
fn sql_plan_round_trips_losslessly_and_rejects_non_sql_or_bad_version() {
    let sql_plan =
        elaborate_sql_scale_circuit_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 1024, None, 22, None).unwrap();
    let lifted = LoweredCircuitPlan::from(sql_plan.clone());
    let json = serde_json::to_string(&lifted).unwrap();
    let parsed: LoweredCircuitPlan<SqlPlanDomain> = serde_json::from_str(&json).unwrap();
    assert_eq!(lifted, parsed);
    let projected = LoweredSqlCircuitPlan::try_from(parsed).unwrap();
    assert_eq!(projected, sql_plan);

    let mut bad_ver = LoweredCircuitPlan::from(sql_plan);
    bad_ver.schema_version = "portia-circuit-plan-v0".to_string();
    assert!(matches!(
        LoweredSqlCircuitPlan::try_from(bad_ver),
        Err(V2CompilerError::InvalidConfig { .. })
    ));

    let non_sql = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::DynamicRuntimeSpan,
        topology: None,
        domain_spec: SqlPlanDomain::Other(CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        }),
        circuit: None,
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };
    assert!(matches!(
        LoweredSqlCircuitPlan::try_from(non_sql),
        Err(V2CompilerError::InvalidConfig { .. })
    ));
}

#[test]
fn lowered_sql_circuit_plan_roundtrips_losslessly_across_all_tiers_and_rejects_non_sql() {
    let cases = [
        (
            "Qwen/Qwen3.5-0.8B-Base",
            1024usize,
            Some(15usize),
            22usize,
            ModelScaleTier::Sub1B,
        ),
        (
            "Qwen/Qwen3.5-0.8B-Base",
            1024usize,
            None,
            22usize,
            ModelScaleTier::Sub1B,
        ),
        (
            "Qwen/Qwen3.5-2B-Base",
            2048usize,
            Some(15usize),
            22usize,
            ModelScaleTier::Mid2B,
        ),
        (
            "Qwen/Qwen3.5-4B-Base",
            2560usize,
            Some(23usize),
            30usize,
            ModelScaleTier::Mid4B,
        ),
        (
            "Qwen/Qwen3.5-9B-Base",
            4096usize,
            Some(23usize),
            30usize,
            ModelScaleTier::Large9BPlus,
        ),
    ];

    for (family, d_model, aux_layer, target_layer, expected_tier) in cases {
        let sql_plan = elaborate_sql_scale_circuit_plan(Some(family), d_model, aux_layer, target_layer, None)
            .expect("elaborate SQL circuit plan");
        assert_eq!(sql_plan.scale_tier, expected_tier);

        let v2 = LoweredCircuitPlan::from(sql_plan.clone());
        assert_eq!(v2.schema_version, CIRCUIT_PLAN_V2_SCHEMA_VERSION);
        assert!(matches!(v2.placement, CircuitPlacementKind::DynamicRuntimeSpan));
        assert!(matches!(v2.domain_spec, SqlPlanDomain::Sql { .. }));

        let v2_json = serde_json::to_string(&v2).expect("serialize LoweredCircuitPlan v2");
        let v2_parsed: LoweredCircuitPlan<SqlPlanDomain> =
            serde_json::from_str(&v2_json).expect("deserialize LoweredCircuitPlan v2");
        let projected = LoweredSqlCircuitPlan::try_from(v2_parsed)
            .expect("project Sql LoweredCircuitPlan back to LoweredSqlCircuitPlan");
        assert_eq!(projected, sql_plan, "lossless round-trip failed on {family}");
        assert_eq!(
            serde_json::to_value(&projected).unwrap(),
            serde_json::to_value(&sql_plan).unwrap()
        );
    }

    for non_sql_domain in [
        CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: Some("obj".to_string()),
            require_exact_bf16_zero: true,
        },
        CircuitDomainSpec::CategoryReduction {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        CircuitDomainSpec::Custom {
            domain_name: "garak_static".to_string(),
            metadata: BTreeMap::from([("probe".to_string(), "snowball".to_string())]),
        },
    ] {
        let wire_domain = serde_json::to_value(&non_sql_domain).unwrap();
        let domain_spec = SqlPlanDomain::Other(non_sql_domain);
        assert_eq!(serde_json::to_value(&domain_spec).unwrap(), wire_domain);
        assert_eq!(serde_json::from_value::<SqlPlanDomain>(wire_domain).unwrap(), domain_spec);
        let non_sql = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: None,
            domain_spec,
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        assert!(
            LoweredSqlCircuitPlan::try_from(non_sql).is_err(),
            "non-Sql domain must fail try_into_sql_plan()"
        );
    }
}

#[test]
fn lifted_sql_rejects_static_qwen3() {
    // Also verify lifted SQL dynamic plan fails when targeted at StaticHfSafetensors on Qwen3:
    let sql_plan =
        elaborate_sql_scale_circuit_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 1024, Some(3), 6, None).unwrap();
    let mut bad_sql_v2 = LoweredCircuitPlan::from(sql_plan);
    bad_sql_v2.placement = CircuitPlacementKind::StaticHfSafetensors {
        static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 16 },
    };
    bad_sql_v2.topology = Some(qwen3_dense_topo(8));
    assert!(matches!(
        bad_sql_v2.validate_topology_and_placement(),
        Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
    ));
}

#[test]
fn capture_import_validates_embedded_plan_before_compilation() {
    let plan = elaborate_sql_scale_circuit_plan(None, 128, None, 22, None).unwrap();
    let mut capture = serde_json::json!({"lowered_circuit_plan": plan});
    let wire = &mut capture["lowered_circuit_plan"];
    wire["shared_induction_ledges"] = serde_json::json!([]);
    wire["gqa_habit_unblend"]["rules_by_disposition"].as_object_mut().unwrap().remove("keep_open").unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("capture.json");
    let raw_plan = serde_json::to_string_pretty(wire).unwrap();
    std::fs::write(&path, format!(r#"{{"lowered_circuit_plan":{raw_plan}}}"#)).unwrap();
    let imported = read_sql_capture(&path).unwrap();
    assert_eq!(imported.lowered_circuit_plan.unwrap().get(), raw_plan);
    capture["lowered_circuit_plan"]["causal_stage_count"] = serde_json::json!(plan.causal_stage_count + 1);
    std::fs::write(&path, serde_json::to_vec(&capture).unwrap()).unwrap();
    assert!(read_sql_capture(&path).is_err());
}
