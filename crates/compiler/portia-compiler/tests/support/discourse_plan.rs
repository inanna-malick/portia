//! Exact-BF16 discourse plans used to exercise widened and native category controls.
use portia_compiler::ir::{
    Circuit, CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, PlanTopologyWitness,
    StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};

pub fn exact_discourse_plan(
    topology: PlanTopologyWitness,
    static_mode: StaticPlacementMode,
    circuit: Circuit,
) -> LoweredCircuitPlan {
    LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors { static_mode },
        topology: Some(topology),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: Some(circuit),
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    }
}
