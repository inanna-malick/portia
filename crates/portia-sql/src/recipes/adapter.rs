//! Lossless SQL v1 payload inside the domain-parametric v2 envelope.
use super::{LoweredSqlCircuitPlan, SQL_CIRCUIT_PLAN_SCHEMA_VERSION};
use portia_compiler::ir::lowered_plan::PlanDomain;
use portia_compiler::ir::{
    Circuit, CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, PlanTopologyWitness,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::V2CompilerError;
use portia_core::QueryLayout;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum SqlPlanDomain {
    Sql {
        legacy_sql_plan: Box<LoweredSqlCircuitPlan>,
    },
    #[serde(untagged)]
    Other(CircuitDomainSpec),
}

impl PlanDomain for SqlPlanDomain {
    fn embedded_circuit(&self) -> Option<&Circuit> {
        match self {
            Self::Sql { legacy_sql_plan } => Some(&legacy_sql_plan.circuit),
            Self::Other(_) => None,
        }
    }
    fn validate_topology(&self, topo: &PlanTopologyWitness) -> Result<(), V2CompilerError> {
        if let Self::Sql { legacy_sql_plan } = self {
            if legacy_sql_plan
                .gqa_habit_unblend
                .as_ref()
                .is_some_and(|plan| plan.enabled)
                && (topo.query_layout == QueryLayout::Plain || topo.passthrough_rotary_dim == 0)
            {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: "GqaHabitGateUnblendPlan".into(), model_family: topo.compatibility.canonical_model_family().to_string(),
                    reason: "gqa_habit_unblend requires QueryLayout::InterleavedOutputGate and passthrough_rotary_dim > 0".into(),
                });
            }
        }
        Ok(())
    }
}

impl From<LoweredSqlCircuitPlan> for LoweredCircuitPlan<SqlPlanDomain> {
    fn from(plan: LoweredSqlCircuitPlan) -> Self {
        Self {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: None,
            domain_spec: SqlPlanDomain::Sql {
                legacy_sql_plan: Box::new(plan),
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        }
    }
}
impl TryFrom<LoweredCircuitPlan<SqlPlanDomain>> for LoweredSqlCircuitPlan {
    type Error = V2CompilerError;
    fn try_from(plan: LoweredCircuitPlan<SqlPlanDomain>) -> Result<Self, Self::Error> {
        if plan.schema_version == CIRCUIT_PLAN_V2_SCHEMA_VERSION {
            if let SqlPlanDomain::Sql { legacy_sql_plan } = plan.domain_spec {
                if legacy_sql_plan.schema_version == SQL_CIRCUIT_PLAN_SCHEMA_VERSION {
                    return Ok(*legacy_sql_plan);
                }
            }
        }
        Err(V2CompilerError::InvalidConfig {
            context: "LoweredSqlCircuitPlan::try_from",
            reason: "expected a v2 plan carrying a v1 SQL payload".into(),
        })
    }
}
