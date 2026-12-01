//! One checkpoint-bound SQL recipe in the shared lowered-plan envelope.
use super::SqlRecipe;
use portia_compiler::ir::lowered_plan::PlanDomain;
use portia_compiler::ir::{
    Circuit, CircuitPlacementKind, LoweredCircuitPlan, PlanTopologyWitness,
    SidecarBindingReceipt, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::V2CompilerError;
use portia_core::QueryLayout;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum SqlPlanDomain {
    Sql(SqlRecipe),
}

impl PlanDomain for SqlPlanDomain {
    fn embedded_circuit(&self) -> Option<&Circuit> {
        let Self::Sql(recipe) = self;
        Some(&recipe.circuit)
    }

    fn validate_topology(&self, topology: &PlanTopologyWitness) -> Result<(), V2CompilerError> {
        let Self::Sql(recipe) = self;
        if recipe.gqa_habit_unblend.as_ref().is_some_and(|plan| plan.enabled)
            && (topology.query_layout == QueryLayout::Plain || topology.passthrough_rotary_dim == 0)
        {
            return Err(V2CompilerError::UnsupportedTopologyOrgan {
                organ: "GqaHabitGateUnblendPlan".into(),
                model_family: topology.compatibility.canonical_model_family().to_string(),
                reason: "requires interleaved output gate and a passthrough rotary tail".into(),
            });
        }
        Ok(())
    }
}

/// The SQL body deterministically reconstructs its circuit. The envelope retains the
/// topology used at lowering and the original capture and sidecar receipts on export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SqlPlanEnvelope")]
pub struct LoweredSqlCircuitPlan(LoweredCircuitPlan<SqlPlanDomain>);

#[derive(Deserialize)]
struct SqlPlanEnvelope {
    #[serde(flatten)]
    plan: LoweredCircuitPlan<SqlPlanDomain>,
    #[serde(flatten)]
    excess: std::collections::BTreeMap<String, serde::de::IgnoredAny>,
}

impl TryFrom<SqlPlanEnvelope> for LoweredSqlCircuitPlan {
    type Error = V2CompilerError;
    fn try_from(envelope: SqlPlanEnvelope) -> Result<Self, Self::Error> {
        if let Some(field) = envelope.excess.keys().next() {
            return Err(V2CompilerError::InvalidConfig {
                context: "SQL circuit plan envelope", reason: format!("unknown field {field:?}"),
            });
        }
        Self::try_from(envelope.plan)
    }
}

impl LoweredSqlCircuitPlan {
    pub(super) fn new(recipe: SqlRecipe, topology: PlanTopologyWitness) -> Result<Self, V2CompilerError> {
        Self::try_from(LoweredCircuitPlan {
            fitting: None,
            bank_routing: None,
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: Some(topology),
            domain_spec: SqlPlanDomain::Sql(recipe),
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        })
    }

    pub fn lowered(&self) -> &LoweredCircuitPlan<SqlPlanDomain> { &self.0 }

    pub fn topology(&self) -> &PlanTopologyWitness {
        self.0.topology.as_ref().expect("SQL construction validates checkpoint topology")
    }

    pub fn sidecar_bindings(&self) -> &[SidecarBindingReceipt] {
        &self.0.sidecar_bindings
    }

    pub fn bind_capture_sidecar(&mut self, receipt: SidecarBindingReceipt) -> Result<(), V2CompilerError> {
        match self.0.sidecar_bindings.as_slice() {
            [] => self.0.sidecar_bindings.push(receipt),
            [bound] if bound == &receipt => {}
            _ => return Err(V2CompilerError::InvalidConfig {
                context: "SQL activation sidecar", reason: "receipt differs from the measured capture".into(),
            }),
        }
        Ok(())
    }
}

impl std::ops::Deref for LoweredSqlCircuitPlan {
    type Target = SqlRecipe;
    fn deref(&self) -> &Self::Target {
        let SqlPlanDomain::Sql(recipe) = &self.0.domain_spec;
        recipe
    }
}

impl TryFrom<LoweredCircuitPlan<SqlPlanDomain>> for LoweredSqlCircuitPlan {
    type Error = V2CompilerError;
    fn try_from(plan: LoweredCircuitPlan<SqlPlanDomain>) -> Result<Self, Self::Error> {
        if plan.circuit.is_some() || plan.topology.is_none() || plan.placement != CircuitPlacementKind::DynamicRuntimeSpan {
            return Err(V2CompilerError::InvalidConfig {
                context: "LoweredSqlCircuitPlan",
                reason: "SQL requires dynamic runtime placement, a measured topology and a single recipe-derived circuit".into(),
            });
        }
        if plan.sidecar_bindings.len() > 1 {
            return Err(V2CompilerError::InvalidConfig {
                context: "SQL activation sidecar", reason: "a capture describes one activation archive".into(),
            });
        }
        plan.validate_v2()?;
        Ok(Self(plan))
    }
}
