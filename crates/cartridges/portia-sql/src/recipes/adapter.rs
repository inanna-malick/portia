//! One checkpoint-bound SQL recipe in the shared lowered-plan envelope.
use super::{SqlRecipe, TurnFramingRecipe};
use portia_arch::wire::deployment::{BankProtocol,BankRoutingPlan};
use super::elaborate::sql_fit_program;
use portia_core::{CartridgeBank,MountPolicy};
use std::collections::{BTreeMap, BTreeSet};
use portia_core::LayerIndex;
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
        if let Some(s)=&recipe.stance {
            let host=(2..=recipe.target_layer).rev().find(|&l|topology.layer_attention_kinds.get(l)==Some(&portia_core::LayerAttentionKind::GatedDeltaNet));
            if s.clipboard.as_ref().map(|card|card.layer.get())!=host || host.is_some() && !recipe.orient_router.margin_assists.contains_key(&super::EpistemicRuleTag::R8aWriteTargetRow) {
                return Err(V2CompilerError::WireIntegrity("SQL obligation clipboard and principal actuator disagree with measured topology".into()));
            }
        }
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

/// Route precisely the banks inhabited by authored leaves. A runtime phase with
/// no corresponding organ deliberately executes the stock model.
fn sql_bank_routing(recipe:&SqlRecipe) -> BankRoutingPlan {
    fn collect(c:&Circuit,mount:MountPolicy,banks:&mut BTreeSet<CartridgeBank>){
        match c {
            Circuit::Wire(w) => {
                if let MountPolicy::DynamicBank(bank) = mount { banks.insert(bank); }
                if let portia_compiler::ir::Organ::PinIntent { clipboard } = w.organ() {
                    for slot in &clipboard.slots { banks.extend(slot.phase_roles.keys().copied()); }
                }
            }
            Circuit::Mounted{span, inner}=>collect(inner,span.mount,banks),
            Circuit::Scoped{inner,..}=>collect(inner,mount,banks),
            Circuit::Seq(l,r)|Circuit::Parallel(l,r)|Circuit::Inhibit{high:l,low:r}=>{collect(l,mount,banks);collect(r,mount,banks);}
        }
    }
    let mut steered_banks=BTreeSet::new();
    collect(&recipe.circuit,MountPolicy::PermanentStatic,&mut steered_banks);
    let protocol=match recipe.turn_framing {
        TurnFramingRecipe::PostThinkDirect{}=>BankProtocol::QwenPostThinkDirect,
        TurnFramingRecipe::PreThinkWithPlan(_)=>BankProtocol::QwenPreThinkWithPlan,
    };
    let declared_base_passthrough_banks=protocol.reachable_banks().difference(&steered_banks).copied().collect();
    BankRoutingPlan{protocol,steered_banks,declared_base_passthrough_banks}
}

impl LoweredSqlCircuitPlan {
    pub(super) fn new(recipe: SqlRecipe, topology: PlanTopologyWitness) -> Result<Self, V2CompilerError> {
        Self::try_from(LoweredCircuitPlan {
            fitting: Some(sql_fit_program(&recipe,true)?),
            bank_routing: Some(sql_bank_routing(&recipe)),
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

    /// Bind each registered actuator to its measured pre-MLP host before publishing the capture.
    pub fn record_motor_rails(&mut self, motors: BTreeMap<String, LayerIndex>) -> Result<(), V2CompilerError> {
        let SqlPlanDomain::Sql(recipe) = &mut self.0.domain_spec;
        let Some(stance) = &mut recipe.stance else {
            return if motors.is_empty() { Ok(()) } else {
                Err(V2CompilerError::WireIntegrity("receiver rails supplied for an absent SQL stance".into()))
            };
        };
        let mut bound = stance.clone();
        bound.motor_rails = Some(motors);
        let (circuit, _) = super::build_sql_scale_circuit(
            recipe.scale_tier, &recipe.turn_framing, recipe.d_model, recipe.aux_layer, recipe.target_layer,
            &recipe.orient_router.margin_assists, Some(&bound), recipe.relay_layers.unwrap_or(super::SqlRelayLayers {next_gqa: None, next_deltanet: None}),
            &recipe.ribbon_bridge, recipe.gqa_habit_unblend.as_ref(), recipe.deltanet_observation.as_ref(),
            recipe.relational_epistemic_bridge.as_ref(), &recipe.shared_induction_ledges, &recipe.payload_diodes,
        )?;
        recipe.circuit = circuit;
        *stance = bound;
        Ok(())
    }

    pub(super) fn verify_motor_rails(&mut self, measured: BTreeMap<String, LayerIndex>) -> Result<(), V2CompilerError> {
        if let Some(recorded) = self.stance.as_ref().and_then(|s| s.motor_rails.as_ref()) {
            return if recorded == &measured { Ok(()) } else {
                Err(V2CompilerError::WireIntegrity("SQL motor layers differ from their registered physical receivers".into()))
            };
        }
        // The capture digest includes the historical recipe. Keep that wire body
        // verbatim, while its staged fit uses the physically inhabited organ types.
        self.record_motor_rails(measured)?;
        let SqlPlanDomain::Sql(recipe) = &mut self.0.domain_spec;
        if let Some(stance) = &mut recipe.stance { stance.motor_rails = None; }
        Ok(())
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
        let SqlPlanDomain::Sql(recipe)=&plan.domain_spec;
        if let Some(policy)=&plan.bank_routing {
            policy.validate()?;
            if *policy!=sql_bank_routing(recipe){
                return Err(V2CompilerError::WireIntegrity("SQL routing differs from the authored turn framing or mounted organs".into()));
            }
        }
        if let Some(fit)=&plan.fitting {
            if plan.bank_routing.is_none() || *fit!=sql_fit_program(recipe,fit.require_all_leaves)? || recipe.target_layer>=3 && recipe.stance.is_none(){
                return Err(V2CompilerError::WireIntegrity("SQL fitting requires authenticated calibration packs and bank routing".into()));
            }
        }
        plan.validate_v2()?;
        Ok(Self(plan))
    }
}
