//! Versioned domain-parametric lowered circuit plan (`portia-circuit-plan-v2`) unifying
//! static HuggingFace `.safetensors` edits, branchless fixed-tensor runtime mux banks, and
//! dynamic `SpanCartridge` mounts while preserving lossless round-trip compatibility with
//! shipped `Qwen3.5` `LoweredSqlCircuitPlan` artifacts (`ir::lowered_plan`).

use crate::error::V2CompilerError;
use crate::ir::scale_recipe::{LoweredSqlCircuitPlan, SQL_CIRCUIT_PLAN_SCHEMA_VERSION};
use crate::ir::{CaptureStageSpec, Circuit, HostSpan, Organ, WireLeaf};
use crate::numerics::{canonicalize_zero_f64, read_activation_sidecar_with_sha256};
use portia_core::{
    CheckpointCompatibilityKey, LayerAttentionKind, MountPolicy, QueryLayout,
    RmsNormWeightConvention,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

pub const CIRCUIT_PLAN_V2_SCHEMA_VERSION: &str = "portia-circuit-plan-v2";

/// Physical execution / deployment target for a lowered circuit plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "placement_kind", rename_all = "snake_case")]
pub enum CircuitPlacementKind {
    StaticHfSafetensors {
        static_mode: StaticPlacementMode,
    },
    FixedTensorExecutor {
        executor_id: String,
        max_state_registers: usize,
    },
    DynamicRuntimeSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "static_mode", rename_all = "snake_case")]
pub enum StaticPlacementMode {
    WidenedMlp { widened_slots: usize },
    ZeroWidenIdentity { widened_slots: usize },
    NativeSlotReplace,
    ProjectedDenseAndVocab,
}

/// Cryptographic binding pairing logical capture matrix SHA-256 with raw `.safetensors` file SHA-256 (`R2-23`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarBindingReceipt {
    pub sidecar_rel_path: String,
    pub raw_safetensors_sha256: String,
    pub logical_capture_sha256: String,
}

/// Domain payload tag carried inside [`LoweredCircuitPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum CircuitDomainSpec {
    Sql {
        legacy_sql_plan: Box<LoweredSqlCircuitPlan>,
    },
    CategoryDiscourse {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    CategoryReduction {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    Custom {
        domain_name: String,
        metadata: BTreeMap<String, String>,
    },
}

impl CircuitDomainSpec {
    const fn domain_label(&self) -> &'static str {
        match self {
            Self::Sql { .. } => "sql",
            Self::CategoryDiscourse { .. } => "category_discourse",
            Self::CategoryReduction { .. } => "category_reduction",
            Self::Custom { .. } => "custom",
        }
    }
}

/// Topology capability snapshot validated at lowering time (`Qwen3` vs `Qwen3.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanTopologyWitness {
    pub compatibility: CheckpointCompatibilityKey,
    pub rmsnorm_convention: RmsNormWeightConvention,
    pub query_layout: QueryLayout,
    pub layer_attention_kinds: Vec<LayerAttentionKind>,
    pub tie_word_embeddings: bool,
    pub passthrough_rotary_dim: usize,
}

/// Versioned domain-parametric lowered circuit plan (`v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoweredCircuitPlan {
    pub schema_version: String,
    pub placement: CircuitPlacementKind,
    pub topology: Option<PlanTopologyWitness>,
    pub domain_spec: CircuitDomainSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit: Option<Circuit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_stages: Vec<CaptureStageSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecar_bindings: Vec<SidecarBindingReceipt>,
}

const fn organ_tag(organ: &Organ) -> &'static str {
    match organ {
        Organ::ResidualRotation { .. } => "ResidualRotation",
        Organ::SubmergedPointer { .. } => "SubmergedPointer",
        Organ::EpistemicStamp { .. } => "EpistemicStamp",
        Organ::EpistemicRead { .. } => "EpistemicRead",
        Organ::DeltaNetControl { .. } => "DeltaNetControl",
        Organ::ReflexGateClamp { .. } => "ReflexGateClamp",
    }
}

fn validate_static_span(span: &HostSpan, model_family: &str) -> Result<(), V2CompilerError> {
    if let MountPolicy::DynamicBank(bank) = span.mount {
        return Err(V2CompilerError::UnsupportedTopologyOrgan {
            organ: format!("DynamicBank({})", bank.wire_key()),
            model_family: model_family.to_string(),
            reason: "StaticHfSafetensors placement forbids dynamic runtime bank switches"
                .to_string(),
        });
    }
    if span.mode_grammar.is_some() {
        return Err(V2CompilerError::UnsupportedTopologyOrgan {
            organ: "ModeGrammarBinding".to_string(),
            model_family: model_family.to_string(),
            reason: "StaticHfSafetensors placement forbids runtime mode grammars".to_string(),
        });
    }
    Ok(())
}

fn validate_leaf_topology(
    leaf: &WireLeaf,
    topo: &PlanTopologyWitness,
    model_family: &str,
) -> Result<(), V2CompilerError> {
    let num_layers = topo.layer_attention_kinds.len();
    let host_layer = leaf.host_mlp_layer().get();
    let name = organ_tag(leaf.organ());
    if num_layers == 0 || host_layer >= num_layers {
        return Err(V2CompilerError::UnsupportedTopologyOrgan {
            organ: name.to_string(),
            model_family: model_family.to_string(),
            reason: format!(
                "host_mlp_layer {host_layer} is out of range for topology num_layers={num_layers}"
            ),
        });
    }

    match leaf.organ() {
        Organ::ResidualRotation { .. } => Ok(()),
        Organ::ReflexGateClamp { target, .. } => {
            let target_mlp = target.target_mlp().get();
            if target_mlp >= num_layers {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: format!(
                        "target_mlp {target_mlp} is out of range for topology num_layers={num_layers}"
                    ),
                });
            }
            Ok(())
        }
        Organ::DeltaNetControl { window, .. } => {
            let target_dn = window.target_deltanet().get();
            match topo.layer_attention_kinds.get(target_dn) {
                Some(LayerAttentionKind::GatedDeltaNet) => Ok(()),
                Some(LayerAttentionKind::FullGqa) => {
                    Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: name.to_string(),
                        model_family: model_family.to_string(),
                        reason: format!(
                            "DeltaNetControl target layer {target_dn} is FullGqa rather than GatedDeltaNet"
                        ),
                    })
                }
                None => Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: format!(
                        "DeltaNetControl target layer {target_dn} is out of range (num_layers={num_layers})"
                    ),
                }),
            }
        }
        Organ::SubmergedPointer { window, .. } => {
            let target_gqa = window.target_gqa().get();
            match topo.layer_attention_kinds.get(target_gqa) {
                Some(LayerAttentionKind::FullGqa) => {}
                Some(LayerAttentionKind::GatedDeltaNet) => {
                    return Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: name.to_string(),
                        model_family: model_family.to_string(),
                        reason: format!(
                            "SubmergedPointer target layer {target_gqa} is GatedDeltaNet rather than FullGqa"
                        ),
                    });
                }
                None => {
                    return Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: name.to_string(),
                        model_family: model_family.to_string(),
                        reason: format!(
                            "SubmergedPointer target layer {target_gqa} is out of range (num_layers={num_layers})"
                        ),
                    });
                }
            }
            if topo.query_layout == QueryLayout::Plain {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: "SubmergedPointer requires QueryLayout::InterleavedOutputGate, got QueryLayout::Plain"
                        .to_string(),
                });
            }
            if topo.passthrough_rotary_dim == 0 {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: "SubmergedPointer requires passthrough_rotary_dim > 0".to_string(),
                });
            }
            Ok(())
        }
        Organ::EpistemicStamp { bus, .. } | Organ::EpistemicRead { bus, .. } => {
            let target_gqa = bus.window().target_gqa().get();
            match topo.layer_attention_kinds.get(target_gqa) {
                Some(LayerAttentionKind::FullGqa) => {}
                Some(LayerAttentionKind::GatedDeltaNet) => {
                    return Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: name.to_string(),
                        model_family: model_family.to_string(),
                        reason: format!(
                            "{name} target layer {target_gqa} is GatedDeltaNet rather than FullGqa"
                        ),
                    });
                }
                None => {
                    return Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: name.to_string(),
                        model_family: model_family.to_string(),
                        reason: format!(
                            "{name} target layer {target_gqa} is out of range (num_layers={num_layers})"
                        ),
                    });
                }
            }
            if topo.query_layout == QueryLayout::Plain {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: format!(
                        "{name} requires QueryLayout::InterleavedOutputGate, got QueryLayout::Plain"
                    ),
                });
            }
            if topo.passthrough_rotary_dim == 0 {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.to_string(),
                    model_family: model_family.to_string(),
                    reason: format!("{name} requires passthrough_rotary_dim > 0"),
                });
            }
            Ok(())
        }
    }
}

fn validate_circuit_subtree(
    circuit: &Circuit,
    current_span: &HostSpan,
    is_static_hf: bool,
    topo: Option<&PlanTopologyWitness>,
    model_family: &str,
) -> Result<(), V2CompilerError> {
    match circuit {
        Circuit::Wire(leaf) => {
            if is_static_hf {
                validate_static_span(current_span, model_family)?;
            }
            if let Some(t) = topo {
                validate_leaf_topology(leaf, t, model_family)?;
            }
            Ok(())
        }
        Circuit::Parallel(lhs, rhs) | Circuit::Seq(lhs, rhs) => {
            validate_circuit_subtree(lhs, current_span, is_static_hf, topo, model_family)?;
            validate_circuit_subtree(rhs, current_span, is_static_hf, topo, model_family)
        }
        Circuit::Inhibit { high, low } => {
            validate_circuit_subtree(high, current_span, is_static_hf, topo, model_family)?;
            validate_circuit_subtree(low, current_span, is_static_hf, topo, model_family)
        }
        Circuit::Mounted { span, inner } => {
            if is_static_hf {
                validate_static_span(span, model_family)?;
            }
            validate_circuit_subtree(inner, span, is_static_hf, topo, model_family)
        }
        Circuit::Scoped { inner, .. } => {
            validate_circuit_subtree(inner, current_span, is_static_hf, topo, model_family)
        }
    }
}

impl LoweredCircuitPlan {
    /// Lift an existing `Qwen3.5` [`LoweredSqlCircuitPlan`] losslessly into `v2`.
    #[must_use]
    pub fn from_sql_plan(sql_plan: LoweredSqlCircuitPlan) -> Self {
        Self {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: None,
            domain_spec: CircuitDomainSpec::Sql {
                legacy_sql_plan: Box::new(sql_plan),
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        }
    }

    /// Project a `Sql`-domain [`LoweredCircuitPlan`] back to [`LoweredSqlCircuitPlan`].
    pub fn try_into_sql_plan(self) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
        if self.schema_version != CIRCUIT_PLAN_V2_SCHEMA_VERSION {
            return Err(V2CompilerError::InvalidConfig {
                context: "LoweredCircuitPlan::try_into_sql_plan",
                reason: format!(
                    "expected schema_version {CIRCUIT_PLAN_V2_SCHEMA_VERSION:?}, got {:?}",
                    self.schema_version
                ),
            });
        }
        match self.domain_spec {
            CircuitDomainSpec::Sql { legacy_sql_plan } => {
                if legacy_sql_plan.schema_version != SQL_CIRCUIT_PLAN_SCHEMA_VERSION {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "LoweredCircuitPlan::try_into_sql_plan",
                        reason: format!(
                            "expected SQL schema_version {SQL_CIRCUIT_PLAN_SCHEMA_VERSION:?}, got {:?}",
                            legacy_sql_plan.schema_version
                        ),
                    });
                }
                Ok(*legacy_sql_plan)
            }
            other => Err(V2CompilerError::InvalidConfig {
                context: "LoweredCircuitPlan::try_into_sql_plan",
                reason: format!(
                    "expected `sql` domain_spec, got `{}`",
                    other.domain_label()
                ),
            }),
        }
    }

    /// Validate that every organ in `self.circuit` is supported by `self.topology` (rejecting
    /// `DeltaNet` organs on pure-GQA `Qwen3`, `InterleavedOutputGate` on `Plain` Q, and
    /// unrotated-tail pointers when `passthrough_rotary_dim == 0`, and rejecting runtime
    /// grammars/bank switches when `placement` is `StaticHfSafetensors`).
    pub fn validate_topology_and_placement(&self) -> Result<(), V2CompilerError> {
        if self.schema_version != CIRCUIT_PLAN_V2_SCHEMA_VERSION {
            return Err(V2CompilerError::InvalidConfig {
                context: "LoweredCircuitPlan::validate_topology_and_placement",
                reason: format!(
                    "expected schema_version {CIRCUIT_PLAN_V2_SCHEMA_VERSION:?}, got {:?}",
                    self.schema_version
                ),
            });
        }

        let is_static_hf = matches!(
            self.placement,
            CircuitPlacementKind::StaticHfSafetensors { .. }
        );
        let model_family = self.topology.as_ref().map_or_else(
            || "static_hf_safetensors".to_string(),
            |t| t.compatibility.canonical_model_family().to_string(),
        );
        let default_span = HostSpan::new(MountPolicy::PermanentStatic);

        if let Some(ref circuit) = self.circuit {
            validate_circuit_subtree(
                circuit,
                &default_span,
                is_static_hf,
                self.topology.as_ref(),
                &model_family,
            )?;
        }
        if let CircuitDomainSpec::Sql { ref legacy_sql_plan } = self.domain_spec {
            if self.circuit.is_none() {
                validate_circuit_subtree(
                    &legacy_sql_plan.circuit,
                    &default_span,
                    is_static_hf,
                    self.topology.as_ref(),
                    &model_family,
                )?;
            }
            if let Some(ref topo) = self.topology {
                if legacy_sql_plan
                    .gqa_habit_unblend
                    .as_ref()
                    .is_some_and(|u| u.enabled)
                    && (topo.query_layout == QueryLayout::Plain
                        || topo.passthrough_rotary_dim == 0)
                {
                    return Err(V2CompilerError::UnsupportedTopologyOrgan {
                        organ: "GqaHabitGateUnblendPlan".to_string(),
                        model_family,
                        reason: "gqa_habit_unblend requires QueryLayout::InterleavedOutputGate and passthrough_rotary_dim > 0".to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Strict `v2` lowered-plan check requiring `topology` and `circuit` on non-`ZeroWidenIdentity`
    /// plans under production readout rules (`allow_synthetic_fixture_targets == false`).
    pub fn validate_v2(&self) -> Result<(), V2CompilerError> {
        self.validate_v2_for_compile(false, false)
    }

    /// Validate a `portia-circuit-plan-v2` plan for compilation:
    /// - Enforces all organ/mount/topology invariants via [`Self::validate_topology_and_placement`],
    /// - Rejects `widened_slots == 0` on `WidenedMlp` and `ZeroWidenIdentity`, and
    /// - On non-`ZeroWidenIdentity` plans, requires `self.topology.is_some()` (unless
    ///   `allow_synthetic_fixture_targets` is set) and `self.circuit.is_some()` (or explicit
    ///   category slot obligations / legacy `Sql` circuit).
    pub fn validate_v2_for_compile(
        &self,
        allow_synthetic_fixture_targets: bool,
        has_explicit_obligations: bool,
    ) -> Result<(), V2CompilerError> {
        const CTX: &str = "LoweredCircuitPlan::validate_v2";
        self.validate_topology_and_placement()?;

        let is_zero_widen = match &self.placement {
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots },
            } => {
                if *widened_slots == 0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: CTX,
                        reason: "ZeroWidenIdentity widened_slots must be > 0".to_string(),
                    });
                }
                true
            }
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots },
            } => {
                if *widened_slots == 0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: CTX,
                        reason: "WidenedMlp widened_slots must be > 0".to_string(),
                    });
                }
                false
            }
            CircuitPlacementKind::FixedTensorExecutor {
                executor_id,
                max_state_registers,
            } => {
                if executor_id.trim().is_empty() || *max_state_registers == 0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: CTX,
                        reason: "FixedTensorExecutor requires non-empty executor_id and max_state_registers > 0"
                            .to_string(),
                    });
                }
                false
            }
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode:
                    StaticPlacementMode::NativeSlotReplace
                    | StaticPlacementMode::ProjectedDenseAndVocab,
            }
            | CircuitPlacementKind::DynamicRuntimeSpan => false,
        };

        if !is_zero_widen {
            if !allow_synthetic_fixture_targets && self.topology.is_none() {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: "non-ZeroWidenIdentity v2 plan requires `topology` unless allow_synthetic_fixture_targets=true"
                        .to_string(),
                });
            }
            let has_sql_circuit = matches!(self.domain_spec, CircuitDomainSpec::Sql { .. });
            if self.circuit.is_none() && !has_explicit_obligations && !has_sql_circuit {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: "non-ZeroWidenIdentity v2 plan requires `circuit` or explicit category slot obligations"
                        .to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Row-major `f64` matrices keyed by tensor name hydrated from an activation `.safetensors` sidecar.
pub type SidecarRowMatrices = BTreeMap<String, Vec<Vec<f64>>>;

/// Compute a canonical representation-invariant SHA-256 over decoded sidecar `f64` matrices,
/// normalizing `-0.0 -> +0.0` and failing closed on ragged rows or non-finite values.
pub fn compute_logical_sidecar_sha256(
    matrices: &SidecarRowMatrices,
) -> Result<String, V2CompilerError> {
    let mut hasher = Sha256::new();
    hasher.update(b"portia_activation_sidecar_logical_v1\0");
    hasher.update((matrices.len() as u64).to_le_bytes());
    for (name, rows) in matrices {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((rows.len() as u64).to_le_bytes());
        let expected_cols = rows.first().map_or(0, Vec::len);
        for row in rows {
            if row.len() != expected_cols {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "compute_logical_sidecar_sha256",
                    expected: expected_cols,
                    actual: row.len(),
                });
            }
            hasher.update((row.len() as u64).to_le_bytes());
            for &v in row {
                if !v.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "compute_logical_sidecar_sha256",
                    });
                }
                hasher.update(canonicalize_zero_f64(v).to_le_bytes());
            }
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Open `sidecar_path` once (`single-FD`), compute raw `.safetensors` SHA-256 and logical f64
/// content SHA-256, and verify against optional expected digests (`R2-23`).
pub fn bind_and_verify_activation_sidecar(
    sidecar_path: &Path,
    expected_raw_sha256: Option<&str>,
    expected_logical_sha256: Option<&str>,
) -> Result<(SidecarBindingReceipt, SidecarRowMatrices), V2CompilerError> {
    let (raw_safetensors_sha256, matrices) = read_activation_sidecar_with_sha256(sidecar_path)?;
    let logical_capture_sha256 = compute_logical_sidecar_sha256(&matrices)?;
    let path_str = sidecar_path.display().to_string();

    if let Some(exp_raw) = expected_raw_sha256 {
        let exp_norm = exp_raw.trim().to_ascii_lowercase();
        if raw_safetensors_sha256 != exp_norm {
            return Err(V2CompilerError::SidecarBindingMismatch {
                path: path_str,
                expected: exp_raw.to_string(),
                actual: raw_safetensors_sha256,
            });
        }
    }
    if let Some(exp_logical) = expected_logical_sha256 {
        let exp_norm = exp_logical.trim().to_ascii_lowercase();
        if logical_capture_sha256 != exp_norm {
            return Err(V2CompilerError::SidecarBindingMismatch {
                path: path_str,
                expected: exp_logical.to_string(),
                actual: logical_capture_sha256,
            });
        }
    }

    let sidecar_rel_path = if sidecar_path.is_relative() {
        sidecar_path.to_string_lossy().into_owned()
    } else {
        sidecar_path
            .file_name()
            .and_then(|s| s.to_str())
            .map_or_else(|| path_str, str::to_owned)
    };

    Ok((
        SidecarBindingReceipt {
            sidecar_rel_path,
            raw_safetensors_sha256,
            logical_capture_sha256,
        },
        matrices,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::gqa_bus::EpistemicAxis;
    use crate::ir::{
        elaborate_sql_scale_circuit_plan, DeltaNetActuation, DeltaNetWindow, EpistemicBus,
        GqaWindow, Locus, NonEmptyHeads, PointerActuation,
    };
    use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::{
        ComputeDtype, GrammarCartridgeSpec, LayerIndex, Mode, NonEmptyLiterals,
    };

    fn qwen3_dense_topology(num_layers: usize, passthrough_rotary_dim: usize) -> PlanTopologyWitness {
        PlanTopologyWitness {
            compatibility: CheckpointCompatibilityKey::new(
                "Qwen/Qwen3-0.6B-Base",
                &"a".repeat(64),
                &"b".repeat(64),
                ComputeDtype::Bfloat16,
                None,
            )
            .unwrap(),
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            query_layout: QueryLayout::Plain,
            layer_attention_kinds: vec![LayerAttentionKind::FullGqa; num_layers],
            tie_word_embeddings: true,
            passthrough_rotary_dim,
        }
    }

    #[test]
    fn sql_plan_round_trips_losslessly_and_rejects_non_sql_or_bad_version() {
        let sql_plan =
            elaborate_sql_scale_circuit_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 1024, None, 22, None)
                .unwrap();
        let lifted = LoweredCircuitPlan::from_sql_plan(sql_plan.clone());
        let json = serde_json::to_string(&lifted).unwrap();
        let parsed: LoweredCircuitPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(lifted, parsed);
        let projected = parsed.try_into_sql_plan().unwrap();
        assert_eq!(projected, sql_plan);

        let mut bad_ver = LoweredCircuitPlan::from_sql_plan(sql_plan);
        bad_ver.schema_version = "portia-circuit-plan-v0".to_string();
        assert!(matches!(
            bad_ver.try_into_sql_plan(),
            Err(V2CompilerError::InvalidConfig { .. })
        ));

        let non_sql = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: None,
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        assert!(matches!(
            non_sql.try_into_sql_plan(),
            Err(V2CompilerError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn topology_and_static_placement_guards_reject_incompatible_organs_and_mounts() {
        let angle = ChordalAngleRad::try_new(0.4).unwrap();
        let loc = Locus::new();

        let dn_circuit = loc.drives(Organ::DeltaNetControl {
            window: DeltaNetWindow::new(LayerIndex::new(2), LayerIndex::new(3)).unwrap(),
            actuation: DeltaNetActuation::DecayScrub {
                flush_heads: vec![0],
                lock_heads: vec![1],
            },
            angle,
        });
        let dn_plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 8 },
            },
            topology: Some(qwen3_dense_topology(8, 0)),
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: false,
            },
            circuit: Some(dn_circuit),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        assert!(matches!(
            dn_plan.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let ptr_circuit = loc.drives(Organ::SubmergedPointer {
            window: GqaWindow::new(LayerIndex::new(2), LayerIndex::new(3)).unwrap(),
            actuation: PointerActuation::GazePull {
                symbolic_copy_heads: NonEmptyHeads::try_new([0]).unwrap(),
                passthrough_delta: vec![1.0; 4],
            },
            angle,
        });
        let mut ptr_plan = dn_plan.clone();
        ptr_plan.topology = Some(qwen3_dense_topology(8, 4));
        ptr_plan.circuit = Some(ptr_circuit.clone());
        assert!(matches!(
            ptr_plan.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let mut gated_zero_pass = qwen3_dense_topology(8, 0);
        gated_zero_pass.query_layout = QueryLayout::InterleavedOutputGate;
        ptr_plan.topology = Some(gated_zero_pass.clone());
        assert!(matches!(
            ptr_plan.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let bus = EpistemicBus::new(
            GqaWindow::new(LayerIndex::new(2), LayerIndex::new(3)).unwrap(),
            NonEmptyHeads::try_new([0]).unwrap(),
        );
        ptr_plan.circuit = Some(bus.stamp(EpistemicAxis::Provenance, loc, angle));
        assert!(matches!(
            ptr_plan.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let rot = loc.drives(Organ::ResidualRotation {
            layer: LayerIndex::new(2),
            target_dir: vec![1.0, 0.0, 0.0, 0.0],
            angle,
        });
        let mut dyn_on_static = dn_plan.clone();
        dyn_on_static.circuit = Some(rot.clone().mounted_on(HostSpan::orient_trunk()));
        assert!(matches!(
            dyn_on_static.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let grammar = GrammarCartridgeSpec::LiteralSet(
            NonEmptyLiterals::try_new(vec!["SELECT 1;".to_string()]).unwrap(),
        );
        dyn_on_static.circuit = Some(
            rot.clone()
                .mounted_on(HostSpan::permanent_static().with_mode_grammar(Mode::Read, grammar)),
        );
        assert!(matches!(
            dyn_on_static.validate_topology_and_placement(),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        dyn_on_static.circuit = Some(rot);
        dyn_on_static.validate_topology_and_placement().unwrap();
    }

    #[test]
    fn bind_and_verify_sidecar_normalizes_neg_zero_and_detects_byte_tamper() {
        let dir = tempfile::tempdir().unwrap();
        let sc_neg = dir.path().join("neg.safetensors");
        let sc_pos = dir.path().join("pos.safetensors");
        let neg_rows = vec![vec![-0.0_f64, 2.5, -1.0, 0.0]];
        let pos_rows = vec![vec![0.0_f64, 2.5, -1.0, 0.0]];
        write_f64_row_matrices_sidecar(
            &sc_neg,
            &BTreeMap::from([("activations.14".to_string(), neg_rows.as_slice())]),
        )
        .unwrap();
        write_f64_row_matrices_sidecar(
            &sc_pos,
            &BTreeMap::from([("activations.14".to_string(), pos_rows.as_slice())]),
        )
        .unwrap();

        let (rcpt_neg, _) = bind_and_verify_activation_sidecar(&sc_neg, None, None).unwrap();
        let (rcpt_pos, _) = bind_and_verify_activation_sidecar(
            &sc_pos,
            Some(&rcpt_neg.raw_safetensors_sha256),
            Some(&rcpt_neg.logical_capture_sha256),
        )
        .unwrap();
        assert_eq!(rcpt_neg.logical_capture_sha256, rcpt_pos.logical_capture_sha256);

        let mut bytes = std::fs::read(&sc_pos).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&sc_pos, &bytes).unwrap();
        assert!(matches!(
            bind_and_verify_activation_sidecar(
                &sc_pos,
                Some(&rcpt_pos.raw_safetensors_sha256),
                None,
            ),
            Err(V2CompilerError::SidecarBindingMismatch { .. })
        ));
    }

    #[test]
    fn validate_v2_enforces_topology_and_circuit_on_non_zero_widen_plans() {
        let angle = ChordalAngleRad::try_new(0.35).unwrap();
        let rot = Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(2),
            target_dir: vec![1.0, 0.0, 0.0, 0.0],
            angle,
        });

        // [control]: ZeroWidenIdentity (> 0) succeeds without topology or circuit.
        let zw_ok = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots: 8 },
            },
            topology: None,
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: false,
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        zw_ok.validate_v2().unwrap();

        let mut zw_zero = zw_ok.clone();
        zw_zero.placement = CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::ZeroWidenIdentity { widened_slots: 0 },
        };
        assert!(matches!(
            zw_zero.validate_v2(),
            Err(V2CompilerError::InvalidConfig { .. })
        ));

        // [witness 1]: Non-ZeroWidenIdentity without topology fails closed unless allow_synth=true.
        let no_topo = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
            },
            topology: None,
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: Some(rot),
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        assert!(matches!(
            no_topo.validate_v2(),
            Err(V2CompilerError::InvalidConfig { .. })
        ));
        no_topo.validate_v2_for_compile(true, false).unwrap();

        // [witness 2]: Non-ZeroWidenIdentity with topology but missing both circuit & obligations fails.
        let mut no_circuit = no_topo;
        no_circuit.topology = Some(qwen3_dense_topology(8, 0));
        no_circuit.circuit = None;
        assert!(matches!(
            no_circuit.validate_v2(),
            Err(V2CompilerError::InvalidConfig { .. })
        ));
        assert!(matches!(
            no_circuit.validate_v2_for_compile(false, false),
            Err(V2CompilerError::InvalidConfig { .. })
        ));
        no_circuit.validate_v2_for_compile(false, true).unwrap();
    }
}
