//! Versioned domain-parametric lowered circuit plan (`portia-circuit-plan-v2`) unifying
//! static HuggingFace `.safetensors` edits, branchless fixed-tensor runtime mux banks, and
//! dynamic `SpanCartridge` mounts while preserving lossless round-trip compatibility with
//! shipped `Qwen3.5` `LoweredSqlCircuitPlan` artifacts (`ir::lowered_plan`).

use crate::error::V2CompilerError;
use crate::ir::{CaptureStageSpec, Circuit, HostSpan, Organ, WireLeaf};
use crate::numerics::activation_sidecar::read_bound_activation_sidecar;
use portia_core::{
    CheckpointCompatibilityKey, LayerAttentionKind, MountPolicy, QueryLayout,
    RmsNormWeightConvention,
};
use serde::{Deserialize, Serialize};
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

/// Copy a registered artifact into a movable capture, verifying the actual
/// bytes on reuse and preserving an existing destination on failure.
pub fn retain_capture_artifact(
    root: &Path, source: &Path, relative: &Path, sha256: &str,
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use sha2::{Digest, Sha256};
    use std::{fs, io, path::Component};
    ensure!(!relative.as_os_str().is_empty()
        && relative.components().all(|part| matches!(part, Component::Normal(_))),
        "registered capture artifact needs a contained relative filename");
    let root = if root.as_os_str().is_empty() { Path::new(".") } else { root };
    fs::create_dir_all(root)?;
    let mut directory = root.to_path_buf();
    for part in relative.parent().context("capture asset has no directory")?.components() {
        directory.push(part);
        match fs::create_dir(&directory) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        ensure!(directory.symlink_metadata()?.is_dir(), "capture asset directory is not a regular directory");
    }
    let digest = |file: &Path| -> anyhow::Result<String> {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(file)?, &mut hash)?;
        Ok(format!("{:x}", hash.finalize()))
    };
    let target = root.join(relative);
    if !target.try_exists()? {
        let mut temp = tempfile::NamedTempFile::new_in(directory)?;
        io::copy(&mut fs::File::open(source)?, temp.as_file_mut())?;
        ensure!(digest(temp.path())? == sha256, "capture artifact changed: {}", source.display());
        temp.as_file_mut().sync_all()?;
        match temp.persist_noclobber(&target) {
            Ok(_) => {}
            Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.error.into()),
        }
    }
    ensure!(target.symlink_metadata()?.is_file() && digest(&target)? == sha256,
        "capture asset differs from its registered bytes: {}", target.display());
    Ok(())
}

/// Domain payload tag carried inside [`LoweredCircuitPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum CircuitDomainSpec {
    CategoryDiscourse {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    CategoryReduction {
        stratum_filter: Option<String>,
        require_exact_bf16_zero: bool,
    },
    /// A native circuit whose semantics are completely specified by its typed leaves.
    DomainIndependent,
    CategoryTwins { require_exact_bf16_zero: bool },
    QuantitativeTwins { require_exact_bf16_zero: bool },
    TopicFence { fence: String },
}

/// Optional circuit and topology constraints supplied by a domain adapter.
pub trait PlanDomain {
    fn required_stratum(&self) -> Option<&str> { None }
    fn requires_exact_bf16_zero(&self) -> bool { false }
    fn embedded_circuit(&self) -> Option<&Circuit> { None }
    fn validate_topology(&self, _topology: &PlanTopologyWitness) -> Result<(), V2CompilerError> { Ok(()) }
}

impl PlanDomain for CircuitDomainSpec {
    fn required_stratum(&self) -> Option<&str> {
        match self {
            Self::CategoryDiscourse { stratum_filter, .. }
            | Self::CategoryReduction { stratum_filter, .. } => stratum_filter.as_deref(),
            Self::CategoryTwins { .. } | Self::QuantitativeTwins { .. }
            | Self::DomainIndependent | Self::TopicFence { .. } => None,
        }
    }
    fn requires_exact_bf16_zero(&self) -> bool {
        match self {
            Self::CategoryDiscourse { require_exact_bf16_zero, .. }
            | Self::CategoryReduction { require_exact_bf16_zero, .. }
            | Self::CategoryTwins { require_exact_bf16_zero }
            | Self::QuantitativeTwins { require_exact_bf16_zero } => *require_exact_bf16_zero,
            Self::DomainIndependent | Self::TopicFence { .. } => false,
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

impl PlanTopologyWitness {
    pub fn from_checkpoint_config(compatibility: CheckpointCompatibilityKey, cfg: &portia_arch::qwen_config::QwenCheckpointConfig) -> Self {
        let rotary_dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize;
        Self { compatibility, rmsnorm_convention: cfg.rmsnorm_convention, query_layout: cfg.query_layout,
            layer_attention_kinds: cfg.layer_schedule.clone(), tie_word_embeddings: cfg.tie_word_embeddings,
            passthrough_rotary_dim: cfg.head_dim.saturating_sub(rotary_dim) }
    }
}

/// Versioned domain-parametric lowered circuit plan (`v2`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredCircuitPlan<D = CircuitDomainSpec> {
    pub fitting: Option<crate::cartridge_compile::gpu_fit::FitProgram>,
    pub bank_routing: Option<portia_arch::wire::deployment::BankRoutingPlan>,
    pub schema_version: String,
    pub placement: CircuitPlacementKind,
    pub topology: Option<PlanTopologyWitness>,
    pub domain_spec: D,
    pub circuit: Option<Circuit>,
    pub capture_stages: Vec<CaptureStageSpec>,
    pub sidecar_bindings: Vec<SidecarBindingReceipt>,
}

/// A published local symbol is meaningful only for these exact canonical plan bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound(serialize = "", deserialize = ""))]
pub struct PlanSymbolRef<T: portia_arch::ir_id::IrTag> {
    pub plan_sha256: String,
    pub symbol: portia_arch::ir_id::ScopedIrId<T>,
}

#[derive(Serialize, Deserialize)]
struct WirePlan<D> {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fitting: Option<crate::cartridge_compile::gpu_fit::FitProgram>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bank_routing: Option<portia_arch::wire::deployment::BankRoutingPlan>,
    schema_version: String,
    placement: CircuitPlacementKind,
    topology: Option<PlanTopologyWitness>,
    domain_spec: D,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    circuit: Option<crate::ir::handles::circuit_serde::RawCircuit<crate::ir::StagePlacement>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    capture_stages: Vec<CaptureStageSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    sidecar_bindings: Vec<SidecarBindingReceipt>,
}

impl<D> LoweredCircuitPlan<D> {
    fn wire_plan<'a>(&'a self, doc: &mut crate::ir::IrDocument) -> Result<WirePlan<&'a D>, String> {
        let mut c = self.circuit.clone();
        let mut stages = self.capture_stages.clone();
        doc.encode_parts(c.as_mut(), &mut stages)?;
        Ok(WirePlan {
            fitting: self.fitting.clone(),
            bank_routing: self.bank_routing.clone(),
            schema_version: self.schema_version.clone(),
            placement: self.placement.clone(),
            topology: self.topology.clone(),
            domain_spec: &self.domain_spec,
            circuit: c.as_ref().map(Into::into),
            capture_stages: stages,
            sidecar_bindings: self.sidecar_bindings.clone(),
        })
    }
}

impl<D: Serialize> Serialize for LoweredCircuitPlan<D> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.wire_plan(&mut crate::ir::IrDocument::new())
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
}
impl<'de, D: Deserialize<'de>> Deserialize<'de> for LoweredCircuitPlan<D> {
    fn deserialize<S: serde::Deserializer<'de>>(s: S) -> Result<Self, S::Error> {
        let raw = WirePlan::deserialize(s)?;
        let mut circuit = raw.circuit.map(Into::into);
        let mut stages = raw.capture_stages;
        crate::ir::IrDocument::new()
            .decode_parts(circuit.as_mut(), &mut stages)
            .map_err(serde::de::Error::custom)?;
        Ok(Self {
            fitting: raw.fitting,
            bank_routing: raw.bank_routing,
            schema_version: raw.schema_version,
            placement: raw.placement,
            topology: raw.topology,
            domain_spec: raw.domain_spec,
            circuit,
            capture_stages: stages,
            sidecar_bindings: raw.sidecar_bindings,
        })
    }
}

impl<D: Serialize + PlanDomain> LoweredCircuitPlan<D> {
    fn published_symbols(&self) -> Result<(String, crate::ir::IrDocument), V2CompilerError> {
        use sha2::{Digest, Sha256};
        let mut doc = crate::ir::IrDocument::new();
        let mut plan = self.wire_plan(&mut doc).map_err(V2CompilerError::WireIntegrity)?;
        // A compact recipe may have identical source bytes across compiler revisions.
        // Detached evidence belongs to its actual expanded circuit and assigned symbols.
        if plan.circuit.is_none() {
            if let Some(embedded) = self.domain_spec.embedded_circuit() {
                doc = crate::ir::IrDocument::new();
                let mut expanded = embedded.clone();
                doc.encode_parts(Some(&mut expanded), &mut plan.capture_stages)
                    .map_err(V2CompilerError::WireIntegrity)?;
                plan.circuit = Some((&expanded).into());
            }
        }
        let bytes = serde_json::to_vec(&plan)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        Ok((format!("{:x}", Sha256::digest(bytes)), doc))
    }
    pub fn publish_symbol<T: portia_arch::ir_id::IrTag>(
        &self,
        id: portia_arch::ir_id::ScopedIrId<T>,
    ) -> Result<PlanSymbolRef<T>, V2CompilerError> {
        let (plan_sha256, doc) = self.published_symbols()?;
        let symbol = doc
            .published_id(id)
            .ok_or_else(|| V2CompilerError::WireIntegrity("symbol absent from plan".into()))?;
        Ok(PlanSymbolRef {
            plan_sha256,
            symbol,
        })
    }
    pub fn resolve_symbol<T: portia_arch::ir_id::IrTag>(
        &self,
        reference: &PlanSymbolRef<T>,
    ) -> Result<portia_arch::ir_id::ScopedIrId<T>, V2CompilerError> {
        let (sha, doc) = self.published_symbols()?;
        if sha != reference.plan_sha256 {
            return Err(V2CompilerError::WireIntegrity(
                "symbol reference belongs to a different canonical plan".into(),
            ));
        }
        doc.local_id(reference.symbol)
            .ok_or_else(|| V2CompilerError::WireIntegrity("unbound published symbol".into()))
    }
}

pub(crate) const fn organ_tag(organ: &Organ) -> &'static str {
    match organ {
        Organ::DampHeadwind { .. } => "DampHeadwind",
        Organ::MarginAssist { .. } => "MarginAssist",
        Organ::PinIntent { .. } => "PinIntent",
        Organ::PhaseCarrier { .. } => "PhaseCarrier",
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
    if let crate::ir::StagePlacement::ProfileGuided { constraint, .. } = leaf.placement {
        if constraint.topology.total_physical_layers() != num_layers {
            return Err(V2CompilerError::InvalidConfig {
                context: "LoweredCircuitPlan::validate_topology_and_placement",
                reason: "measurement band and checkpoint disagree on the physical layer count".into(),
            });
        }
    }
    for site in crate::ir::capture_plan::placement::candidates(leaf, None)? {
        validate_host_topology(leaf, topo, model_family, site.layer.get())?;
    }
    Ok(())
}

fn validate_host_topology(
    leaf: &WireLeaf,
    topo: &PlanTopologyWitness,
    model_family: &str,
    host_layer: usize,
) -> Result<(), V2CompilerError> {
    let num_layers = topo.layer_attention_kinds.len();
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
        Organ::MarginAssist { .. }
        | Organ::ResidualRotation { .. }
        | Organ::DampHeadwind { .. } => Ok(()),
        Organ::PhaseCarrier { .. } => {
            if host_layer != 0 || !topo.layer_attention_kinds[1..].contains(&LayerAttentionKind::GatedDeltaNet) {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.into(), model_family: model_family.into(),
                    reason: "phase carrier requires an L0 producer and a downstream recurrent layer".into(),
                });
            }
            Ok(())
        }
        Organ::PinIntent { clipboard } => {
            if topo.layer_attention_kinds[host_layer] != LayerAttentionKind::GatedDeltaNet {
                return Err(V2CompilerError::UnsupportedTopologyOrgan {
                    organ: name.into(),
                    model_family: model_family.into(),
                    reason: "PinIntent requires a Gated-DeltaNet layer".into(),
                });
            }
            clipboard.validate(clipboard.physical_width().unwrap_or_default())
        }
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

impl<D: PlanDomain> LoweredCircuitPlan<D> {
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

        if let Some(circuit) = self.circuit.as_ref().or_else(|| self.domain_spec.embedded_circuit()) {
            validate_circuit_subtree(circuit, &default_span, is_static_hf, self.topology.as_ref(), &model_family)?;
        }
        if let Some(topology) = &self.topology {
            self.domain_spec.validate_topology(topology)?;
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

        if let Some(program) = self.fitting.as_ref().filter(|p| p.grammar_only.is_some()) {
            let invalid = |reason: &str| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: reason.into(),
            };
            let routes = self.bank_routing.as_ref().ok_or_else(|| {
                invalid("grammar-only deployment requires a declared bank protocol")
            })?;
            routes.validate()?;
            if self.placement != CircuitPlacementKind::DynamicRuntimeSpan
                || self.topology.is_none()
                || self.circuit.is_some()
                || self.domain_spec.embedded_circuit().is_some()
                || !self.capture_stages.is_empty()
                || !self.sidecar_bindings.is_empty()
                || !program.kernels.is_empty()
                || !program.required_packs.is_empty()
                || !routes.steered_banks.is_empty()
                || has_explicit_obligations
                || allow_synthetic_fixture_targets
            {
                return Err(invalid("grammar-only deployment requires a checkpoint and a pure native all-base program"));
            }
            return Ok(());
        }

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
            let has_embedded_circuit = self.domain_spec.embedded_circuit().is_some();
            if self.circuit.is_none() && !has_explicit_obligations && !has_embedded_circuit {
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
    use crate::numerics::activation_sidecar::{logical_sidecar_sha256, SidecarRows};
    logical_sidecar_sha256(&matrices.iter().map(|(name, rows)| (name.clone(), SidecarRows::Geometry(rows))).collect())
}

/// Open `sidecar_path` once (`single-FD`), compute raw `.safetensors` SHA-256 and logical f64
/// content SHA-256, and verify against optional expected digests (`R2-23`).
pub fn bind_and_verify_activation_sidecar(
    sidecar_path: &Path,
    expected_raw_sha256: Option<&str>,
    expected_logical_sha256: Option<&str>,
) -> Result<(SidecarBindingReceipt, SidecarRowMatrices), V2CompilerError> {
    let (digests, matrices) = read_bound_activation_sidecar(sidecar_path)?;
    let raw_safetensors_sha256 = digests.bytes_sha256;
    let logical_capture_sha256 = digests.logical_sha256;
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
        DeltaNetActuation, DeltaNetWindow, EpistemicBus,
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
            fitting: None,
            bank_routing: None,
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
        let mut profiled = dn_plan.clone();
        let topology = portia_core::RecurrentLoopTopology::feed_forward(8);
        let band = crate::ir::StageBand::new(topology, portia_core::VisitStepIndex::new(3), portia_core::VisitStepIndex::new(5)).unwrap();
        profiled.circuit = Some(Circuit::wire(WireLeaf::new(loc.into(), Organ::ResidualRotation {
            layer: LayerIndex::new(9), target_dir: vec![1.0], angle,
        }).with_placement(crate::ir::StagePlacement::ProfileGuided { role: crate::ir::OrganRole::ActuatorTransmission, constraint: band })));
        profiled.validate_topology_and_placement().unwrap();
        profiled.topology = Some(qwen3_dense_topology(7, 0));
        assert!(profiled.validate_topology_and_placement().is_err());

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
            fitting: None,
            bank_routing: None,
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
            fitting: None,
            bank_routing: None,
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
