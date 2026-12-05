//! Per-leaf isometric $\mathfrak{so}(d)$ generator extractor (`lowering::rule_worker`).

use crate::concolic::ConcolicDiodeLens;
use crate::discovery::discover_and_project_anti_echo;
use crate::discovery::gqa_bus::EpistemicCodebook;
use crate::error::V2CompilerError;
use crate::ir::regalloc::AllocatedWireLeaf;
use crate::ir::{DeltaNetActuation, HostSpan, Organ, TriggerHandle};
use crate::lowering::audit::organ::PendingOrganAudit;
use crate::lowering::extract::pointer_worker::{extract_pointer_generator_parts, SharedGateRequest};
use crate::lowering::tables::{CaptureRegistry, ModelGeometryTables, RuleCaptureData};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{l2_norm, normalize_unit_vec};
use crate::solvers::deltanet::control::{
    synthesize_write_shield_generator, DeltaNetControlAudit,
};
use crate::solvers::deltanet::scrub::synthesize_decay_scrub_generator;
use crate::solvers::mlp::control::{synthesize_reflex_gate_clamp_generator, ReflexClampAudit};
use crate::wire::WireSlotEntryJson;
use portia_core::{GrammarCartridgeSpec, LayerIndex, Mode, MountPolicy};
use std::collections::BTreeMap;
use portia_arch::ir_id::EpistemicBusId;

#[derive(Clone)]
pub(crate) struct PrebuiltBusCodebook {
    pub codebook: EpistemicCodebook,
    pub key_forbidden: OrthonormalSubspace,
    pub query_forbidden: OrthonormalSubspace,
}

pub(crate) struct ExtractedLeafGenerator {
    pub leaf_label: String,
    pub mode_grammar_entry: Option<(Mode, GrammarCartridgeSpec)>,
    pub additive_vec: Option<(Vec<f64>, f64)>,
    pub shared_gates: Vec<SharedGateRequest>,
    pub q_forb: Option<OrthonormalSubspace>,
    pub pending_audit: PendingOrganAudit,
}

pub(crate) struct CompiledGroupArtifact {
    pub group_name: String,
    pub member_labels: Vec<String>,
    pub trigger: TriggerHandle,
    pub mount_policy: MountPolicy,
    pub host_mlp_layer: usize,
    pub mode_grammar_entries: Vec<(Mode, GrammarCartridgeSpec)>,
    pub lens: Option<ConcolicDiodeLens>,
    pub entry: Option<WireSlotEntryJson>,
    pub native_replacement: Option<crate::wire::WireNativeMlpReplaceSpecJson>,
    pub margin_assist: Option<crate::wire::MarginAssistAudit>,
    pub headwind_audit: Option<crate::wire::HeadwindAudit>,
    pub pin_intent: Option<crate::wire::PinIntentSpec>,
    pub pos_checked: usize,
    pub neg_checked: usize,
    pub min_pos_gate: f64,
    pub max_neg_gate: f64,
    pub max_neg_leak_l2: f64,
    pub post_bf16_forbidden_leak_rad: f64,
    pub post_bf16_forbidden_leak_tan: f64,
    pub target_hat: Vec<f64>,
    pub resolved_unit_omega: Vec<f64>,
    pub deltanet_audits: Vec<DeltaNetControlAudit>,
    pub reflex_audits: Vec<ReflexClampAudit>,
    pub bus_post_bf16_wv_leaks: Vec<(EpistemicBusId, f64)>,
}

pub(crate) fn extract_mode_grammar_entry(span: &HostSpan) -> Option<(Mode, GrammarCartridgeSpec)> {
    span.mode_grammar
        .as_ref()
        .filter(|mg| mg.grammar.is_constrained())
        .map(|mg| (mg.mode, mg.grammar.clone()))
}

pub(crate) fn extract_leaf_generator(
    alloc: &AllocatedWireLeaf,
    cap: &RuleCaptureData,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    bus_codebooks: &BTreeMap<EpistemicBusId, PrebuiltBusCodebook>,
) -> Result<ExtractedLeafGenerator, V2CompilerError> {
    let name = &alloc.label;
    let host_layer = LayerIndex::new(alloc.host_mlp_layer);
    let mode_grammar_entry = extract_mode_grammar_entry(&alloc.span);

    match alloc.wire.organ() {
        Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. } | Organ::PinIntent { .. } | Organ::DampHeadwind { .. } => {
            Err(V2CompilerError::WireIntegrity(
                "physical organs must lower independently before tangent-generator coalescing"
                    .into(),
            ))
        }
        Organ::ResidualRotation {
            layer: _,
            target_dir,
            angle,
        } => {
            let target_dir = registry.target_direction(name, host_layer, target_dir, cap.on_cursor_pre_mlp.hidden_dim())?;
            let (safe_dir, q_anti_opt) =
                if let Some(ds_block) = geom.downstream_mlps.get(&(host_layer.get() + 1)) {
                    let (u_safe, q_anti, _) = discover_and_project_anti_echo(
                        name,
                        ds_block,
                        &cap.pos_residuals,
                        target_dir,
                        0.20,
                        32,
                    )?;
                    (u_safe, Some(q_anti))
                } else {
                    (target_dir.to_vec(), None)
                };
            let unit_dir = normalize_unit_vec(&safe_dir).ok_or_else(|| {
                V2CompilerError::DegenerateProjectedTarget {
                    rule: name.clone(),
                    norm: l2_norm(&safe_dir),
                }
            })?;
            Ok(ExtractedLeafGenerator {
                leaf_label: name.clone(),
                mode_grammar_entry,
                additive_vec: Some((unit_dir, angle.radians())),
                shared_gates: Vec::new(),
                q_forb: q_anti_opt,
                pending_audit: PendingOrganAudit::None,
            })
        }

        Organ::SubmergedPointer {
            window,
            actuation,
            angle,
        } => {
            let target_gqa = window.target_gqa().get();
            let gqa = geom.gqa_layers.get(&target_gqa).ok_or_else(|| {
                V2CompilerError::InvalidConfig {
                    context: "Organ::SubmergedPointer",
                    reason: format!("missing GqaPointerLayer for layer {target_gqa}"),
                }
            })?;
            let parts = extract_pointer_generator_parts(
                name,
                alloc.wire.trigger(),
                *window,
                gqa,
                actuation,
                angle.radians(),
                &cap.on_cursor_pre_mlp,
                &cap.pos_residuals,
                geom.w_u_top_basis.as_ref(),
                registry,
            )?;
            Ok(ExtractedLeafGenerator {
                leaf_label: name.clone(),
                mode_grammar_entry,
                additive_vec: parts.query_component,
                shared_gates: parts.shared_gates,
                q_forb: Some(parts.q_forb),
                pending_audit: PendingOrganAudit::None,
            })
        }

        Organ::EpistemicStamp {
            bus,
            axis,
            polarity_sign,
            angle,
        } => {
            let pre = bus_codebooks.get(&bus.id()).expect("prebuilt bus codebook");
            let write_dir = pre.codebook.write_key_tag(*axis).to_vec();
            Ok(ExtractedLeafGenerator {
                leaf_label: name.clone(),
                mode_grammar_entry,
                additive_vec: Some((write_dir, polarity_sign.as_f64() * angle.radians())),
                shared_gates: Vec::new(),
                q_forb: Some(pre.key_forbidden.clone()),
                pending_audit: PendingOrganAudit::Epistemic {
                    bus_id: bus.id(),
                    gqa_layer: bus.window().target_gqa().get(),
                },
            })
        }

        Organ::EpistemicRead {
            bus,
            projection,
            angle,
        } => {
            let target_gqa = bus.window().target_gqa().get();
            let gqa = geom.gqa_layers.get(&target_gqa).expect("validated gqa layer");
            let pre = bus_codebooks.get(&bus.id()).expect("prebuilt bus codebook");
            let query_dir = pre.codebook.project_read_query(
                gqa,
                bus.symbolic_copy_heads(),
                projection,
                &pre.query_forbidden,
            )?;
            Ok(ExtractedLeafGenerator {
                leaf_label: name.clone(),
                mode_grammar_entry,
                additive_vec: Some((query_dir, angle.radians())),
                shared_gates: Vec::new(),
                q_forb: Some(pre.query_forbidden.clone()),
                pending_audit: PendingOrganAudit::Epistemic {
                    bus_id: bus.id(),
                    gqa_layer: target_gqa,
                },
            })
        }

        Organ::DeltaNetControl {
            window,
            actuation,
            angle,
        } => {
            let dn_idx = window.target_deltanet().get();
            let dn = geom.deltanet_layers.get(&dn_idx).ok_or_else(|| {
                V2CompilerError::InvalidConfig {
                    context: "Organ::DeltaNetControl",
                    reason: format!("missing DeltaNetGateLayer for layer {dn_idx}"),
                }
            })?;
            match actuation {
                DeltaNetActuation::AutoIdleDecayScrub {
                    max_flush_heads,
                    max_lock_heads,
                } => {
                    let (flush_heads, lock_heads) =
                        dn.rank_idle_retention_heads(*max_flush_heads, *max_lock_heads)?;
                    let (unit_dir, q_forb) = synthesize_decay_scrub_generator(
                        name,
                        dn,
                        &flush_heads,
                        &lock_heads,
                        &cap.pos_residuals,
                        geom.w_u_top_basis.as_ref(),
                    )?;
                    Ok(ExtractedLeafGenerator {
                        leaf_label: name.clone(),
                        mode_grammar_entry,
                        additive_vec: Some((unit_dir, angle.radians())),
                        shared_gates: Vec::new(),
                        q_forb: Some(q_forb),
                        pending_audit: PendingOrganAudit::DecayScrub {
                            rule_name: name.clone(),
                            host_mlp_layer: alloc.host_mlp_layer,
                            dn_layer: dn_idx,
                            flush_heads,
                            lock_heads,
                        },
                    })
                }
                DeltaNetActuation::DecayScrub {
                    flush_heads,
                    lock_heads,
                } => {
                    let (unit_dir, q_forb) = synthesize_decay_scrub_generator(
                        name,
                        dn,
                        flush_heads,
                        lock_heads,
                        &cap.pos_residuals,
                        geom.w_u_top_basis.as_ref(),
                    )?;
                    Ok(ExtractedLeafGenerator {
                        leaf_label: name.clone(),
                        mode_grammar_entry,
                        additive_vec: Some((unit_dir, angle.radians())),
                        shared_gates: Vec::new(),
                        q_forb: Some(q_forb),
                        pending_audit: PendingOrganAudit::DecayScrub {
                            rule_name: name.clone(),
                            host_mlp_layer: alloc.host_mlp_layer,
                            dn_layer: dn_idx,
                            flush_heads: flush_heads.clone(),
                            lock_heads: lock_heads.clone(),
                        },
                    })
                }
                DeltaNetActuation::WriteShield { shield_heads } => {
                    let (unit_dir, q_forb) = synthesize_write_shield_generator(
                        name,
                        dn,
                        shield_heads,
                        geom.w_u_top_basis.as_ref(),
                    )?;
                    Ok(ExtractedLeafGenerator {
                        leaf_label: name.clone(),
                        mode_grammar_entry,
                        additive_vec: Some((unit_dir, angle.radians())),
                        shared_gates: Vec::new(),
                        q_forb: Some(q_forb),
                        pending_audit: PendingOrganAudit::WriteShield {
                            rule_name: name.clone(),
                            host_mlp_layer: alloc.host_mlp_layer,
                            dn_layer: dn_idx,
                            shield_heads: shield_heads.clone(),
                        },
                    })
                }
            }
        }

        Organ::ReflexGateClamp {
            target,
            reflex_readout_dir,
            benign_contrast,
            top_k_neurons,
            angle,
        } => {
            let mlp_idx = target.target_mlp().get();
            let block = geom.downstream_mlps.get(&mlp_idx).ok_or_else(|| {
                V2CompilerError::InvalidConfig {
                    context: "Organ::ReflexGateClamp",
                    reason: format!("missing DownstreamSwigluBlock for layer {mlp_idx}"),
                }
            })?;
            let benign_res = match benign_contrast {
                Some(loc) => {
                    Some(&registry.resolve(TriggerHandle::Locus(*loc), host_layer)?.pos_residuals)
                }
                None => None,
            };
            let gen = synthesize_reflex_gate_clamp_generator(
                name,
                block,
                reflex_readout_dir,
                &cap.pos_residuals,
                benign_res,
                *top_k_neurons,
                geom.w_u_top_basis.as_ref(),
            )?;
            Ok(ExtractedLeafGenerator {
                leaf_label: name.clone(),
                mode_grammar_entry,
                additive_vec: Some((gen.unit_dir, angle.radians())),
                shared_gates: Vec::new(),
                q_forb: Some(gen.q_forb),
                pending_audit: PendingOrganAudit::ReflexClamp {
                    rule_name: name.clone(),
                    host_mlp_layer: alloc.host_mlp_layer,
                    mlp_layer: mlp_idx,
                    reflex_hat: gen.reflex_hat,
                    top_indices: gen.clamped_indices,
                    benign_contrast: *benign_contrast,
                },
            })
        }
    }
}
