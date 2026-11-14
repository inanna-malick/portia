//! Post-`bf16` organ audit dispatcher (`lowering::organ_audit`).

use crate::error::V2CompilerError;
use crate::ir::{Locus, TriggerHandle};
use crate::lowering::tables::{CaptureRegistry, ModelGeometryTables, RuleCaptureData};
use crate::numerics::normalize_unit_vec;
use crate::solvers::clarabel_ternary::CompiledTernaryPair;
use crate::solvers::deltanet_control::{
    audit_write_shield_post_bf16, DeltaNetControlAudit, DeltaNetControlAuditKind,
};
use crate::solvers::deltanet_scrub::audit_decay_scrub_post_bf16;
use crate::solvers::mlp_control::{audit_reflex_gate_clamp_post_bf16, ReflexClampAudit};
use crate::wire::CompiledSlotBf16;
use portia_core::LayerIndex;
use std::num::NonZeroU64;

pub(crate) enum PendingOrganAudit {
    None,
    Epistemic {
        bus_id: NonZeroU64,
        gqa_layer: usize,
    },
    DecayScrub {
        rule_name: String,
        host_mlp_layer: usize,
        dn_layer: usize,
        flush_heads: Vec<usize>,
        lock_heads: Vec<usize>,
    },
    WriteShield {
        rule_name: String,
        host_mlp_layer: usize,
        dn_layer: usize,
        shield_heads: Vec<usize>,
    },
    ReflexClamp {
        rule_name: String,
        host_mlp_layer: usize,
        mlp_layer: usize,
        reflex_hat: Vec<f64>,
        top_indices: Vec<usize>,
        benign_contrast: Option<Locus>,
    },
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_post_bf16_pending_audit(
    audit: PendingOrganAudit,
    pair: &CompiledTernaryPair,
    cap: &RuleCaptureData,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    deltanet_audits: &mut Vec<DeltaNetControlAudit>,
    reflex_audits: &mut Vec<ReflexClampAudit>,
    bus_leaks: &mut Vec<(NonZeroU64, f64)>,
) -> Result<(), V2CompilerError> {
    match audit {
        PendingOrganAudit::None => {}
        PendingOrganAudit::Epistemic { bus_id, gqa_layer } => {
            if let Some(gqa) = geom.gqa_layers.get(&gqa_layer) {
                let leak = [&pair.radial_slot, &pair.tangential_slot]
                    .into_iter()
                    .filter_map(|s: &CompiledSlotBf16| {
                        let v: Vec<f64> = s.w_down.iter().map(|x| x.to_f64()).collect();
                        normalize_unit_vec(&v).map(|u| gqa.wv_linear_leakage_norm(&u))
                    })
                    .fold(0.0_f64, f64::max);
                bus_leaks.push((bus_id, leak));
            }
        }
        PendingOrganAudit::DecayScrub {
            rule_name,
            host_mlp_layer,
            dn_layer,
            flush_heads,
            lock_heads,
        } => {
            let dn = &geom.deltanet_layers[&dn_layer];
            let (min_flush_head_da, max_lock_head_da, max_beta_crosstalk, wu_leakage_norm) =
                audit_decay_scrub_post_bf16(
                    dn,
                    &flush_heads,
                    &lock_heads,
                    pair,
                    &cap.on_cursor_pre_mlp,
                    &cap.polarities,
                    &cap.pos_residuals,
                    geom.w_u_top_basis.as_ref(),
                );
            deltanet_audits.push(
                DeltaNetControlAudit {
                    leaf_label: rule_name,
                    upstream_mlp_layer: host_mlp_layer,
                    target_deltanet_layer: dn_layer,
                    wu_leakage_norm,
                    detail: DeltaNetControlAuditKind::DecayScrub {
                        min_flush_head_da,
                        max_lock_head_da,
                        max_beta_crosstalk,
                    },
                    passed: true,
                }
                .with_verdict(),
            );
        }
        PendingOrganAudit::WriteShield {
            rule_name,
            host_mlp_layer,
            dn_layer,
            shield_heads,
        } => {
            let dn = &geom.deltanet_layers[&dn_layer];
            deltanet_audits.push(audit_write_shield_post_bf16(
                &rule_name,
                host_mlp_layer,
                dn,
                &shield_heads,
                pair,
                &cap.on_cursor_pre_mlp,
                &cap.polarities,
                &cap.pos_residuals,
                geom.w_u_top_basis.as_ref(),
            ));
        }
        PendingOrganAudit::ReflexClamp {
            rule_name,
            host_mlp_layer,
            mlp_layer,
            reflex_hat,
            top_indices,
            benign_contrast,
        } => {
            let block = &geom.downstream_mlps[&mlp_layer];
            if let Some(loc) = benign_contrast {
                let _ =
                    registry.resolve(TriggerHandle::Locus(loc), LayerIndex::new(host_mlp_layer))?;
            }
            reflex_audits.push(audit_reflex_gate_clamp_post_bf16(
                &rule_name,
                host_mlp_layer,
                block,
                &top_indices,
                &reflex_hat,
                pair,
                &cap.on_cursor_pre_mlp,
                &cap.polarities,
                &cap.pos_residuals,
                geom.w_u_top_basis.as_ref(),
            ));
        }
    }
    Ok(())
}
