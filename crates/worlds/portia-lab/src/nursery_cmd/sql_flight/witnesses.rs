//! Zero-teacher `(h_pass - h_fail)` contrastive witness extraction and `.safetensors` sidecar decoding.

use super::{SqlContrastiveWitness, SqlFlightDeflateConfig, SqlSiblingGradeReceipt};
use anyhow::{ensure, Result};
use half::{bf16, f16};
use portia_compiler::discovery::sibling_cov::{
    PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation, StrictPreDecisionPair,
};
use portia_core::coords::LayerIndex;
use portia_core::relay::protocol::{
    LayerHookPoint, QwenDeflatedSiblingsReply, SiblingPairVerdictKind,
};
use safetensors::{Dtype, SafeTensors};
use std::collections::BTreeMap;

pub(super) fn extract_contrastive_witnesses(
    cfg: &SqlFlightDeflateConfig,
    reply: &QwenDeflatedSiblingsReply,
    candidates: &[SqlSiblingGradeReceipt],
    sidecar_bytes: Option<&[u8]>,
) -> Result<Vec<SqlContrastiveWitness>> {
    let Some(ref_cand) = candidates.first().filter(|c| !c.passed) else {
        return Ok(Vec::new());
    };
    let mats = sidecar_bytes.map(decode_sidecar_f64_rows).transpose()?;
    let lk = LayerIndex::new(cfg.layer);
    let mut witnesses = Vec::new();
    let mut non_ident_ord = 0usize;

    for pw in &reply.pairwise_cursors {
        let is_div =
            pw.verdict != SiblingPairVerdictKind::IdenticalNoDivergence && pw.k_div.is_some();
        let cur_ord = non_ident_ord;
        if is_div {
            non_ident_ord += 1;
        } else {
            continue;
        }
        if pw.lane_a != 0 {
            continue;
        }
        let Some(pass_cand) = candidates.get(pw.lane_b).filter(|c| c.passed) else {
            continue;
        };
        let k_div = pw.k_div.unwrap_or(0);
        let pre_key = format!("pre_divergence.{}", cfg.layer);
        let pe_key = format!("prompt_end.{}", cfg.layer);
        let post_key = format!("post_divergence_mean.{}", cfg.layer);
        let cursor = pw.pre_divergence_cursor.as_ref().filter(|c| c.k_div == k_div);

        let h_fail = mats
            .as_ref()
            .and_then(|m| m.get(&pre_key).and_then(|r| r.get(2 * cur_ord)).cloned())
            .or_else(|| cursor.and_then(|c| c.lane_a_layers.get(&lk)).map(|s| s.pre_mlp.clone()))
            .or_else(|| {
                (k_div == 0)
                    .then(|| mats.as_ref()?.get(&pe_key)?.first().cloned())
                    .flatten()
            });
        let h_pass = mats
            .as_ref()
            .and_then(|m| m.get(&pre_key).and_then(|r| r.get(2 * cur_ord + 1)).cloned())
            .or_else(|| cursor.and_then(|c| c.lane_b_layers.get(&lk)).map(|s| s.pre_mlp.clone()))
            .or_else(|| {
                (k_div == 0)
                    .then(|| mats.as_ref()?.get(&pe_key)?.get(pw.lane_b).cloned())
                    .flatten()
            });
        let (Some(h_pass), Some(h_fail)) = (h_pass, h_fail) else {
            continue;
        };
        ensure!(h_pass.len() == h_fail.len(), "mismatched witness hidden dim");
        let delta_l2_norm = h_pass
            .iter()
            .zip(&h_fail)
            .map(|(p, f)| (p - f) * (p - f))
            .sum::<f64>()
            .sqrt();
        let post_a = pw.post_divergence_span.as_ref().and_then(|sp| {
            sp.sidecar_row_range
                .and_then(|(lo, _)| mats.as_ref()?.get(&post_key)?.get(lo).cloned())
                .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
        });
        let post_b = pw.post_divergence_span_b.as_ref().and_then(|sp| {
            sp.sidecar_row_range
                .and_then(|(lo, _)| mats.as_ref()?.get(&post_key)?.get(lo).cloned())
                .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
        });
        let post_means = post_b
            .zip(post_a)
            .map(|(positive, negative)| PostDivergenceMeanPair { positive, negative });
        let observation = SiblingPairObservation {
            pair_id: format!(
                "{}:n{}:t{}:{:?}:sib{}_vs_ref0@k{k_div}",
                cfg.tree.tree_id,
                cfg.node_id,
                cfg.prior_turns.len(),
                cfg.anchor,
                pw.lane_b
            ),
            world_weight: 1.0,
            layer_idx: Some(cfg.layer),
            hook_point: Some(LayerHookPoint::PreMlpNormalized),
            capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                offset: k_div,
                positive: h_pass,
                negative: h_fail,
            }),
            post_means,
        };
        witnesses.push(SqlContrastiveWitness {
            tree_id: cfg.tree.tree_id.clone(),
            node_id: cfg.node_id,
            turn_index: cfg.prior_turns.len(),
            anchor: cfg.anchor,
            pass_lane: pw.lane_b,
            fail_lane: 0,
            k_div,
            pass_payload: pass_cand.payload.clone(),
            fail_payload: ref_cand.payload.clone(),
            delta_l2_norm,
            observation,
        });
    }
    Ok(witnesses)
}

fn decode_sidecar_f64_rows(bytes: &[u8]) -> Result<BTreeMap<String, Vec<Vec<f64>>>> {
    let st = SafeTensors::deserialize(bytes)?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        if view.shape().len() != 2 {
            continue;
        }
        let (rows, cols) = (view.shape()[0], view.shape()[1]);
        let data = view.data();
        let flat: Vec<f64> = match view.dtype() {
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            Dtype::BF16 => data
                .chunks_exact(2)
                .map(|c| f64::from(bf16::from_le_bytes(c.try_into().unwrap()).to_f32()))
                .collect(),
            Dtype::F16 => data
                .chunks_exact(2)
                .map(|c| f64::from(f16::from_le_bytes(c.try_into().unwrap()).to_f32()))
                .collect(),
            Dtype::F64 => data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            _ => continue,
        };
        out.insert(
            name.to_string(),
            flat.chunks_exact(cols)
                .take(rows)
                .map(<[f64]>::to_vec)
                .collect(),
        );
    }
    Ok(out)
}
