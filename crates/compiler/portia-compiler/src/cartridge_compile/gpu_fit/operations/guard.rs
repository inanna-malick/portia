//! One-sided order-statistic bounds for a new exchangeable physical world. Multiple rows
//! from a single root contribute only its worst signed response.
use super::*;
use crate::cartridge_compile::PipeSlotObligationSpec;
use crate::wire::WireCartridgeManifestJson;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub(in crate::cartridge_compile::gpu_fit) fn fisher(
    prepared: &PreparedFit,
    stage: &FitStage,
    ob: &PipeSlotObligationSpec,
    manifest: &WireCartridgeManifestJson,
) -> Result<BTreeMap<String, f64>> {
    let mut output = BTreeMap::new();
    let evidence = prepared
        .operation_rows
        .get(&stage.key)
        .context("missing Fisher world provenance")?;
    let group = evidence.iter().any(|r| r.fold == EvidenceFold::Guard);
    if !group {
        return Ok(output);
    }
    let entries = super::relational::comounted(manifest, ob.mount.policy(), stage.layer);
    ensure!(!entries.is_empty(), "no physically mounted Fisher rows");
    let norm = crate::numerics::dot_f64(&ob.v_target, &ob.v_target).sqrt();
    ensure!(norm > 0., "missing signed Fisher target");
    let mut positive = BTreeMap::<&str, f64>::new();
    let mut negative = BTreeMap::<&str, f64>::new();
    let mut max_background = 0.0_f64;
    for (role, selected, physical) in [
        (
            EvidenceRole::Positive,
            &stage.selectors.guard_positive,
            &ob.positive_prompt_indices,
        ),
        (
            EvidenceRole::Negative,
            &stage.selectors.guard_negative,
            &ob.negative_prompt_indices,
        ),
        (
            EvidenceRole::Background,
            &stage.selectors.guard_background,
            &ob.background_prompt_indices,
        ),
    ] {
        ensure!(
            selected.len() <= physical.len(),
            "Fisher guard selectors exceed capture rows"
        );
        if selected.is_empty() {
            continue;
        }
        let indices = &physical[physical.len() - selected.len()..];
        let states = prepared
            .capture
            .extract_pre_mlp_rows(stage.layer, indices)?;
        for (&idx, x) in selected.iter().zip(states) {
            let source = evidence
                .get(idx)
                .context("Fisher guard row outside measured evidence")?;
            ensure!(
                source.fold == EvidenceFold::Guard && source.role == role,
                "Fisher guard row crosses a signed fold"
            );
            let mut delta = vec![0.0; x.len()];
            for entry in &entries {
                for (value, change) in delta.iter_mut().zip(entry.eval_delta_h(&x)?) {
                    *value += change;
                }
            }
            let leak = crate::numerics::dot_f64(&delta, &delta).sqrt();
            match role {
                EvidenceRole::Positive => {
                    let effect = crate::numerics::dot_f64(&delta, &ob.v_target) / norm;
                    positive
                        .entry(&source.world_id)
                        .and_modify(|v| *v = v.min(effect))
                        .or_insert(effect);
                }
                EvidenceRole::Negative => {
                    negative
                        .entry(&source.world_id)
                        .and_modify(|v| *v = v.max(leak))
                        .or_insert(leak);
                }
                EvidenceRole::Background => max_background = max_background.max(leak),
            }
        }
    }
    for (role, values) in [("on", &positive), ("off", &negative)] {
        if values.is_empty() {
            continue;
        }
        output.insert(format!("guard_{role}_worlds"), values.len() as f64);
        output.insert(
            format!("guard_{role}_order_statistic_nominal_coverage"),
            values.len() as f64 / (1 + values.len()) as f64,
        );
    }
    if let Some(lower) = positive.values().copied().reduce(f64::min) {
        ensure!(
            lower > 0.,
            "installed patch reverses a held-out world's signed Fisher target"
        );
        output.insert("guard_lower_signed_write".into(), lower);
    }
    if let Some(upper) = negative.values().copied().reduce(f64::max) {
        output.insert("guard_upper_off_l2".into(), upper);
    }
    output.insert("guard_max_background_l2".into(), max_background);
    Ok(output)
}
