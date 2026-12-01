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

/// Explain a failed certificate when one physical neuron saw indistinguishable operands
/// for a learned positive and a registered held-out hard negative. This runs only
/// after the fit and its independent BF16 audit have failed.
pub(in crate::cartridge_compile::gpu_fit) fn indistinguishable_guard(
    prepared: &PreparedFit,
    obligations: &[PipeSlotObligationSpec],
) -> Option<String> {
    use crate::cartridge_compile::elaborate::on_cursor::OrientTrunkModeSets;
    let modes = OrientTrunkModeSets::from_obligations(obligations);
    for ob in obligations {
        let Some(stage) = prepared
            .request
            .stages
            .iter()
            .find(|s| s.key == ob.obligation_id)
        else {
            continue;
        };
        let rows = prepared.capture.activations.get(&ob.layer)?;
        let sources = prepared.operation_rows.get(&ob.obligation_id)?;
        let bits = |index: usize| -> Option<Vec<u16>> {
            Some(
                rows.get(index)?
                    .iter()
                    .map(|&x| half::bf16::from_f64(x).to_bits())
                    .collect(),
            )
        };
        let positives: BTreeMap<_, _> = stage
            .selectors
            .fit_positive
            .iter()
            .zip(&ob.positive_prompt_indices)
            .filter_map(|(&ordinal, &row)| Some((bits(row)?, sources.get(ordinal)?)))
            .collect();
        let hard = modes.resolve_bisim_neg_indices(ob);
        let guard_indices = ob
            .negative_prompt_indices
            .get(stage.selectors.fit_negative.len()..)?;
        for (&ordinal, &index) in stage.selectors.guard_negative.iter().zip(guard_indices) {
            if !hard.contains(&index) {
                continue;
            }
            if let Some(pos) = positives.get(&bits(index)?) {
                let neg = sources.get(ordinal)?;
                return Some(format!("{} layer {} received identical BF16 pre-MLP inputs for fit positive world {} row {} and guard negative world {} row {}", ob.obligation_id, ob.layer, pos.world_id, pos.row, neg.world_id, neg.row));
            }
        }
    }
    None
}
