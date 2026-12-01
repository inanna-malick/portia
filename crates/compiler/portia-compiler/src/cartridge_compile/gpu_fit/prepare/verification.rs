//! Map per-fit selectors back to the actual source row observed by co-mounted writers.
use super::{EvidenceFold, EvidenceRow, LayerIndex};
use crate::lowering::CaptureHistory;
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

struct GlobalRow<'a> {
    index: usize,
    world: &'a str,
    pack: &'a str,
    fold: EvidenceFold,
    history: Option<&'a CaptureHistory>,
}

#[derive(Default)]
pub(super) struct VerificationRows<'a> {
    pub(super) activations: BTreeMap<LayerIndex, Vec<Vec<f64>>>,
    pub(super) residuals: BTreeMap<LayerIndex, Vec<Vec<f64>>>,
    // A single FitSource authenticates exactly one sidecar; row addresses are local to its layer.
    global: BTreeMap<(LayerIndex, usize), GlobalRow<'a>>,
}

impl<'a> VerificationRows<'a> {
    pub(super) fn insert(
        &mut self,
        layer: LayerIndex,
        pre: &[f64],
        residual: &[f64],
        source: Option<(&'a EvidenceRow, Option<&'a CaptureHistory>)>,
    ) -> Result<usize> {
        if let Some((row, history)) = source {
            if let Some(h) = history {
                ensure!(
                    h.world_id == row.world_id
                        && h.pack == row.pack
                        && h.fold == row.fold
                        && h.role == row.role,
                    "source row {} at layer {layer} disagrees with its registered history",
                    row.row
                );
            }
            if let Some(prior) = self.global.get_mut(&(layer, row.row)) {
                ensure!(
                    prior.world == row.world_id && prior.pack == row.pack && prior.fold == row.fold,
                    "source row {} at layer {layer} has conflicting world, pack or fold",
                    row.row
                );
                if let (Some(a), Some(b)) = (prior.history, history) {
                    ensure!(
                        a.same_physical_cursor(b),
                        "source row {} at layer {layer} has conflicting physical history",
                        row.row
                    );
                }
                prior.history = prior.history.or(history);
                return Ok(prior.index);
            }
        }
        // Scoped matrices and predecessor replays use their own coordinate systems.
        // Equal numerical vectors or matching role-local ordinals cannot identify their source.
        let act = self.activations.entry(layer).or_default();
        let index = act.len();
        act.push(pre.to_vec());
        self.residuals
            .entry(layer)
            .or_default()
            .push(residual.to_vec());
        if let Some((row, history)) = source {
            self.global.insert(
                (layer, row.row),
                GlobalRow {
                    index,
                    world: &row.world_id,
                    pack: &row.pack,
                    fold: row.fold,
                    history,
                },
            );
        }
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::EvidenceRole;

    #[test]
    fn global_identity_is_the_bound_row_not_its_numeric_vector_or_its_leaf_role() {
        let layer = LayerIndex::new(2);
        let source = |index, id: &str, role| EvidenceRow {
            row: index,
            world_id: id.into(),
            pack: "p".into(),
            fold: EvidenceFold::Fit,
            role,
        };
        let a = source(2, "world-A", EvidenceRole::Positive);
        let opposed = source(2, "world-A", EvidenceRole::Negative);
        let independent = source(9, "world-B", EvidenceRole::Negative);
        let mislabelled = source(2, "world-B", EvidenceRole::Negative);
        let mut rows = VerificationRows::default();
        let mut insert = |r| rows.insert(layer, &[4., 3.], &[2., 1.], r);
        let first = insert(Some((&a, None))).unwrap();
        assert_eq!(insert(Some((&opposed, None))).unwrap(), first);
        let other = insert(Some((&independent, None))).unwrap();
        assert_ne!(other, first);
        let scoped = insert(None).unwrap();
        assert_ne!(scoped, other);
        assert_ne!(insert(None).unwrap(), scoped);
        assert!(insert(Some((&mislabelled, None)))
            .unwrap_err()
            .to_string()
            .contains("conflicting world"));
        assert_eq!(rows.activations[&layer].len(), 4);
    }
    #[test]
    fn leaf_roles_can_differ_but_registered_physical_histories_must_agree() {
        use portia_core::CartridgeBank;
        let layer = LayerIndex::new(0);
        let positive = EvidenceRow {
            row: 0,
            world_id: "world".into(),
            pack: "pack".into(),
            fold: EvidenceFold::Guard,
            role: EvidenceRole::Positive,
        };
        let negative = EvidenceRow {
            role: EvidenceRole::Negative,
            ..positive.clone()
        };
        let history: CaptureHistory = serde_json::from_value(serde_json::json!({
            "world_id": "world", "pack": "pack", "fold": "guard", "role": "positive",
            "spans": [{"requested_bank": CartridgeBank::ThinkingStance, "bank": CartridgeBank::Base, "token_ids": [4]}],
        })).unwrap();
        let opposing = CaptureHistory {
            role: EvidenceRole::Negative,
            ..history.clone()
        };
        let mut different_phase = opposing.clone();
        different_phase.spans[0].requested_bank = CartridgeBank::Base;
        let mut different_weights = opposing.clone();
        different_weights.spans[0].bank = CartridgeBank::ThinkingStance;
        let mut different_tokens = opposing.clone();
        different_tokens.spans[0].token_ids = vec![5];
        let mut rows = VerificationRows::default();
        let mut visit =
            |source, history| rows.insert(layer, &[2.], &[1.], Some((source, Some(history))));
        assert_eq!(
            visit(&positive, &history).unwrap(),
            visit(&negative, &opposing).unwrap()
        );
        for wrong in [&different_phase, &different_weights, &different_tokens] {
            assert!(visit(&negative, wrong)
                .unwrap_err()
                .to_string()
                .contains("conflicting physical history"));
        }
    }
}
