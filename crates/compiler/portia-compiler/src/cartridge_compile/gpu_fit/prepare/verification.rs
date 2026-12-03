//! Map per-fit selectors back to the actual source row observed by co-mounted writers.
use super::{EvidenceFold, EvidenceRole, EvidenceRow, LayerIndex};
use crate::lowering::{CaptureHistory, PhysicalCursor};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

/// Local row numbers can repeat between independently registered role matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum EvidenceAddress {
    Global(usize),
    RoleLocal(EvidenceRole, usize),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum VerificationOrigin<'a> {
    RoleLocal,
    Captured {
        row: &'a EvidenceRow,
        history: Option<&'a CaptureHistory>,
    },
    /// A signed source cursor remeasured on the authenticated predecessor.
    Replayed {
        address: EvidenceAddress,
        row: &'a EvidenceRow,
        measured: &'a CaptureHistory,
        executable: Option<&'a str>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Projection<'a> {
    Capture,
    Predecessor(Option<&'a str>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct GlobalAddress<'a> {
    layer: LayerIndex,
    projection: Projection<'a>,
    row: usize,
}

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
    global: BTreeMap<GlobalAddress<'a>, GlobalRow<'a>>,
    projected: BTreeMap<(LayerIndex, Option<&'a str>, PhysicalCursor<'a>), usize>,
}

impl<'a> VerificationRows<'a> {
    pub(super) fn insert(
        &mut self,
        layer: LayerIndex,
        pre: &[f64],
        residual: &[f64],
        origin: VerificationOrigin<'a>,
    ) -> Result<usize> {
        let (registration, address, projected) = match origin {
            VerificationOrigin::RoleLocal => (None, None, None),
            VerificationOrigin::Captured { row, history } => (
                Some((row, history)),
                Some(GlobalAddress {
                    layer,
                    projection: Projection::Capture,
                    row: row.row,
                }),
                None,
            ),
            VerificationOrigin::Replayed {
                address,
                row,
                measured,
                executable,
            } => {
                let global = match address {
                    EvidenceAddress::Global(index) => Some(GlobalAddress {
                        layer, projection: Projection::Predecessor(executable), row: index,
                    }),
                    EvidenceAddress::RoleLocal(..) => None,
                };
                (Some((row, Some(measured))), global, Some((layer, executable, measured.physical_cursor())))
            }
        };
        if let Some((row, Some(h))) = registration {
            ensure!(
                h.world_id == row.world_id && h.pack == row.pack && h.fold == row.fold && h.role == row.role,
                "source row {} at layer {layer} disagrees with its registered history",
                row.row
            );
        }
        let global = address.zip(registration);
        if let Some((address, (row, history))) = global {
            if let Some(prior) = self.global.get_mut(&address) {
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
                ensure!(self.activations[&layer][prior.index] == pre && self.residuals[&layer][prior.index] == residual,
                    "source row {} at layer {layer} has conflicting physical operands under the same projection", row.row);
                prior.history = prior.history.or(history);
                return Ok(prior.index);
            }
        }
        // Authenticated staged tapes can coincide across otherwise independent role matrices.
        // Neither equal row numbers nor equal activations establish this correspondence.
        let index = if let Some(&index) = projected.as_ref().and_then(|key| self.projected.get(key)) {
            ensure!(self.activations[&layer][index] == pre && self.residuals[&layer][index] == residual,
                "registered cursor at layer {layer} has conflicting physical operands under the same projection");
            index
        } else {
            let act = self.activations.entry(layer).or_default();
            let index = act.len();
            act.push(pre.to_vec());
            self.residuals.entry(layer).or_default().push(residual.to_vec());
            if let Some(key) = projected { self.projected.insert(key, index); }
            index
        };
        if let Some((address, (row, history))) = global {
            self.global.insert(
                address,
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
        let first = insert(VerificationOrigin::Captured {
            row: &a,
            history: None,
        })
        .unwrap();
        assert_eq!(
            insert(VerificationOrigin::Captured {
                row: &opposed,
                history: None
            })
            .unwrap(),
            first
        );
        let other = insert(VerificationOrigin::Captured {
            row: &independent,
            history: None,
        })
        .unwrap();
        assert_ne!(other, first);
        let scoped = insert(VerificationOrigin::RoleLocal).unwrap();
        assert_ne!(scoped, other);
        assert_ne!(insert(VerificationOrigin::RoleLocal).unwrap(), scoped);
        assert!(insert(VerificationOrigin::Captured {
            row: &mislabelled,
            history: None
        })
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
        let mut visit = |source, history| {
            rows.insert(
                layer,
                &[2.],
                &[1.],
                VerificationOrigin::Captured {
                    row: source,
                    history: Some(history),
                },
            )
        };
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
    #[test]
    fn measured_predecessor_rejects_forged_input_and_keeps_different_executables_distinct() {
        let layer = LayerIndex::new(1);
        let row = EvidenceRow {
            row: 12,
            world_id: "a".into(),
            pack: "original".into(),
            fold: EvidenceFold::Guard,
            role: EvidenceRole::Positive,
        };
        let history: CaptureHistory = serde_json::from_value(serde_json::json!({
            "world_id":"a","pack":"original","fold":"guard","role":"positive",
            "spans":[{"requested_bank":"OrientTrunk","bank":"Base","token_ids":[8]}]
        }))
        .unwrap();
        let mut forged = history.clone();
        forged.spans[0].token_ids[0] = 9;
        let mut table = VerificationRows::default();
        let mut apply = |history, executable, pre, residual| {
            table.insert(
                layer,
                &[pre],
                &[residual],
                VerificationOrigin::Replayed {
                    address: EvidenceAddress::Global(row.row),
                    row: &row,
                    measured: history,
                    executable,
                },
            )
        };
        let original = apply(&history, None, 1., 2.).unwrap();
        assert_eq!(apply(&history, None, 1., 2.).unwrap(), original);
        assert_ne!(apply(&history, Some("mounted"), 1., 2.).unwrap(), original);
        assert!(apply(&history, None, 3., 2.)
            .unwrap_err()
            .to_string()
            .contains("physical operands"));
        assert!(apply(&history, None, 1., 3.)
            .unwrap_err()
            .to_string()
            .contains("physical operands"));
        assert!(apply(&forged, None, 1., 2.)
            .unwrap_err()
            .to_string()
            .contains("physical history"));
        assert_ne!(
            table
                .insert(
                    layer,
                    &[1.],
                    &[2.],
                    VerificationOrigin::Captured {
                        row: &row,
                        history: Some(&history)
                    }
                )
                .unwrap(),
            original
        );
        let negative = EvidenceRow { role: EvidenceRole::Negative, row: 3, ..row.clone() };
        let off = CaptureHistory { role: EvidenceRole::Negative, ..history.clone() };
        let mut other_routing = off.clone();
        other_routing.spans[0].bank = other_routing.spans[0].requested_bank;
        let mut scoped = |tape, executable, pre| table.insert(
            layer, &[pre], &[2.], VerificationOrigin::Replayed {
                address: EvidenceAddress::RoleLocal(negative.role, negative.row),
                row: &negative, measured: tape, executable,
            });
        assert_eq!(scoped(&off, None, 1.).unwrap(), original);
        assert!(scoped(&off, None, 4.).is_err());
        assert_ne!(scoped(&off, Some("mounted"), 1.).unwrap(), original);
        assert_ne!(scoped(&other_routing, None, 1.).unwrap(), original);
        assert!(scoped(&history, None, 1.).is_err(), "source role must match the signed tape");
    }
}
