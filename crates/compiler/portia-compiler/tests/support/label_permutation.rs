//! Shared calibration populations and receipt checks for native and widened label controls.
use portia_compiler::concolic::label_permuted::{LabelPermutedControlReceipt, TwinFamilyFitGroup};
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::WireCartridgeManifestJson;
use serde_json::{json, Value};
use std::path::Path;

/// Return the two calibration rows in cursor order, varying only the named jitter axis.
pub fn jittered_rows(d: usize, fixed: &[(usize, f64)], jitter_axis: usize) -> Vec<Vec<f64>> {
    [-0.125, 0.125]
        .into_iter()
        .map(|jitter| {
            let mut row = vec![0.0; d];
            for &(axis, value) in fixed {
                row[axis] = value;
            }
            row[jitter_axis] = jitter;
            row
        })
        .collect()
}

pub struct IsometricTwins {
    pub pos: Vec<Vec<f64>>,
    pub neg: Vec<Vec<f64>>,
    pub twin_groups: Vec<TwinFamilyFitGroup>,
    pub bg_e6: Vec<Vec<f64>>,
    pub pos0_off_e7: Vec<Vec<f64>>,
}

impl IsometricTwins {
    pub fn new(d: usize, stratum: &str) -> Self {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut twin_groups = Vec::new();
        for k in 0..2 {
            let arm = |signal| {
                jittered_rows(d, &[(1, -24.0), (2 + k, signal), (6, -8.0), (7, -8.0)], 14)
            };
            let target = arm(40.0);
            let lookalike = arm(-40.0);
            twin_groups.push(TwinFamilyFitGroup {
                family_id: format!("fam_{stratum}_{k}"),
                stratum_key: format!("discourse:{stratum}"),
                target_arm_states: StateMatrix::from_rows("target arm", &target).unwrap(),
                lookalike_arm_states: StateMatrix::from_rows("lookalike arm", &lookalike).unwrap(),
            });
            pos.extend(target);
            neg.extend(lookalike);
        }
        let off_rows = |axis: usize| {
            [64.0, 72.0]
                .into_iter()
                .map(|value| {
                    let mut row = vec![0.0; d];
                    row[axis] = value;
                    row
                })
                .collect()
        };
        Self {
            pos,
            neg,
            twin_groups,
            bg_e6: off_rows(6),
            pos0_off_e7: off_rows(7),
        }
    }
}

pub fn assert_infeasible_lp_receipt(
    lp_out: &Path,
    rcpt_path: &Path,
) -> (Value, Vec<LabelPermutedControlReceipt>) {
    assert!(
        !lp_out.exists(),
        "non-deployable label_permuted control MUST NOT leave {} on disk",
        lp_out.display()
    );
    assert!(
        rcpt_path.is_file(),
        "expected infeasible control receipt at {}",
        rcpt_path.display()
    );
    let raw = std::fs::read_to_string(rcpt_path).expect("read infeasible_receipt.json");
    assert!(
        WireCartridgeManifestJson::from_json_str(&raw).is_err(),
        "infeasible_receipt.json must never parse as a deployable WireCartridgeManifestJson"
    );
    let val: Value = serde_json::from_str(&raw).expect("parse infeasible_receipt.json");
    assert_eq!(
        val.get("deployable_manifest"),
        Some(&Value::Bool(false)),
        "infeasible_receipt.json must set deployable_manifest == false: {val}"
    );
    let rcpts_val = val
        .get("label_permuted_receipts")
        .cloned()
        .or_else(|| val.get("label_permuted_receipt").cloned().map(|r| json!([r])))
        .expect("expected label_permuted_receipts in infeasible_receipt.json");
    let receipts = serde_json::from_value(rcpts_val).expect("decode label permutation receipts");
    (val, receipts)
}
