//! Wire receipt **integrity** invariants: the impossible shape where the decoded-mode numerator
//! exceeds a positive denominator is now unrepresentable in `ModeDecodeAudit` (its smart
//! constructor rejects it and a JSON file carrying it fails to deserialize), while the legacy
//! `N / 0` form that shipped cartridges record stays loadable.

use portia_compiler::wire::{
    ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
};
use std::collections::BTreeMap;

fn receipt(mode_decode: ModeDecodeAudit) -> WireBisimulationReceipt {
    WireBisimulationReceipt {
        total_leaves_verified: 1,
        positive_rows_checked: 1,
        negative_rows_checked: 1,
        min_positive_gate_pre_silu: 3.2,
        max_negative_gate_pre_silu: -8.0,
        max_negative_swiglu_leak_l2: 0.001,
        min_positive_chordal_cosine: 0.99,
        mode_decode,
        residual_source: ResidualSource::ObservedResiduals,
        bisimulation_holds: true,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
    }
}

fn manifest(rcpt: WireBisimulationReceipt) -> WireCartridgeManifestJson {
    WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_compatibility: None,
        base_intermediate_size: 3584,
        widened_slots: 64,
        banks: BTreeMap::new(),
        permanent_static: BTreeMap::new(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: Some(rcpt),
    }
}

#[test]
fn a_receipt_can_never_match_more_decodes_than_it_checked() {
    // `matches > checked > 0` is the impossible shape a shipped receipt must never carry: the smart
    // constructor rejects it outright, before any manifest can hold it.
    for (matches, checked) in [(3usize, 2usize), (5, 1), (4488, 1)] {
        let err = ModeDecodeAudit::new(checked, matches)
            .expect_err("self-inconsistent decode audit must be rejected at construction")
            .to_string();
        assert!(
            err.contains("mode-decode audit claims"),
            "unexpected error: {err}"
        );
    }
    // The same shape smuggled in through JSON is a deserialization error, so a stale file cannot
    // reintroduce it either.
    for (matches, checked) in [(3, 2), (4488, 1)] {
        let mut doc = serde_json::to_value(manifest(receipt(ModeDecodeAudit::Unchecked)))
            .expect("manifest serializes");
        let rcpt = doc["bisimulation_receipt"]
            .as_object_mut()
            .expect("receipt object");
        rcpt["decoded_mode_matches"] = serde_json::json!(matches);
        rcpt["mode_decode_checked"] = serde_json::json!(checked);
        assert!(
            WireCartridgeManifestJson::from_json_str(&doc.to_string()).is_err(),
            "{matches} matches / {checked} checked survived from_json_str"
        );
    }
}

#[test]
fn legacy_and_consistent_receipts_stay_loadable() {
    for n in [0usize, 1, 2, 3996] {
        let audits = [
            // The legacy "numerator, no denominator" form shipped cartridges record.
            ModeDecodeAudit::new(0, n).expect("legacy N/0 must stay constructible"),
            // The shape the shipped verifier emits.
            ModeDecodeAudit::new(n, n).expect("n/n is exact"),
        ];
        for audit in audits {
            let m = manifest(receipt(audit));
            m.verify_schema_integrity()
                .unwrap_or_else(|e| panic!("{audit:?} must load, got {e}"));
            let json = m.to_json_compact().expect("serialize");
            let round = WireCartridgeManifestJson::from_json_str(&json).expect("round-trip");
            assert_eq!(round.bisimulation_receipt, Some(receipt(audit)));
        }
    }
    // A cartridge with no receipt at all is still fine (unverified, not inconsistent).
    let mut bare = manifest(receipt(ModeDecodeAudit::Unchecked));
    bare.bisimulation_receipt = None;
    bare.verify_schema_integrity().expect("no receipt at all");
}

#[test]
fn decode_audit_json_keeps_the_flat_pair_and_typed_residual_source() {
    let audit = ModeDecodeAudit::new(7, 7).expect("exact");
    assert!(audit.is_checked() && audit.is_exact());
    let m = manifest(receipt(audit));
    let doc = serde_json::to_value(&m).expect("serialize");
    let rcpt = doc["bisimulation_receipt"].as_object().expect("object");
    // The wire still carries the flat pair, never a nested object.
    assert_eq!(rcpt["decoded_mode_matches"], serde_json::json!(7));
    assert_eq!(rcpt["mode_decode_checked"], serde_json::json!(7));
    assert_eq!(rcpt["residual_source"], serde_json::json!("observed_residuals"));
    // Legacy `N / 0` keeps its exact previous bytes too.
    let legacy = serde_json::to_value(manifest(receipt(
        ModeDecodeAudit::new(0, 4).expect("legacy"),
    )))
    .expect("serialize");
    assert_eq!(
        legacy["bisimulation_receipt"]["decoded_mode_matches"],
        serde_json::json!(4)
    );
    assert_eq!(
        legacy["bisimulation_receipt"]["mode_decode_checked"],
        serde_json::json!(0)
    );
}
