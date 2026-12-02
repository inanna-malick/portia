//! Structural native compilation for the bank routing and worker-protocol fixtures.
use super::wire_api::{
    deployment::{recurrent::NativeSourceCommitment, InstalledSubstrate},
    fitting::{CompilationReceipt, FitDisposition, NativeOrigin},
    stage_replay::{StageInterferenceReceipt, StageInterferenceReport},
};
use std::collections::{BTreeMap, BTreeSet};

fn native_receipt(overlay: &CompilationReceipt, executable: &str) -> CompilationReceipt {
    let duty = "native_latch".to_owned();
    let mut native = overlay.clone();
    native.plan_sha256 = "7".repeat(64);
    native.capture_sha256 = "8".repeat(64);
    native.executable_sha256 = executable.to_owned();
    native.stages = BTreeMap::from([(
        duty.clone(),
        FitDisposition::Fitted {
            worlds: overlay.worlds(),
        },
    )]);
    let allocation = "9".repeat(64);
    let history = "6".repeat(64);
    native.interference = Some(StageInterferenceReport {
        allocated_groups: 1,
        omitted_groups: BTreeSet::new(),
        executable_sha256: native.executable_sha256.clone(),
        allocation_sha256: allocation.clone(),
        stages: vec![StageInterferenceReceipt {
            payload_guard_margins: Vec::new(),
            stage_index: 0,
            receiver_groups: BTreeSet::from([0]),
            predecessor_groups: BTreeSet::new(),
            deployed_groups: BTreeSet::from([0]),
            allocation_sha256: allocation,
            predecessor_executable_sha256: None,
            deployed_executable_sha256: Some(native.executable_sha256.clone()),
            predecessor_history_sha256: history.clone(),
            deployed_history_sha256: history.clone(),
            predecessor_inputs_sha256: history.clone(),
            deployed_inputs_sha256: history,
            min_signed_bf16_input_delta: 0.,
            max_signed_bf16_input_delta: 0.,
            max_bf16_input_delta: 0.,
            receiver_bound: 0.,
        }],
    });
    native
}

pub fn registration(
    overlay: &CompilationReceipt,
    source_sha: &str,
    executable: &str,
    slot: super::ClipboardSlotId,
) -> NativeSourceCommitment {
    NativeSourceCommitment::published(
        source_sha.to_owned(),
        "b".repeat(64),
        &native_receipt(overlay, executable),
        &BTreeMap::from([(slot, "native_latch".to_owned())]),
    )
    .unwrap()
}

pub fn origin(
    overlay: &CompilationReceipt,
    installed: &InstalledSubstrate,
    source_sha: &str,
) -> NativeOrigin {
    let host = installed.recurrent_host.as_ref().unwrap();
    NativeOrigin {
        source_substrate_sha256: source_sha.to_owned(),
        installed_substrate_sha256: installed.sha256.clone(),
        source_manifest_sha256: "b".repeat(64),
        host: host.clone(),
        slot_stages: BTreeMap::from([(host.slots[0].slot, "native_latch".to_owned())]),
        compilation: Box::new(native_receipt(overlay, &host.pin_executable_sha256)),
    }
}
