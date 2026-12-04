//! Compare published and ephemeral continuations on private slots of one real model.
use anyhow::{Context, Result};
use portia_core::{CartridgeBank, relay::{RelayPhase, protocol::{GenerateRawTokensRequest, RawKvPersistence}}};
use portia_runtime::{FrontierStdioWorker, GeneratedRawTokensOutcome, SharedStdioWorkerHandle, StdioQwenWorkerClient};
use std::sync::{Arc, Mutex};

fn lane(
    mut worker: SharedStdioWorkerHandle,
    persistence: RawKvPersistence,
) -> Result<Vec<GeneratedRawTokensOutcome>> {
    for (slot, prompt) in [("pre_turn", vec![7, 8, 9]), ("default", vec![11])] {
        worker.select_kv_slot(slot);
        worker.generate_raw_tokens(GenerateRawTokensRequest {
            slot_id: Some(slot.into()),
            prompt_token_ids: prompt,
            ..Default::default()
        })?;
    }
    let probe = |worker: &mut SharedStdioWorkerHandle, slot: &str| {
        worker.select_kv_slot(slot);
        worker.generate_raw_tokens(GenerateRawTokensRequest {
            slot_id: Some(slot.into()),
            prefix_slot_id: Some(slot.into()),
            kv_persistence: RawKvPersistence::DiscardEphemeral,
            phase: Some(RelayPhase::ThinkingBody),
            bank: CartridgeBank::ThinkingStance,
            max_new_tokens: 2,
            ..Default::default()
        })
    };
    let snapshot = probe(&mut worker, "pre_turn")?;
    let original = probe(&mut worker, "default")?;
    let thought = worker.generate_raw_tokens(GenerateRawTokensRequest {
        slot_id: Some("default".into()),
        prefix_slot_id: Some("pre_turn".into()),
        append_token_ids: vec![12],
        kv_persistence: persistence,
        phase: Some(RelayPhase::ThinkingBody),
        bank: CartridgeBank::ThinkingStance,
        max_new_tokens: 3,
        ..Default::default()
    })?;
    let current = probe(&mut worker, "default")?;
    assert_eq!(probe(&mut worker, "pre_turn")?, snapshot);
    match persistence {
        RawKvPersistence::DiscardEphemeral => assert_eq!(current, original),
        RawKvPersistence::CommitSlot => assert!(current.seq_len_after > original.seq_len_after),
    }
    Ok(vec![thought, snapshot, current])
}

pub(super) fn check(
    physical: &Arc<Mutex<StdioQwenWorkerClient>>,
    frontier: &FrontierStdioWorker,
) -> Result<()> {
    let policies = [RawKvPersistence::CommitSlot, RawKvPersistence::DiscardEphemeral];
    let mut serial = Vec::new();
    for (job, policy) in policies.into_iter().enumerate() {
        serial.push(lane(SharedStdioWorkerHandle::qwen_job(Arc::clone(physical), job), policy)?);
    }
    let handles = frontier.qwen_cohort(&[0, 1])?;
    std::thread::scope(|scope| -> Result<()> {
        let tasks: Vec<_> = handles.into_iter().zip(policies)
            .map(|(worker, policy)| scope.spawn(move || lane(worker, policy))).collect();
        for (task, expected) in tasks.into_iter().zip(serial) {
            assert_eq!(task.join().ok().context("mixed raw lane panicked")??, expected);
        }
        Ok(())
    })?;
    assert_eq!(frontier.actual_max_batch_size_by_operation().raw, 2);
    Ok(())
}
