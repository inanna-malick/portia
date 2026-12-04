use anyhow::{ensure, Result};
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner};
use portia_runtime::{
    CaptureRequest, PrefillOutcome, SharedStdioWorkerHandle, StdioQwenWorkerClient, WorkerTransport,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

const LANES: usize = 4;
const STEPS: usize = 5;
const FAMILY: &str = "Qwen/Qwen3.5-0.8B";

#[test]
fn worker_sharing_allocates_the_requested_processes_and_private_kv_slots() -> Result<()> {
    use portia_lab::WorkerSharing::{Auto, FrontierBatch, ProcessPerJob, SharedVram};
    let dir = tempfile::tempdir()?;
    let metadata = dir.path().join("metadata.json");
    let reply = metadata.to_string_lossy().replace('\'', "'\\''");
    let command = format!(r#"while IFS= read -r request; do
        case "$request" in
            *runtime_metadata*) cat '{reply}' ;;
            *) echo '{{"status":"unknown_op","op":"drop_kv_slot"}}' ;;
        esac
    done"#);
    for (sharing, isolated_slots, frontier_slots, processes, expected_cap) in [
        (SharedVram, true, true, 1, None),
        (ProcessPerJob, true, true, LANES, None),
        (SharedVram, false, false, LANES, None),
        (Auto, true, false, 1, None),
        (Auto, false, false, LANES, None),
        (Auto, true, true, 1, Some(2)),
        (FrontierBatch, true, true, 1, Some(2)),
    ] {
        let mut capabilities = Vec::new();
        if isolated_slots { capabilities.push("isolated_kv_slots"); }
        if frontier_slots { capabilities.push("frontier_slot_batch"); }
        let response = serde_json::json!({
            "status": "runtime_metadata", "executable_ready": true, "available_banks": [],
            "provenance": {"measured_hello": {
                "canonical_model_family": FAMILY, "config_sha256": "a".repeat(64),
                "tokenizer_sha256": "b".repeat(64), "compute_dtype": "bfloat16",
                "rmsnorm_convention": "one_plus_offset", "rms_norm_eps": 1e-6,
                "query_layout": "interleaved_output_gate", "tie_word_embeddings": true,
                "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 4,
                "vocab_size": 128, "capabilities": capabilities,
            }},
        });
        std::fs::write(&metadata, format!("{response}\n"))?;
        let command = command.clone();
        let (slots, frontier) = portia_lab::test_support::run_on_lab_runtime(portia_lab::test_support::prewarm_qwen_slots(
            Some(LANES), LANES, sharing, Some(2), None, move |_, _| {
                let mut worker = StdioQwenWorkerClient::spawn_shell(&command)?;
                worker.handshake_runtime_metadata(FAMILY)?;
                Ok(worker.into())
            },
        ))?;
        assert_eq!(frontier.as_ref().map(portia_runtime::FrontierStdioWorker::effective_max_batch_size), expected_cap);
        assert_eq!(slots.len(), LANES);
        let mut pids = BTreeSet::new();
        let mut identities = BTreeSet::new();
        for (job, slot) in &slots {
            let pid = slot.physical().worker_pid();
            pids.insert(pid);
            let name = if processes == 1 { format!("nursery.{job}.default") } else { "default".to_owned() };
            assert_eq!(slot.kv_slot(), name);
            assert!(identities.insert((pid, name)));
        }
        assert_eq!(pids.len(), processes);
    }
    Ok(())
}

fn phase_bank(lane: usize, second: bool) -> CartridgeBank {
    if lane.is_multiple_of(2) ^ second {
        CartridgeBank::ThinkingStance
    } else {
        CartridgeBank::ModePayload(Mode::Read)
    }
}

fn step(worker: &mut SharedStdioWorkerHandle, lane: usize, index: usize) -> Result<PrefillOutcome> {
    let (bank, text) = match index {
        0 => (
            CartridgeBank::Base,
            if lane < 2 {
                "<|im_start|>user\nInspect dispatches."
            } else {
                "<|im_start|>user\nInspect invoices."
            },
        ),
        1 | 3 => (phase_bank(lane, index == 3), ";"),
        2 | 4 => (CartridgeBank::Base, ":"),
        _ => unreachable!(),
    };
    let kv = if index == 0 {
        KvPrefillDisposition::ResetSessionKv
    } else {
        KvPrefillDisposition::AppendIntraTurnKv
    };
    Ok(worker.prefill(
        bank,
        PenOwner::HarnessPen,
        NormalizedWireChunk::from_user_prompt_envelope(text),
        kv,
        &CaptureRequest::pre_mlp(vec![1, 2]),
    )?)
}

#[test]
fn four_interleaved_jobs_reproduce_serial_steered_logits_and_cached_states() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../scripts")
        .canonicalize()?;
    let builder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/oracle_capture/phase_banks.py");
    let checkpoint = dir
        .path()
        .join("models--Qwen--Qwen3.5-0.8B/snapshots/phase-banks");
    let overlay = dir.path().join("banks.json");
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let build = Command::new(&python)
        .arg(builder)
        .arg(&checkpoint)
        .arg(&overlay)
        .env("PYTHONPATH", &scripts)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()?;
    ensure!(
        build.status.success(),
        "phase bank fixture: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let expected: BTreeMap<String, u32> = serde_json::from_slice(&build.stdout)?;
    let quote = |path: &Path| format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"));
    let command = format!(
        "env CUDA_VISIBLE_DEVICES='' PORTIA_DEVICE=cpu PORTIA_DTYPE=bfloat16 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 {} {} --model-path {} --model-family {FAMILY} --cartridge-json {}",
        quote(Path::new(&python)), quote(&scripts.join("portia_qwen_stdio_worker.py")), quote(&checkpoint), quote(&overlay),
    );
    let run = |jobs| -> Result<Vec<Vec<PrefillOutcome>>> {
        let command = command.clone();
        let (mut slots, _) = portia_lab::test_support::run_on_lab_runtime(
            portia_lab::test_support::prewarm_qwen_slots(Some(jobs), jobs, portia_lab::WorkerSharing::SharedVram, None, None, move |_, _| {
                let mut worker = StdioQwenWorkerClient::spawn_shell(&command)?;
                worker.handshake_runtime_metadata(FAMILY)?;
                Ok(worker.into())
            }),
        )?;
        assert_eq!(slots.len(), jobs);
        let pids: BTreeSet<_> = slots
            .iter()
            .map(|(_, worker)| worker.worker_pid())
            .collect();
        assert!(pids.len() == 1 && !pids.contains(&None));
        let mut replies = vec![Vec::new(); LANES];
        for batch in (0..LANES).step_by(jobs) {
            for index in 0..STEPS {
                for (job, worker) in &mut slots {
                    let lane = batch + *job;
                    replies[lane].push(step(worker, lane, index)?);
                }
            }
        }
        Ok(replies)
    };
    let serial = run(1)?;
    for (lane, rows) in serial.iter().enumerate() {
        for index in [1, 3] {
            let bank = phase_bank(lane, index == 3);
            assert_eq!(
                rows[index].top_token_ids.first(),
                Some(&expected[bank.wire_key()])
            );
        }
    }
    // Same prefix and identical Base continuation, with opposite previous writers.
    assert!(!serial[0][2].captured_layers.is_empty());
    assert_ne!(serial[0][2].captured_layers, serial[1][2].captured_layers);
    assert_eq!(serial, run(LANES)?);
    Ok(())
}
