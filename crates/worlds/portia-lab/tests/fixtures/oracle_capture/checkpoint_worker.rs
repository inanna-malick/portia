//! Script public decisions on the normal Qwen stdio wire with a pinned checkpoint tokenizer.
//! The helper reports CPU grammar/transport evidence. It never loads neural weights.
use anyhow::{ensure, Result};
use portia_core::Mode;
use serde_json::json;
use std::path::Path;

pub(crate) struct ScriptedTurn {
    pub mode: Mode,
    pub plan: String,
    pub payload: String,
}

pub(crate) fn write_scripted_checkpoint_worker(
    dir: &Path,
    tokenizer_json: &Path,
    model_id: &str,
    decisions: &[ScriptedTurn],
) -> Result<String> {
    ensure!(
        tokenizer_json
            .file_name()
            .is_some_and(|p| p == "tokenizer.json"),
        "pass the original HF snapshot tokenizer.json (the worker also loads its config)"
    );
    ensure!(
        !decisions.is_empty(),
        "script needs at least one public decision"
    );
    std::fs::create_dir_all(dir)?;
    let script = dir.join("checkpoint-worker.py");
    std::fs::write(&script, include_str!("checkpoint_worker.py"))?;
    let tokenizer = lark_bpe_proptest::TokenizerHarness::from_hf_tokenizer_json(tokenizer_json)?;
    let turns: Vec<_> = decisions
        .iter()
        .map(|turn| {
            json!({
                "mode": turn.mode.as_str(), "thinking": "Review the current evidence.",
                "plan": turn.plan, "payload": turn.payload,
                "close": turn.mode.route_tag().close_tag(),
                "header_ids": tokenizer.tokenize_str(&format!(" {}]", turn.mode.as_str())),
            })
        })
        .collect();
    let config = dir.join("checkpoint-worker.json");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut banks = vec!["OrientTrunk"];
    for mode in Mode::ALL {
        banks.push(portia_core::CartridgeBank::ModePayload(mode).wire_key());
        banks.push(portia_core::CartridgeBank::ModePlan(mode).wire_key());
    }
    for kind in [
        portia_core::PrefillSegmentKind::User,
        portia_core::PrefillSegmentKind::Schema,
        portia_core::PrefillSegmentKind::ToolObs,
    ] {
        banks.push(portia_core::CartridgeBank::PrefillSegment(kind).wire_key());
    }
    // HF snapshot files can be symlinks into the blob store. Resolve the snapshot directory
    // without losing its revision, tokenizer_config.json or other adjacent configuration files.
    let snapshot = tokenizer_json
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()?;
    std::fs::write(
        &config,
        serde_json::to_vec(&json!({
            "snapshot": snapshot, "model": model_id, "turns": turns, "banks": banks,
            "scripts": root.join("scripts").canonicalize()?,
        }))?,
    )?;
    let quote = |p: &Path| format!("'{}'", p.to_string_lossy().replace('\'', "'\\''"));
    Ok(format!(
        "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 python3 -u {} {}",
        quote(&script.canonicalize()?),
        quote(&config.canonicalize()?)
    ))
}

#[test]
#[ignore = "requires the local Qwen tokenizer snapshot and the Nix worker environment"]
fn checkpoint_worker_checks_native_mask_and_exact_ack_before_advancing_the_cursor() -> Result<()> {
    use portia_core::relay::RelayPhase;
    use portia_core::{
        CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
    };
    use portia_runtime::{CaptureRequest, StdioQwenWorkerClient, WorkerTransport};
    let model = "Qwen/Qwen3.5-0.8B-Base";
    let snapshot = portia_compiler::find_latest_hf_snapshot(model)
        .ok_or_else(|| anyhow::anyhow!("missing signed tokenizer snapshot for {model}"))?;
    let scratch = tempfile::tempdir()?;
    let cmd = write_scripted_checkpoint_worker(
        scratch.path(),
        &snapshot.join("tokenizer.json"),
        model,
        &[ScriptedTurn {
            mode: Mode::Ask,
            plan: "Check the current receipt.".into(),
            payload: "Which receipt?".into(),
        }],
    )?;
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)?;
    worker.handshake_runtime_metadata(model)?;
    let bank = CartridgeBank::OrientTrunk;
    let prefix = worker.prefill(
        bank,
        PenOwner::HarnessPen,
        NormalizedWireChunk::from_user_prompt_envelope("<|im_start|>"),
        KvPrefillDisposition::AppendIntraTurnKv,
        &CaptureRequest::none(),
    )?;
    assert_eq!(prefix.token_ids, [portia_core::bpe::TOKEN_IM_START]);
    let phase = RelayPhase::ModeLabel;
    let pen = PenOwner::RouterPen;
    let q = GrammarCartridgeSpec::lark("start: \" Ask]\"");
    let proposal = worker.sample_token(bank, pen, phase, None, Some(q), None)?;
    assert_eq!(proposal.token_piece, " Ask");
    let mismatch = worker
        .consume_token(bank, pen, 60, &CaptureRequest::none())
        .unwrap_err();
    assert!(mismatch.to_string().contains("substitution"), "{mismatch}");

    worker.reset_session()?;
    worker.prefill(
        bank,
        PenOwner::HarnessPen,
        NormalizedWireChunk::from_user_prompt_envelope("[MODE:"),
        KvPrefillDisposition::AppendIntraTurnKv,
        &CaptureRequest::none(),
    )?;
    let invalid = GrammarCartridgeSpec::lark("start: \" Read]\"");
    let failure = worker
        .sample_token(bank, pen, phase, None, Some(invalid), None)
        .unwrap_err();
    assert!(
        failure.to_string().contains("outside mounted mask"),
        "{failure}"
    );
    let rows: Vec<serde_json::Value> =
        std::fs::read_to_string(scratch.path().join("worker-events.jsonl"))?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
    let rejected = rows
        .iter()
        .find(|row| row["op"] == "consume_token")
        .unwrap();
    assert_eq!(rejected["token_start"], rejected["token_end"]);
    assert_eq!(rejected["byte_start"], rejected["byte_end"]);
    let allowed = rows.iter().find(|row| row["op"] == "sample_token").unwrap();
    let mask = |id: u64| -> Result<bool> {
        let sha = allowed["sampler_mask_sha256"].as_str().unwrap();
        let bytes = std::fs::read(
            scratch
                .path()
                .join("sampler_masks")
                .join(format!("{sha}.bin")),
        )?;
        Ok(bytes[id as usize / 8] & (1 << (id % 8)) != 0)
    };
    assert!(mask(proposal.token_id.into())?);
    let tokenizer = lark_bpe_proptest::TokenizerHarness::from_hf_tokenizer_json(&snapshot.join("tokenizer.json"))?;
    assert!(!mask(tokenizer.tokenize_str(" Read]")[0].into())?);
    Ok(())
}
