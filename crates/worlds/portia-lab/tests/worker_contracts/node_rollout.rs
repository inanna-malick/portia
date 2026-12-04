//! Binding measured room receipts to a live worker, installed weights and token history.
use anyhow::Result;
use portia_arch::{model_identity::RuntimeProvenance, wire::deployment::InstalledSubstrate};
use portia_core::{CartridgeBank, PenOwner};
use portia_lab::nursery_cmd::scenario_tree::{run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig, RecordedSqlRoom, RecordedSqlSource, ScenarioNodeReceipt};
use portia_lab::test_support::{
    acquire_rollout_source, rollout_source_identity, legacy_rollout_room, verify_rollout_source,
    replay_spans, post_think_rollout_source, thinking_budget_counts,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, StdioQwenWorkerClient};
use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, fs};

#[test]
fn calibration_rollout_seal_binds_workers_weights_consumed_tokens_and_room_turns() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("config.json"),
        br#"{"intermediate_size":4}"#,
    )?;
    fs::write(dir.path().join("tokenizer.json"), b"{}")?;
    let shard = dir.path().join("model.safetensors");
    let write_weight = |word: &[u8]| -> Result<()> {
        let t =
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![word.len()], word)?;
        Ok(safetensors::tensor::serialize_to_file(
            [("w", t)],
            None,
            &shard,
        )?)
    };
    write_weight(&[1, 2])?;
    let installed = InstalledSubstrate::read(dir.path())?;
    let prov: RuntimeProvenance = serde_json::from_value(serde_json::json!({
        "actual_model_loaded":true, "requested_model":"Qwen/Qwen3.5-0.8B-Base",
        "effective_tokenizer_sha256":"e".repeat(64), "device":"cpu",
        "measured_hello": {
            "canonical_model_family":"Qwen/Qwen3.5-0.8B-Base", "config_sha256":installed.files["config.json"],
            "tokenizer_sha256":installed.worker_tokenizer_sha256, "compute_dtype":"bfloat16",
            "rmsnorm_convention":"one_plus_offset", "rms_norm_eps":1e-6, "query_layout":"interleaved_output_gate",
            "tie_word_embeddings":true, "hidden_size":4, "intermediate_size":4, "num_hidden_layers":1,
            "num_attention_heads":1, "num_key_value_heads":1, "head_dim":4, "vocab_size":128
        }
    }))?;
    let source = RecordedSqlSource::measure(&prov, &installed)?;
    // An SSH lane names a worker-only path. Its optional runtime_metadata receipt
    // carries the native file inventory, independently of the coordinator mount.
    let mut remote_provenance = prov.clone();
    remote_provenance.resolved_model_path = Some("/remote-only/private/model".into());
    let response = serde_json::json!({
        "status": "runtime_metadata", "provenance": remote_provenance, "executable_ready": true,
        "available_banks": [], "installed_substrate": installed,
    });
    let reply_file = dir.path().join("remote-reply.json");
    fs::write(&reply_file, serde_json::to_vec(&response)?)?;
    let rpc = dir.path().join("remote.py");
    fs::write(&rpc, r#"import json, sys
with open(sys.argv[1]) as f: reply = json.load(f)
for line in sys.stdin:
    request = json.loads(line)
    assert request["op"] == "runtime_metadata"
    payload = dict(reply)
    if not request.get("include_installed_substrate", False): del payload["installed_substrate"]
    print(json.dumps(payload), flush=True)
"#)?;
    let mut worker = StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {} {}", rpc.display(), reply_file.display()))?;
    worker.set_remote_worker(true);
    worker.handshake_runtime_metadata(&remote_provenance.requested_model)?;
    let mut paths = BTreeMap::new();
    let (remote, measured) = acquire_rollout_source(&mut worker, &mut paths)?;
    assert!(paths.is_empty());
    assert_eq!(installed, measured);
    assert_eq!(rollout_source_identity(&source).0, rollout_source_identity(&remote).0);
    verify_rollout_source(&remote, &worker.provenance, &installed)?;
    let cfg = ProceduralTreeRunConfig {
        episodes: 1,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        self_check: true,
        structural_only: true,
        ..Default::default()
    };
    let mut receipt = run_procedural_nursery_tree_sweep(&cfg)?
        .episodes
        .remove(0)
        .nodes
        .remove(0);
    assert!(receipt.rollout.is_none() && receipt.sql_socket_span.is_none());
    receipt.wire_style = Some(rollout_source_identity(&source).1);
    let input = EpisodeWireSpan {
        thinking_budget_forced: false,
        kind: EpisodeSpanKind::UserPromptSegment {
            turn_index: 0,
            segment: portia_core::PrefillSegmentKind::User,
        },
        pen: PenOwner::HarnessPen,
        requested_bank: CartridgeBank::Base,
        resolved_bank: CartridgeBank::Base,
        producer_bank: None,
        inferred_mode: None,
        text: "x".into(),
        token_ids: vec![42],
        captured_layers: Default::default(),
        captured_sites: Default::default(),
    };
    let bank = "a".repeat(64);
    let sealed = RecordedSqlRoom::seal(&receipt, &source, vec![input.clone()], vec![input], &bank)?;
    assert!(sealed.verify(&receipt, &source, &"b".repeat(64)).is_err());
    sealed.verify(&receipt, &source, &bank)?;
    sealed.verify(&receipt, &remote, &bank)?;
    let legacy = legacy_rollout_room(&receipt, &source, &sealed, &bank)?;
    legacy.verify(&receipt, &source, &bank)?;
    assert!(legacy.verify(&receipt, &remote, &bank).is_err());
    let mut ambiguous = receipt.clone();
    ambiguous.sql_socket_span = sealed.spans.first().cloned();
    assert!(sealed.verify(&ambiguous, &source, &bank).is_err());
    let mut different = sealed.clone();
    different.spans[0].token_ids[0] += 1;
    assert!(different.verify(&receipt, &source, &bank).is_err());
    let mut tampered_settled = sealed.clone();
    tampered_settled.settled_spans[0].token_ids[0] += 1;
    assert!(tampered_settled.verify(&receipt, &source, &bank).is_err());
    let mut replaced = receipt.clone();
    replaced.turns[0].plan.push('!');
    assert!(sealed.verify(&replaced, &source, &bank).is_err());
    let mut mounted_prov = prov.clone();
    mounted_prov.cartridge_mounted = true;
    mounted_prov.cartridge_sha256 = Some("b".repeat(64));
    mounted_prov.measured_hello.as_mut().unwrap().mounted_banks_sha256 = Some("c".repeat(64));
    let mounted_source = RecordedSqlSource::measure(&mounted_prov, &installed)?;
    check_historical_qwen_bank_aliases(&receipt, &mounted_source, &source, &sealed.spans[0], &bank)?;
    check_forced_close_reporting(&receipt, &source, &sealed, &bank)?;
    write_weight(&[3, 4])?;
    let changed = InstalledSubstrate::read(dir.path())?;
    assert!(verify_rollout_source(&remote, &worker.provenance, &changed).is_err());
    let modified_weights = RecordedSqlSource::measure(&prov, &changed)?;
    assert!(sealed.verify(&receipt, &modified_weights, &bank).is_err());
    let mut absent = prov.clone();
    absent.actual_model_loaded = false;
    assert!(RecordedSqlSource::measure(&absent, &installed).is_err());
    let mut foreign = prov;
    foreign.measured_hello.as_mut().unwrap().config_sha256 = "f".repeat(64);
    assert!(RecordedSqlSource::measure(&foreign, &installed).is_err());
    Ok(())
}

fn check_historical_qwen_bank_aliases(
    receipt: &ScenarioNodeReceipt,
    measured: &RecordedSqlSource,
    foreign: &RecordedSqlSource,
    base: &EpisodeWireSpan,
    bank: &str,
) -> Result<()> {
    use portia_core::{relay::{BankResolutionPolicy, RelayPhase}, Mode};
    let orient = CartridgeBank::OrientTrunk;
    let probe = CartridgeBank::ModePayload(Mode::Probe);
    let read = CartridgeBank::ModePayload(Mode::Read);
    let base_bank = CartridgeBank::Base;
    let span = |index, phase, mode, requested, resolved, producer| EpisodeWireSpan {
        kind: EpisodeSpanKind::AssistantRelaySpan { turn_index: 0, span_index: index, phase },
        pen: if phase == RelayPhase::ModeLabel { PenOwner::RouterPen } else { PenOwner::PayloadPen },
        requested_bank: requested,
        resolved_bank: resolved,
        producer_bank: Some(producer),
        inferred_mode: mode,
        ..base.clone()
    };
    let original = [
        span(0, RelayPhase::ModeLabel, None, orient, orient, orient),
        span(1, RelayPhase::PayloadBody, Some(Mode::Probe), probe, probe, probe),
        span(2, RelayPhase::PayloadBody, Some(Mode::Read), read, read, read),
        // An unrelated mislabeled bank cannot be accepted as a legacy alias.
        span(3, RelayPhase::ModeLabel, None, orient, probe, probe),
    ];
    let seal = RecordedSqlRoom::seal(receipt, measured, original.to_vec(), Vec::new(), bank)?;
    let inventory = BTreeSet::from([CartridgeBank::ThinkingStance, read]);
    let policy = BankResolutionPolicy::MeasuredManifest(inventory.clone());
    let physical = replay_spans(&seal, receipt, measured, bank, &policy)?;
    for (span, prior) in physical[..2].iter().zip(&original[..2]) {
        assert_eq!(span.resolved_bank, base_bank);
        assert_eq!(span.producer_bank, Some(base_bank));
        assert_eq!(span.requested_bank, prior.requested_bank);
        assert_eq!(span.token_ids, prior.token_ids);
    }
    assert_eq!(&physical[2..], &original[2..]);
    assert_eq!(seal.spans, original);
    assert!(matches!(replay_spans(&seal,
        receipt, measured, bank, &BankResolutionPolicy::ManifestMounted(inventory),
    )?, Cow::Borrowed(_)));
    assert!(replay_spans(&seal, receipt, foreign, bank, &policy).is_err());
    let mut tampered = seal.clone();
    tampered.spans[0].token_ids[0] += 1;
    assert!(replay_spans(&tampered, receipt, measured, bank, &policy).is_err());
    Ok(())
}

fn check_forced_close_reporting(
    baseline: &ScenarioNodeReceipt, source: &RecordedSqlSource, historical: &RecordedSqlRoom, bank: &str,
) -> Result<()> {
    use portia_nursery::procedural_sql::NodeEvalVerdict;
    let json = serde_json::to_value(baseline)?;
    assert!(json["turns"][0].get("thinking_budget_forced").is_none());
    assert!(json.get("unfinished_thinking_budget_forced").is_none());
    historical.verify(&serde_json::from_value(json)?, source, bank)?;

    let source = post_think_rollout_source(source);
    let mut receipt = baseline.clone();
    receipt.depth = 2;
    receipt.wire_style = Some(rollout_source_identity(&source).1);
    receipt.turns[0].thinking_budget_forced = true;
    receipt.unfinished_thinking_budget_forced = true;
    let forced = |turn_index| EpisodeWireSpan {
        thinking_budget_forced: true,
        kind: EpisodeSpanKind::AssistantRelaySpan { turn_index, span_index: 2, phase: portia_core::relay::RelayPhase::ThinkingBody },
        requested_bank: CartridgeBank::ThinkingStance,
        token_ids: vec![rollout_source_identity(&source).2],
        text: "</think>".into(),
        ..historical.spans[0].clone()
    };
    let spans = vec![forced(receipt.depth), forced(receipt.depth + receipt.turns.len())];
    let seal = RecordedSqlRoom::seal(&receipt, &source, spans.clone(), Vec::new(), bank)?;
    seal.verify(&receipt, &source, bank)?;

    receipt.verdict = NodeEvalVerdict::Failed { failure: portia_nursery::procedural_sql::OracleFailure::Aborted("payload cap".into()) };
    let failed = receipt.clone();
    assert_eq!(thinking_budget_counts([&failed]).1[&2].thinking_budget_forced_turns_by_verdict["failed"], 2);
    receipt.depth = 1;
    receipt.unfinished_thinking_budget_forced = false;
    receipt.verdict = NodeEvalVerdict::Perfect;
    let (overall, by_depth) = thinking_budget_counts([&failed, &receipt]);
    assert_eq!(by_depth[&1].thinking_budget_forced_turns_by_verdict["perfect"], 1);
    assert_eq!(overall.thinking_budget_forced_turns_by_verdict.values().sum::<usize>(), 3);

    receipt.depth = 2;
    assert!(RecordedSqlRoom::seal(&receipt, &source, spans.clone(), Vec::new(), bank).is_err());
    receipt.unfinished_thinking_budget_forced = true;
    receipt.turns[0].thinking_budget_forced = false;
    assert!(RecordedSqlRoom::seal(&receipt, &source, spans.clone(), Vec::new(), bank).is_err());
    receipt.turns[0].thinking_budget_forced = true;
    let mut corrupt = spans.clone();
    corrupt[0].token_ids = vec![rollout_source_identity(&source).2 + 1];
    assert!(RecordedSqlRoom::seal(&receipt, &source, corrupt, Vec::new(), bank).is_err());
    let mut corrupt = spans;
    corrupt[0].pen = PenOwner::PayloadPen;
    assert!(RecordedSqlRoom::seal(&receipt, &source, corrupt, Vec::new(), bank).is_err());
    Ok(())
}
