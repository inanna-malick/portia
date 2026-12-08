use super::*;
use portia_core::exo::{ExoTurnTerminationKind, ExoWireProfile, KvSlotId};
use portia_core::ThinkingBudgetPolicy;
use portia_exo::scheduler::{ActorScheduler, ActorSchedulerConfig};
use portia_runtime::{spawn_configured_worker, RecordedEffectReply};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[path = "http_runner.rs"]
mod http_runner;

#[derive(serde::Deserialize)]
struct ExpectedTokens {
    thinking: Vec<u32>,
    payload: Vec<u32>,
}

async fn check_transport(
    worker: &mut impl WorkerTransport,
    model: &str,
    expected: &ExpectedTokens,
    tmp: &tempfile::TempDir,
    transport: &str,
) {
    let (encoder, _) = resolve_plain_bpe_encoder_for_model(model).unwrap();
    let jsonl = tmp.path().join(format!("{transport}.jsonl"));
    let sqlite = tmp.path().join(format!("{transport}.sqlite"));
    let deck = GymTraceDeck::open(Some(&jsonl), Some(&sqlite))
        .await
        .unwrap();
    let mut batch_specs = Vec::new();
    let mut expected_batch = Vec::new();
    for profile in [
        ExoWireProfile::LegacyJson,
        ExoWireProfile::NativeSympathetic,
    ] {
        for cap in [1, 3, 4] {
            let case_start = Instant::now();
            let forced = cap == 1;
            let id = format!("{transport}_{profile:?}_{cap}");
            let repo = tmp.path().join(&id);
            init_local_git_repo(&repo, &[("README.md", "closure test")]);
            let sandbox = JjSandbox::init_or_attach(
                InProcessGuestPort::new(
                    portia_exo::DisposableSandboxDir::in_tempdir(tmp, &repo).unwrap(),
                ),
                WorkspaceLease::default(),
            )
            .await
            .unwrap();
            let base_git_rev = sandbox.base_git_rev().to_string();
            let mut cfg = ActorSchedulerConfig {
                wire_profile: profile,
                kv_slot_prefix: Some(id.clone()),
                ..Default::default()
            };
            cfg.sampling.temperature = 1.0;
            cfg.resource_profile.max_orient_thinking_tokens = cap;
            cfg.resource_profile.thinking_budget_policy = ThinkingBudgetPolicy::ForceCloseAtBudget;
            let mut scheduler = ActorScheduler::boot_root(
                worker,
                sandbox,
                "Run Python.",
                TmlReasoningEffort::XHIGH,
                cfg,
                77,
                encoder.clone(),
            )
            .await
            .unwrap();
            let root_slot = worker.active_kv_slot_id().to_owned();
            let slots = [format!("{id}_batch_0"), format!("{id}_batch_1")];
            for slot in &slots {
                assert!(worker.clone_kv_slot(&root_slot, slot).unwrap());
            }
            let boot_elapsed = case_start.elapsed();
            scheduler
                .step_next_turn(worker)
                .await
                .unwrap()
                .expect("completed one live turn");
            let generation_elapsed = case_start.elapsed() - boot_elapsed;
            let mut receipt = scheduler.run_receipt().unwrap();
            let [record] = receipt.turn_records.as_slice() else {
                panic!("expected one action")
            };
            assert_eq!(record.channel, ExoChannel::Python);
            assert!(record.outcome_ok);
            assert_eq!(record.wire_profile, profile);
            assert_eq!(record.thinking_budget_forced, forced);
            assert_eq!(
                record.termination,
                if forced {
                    ExoTurnTerminationKind::ThinkingBudgetForced
                } else {
                    ExoTurnTerminationKind::Clean
                }
            );

            let policy = worker.bank_resolution_policy();
            let start = Instant::now();
            let (replayed, _, wire) = receipt.replay_root_on_cpu(policy.clone()).unwrap();
            let elapsed = start.elapsed();
            eprintln!("{id} one-turn CPU replay {elapsed:?}");
            assert!(elapsed < Duration::from_millis(2), "{id}: {elapsed:?}");
            assert_eq!(replayed.context_tree, receipt.final_root_context_tree);
            let tape = &receipt.episode_replay_tapes[&ActorId::root()];
            let output = tape
                .0
                .iter()
                .find_map(|effect| match effect {
                    RecordedEffectReply::BoundGenerateSpan { reply, .. } => Some(reply),
                    _ => None,
                })
                .expect("request-bound live reply");
            assert_eq!(output.raw_payload, "1");
            let thought: Vec<_> = output
                .spans
                .iter()
                .filter(|s| s.phase == RelayPhase::ThinkingBody)
                .flat_map(|s| &s.token_ids)
                .copied()
                .filter(|id| *id != TOK_END_MESSAGE)
                .collect();
            assert_eq!(
                thought.as_slice(),
                if forced {
                    &expected.thinking[..1]
                } else {
                    &expected.thinking
                }
            );
            assert_eq!(
                output
                    .spans
                    .iter()
                    .filter(|s| s.phase == RelayPhase::PayloadBody)
                    .flat_map(|s| &s.token_ids)
                    .copied()
                    .filter(|id| *id != TOK_END_MESSAGE)
                    .collect::<Vec<_>>(),
                expected.payload
            );
            assert_eq!(output.thinking_budget_forced, forced);
            let flagged: Vec<_> = wire.iter().filter(|s| s.thinking_budget_forced).collect();
            assert_eq!(flagged.len(), usize::from(forced));
            if forced {
                assert_eq!(flagged[0].pen, PenOwner::HarnessPen);
                assert_eq!(flagged[0].token_ids, [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]);
                assert_eq!(
                    flagged[0].resolved_bank,
                    policy.resolve(CartridgeBank::OrientTrunk)
                );
            }

            deck.begin_episode(&ExoEpisodeRow {
                episode_id: id.clone(),
                task_id: id.clone(),
                model: model.into(),
                suite: "cpu".into(),
                base_git_rev,
                base_seed: 77,
                started_unix_ms: 0,
                turns_executed: 1,
                final_posture: None,
                reward: None,
                verdict: None,
            })
            .await
            .unwrap();
            deck.record_turn(&id, record).await.unwrap();
            let rows = deck.load_episode_turns(&id).await.unwrap();
            assert_eq!(rows.len(), 1);
            let json: ActorTurnStreamRecord = serde_json::from_str(
                std::fs::read_to_string(&jsonl)
                    .unwrap()
                    .lines()
                    .last()
                    .unwrap(),
            )
            .unwrap();
            for persisted in [&rows[0], &json] {
                assert_eq!(persisted.termination, record.termination);
                assert_eq!(persisted.thinking_budget_forced, forced);
                assert_eq!(persisted.wire_profile, profile);
                assert_eq!(persisted.bank_spans, record.bank_spans);
                assert_eq!(persisted.capture_provenance, record.capture_provenance);
            }

            // Each cloned pre-turn KV joins the cross-profile batch after ordinary generation.
            let initial = &receipt.initial_root_episode_state;
            for slot in slots {
                let mut spec = initial.open_turn_spec(0).unwrap();
                spec.kv_slot = Some(KvSlotId::new(&slot));
                batch_specs.push(spec);
                expected_batch.push((slot, output.spans.clone(), forced));
            }
            if forced {
                let slot = format!("{id}_abort");
                worker.select_kv_slot(&slot);
                worker.reset_session().unwrap();
                let mut spec = initial.open_turn_spec(0).unwrap();
                spec.kv_slot = Some(KvSlotId::new(&slot));
                spec.thinking_budget_policy = ThinkingBudgetPolicy::AbortOnBudget;
                let error = worker
                    .generate_span(spec, &CaptureRequest::none())
                    .unwrap_err();
                assert!(
                    matches!(
                        error,
                        portia_runtime::RuntimeError::ThinkingBudgetAborted {
                            phase: portia_core::exo::ExoThinkingPhase::ThinkingBody,
                            budget: 1,
                            ..
                        }
                    ),
                    "{error:?}"
                );
            }
            eprintln!("{id} boot and clone {boot_elapsed:?}, generation and action {generation_elapsed:?}");
            receipt.initial_root_episode_state.wire_profile = match profile {
                ExoWireProfile::LegacyJson => ExoWireProfile::NativeSympathetic,
                ExoWireProfile::NativeSympathetic => ExoWireProfile::LegacyJson,
                ExoWireProfile::TmlNativeBash | ExoWireProfile::TmlNativeTools => {
                    ExoWireProfile::LegacyJson
                }
            };
            assert!(receipt.replay_root_on_cpu(policy.clone()).is_err());
            receipt.initial_root_episode_state.wire_profile = profile;
            receipt.initial_root_episode_state.sampling.temperature = 0.25;
            assert!(receipt.replay_root_on_cpu(policy.clone()).is_err());
            receipt.initial_root_episode_state.sampling.temperature = 1.0;
            receipt.initial_root_episode_state.effort = TmlReasoningEffort::HIGH;
            assert!(receipt.replay_root_on_cpu(policy).is_err());
        }
    }
    let start = Instant::now();
    let batch = worker
        .generate_span_batch(batch_specs, &CaptureRequest::none())
        .unwrap();
    eprintln!("{transport} mixed 12-lane batch {:?}", start.elapsed());
    assert_eq!(batch.len(), expected_batch.len());
    for (out, (slot, spans, forced)) in batch.into_iter().zip(expected_batch) {
        assert_eq!(out.spans, spans, "live/batch mismatch on {slot}");
        assert_eq!(out.thinking_budget_forced, forced);
        worker.drop_kv_slot(&slot).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_checkpoint_closure_stdio_http_batch_trace_and_replay() {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap();
    let python = std::env::var_os("PORTIA_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if ws.join(".venv/bin/python").is_file() {
                ws.join(".venv/bin/python")
            } else {
                "python3".into()
            }
        });
    let tmp = tempfile::tempdir().unwrap();
    let checkpoint = tmp.path().join("inkling-closure");
    let status = Command::new(&python)
        .arg(ws.join("scripts/tests/inkling/wave1/checkpoint.py"))
        .arg(&checkpoint)
        .args(["--prompt-token", portia_core::exo::DEFAULT_EXO_KERNEL_CARD])
        .arg("--prompt-token")
        .arg(portia_exo::render_byte0_legend_for_profile(
            ExoWireProfile::LegacyJson,
        ))
        .arg("--prompt-token")
        .arg(portia_exo::render_byte0_legend_for_profile(
            ExoWireProfile::NativeSympathetic,
        ))
        .env("OMP_NUM_THREADS", "1")
        .status()
        .unwrap();
    assert!(status.success());
    let expected =
        serde_json::from_slice(&std::fs::read(checkpoint.join("closure_tokens.json")).unwrap())
            .unwrap();
    let model = checkpoint.to_str().unwrap();
    std::env::set_var("PORTIA_ALLOW_UNPATCHED_EXO_ISA", "1");
    std::env::set_var("PORTIA_DEVICE", "cpu");
    let runtime = tokio::runtime::Handle::current();
    std::thread::scope(|scope| {
        let stdio_lane = scope.spawn(|| {
            let mut stdio = spawn_configured_worker(
                model,
                &portia_core::CartridgeRequestSpec::UnpatchedBase,
                None,
                "stock",
                false,
                &portia_arch::model_identity::WorkerLaunchOptions {
                    model_family: Some("Inkling-2-Mini".into()),
                    ..Default::default()
                },
            )
            .unwrap();
            runtime.block_on(check_transport(&mut stdio, model, &expected, &tmp, "stdio"));
        });
        let http_lane = scope.spawn(|| {
            let (mut http, _daemon) =
                http_runner::worker(ws, &python, &checkpoint, &tmp.path().join("blobs"));
            runtime.block_on(check_transport(&mut http, model, &expected, &tmp, "http"));
        });
        stdio_lane.join().unwrap();
        http_lane.join().unwrap();
    });
}
