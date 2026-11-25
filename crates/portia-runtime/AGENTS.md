# `portia-runtime` — Agent Map (`crates/portia-runtime/AGENTS.md`)

`portia-runtime` drives multi-turn episodes across `P: WireProtocol` (`QwenChatMlProtocol` and `InklingExoIsaProtocol`), separating pure indexed-continuation episode coalgebras (`EpisodeStep<P, Obs, EnvState>`, `ADR-05`) from synchronous stdio, asynchronous `tokio`, and `< 2 ms` CPU `EpisodeReplayTape` drivers (`ADR-11`). See [`../../docs/EXO_ARCHITECTURE_DECISIONS.md`](../../docs/EXO_ARCHITECTURE_DECISIONS.md).

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/error.rs` — Exhaustive `thiserror` v2 error hierarchy (`RuntimeError`, `WorkerFatalError`, `WorkerLaunchError`, `WireFormatError`, `ReplayError`, `CalibrationError`, `BoxedEnvError`) with `.source()`-walking `downcast_ref`.
- `src/env.rs` — Prompt-blind (`∀prompt`) `EpistemicDomainEnv<P = QwenChatMlProtocol>` and `EpisodeObservation<P = QwenChatMlProtocol>` traits, `TurnStepDisposition`, `AskWidgetKind`, `AskChitchatPolicy`, and `CachedTurnGrammar`.
- `src/episode/` (`7` files):
  - `coalgebra.rs` — Pure zero-I/O `EpisodeStep<P, Obs, EnvState>` (`Prefill | SampleToken | ConsumeToken | GenerateSpan | SpliceKvSlot | ReplayFromSnapshot | ExecAction | SuspendedAsk | Complete`), `EpisodeEnvCoalgebra<P>`, `EpisodeLedger<P, Obs>`, and stack-allocated `Episode*Cont` tokens (`EpisodeExecCont` carrying `PostExecYieldPolicy` with exhaustive-destructuring `PartialEq`) implementing `IndexedContinuation<Reply>` (`ADR-05`, `ADR-08`).
  - `driver.rs` — Generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`, `replay_episode_from_tape`) and serializable `RecordedEffectReply` / `EpisodeReplayTape` (`ADR-11`).
  - `mod.rs`, `steps.rs`, `types.rs`, `relay_driver.rs`, `cycle.rs` — Resumable `EpisodeMachine<Obs, P = QwenChatMlProtocol>`, `SessionEvent<Obs, P>`, `TurnCycleDetector` (over `Mode` and `13`-opcode `ExoChannel`), `SessionSummaryReceipt`, and Qwen token-stepped turn driver.
- `src/stdio_client/` (`6` files: `protocol.rs`, `pipes.rs`, `mod.rs`, `session_ops.rs`, `mount_state.rs`, `launch.rs` + `http_client/{mod.rs, cas_blobs.rs, configured.rs}`) — `WorkerTransport` trait (`drop_kv_slots_prefix`, `set_episode_deadline`, `set_cancellation_token`, `cancel_slot_or_prefix`), unified `portia_core::CartridgeRequestSpec` normalization (`parse_cli_cartridge_request_spec`, `resolve_cartridge_request_spec_with_env`, `resolve_effective_cartridge_request_spec`, `is_unpatched_base_or_stock_sentinel` honoring `PORTIA_CARTRIDGE_JSON` `"none"` / `"stock"` / `<path>` identically across default stdio, `CustomShellStdio`, and `ResidentHttp`), `StdioQwenWorkerClient` (`.process_group(0)` + `killpg(SIGKILL)` grandchild reaper, normalized `&norm_opts` in `spawn_default_with_options`, `900s` `DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS` for `ReplayFromSnapshot`/`SpliceKvSlot`/`CloneKvSlot` & `1800s` `DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS`), `SharedStdioWorkerHandle`, `HttpBlobClient` + `HttpInklingWorkerClient` (`http://.../rpc` & `/v1/rpc` HTTP worker daemon client, immutable content-addressed `/blobs/{sha256}` streaming `HEAD`/`PUT`/`GET` with zero client `DELETE` races, multi-turn & sibling `[K, n_sites, D]` `states.safetensors` slab append with `0..N` `visit41_anchor_id` alignment, background `POST /lease/heartbeat` keepalive task, `backon` transient-only retries with stable `Idempotency-Key` & `X-Portia-Request-Id`, `CancellationToken` & `episode_deadline` clamped `tokio::select!` with best-effort `POST /cancel/{slot}`, `ReloadCartridgeBundle` hot-swap handshake + unconditional `ReloadCartridgeBundle(None)` unmount on `CartridgeRequestSpec::UnpatchedBase` / Inkling `"stock"` runs to clear resident cartridges and per-slot overlays, & `fork_kv_slot` slot multiplexer), `ConfiguredWorkerClient` (`connect_worker_from_specs`, `spawn_configured_worker_any`, `connect_configured_http_worker`, fail-closed `is_inkling_worker_model`, exhaustive `InspectedCartridge::{UnpatchedBase, Layer, Site}` single-read manifest loading, unified `trace_jsonl` + `advance_trace_task_id`), and `WorkerRequest` / `WorkerResponse` including `capture_sites: Vec<LoopSiteCoord>` / `captured_sites: SiteMap<CapturedLayerState>` (`ADR-03`), Option C 1-RTT `GenerateSpan`, `[B, 1, D]` `GenerateSpanBatch`, & two-stage `GenerateDeflatedSiblings` (`ExoDeflatedSiblingsRequest` -> `ExoDeflatedSiblingsReply` with `/blobs/{sha256}` over HTTP and inline-vector hydration over remote SSH stdio, `ADR-06`), `ReplayFromSnapshot`, `SpliceKvSlot` (`Collar4SpliceWireSpec` -> `ExoSpliceReceipt`, `ADR-08`), cross-role `CloneKvSlot` (`clone_kv_slot_with_role` -> `ClonedKvSlotOutcome`) / `DropKvSlot` / `DropKvSlotsPrefix` (`DroppedKvSlots`) / `PageInactiveSlots` (`ADR-02`), `ReloadCartridgeBundle`, and `CaptureVisit48Sidecar` (`ADR-10`).
- `src/wire/` (`mod.rs`, `sanitize.rs`, `spans.rs`, `replay.rs`) — Exact ChatML framing, 4-span KV replay, and `ObservationWireChunk`.
- `src/calibration/` (`mod.rs`, `prefix_cache.rs`, `types.rs`, `plan.rs`, `forced.rs`, `tests.rs`) — 6-slot LRU `CalibrationPrefixSlotCache` and teacher-forced / on-policy activation harvester.
- `tests/` — Integration & property test suites (`protocol_and_lifecycle_tests.rs`, `proptest_relay_wire_replay_seam.rs`, `episode_calibration_replay_tests.rs`, `proptest_exo_coalgebra_and_replay.rs`, `rust_python_wire_roundtrip_proptest.rs`, `live_python_inkling_worker_seam.rs`).

---

## Trunk-Grafting Guidance & Invariants

- **Pure `coalgebra.rs` vs. Effectful `driver.rs` (`ADR-05`, `ADR-11`):** Never add subprocess, filesystem, or `tokio` I/O inside `episode/coalgebra.rs`. Every external GPU, sandbox, or operator effect enters strictly through `IndexedContinuation::resume` so `EpisodeReplayTape` replays any episode in `< 2 ms` on CPU.
- **`prefill` vs. `prefill_untraced`:** Passing `CaptureRequest::none()` to `worker.prefill(...)` falls back to `default_capture`; history/replay/close-suffix prefills that must suppress capture must call `worker.prefill_untraced(...)`.
- **Once-Per-Phase Grammar Mounting (`episode/relay_driver.rs`):** Mount grammar specs once at the start of each relay phase so `llguidance` matcher state is never reset mid-span.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-runtime && CARGO_BUILD_JOBS=2 cargo clippy -p portia-runtime --all-targets -- -D warnings"
```
