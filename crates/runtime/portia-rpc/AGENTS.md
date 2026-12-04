# `portia-rpc` — Agent Map (`crates/runtime/portia-rpc/AGENTS.md`)

`portia-rpc` provides Portia's newline-delimited `JSON-RPC 2.0` session daemon (`--stdio` and `tokio` Unix domain sockets) and client. It multiplexes stateful SQL coroutine sessions (`ManagedSqlSession`) over a shared `kv_slot`-aware worker pool (`SharedWorkerPool`).

SQL write receipts use `portia_sql::WriteCommitReceipt`. The pooled daemon opens turns in `src/session/coroutine.rs`. Interactive CLI and TUI turns enter through `src/session_driver.rs::drive_sql_session`. Both pass the worker's measured protocol family and warm-KV state into `EpisodeConfig` and use the runtime's default `TurnDecodePolicy`. The shared Qwen relay streams active thinking separately from the retained one-line plan. The settled mode, plan, and action enter warm KV history without the thinking. RPC traces retain requested banks alongside the banks actually mounted. JSONL turn records carry both the active relay spans and the token-acknowledged settled replay spans. Session inspection counts resident KV tokens separately from active trace tokens. Access is set at open. The shared turn entry resets retained KV before a different socket can use it.

---

## Module Map

- Scale and worker-pool identity use `portia-arch`; cartridge headers come from `portia-core`. SQL query results use `portia-sql` without its optional compiler bridge.

- `src/session_driver.rs` — Shared CLI and TUI SQL driver over `EpisodeMachine`, including live stream callbacks, typed operator errors, JSONL span traces and warm-KV cleanup.
- `src/protocol.rs`, `src/types.rs` — `JSON-RPC 2.0` framing (single + non-empty batch arrays, notification vs. `"id": null` handling, optional `JsonRpcErrorObj::data` / `RpcDomainErrorWithData` structured receipts, `8 MiB` `MAX_RPC_FRAME_BYTES` cap; sync and async reader/writer pairs) and `#[serde(deny_unknown_fields)]` request/response structs (`ping`, `session.open`, `session.prompt`, `session.resume`, `session.inspect`, `session.query`, `session.list`, `session.reset`, `session.close`, `daemon.shutdown`), parsing `OpenSessionArgs` (`capture_layer: Option<LayerIndex>`, `SessionWritePolicy::try_from_dto_flags`, `CanonicalClientPath`, `CartridgeRequestSpec::require_wire_canonical`, `ModelSourceSpec::parse_wire_strict`) and `ResumeSessionArgs` (`SessionResumeAction::try_from_rpc_fields`) fail-closed (`-32602`) at the wire boundary.
- `src/server/` — `SessionFleetServer`, non-blocking witness-carrying control-plane dispatch (`dispatch.rs`: `RpcMethodCall::SessionOpen { args, write_policy }` rejecting relative `db` / `cartridge` / `model` paths with `-32602`, and `RpcMethodCall::SessionResume { session_id, action, max_turns }` parsed once at `-32602`, while `ping`, `session.list`, and `session.inspect` never block behind an in-flight `session.prompt`), and reservation-safe `SharedWorkerPool` / `WorkerPoolKey` (`worker_pool.rs`, keying worker pools on `ModelSourceSpec::worker_model_id()` + the single inspected `ResolvedWorkerCartridge` (path, digest and display label) + local `CheckpointCompatibilityKey`, guarding cold-spawn slots with `in_flight_acquisitions` RAII reservations against concurrent `map.retain` eviction, and spawning via `spawn_configured_worker_with_resolved`).
- `src/session/` — `ManagedSqlSession::open_pooled_with_policy` opens a session. `query_ground_truth` returns `ReadCompleteness` and any `limit_hit`. `coroutine.rs` suspends an `EpisodeMachine` on a write confirmation and resumes it with `resume_with_action`. `breakpoint.rs` maps decisions to `SessionInterruptReply`. `WarmKvSessionState` selects `ResetKvPreserveDbSession` after cancellation, errors, or turn exhaustion. `outcomes.rs` reports durable writes from typed `WriteCommitReceipt` values and preserves `SessionDbWriteLedger` through worker reset failures. `workspace.rs` canonicalizes paths, scrubs credentials, and delegates sandbox cloning to `LiveSqlSessionDriver::open_connection`.
- `src/transport/` — Unix domain socket server (`unix_socket.rs`: `serve_unix_socket` / `serve_unix_socket_async`), RPC client & auto-daemon spawner (`client.rs`: `rpc_call_unix_socket`, `ensure_daemon_listening_or_spawn` spawning background `rpc` daemons with `.current_dir("/")` after anchoring client `default_model` & `default_cartridge`, `DaemonSpawnConfig`), and `flock.rs` (`AdvisoryFlockGuard` + `103`-byte `sun_path` payload check).
- `src/inspect/` (`6` files) — `Qwen3` (`Qwen3Dense` `0.6B..32B`), `Qwen3.5` (`Qwen35Hybrid` `0.8B..27B`), & `Inkling2Loop` architecture scale resolution (`scale_profile.rs`: `ArchitectureProfileKind`, `ModelScaleSpec` resolving `ModelSourceSpec::family()` on local checkpoint directories and keeping `Qwen3-4B` `36L/M=9728` distinct from `Qwen3.5-4B` `32L/M=9216`, reserving `2 * EpistemicRuleTag::ALL.len()` = `40` `OrientTrunk` slots), unified `SiteMap<Vec<SlotSpanProbe>>` + `WireBankKey` topology probing across `"22"` layer and `"17@2"` `LoopSiteCoord` manifests (`cartridge_probe.rs`), shared `CartridgeBank` epoch coalescer (`epochs.rs`: `CoalescedCartridgeEpoch<S>`, `EpochCoalesceableSpan`), context-window span ledger (`span_ledger.rs`), and session forensics (`forensics.rs`).
- `src/terminal_format.rs` — Shared REPL slash-command parser (`parse_repl_command`), total 4-state `observation_read_completeness` (`AbortedBeforeFirstRow` / `TruncatedAfterRows` banners), and ANSI/control-character terminal sanitizer reused by `portia-cli` and `portia-tui`.
- `tests/` — `tests/proptest_rpc_stateful_coroutine_seam.rs` and `tests/proptest_rpc_wire_and_socket_seam.rs` (run full `cargo test -p portia-rpc`, not just `--lib`, so both integration suites execute).

---

## Trunk-Grafting Guidance & Invariants

- **Adding an RPC Method Requires 4 Coordinated Edits:** Enum variant (`src/server/dispatch.rs`) -> `parse_wire` arm (`dispatch.rs`) -> `execute_method` arm (`src/server/mod.rs`) -> `#[serde(deny_unknown_fields)]` arg struct (`src/types.rs`).
- **Worker defaults:** `DaemonSpawnConfig` (`src/transport/client.rs`) projects the client's worker selection onto spawn argv, `RpcServerCliArgs` (direct server launch), or `OpenSessionArgs` (`to_open_session_args`). Preserve missing overrides on session requests so `src/session/mod.rs` can inherit daemon defaults. Keep `OpenSessionArgs` flat with `deny_unknown_fields`; use typed conversions rather than serde flattening.
- `session open` must validate resolved model and cartridge paths **before** contacting or spawning the daemon. Reject non-UTF-8 paths and paths the wire decoder would trim. Forward the resolved model without another filesystem lookup, and pass valued daemon options as single `--flag=value` arguments so leading hyphens remain data.
- **Non-Blocking `session.list` Cache (`src/server/mod.rs:149`, `src/server/dispatch.rs:151-182`):** `SessionSlotEntry.cached_summary` must be refreshed after every session mutation so `session.list` can serve live status via `try_lock` fallback while another client holds `session.prompt`.
- **Close Ordering (`src/server/mod.rs:268-292`):** `close_session_slot` must call `shutdown()` *before* checking `!working_path.exists()` to report `isolated_sandbox_removed` accurately.
- `src/server/tests/write_recovery.rs` exercises post-approval failure, cancellation, and reset against a live mock worker. Trigger synthetic failures on the plain-text SQL write receipt (`UPDATE 1 (APPLIED)`), not legacy JSON.
- **Sync/Async Framing Parity (`src/protocol.rs`):** Any frame-limit or UTF-8 recovery edit must update both the sync (`stdio`) and async (`UnixStream`) read/write functions in `protocol.rs`.

- `session.resume` translates human decisions into `SessionInterruptReply` at the RPC boundary. Result traces expose the typed row objects and summary.

## Verification

```bash
nix-shell --run "CUDA_VISIBLE_DEVICES= cargo test -p portia-rpc"
```
