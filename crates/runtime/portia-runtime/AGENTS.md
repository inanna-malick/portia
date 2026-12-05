# portia-runtime

This crate drives Qwen and Inkling episodes over typed worker transports and interprets recorded effects on CPU. It uses solver-free hardware and provenance types from `portia-arch`. Keep compiler and world dependencies outside this crate.

## Session and turn execution

| Task | Open first |
| --- | --- |
| Define an environment observation, legal action or suspension | `src/env.rs` |
| Change typed turn effects or continuations | `src/episode/coalgebra.rs` and `src/episode/coalgebra/` |
| Execute a live turn, maintain warm KV, or decide whether a session can resume | `src/episode/relay_driver.rs`, `steps.rs`, `cycle.rs` and `types.rs` in the same directory |
| Change live or CPU interpretation of a protocol effect | `src/episode/driver/{live,worker_effects,replay}.rs` |
| Change thinking or payload budgets | `src/episode/decode.rs` |
| Change public SQL socket, prompt or observation framing and worker-token replay | `src/wire/{mod,spans,replay,sanitize}.rs` |
| Capture activation rows at a teacher or on-policy cursor | `src/calibration/` |

`TurnDecodePolicy` gives thinking and payload independent budgets. The default is 8,192 thinking tokens and 2,048 payload tokens. `WIND_TUNNEL_RAPID` uses 1,024 and 512. The mode label and plan count against the payload budget. The Qwen worker reports the loaded tokenizer’s ChatML control IDs at task entry, so custom checkpoints use their own thinking delimiter during generation and replay. Qwen’s wire uses the six canonical labels `Probe`, `Read`, `Ask`, `Write`, `Result` and `Hold`, with space-prefixed checkpoint tokens. A token that straddles the closing bracket and following newline is consumed on the plan bank. Typed capture and RPC records serialize `Mode::Abstain` as `Abstain`. Both presets use greedy thinking. Select the rapid preset for live SQL with `portia-lab nursery --app sql --decode-preset wind-tunnel-rapid`. Post and Base Qwen checkpoints share the thinking, mode, plan and payload phases.

`ThinkingBudgetPolicy::ForceCloseAtBudget` is the live and Rapid default. At the Qwen thinking limit, the harness consumes the checkpoint's close delimiter once, records `thinking_budget_forced` and enters the mode decision. Natural closes preserve their own stop evidence. Recorded policies lacking this field deserialize as `AbortOnBudget`. Payload exhaustion aborts the action. Nursery accepts an explicit `--thinking-budget-policy` override. [Decode policy](src/episode/decode.rs) · [Relay driver](src/episode/relay_driver.rs)

On Qwen reference turns, `CalibrationThinkingTrace::close` identifies a teacher delimiter, a model delimiter, or a harness-forced close. A forced receipt binds the budget, token ID and position. The model emission ends before the separately consumed harness token. The close witness is optional in serialized traces. [Calibration traces](src/calibration/types.rs) · [Capture driver](src/calibration/mod.rs)

Before a live Qwen turn the driver clones the active KV and recurrent state into a UUID-qualified private pre-turn slot. Cancellation after generation or during settled replay restores that snapshot before the environment can receive the action. The active transcript keeps the thought and the plan. Before an Ask suspension, tool observation or terminal yield, the driver restores the pre-turn slot, prefills the settled mode opener on Base, and replays the recorded mode label, plan, payload and close using their physical IDs and resolved banks. `EpisodeMachine::settled_spans()` includes prompt and observation prefills and supplies the resident history for warm branches. [Episode transitions](src/episode/steps.rs) · [Recorded tail fold](src/wire/replay.rs)

For a stochastic replicate, `ThinkingSampling::with_seed` passes an explicit seed to raw generation and token-stepped fallback. Each seeded Qwen token step derives its draw from the replicate seed and the committed token IDs and effective banks. Cloning a cursor or replaying it on another slot reproduces that step. Unseeded stochastic steps use the regular Torch sampler. [Sampling policy](src/episode/decode.rs) · [Qwen sampler](../../../scripts/qwen_worker/engine/generation.py)

Cold SQL task entry emits a typed `SqlSessionSocket` with dialect, access and caller as an `EnvironmentSocket` on Base, then the complete user envelope on `Prefill:User`. The socket is fixed for the lifetime of KV. Warm tasks contain only the user envelope, and a different socket requires a reset. Tool observations request `Prefill:ToolObs`. `EpisodeWireSpan` records the requested and resolved bank, producer, pen, typed cursor, display text and actual consumed BPE IDs. Preserve the original batches when replaying KV on the same substrate. A staged intervention resolves the recorded request against the candidate bank inventory.

`episode/driver/mod.rs` defines `EpisodeReplayTape` and the typed `RecordedEffectReply` variants. `replay_episode_from_tape` resumes each indexed continuation with its matching effect and checks complete consumption. `drive_episode_replay` checks annotated spans against protocol requests, including the Qwen thinking body before the mode decision. `wire/replay.rs` restores worker KV from the ordered acknowledged token/bank history. Keep these checks in the shared drivers.

A bound Exo span reply records the requested wire profile, effort, sampling, policy and branch limits. CPU tape replay checks the binding before resuming the span. The synchronous driver supplies ready host callbacks to the same live effect loop as the asynchronous driver. That loop retains the forced-close marker on the handoff span. A thinking-budget abort identifies the sampled phase and cap, including for individual batch members. [Tape and replay](src/episode/driver/) · [Transport outcomes](src/stdio_client/protocol/transport.rs)

## Worker transport

`src/stdio_client/protocol.rs` defines the request/reply wire, `protocol/transport.rs` defines `WorkerTransport` and typed operation outcomes, and `protocol/raw_rpc.rs` owns `RawWorkerRpc` dispatch and shared response decoding across transports. `connection.rs` drives local and SSH-bridged stdio processes, `pipes/` shares worker handles and frontier batches, and `launch/` resolves and starts configured workers. The resident HTTP implementation lives under `src/stdio_client/http_client/`, including `transport/`, handshake, cancellation and `/blobs/{sha256}` staging. Extend a worker operation through `WorkerTransport` and `RawWorkerRpc`, adding staging hooks only where HTTP blob transfer or slot namespacing requires them.

`SharedStdioWorkerHandle::qwen_job` gives each nursery job private names for its main KV slot, calibration prefix cache, deflated sibling slots and forks, with a separate trace sink and task counter. A `PhysicalQwenWorker` shares a locked stdio connection or a resident HTTP endpoint. HTTP jobs and parent snapshots use a connection-specific namespace. On HTTP connections (including SSH-tunneled loopback endpoints), `generate_qwen_deflated_siblings` always stages `whitener_ref`, basis and sidecar `.safetensors` artifacts through `/blobs/{sha256}` and tracks persisted lane KV slots without cancelling read-only `prefix_kv_slot` anchors. Concurrent slots issue independent HTTP calls, and the final lane releases its named KV slots. The worker serializes model calls so each forward uses its requested MLP weights and its slot's KV, RoPE, grammar and capture state. `RuntimeError::SlotPoisoned` identifies a failed slot that can be reset or replayed while peers continue. If a bank rollback fails, the worker reports `WorkerFatalError::WorkerPoisoned` and retires every handle on that process. [Shared handle](src/stdio_client/pipes/mod.rs) · [Slot state](../../../scripts/qwen_worker/kv_slot.py)

`FrontierStdioWorker` is enabled only for peers advertising `frontier_slot_batch` in measured metadata. The shared handle routes prefill, raw thinking and the ordinary sample/consume operations through the dispatcher. Raw thinking runs as one resident multi-step decode per cohort. Requests can read the active slot or an immutable job-private snapshot and commit into the active slot. `RawKvPersistence::CommitSlot` is the default and retains thinking for the current turn’s route and payload. `DiscardEphemeral` returns the raw span without advancing the target slot for callers that have no in-turn continuation. The Rust relay and each slot’s llguidance matcher continue to own their respective transitions. The configured width is the requested batch cap or the worker recommendation, independent of the initial live job count. Live jobs scope active permits to model-forward spans (parking idle pool slots, scalar slot controls, and host tool/grammar work) and flush once all active permits arrive, at the effective width cap or within the transport gather window (500 µs on stdio, 1.5 ms on loopback HTTP, 15 ms on remote HTTP). Reference and rollout harvesters use deterministic cohorts whose handles each run on their own thread and drop upon completion. A cohort flushes one outstanding request per participant in stable job order. Clone, reset and drop remain scalar controls. Each slot's acknowledgement is validated before it can send its next forward. A stale mount epoch rejects the envelope before execution and each waiting lane receives `RuntimeError::StaleMountEpoch`. A malformed acknowledgement retires the physical connection because a retry could repeat committed work. Width receipts report actual physical prefill, raw and constrained forwards, independently of the configured cap. [Frontier dispatcher](src/stdio_client/pipes/frontier.rs) · [Protocol](src/stdio_client/protocol.rs)

An interrupted HTTP frontier batch retires the connection for inference. Operation cancellation targets writable destinations. At teardown, the owner can release its named slots and snapshots using its original measured mount epoch. [HTTP worker cleanup](src/stdio_client/http_client/rpc.rs)

`StdioQwenWorkerClient::measured_installed_substrate` requests the installed checkpoint descriptor during recorded remote calibration. It verifies the original worker identity, tokenizer and mount against that descriptor. The ordinary metadata handshake omits the complete shard read. [Metadata validation](src/stdio_client/session_ops.rs) · [Typed request](src/stdio_client/protocol.rs)

`mount_state.rs` validates the bank inventory and the measured source. For an unsealed Qwen worker, every absent bank resolves to Base when recording effective spans, matching the worker’s KV prefix witness. Inkling’s unsealed sidecar preserves its declared core labels. Released mounts bind checkpoint identity, compute dtype, bank routing and the physical shutter where required. `session_ops.rs` checks worker metadata and reloads. `StdioQwenWorkerClient::set_capture_layer` sets the default pre-MLP capture. Use `prefill_untraced` for spans that suppress it. `wire/spans.rs` hashes the effective bank and consumed tokens for physical KV identity. `CalibrationError::RejectedThinking` preserves the exact acknowledged prefix and emitted BPEs at the failed step.

## Verification

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test -p portia-runtime'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo clippy -p portia-runtime --all-targets -- -D warnings'
```

The focused transport check injects both a local slot fault and a failed process-wide rollback.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test -p portia-runtime --test protocol_and_lifecycle_tests stdio_first_worker_poison_reply_invalidates_direct_and_shared_slots'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test -p portia-runtime --test protocol_and_lifecycle_tests frontier::'
```

Use `tests/episode_calibration_replay_tests.rs` for task boundaries and banks, `tests/postthink_relay_and_calibration_tests.rs` for thinking/stop semantics, and `tests/proptest_exo_coalgebra_and_replay/` for CPU interpreter parity. Inkling's effects and wire contracts are specified in [the Exo architecture decisions](../../../docs/EXO_ARCHITECTURE_DECISIONS.md).
