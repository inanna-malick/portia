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

`TurnDecodePolicy` gives thinking and payload independent budgets. The default is 8,192 thinking tokens and 2,048 payload tokens. `WIND_TUNNEL_RAPID` uses 1,024 and 512. The mode label counts against the payload budget. Both presets use greedy thinking in the raw and token-stepped paths. Select the rapid preset for live SQL with `portia-lab nursery --app sql --decode-preset wind-tunnel-rapid`. Streaming and CPU drivers use the wire style resolved for the checkpoint.

Cold SQL task entry emits a typed `SqlSessionSocket` with dialect, access and caller as an `EnvironmentSocket` on Base, then the complete user envelope on `Prefill:User`. A warm task retains its parent KV and discloses an access change in the next user envelope. Tool observations request `Prefill:ToolObs`. `EpisodeWireSpan` records the requested and resolved bank, producer, pen, typed cursor, display text and actual consumed BPE IDs. Preserve the original batches when replaying KV on the same substrate. A staged intervention resolves the recorded request against the candidate bank inventory.

`episode/driver/mod.rs` defines `EpisodeReplayTape` and the typed `RecordedEffectReply` variants. `replay_episode_from_tape` resumes each indexed continuation with its matching effect and checks complete consumption. `drive_episode_replay` checks annotated spans against protocol requests, including the Post thinking body before the mode fork. `wire/replay.rs` restores worker KV from the ordered acknowledged token/bank history. Keep these checks in the shared drivers.

## Worker transport

`src/stdio_client/protocol.rs` defines the request/reply wire. Its adjacent `protocol/transport.rs` defines `WorkerTransport` and typed operation outcomes. `src/stdio_client/transport/` implements stdio operations, `pipes/` shares worker handles and batches, and `launch/` resolves and starts configured workers. The resident HTTP implementation lives under `src/stdio_client/http_client/`, including `transport/`, handshake, cancellation and blob transfer. Extend a worker operation through the common trait and its applicable stdio and HTTP implementations.

`mount_state.rs` validates the bank inventory and the measured source. Released mounts bind checkpoint identity, compute dtype, bank routing and the physical shutter where required. `session_ops.rs` checks worker metadata and reloads. `StdioQwenWorkerClient::set_capture_layer` sets the default pre-MLP capture. Use `prefill_untraced` for spans that suppress it. `wire/spans.rs` hashes the effective bank and consumed tokens for physical KV identity. `CalibrationError::RejectedThinking` preserves the exact acknowledged prefix and emitted BPEs at the failed step.

## Verification

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-runtime'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo clippy -p portia-runtime --all-targets -- -D warnings'
```

Use `tests/episode_calibration_replay_tests.rs` for task boundaries and banks, `tests/postthink_relay_and_calibration_tests.rs` for thinking/stop semantics, and `tests/proptest_exo_coalgebra_and_replay/` for CPU interpreter parity. Inkling's effects and wire contracts are specified in [the Exo architecture decisions](../../../docs/EXO_ARCHITECTURE_DECISIONS.md).
