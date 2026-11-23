# Exo Architecture Decision Record (`ADR-01` .. `ADR-10`)

This document records the foundational architectural decisions and design trade-offs governing `Exo` (`crates/portia-exo`, `crates/portia-core`, `crates/portia-runtime`, `crates/portia-lab`, and `scripts/inkling_worker/`) in the Portia workspace.

All station implementations and reviews must preserve these invariants. If an implementation uncovers a physical or type-level friction against any decision below, pause and escalate to update the shared `@scaffold` couplers and this record rather than introducing local adapter workarounds.

---

## Core Design Principle: Pure Algebraic & Coalgebraic Logic Separate From Drivers

Every subsystem separates **pure mathematical/domain equations** (`0` I/O, `0` `tokio`, `0` subprocesses, `0` FFI) from **execution drivers and resource guards**:

1. **Indexed Continuation Coalgebras (`portia-core/src/machine.rs`, `portia-runtime/src/episode/coalgebra.rs`):** State transitions emit typed demand frames paired with zero-box, stack-allocated continuation tokens (`|Type| == |ValidStates|`). One pure coalgebra executes unchanged under synchronous stdio, asynchronous `tokio`, deterministic `proptest`, and replay verification drivers.
2. **`recursion::MappableFrame` Algebras (`portia-exo/src/schema/`, `portia-exo/src/dom/`):** Recursive structures (`JsonSchemaFrame<A>` for tool schemas, `RoseTree<ContextNode>` for context history) implement `MappableFrame` and lower via pure `collapse_frames` / `expand_and_collapse` passes.
3. **Exhaustive `thiserror` v2 Boundaries (`0` `anyhow` in Library Crates):** `portia-core`, `portia-runtime`, and `portia-exo` expose typed `thiserror` v2 hierarchies, cleanly separating recoverable model-visible diagnostics (`ModelVisibleToolError` rendered into `<|message_tool|>`) from fail-closed harness/transport errors (`HarnessInternalError`, `RuntimeError`).

---

## Decision Ledger (`ADR-01` .. `ADR-10`)

### ADR-01: Generic `WireProtocol` Trait + 1-RTT GPU `GenerateSpan` RPC (`0` Synthetic `<|unused_*|>` Opcodes)
- **Decision:** Parameterize `RelayMachine<P>` and `EpisodeMachine<Obs, P>` over `P: WireProtocol` (`QwenChatMlProtocol` vs. `InklingTmlV0Protocol`), constrain `Inkling-2-Mini`'s native `tml_v0` control tokens (`200000..200057`, keeping `200054` reserved as `image_token`) directly, and add a span-level `WorkerRequest::GenerateSpan` RPC while retaining `SampleToken` / `ConsumeToken` for straddled-BPE Qwen `[MODE:` cursors.
- **Rejected:** Per-token `SampleToken` + `ConsumeToken` RPCs over SSH for `Inkling`; synthetic `<|unused_200039..200056|>` single-token opcodes.
- **Why:** Generating `2,000` thinking tokens via per-token SSH RPC adds `~120s` of network round-trip latency per turn, and synthetic `<|unused_*|>` tokens conflict with `Inkling-2-Mini`'s post-trained `tml_v0` prior on Turn 0. Because `tml_v0` delimiters (`<|content_thinking|>`, `<|content_invoke_tool_json|>`, `<|content_text|>`, `<|end_message|>`) are single control tokens that never straddle BPE boundaries, 1-RTT `GenerateSpan` keeps decoding 100% on-GPU.

### ADR-02: Wave-1 8-Tool Single-Actor Core With Wave-2 `@scaffold` Capabilities
- **Decision:** Build the 8-tool single-actor core in Wave 1 (`Read | Rg | Edit | Bash | Fold | Commit | Rewind | Respond`), while defining `ActorId` (bijecting `"impl/parser"` $\leftrightarrow$ `"exo/impl/parser.__exo"` Git-safe bookmarks $\leftrightarrow$ `"impl+parser"` workspace slugs) and `WorkspaceLease` (`OwnedPathSet`) in `@scaffold` from day one.
- **Rejected:** Shipping all 14 multi-agent/REPL opcodes before single-actor gym episodes are verified, or leaving `ActorId` / `WorkspaceLease` untyped until Wave 2.
- **Why:** Keeps the Wave-1 surface focused on single-actor `DeepSWE` reliability while ensuring Wave-2 multi-agent `Fork` and `jj` `OctoMerge` require zero refactoring of workspace or sandbox signatures.

### ADR-03: First-Class `LoopSiteCoord { layer, visit }` Coordinates Across Core, Worker, & Sidecars
- **Decision:** Introduce `VisitIndex`, `VisitStepIndex` (`0..48`), `LoopSiteCoord`, and `RecurrentLoopTopology::INKLING_2_MINI_3PASS` (`0..6` × 1 + `6..18` × 3 + `18..24` × 1 $\leftrightarrow$ `0..48` bijection) across `portia-core::coords`, `portia-runtime`, the `Inkling` stdio worker, and `48`-visit `.safetensors` activation sidecars. Serialize `visit == 0` as `"22"` and `visit >= 1` as `"17@2"` (rejecting `"17@0"` fail-closed). Gate `portia-compiler` `Inkling` solver additions until live `Canary-5` activation X-rays identify concrete failure buckets.
- **Rejected:** Flat `LayerIndex(usize)` addressing on recurrent checkpoints, or writing blind solver passes prior to visual X-ray inspection.
- **Why:** `Inkling-2-Mini` visits physical layers `L6..17` three times per token; flat layer indices smear passes `v0`, `v1`, and `v2` together. Canonical `"22"` / `"17@2"` wire keys preserve 100% byte-compatible serde with existing Qwen3.5 cartridge JSON files.

### ADR-04: Pure-Rust `portia-lab gym` Runner & Shielded Two-Tier `GymEpisodeFinalizer`
- **Decision:** Materialize `DeepSWE v1.1` (`Canary-5` and `Dev-30`) task manifests offline (`--import-from-deepswe`) and drive task containers (`WORKDIR /app`, `--network none`, `--cpus 2 --memory 8192m`) and separate verifier containers (`/tests/test.sh` + `grader.py`) natively in Rust (`portia-lab gym`), guarded by `GymEpisodeFinalizer` (`finalize_shielded` detached `tokio::spawn` + `Drop` OS-thread salvage). Never run `docker rmi` on base or verifier images.
- **Rejected:** Wrapping Python `datacurve-pier` at runtime.
- **Why:** Eliminates `stderr -> stdout` stream merging, nested Python event-loop cancellation hazards, cached image deletion, and `0`-byte `model.patch` exports when an episode hits its wall-clock timeout with uncommitted `jj` `@` edits.

### ADR-05 (`1A`): Indexed Per-Effect Continuation Coalgebras (`0` Impossible `(State, Reply)` Cross-Arms)
- **Decision:** Represent turn and episode steps as sum types where each demand arm (`Prefill`, `SampleToken`, `ConsumeToken`, `GenerateSpan`, `ReplayFromSnapshot`, `ExecAction`, `SuspendedAsk`) owns a stack-allocated continuation struct implementing `IndexedContinuation<Reply>` for *only* its matching reply type.
- **Rejected:** Imperative `while` loops coupled to `WorkerTransport`, or flat `(State, EffectEnum) -> State` functions requiring runtime `UnexpectedReply` / `PollWhileSuspendedAsk` error branches.
- **Why:** Makes mismatched reply variants and double-polled `SuspendedAsk` states unrepresentable at compile time while remaining zero-allocation and serializable at turn boundaries.

### ADR-06 (`2A`): Two-Stage `RoutedSpanBranch` Switch Powered by `JsonSchemaFrame` $\to$ Held-Karp $2^N$ Powerset `.lark`
- **Decision:** Define all Wave-1 tool schemas once via `JsonSchemaFrame<A>: recursion::MappableFrame`, lowering via three `collapse_frames` algebras into (1) `EXO_WAVE1_TOOL_DECLARE_JSON`, (2) Held-Karp $2^N$ subset-DFA `UnorderedJsonObjectLark` grammars, and (3) `proptest` key-permuted payload generators. Inside `GenerateSpan`, route the `1–2` header tokens under `OrientTrunk`, then immediately switch the GPU worker to `(ExoPayload(tool), single_tool_lark)`.
- **Rejected:** Fixed-key-order `%json` schemas, separate hand-written `.lark` / JSON Schema definitions, or a single `8`-tool union `.lark` grammar.
- **Why:** `llguidance`'s `%json` enforces fixed property order (rejecting valid emissions such as `{"path":".","pat":"foo"}`), while a single union grammar prevents mid-turn `OrientTrunk -> ExoPayload(tool)` weight-bank switching.

### ADR-07 (`3A`): Strict `VerifiedDiff` Gate on `Respond` Over Tracked `jj` Paths Only
- **Decision:** Seal `Respond` (and `<|content_text|>`) at `H = 0` in `ReadWrite` sessions until `WorktreePosture::VerifiedDiff` (non-empty tracked diff vs. `base_rev` plus a green non-mutating `Bash` or `Commit.verify_cmd`). Seed `.git/info/exclude` with scratch/cache patterns (`/.jj/`, `.exo_*`, `.coverage*`, `.pytest_cache/`, `__pycache__/`, `.mypy_cache/`, `.ruff_cache/`) so `tree_mutated` reflects tracked/source files only.
- **Rejected:** Allowing `Respond` on `0`-byte diffs or failing tests, or letting untracked test-runner cache artifacts mark a green `pytest` run as a workspace mutation.
- **Why:** Prevents empty or broken submissions at `H = 0` without false-positive mutation flags from test runners; partial unverified fixes at `max_turns` are still exported cleanly by `GymEpisodeFinalizer`.

### ADR-08 (`4A`): 100% Exact `TurnBoundarySnapshot` + Chunked Suffix Replay (`0` Approximate KV Stitching)
- **Decision:** Strip completed `<|content_thinking|>` after every turn via $O(1)$ `TurnBoundarySnapshot` rollback (`< 1 ms`, `Δlogits == 0.0`), and execute `Rewind` and interior `Fold` via `WorkerRequest::ReplayFromSnapshot` (restoring the latest unchanged-prefix `TurnBoundarySnapshot` and chunk-prefilling the compacted suffix).
- **Rejected:** Approximate in-place `4`-token collared tensor stitching inside SWA / Global `NoPE` caches in Wave 1 (parked on `SHELF` unless `> 16k`-token tails appear in profiling).
- **Why:** Chunked suffix prefill of `2k–6k` tokens on H200 takes `~10–25 ms` once every `~10` turns while guaranteeing `ΔKV == 0.0` exact across all `40` SWA visits, all `8` Global visits, and all `192` `ShortConv` states.

### ADR-09 (`5A`): Pure-Rust Static-Musl `portia-exo-guest` Binary + `InProcessGuestPort`
- **Decision:** Compile a small static-musl Rust binary (`portia-exo-guest`) mounted alongside static `{jj, rg, fd}` in `/opt/exo/bin:ro`, communicating over `4`-byte BE length-prefixed `GuestOp` / `GuestOpReply` frames (`Arc<tokio::sync::Mutex<ChildStdin>>` write serialization, `8 KiB` `stderr` ring isolation, `killpg` process-group reaping). Provide `InProcessGuestPort` calling the identical Rust handler in-process for `< 1s` host `cargo test` runs.
- **Rejected:** Embedded `guest_broker.py` string over untyped `serde_json::Value` maps.
- **Why:** Gives end-to-end Rust type safety (`0` `serde_json::Value` across `GuestExecPort`), `thiserror` v2 error fidelity across the container boundary, and zero dependency on target-container Python versions (`Rust`, `Go`, `TypeScript`, or minimal images).

### ADR-10 (`6A`): Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`) + Online-Softmax `Split-LSE` Attention
- **Decision:** Mount `SoftcappedSwiGLU(4.0, 25.0)` cartridge sidecar tables (`0..47` unrolled visits) *after* `post_mlp_convolution`, and replace sequential Python `self_attn` with static `[B_pad, 1, D]` `torch.compile` projection sub-blocks + fixed `1025`-column SWA GQA + online-softmax `Split-LSE` (`Far FA2 [dist >= 1024, bias == 0] ⊕ Near 1024 RelBias ⊕ Sink`) on the `8` Global visits (`v5, 11, 17, 23, 29, 35, 41, 47`), routing all KV indexing through `visit_to_cache_idx` (`v42..47 -> cache.layers[18..23]`, `v18..41 -> cache.layers[24..47]`).
- **Rejected:** In-MoE `128 + R` router competition prior to `post_mlp_convolution`; stock `SDPA` without `sink_proj`/`rel_bias`; eager per-visit Python attention loops.
- **Why:** All `24` `Inkling2Loop` layers are `128`-expert MoEs + `4× ShortConv`. Post-convolution sidecars have `0.0` `conv_states[3]` bleed into subsequent `"Base"` tokens (`ColdSeam4`), and `Split-LSE` reduces `48`-visit decode latency from `79.85 ms/step` to `~11–13 ms/step` with `< 1e-6` `FP32` parity and `0` steady-state Dynamo `S`-recompiles.

---

## Seed-Crystal Foundation Laws (`ADR-11` .. `ADR-15`)

### ADR-11: Algebraic `EpisodeReplayTape` on `IndexedContinuation::resume` (`< 2 ms` Pure-CPU Episode Replay)
- **Decision:** Because every external GPU, container, and operator effect enters `EpisodeStep` strictly as a serializable `Reply` value (`PrefillReply`, `SampleTokenReply`, `ConsumeTokenReply`, `GenerateSpanReply`, `ReplayFromSnapshotReply`, `ExecActionReply<Obs, EnvState>`, `SessionInterruptReply`), `portia-runtime::episode::driver` defines `RecordedEffectReply<Obs, EnvState>` and `EpisodeReplayTape<Obs, EnvState>`. Any live GPU + Docker episode trace can be replayed deterministically through the pure coalgebra in `< 2 ms` on CPU with zero GPU or container dependencies.
- **Why:** Turns 30-minute multi-turn `DeepSWE` production runs into instant, deterministic unit-test reproductions whenever an automaton or `ContextTree` edge case surfaces.

### ADR-12: Sealed `PlainBpeTokens` (`< 199_998`) vs. `FramedWireTokens` Witness Newtypes
- **Decision:** Define `PlainBpeTokens` (whose constructor enforces `all(|&t| t < INKLING_NATURAL_VOCAB_LIMIT)` = `199_998`) and `FramedWireTokens` (private `Vec<u32>`, constructible strictly via verified `tml_v0` envelope framers pairing `ExoRoleEnvelope` + `TmlRouteTag` + `PlainBpeTokens` + `TOK_END_MESSAGE`) in `portia-core::exo`, and store `FramedWireTokens` on `ContextNode` leaves in `portia-exo::dom`.
- **Why:** Statically prevents special/control-token spoofing (`200010` `<|end_message|>` or `200054` `image_token` injection from untrusted repo files) and makes unframed BPE concatenation a compile error across all stations.

### ADR-13: Unified `ExoToolSpec` Trait Binding `Schema == Declare == Lark == StrictParser`
- **Decision:** Define `pub trait ExoToolSpec: Sized` in `portia-exo::schema` binding `const TOOL: ExoTool`, `const DESCRIPTION: &'static str`, `fn args_schema() -> SchemaNode`, and `fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError>`. All 8 Wave-1 request types implement `ExoToolSpec`, so Byte-0 `tool_declare` JSON, Held-Karp $2^N$ `.lark` masks, strict duplicate-key-rejecting parsing, and key-permuted `proptest` round-trips derive from one trait surface.
- **Why:** Adding Wave-2 tools (`Fork`, `Python`, `Escalate`) becomes a single trait implementation that cannot compile if its declaration, `.lark` grammar, or parser drifts out of sync.

### ADR-14: Compiler-Enforced Lint Rails on `portia-exo` (`#![forbid(unsafe_code)]`, `deny(unwrap_used)`, `deny(wildcard_enum_match_arm)`)
- **Decision:** Enable `#![forbid(unsafe_code)]`, `#![deny(clippy::wildcard_enum_match_arm)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]` at the crate root of `portia-exo` (`src/lib.rs`).
- **Why:** Converts style guidelines ("zero `_ =>` catch-all arms on domain enums" and "zero `.unwrap()` panics in library code") into automatic `rustc`/`clippy` errors in every parallel station worktree, ensuring future enum widenings illuminate every call site via compiler diagnostics.

### ADR-15: Shared Adversarial `proptest_support` Leaf Generators (`Fractal Bush Robot` Seeds)
- **Decision:** Expose compositional adversarial leaf strategies (`arb_actor_id`, `arb_workspace_rel_path` including spaces/unicode/punctuation, `arb_loop_site_coord` hitting boundary visits `0, 5, 6@0..2, 17@2, 23`, and `arb_hostile_json_string` containing escaped quotes, `\u003c`, and literal `<|end_message|>` / `<|unused_200054|>` substrings) under `#[cfg(any(test, feature = "proptest-support"))]` in `portia-core` and `portia-exo`.
- **Why:** Prevents downstream `Tests_i` worktrees from defaulting to sanitized `[a-z0-9_]+` toy strings that miss real BPE boundary and quoting bugs.
