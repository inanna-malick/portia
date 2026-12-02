# Exo Architecture Decision Record (`ADR-01` .. `ADR-15`)

This document records the canonical architectural decisions and typed rail couplers governing `Exo` (`crates/foundation/portia-core`, `crates/compiler/portia-compiler`, `crates/foundation/safetensors-surgeon`, `crates/runtime/portia-runtime`, `crates/cartridges/portia-exo`, `crates/worlds/portia-lab`, and `scripts/inkling_worker/`) in the Portia workspace.

All station implementations (`U1` Compiler/Surgeon, `U2` ISA/Coalgebra/DOM, `U3` Recursive `jj` `ActorScheduler`/Sandbox/Gym, `U4` Python `48`-Visit Worker/`Visit-41` QR Deflator/`4`-Tok KV Splice/`Coda-Lens`) must preserve these invariants. If an implementation uncovers a physical or type-level friction against any coupler below, escalate to update the shared `@scaffold` types and this record rather than introducing local adapter shims.

---

## Core Design Principle: Pure Algebraic & Coalgebraic Logic Separate From Drivers

Every subsystem separates **pure mathematical/domain equations** (`0` I/O, `0` `tokio`, `0` subprocesses, `0` FFI) from **execution drivers and resource guards**:

1. **Indexed Continuation Coalgebras (`portia-core/src/machine.rs`, `portia-runtime/src/episode/coalgebra.rs`):** State transitions emit typed demand frames paired with zero-box, stack-allocated continuation tokens (`|Type| == |ValidStates|`). One pure coalgebra executes unchanged under synchronous stdio, asynchronous `tokio`, deterministic `proptest`, and `< 2 ms` CPU replay verification drivers.
2. **`recursion::MappableFrame` Algebras (`portia-exo/src/schema/`, `portia-exo/src/dom/`):** Recursive structures (`JsonSchemaFrame<A>` for `13`-opcode tool schemas, `RoseTree<ContextNode>` for context history) implement `MappableFrame` and lower via pure `collapse_frames` / `expand_and_collapse` passes.
3. **Exhaustive `thiserror` v2 Boundaries (`0` `anyhow` in Library Crates):** `portia-core`, `portia-compiler`, `safetensors-surgeon`, `portia-runtime`, and `portia-exo` expose typed `thiserror` v2 hierarchies, separating recoverable model-visible diagnostics (`ModelVisibleToolError` rendered into `<|message_tool|>`) from fail-closed harness/transport/scheduler errors (`HarnessInternalError`, `RuntimeError`, `SchedulerError`).

---

## Decision Ledger (`ADR-01` .. `ADR-15`)

### ADR-01: `15`-Token Parent-Hub Special-Token ISA + 1-RTT Option C `InklingExoIsaProtocol`
- **Decision:** Parameterize `RelayMachine<P>` and `EpisodeMachine<Obs, P>` over `P: WireProtocol` (`QwenChatMlProtocol` and `InklingExoIsaProtocol`), and lock the canonical **`15`-token Parent-Hub Special-Token ISA** strictly below `INKLING_UNPADDED_VOCAB_SIZE = 200_058` (`200_054` reserved untouched as `TOK_IMAGE_PLACEHOLDER`):
  - **`13` Outbound `ExoChannel` Opcodes:**
    * `Fork = 200_039` (`"<|content_invoke_tool_fork|>"` <- `"<|unused_200039|>"`, donor `200_049`)
    * `Bash = 200_040` (`"<|content_invoke_tool_bash|>"` <- `"<|unused_200040|>"`, donor `200_049`)
    * `Rewind = 200_041` (`"<|content_invoke_tool_rewind|>"` <- `"<|unused_200041|>"`, donor `200_049`)
    * `MsgSubagent = 200_046` (`"<|content_invoke_tool_msg_subagent|>"` <- `"<|unused_200046|>"`, donor `200_049`)
    * `MsgParent = 200_047` (`"<|content_invoke_tool_msg_parent|>"` <- `"<|unused_200047|>"`, donor `200_049`)
    * `Respond = 200_048` (`"<|content_invoke_tool_respond|>"` <- `"<|unused_200048|>"`, donor `200_049`)
    * `Read = 200_050` (`"<|content_invoke_tool_read|>"` <- `"<|unused_200050|>"`, donor `200_049`)
    * `Rg = 200_051` (`"<|content_invoke_tool_rg|>"` <- `"<|unused_200051|>"`, donor `200_049`)
    * `Edit = 200_052` (`"<|content_invoke_tool_edit|>"` <- `"<|unused_200052|>"`, donor `200_049`)
    * `Commit = 200_053` (`"<|content_invoke_tool_commit|>"` <- `"<|unused_200053|>"`, donor `200_049`)
    * `Escalate = 200_055` (`"<|content_invoke_tool_escalate|>"` <- `"<|unused_200055|>"`, donor `200_049`)
    * `Fold = 200_056` (`"<|content_invoke_tool_fold|>"` <- `"<|unused_200056|>"`, unembed donor `200_057`, embed donor `200_004` `TOK_CONTENT_TEXT`)
    * `Python = 200_057` (`"<|content_invoke_tool_text|>"`, native `TOK_INVOKE_TOOL_TEXT`)
  - **`2` Cloned Inbound `ExoRoleEnvelope` Tokens:** `Child = 200_042` (`"<|message_child|>"` <- `"<|unused_200042|>"`, donor `TOK_MESSAGE_TOOL`) and `Parent = 200_044` (`"<|message_parent|>"` <- `"<|unused_200044|>"`, donor `TOK_MESSAGE_USER`), alongside native `User=200_000`, `Model=200_001`, `System=200_002`, `Tool=200_003`.
  - **Defaults:** `TmlReasoningEffort::XHigh099` (`0.99`), `DEFAULT_EXO_MAX_TURN_TOKENS = 16_384`, `ExoSamplingParams { temperature: 1.0, min_p: 0.02 }`.
- **Rejected:** Per-token `SampleToken` RPCs over SSH; multi-token `{"name":"...","args":...}` JSON wrapper dispatch; peer-to-peer `BroadcastPeer` / `Peer` chat channels.
- **Why:** Single-token opcodes turn action selection into an exact 1-token linear readout over `13` unembedding rows (`W_U[200_039..200_057]`) with zero wrapper tokens, while 1-RTT `WorkerRequest::GenerateSpan` keeps `16k`-token deliberation 100% on-GPU.

### ADR-02: Recursive `jj`-Isolated Parent-Hub `ActorScheduler` & Role-Stance Cartridges
- **Decision:** Route all multi-agent coordination strictly through the Parent-Hub (`ExoChannel::{Fork, MsgSubagent, MsgParent, Escalate, Respond}`, `SupervisorMailboxMsg`, `ActorTurnOutcome`, `SchedulerError` in `portia-exo::scheduler`), isolating every child actor in a dedicated `jj` workspace (`ActorId` bijecting `"impl/parser"` <-> `"exo/impl/parser.__exo"` <-> `"impl+parser"`, `OwnedPathSet`, `ForkBootMode::{CachedClone, DoorwayFresh}`), mounting `CartridgeBank::ExoRole(ExoRoleStance)` (`Coordinator | SpecTester | Implementer | Reviewer`), and paging inactive actor KV caches to host DRAM via `WorkerRequest::PageInactiveSlots`.
- **Rejected:** Unstructured `N^2` peer broadcast buses or shared mutable working directories across concurrent subagents.
- **Why:** Enforces conflict-free path-disjoint subtrees (`SchedulerError::OverlappingOwnedPaths`), clean parent `IntegrationUnverified` merge gates, and bounded GPU VRAM residency (`max_concurrent_gpu_slots`).

### ADR-03: First-Class `LoopSiteCoord { layer, visit }`, `pass_scale: [f32; 3]`, & `Visit-41` QR Deflation
- **Decision:** Address `Inkling2Loop` recurrent states via `VisitIndex`, `VisitStepIndex` (`0..48`), `LoopSiteCoord`, and `RecurrentLoopTopology::INKLING_2_MINI_3PASS` (`0..6` x 1 + `6..18` x 3 + `18..24` x 1 <-> `0..48` bijection). Serialize `visit == 0` as `"23"` and `visit >= 1` as `"17@2"` (rejecting `"17@0"` fail-closed) across `SiteMap` and `WireSiteCartridgeManifestJson`. Include `pass_scale: [f32; 3]` (`[1.0, 1.0, 1.0]` default) on `WireSlotEntryJson` so looped-layer cartridges (`L6..17`) cleanly separate Pass 1–2 Telegraph (`[1.0, 1.0, 0.0]`) from Pass-3 Readout (`[0.0, 0.0, 1.0]`). Arm `Visit41DeflationWireSpec` (`"17@2"`, visit `41` Global bottleneck) automatically when `consecutive_check_failures >= 2` or across `ExoForkKind::Speculative` sibling branches.
- **Rejected:** Flat `LayerIndex(usize)` addressing on recurrent checkpoints or uniform 3-pass firing on looped MoE layers.
- **Why:** Physical layers `L6..17` execute three distinct computational passes per token; `SiteMap` + `pass_scale` address individual loop visits while preserving 100% serde compatibility with non-recurrent `LayerMap` manifests.

### ADR-04: Pure-Rust `portia-lab gym` Runner & Shielded Two-Tier `GymEpisodeFinalizer`
- **Decision:** Materialize `DeepSWE v1.1` (`Canary-5` and `Dev-30`) task manifests offline (`--import-from-deepswe`) and drive task containers (`WORKDIR /app`, `--network none`, `--cpus 2 --memory 8192m`) and separate verifier containers (`/tests/test.sh` + `grader.py`) natively in Rust (`portia-lab gym`), guarded by `GymEpisodeFinalizer` (`finalize_shielded` detached `tokio::spawn` + `Drop` OS-thread salvage). Never run `docker rmi` on base or verifier images.
- **Rejected:** Wrapping Python `datacurve-pier` at runtime.
- **Why:** Eliminates `stderr -> stdout` stream merging, nested Python event-loop cancellation hazards, cached image deletion, and `0`-byte `model.patch` exports on wall-clock timeouts.

### ADR-05: Indexed Per-Effect Continuation Coalgebras (`0` Impossible `(State, Reply)` Cross-Arms)
- **Decision:** Represent turn and episode steps as sum types where each demand arm (`Prefill`, `SampleToken`, `ConsumeToken`, `GenerateSpan`, `ReplayFromSnapshot`, `ExecAction`, `SuspendedAsk`) owns a stack-allocated continuation struct implementing `IndexedContinuation<Reply>` for *only* its matching reply type.
- **Rejected:** Imperative `while` loops coupled to `WorkerTransport`, or flat `(State, EffectEnum) -> State` state tables.
- **Why:** Makes mismatched reply variants and double-polled `SuspendedAsk` states unrepresentable at compile time while remaining zero-allocation and serializable at turn boundaries.

### ADR-06: Option C (`2`-Token Lookahead + Intra-CoT `## {Op} Plan` Gear-Shift) + Direct Held-Karp `.lark`

- `GenerateSpan` decodes the thinking span under `MarkdownDoc::GENERATION_LARK` on `CartridgeBank::ExoRole(stance)`. A `## {Op} Plan` header can shift into `ExoPlan(channel)`. The model emits a single `ExoChannel` opcode under `OrientTrunk`, then generates that channel's payload on `ExoPayload(channel)` after any deterministic HUD prefill.
- Live turns bind their selected wire profile at Byte-0. Gym and flight default to `ExoWireProfile::LegacyJson` and accept `--wire-profile native-sympathetic`. On the legacy profile, eleven channels use order-independent JSON object grammars and Python accepts unconstrained source. Both `LegacyJson` and the explicitly selected `NativeSympathetic` profile generate Fold scripts under `compile_fold_fluent_lark`. The legacy Fold decoder also accepts a JSON-wrapped script and validates its contents. [Wire profiles](../crates/cartridges/portia-exo/src/automaton/exo_isa_wire.rs) · [Channel codecs](../crates/cartridges/portia-exo/src/schema/wire_codec/toolbelts.rs) · [Fold decoding](../crates/cartridges/portia-exo/src/schema/wire_codec/sections.rs)
- **Rejected:** Fixed-key-order `%json` schemas, `{"name":"...","args":...}` wrapper prefixes, or a single union `.lark` grammar.
- **Why:** Gives `llguidance` key-order-independent JSON object acceptance (`7! = 5,040` `Rg` key permutations verified) paired with exact per-opcode `ExoPlan(op) -> ExoPayload(op)` weight-bank mounting.

### ADR-07 — Turn-0 coding and role-specific Respond gates

- In a new `ReadWrite` session, `Read`, `Rg`, `Bash`, `Python` and `Escalate` are available immediately. A write lease also opens `Edit`, `Commit` and `Fork` at entry. `MsgParent` belongs to subagents. `MsgSubagent` addresses an active child. [Action mask](../crates/cartridges/portia-exo/src/automaton/coalgebra.rs)
- `ExoEpistemicState::can_respond_cleanly` requires zero active children. A `ReadOnly` actor can then respond immediately. In `ReadWrite` the root supervisor and writable speculative children require `VerifiedDiff`. Other writable children can also respond with a clean tree after at least one turn and zero consecutive check failures. A child with no write lease can report after one turn, including a failed check. [Respond predicate](../crates/cartridges/portia-exo/src/automaton/mod.rs)
- `VerifiedDiff` requires a nonempty tracked diff against `base_rev` and a sealed `Commit` verification receipt for the current tree. The guest executes the recognized test runner or configured argument vector and checks for a successful exit and an unchanged tree. Ordinary `Bash` and `Python` commands record observations. Rewind restores `VerifiedDiff` on a matching sealed receipt. Integrating a child with a nonempty tracked diff enters `IntegrationUnverified`. Seed `.git/info/exclude` with `TRACKED_GIT_EXCLUDE_PATTERNS`.
- **Rejected:** Requiring prior inspection for a Turn-0 edit, allowing a writable root to submit an unverified diff, or treating `.pytest_cache`, `__pycache__` or `.coverage` from a passing test as source mutations.
- These rules allow a reviewer to return a failing check to its parent so the root can address it before submission.

### ADR-08: Retained CoT, `Context ⊥ VCS`, & `4`-Token KV Splice
- **Decision:** Retain completed `<|content_thinking|>` across turns until explicit `ExoChannel::Fold` Context-as-Mutable-State compaction (`MarkdownDoc`, `MarkdownSection`, `BracketKey`, `ThinkingLensOp` in `portia-exo::dom::markdown_ast`). Enforce strict `Context ⊥ VCS` (`ContextNode` contains only `{ RootSession, Byte0System, UserGoal, TurnRecord, FoldedSection, PinnedFileExcerpt }` — zero VCS receipt or tombstone stubs in the DOM). Support both exact `TurnBoundarySnapshot` rollback (`ReplayFromSnapshot`) and `4`-token `ShortConv`-collared KV splicing (`Collar4SpliceWireSpec`, `INKLING_COLLAR_TOKENS = 4`, `WorkerRequest::SpliceKvSlot`, `compute_collar4_splice_plan`).
- **Rejected:** Automatic post-turn `<|content_thinking|>` erasure and synthetic `MutationReceiptStub` / `TombstoneStub` DOM nodes.
- **Why:** Auto-erasing CoT induces multi-turn reasoning amnesia, while VCS state belongs exclusively in `JjSandbox`'s op-log; `4`-token collared KV splicing heals the 4-tap `ShortConv` receptive field at interior splice seams without full-prefix recomputation.

### ADR-09: Pure-Rust Static-Musl `portia-exo-guest` Binary (`PythonRepl` + Bounded `8 MiB` Wire) + `InProcessGuestPort`
- **Decision:** Compile a static-musl Rust binary (`portia-exo-guest`) mounted alongside static `{jj, rg, fd}` in `/opt/exo/bin:ro`, communicating over `4`-byte BE length-prefixed `GuestOp` / `GuestOpReply` frames (`Read`, `Rg`, `Edit`, `PythonRepl` / `PythonDone`, `RunCommand`, `CaptureDirModes`, `RestoreDirModes`, bounded in-place by `BoundedFrameBuf` at `MAX_GUEST_FRAME_BYTES = 8 MiB` + `killpg` process-group reaping). Provide `InProcessGuestPort` calling the identical Rust handler in-process for `< 1s` host `cargo test` runs.
- **Rejected:** Embedded untyped `serde_json::Value` RPC scripts or unbounded frame allocation prior to length checks.
- **Why:** Delivers end-to-end Rust type safety, `O(1)` memory bounds on oversized file reads, and `< 100 ms` `SIGKILL` process-group cancellation.

### ADR-10: Post-`post_mlp_convolution` Sidecars, `Split-LSE` Attention, `Coda-Lens`, & Mass-Conserving ISA Donors
- **Decision:** Mount `SoftcappedSwiGLU(4.0, 25.0)` sidecar slots (`0..47` visits) *after* `post_mlp_convolution`, accelerate the `8` Global visits (`v5, 11, 17, 23, 29, 35, 41, 47`) via online-softmax `Split-LSE` (`visit_to_cache_idx`: `v42..47 -> cache.layers[18..23]`, `v18..41 -> cache.layers[24..47]`), decode per-visit `Coda-Lens` readout trajectories against `30 * tanh(z / 30)` (`compute_coda_l23_readout_target` in `portia-compiler::inkling::jacobian`), and compile zero-resize `15`-token ISA `vocab_patches` (`compile_exo_isa_vocab_patches` + `patch_inkling_tokenizer_dir`, conserving joint probability mass across `{200_049, 200_057}`).
- **Rejected:** Pre-convolution MoE router competition, un-softcapped logit-lens projections, or vocabulary resizing (`201,024` padded tensor shape stays invariant).
- **Why:** Guarantees `0.0` `conv_states[3]` bleed on `"Base"` tokens, preserves `MXFP8` / `BF16` tensor shapes without `resize_token_embeddings`, and prevents `11x` probability inflation from naive row cloning.

---

## Seed-Crystal Foundation Laws (`ADR-11` .. `ADR-15`)

### ADR-11: Algebraic `EpisodeReplayTape` on `IndexedContinuation::resume` (`< 2 ms` Pure-CPU Episode Replay)
- **Decision:** Every external GPU, container, and operator effect enters `EpisodeStep` strictly as a serializable `Reply` value recorded in `EpisodeReplayTape<Obs, EnvState>`, allowing any live multi-turn `DeepSWE` episode trace to replay deterministically on CPU in `< 2 ms` with zero GPU or Docker I/O.

### ADR-12: Sealed `InklingPlainBpeTokens` (`< 199_998`) vs. `FramedWireTokens` Witness Newtypes
- **Decision:** `InklingPlainBpeTokens` enforces `all(|&t| t < INKLING_NATURAL_VOCAB_LIMIT)` (`199_998`) at construction, and `FramedWireTokens` is constructible strictly via verified `tml_v0` / `15`-token ISA envelope framers (`frame_exo_channel_invoke`, `frame_exo_role_obs`, `try_from_validated`), preventing control-token spoofing (`200_010` `<|end_message|>` or `200_054` `TOK_IMAGE_PLACEHOLDER`) across `ContextTree`.

### ADR-13: Unified `ExoToolSpec` Trait Binding `13`-Channel `Schema == Declare == Lark == StrictParser`
- **Decision:** `pub trait ExoToolSpec: Sized` in `portia-exo::schema` binds `const CHANNEL: ExoChannel`, `const DESCRIPTION: &'static str`, `fn args_schema() -> SchemaNode`, and `fn decode_strict(&Map<String, Value>)` across all `13` `ExoChannel` request structs, generating Byte-0 `EXO_TOOL_DECLARE_XML` / `EXO_TOOL_DECLARE_JSON`, Held-Karp $2^N$ `.lark` grammars, and `proptest` generators from one single source of truth.

### ADR-14: Compiler-Enforced Lint Rails on `portia-exo` (`#![forbid(unsafe_code)]`, `deny(unwrap_used)`, `deny(wildcard_enum_match_arm)`)
- **Decision:** `crates/cartridges/portia-exo/src/lib.rs` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::wildcard_enum_match_arm)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]` so enum widenings illuminate every call site at compile time with zero catch-all `_ =>` arms.

### ADR-15: Shared Adversarial `proptest_support` Leaf Generators
- **Decision:** `portia-core` and `portia-exo` expose compositional adversarial `proptest` generators (`arb_actor_id`, `arb_workspace_rel_path`, `arb_loop_site_coord`, `arb_hostile_tml_string` containing escaped quotes and literal `<|end_message|>` / `<|unused_200054|>` substrings) under `#[cfg(any(test, feature = "proptest-support"))]`.
