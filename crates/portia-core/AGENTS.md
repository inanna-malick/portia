# `portia-core` — Agent Map (`crates/portia-core/AGENTS.md`)

`portia-core` is the zero-IO foundation crate defining Portia's shared domain vocabulary, `(LayerIndex, VisitIndex)` loop coordinates, `15`-token Parent-Hub `Exo` Special-Token ISA & `tml_v0` wire framing witnesses, provenance keys, BPE boundary healing, indexed-continuation coalgebra primitives, and the generic `RelayMachine<P: WireProtocol>` turn automaton. Every other `portia-*` crate depends on `portia-core`; keep it small, deterministic, `thiserror` v2 typed, and free of database, network, or solver dependencies. See [`../../docs/EXO_ARCHITECTURE_DECISIONS.md`](../../docs/EXO_ARCHITECTURE_DECISIONS.md) (`ADR-01` .. `ADR-15`).

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lib.rs` — `Mode` (`Mode::ALL`: `Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`), `RouteTag` (`ToDatabase` = `<sql>..</sql>`, `ToInquirer` = `<to_user>..</to_user>`, `Result` = `<result>..</result>`), Qwen3.5 `[MODE:` BPE token IDs, `RouterSlotPair`, `CoreProtocolError`, and crate-root re-exports.
- `src/machine.rs` — Generic indexed-continuation coalgebra building blocks (`IndexedContinuation<Reply>`, `CoalgebraDomainEnv<P>`, `EpisodeObservation<P>`, `ObservationWireChunk`, `TurnCoalgebraStep<P>`, `PrefillDemand`, `SampleTokenDemand`, `ConsumeTokenDemand`, `GenerateSpanDemand`, `SpliceKvSlotDemand` / `SpliceKvSlotReply`, `ReplayFromSnapshotDemand`, `ADR-05`, `ADR-08`, `ADR-11`).
- `src/language.rs` — Eight scenario languages shared by the SQL nursery and Rust fixtures (ISO codes, CLI parsing, localized task preambles).
- `src/coords/` (`5` files: `mod.rs`, `slot_types.rs`, `loop_topology.rs`, `site_map.rs`, `proptest_support.rs`) — Strongly-typed coordinates (`LayerIndex`, `TokenId`, `BaseIntermediateSize`, `RelativeSlotOffset`, `PhysicalSlotIndex`, `VisitIndex`, `VisitStepIndex`, `LoopSiteCoord`, `RecurrentLoopTopology::INKLING_2_MINI_3PASS` `0..48` bijection + `visit_to_cache_idx`), `CaptureValues` / `CapturedLayerState`, canonical `"23"` / `"17@2"` `LayerMap` & `SiteMap` serde (`keyed_by_layer`, `keyed_by_site`, rejecting `"17@0"` fail-closed, `ADR-03`), and `proptest-support` adversarial leaf strategies (`arb_loop_site_coord`, `arb_hostile_tml_string`, `ADR-15`).
- `src/exo/` (`3` files: `mod.rs`, `tml_v0.rs`, `lab_bridge.rs`) — `15`-token Parent-Hub Special-Token ISA (`13` outbound `ExoChannel` opcodes `200_039..200_057` + `2` cloned inbound `ExoRoleEnvelope` tokens `Child=200_042`, `Parent=200_044`; `200_054` reserved as `TOK_IMAGE_PLACEHOLDER`, `ADR-01`), `INKLING_2_MINI_HIDDEN_SIZE = 2_304`, Byte-0 `EXO_TOOL_DECLARE_XML` & `DEFAULT_EXO_KERNEL_CARD` (preserving array `items`, enum values, `OwnedPathSet` `anyOf`, and plain-text `fold` script parameter schema), `ExoForkKind`, `ExoSpliceRegime`, `Collar4SpliceWireSpec`, `ExoSpliceReceipt`, `MilliScalar` `TmlReasoningEffort` (default `XHigh099`), `KvSlotId`, `ExoSamplingParams`, `is_valid_lowercase_sha256_hex`, `Visit41DeflationWireSpec` (`spec_sha16`, `safetensors_path`, `safetensors_blob_sha256`, `max_rut_lag = 4`, `Visit41DeflationWireSpec::validate`), two-stage `GenerateDeflatedSiblings` couplers (`DEFAULT_DEFLATED_SIBLING_STEM_TOKENS = 32`, `ExoDeflatedSiblingsRequest`, `ExoDeflatedSiblingsReply`), `ExoPlanGearShiftSpec`, `ExoIsaBranchSpec` (`ADR-06`), `SnapshotId` & `ReplaySuffixSpan` (`ADR-08`), sealed `PlainBpeTokens` (`< 199_998`) / `FramedWireTokens` witness newtypes (`ADR-12`), and `lab_bridge` couplers (`ExoAnchorKind`, `NamedTokenSpan::try_new`, `ParquetSafetensorsBundlePaths`, `CaptureSpecItem` with typed `Option<ExoRoleStance>`, `CaptureSpecManifest`, `PatchEvalSpecManifest`, `HippocraticPreflightReport`).
- `src/mount_policy.rs` — `CartridgeBank` (`Base`, `OrientTrunk`, `ModePlan(Mode)`, `ModePayload(Mode)`, `ExoPlan(ExoChannel)`, `ExoPayload(ExoChannel)`, `ExoRole(ExoRoleStance)`, `PrefillSegment(PrefillSegmentKind)`), `ExoRoleStance` (`Coordinator`, `SpecTester`, `Implementer`, `Reviewer`), `MountPolicy`, `PenOwner`, and persisted `WireBankKey`.
- `src/domain/` — Shared database schema, scale-band, & confirmation types (`result/`, `epistemic.rs`, `schema.rs`, `foreign_key.rs`, `write_confirm.rs` with `WriteConfirmParseError`, `scale_bands.rs`, `benchmark_decoys.rs`).
- `src/relay/` (`7` `.rs` files in `src/relay/` + `src/relay/protocol/` + `src/relay/tests/plan_lark.rs`):
  - `protocol/` (`mod.rs`, `qwen_chatml.rs`, `inkling_exo_isa.rs`) — `WireProtocol` trait (`TokenSteppedRelay` vs. `SpanRpcRelay`), `QwenChatMlProtocol`, Option C `InklingExoIsaProtocol` (`ExoIsaTurnRequestSpec` with `emit_states_blob`, `ExoIsaTurnOutput` with `pre_plan_channel`, `payload_truncated`, & `states_blob_sha256`, `ExoIsaTurnAction` with `payload_truncated`, idempotent `strip_completed_thinking_spans` over pre-stripped worker spans, `ExoDeflatedSiblingsRequest` with `emit_basis_blob`, `ExoDeflatedSiblingsReply` with `basis_vectors` & `basis_blob_sha256`), and `verify_protocol_pen_schedule<P>` (`ADR-01`, `ADR-06`).
  - `mod.rs`, `wire_spec.rs`, `types.rs`, `machine.rs`, `machine_steps.rs`, `typestate.rs`, `scanners.rs` — `RelayMachine<P = QwenChatMlProtocol>`, `CompletedRelayTurn<P>`, `GrammarCartridgeSpec`, `SpanCartridge`, `LotlNormalizedWireChunk`, `verify_single_pen_schedule` DFA, and balanced SQL/wire quote scanners.
- `src/bpe.rs` — Qwen3.5 ChatML/delimiter BPE token constants plus straddled BPE boundary healing (`heal_delimiter_crossing`, `heal_mode_label_buffer`).
- `src/provenance.rs` — 4-axis `CheckpointCompatibilityKey`, `ArtifactProvenanceRecord`, and `git_tree_digest`.
- `src/hylo.rs` — Rose-tree unfold-then-fold combinators (`expand_and_collapse`, `try_expand_and_collapse`, `RoseFrame`, `RoseTree`, `FallibleFrame`) over `recursion`.
- `tests/proptest_coords_and_wire.rs` — Offline `proptest` & invariant suite covering the `48`-step `RecurrentLoopTopology::INKLING_2_MINI_3PASS` bijection, byte-exact `LayerMap` <-> `SiteMap` round-trips across shipped `artifacts/portia_v3_unified_cartridge_{08b,2b,4b}_base.json`, `PlainBpeTokens` / `FramedWireTokens` witness security (`ADR-12`), and `QwenChatMlProtocol` / `InklingExoIsaProtocol` turn coalgebras.

---

## Trunk-Grafting Guidance & Invariants

- **Pure Logic, Typed Errors, & Tidy Rooms:** Keep `portia-core` free of I/O, `tokio`, `sqlx`, or untyped error crates, and keep every directory at `<= 8` `.rs` files.
- **Persisted `CartridgeBank::wire_key` & `SiteMap` Keys:** Shipped `artifacts/*.json` index banks by string keys (`"OrientTrunk"`, `"ModePlan:Read"`, `"ModePayload:Write"`, `"ExoRole:coordinator"`, `"ExoPayload:edit"`) and layers/sites by `"22"` (`visit == 0`) or `"17@2"` (`visit >= 1`). Never alter shipped wire key formats.
- **4-Site Phase -> Bank -> Pen Lockstep:** Any change to phase/bank/pen routing must update `active_pen`, `active_requested_cartridge_bank`, `PenSpanRecord`, and `WireProtocol::verify_pen_schedule` together.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-core && CARGO_BUILD_JOBS=2 cargo clippy -p portia-core --all-targets -- -D warnings"
```
