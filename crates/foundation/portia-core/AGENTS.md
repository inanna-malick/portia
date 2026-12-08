# portia-core

This crate owns the pure protocol and domain types shared by the worker, runtime and compiler. Keep database calls, filesystem access, model execution and solver work in their owning crates.

## Module map

| Task | Open first |
| --- | --- |
| Change mode, route, public result payload or session policy | `src/lib.rs`, `src/domain/` and the `portia-sql-types` result-wire re-exports |
| Change checkpoint token coordinates or BPE healing | `src/bpe.rs` and `src/coords/` |
| Change bank names, mount targets or who owns a span | `src/mount_policy.rs` and `src/relay/types.rs` |
| Change the Qwen or Inkling wire schedule | `src/relay/machine.rs`, `src/relay/machine_steps.rs` and `src/relay/protocol/` |
| Add a typed effect or continuation | `src/machine.rs` and `src/relay/protocol/mod.rs` |
| Change model identity or measured compatibility | `src/provenance/{model_source,model_witness,attestation}.rs` |
| Change Inkling ISA framing, topology or resource contracts | `src/exo/`, `src/coords/loop_topology.rs` and `src/relay/protocol/inkling_exo_isa/` |

## Qwen schedule and physical identity

`QwenTurnWireStyle::PostThinkDirect` opens and generates thinking on `ThinkingStance`, hands the mode-opening frame to `OrientTrunk` and uses the selected mode's plan and payload banks. The settled context substitutes a mode opener for the active thinking opener and body while retaining the recorded decision, plan and action tokens. The complete closing BPE detaches the consumer to Base. Keep pen ownership, producer bank, requested consumer bank and `WireProtocol::verify_pen_schedule` consistent when changing a phase. SQL supplies the lexical boundary check for close tags inside quoted data.

`RelayMachine::mode_label_grammar` derives the legal literals from `Mode::as_str()`. The Qwen labels are `Probe`, `Read`, `Ask`, `Write`, `Result`, and `Hold`. Their space-prefixed forms each occupy one BPE on Qwen3 and Qwen3.5, separate from the closing bracket. Typed serde uses `Abstain` rather than `Hold`, as do the corresponding physical bank keys. `RelayMachine::payload_token_schedule` follows the same close boundary for teacher-forced payloads. `PenSpanRecord` records who produced a span and the bank that consumed it. `BankResolutionPolicy::MeasuredManifest` resolves absent banks to Base on an unsealed worker, even for core router and payload requests. `ManifestMounted` assumes those core labels are present. A stock run can consume a requested thinking or prefill span (`Prefill:Schema`, `Prefill:User`, `Prefill:ToolObs`, `Prefill:ToolObsError`) on Base. A released mount binds the effective bank/token prefix used for KV replay. Persist bank keys using `CartridgeBank::wire_key` and `WireBankKey`.

`WireProtocol` describes protocol-specific framing and replay operations. `QwenChatMlProtocol` represents active thinking with its token IDs, display text and closing boundary, and `RelayMachine<QwenChatMlProtocol>` exposes batched `step_thinking_body_span`, `step_router_mode_span` and `step_payload_plan_span` transitions alongside token-stepped decoding. `QwenDeflatedSiblingsRequest` binds warm `prefix_kv_slot` / `prefix_spans`, `QwenPinSubspaceSpec` (`V_pin^perp` task-anchor quotient), `persist_lane_kv_slots`, and `VerifyCausalForkSwapRequest` 5-arm donor swaps. `InklingExoIsaProtocol` supplies the native Exo schedule. The runtime interprets their typed requests. `GenerationStopReason` represents how raw generation finished. The stop-token variant carries the observed ID. `GenerateRawTokensRequest::kv_persistence` defaults to `RawKvPersistence::CommitSlot` and omits that default from the wire. `DiscardEphemeral` requests generation without publishing KV or logits to the target slot.

`coords/` owns layer and visit coordinates, capture maps and canonical serde keys. `LayerMap` uses layer numbers and `SiteMap` adds a visit suffix at nonzero visits. Keep checkpoint-relative `PlainBpeTokens` distinct from framed control-token sequences. `ObservationWireChunk` and the user-envelope formatter preserve the provenance of operator and tool data. The router and the SQL socket use the same `Mode` and `RouteTag` definitions from `portia-sql-types`. Signed world generation belongs in the nursery.

## Inkling thinking closure

`ExoIsaTurnRequestSpec` binds the effort, wire profile (`LegacyJson | NativeSympathetic | TmlNativeBash | TmlNativeTools`), branch budgets, sampling (`temperature = 1.0`, `min_p = 0.02` on 15-opcode Exo profiles; `temperature = 1.0`, `min_p = 0.0` on `TmlNativeBash` and `TmlNativeTools`), thinking-budget policy and optional `ExoTurnActuationWire` (`SeededThink` vs `GuidedReplay`, lowered from the closed two-variant `ExoGuidedTurnMode` sum type and validated `ThinkStem`). `InklingExoIsaProtocol` verifies that a forced close follows exactly the active orient or plan budget, that a seeded stem begins `ThinkingBody`, and that a guided replay matches its declared channel and payload. Under `ExoWireProfile::TmlNativeBash` and `ExoWireProfile::TmlNativeTools`, `ModeLabel` accepts first-party `tml_v0` structured tool calls (`[plain_name.., 200_049]`, e.g. `[33_131 ('bash'), 200_049]` with `{"name":"bash","args":{"command":"..."}}`) and plain-text blocks (`[200_004]`), forbidding `200_039..200_056` custom Exo opcodes so stock checkpoints execute without vocabulary patches (`TmlNativeTools` maps `bash -> Bash`, `read -> Read`, `edit -> Edit`, `grep -> Rg`, and `0`-tool `<|content_text|>` responses to `Respond`), and `TmlBashCommandAnchorScanner` (`scan_tml_bash_command_loci`) streams JSON-unescaped `args.command` bytes across BPE token boundaries to locate `ExoAnchorKind::CommandHead` and (after leading `cd <non-meta-arg> && ` / `; `) `ExoAnchorKind::SubcommandHead`. Notice that `inkling_verify/mini_swe.py` loads `minisweagent/config/mini.yaml`'s JSON `model.observation_template` (`{"returncode": ...}` / `output_head` + `output_tail` + `elided_chars` + `"warning": "Output too long."` at `>= 10,000` chars with `stderr` merged into `stdout` and Jinja2 `| tojson` HTML-safe ASCII escaping) rather than `default.yaml`'s `<returncode>` XML template; `EpisodeObservation::observation_prefill_bank` routes `rc != 0` and `200_022` tool observations to `Prefill:ToolObsError` without mutating wire tokens. The harness consumes `[200010, 200001]` on the resolved orient bank and marks that span. Sampled plain token IDs remain authoritative for retained thinking. `ExoTurnOrigin` (`Stock | DeflatedSibling | SeededThink | GuidedReplay`) distinguishes autonomous coda selection (`is_autonomous_coda() == true` for `Stock`, `DeflatedSibling` and `SeededThink`) from teacher-forced `GuidedReplay` across `ExoIsaTurnOutput` and `D1CaptureProvenance`. The selected Exo profile handles strict payload decoding. [Inkling wire](src/relay/protocol/inkling_exo_isa/) · [First-party bash wire](src/exo/tml_native_bash.rs) · [First-party 4-tool wire](src/exo/tml_native_tools.rs) · [Turn actuation](src/exo/inject.rs)

## Verification

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-core'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo clippy -p portia-core --all-targets -- -D warnings'
```

`tests/proptest_coords_and_wire/` exercises protocol schedules and coordinate round trips. `tests/workspace_tier_dag_and_hygiene_suite.rs` checks dependency boundaries and source layout. See [the Exo architecture decisions](../../../docs/EXO_ARCHITECTURE_DECISIONS.md) for the Inkling ISA and continuation contracts.
