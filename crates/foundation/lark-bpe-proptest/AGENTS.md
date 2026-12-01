# `lark-bpe-proptest` — Agent Map (`crates/foundation/lark-bpe-proptest/AGENTS.md`)

`lark-bpe-proptest` is a `#![forbid(unsafe_code)]` `llguidance` + `toktrie` grammar verification and BPE token-partition fuzzing library. It is used as a `dev-dependency` across `portia-core`, `portia-sql`, and `portia-nursery` whenever verifying that `.lark`, `JsonSchema`, or `Regex` grammars hold across arbitrary straddled BPE token splits within strict per-step latency bounds.

---

## Public Surface & Module Map

- `src/lib.rs` — Public types: `GrammarUnderTest` (`Lark`, `JsonSchema`, `Regex`), `TokenizerHarness`, `GrammarVerifier` (canonical and unforced `TokenParser` templates), `TraceVerdict` (accepted traces retain step count, mask timings, peak item count and its step/token, and peak lexer cost), `TokenLocusKind` / `TokenStepLocus` / `UnforcedTracePartition` / `FirstUnforcedLocus`, `EntropyWeightedKlSummary`, `shannon_entropy_weighted_kl_from_logits` / `shannon_entropy_weighted_kl_from_probs`, `GrammarAuditSuite`, `SuiteAuditReceipt`, and `GrammarHarnessError`.
- `src/unforced_locus.rs` — `classify_unforced_trace` and `first_unforced_divergence` replay the canonical `TokenParser` to distinguish forced syntax from unforced choices. Offsets count decoded bytes; explicit EOS has zero width and ends replay without another mask. Ordinary prefixes need not complete the grammar. Replay shares verification’s EOS completion check and panic diagnostics. This module also computes Shannon-entropy-weighted $\overline{\mathrm{KL}}_H$.
- `src/strategies.rs` (`pub mod strategies`) — `proptest` token-partition DP generator (`arbitrary_token_partition` over `is_ordinary_payload_token`; unreachable byte-fallback coverage fails generation via `Unpartitionable` rather than emitting partial splits).
- `src/tokenizer.rs` (private) — `TokenizerHarness` over `toktrie::TokEnv` (HuggingFace `tokenizer.json` loader disabling padding/truncation, replacing Inkling `tml_v0` `<|unused|>` `199_998` / `<|endoftext|>` `199_999` with NUL-guarded synthetic special placeholders `"\x00__llg_unused_199998__\x00"` & `"\x00__llg_eos__\x00"` while stripping `id > 199_999` so literal `"<|endoftext|>"` in files tokenizes strictly `< 199_998` with `eos == 199_999`, and resolving max-ID special EOS tokens, plus zero-disk `synthetic_byte_bpe` and dense `synthetic_checkpoint_vocab` fixtures), `is_eos_token` / `is_ordinary_payload_token`, and `catch_unwind` panic containment around `toktrie`.
- `GrammarVerifier::with_limits` accepts native parser limits for both forcing modes. `worker_parser_limits()` mirrors the deployed values in `scripts/worker_common/grammar.py` for worker-equivalent mask checks. `verify_string_greedy_with_masks` exposes each measured canonical bitset, checkpoint token, Earley item count and lexer fuel before token consumption.
- `src/verifier.rs` (private) — All verification modes use `trace_parser` with injected timing and native parser error checks. An active parser must complete after consuming EOS; automatic stop never adds a synthetic mask. Replay and verification report the phase, cause, and current step/token for both native errors and panics. `verify_str_with_item_ceiling` checks the greedy tokens with canonical forcing and with forcing disabled, enforcing native parser limits and measuring the whole mask call in each mode. Failures identify the mode, zero-based step, and token ID. On agreement the helper returns the canonical verdict and its telemetry.
- `src/tests.rs`, `src/properties.rs` (`#[cfg(test)]`) — Unit and `proptest` suites (pinned `128`-case config) exercising `.lark`, `JsonSchema`, `Regex`, Unicode UTF-8 byte splits, and straddled BPE token partitions. *(Note: the production `grammars/portable_sql_*.lark` and `PlanBody` grammars are tested in `crates/cartridges/portia-sql/` and `crates/foundation/portia-core/` using this crate.)*

---

## Trunk-Grafting Guidance & Invariants

- **Use This Crate as the Single Grammar/BPE Verifier:** When testing new `.lark` or regex constraints in `portia-core`, `portia-sql`, or `portia-nursery`, import `lark_bpe_proptest::{GrammarVerifier, GrammarAuditSuite, TokenizerHarness}` rather than writing ad-hoc `llguidance` matcher loops.
- **Single Token-Payload Predicate (`src/tokenizer.rs`):** Both `verifier.rs` and `strategies.rs` share `is_eos_token` / `is_ordinary_payload_token`; never reimplement EOS filtering in a new strategy, or EOS tokens will leak into interior partition steps.
- **Single Stepping Trunk (`src/verifier.rs`):** Route any new verification entrypoints through `trace(...)` (preserving injected timer closures, `max_step_micros_budget` checks on accepted positives, `worst_step_micros` tracking across all cases, and `catch_unwind` safety).
- **Kleene-`*` Over Bounded `{0, N}` Repetition in `.lark`:** `derivre` compiles `*` / `+` into cyclic `O(1)` DFAs, whereas large `{0, 4096}` counters unroll acyclic state chains and trigger `ParserTooComplex` or latency spikes.

- The structured SQL result span uses `GrammarVerifier::verify_string_under_partition` in the native Qwen tokenizer property tests in `portia-sql`. Run the release profile to verify the mask latency budget.

## Verification

Filesystem tokenizer loads merge the checkpoint's `tokenizer_config.json` decoder before building the grammar trie. Use `TokenizerHarness::from_hf_tokenizer_json_bytes` to check a specific exported backend or the original bytes in isolation.

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p lark-bpe-proptest"
```
