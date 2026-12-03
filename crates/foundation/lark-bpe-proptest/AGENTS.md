# `lark-bpe-proptest` — Agent Map (`crates/foundation/lark-bpe-proptest/AGENTS.md`)

`lark-bpe-proptest` is a `#![forbid(unsafe_code)]` `llguidance` + `toktrie` grammar verification and BPE token-partition fuzzing library. It is used as a `dev-dependency` across `portia-core`, `portia-sql`, and `portia-nursery` whenever verifying that `.lark`, `JsonSchema`, or `Regex` grammars hold across arbitrary straddled BPE token splits within strict per-step latency bounds.

---

## Public Surface & Module Map

- `src/lib.rs` — Public types: `GrammarUnderTest` (`Lark`, `JsonSchema`, `Regex`), `TokenizerHarness`, `GrammarVerifier` (canonical and unforced `TokenParser` templates), `TraceVerdict` (accepted traces retain step count, mask timings, peak item count and its step/token, and peak lexer cost), `TokenLocusKind` / `TokenStepLocus` / `UnforcedTracePartition` / `FirstUnforcedLocus`, `EntropyWeightedKlSummary`, `shannon_entropy_weighted_kl_from_logits` / `shannon_entropy_weighted_kl_from_probs`, `GrammarAuditSuite`, `SuiteAuditReceipt`, and `GrammarHarnessError`.
- `src/unforced_locus.rs` — `classify_unforced_trace` and `first_unforced_divergence` replay the canonical `TokenParser` to distinguish forced syntax from unforced choices. Offsets count decoded bytes; explicit EOS has zero width and ends replay without another mask. Ordinary prefixes need not complete the grammar. Replay shares verification’s EOS completion check and panic diagnostics. This module also computes Shannon-entropy-weighted $\overline{\mathrm{KL}}_H$.
- `src/strategies.rs` exposes `arb_adversarial_bpe_merges` and `arb_token_partition_for_bytes`. The partition strategy samples only complete byte-preserving paths through ordinary payload tokens. An unrepresentable input fails generation.
- `src/tokenizer.rs` owns `TokenizerHarness`. `from_hf_tokenizer_json(path)` reads the physical checkpoint dictionary and merges the neighboring `tokenizer_config.json` decoder. `from_hf_tokenizer_json_bytes(bytes)` verifies the supplied backend bytes directly. Both disable padding and truncation and validate special EOS. Inkling `tml_v0` reserves 199,998 and 199,999 as special control rows, so literal marker text remains ordinary payload. `TokenizerHarness::synthetic_byte_bpe` constructs byte and merged-token fixtures. The free function `synthetic_checkpoint_vocab` constructs dense WordLevel fixtures with explicit ordinary or special row identities.
- `GrammarVerifier::new` uses library defaults and mounts any `// llguidance-slice: REGEX` hints from the Lark source alongside the native vocabulary slices, just as the worker does. For deployed mask checks pass `worker_parser_limits()` to `GrammarVerifier::with_limits`. It mirrors 250,000 Earley items per step, 6,000 items per row and 500,000 lexer-fuel units per step from `scripts/worker_common/grammar.py`. Other native limits retain their library defaults. `verify_string_greedy_with_masks` invokes the observer before consuming each greedy checkpoint token and exposes its bitset, Earley item count, lexer cost and mask time. Timing excludes observer work.
- `src/verifier.rs` (private) — All verification modes use `trace_parser` with injected timing and native parser error checks. An active parser must complete after consuming EOS; automatic stop never adds a synthetic mask. Replay and verification report the phase, cause, and current step/token for both native errors and panics. `verify_str_with_item_ceiling` checks the greedy tokens with canonical forcing and with forcing disabled, enforcing native parser limits and measuring the whole mask call in each mode. Failures identify the mode, zero-based step, and token ID. On agreement the helper returns the canonical verdict and its telemetry.
- `src/tests.rs`, `src/properties.rs` (`#[cfg(test)]`) — Unit and `proptest` suites (pinned `128`-case config) exercising `.lark`, `JsonSchema`, `Regex`, Unicode UTF-8 byte splits, and straddled BPE token partitions. *(Note: the production `grammars/portable_sql_*.lark` and `PlanBody` grammars are tested in `crates/cartridges/portia-sql/` and `crates/foundation/portia-core/` using this crate.)*

---

## Trunk-Grafting Guidance & Invariants

- **Use This Crate as the Single Grammar/BPE Verifier:** When testing new `.lark` or regex constraints in `portia-core`, `portia-sql`, or `portia-nursery`, import `lark_bpe_proptest::{GrammarVerifier, GrammarAuditSuite, TokenizerHarness}` rather than writing ad-hoc `llguidance` matcher loops.
- **Single Token-Payload Predicate (`src/tokenizer.rs`):** Both `verifier.rs` and `strategies.rs` share `is_eos_token` / `is_ordinary_payload_token`; never reimplement EOS filtering in a new strategy, or EOS tokens will leak into interior partition steps.
- Extend the shared `trace_parser` stepping loop in `src/verifier.rs`. `verify_string_under_partition` verifies exact decoded bytes with forcing disabled. `verify_batch_suite` checks canonical positive and negative cases, applies the microsecond budget to accepted positives, and reports the worst mask time across all cases. `verify_str_with_item_ceiling` applies an inclusive Earley item ceiling on both forcing paths.
- **Kleene-`*` Over Bounded `{0, N}` Repetition in `.lark`:** `derivre` compiles `*` / `+` into cyclic `O(1)` DFAs, whereas large `{0, 4096}` counters unroll acyclic state chains and trigger `ParserTooComplex` or latency spikes.

- The structured SQL result span uses `GrammarVerifier::verify_string_under_partition` in the native Qwen tokenizer property tests in `portia-sql`. Run the release profile to verify the mask latency budget.

## Verification

Use the physical checkpoint snapshot for deployed-mask comparisons. Record its identity and whether the check used canonical forcing, disabled forcing or an explicit token partition. Tokenizer-only verification requires no model weights.

```bash
nix-shell --run "CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p lark-bpe-proptest"
```
