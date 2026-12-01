# `portia-tensor-vm` — Tensor-register VM

This crate compiles tokenizer byte pieces and a `TensorVmConfig` into the fixed
tables consumed by `ReferenceTensorVm` and the Python `TorchTensorVm`.
The in-weight backend lowers native head payloads through safetensors-surgeon. The crate remains independent of weight solvers and the lab CLI.

- `src/lib.rs`: public configuration, manifest types, and `TensorVmError`.
- `src/lexer/`: `mod.rs` defines token rows; `vocabulary.rs` uses the validated effective checkpoint tokenizer (including the sibling decoder) to decode tokenizer
  JSON and builds example vocabularies; `compile.rs` maps bytes to micro-ops and emission rows.
- `src/alu/`: `mod.rs` owns shared lane state, stack RAM, and dispatch;
  `base1000.rs` owns fixed-point operations and formatting. `arith_guards.rs`, `arithmetic.rs`, and
  `symbolic.rs` execute lexical/unit/percentage pre-guards and the arithmetic and Boolean/Dyck/sort instructions.
- `src/automaton/`: `mod.rs` defines the table schema and constraint constants;
  `mask_and_rescue.rs` evaluates state-exact `[vocab_size]` masks and EOS-rescue drains.
  `layout_and_kw.rs` compiles layout and keyword profiles; `structure_and_turn.rs`
  and `prompt_latch.rs` define byte transitions. `tables.rs` assembles the bundle's Mealy tables.
- `src/in_weight/` lowers categorical address and value ports into native Qwen3.5 DeltaNet head weights. The stock Hugging Face oracle in `tests/stock_qwen35.rs` measures recurrent state drift and disarmed logits after 1,000 hold tokens.
- `src/in_weight/ifeval/` minimizes the reachable turn and prompt-latch transitions for
  comma, ASCII case and postscript requests. The layout and auxiliary tables track assistant word,
  sentence and postscript counts for premature-stop suppression. Raw numerical prompts set
  monotone word/sentence minima through the reference lexer, number capture and unit-binding transition.
  The backend lowers the resulting machine to delayed native DeltaNet states, SwiGLU
  transitions and vocabulary penalties on a physically verified FP32 lexical bus. When cue and
  header automata admit reset-or-hold writes, an exhaustive reachable-product comparison proves
  equivalence to three persistent DeltaNet stages. The stock CPU gate covers 1,024 tokens. Other
  finite tables use one native prefix step per linear layer. A horizon-aware quotient merges
  states that agree on every physically available suffix. Binary state wires and disjoint
  SwiGLU selectors index the resulting transition table. The receipt records the strategy,
  physical dtype and supported sequence length. Unsupported prompt-rule
  transitions, incompatible residual ports and larger declared contexts fail during export.
  `tests/stock_ifeval.rs` compares raw-prompt reference masks with stock Hugging Face generation.
  The native English instruction vocabulary consists of the reference latches
  `NoComma`, `LowercaseEnglish`, `UppercaseEnglish`, `Postscript`, `PostscriptPps`,
  `CmpGe`, `CmpGt`, `UnitWord`, and `UnitSentence`. A word minimum requires a
  comparison cue (such as “at least” or “more than”). A sentence unit also binds
  a bare number. The reference integer lexer accepts positive decimal numbers
  across BPE boundaries and its registered English number words. The unit
  binds within three prompt words of the number. Decimal accumulation saturates
  at 99,999. A lower bound beyond the remaining physical context keeps EOS
  blocked. Neutral text follows ordinary table transitions. A reachable
  instruction outside this set rejects the entire program during export and
  reports its rule name, prompt state and token ID.
  For a postscript correction, the compiler resolves the reference prefix row
  against the physical vocabulary. The calibrated source has a constant raw
  vocabulary ranking. A verified EOS-first source activates the native drain
  and checks each sampled BPE token before advancing. A continue-first source
  uses ordinary constrained decoding. The CPU gate checks both raw rankings
  and complete stock generation of the correction and EOS.
- `src/bundle.rs`: compile, serialize, and verify the manifest and safetensors payload.
- `src/vm/`: `mod.rs` executes batched reference steps; `decode_guards.rs` builds
  decode masks, EOS-rescue drains, and residual/logit writes; `prompt_capture.rs`
  and `prompt_rules.rs` update prompt word/letter captures and rule-latch hits.

Token IDs, class order, tensor names/shapes, and serialized bytes are part of the
Rust/Python contract. Preserve the compiler's `tensor_vm` re-export for callers.
Run `cargo test -p portia-tensor-vm` in the project nix-shell. The integration suite
keeps its independent oracles in `tests/suite/`. Keep the fixture exporters at
the integration test root: `scripts/tests/tensor_vm/` invokes them by exact name.
`tests/compile_budget.rs` runs the timed 65k-token builds apart from the property tests.

`in_weight::RamHeadWeights` builds the shared current-only convolution and zero-decay recurrent payload used by the register VM and PinIntent. Each clipboard obligation has an independent key-head group and equal-norm active/silent codewords. The native port verifier streams every embedding row, checks the receiver RMSNorm gain, and requires inactive upstream residual writers for deeper receivers. Normal export applies these checks to both source and staged weights.

`TensorVmBundle::export_qwen35_decimal` in `src/in_weight/decimal/` binds the current checkpoint vocabulary and a calibrated orthogonal residual port map before writing ordinary Hugging Face weights. The shared `in_weight/ports.rs` verifier streams the source FP32 weights to verify all lexical and constant embedding coordinates, the digit/space/sign unembedding and EOS margin, the native residual writers, and the norm scales before publishing. Untied FP32 calibrated checkpoints are the supported target. Unprepared weights and altered source ports fail closed. Set `PORTIA_DECIMAL_DIAGNOSTIC_DIR` in the stock-model tests to record the separate BF16 inference result.

- `DecimalProgram::IntegerAlu` supports compact unsigned decimal input operands of one or two digit tokens, signed subtraction, addition, multiplication and integral quotients. Native GQA query-output sigmoids compare trial digits. SwiGLU slots subtract the corresponding multiple of the divisor at each place.
- `DecimalProgram::DigitSerialDivision` reuses one native parity accumulator and an invalid-prefix latch for all sampled quotient positions. Since 10² is congruent to 1 modulo 99, two signed sums reconstruct the next remainder using 1 and 10 as alternating decimal place coefficients. An invalid sampled digit sets the latch until the next expression. The positional history and lexical gates still scale with the requested input width. The signed lanes share an initialized ballast whose squared norm matches the whole register at stock FP32 precision. The CPU oracle covers seven-digit dividends and nonzero single-digit divisors, including spaced infix operators. Both programs require separate positive-leading space and digit output tokens. Host generation retains control on unsupported and nonintegral inputs.
- `tests/stock_qwen35.rs` uses the bundled checkpoint tokenizer on raw expressions, compares stock HF generation to the reference VM token sequence, checks disarmed logits, inspects a native division carry, and tests wrong-digit feedback. These fixtures measure synthetic checkpoint correctness. Applying their residual coordinates to a pretrained checkpoint requires a separately witnessed port mapping.
