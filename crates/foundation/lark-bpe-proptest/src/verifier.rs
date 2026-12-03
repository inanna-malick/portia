use crate::tokenizer::{is_eos_token, is_ordinary_payload_token};
use crate::*;
use llguidance::{
    api::{GrammarInit, TopLevelGrammar},
    earley::{lexerspec::LexerSpec, Grammar, SlicedBiasComputer},
    Logger, ParserFactory, TokenParser,
};
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

type Result<T> = std::result::Result<T, GrammarHarnessError>;
pub(super) struct TraceContext {
    pub phase: &'static str,
    pub locus: Option<(usize, u32)>,
}

pub(super) fn guard_trace<T>(
    operation: &'static str,
    run: impl FnOnce(&mut TraceContext) -> Result<T>,
) -> Result<T> {
    let mut context = TraceContext {
        phase: "start_without_prompt",
        locus: None,
    };
    let cause = match catch_unwind(AssertUnwindSafe(|| run(&mut context))) {
        Ok(Err(GrammarHarnessError::InvalidGrammar(cause))) => cause,
        Ok(result) => return result,
        Err(panic) => llguidance::panic_utils::mk_panic_error(&panic),
    };
    let location = context.locus.map_or_else(String::new, |(step, token)| {
        format!(", step {step}, token {token}")
    });
    Err(invalid(format!(
        "{operation} {}{location}: {cause}",
        context.phase
    )))
}
fn invalid(error: impl std::fmt::Display) -> GrammarHarnessError {
    GrammarHarnessError::InvalidGrammar(error.to_string())
}
fn lexer_fuel_delta(before: usize, after: usize) -> u64 {
    after.wrapping_sub(before) as u64
}
fn strict_schema(schema_value: &serde_json::Value) -> Result<()> {
    match schema_value {
        serde_json::Value::Object(map) => {
            if map
                .get("x-guidance")
                .and_then(|options| options.get("lenient"))
                .and_then(|lenient| lenient.as_bool())
                == Some(true)
            {
                return Err(invalid("x-guidance.lenient=true is not permitted"));
            }
            for child in map.values() {
                strict_schema(child)?;
            }
        }
        serde_json::Value::Array(items) => {
            for child in items {
                strict_schema(child)?;
            }
        }
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_) => {}
    }
    Ok(())
}
pub(super) fn check_parser(parser: &TokenParser) -> Result<()> {
    if let Some(err) = parser.parser.get_error() {
        return Err(invalid(err.message()));
    }
    if !parser.stop_reason().is_ok() {
        return Err(invalid(parser.stop_reason()));
    }
    Ok(())
}

pub(super) fn consume_allowed(
    parser: &mut TokenParser,
    token_id: u32,
    step_index: usize,
    phase: &mut &'static str,
) -> Result<Option<TraceVerdict>> {
    if !parser.stopped() {
        *phase = "consume_token";
        if parser.consume_token(token_id).map_err(invalid)? != 0 {
            return Err(invalid("unexpected backtracking"));
        }
        *phase = "check_stop";
        parser.check_stop().map_err(invalid)?;
    }
    *phase = "check completion";
    let incomplete = is_eos_token(parser.token_env.tok_trie(), token_id) && !parser.is_accepting();
    check_parser(parser)?;
    Ok(incomplete.then_some(TraceVerdict::IncompleteAtEnd {
        steps: step_index + 1,
    }))
}
#[derive(Default)]
struct Stats {
    calls: usize,
    max: u64,
    total: u64,
    max_step_items: usize,
    peak_item_locus: Option<(usize, u32)>,
    max_lexer_cost: u64,
}
struct Trace {
    verdict: TraceVerdict,
    stats: Stats,
}

#[derive(Clone, Copy)]
struct ItemCeiling<'a> {
    mode: &'static str,
    input: &'a str,
    max_allowed_items: usize,
}

fn parser_init(grammar: &Grammar, lexer: &LexerSpec, no_forcing: bool) -> GrammarInit {
    let mut lexer = lexer.clone();
    lexer.no_forcing = no_forcing;
    GrammarInit::Internal(grammar.clone(), lexer)
}

impl GrammarVerifier {
    /// Compile both production and tokenization-invariance modes eagerly.
    pub fn new(harness: TokenizerHarness, grammar: GrammarUnderTest) -> Result<Self> {
        Self::with_limits(harness, grammar, llguidance::api::ParserLimits::default())
    }

    /// Compile against the supplied native limits. Both forcing modes inherit
    /// these limits, including when a verification adds a tighter item budget.
    pub fn with_limits(
        harness: TokenizerHarness,
        grammar: GrammarUnderTest,
        limits: llguidance::api::ParserLimits,
    ) -> Result<Self> {
        catch_unwind(AssertUnwindSafe(|| {
            let top_level = match &grammar {
                GrammarUnderTest::Lark(source) => TopLevelGrammar::from_lark(source.clone()),
                GrammarUnderTest::Regex(pattern) => {
                    let trailing_backslashes = pattern
                        .bytes()
                        .rev()
                        .take_while(|&byte| byte == b'\\')
                        .count();
                    if trailing_backslashes % 2 == 1 {
                        return Err(invalid("unescaped trailing backslash in regex"));
                    }
                    TopLevelGrammar::from_regex(pattern)
                }
                GrammarUnderTest::JsonSchema(schema_value) => {
                    strict_schema(schema_value)?;
                    TopLevelGrammar::from_json_schema(schema_value.clone())
                }
            };
            let mut slices = SlicedBiasComputer::general_slices();
            if let GrammarUnderTest::Lark(source) = &grammar {
                slices.extend(source.lines().filter_map(|line| {
                    line.strip_prefix("// llguidance-slice: ").map(str::to_owned)
                }));
            }
            let mut factory = ParserFactory::new(harness.tok_env(), Default::default(), &slices)
                .map_err(invalid)?;
            factory.quiet();
            *factory.limits_mut() = limits;
            let (grammar_ir, lexer) = GrammarInit::Serialized(top_level)
                .to_internal(Some(harness.tok_env().clone()), factory.limits().clone())
                .map_err(invalid)?;
            let canonical = factory
                .create_parser_from_init_default(parser_init(&grammar_ir, &lexer, false))
                .map_err(invalid)?;
            let unforced = factory
                .create_parser_from_init_default(parser_init(&grammar_ir, &lexer, true))
                .map_err(invalid)?;
            Ok(Self {
                harness,
                grammar,
                factory,
                grammar_ir,
                lexer,
                canonical,
                unforced,
            })
        }))
        .map_err(|_| invalid("grammar compilation panicked"))?
    }
    /// Tokenizer used by both verification modes.
    #[must_use]
    pub const fn harness(&self) -> &TokenizerHarness {
        &self.harness
    }
    /// Original grammar specification.
    #[must_use]
    pub const fn grammar(&self) -> &GrammarUnderTest {
        &self.grammar
    }

    pub(super) fn started_canonical_parser(&self) -> TokenParser {
        let mut parser = self.canonical.deep_clone();
        parser.start_without_prompt();
        parser
    }

    #[cfg(test)]
    pub(super) fn with_step_max_items_for_test(mut self, step_max_items: usize) -> Self {
        let mut limits = self.factory.limits().clone();
        limits.step_max_items = step_max_items;
        self.canonical = self
            .factory
            .create_parser_from_init_ext(
                parser_init(&self.grammar_ir, &self.lexer, false),
                Logger::new(0, 0),
                self.canonical.inference_caps.clone(),
                limits,
            )
            .expect("test parser init");
        self
    }

    pub(crate) fn greedy_tokens_checked(&self, text: &str) -> Result<Vec<u32>> {
        self.greedy_tokens(text)
    }

    fn trace(
        &self,
        tokens: &[u32],
        canonical: bool,
        duration: &mut impl FnMut(u64) -> u64,
    ) -> Result<Trace> {
        let parser = if canonical {
            self.canonical.deep_clone()
        } else {
            self.unforced.deep_clone()
        };
        self.trace_parser(parser, tokens, None, duration, &mut |_| {})
    }

    fn trace_parser(
        &self,
        mut parser: TokenParser,
        tokens: &[u32],
        ceiling: Option<ItemCeiling<'_>>,
        duration: &mut impl FnMut(u64) -> u64,
        observe: &mut impl FnMut(TokenMaskStep<'_>),
    ) -> Result<Trace> {
        let operation = ceiling.map_or("grammar trace", |limit| limit.mode);
        guard_trace(operation, |context| {
            parser.start_without_prompt();
            let trie = self.harness.tok_env().tok_trie();
            let mut stats = Stats::default();
            let mut ended = false;
            for (step_index, &token_id) in tokens.iter().enumerate() {
                context.locus = Some((step_index, token_id));
                context.phase = "check stopped state";
                let rejected = || TraceVerdict::MaskRejectedAtStep {
                    step_index,
                    token_id,
                    token_bytes: if (token_id as usize) < trie.vocab_size() {
                        trie.token(token_id).to_vec()
                    } else {
                        Vec::new()
                    },
                };
                if ended || parser.stopped() {
                    if !ended && is_eos_token(trie, token_id) {
                        if let Some(verdict) =
                            consume_allowed(&mut parser, token_id, step_index, &mut context.phase)?
                        {
                            return Ok(Trace { verdict, stats });
                        }
                        ended = true;
                        continue;
                    }
                    return Ok(Trace {
                        verdict: rejected(),
                        stats,
                    });
                }
                context.phase = "compute_mask";
                let before = parser.parser_stats().clone();
                let fuel_before = parser.parser.lexer_stats().total_fuel_spent;
                let start = Instant::now();
                let mask = parser.compute_mask();
                let elapsed = start.elapsed();
                let fuel_after = parser.parser.lexer_stats().total_fuel_spent;
                let elapsed_micros = duration(elapsed.as_micros().min(u64::MAX as u128) as u64);
                let step = parser.parser_stats().delta(&before);
                let bias = parser.last_step_stats();
                let items = step.all_items.max(bias.all_items);
                if stats.peak_item_locus.is_none() || items > stats.max_step_items {
                    stats.peak_item_locus = Some((step_index, token_id));
                    stats.max_step_items = items;
                }
                let lexer_fuel = lexer_fuel_delta(fuel_before, fuel_after);
                stats.max_lexer_cost = stats.max_lexer_cost.max(lexer_fuel);
                if let Some(ItemCeiling {
                    mode,
                    input,
                    max_allowed_items,
                }) = ceiling
                {
                    if items > max_allowed_items {
                        return Err(GrammarHarnessError::StepItemCeilingExceeded {
                            mode,
                            input: input.to_owned(),
                            step_index,
                            token_id,
                            actual_items: items,
                            max_allowed_items,
                        });
                    }
                }
                if let Some(err) = parser.parser.get_error() {
                    return Err(invalid(err.message()));
                }
                let mask = mask.map_err(invalid)?;
                observe(TokenMaskStep {
                    index: step_index, token_id, elapsed_micros, earley_items: items,
                    lexer_fuel, words: mask.as_slice(),
                });
                stats.calls += 1;
                stats.max = stats.max.max(elapsed_micros);
                stats.total = stats.total.saturating_add(elapsed_micros);
                if token_id as usize >= trie.vocab_size() || !mask.is_allowed(token_id) {
                    return Ok(Trace {
                        verdict: rejected(),
                        stats,
                    });
                }
                if let Some(verdict) =
                    consume_allowed(&mut parser, token_id, step_index, &mut context.phase)?
                {
                    return Ok(Trace { verdict, stats });
                }
                ended = is_eos_token(trie, token_id);
            }
            context.phase = "is_accepting";
            let accepted = parser.is_accepting();
            if let Some(err) = parser.parser.get_error() {
                return Err(invalid(err.message()));
            }
            let verdict = if accepted {
                TraceVerdict::Accepted {
                    steps: stats.calls,
                    max_step_micros: stats.max,
                    total_micros: stats.total,
                    max_step_items: stats.max_step_items,
                    peak_item_locus: stats.peak_item_locus,
                    max_lexer_cost: stats.max_lexer_cost,
                }
            } else {
                TraceVerdict::IncompleteAtEnd {
                    steps: tokens.len(),
                }
            };
            Ok(Trace { verdict, stats })
        })
    }
    fn check_partition(&self, text: &str, tokens: &[u32]) -> Result<()> {
        let trie = self.harness.tok_env().tok_trie();
        let mut bytes = Vec::new();
        for &token_id in tokens {
            if !is_ordinary_payload_token(trie, token_id) {
                return Err(GrammarHarnessError::PartitionBytesMismatch);
            }
            bytes.extend_from_slice(trie.token(token_id));
        }
        if bytes != text.as_bytes() {
            return Err(GrammarHarnessError::PartitionBytesMismatch);
        }
        Ok(())
    }
    fn greedy_tokens(&self, text: &str) -> Result<Vec<u32>> {
        let tokens =
            catch_unwind(AssertUnwindSafe(|| self.harness.tokenize_str(text))).map_err(|_| {
                GrammarHarnessError::TokenizerInit("tokenizer encoding panicked".into())
            })?;
        self.check_partition(text, &tokens)?;
        Ok(tokens)
    }
    /// Verify arbitrary token splits with native forcing disabled. One final EOS is optional.
    pub fn verify_token_sequence(&self, tokens: &[u32]) -> Result<TraceVerdict> {
        Ok(self
            .trace(tokens, false, &mut |elapsed_micros| elapsed_micros)?
            .verdict)
    }
    /// Verify explicit tokens with production canonical forcing enabled.
    pub fn verify_token_sequence_canonical(&self, tokens: &[u32]) -> Result<TraceVerdict> {
        Ok(self
            .trace(tokens, true, &mut |elapsed_micros| elapsed_micros)?
            .verdict)
    }
    /// Verify native greedy encoding, exact payload bytes, and production masks.
    pub fn verify_string_greedy(&self, text: &str) -> Result<TraceVerdict> {
        self.verify_token_sequence_canonical(&self.greedy_tokens(text)?)
    }
    /// Observe each native mask before consuming the greedy checkpoint token.
    /// Observer time is excluded from the measured compute_mask latency.
    pub fn verify_string_greedy_with_masks(
        &self,
        text: &str,
        mut observe: impl FnMut(TokenMaskStep<'_>),
    ) -> Result<TraceVerdict> {
        self.verify_token_sequence_canonical_with_masks(&self.greedy_tokens(text)?, &mut observe)
    }

    /// Observe the production mask on the exact recorded checkpoint token partition.
    pub fn verify_token_sequence_canonical_with_masks(
        &self,
        tokens: &[u32],
        mut observe: impl FnMut(TokenMaskStep<'_>),
    ) -> Result<TraceVerdict> {
        Ok(self.trace_parser(
            self.canonical.deep_clone(), tokens, None, &mut |micros| micros, &mut observe,
        )?.verdict)
    }
    /// Check greedy tokens in both forcing modes, even on rejection. On agreement, return the
    /// canonical verdict and its telemetry. Both modes must meet the inclusive ceiling.
    pub fn verify_str_with_item_ceiling(
        &self,
        text: &str,
        max_allowed_items: usize,
    ) -> Result<TraceVerdict> {
        let mut limits = self.factory.limits().clone();
        limits.step_max_items = limits.step_max_items.min(max_allowed_items);
        let tokens = self.greedy_tokens(text)?;
        let bounded = |no_forcing| -> Result<TraceVerdict> {
            let mode = if no_forcing {
                "forcing-disabled"
            } else {
                "canonical-forcing"
            };
            let parser = self
                .factory
                .create_parser_from_init_ext(
                    parser_init(&self.grammar_ir, &self.lexer, no_forcing),
                    Logger::new(0, 0),
                    self.canonical.inference_caps.clone(),
                    limits.clone(),
                )
                .map_err(|err| invalid(format!("{mode}: {err}")))?;
            Ok(self
                .trace_parser(
                    parser,
                    &tokens,
                    Some(ItemCeiling {
                        mode,
                        input: text,
                        max_allowed_items,
                    }),
                    &mut |micros| micros,
                    &mut |_| {},
                )?
                .verdict)
        };
        let canonical = bounded(false)?;
        let unforced = bounded(true)?;
        if canonical.is_accepted() != unforced.is_accepted() {
            return Err(invalid(format!(
                "{text:?}: canonical-forcing: {canonical:?}; forcing-disabled: {unforced:?}"
            )));
        }
        Ok(canonical)
    }
    /// Verify an exact payload partition with native token forcing disabled.
    pub fn verify_string_under_partition(
        &self,
        text: &str,
        token_partition: &[u32],
    ) -> Result<TraceVerdict> {
        self.check_partition(text, token_partition)?;
        self.verify_token_sequence(token_partition)
    }
    /// Audit canonical traces. Budgets apply to accepted positive cases only.
    pub fn verify_batch_suite(&self, suite: &GrammarAuditSuite) -> Result<SuiteAuditReceipt> {
        self.batch(suite, &mut |elapsed_micros| elapsed_micros)
    }
    fn batch(
        &self,
        suite: &GrammarAuditSuite,
        duration: &mut impl FnMut(u64) -> u64,
    ) -> Result<SuiteAuditReceipt> {
        if suite.grammar != self.grammar {
            return Err(invalid("suite.grammar does not match verifier.grammar"));
        }
        let mut receipt = SuiteAuditReceipt {
            name: suite.name.clone(),
            accepted_verified: 0,
            rejected_verified: 0,
            total_mask_steps: 0,
            worst_step_micros: 0,
        };
        for (inputs, positive) in [(&suite.must_accept, true), (&suite.must_reject, false)] {
            for input in inputs {
                let trace = self.trace(&self.greedy_tokens(input)?, true, duration)?;
                receipt.total_mask_steps += trace.stats.calls;
                receipt.worst_step_micros = receipt.worst_step_micros.max(trace.stats.max);
                if positive {
                    if !trace.verdict.is_accepted() {
                        return Err(GrammarHarnessError::UnexpectedRejection {
                            input: input.clone(),
                            verdict: trace.verdict,
                        });
                    }
                    if trace.stats.max > suite.max_step_micros_budget {
                        return Err(GrammarHarnessError::StepLatencyExceeded {
                            input: input.clone(),
                            actual_micros: trace.stats.max,
                            budget_micros: suite.max_step_micros_budget,
                        });
                    }
                    receipt.accepted_verified += 1;
                } else {
                    if trace.verdict.is_accepted() {
                        return Err(GrammarHarnessError::UnexpectedAcceptance {
                            input: input.clone(),
                        });
                    }
                    receipt.rejected_verified += 1;
                }
            }
        }
        Ok(receipt)
    }
    #[cfg(test)]
    fn verify_batch_suite_with_timer<F: FnMut() -> u64>(
        &self,
        suite: &GrammarAuditSuite,
        mut timer: F,
    ) -> Result<SuiteAuditReceipt> {
        self.batch(suite, &mut |_| timer())
    }
}

#[cfg(test)]
#[test]
fn trace_panic_reports_phase_cause_and_current_token() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap();
    let verifier = GrammarVerifier::new(tokenizer, GrammarUnderTest::Regex("ab".into())).unwrap();
    let mut started = verifier.canonical.deep_clone();
    started.start_without_prompt();
    let result = verifier.trace_parser(started, &[], None, &mut |_| 0, &mut |_| {});
    assert!(
        matches!(result, Err(GrammarHarnessError::InvalidGrammar(message))
        if message.contains("start_without_prompt: panic:") && message.contains("self.is_fresh"))
    );
    let mut step = 0;
    let result = verifier.trace(&[97, 98], false, &mut |_| {
        step += 1;
        assert_ne!(step, 2, "mask timing probe");
        0
    });
    assert!(
        matches!(result, Err(GrammarHarnessError::InvalidGrammar(message))
        if message.contains("compute_mask, step 1, token 98") && message.contains("mask timing probe"))
    );
}

#[cfg(test)]
#[test]
fn post_eos_token_rejection_does_not_measure_another_mask() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap();
    let eos = tokenizer.tok_env().eos_token();
    let verifier = GrammarVerifier::new(tokenizer, GrammarUnderTest::Regex("a*".into())).unwrap();
    for canonical in [true, false] {
        let trace = verifier.trace(&[eos, eos], canonical, &mut |_| 7).unwrap();
        assert!(matches!(
            trace.verdict,
            TraceVerdict::MaskRejectedAtStep { step_index: 1, .. }
        ));
        assert_eq!((trace.stats.calls, trace.stats.total), (1, 7));
    }
}

#[cfg(test)]
#[test]
fn automatic_stop_does_not_time_a_synthetic_eos_mask() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap();
    let eos = tokenizer.tok_env().eos_token();
    let verifier =
        GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark("start: \"a\"".into())).unwrap();
    for canonical in [false, true] {
        for suffix in [u32::from(b'b'), eos] {
            let trace = verifier
                .trace(&[u32::from(b'a'), suffix], canonical, &mut |_| 7)
                .unwrap();
            assert_eq!(trace.verdict.is_accepted(), suffix == eos);
            assert_eq!((trace.stats.calls, trace.stats.total), (1, 7));
        }
    }
}

#[cfg(test)]
#[test]
fn single_mask_fuel_delta_survives_counter_rollover() {
    assert_eq!(lexer_fuel_delta(usize::MAX - 1, 1), 3);
}

#[cfg(test)]
#[test]
fn singleton_forced_mask_reports_live_lexer_fuel() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap();
    let verifier = GrammarVerifier::new(
        tokenizer,
        GrammarUnderTest::Lark("start: prefix (\"x\" | \"y\")\nprefix[capture]: \"abcdef\"".into()),
    )
    .unwrap();
    let mut parser = verifier.canonical.deep_clone();
    parser.start_without_prompt();
    let before = parser.parser.lexer_stats().total_fuel_spent;
    let mask = parser.compute_mask().unwrap();
    assert!(mask.is_allowed(u32::from(b'a')));
    assert_eq!(mask.num_set(), 1);
    assert_eq!(parser.last_step_stats().lexer_cost, 0);
    let fuel = parser
        .parser
        .lexer_stats()
        .total_fuel_spent
        .wrapping_sub(before);
    assert!(fuel > 0);
    let trace = verifier
        .trace(&[u32::from(b'a')], true, &mut |_| 0)
        .unwrap();
    assert_eq!(trace.stats.max_lexer_cost, fuel as u64);
}

#[cfg(test)]
#[test]
fn forced_multi_lexeme_prefix_counts_even_on_a_rejected_token() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap();
    let verifier = GrammarVerifier::new(
        tokenizer,
        GrammarUnderTest::Lark(
            "start: first first first first (\"x\" | \"y\")\nfirst[capture]: \"a\" \"b\"".into(),
        ),
    )
    .unwrap();
    let mut parser = verifier.started_canonical_parser();
    let mask = parser.compute_mask().unwrap();
    assert!(mask.is_allowed(u32::from(b'a')));
    assert_eq!(parser.last_step_stats().all_items, 0);
    for (input, token) in [("ababababx", b'a'), ("z", b'z')] {
        assert!(matches!(verifier.verify_str_with_item_ceiling(input, 1),
            Err(GrammarHarnessError::StepItemCeilingExceeded {mode: "canonical-forcing", step_index: 0, token_id, actual_items, ..})
            if token_id == u32::from(token) && actual_items > 1));
    }
}

#[cfg(test)]
#[test]
fn forcing_disabled_can_exceed_the_canonical_item_peak() {
    let tokenizer =
        TokenizerHarness::synthetic_byte_bpe(&[b"babab".to_vec(), b"bababba".to_vec()], b"EOS")
            .unwrap();
    let tokens = tokenizer.tokenize_str("az");
    let verifier = GrammarVerifier::new(
        tokenizer,
        GrammarUnderTest::Lark(
            "start: a b a b a tail\ntail: (a | b b)+\na[capture]: \"a\"\nb[capture]: \"b\"".into(),
        ),
    )
    .unwrap();
    let ceiling = verifier
        .trace(&tokens, true, &mut |_| 0)
        .unwrap()
        .stats
        .max_step_items;
    assert!(
        matches!(verifier.verify_str_with_item_ceiling("az", ceiling),
        Err(GrammarHarnessError::StepItemCeilingExceeded {mode: "forcing-disabled", step_index: 1, token_id, actual_items, ..})
        if token_id == u32::from(b'z') && actual_items > ceiling)
    );
}

#[cfg(test)]
#[test]
fn deterministic_timing() {
    let grammar = GrammarUnderTest::Regex("a+".into());
    let verifier = GrammarVerifier::new(
        TokenizerHarness::synthetic_byte_bpe(&[], b"EOS").unwrap(),
        grammar.clone(),
    )
    .unwrap();
    let mut suite = GrammarAuditSuite {
        name: "timing".into(),
        grammar,
        must_accept: vec!["aaa".into()],
        must_reject: vec!["b".into()],
        max_step_micros_budget: 100,
    };
    let mut ticks = [15, 250, 40].into_iter();
    assert!(matches!(
        verifier.verify_batch_suite_with_timer(&suite, || ticks.next().unwrap()),
        Err(GrammarHarnessError::StepLatencyExceeded {
            actual_micros: 250,
            budget_micros: 100,
            ..
        })
    ));
    suite.max_step_micros_budget = 300;
    let mut ticks = [15, 250, 40, 290].into_iter();
    let receipt = verifier
        .verify_batch_suite_with_timer(&suite, || ticks.next().unwrap())
        .unwrap();
    assert_eq!(
        (receipt.total_mask_steps, receipt.worst_step_micros),
        (4, 290)
    );
    assert_eq!(
        (receipt.accepted_verified, receipt.rejected_verified),
        (1, 1)
    );
}
