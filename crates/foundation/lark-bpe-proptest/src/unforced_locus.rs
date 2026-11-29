//! `FirstUnforcedLocus` — `Ker/Coker` quotient locus detector over `llguidance`
//! `TokenParser::compute_ff_tokens()` and Shannon-entropy-weighted chain-rule KL (`\overline{KL}_H`).
//!
//! Under constrained decoding (`Lark` / `JsonSchema` / `Regex`), deterministic syntax tokens
//! (`|Allowed| == 1`, fast-forwarded via `compute_ff_tokens()`) carry zero semantic entropy
//! (`H(P_t) = 0`, `Ker`) while unforced branch cursors (`B_choice`, `|Allowed| >= 2`) carry
//! genuine semantic decisions (`Coker`). [`FirstUnforcedLocus`] pinpoints the exact semantic
//! fork between passing and failing token trajectories without raw `arr[i]` syntax-offset bugs,
//! and [`shannon_entropy_weighted_kl_from_logits`] / [`shannon_entropy_weighted_kl_from_probs`]
//! compute `\overline{KL}_H = (Σ_t H(P_t) KL(P_t || Q_t)) / (Σ_t H(P_t))` immune to `H ~ 0`
//! syntax-token dilution.

use crate::tokenizer::is_eos_token;
use crate::verifier::{check_parser, consume_allowed, guard_trace, TraceContext};
use crate::{GrammarHarnessError, GrammarVerifier, TraceVerdict};
use llguidance::TokenParser;
use serde::{Deserialize, Serialize};

const ENTROPY_ACTIVE_EPS: f64 = 1e-12;
const PROB_ZERO_EPS: f64 = 1e-30;

/// Classification of a single token step along a grammar-constrained stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenLocusKind {
    /// Deterministic syntax glue (`|Allowed| <= 1` or fast-forwarded by `compute_ff_tokens()`).
    ForcedSyntax,
    /// Genuine semantic branch cursor (`B_choice`: `compute_ff_tokens()` empty and `|Allowed| >= 2`).
    UnforcedChoice,
}

/// Per-step grammar cursor metadata produced by [`GrammarVerifier::classify_unforced_trace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenStepLocus {
    pub step_index: usize,
    pub byte_offset: usize,
    pub token_id: u32,
    pub kind: TokenLocusKind,
    pub allowed_token_count: usize,
    pub ff_tokens: Vec<u32>,
}

/// Complete `Ker` (`forced_indices`) vs. `Coker` (`choice_indices` = `B_choice`) partition of a token trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnforcedTracePartition {
    pub steps: Vec<TokenStepLocus>,
    /// Step indices `t` where `steps[t].kind == TokenLocusKind::UnforcedChoice` (`B_choice`).
    pub choice_indices: Vec<usize>,
    /// Step indices `t` where `steps[t].kind == TokenLocusKind::ForcedSyntax` (`Ker`).
    pub forced_indices: Vec<usize>,
}

/// `Ker/Coker` quotient divergence descriptor returned by [`GrammarVerifier::first_unforced_divergence`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstUnforcedLocus {
    /// Token cursor index of the causal unforced semantic fork (`B_choice`).
    pub locus_index: usize,
    /// Raw token-stream Longest Common Prefix (`first_diff(pass_ids, fail_ids)`).
    pub raw_divergence_index: usize,
    /// Zero-based ordinal rank of `locus_index` among unforced choices (`B_choice`).
    pub choice_ordinal: usize,
    /// Decoded payload byte offset immediately preceding `locus_index`.
    pub byte_offset: usize,
    /// Token chosen by `pass_ids` at `locus_index` (`None` if `pass_ids` ended at `locus_index`).
    pub pass_token_id: Option<u32>,
    /// Token chosen by `fail_ids` at `locus_index` (`None` if `fail_ids` ended at `locus_index`).
    pub fail_token_id: Option<u32>,
    /// Grammar-allowed vocabulary cardinality at `locus_index`.
    pub allowed_token_count: usize,
    /// All unforced choice step indices (`B_choice`) observed up to and including `locus_index`.
    pub prefix_choice_indices: Vec<usize>,
}

impl FirstUnforcedLocus {
    /// Detect the first unforced semantic divergence between `pass_ids` and `fail_ids` under `verifier`.
    pub fn detect(
        verifier: &GrammarVerifier,
        pass_ids: &[u32],
        fail_ids: &[u32],
    ) -> Result<Option<Self>, GrammarHarnessError> {
        verifier.first_unforced_divergence(pass_ids, fail_ids)
    }
}

/// Summary of Shannon-entropy-weighted chain-rule KL (`\overline{KL}_H`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EntropyWeightedKlSummary {
    /// `\overline{KL}_H = (Σ_t H(P_t) KL(P_t || Q_t)) / (Σ_t H(P_t))` in nats (`0.0` when `total_entropy_nats == 0.0`).
    pub weighted_kl_nats: f64,
    /// Unweighted arithmetic mean `(1 / T) Σ_t KL(P_t || Q_t)` in nats.
    pub unweighted_mean_kl_nats: f64,
    /// Total Shannon entropy `Σ_t H(P_t)` across all steps in nats.
    pub total_entropy_nats: f64,
    /// Count of steps with `H(P_t) > 1e-12` nats.
    pub active_unforced_steps: usize,
    /// Total sequence length `T`.
    pub total_steps: usize,
}

fn classify_cursor(ff_tokens: &[u32], allowed_token_count: usize) -> TokenLocusKind {
    if ff_tokens.is_empty() && allowed_token_count >= 2 {
        TokenLocusKind::UnforcedChoice
    } else {
        TokenLocusKind::ForcedSyntax
    }
}

type ReplayCursor = Result<(Vec<u32>, toktrie::SimpleVob), GrammarHarnessError>;

impl GrammarVerifier {
    fn replay_cursor(parser: &mut TokenParser, context: &mut TraceContext) -> ReplayCursor {
        context.phase = "check stopped state";
        check_parser(parser)?;
        if parser.stopped() {
            return Ok((Vec::new(), parser.token_env.tok_trie().eos_token_set()));
        }
        context.phase = "compute_ff_tokens";
        let ff_tokens = parser.compute_ff_tokens();
        check_parser(parser)?;
        context.phase = "compute_mask";
        let mask = parser
            .compute_mask()
            .map_err(|err| GrammarHarnessError::InvalidGrammar(err.to_string()))?;
        check_parser(parser)?;
        Ok((ff_tokens, mask))
    }

    fn replay_prefix(
        &self,
        tokens: &[u32],
        context: &mut TraceContext,
        mut cursor: impl FnMut(&mut TokenParser, &mut TraceContext) -> ReplayCursor,
        mut visit: impl FnMut(TokenStepLocus),
    ) -> Result<(TokenParser, bool, usize), GrammarHarnessError> {
        let mut parser = self.started_canonical_parser();
        let trie = self.harness().tok_env().tok_trie();
        let mut byte_offset = 0;
        let mut ended = false;
        for (step_index, &token_id) in tokens.iter().enumerate() {
            context.locus = Some((step_index, token_id));
            context.phase = "check ended state";
            let reject = |verdict| GrammarHarnessError::UnexpectedRejection {
                input: String::from_utf8_lossy(&trie.decode(tokens)).into_owned(),
                verdict,
            };
            let rejected = || {
                reject(TraceVerdict::MaskRejectedAtStep {
                    step_index,
                    token_id,
                    token_bytes: if (token_id as usize) < trie.vocab_size() {
                        trie.token(token_id).to_vec()
                    } else {
                        Vec::new()
                    },
                })
            };
            if ended || token_id as usize >= trie.vocab_size() {
                return Err(rejected());
            }
            let (ff_tokens, mask) = cursor(&mut parser, context)?;
            if !mask.is_allowed(token_id) {
                return Err(rejected());
            }
            if let Some(verdict) =
                consume_allowed(&mut parser, token_id, step_index, &mut context.phase)?
            {
                return Err(reject(verdict));
            }
            context.phase = "classify token";
            let allowed_token_count = mask.num_set();
            visit(TokenStepLocus {
                step_index,
                byte_offset,
                token_id,
                kind: classify_cursor(&ff_tokens, allowed_token_count),
                allowed_token_count,
                ff_tokens,
            });
            ended = is_eos_token(trie, token_id);
            if !ended {
                byte_offset += trie.decode(&[token_id]).len();
            }
        }
        Ok((parser, ended, byte_offset))
    }

    /// Classify every token position in `tokens` into [`TokenLocusKind::ForcedSyntax`] (tokens
    /// fast-forwarded via `LLMatcher::compute_ff_tokens()` or `|Allowed| == 1`) vs.
    /// [`TokenLocusKind::UnforcedChoice`] (`|Allowed| >= 2`).
    pub fn classify_unforced_trace(
        &self,
        tokens: &[u32],
    ) -> Result<UnforcedTracePartition, GrammarHarnessError> {
        guard_trace("classify_unforced_trace", |context| {
            let mut steps = Vec::with_capacity(tokens.len());
            let mut choice_indices = Vec::new();
            let mut forced_indices = Vec::new();
            self.replay_prefix(tokens, context, Self::replay_cursor, |step| {
                match step.kind {
                    TokenLocusKind::UnforcedChoice => choice_indices.push(step.step_index),
                    TokenLocusKind::ForcedSyntax => forced_indices.push(step.step_index),
                }
                steps.push(step);
            })?;

            Ok(UnforcedTracePartition {
                steps,
                choice_indices,
                forced_indices,
            })
        })
    }

    /// Tokenize `text` greedily and partition its token stream into forced syntax vs. unforced choice cursors.
    pub fn classify_string_unforced(
        &self,
        text: &str,
    ) -> Result<UnforcedTracePartition, GrammarHarnessError> {
        let tokens = self.greedy_tokens_checked(text)?;
        self.classify_unforced_trace(&tokens)
    }

    /// Pinpoint the [`FirstUnforcedLocus`] where `pass_ids` and `fail_ids` diverge under this grammar.
    ///
    /// Returns `Ok(None)` iff `pass_ids == fail_ids`. When both trajectories satisfy the grammar up
    /// to their first differing token `k_div`, `|Allowed(k_div)| >= 2` so `locus_index == k_div`.
    /// When an unconstrained `fail_ids` violates a forced syntax token inside a deterministic run,
    /// `locus_index` snaps back to the latest unforced semantic fork `<= k_div` while preserving
    /// `raw_divergence_index = k_div`.
    pub fn first_unforced_divergence(
        &self,
        pass_ids: &[u32],
        fail_ids: &[u32],
    ) -> Result<Option<FirstUnforcedLocus>, GrammarHarnessError> {
        if pass_ids == fail_ids {
            return Ok(None);
        }
        let raw_div = pass_ids
            .iter()
            .zip(fail_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();

        guard_trace("first_unforced_divergence", |context| {
            let shared_prefix = &pass_ids[..raw_div];

            let mut prefix_choices: Vec<(usize, usize, usize)> = Vec::new();
            let (mut parser, ended, byte_offset) =
                self.replay_prefix(shared_prefix, context, Self::replay_cursor, |step| {
                    if step.kind == TokenLocusKind::UnforcedChoice {
                        prefix_choices.push((
                            step.step_index,
                            step.byte_offset,
                            step.allowed_token_count,
                        ));
                    }
                })?;

            let (at_raw_kind, at_raw_allowed) = if ended {
                (TokenLocusKind::ForcedSyntax, 0usize)
            } else {
                context.locus = pass_ids
                    .get(raw_div)
                    .or_else(|| fail_ids.get(raw_div))
                    .map(|&token| (raw_div, token));
                let (ff_tokens, mask) = Self::replay_cursor(&mut parser, context)?;
                let allowed_count = mask.num_set();
                (classify_cursor(&ff_tokens, allowed_count), allowed_count)
            };

            if at_raw_kind == TokenLocusKind::UnforcedChoice {
                let choice_ordinal = prefix_choices.len();
                let mut prefix_choice_indices: Vec<usize> =
                    prefix_choices.iter().map(|&(idx, _, _)| idx).collect();
                prefix_choice_indices.push(raw_div);
                Ok(Some(FirstUnforcedLocus {
                    locus_index: raw_div,
                    raw_divergence_index: raw_div,
                    choice_ordinal,
                    byte_offset,
                    pass_token_id: pass_ids.get(raw_div).copied(),
                    fail_token_id: fail_ids.get(raw_div).copied(),
                    allowed_token_count: at_raw_allowed,
                    prefix_choice_indices,
                }))
            } else if let Some(&(last_idx, last_byte_off, last_allowed)) = prefix_choices.last() {
                let choice_ordinal = prefix_choices.len() - 1;
                let prefix_choice_indices: Vec<usize> =
                    prefix_choices.iter().map(|&(idx, _, _)| idx).collect();
                Ok(Some(FirstUnforcedLocus {
                    locus_index: last_idx,
                    raw_divergence_index: raw_div,
                    choice_ordinal,
                    byte_offset: last_byte_off,
                    pass_token_id: pass_ids.get(last_idx).copied(),
                    fail_token_id: fail_ids.get(last_idx).copied(),
                    allowed_token_count: last_allowed,
                    prefix_choice_indices,
                }))
            } else {
                Ok(Some(FirstUnforcedLocus {
                    locus_index: raw_div,
                    raw_divergence_index: raw_div,
                    choice_ordinal: 0,
                    byte_offset,
                    pass_token_id: pass_ids.get(raw_div).copied(),
                    fail_token_id: fail_ids.get(raw_div).copied(),
                    allowed_token_count: at_raw_allowed,
                    prefix_choice_indices: Vec::new(),
                }))
            }
        })
    }

    /// Tokenize `pass_text` and `fail_text` greedily and pinpoint their [`FirstUnforcedLocus`].
    pub fn first_unforced_divergence_strings(
        &self,
        pass_text: &str,
        fail_text: &str,
    ) -> Result<Option<FirstUnforcedLocus>, GrammarHarnessError> {
        let pass_ids = self.greedy_tokens_checked(pass_text)?;
        let fail_ids = self.harness().tokenize_str(fail_text);
        self.first_unforced_divergence(&pass_ids, &fail_ids)
    }
}

fn logsumexp_checked(logits: &[f64]) -> Result<f64, GrammarHarnessError> {
    if logits.is_empty() {
        return Err(GrammarHarnessError::InvalidGrammar(
            "empty logit vector in KL computation".to_string(),
        ));
    }
    let mut max_val = f64::NEG_INFINITY;
    for &z in logits {
        if z.is_nan() || z == f64::INFINITY {
            return Err(GrammarHarnessError::InvalidGrammar(format!(
                "non-finite +inf/NaN logit {z} in KL computation"
            )));
        }
        if z > max_val {
            max_val = z;
        }
    }
    if max_val == f64::NEG_INFINITY {
        return Err(GrammarHarnessError::InvalidGrammar(
            "all logits are -inf in KL computation".to_string(),
        ));
    }
    let sum_exp: f64 = logits
        .iter()
        .map(|&z| {
            if z == f64::NEG_INFINITY {
                0.0
            } else {
                (z - max_val).exp()
            }
        })
        .sum();
    Ok(max_val + sum_exp.ln())
}

/// Compute Shannon-entropy-weighted chain-rule KL `\overline{KL}_H` across per-step `(p_logits, q_logits)` pairs.
///
/// Steps where `P_t` has only 1 allowed token (`-inf` everywhere else) have `H(P_t) = 0.0` and
/// contribute exact zero weight to `\overline{KL}_H`, eliminating syntax-token dilution (`Spec 02 §1`).
pub fn shannon_entropy_weighted_kl_from_logits(
    step_logits: &[(&[f64], &[f64])],
) -> Result<EntropyWeightedKlSummary, GrammarHarnessError> {
    if step_logits.is_empty() {
        return Ok(EntropyWeightedKlSummary {
            weighted_kl_nats: 0.0,
            unweighted_mean_kl_nats: 0.0,
            total_entropy_nats: 0.0,
            active_unforced_steps: 0,
            total_steps: 0,
        });
    }

    let mut weighted_num = 0.0f64;
    let mut total_entropy = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut active_steps = 0usize;

    for (step_idx, &(p_z, q_z)) in step_logits.iter().enumerate() {
        if p_z.len() != q_z.len() {
            return Err(GrammarHarnessError::InvalidGrammar(format!(
                "step {step_idx} logit dimension mismatch: |P|={} != |Q|={}",
                p_z.len(),
                q_z.len()
            )));
        }
        let lse_p = logsumexp_checked(p_z)?;
        let lse_q = logsumexp_checked(q_z)?;

        let mut h_t = 0.0f64;
        let mut kl_t = 0.0f64;
        for (&zp, &zq) in p_z.iter().zip(q_z.iter()) {
            if zp == f64::NEG_INFINITY {
                continue;
            }
            let log_p = zp - lse_p;
            let p = log_p.exp();
            if p <= PROB_ZERO_EPS {
                continue;
            }
            if zq == f64::NEG_INFINITY {
                return Err(GrammarHarnessError::InvalidGrammar(format!(
                    "infinite KL at step {step_idx}: Q assigns -inf logit where P > 0"
                )));
            }
            let log_q = zq - lse_q;
            h_t -= p * log_p;
            kl_t += p * (log_p - log_q);
        }
        h_t = h_t.max(0.0);
        kl_t = kl_t.max(0.0);

        if h_t > ENTROPY_ACTIVE_EPS {
            active_steps += 1;
        }
        weighted_num += h_t * kl_t;
        total_entropy += h_t;
        sum_kl += kl_t;
    }

    let weighted_kl_nats = if total_entropy > ENTROPY_ACTIVE_EPS {
        weighted_num / total_entropy
    } else {
        0.0
    };
    let unweighted_mean_kl_nats = sum_kl / (step_logits.len() as f64);

    Ok(EntropyWeightedKlSummary {
        weighted_kl_nats,
        unweighted_mean_kl_nats,
        total_entropy_nats: total_entropy,
        active_unforced_steps: active_steps,
        total_steps: step_logits.len(),
    })
}

/// Compute Shannon-entropy-weighted chain-rule KL `\overline{KL}_H` across normalized per-step `(p_probs, q_probs)` pairs.
pub fn shannon_entropy_weighted_kl_from_probs(
    step_probs: &[(&[f64], &[f64])],
) -> Result<EntropyWeightedKlSummary, GrammarHarnessError> {
    if step_probs.is_empty() {
        return Ok(EntropyWeightedKlSummary {
            weighted_kl_nats: 0.0,
            unweighted_mean_kl_nats: 0.0,
            total_entropy_nats: 0.0,
            active_unforced_steps: 0,
            total_steps: 0,
        });
    }

    let mut weighted_num = 0.0f64;
    let mut total_entropy = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut active_steps = 0usize;

    for (step_idx, &(p_raw, q_raw)) in step_probs.iter().enumerate() {
        if p_raw.is_empty() || p_raw.len() != q_raw.len() {
            return Err(GrammarHarnessError::InvalidGrammar(format!(
                "step {step_idx} invalid probability slice lengths: |P|={}, |Q|={}",
                p_raw.len(),
                q_raw.len()
            )));
        }
        if p_raw.iter().any(|&x| !x.is_finite() || x < 0.0)
            || q_raw.iter().any(|&x| !x.is_finite() || x < 0.0)
        {
            return Err(GrammarHarnessError::InvalidGrammar(format!(
                "step {step_idx} contains negative or non-finite probabilities"
            )));
        }
        let sum_p: f64 = p_raw.iter().sum();
        let sum_q: f64 = q_raw.iter().sum();
        if sum_p <= 0.0 || sum_q <= 0.0 {
            return Err(GrammarHarnessError::InvalidGrammar(format!(
                "step {step_idx} probability mass must be > 0 (sum_p={sum_p}, sum_q={sum_q})"
            )));
        }

        let mut h_t = 0.0f64;
        let mut kl_t = 0.0f64;
        for (&pv, &qv) in p_raw.iter().zip(q_raw.iter()) {
            let p = pv / sum_p;
            if p <= PROB_ZERO_EPS {
                continue;
            }
            let q = qv / sum_q;
            if q <= 0.0 {
                return Err(GrammarHarnessError::InvalidGrammar(format!(
                    "infinite KL at step {step_idx}: Q == 0 where P == {p}"
                )));
            }
            let log_p = p.ln();
            let log_q = q.ln();
            h_t -= p * log_p;
            kl_t += p * (log_p - log_q);
        }
        h_t = h_t.max(0.0);
        kl_t = kl_t.max(0.0);

        if h_t > ENTROPY_ACTIVE_EPS {
            active_steps += 1;
        }
        weighted_num += h_t * kl_t;
        total_entropy += h_t;
        sum_kl += kl_t;
    }

    let weighted_kl_nats = if total_entropy > ENTROPY_ACTIVE_EPS {
        weighted_num / total_entropy
    } else {
        0.0
    };
    let unweighted_mean_kl_nats = sum_kl / (step_probs.len() as f64);

    Ok(EntropyWeightedKlSummary {
        weighted_kl_nats,
        unweighted_mean_kl_nats,
        total_entropy_nats: total_entropy,
        active_unforced_steps: active_steps,
        total_steps: step_probs.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GrammarUnderTest, TokenizerHarness};
    use proptest::prelude::*;

    #[test]
    fn replay_skips_the_active_parser_after_an_explicit_eos() {
        let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
        let eos = tok.tok_env().eos_token();
        let verifier = GrammarVerifier::new(
            tok,
            GrammarUnderTest::Lark("start: word \"!\"?\nword[stop=\"\"]: /[a-z]+/".into()),
        )
        .unwrap();
        let prefix = [u32::from(b'a'), eos];
        guard_trace("prefix", |context| {
            let (parser, ended, offset) =
                verifier.replay_prefix(&prefix, context, GrammarVerifier::replay_cursor, |_| {})?;
            assert!(ended && !parser.stopped());
            assert_eq!(offset, 1);
            Ok(())
        })
        .unwrap();
        let trailing = u32::from(b'!');
        let mut calls = 0;
        let result = guard_trace("trailing token", |context| {
            verifier
                .replay_prefix(
                    &[prefix[0], eos, trailing],
                    context,
                    |parser, context| {
                        calls += 1;
                        GrammarVerifier::replay_cursor(parser, context)
                    },
                    |_| {},
                )
                .map(|_| ())
        });
        assert!(
            matches!(result, Err(GrammarHarnessError::UnexpectedRejection { verdict: TraceVerdict::MaskRejectedAtStep { step_index: 2, token_id, .. }, .. }) if token_id == trailing)
        );
        assert_eq!(calls, 2);
    }

    #[test]
    fn replay_native_error_reports_operation_phase_and_token() {
        let verifier = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
            GrammarUnderTest::Regex("ab".into()),
        )
        .unwrap();
        let error = guard_trace("classify_unforced_trace", |context| {
            verifier
                .replay_prefix(
                    &[97, 98],
                    context,
                    |parser, context| {
                        if context.locus == Some((1, 98)) {
                            parser.enable_cancellation().cancel();
                        }
                        GrammarVerifier::replay_cursor(parser, context)
                    },
                    |_| {},
                )
                .map(|_| ())
        })
        .unwrap_err();
        assert!(matches!(error, GrammarHarnessError::InvalidGrammar(message)
            if message.contains("classify_unforced_trace check stopped state, step 1, token 98:") && message.contains("cancelled")));

        let low_budget = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
            GrammarUnderTest::Lark(
                "start: \"x\" (\"a\" r1 | \"b\")\nr1: p1 | p2 | p3 | p4\np1: \"c\"\np2: \"c\" \"d\"\np3: \"c\" \"e\"\np4: \"c\" \"f\"".into(),
            ),
        )
        .unwrap()
        .with_step_max_items_for_test(1);
        let native_err = low_budget
            .classify_unforced_trace(&[b'x'.into(), b'a'.into(), b'c'.into()])
            .unwrap_err();
        assert!(matches!(native_err, GrammarHarnessError::InvalidGrammar(message)
            if (message.contains("classify_unforced_trace compute_ff_tokens, step 0, token 120:")
                || message.contains("classify_unforced_trace compute_mask, step 0, token 120:")
                || message.contains("classify_unforced_trace compute_ff_tokens, step 1, token 97:")
                || message.contains("classify_unforced_trace compute_mask, step 1, token 97:"))
                && message.to_ascii_lowercase().contains("too many items")));
    }

    #[test]
    fn replay_panic_reports_operation_phase_and_token() {
        let verifier = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
            GrammarUnderTest::Regex("ab".into()),
        )
        .unwrap();
        let error = guard_trace("classify_unforced_trace", |context| {
            verifier
                .replay_prefix(&[97, 98], context, GrammarVerifier::replay_cursor, |step| {
                    assert_ne!(step.step_index, 1, "replay probe");
                })
                .map(|_| ())
        })
        .unwrap_err();
        assert!(
            matches!(error, GrammarHarnessError::InvalidGrammar(message) if message.contains("classify_unforced_trace classify token, step 1, token 98") && message.contains("replay probe"))
        );
    }

    #[test]
    fn unforced_locus_separates_forced_json_syntax_from_semantic_value_forks() {
        let lark = r#"
start: "{\"cmd\":\"" CMD_BODY "\"}"
CMD_BODY: /[a-z_]+/
"#;
        let tok = TokenizerHarness::synthetic_byte_bpe(
            &[b"{\"cmd\":\"".to_vec(), b"\"}".to_vec()],
            b"<eos>",
        )
        .expect("tok");
        let verifier = GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(lark.to_string()))
            .expect("verifier");

        let pass_str = r#"{"cmd":"pytest"}"#;
        let fail_str = r#"{"cmd":"pyright"}"#;

        let part = verifier
            .classify_string_unforced(pass_str)
            .expect("classify_string_unforced");
        // Token 0 is `{"cmd":"` (forced syntax), tokens 1..=6 are `p,y,t,e,s,t` (unforced choices),
        // and right after `pytest"` is closed at `"}`... note `"}` can also continue `[a-z_]` before `"`,
        // whereas token 0 `{"cmd":"` has `|Allowed| == 1` (`ForcedSyntax`)!
        assert_eq!(part.steps[0].kind, TokenLocusKind::ForcedSyntax);
        assert!(!part.steps[0].ff_tokens.is_empty());
        assert!(part.choice_indices.contains(&1));

        let locus = verifier
            .first_unforced_divergence_strings(pass_str, fail_str)
            .expect("divergence")
            .expect("distinct trajectories");
        // Shared prefix: `{"cmd":"` (step 0, forced) + `'p'` (step 1, choice #0) + `'y'` (step 2, choice #1).
        // Diverges at step 3 (`'t'` vs `'r'`), byte offset 10 (`{"cmd":"py`).
        assert_eq!(locus.locus_index, 3);
        assert_eq!(locus.raw_divergence_index, 3);
        assert_eq!(locus.choice_ordinal, 2);
        assert_eq!(locus.byte_offset, r#"{"cmd":"py"#.len());
        assert_eq!(locus.pass_token_id, Some(u32::from(b't')));
        assert_eq!(locus.fail_token_id, Some(u32::from(b'r')));
        assert!(locus.allowed_token_count >= 26);

        assert!(verifier
            .first_unforced_divergence_strings(pass_str, pass_str)
            .expect("identical")
            .is_none());
    }

    #[test]
    fn unforced_locus_snaps_back_when_unmasked_fail_breaks_forced_syntax_after_branch() {
        let lark = r#"
start: ("read" "(\"" /[a-z]/ "\")") | ("rg" "(\"" /[a-z]/ "\")")
"#;
        let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").expect("tok");
        let verifier = GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(lark.to_string()))
            .expect("verifier");

        let pass_ids = tok.tokenize_str("read(\"a\")");
        // Unmasked trajectory starts with `"read"` (`r` shared, `e` chooses `read` over `rg` at step 1),
        // then corrupts forced `'('` into `'['` at step 4!
        let fail_ids = tok.tokenize_str("read[\"a\"]");
        let locus = FirstUnforcedLocus::detect(&verifier, &pass_ids, &fail_ids)
            .expect("detect")
            .expect("diverged");
        assert_eq!(locus.raw_divergence_index, 4);
        assert_eq!(
            locus.locus_index, 1,
            "must snap back to last unforced fork ('e' vs 'g')"
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_entropy_weighted_kl_is_invariant_under_forced_syntax_padding(
            choice_logits in proptest::collection::vec(
                (
                    proptest::collection::vec(-4.0f64..4.0f64, 4..=8),
                    proptest::collection::vec(-4.0f64..4.0f64, 4..=8),
                ),
                1..=6,
            ),
            num_forced_prefix in 0usize..=16,
            num_forced_suffix in 0usize..=16,
        ) {
            let normalized_pairs: Vec<(Vec<f64>, Vec<f64>)> = choice_logits
                .into_iter()
                .map(|(p, mut q)| {
                    q.truncate(p.len());
                    while q.len() < p.len() {
                        q.push(0.0);
                    }
                    (p, q)
                })
                .collect();

            let choice_refs: Vec<(&[f64], &[f64])> = normalized_pairs
                .iter()
                .map(|(p, q)| (p.as_slice(), q.as_slice()))
                .collect();
            let base_summary =
                shannon_entropy_weighted_kl_from_logits(&choice_refs).expect("base KL_H");

            // Forced syntax token: 1 allowed token (0.0 logit), all others masked (-inf).
            let forced_one = vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            let mut padded_refs: Vec<(&[f64], &[f64])> = Vec::new();
            for _ in 0..num_forced_prefix {
                padded_refs.push((forced_one.as_slice(), forced_one.as_slice()));
            }
            padded_refs.extend_from_slice(&choice_refs);
            for _ in 0..num_forced_suffix {
                padded_refs.push((forced_one.as_slice(), forced_one.as_slice()));
            }

            let padded_summary =
                shannon_entropy_weighted_kl_from_logits(&padded_refs).expect("padded KL_H");

            prop_assert!(base_summary.weighted_kl_nats >= 0.0);
            prop_assert!(
                (padded_summary.weighted_kl_nats - base_summary.weighted_kl_nats).abs() < 1e-11,
                "forced syntax tokens diluted KL_H: base={} vs padded={}",
                base_summary.weighted_kl_nats,
                padded_summary.weighted_kl_nats
            );
            prop_assert_eq!(
                padded_summary.active_unforced_steps,
                base_summary.active_unforced_steps
            );

            // Zero-KL identity (`P == Q` -> `KL_H == 0.0`).
            let self_refs: Vec<(&[f64], &[f64])> = normalized_pairs
                .iter()
                .map(|(p, _)| (p.as_slice(), p.as_slice()))
                .collect();
            let self_summary =
                shannon_entropy_weighted_kl_from_logits(&self_refs).expect("self KL_H");
            prop_assert!(self_summary.weighted_kl_nats.abs() < 1e-12);
        }

        #[test]
        fn prop_grammar_valid_distinct_trajectories_always_diverge_at_unforced_choice(
            key_order_ab in any::<bool>(),
            val_a in "[a-z]{1,5}",
            val_b in "[a-z]{1,5}",
            alt_val_a in "[a-z]{1,5}",
        ) {
            let lark = r#"
start: "{" ( "\"a\":\"" VAL "\",\"b\":\"" VAL "\"" | "\"b\":\"" VAL "\",\"a\":\"" VAL "\"" ) "}"
VAL: /[a-z]+/
"#;
            let tok = TokenizerHarness::synthetic_byte_bpe(
                &[b"\"a\":\"".to_vec(), b"\"b\":\"".to_vec(), b"\",\"".to_vec()],
                b"<eos>",
            )
            .unwrap();
            let verifier =
                GrammarVerifier::new(tok, GrammarUnderTest::Lark(lark.to_string())).unwrap();

            let pass_s = if key_order_ab {
                format!("{{\"a\":\"{val_a}\",\"b\":\"{val_b}\"}}")
            } else {
                format!("{{\"b\":\"{val_b}\",\"a\":\"{val_a}\"}}")
            };
            let fail_s = format!("{{\"a\":\"{alt_val_a}z\",\"b\":\"{val_b}\"}}");
            if pass_s != fail_s {
                let pass_part = verifier.classify_string_unforced(&pass_s).unwrap();
                let locus = verifier
                    .first_unforced_divergence_strings(&pass_s, &fail_s)
                    .unwrap()
                    .expect("must detect divergence");
                prop_assert_eq!(locus.locus_index, locus.raw_divergence_index);
                prop_assert!(
                    pass_part.choice_indices.contains(&locus.locus_index)
                        || locus.locus_index == pass_part.steps.len()
                );
            }
        }
    }
}
