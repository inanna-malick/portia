//! Measured Post thinking exhaustion on an authenticated on-policy rollout.
use super::{replay, Rows};
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole, FitEvidence, PostThinkPolarity, PostThinkReadout,
    },
    lowering::CaptureHistory,
};
use portia_core::{
    bpe::QwenThinkingTokens,
    relay::{RelayPhase, POST_THINK_TURN_OPEN_PREFILL},
    CartridgeBank, PenOwner,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, ThinkingBudgetPolicy, TurnDecodePolicy};
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(super) struct ThinkingWindow {
    pub tokens: QwenThinkingTokens,
    pub policy: Option<TurnDecodePolicy>,
}

impl Rows {
    pub(super) fn observe_thinking(
        &mut self,
        trajectory: u32,
        report: &str,
        spans: &[EpisodeWireSpan],
        start: usize,
        turn: usize,
        window: ThinkingWindow,
    ) -> Result<()> {
        let assistant = spans.get(start..).context("missing rollout thought")?;
        let mut forced = assistant
            .iter()
            .enumerate()
            .filter(|(_, s)| s.thinking_budget_forced);
        let Some((index, close)) = forced.next() else {
            return Ok(());
        };
        let opened = assistant.first().context("missing Post turn opener")?;
        let policy = window
            .policy
            .context("forced thought lacks its recorded decode policy")?;
        let relay = |i, phase| EpisodeSpanKind::AssistantRelaySpan {
            turn_index: turn,
            span_index: i,
            phase,
        };
        ensure!(
            forced.next().is_none()
                && policy.thinking_budget_policy == ThinkingBudgetPolicy::ForceCloseAtBudget
                && index > 0
                && opened.kind == relay(0, RelayPhase::TurnOpenPrefill)
                && opened.pen == PenOwner::HarnessPen
                && opened.producer_bank.is_none()
                && opened.requested_bank == CartridgeBank::ThinkingStance
                && !opened.token_ids.is_empty()
                && opened.text == POST_THINK_TURN_OPEN_PREFILL
                && close.kind == relay(index, RelayPhase::ThinkingBody)
                && close.pen == PenOwner::HarnessPen
                && close.producer_bank.is_none()
                && close.requested_bank == CartridgeBank::ThinkingStance
                && close.resolved_bank == opened.resolved_bank
                && close.text == "</think>"
                && close.token_ids == [window.tokens.think_close],
            "forced thought lacks a single acknowledged native close on its Post thinking bank"
        );
        let mut ids = Vec::new();
        let mut text = String::new();
        for (i, body) in assistant[1..index].iter().enumerate() {
            ensure!(
                body.kind == relay(i + 1, RelayPhase::ThinkingBody)
                    && body.pen == PenOwner::PayloadPen
                    && body.requested_bank == CartridgeBank::ThinkingStance
                    && body.resolved_bank == opened.resolved_bank
                    && body.producer_bank == Some(body.resolved_bank)
                    && !body.token_ids.is_empty(),
                "unauthenticated sampled span before forced thinking close"
            );
            ids.extend_from_slice(&body.token_ids);
            text.push_str(&body.text);
        }
        ensure!(
            ids.len() == policy.max_thinking_tokens
                && !ids.contains(&window.tokens.think_close)
                && window.tokens.checked_body(&text, &ids)?.is_none(),
            "forced thought did not reach its exact open sample limit"
        );
        if !ids.is_empty() {
            self.forced_thoughts
                .entry((trajectory, replay::tape(&spans[..start + index])))
                .or_default()
                .insert(report.to_owned());
        }
        Ok(())
    }

    pub(in crate::nursery_cmd::oracle_capture::procedural) fn bind_forced_thoughts(
        &self,
        plan: &LoweredSqlCircuitPlan,
        worlds: &BTreeMap<u32, (String, String)>,
        evidence: &mut FitEvidence,
    ) -> Result<()> {
        if self.forced_thoughts.is_empty() {
            return Ok(());
        }
        let close = plan
            .stance
            .as_ref()
            .and_then(|s| s.thinking_close)
            .context("recorded forced Post thoughts require the checkpoint thinking-close token")?;
        let duties = plan.native_measurement_duties();
        let physical = &mut evidence.physical_histories;
        let source = physical
            .acquisition
            .as_ref()
            .context("forced thinking rollout lacks its measured acquisition mount")?;
        let digest = |h: &CaptureHistory| -> Result<[u8; 32]> {
            let mut sha = Sha256::new();
            serde_json::to_writer(&mut sha, h)?;
            Ok(sha.finalize().into())
        };
        let mut known = BTreeMap::new();
        for (i, h) in physical.tapes.iter().enumerate() {
            known.insert(digest(h)?, i);
        }
        for ((trajectory, through_continuation), reports) in &self.forced_thoughts {
            ensure!(
                !reports.is_empty()
                    && reports
                        .iter()
                        .all(|r| physical.rollout_reports.contains_key(r)),
                "forced thought has no registered CalibrationTrain report"
            );
            let (world, pack) = worlds
                .get(trajectory)
                .context("forced thought has no calibration world")?;
            let fold = super::super::CalibrationWorldFingerprint::evidence_fold(*trajectory);
            let mut intern = |role, spans| -> Result<usize> {
                let h = CaptureHistory {
                    world_id: world.clone(),
                    pack: pack.clone(),
                    fold,
                    role,
                    spans,
                    intervention: None,
                };
                source.verify_history(&h)?;
                let hash = digest(&h)?;
                if let Some(&i) = known.get(&hash) {
                    ensure!(
                        physical.tapes[i] == h,
                        "forced thought history digest collision"
                    );
                    Ok(i)
                } else {
                    let i = physical.tapes.len();
                    physical.tapes.push(h);
                    known.insert(hash, i);
                    Ok(i)
                }
            };
            // The lexical competitor is the observed last sampled BPE. Its prediction
            // cursor is immediately before that BPE, just as on a strictly aborted cap.
            let continued = intern(EvidenceRole::Positive, through_continuation.clone())?;
            physical
                .rollout_forced_thoughts
                .entry(continued)
                .or_default()
                .extend(reports.iter().cloned());
            let mut before = through_continuation.clone();
            let last = before
                .last_mut()
                .context("missing sampled Post continuation")?;
            ensure!(
                last.requested_bank == CartridgeBank::ThinkingStance
                    && last.token_ids.pop().is_some_and(|id| id != close.get()),
                "invalid last sampled BPE"
            );
            if last.token_ids.is_empty() {
                before.pop();
            }
            for leaf in &duties {
                use EvidenceRole::{Negative, Positive};
                use PostThinkPolarity::{CloseOverContinuation, ContinuationOverClose};
                let (role, polarity) = match leaf.duty.as_ref() {
                    Some(SqlMeasurementDuty::RunawayThought) => (Positive, ContinuationOverClose),
                    Some(SqlMeasurementDuty::CompletedThought) => (Negative, CloseOverContinuation),
                    Some(SqlMeasurementDuty::EmitThoughtClose { token }) if *token == close => {
                        (Positive, CloseOverContinuation)
                    }
                    _ => continue,
                };
                let i = intern(role, before.clone())?;
                let cursors = physical
                    .native_cursors
                    .entry(leaf.scoped.clone())
                    .or_default();
                if !cursors.contains(&i) {
                    cursors.push(i);
                }
                if fold == EvidenceFold::Fit {
                    evidence
                        .post_think_readouts
                        .entry(leaf.scoped.clone())
                        .or_insert_with(|| PostThinkReadout {
                            close,
                            polarity,
                            continuation_histories: Default::default(),
                        })
                        .continuation_histories
                        .insert(continued);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nursery_cmd::oracle_capture::contract_tests::test_plan;
    use std::collections::BTreeSet;

    fn trace(tokens: QwenThinkingTokens, pieces: &[(&[u32], &str)]) -> Vec<EpisodeWireSpan> {
        let span = |i, phase, pen, ids: &[u32], text: &str, forced| EpisodeWireSpan {
            kind: EpisodeSpanKind::AssistantRelaySpan {
                turn_index: 3,
                span_index: i,
                phase,
            },
            pen,
            requested_bank: CartridgeBank::ThinkingStance,
            resolved_bank: CartridgeBank::Base,
            producer_bank: (pen == PenOwner::PayloadPen).then_some(CartridgeBank::Base),
            thinking_budget_forced: forced,
            inferred_mode: None,
            text: text.into(),
            token_ids: ids.to_vec(),
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        };
        let mut spans = vec![span(
            0,
            RelayPhase::TurnOpenPrefill,
            PenOwner::HarnessPen,
            &[90],
            POST_THINK_TURN_OPEN_PREFILL,
            false,
        )];
        for &(ids, text) in pieces {
            spans.push(span(
                spans.len(),
                RelayPhase::ThinkingBody,
                PenOwner::PayloadPen,
                ids,
                text,
                false,
            ));
        }
        spans.push(span(
            spans.len(),
            RelayPhase::ThinkingBody,
            PenOwner::HarnessPen,
            &[tokens.think_close],
            "</think>",
            true,
        ));
        spans
    }

    #[test]
    fn forced_thinking_reports_bind_only_sampled_continuations_to_their_world_fold() -> Result<()> {
        let plan = test_plan(
            "Qwen/Qwen3.5-0.8B",
            30,
            portia_core::QwenTurnWireStyle::PostThinkDirect,
        );
        let close = plan.stance.as_ref().and_then(|s| s.thinking_close).unwrap();
        let tokens = QwenThinkingTokens {
            think_close: close.get(),
            ..QwenThinkingTokens::QWEN35
        };
        let window = ThinkingWindow {
            tokens,
            policy: Some(TurnDecodePolicy {
                max_thinking_tokens: 2,
                ..Default::default()
            }),
        };
        let report = "1".repeat(64);
        let another = "2".repeat(64);
        let mut rows = Rows::default();
        let grouped = trace(tokens, &[(&[41, 42], "ab")]);
        let scalar = trace(tokens, &[(&[41], "a"), (&[42], "b")]);
        rows.observe_thinking(2, &report, &grouped, 0, 3, window)?;
        rows.observe_thinking(2, &another, &scalar, 0, 3, window)?;
        rows.observe_thinking(
            3,
            &report,
            &trace(tokens, &[(&[41, 43], "ac")]),
            0,
            3,
            window,
        )?;
        let empty = trace(tokens, &[]);
        rows.observe_thinking(
            2,
            &report,
            &empty,
            0,
            3,
            ThinkingWindow {
                policy: Some(TurnDecodePolicy {
                    max_thinking_tokens: 0,
                    ..Default::default()
                }),
                ..window
            },
        )?;
        assert_eq!(rows.forced_thoughts.len(), 2);
        let mut fit = FitEvidence::default();
        fit.physical_histories.rollout_reports = BTreeMap::from([
            (report.clone(), "b".repeat(64)),
            (another.clone(), "b".repeat(64)),
        ]);
        let worlds = BTreeMap::from([
            (2, ("fit".into(), "pack".into())),
            (3, ("guard".into(), "pack".into())),
        ]);
        assert!(rows.bind_forced_thoughts(&plan, &worlds, &mut fit).is_err());
        let stock =
            portia_compiler::cartridge_compile::gpu_fit::AcquisitionMount::stock("a".repeat(64))?;
        fit.physical_histories.acquisition = Some(stock);
        rows.bind_forced_thoughts(&plan, &worlds, &mut fit)?;
        let completed = plan
            .native_measurement_duties()
            .into_iter()
            .find(|leaf| leaf.duty == Some(SqlMeasurementDuty::CompletedThought))
            .unwrap()
            .scoped;
        let readout = fit.post_think_readouts.get(&completed).unwrap();
        assert_eq!(readout.continuation_histories.len(), 1);
        let continued = *readout.continuation_histories.first().unwrap();
        assert_eq!(
            fit.physical_histories.rollout_forced_thoughts[&continued],
            BTreeSet::from([report, another])
        );
        assert_eq!(
            fit.physical_histories.tapes[continued].spans[0].token_ids,
            [90, 41, 42]
        );
        for &id in &fit.physical_histories.native_cursors[&completed] {
            let h = &fit.physical_histories.tapes[id];
            assert_eq!(h.role, EvidenceRole::Negative);
            assert_eq!(h.spans[0].token_ids, [90, 41]);
        }
        let contrast = fit.post_think_readout(&completed)?.unwrap();
        assert_eq!(contrast.promote_token_ids, [close]);
        assert_eq!(contrast.suppress_token_ids, [portia_core::TokenId::new(42)]);
        Ok(())
    }

    #[test]
    fn forced_thinking_requires_acknowledged_open_body_at_the_exact_policy_cap() {
        let tokens = QwenThinkingTokens::QWEN35;
        let policy = TurnDecodePolicy {
            max_thinking_tokens: 2,
            ..Default::default()
        };
        let window = ThinkingWindow {
            tokens,
            policy: Some(policy),
        };
        let valid = trace(tokens, &[(&[41, 42], "ab")]);
        let mut rows = Rows::default();
        for (i, mutate) in [(0, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 5), (2, 6)] {
            let mut spans = valid.clone();
            match mutate {
                0 => {
                    spans[i].text = portia_core::QwenTurnWireStyle::PreThinkWithPlan
                        .turn_open_prefill()
                        .to_owned()
                }
                1 => {
                    spans[i].token_ids.pop();
                }
                2 => spans[i].token_ids[0] = tokens.endoftext,
                3 => spans[i].text = "a</think>".into(),
                4 => spans[i].thinking_budget_forced = true,
                5 => spans[i].token_ids[0] = tokens.endoftext,
                _ => spans[i].producer_bank = Some(CartridgeBank::Base),
            }
            assert!(rows.observe_thinking(0, "r", &spans, 0, 3, window).is_err());
        }
        let abort = ThinkingWindow {
            tokens,
            policy: Some(TurnDecodePolicy::with_equal_limits(2)),
        };
        assert!(rows.observe_thinking(0, "r", &valid, 0, 3, abort).is_err());
        let mut natural = valid;
        let close = natural.last_mut().unwrap();
        close.thinking_budget_forced = false;
        close.pen = PenOwner::PayloadPen;
        close.producer_bank = Some(close.resolved_bank);
        rows.observe_thinking(0, "r", &natural, 0, 3, abort)
            .unwrap();
        assert!(rows.forced_thoughts.is_empty());
    }
}
