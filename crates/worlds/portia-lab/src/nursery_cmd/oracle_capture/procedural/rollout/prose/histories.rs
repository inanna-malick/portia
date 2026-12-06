//! Pair only replayable failed prose predictions with an independently warranted same-mode
//! control on that physical world. Fit and guard world identities come from the sealed bank.
use super::*;
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::{
    EntryHeadwindSupport, EvidenceFold, EvidenceRole, FitEvidence, PhysicalFitHistories,
    SemanticTwin,
};
use portia_compiler::lowering::CaptureHistory;
use portia_core::{PenOwner, relay::RelayPhase};
use portia_runtime::EpisodeSpanKind;
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};

#[derive(Default)]
pub(in crate::nursery_cmd::oracle_capture) struct Rows {
    failures: BTreeMap<(Mode, u32), BTreeMap<String, Vec<CaptureBankSpan>>>,
}

impl Rows {
    pub(in crate::nursery_cmd::oracle_capture) fn insert_archived(
        &mut self,
        mode: Mode,
        world: u32,
        source: String,
        prefix: Vec<CaptureBankSpan>,
    ) {
        self.failures
            .entry((mode, world))
            .or_default()
            .insert(source, prefix);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn failed(
        &mut self,
        candidate: &ProseCorrection,
        spans: &[EpisodeWireSpan],
        range: std::ops::Range<usize>,
        tokenizer: &TokenizerHarness,
        mode: Mode,
        world: u32,
        report: &str,
        transcript: &str,
        grammar: portia_core::GrammarCartridgeSpec,
        payload: &str,
    ) -> Result<bool> {
        let bank = candidate.subspan.bank(mode);
        let phase = match candidate.subspan {
            ProseSpan::Plan => RelayPhase::PlanBody,
            ProseSpan::Payload => RelayPhase::PayloadBody,
        };
        let trie = tokenizer.tok_env().tok_trie();
        let ids: Vec<_> = spans[range.clone()].iter().filter(|s| matches!(s.kind, EpisodeSpanKind::AssistantRelaySpan {phase:p, ..} if p == phase)).flat_map(|s|s.token_ids.iter().copied()).collect();
        let expected_wire = format!("{payload}\n{}", mode.route_tag().close_tag());
        if trie.decode(&ids) != expected_wire.as_bytes() {
            return Ok(false);
        }
        let source = grammar
            .to_llguidance_lark()
            .context("terminal prose requires mounted grammar")?;
        let verifier = lark_bpe_proptest::GrammarVerifier::with_limits(
            tokenizer.clone(),
            lark_bpe_proptest::GrammarUnderTest::Lark(source.to_string()),
            lark_bpe_proptest::worker_parser_limits(),
        )?;
        let mut token = 0;
        let mut seen = 0;
        for index in range {
            let span = &spans[index];
            if !matches!(span.kind, EpisodeSpanKind::AssistantRelaySpan {phase:p,..} if p == phase)
            {
                continue;
            }
            ensure!(
                span.pen == PenOwner::PayloadPen,
                "repeat was not produced by the model"
            );
            // Track physical BPE boundaries; tokenizer pieces may split a UTF-8 codepoint.
            for (ordinal, &id) in span.token_ids.iter().enumerate() {
                let len = trie.decode(&[id]).len();
                if (seen..seen + len).contains(&candidate.first_repeat_byte) {
                    let observed = trie.decode(&[id]);
                    let mut alternative = false;
                    let verdict =
                        verifier.verify_token_sequence_canonical_with_masks(&ids, |step| {
                            if step.index != token {
                                return;
                            }
                            alternative = step.words.iter().enumerate().any(|(word, &bits)| {
                                (0..32).any(|bit| {
                                    let other = 32 * word + bit;
                                    if bits & (1 << bit) == 0
                                        || other >= trie.vocab_size()
                                        || other == id as usize
                                    {
                                        return false;
                                    }
                                    let bytes = trie.decode(&[other as u32]);
                                    !bytes.starts_with(&observed) && !observed.starts_with(&bytes)
                                })
                            });
                        })?;
                    if !verdict.is_accepted() || !alternative {
                        return Ok(false);
                    }
                    let mut prefix = replay::tape(&spans[..index]);
                    if ordinal != 0 {
                        ensure!(
                            span.requested_bank == bank,
                            "prose cursor straddles another logical phase"
                        );
                        let part = &span.token_ids[..ordinal];
                        if let Some(last) = prefix
                            .last_mut()
                            .filter(|s| s.bank == span.resolved_bank && s.requested_bank == bank)
                        {
                            last.token_ids.extend_from_slice(part);
                        } else {
                            prefix.push(CaptureBankSpan {
                                bank: span.resolved_bank,
                                requested_bank: bank,
                                token_ids: part.to_vec(),
                            });
                        }
                    }
                    ensure!(
                        prefix.last().is_some_and(|s| s.requested_bank == bank),
                        "repeat lacks its acknowledged source bank"
                    );
                    let key = format!(
                        "{:x}",
                        Sha256::digest(serde_json::to_vec(&(
                            report, transcript, index, ordinal, id, &prefix
                        ))?)
                    );
                    self.failures
                        .entry((mode, world))
                        .or_default()
                        .insert(key, prefix);
                    return Ok(true);
                }
                seen += len;
                token += 1;
            }
        }
        anyhow::bail!("recorded repeated line is outside the acknowledged prose tokens")
    }

    pub(in crate::nursery_cmd::oracle_capture) fn bind(
        &self,
        plan: &LoweredSqlCircuitPlan,
        evidence: &mut FitEvidence,
        decisions: &super::super::super::super::harvester::evidence::DecisionEvidence,
        worlds: &BTreeMap<u32, (String, String)>,
        row_worlds: &[u32],
        tokenizer: &TokenizerHarness,
    ) -> Result<()> {
        if self.failures.is_empty() {
            return Ok(());
        }
        let mut clean = BTreeMap::<(Mode, u32), Vec<CaptureBankSpan>>::new();
        for decision in &decisions.decisions {
            let mode = decision.expected_mode;
            if !self.failures.keys().any(|(m, _)| *m == mode) {
                continue;
            }
            let world = *row_worlds
                .get(decision.router_row)
                .context("missing reference prose source world")?;
            if clean.contains_key(&(mode, world)) {
                continue;
            }
            if let Some(history) = decisions.tape.clean_prose_interior(decision, tokenizer)? {
                clean.insert((mode, world), history);
            }
        }
        for leaf in plan.native_measurement_duties() {
            let Some(SqlMeasurementDuty::ProseRepeatHeadwind { mode }) = leaf.duty else {
                continue;
            };
            self.register_headwind(
                &mut evidence.physical_histories,
                mode,
                &leaf.scoped,
                worlds,
                &clean,
            )?;
        }
        Ok(())
    }

    fn register_headwind(
        &self,
        physical: &mut PhysicalFitHistories,
        mode: Mode,
        scoped: &str,
        worlds: &BTreeMap<u32, (String, String)>,
        clean: &BTreeMap<(Mode, u32), Vec<CaptureBankSpan>>,
    ) -> Result<()> {
        let mut support = BTreeMap::<EvidenceFold, EntryHeadwindSupport>::from([
            (EvidenceFold::Fit, Default::default()),
            (EvidenceFold::Guard, Default::default()),
        ]);
        let mut ids = Vec::new();
        let mut twins = Vec::new();
        for (&world, (world_id, pack)) in worlds {
            let fold = super::super::super::CalibrationWorldFingerprint::evidence_fold(world);
            let counts = support
                .get_mut(&fold)
                .context("missing registered world fold")?;
            let failed = self
                .failures
                .get(&(mode, world))
                .and_then(|rows| rows.first_key_value());
            counts.failed_worlds += usize::from(failed.is_some());
            let Some(control) = clean.get(&(mode, world)) else {
                continue;
            };
            counts.passed_worlds += 1;
            let mut intern = |role, spans: &Vec<CaptureBankSpan>| {
                let id = physical.tapes.len();
                physical.tapes.push(CaptureHistory {
                    world_id: world_id.clone(),
                    pack: pack.clone(),
                    fold,
                    role,
                    spans: spans.clone(),
                    intervention: None,
                });
                ids.push(id);
                id
            };
            if let Some((source, bad)) = failed {
                if control == bad {
                    continue;
                }
                let f = intern(EvidenceRole::Positive, bad);
                let p = intern(EvidenceRole::Negative, control);
                counts.matched_worlds += 1;
                twins.push(SemanticTwin {
                    source: source.clone(),
                    cursors: [f, p],
                });
            } else {
                counts.disjoint_background_worlds += 1;
                intern(EvidenceRole::Background, control);
            }
        }
        let covered = support
            .values()
            .all(|c| c.matched_worlds > 0 && c.disjoint_background_worlds > 0);
        physical
            .entry_headwind_support
            .insert(scoped.to_owned(), support);
        if covered {
            physical.native_cursors.insert(scoped.to_owned(), ids);
        }
        if !twins.is_empty() {
            physical.entry_headwinds.insert(scoped.to_owned(), twins);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_headwind_pairs_only_its_own_mode_and_world_in_each_fold() -> Result<()> {
        let bank = CartridgeBank::ModePayload(Mode::Abstain);
        let tape = |id: u32, bank| {
            vec![CaptureBankSpan {
                requested_bank: bank,
                bank: CartridgeBank::Base,
                token_ids: vec![id],
            }]
        };
        let mut histories = Rows::default();
        let mut worlds = BTreeMap::new();
        let mut clean = BTreeMap::new();
        for world in 0..4 {
            worlds.insert(world, (format!("synthetic-{world}"), "pack".to_owned()));
            clean.insert((Mode::Abstain, world), tape(100 + world, bank));
        }
        // Two repeats in one world still contribute one observation. Worlds 2 and 3
        // independently supply background for the even fit and odd guard folds.
        for (world, id) in [(0, 9), (0, 8), (1, 7)] {
            histories
                .failures
                .entry((Mode::Abstain, world))
                .or_default()
                .insert(format!("repeat-{id}"), tape(id, bank));
        }
        let target = "mounted_abstain_repetition";
        let count = |histories: &Rows, clean: &BTreeMap<_, _>| -> Result<PhysicalFitHistories> {
            let mut p = PhysicalFitHistories::default();
            histories.register_headwind(&mut p, Mode::Abstain, target, &worlds, clean)?;
            Ok(p)
        };
        let all = count(&histories, &clean)?;
        assert_eq!(all.native_cursors[target].len(), 6);
        assert_eq!(all.entry_headwinds[target].len(), 2);
        for pair in &all.entry_headwinds[target] {
            let [failed, passed] = pair.cursors.map(|id| &all.tapes[id]);
            assert_eq!(
                (failed.role, passed.role),
                (EvidenceRole::Positive, EvidenceRole::Negative)
            );
            assert_eq!(failed.world_id, passed.world_id);
            assert_eq!(failed.fold, passed.fold);
            assert_ne!(failed.spans, passed.spans);
        }
        clean.remove(&(Mode::Abstain, 1));
        clean.insert(
            (Mode::Result, 1),
            tape(77, CartridgeBank::ModePayload(Mode::Result)),
        );
        let partial = count(&histories, &clean)?;
        assert_eq!(partial.entry_headwinds[target].len(), 1);
        assert_eq!(
            partial.entry_headwind_support[target][&EvidenceFold::Guard].matched_worlds,
            0
        );
        assert!(!partial.native_cursors.contains_key(target));
        Ok(())
    }
}
