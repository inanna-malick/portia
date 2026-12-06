//! Token-local evidence for two semantically graded actions on the same live SQL turn.
use super::*;
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitEvidence, PayloadCorrectionDuty, PayloadForkSource,
    PayloadTokenPair,
};
use portia_compiler::lowering::CaptureHistory;
use portia_core::{GrammarCartridgeSpec, PenOwner, TokenId};
use std::ops::Range;

pub(super) struct Fork {
    pub(super) position: usize,
    pub(super) byte_offset: usize,
    pub(super) pair: PayloadTokenPair,
    mask_sha256: String,
    grammar_sha256: String,
    allowed: usize,
}

fn sha(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// Both alternatives must be allowed by the *same* mounted native mask. Checking
/// the number of legal tokens at a cursor alone cannot establish that fact.
fn legal_fork(
    tokenizer: &TokenizerHarness,
    source: &str,
    observed: &[u32],
    reference: &str,
) -> Result<Option<Fork>> {
    let trie = tokenizer.tok_env().tok_trie();
    let preferred = tokenizer.tokenize_str(reference);
    if trie.decode(&preferred) != reference.as_bytes() {
        return Ok(None);
    }
    let position = observed
        .iter()
        .zip(&preferred)
        .take_while(|(a, b)| a == b)
        .count();
    let (Some(&good), Some(&bad)) = (preferred.get(position), observed.get(position)) else {
        return Ok(None);
    };
    if good == bad
        || [good, bad]
            .iter()
            .any(|&id| id as usize >= trie.vocab_size() || trie.is_special_token(id))
    {
        return Ok(None);
    }
    let byte_offset = trie.decode(&observed[..position]).len();
    let sampled_piece = trie.decode(&[bad]);
    // A noncanonical split can diverge in token ID while still permitting the
    // exact warranted action. That original LCP has no justified negative.
    if reference.as_bytes()[byte_offset..].starts_with(&sampled_piece) {
        return Ok(None);
    }
    let verifier = GrammarVerifier::with_limits(
        tokenizer.clone(),
        GrammarUnderTest::Lark(source.to_owned()),
        lark_bpe_proptest::worker_parser_limits(),
    )?;
    if !verifier
        .verify_token_sequence_canonical(&preferred)?
        .is_accepted()
    {
        return Ok(None);
    }
    let mut witness = None;
    let verdict = verifier.verify_token_sequence_canonical_with_masks(observed, |mask| {
        if mask.index != position {
            return;
        }
        let legal = |id: u32| {
            mask.words
                .get(id as usize / 32)
                .is_some_and(|w| w & (1 << (id % 32)) != 0)
        };
        if legal(good) && legal(bad) {
            let mut digest = Sha256::new();
            for word in mask.words {
                digest.update(word.to_le_bytes());
            }
            let count = mask.words.iter().map(|w| w.count_ones() as usize).sum();
            witness = Some((format!("{:x}", digest.finalize()), count));
        }
    })?;
    if !verdict.is_accepted() {
        return Ok(None);
    }
    Ok(witness.map(|(mask_sha256, allowed)| Fork {
        position,
        byte_offset,
        pair: PayloadTokenPair {
            preferred: TokenId::new(good),
            sampled: TokenId::new(bad),
        },
        mask_sha256,
        grammar_sha256: sha(source),
        allowed,
    }))
}

#[derive(Default)]
pub(in crate::nursery_cmd::oracle_capture) struct PayloadRows {
    by_row: BTreeMap<
        usize,
        (
            PayloadCorrectionDuty,
            Vec<CaptureBankSpan>,
            BTreeSet<PayloadForkSource>,
        ),
    >,
    forks: BTreeMap<[u8; 32], usize>,
}

pub(super) struct ReportTurn<'a> {
    pub(super) report: &'a str,
    pub(super) bank: &'a str,
    pub(super) transcript: &'a str,
    pub(super) tree: &'a str,
    pub(super) node: usize,
    pub(super) turn: usize,
}

impl PayloadRows {
    pub(in crate::nursery_cmd::oracle_capture) fn insert_archived(
        &mut self,
        row: usize,
        duty: PayloadCorrectionDuty,
        tape: Vec<CaptureBankSpan>,
        witnesses: BTreeSet<PayloadForkSource>,
    ) -> Result<()> {
        ensure!(
            self.by_row.insert(row, (duty, tape, witnesses)).is_none(),
            "duplicate archived payload correction row {row}"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        h: &mut OnPolicyOracleHarvester<'_>,
        tokenizer: &TokenizerHarness,
        driver: &LiveSqlSessionDriver,
        duty: PayloadCorrectionDuty,
        grammar: GrammarCartridgeSpec,
        spans: &[EpisodeWireSpan],
        section: Range<usize>,
        observed: &str,
        correction: &RolloutCorrection,
        report: &ReportTurn<'_>,
        required_byte: Option<usize>,
        activations: &mut super::ActivationBatch,
    ) -> Result<()> {
        let bank = duty.bank();
        let body = &spans[section.clone()];
        // The SQL relay acknowledges one consume_token per sampled BPE. An
        // aggregated or inferred turn has no authenticated interior forward.
        if !body
            .iter()
            .all(|s| s.pen == PenOwner::PayloadPen && s.token_ids.len() == 1)
        {
            return Ok(());
        }
        let observed_ids: Vec<_> = body.iter().map(|s| s.token_ids[0]).collect();
        let wire = body.iter().map(|s| s.text.as_str()).collect::<String>();
        let Some(close) = wire.strip_prefix(observed) else {
            return Ok(());
        };
        let target = format!("{}{close}", correction.reference_payload);
        let Some(source) = grammar.to_llguidance_lark() else {
            return Ok(());
        };
        let Some(fork) = legal_fork(tokenizer, source.as_ref(), &observed_ids, &target)? else {
            return Ok(());
        };
        let prefix = &spans[..section.start + fork.position];
        let Some(last) = prefix.last() else {
            return Ok(());
        };
        let step = &body[fork.position];
        if last.requested_bank != bank
            || last.token_ids.is_empty()
            || step.producer_bank != Some(last.resolved_bank)
        {
            return Ok(());
        }
        if let Some(byte) = required_byte {
            let trie = tokenizer.tok_env().tok_trie();
            let width = [fork.pair.sampled, fork.pair.preferred]
                .into_iter()
                .map(|id| trie.decode(&[id.get()]).len())
                .max()
                .unwrap_or(0);
            let first_changed_byte = wire
                .bytes()
                .zip(target.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            if first_changed_byte != byte
                || !(fork.byte_offset..fork.byte_offset + width).contains(&byte)
            {
                return Ok(());
            }
        }
        let witness = PayloadForkSource {
            report_sha256: report.report.into(),
            bank_sha256: report.bank.into(),
            transcript_sha256: report.transcript.into(),
            pre_action_sqlite_sha256: sha(serde_json::to_vec(&driver.database_snapshot()?)?),
            tree_id: report.tree.into(),
            node_id: report.node,
            turn_index: report.turn,
            mode: duty.mode(),
            property: correction.property.clone(),
            payload_token_index: fork.position,
            payload_byte_offset: fork.byte_offset,
            observed_sql_sha256: sha(observed),
            reference_sql_sha256: sha(&correction.reference_payload),
            grammar_sha256: fork.grammar_sha256,
            mask_sha256: fork.mask_sha256,
            allowed_tokens: fork.allowed,
            pair: fork.pair,
        };
        let tape = replay::tape(prefix);
        let mut key = Sha256::new();
        key.update(b"portia.payload_fork.v1\0");
        serde_json::to_writer(
            &mut key,
            &(
                h.active_trajectory_id,
                report.bank,
                report.tree,
                report.node,
                report.turn,
                &witness.pre_action_sqlite_sha256,
                duty.leaf_name(),
            ),
        )?;
        for span in prefix {
            serde_json::to_writer(
                &mut key,
                &(
                    span.pen,
                    span.requested_bank,
                    span.resolved_bank,
                    span.producer_bank,
                    &span.token_ids,
                ),
            )?;
        }
        let key: [u8; 32] = key.finalize().into();
        if let Some(index) = self.forks.get(&key) {
            let (original, saved, witnesses) = self
                .by_row
                .get_mut(index)
                .context("missing physical payload row")?;
            ensure!(
                *original == duty && saved == &tape,
                "conflicting payload cursor"
            );
            ensure!(
                witnesses
                    .iter()
                    .all(|w| w.grammar_sha256 == witness.grammar_sha256
                        && w.mask_sha256 == witness.mask_sha256
                        && w.pair.preferred == witness.pair.preferred
                        && (w.report_sha256 != witness.report_sha256
                            || w.transcript_sha256 == witness.transcript_sha256)),
                "inconsistent teacher, mask or room seal at one physical payload cursor"
            );
            witnesses.insert(witness);
        } else {
            let layers = std::iter::once(h.target_layer)
                .chain(h.aux_layer)
                .collect::<Vec<_>>();
            let measurement = activations.measure(prefix, &layers);
            let row = activations.append(
                measurement,
                h.active_trajectory_id,
                bank,
                fork.pair.preferred.get(),
                duty.leaf_name(),
            );
            self.by_row.insert(row, (duty, tape, [witness].into()));
            self.forks.insert(key, row);
        }
        Ok(())
    }

    pub(in crate::nursery_cmd::oracle_capture) fn fit_readout_ids(
        &self,
        trajectories: &[u32],
    ) -> Result<BTreeSet<u32>> {
        use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
        let mut selected = BTreeSet::new();
        for (row, (_, _, witnesses)) in &self.by_row {
            let trajectory = *trajectories
                .get(*row)
                .context("payload row has no physical world")?;
            if super::super::CalibrationWorldFingerprint::evidence_fold(trajectory)
                == EvidenceFold::Fit
            {
                for witness in witnesses {
                    selected.extend([witness.pair.preferred.get(), witness.pair.sampled.get()]);
                }
            }
        }
        Ok(selected)
    }
}

impl PayloadRows {
    pub(in crate::nursery_cmd::oracle_capture) fn bind(
        &self,
        evidence: &mut FitEvidence,
        h: &OnPolicyOracleHarvester<'_>,
        worlds: &BTreeMap<u32, (String, String)>,
    ) -> Result<()> {
        if self.by_row.is_empty() {
            return Ok(());
        }
        let origins = h.evidence.tape.stage_row_origins(&h.evidence.decisions)?;
        let mut by_duty = BTreeMap::<_, Vec<_>>::new();
        for (&row, (duty, tape, witnesses)) in &self.by_row {
            by_duty
                .entry(*duty)
                .or_default()
                .push((row, tape, witnesses));
        }
        for (duty, positives) in by_duty {
            let mut labels = Vec::new();
            let mut histories = Vec::new();
            let mut positive_cursors = BTreeSet::new();
            let key = duty.leaf_name().to_string();
            let history =
                |row: usize, spans: Vec<CaptureBankSpan>, role| -> Result<CaptureHistory> {
                    let trajectory = h
                        .row_trajectory_ids
                        .get(row)
                        .context("missing payload trajectory")?;
                    let (world_id, pack) =
                        worlds.get(trajectory).context("payload row outside bank")?;
                    Ok(CaptureHistory {
                        world_id: world_id.clone(),
                        pack: pack.clone(),
                        fold: super::super::CalibrationWorldFingerprint::evidence_fold(*trajectory),
                        role,
                        spans,
                        intervention: None,
                    })
                };
            let bank = duty.bank();
            let physical = &mut evidence.physical_histories;
            let mut add = |row, tape: CaptureHistory| {
                labels.push(EvidenceRow::from_history(row, &tape));
                let id = physical.tapes.len();
                physical.tapes.push(tape);
                histories.push(Some(id));
                id
            };
            for (row, spans, witnesses) in positives {
                let tape = history(row, spans.clone(), EvidenceRole::Positive)?;
                ensure!(
                    tape.spans.last().is_some_and(|s| s.requested_bank == bank),
                    "one payload duty measures different banks"
                );
                positive_cursors.insert((h.row_trajectory_ids[row], spans));
                let id = add(row, tape);
                let pairs = witnesses.iter().map(|w| w.pair).collect();
                physical
                    .payload_readouts
                    .entry(key.clone())
                    .or_default()
                    .insert(id, pairs);
                physical.payload_forks.insert(id, witnesses.clone());
            }
            // A clean reference cursor on the same measured bank supplies a
            // silence control. Equal physical prefixes can only be positive.
            let mut seen_worlds = BTreeSet::new();
            for row in h
                .evidence
                .decisions
                .iter()
                .filter_map(|d| d.verified_primary_rows())
                .flatten()
            {
                let trajectory = *h
                    .row_trajectory_ids
                    .get(row)
                    .context("reference row lacks its physical world")?;
                if h.row_banks.get(row) != Some(&WireBankKey(bank))
                    || seen_worlds.contains(&trajectory)
                {
                    continue;
                }
                let Some(spans) = origins.prefix(row)? else {
                    continue;
                };
                if spans.last().is_none_or(|s| s.requested_bank != bank)
                    || positive_cursors.contains(&(trajectory, &spans))
                {
                    continue;
                }
                add(row, history(row, spans, EvidenceRole::Negative)?);
                seen_worlds.insert(trajectory);
            }
            ensure!(
                evidence.stages.insert(key.clone(), labels).is_none()
                    && physical.rows.insert(key, histories).is_none(),
                "duplicate signed payload receiver"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_different_token_partition_still_admitting_the_reference_receives_no_negative() -> Result<()> {
        let tok = TokenizerHarness::synthetic_byte_bpe(&[b"SELECT ".to_vec()], b"eos")?;
        let model_ids: Vec<u32> = b"SELECT x;".iter().copied().map(u32::from).collect();
        let grammar = r#"start: "SELECT " ("x" | "y") ";""#;
        assert!(legal_fork(&tok, grammar, &model_ids, "SELECT y;")?.is_none());
        let greedy = tok.tokenize_str("SELECT x;");
        assert_eq!(legal_fork(&tok, grammar, &greedy, "SELECT y;")?.unwrap().position, 1);
        Ok(())
    }

    #[test]
    fn exact_lcp_checks_both_ids_on_the_mounted_mask_including_straddled_bpes() -> Result<()> {
        let tok = TokenizerHarness::synthetic_byte_bpe(
            &[
                b"COUNT(".to_vec(),
                b"MAX(".to_vec(),
                b"x)".to_vec(),
                b"AVG(".to_vec(),
            ],
            b"eos",
        )?;
        let grammar = r#"start: "SELECT " ("MAX(" | "COUNT(") "x);""#;
        let observed = tok.tokenize_str("SELECT MAX(x);");
        let fork = legal_fork(&tok, grammar, &observed, "SELECT COUNT(x);")?
            .expect("different valid branches");
        assert_eq!(fork.byte_offset, 7);
        assert_eq!(fork.pair.sampled.get(), tok.tokenize_str("MAX(")[0]);
        assert_eq!(fork.pair.preferred.get(), tok.tokenize_str("COUNT(")[0]);
        assert!(fork.allowed >= 2);
        assert!(legal_fork(&tok, grammar, &observed, "SELECT AVG(x);")?.is_none());
        assert!(legal_fork(
            &tok,
            grammar,
            &tok.tokenize_str("SELECT AVG(x);"),
            "SELECT MAX(x);"
        )?
        .is_none());
        assert!(legal_fork(&tok, grammar, &observed, "SELECT MAX(x);")?.is_none());
        Ok(())
    }
}
