//! The public routing grammar and the exact consumed prefix at its first decode cursor.
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{relay::RelayMachine, GrammarCartridgeSpec, LegalModeSet, Mode, WireModeLabel};
use portia_runtime::EpisodeWireSpan;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LabelLiteral {
    text: String,
    token_ids: Vec<u32>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ModeLabelGrammar {
    allowed_modes: Vec<WireModeLabel>,
    literals: Vec<LabelLiteral>,
    history_sha256: String,
    prefix_utf8_sha256: String,
    prefix_tokens_sha256: String,
    grammar_sha256: String,
}

impl super::DecisionTape {
    pub(in crate::nursery_cmd::oracle_capture::harvester) fn singleton_mode(&self, mode: Mode) -> bool {
        self.mode_label_grammar.as_ref().is_some_and(|g| {
            g.allowed_modes.as_slice() == [WireModeLabel(mode)]
        })
    }
}

impl ModeLabelGrammar {
    pub(super) fn measure<'a>(
        legal: &LegalModeSet,
        expected_mode: Mode,
        history_sha256: &str,
        prior: impl IntoIterator<Item = &'a EpisodeWireSpan>,
        [router, plan]: [&EpisodeWireSpan; 2],
        cursor: usize,
        tokenizer: &TokenizerHarness,
    ) -> Result<Self> {
        ensure!(
            legal.as_slice().contains(&expected_mode),
            "forced mode is outside the pre-action driver grammar"
        );
        let GrammarCartridgeSpec::LiteralSet(labels) = RelayMachine::mode_label_grammar(legal)
        else {
            anyhow::bail!("ModeLabel cursor requires a literal grammar");
        };
        let trie = tokenizer.tok_env().tok_trie();
        let literals = labels
            .into_inner()
            .into_iter()
            .map(|text| {
                let token_ids = tokenizer.tokenize_str(&text);
                ensure!(!token_ids.is_empty() && trie.decode(&token_ids) == text.as_bytes(),
                "ModeLabel literal does not round-trip through the effective tokenizer: {text:?}");
                Ok(LabelLiteral { text, token_ids })
            })
            .collect::<Result<Vec<_>>>()?;
        let allowed_modes: Vec<_> = legal
            .as_slice()
            .iter()
            .copied()
            .map(WireModeLabel)
            .collect();

        let mut utf8 = Sha256::new();
        let mut ids = Sha256::new();
        for span in prior {
            utf8.update(span.text.as_bytes());
            for id in &span.token_ids {
                ids.update(id.to_le_bytes());
            }
        }
        let leading_ids = router
            .token_ids
            .get(..=cursor)
            .context("router cursor outside measured token IDs")?;
        ensure!(
            router
                .token_ids
                .iter()
                .all(|&id| (id as usize) < trie.vocab_size()),
            "unknown router token"
        );
        let leading_bytes = trie.decode(leading_ids);
        let suffix = router
            .text
            .as_bytes()
            .strip_prefix(&*leading_bytes)
            .context("public router bytes disagree with its measured token prefix")?;
        ensure!(
            leading_bytes.ends_with(b"[MODE:"),
            "public routing prefix does not end at [MODE:"
        );
        ensure!(
            trie.decode(&router.token_ids[leading_ids.len()..]) == suffix,
            "router continuation differs from acknowledged tokens"
        );
        // The closing BPE may straddle the newline before Plan:. The relay
        // consumes that entire token in ModePlan and leaves earlier IDs in OrientTrunk.
        let mut label = suffix.to_vec();
        if !label.ends_with(b"]") {
            let id = plan.token_ids.first().copied().context("missing straddling mode BPE")?;
            ensure!((id as usize) < trie.vocab_size(), "unknown straddling mode BPE");
            let piece = trie.decode(&[id]);
            ensure!(piece.ends_with(b"]\n") && plan.text.as_bytes().starts_with(&piece),
                "mode continuation is not the recorded first plan BPE");
            label.extend_from_slice(&piece);
        }
        ensure!(
            literals
                .iter()
                .any(|literal| literal.text.as_bytes() == label)
                && label.strip_suffix(b"\n").unwrap_or(&label)
                    == format!(" {}]", expected_mode.as_str()).as_bytes(),
            "acknowledged label is outside the captured grammar for the forced mode"
        );
        utf8.update(leading_bytes);
        for id in leading_ids {
            ids.update(id.to_le_bytes());
        }
        let prefix_utf8_sha256 = format!("{:x}", utf8.finalize());
        let prefix_tokens_sha256 = format!("{:x}", ids.finalize());
        let spellings: Vec<_> = literals.iter().map(|l| (&l.text, &l.token_ids)).collect();
        let receipt = serde_json::to_vec(&(
            "portia-mode-label-grammar-v1",
            history_sha256,
            &prefix_utf8_sha256,
            &prefix_tokens_sha256,
            &allowed_modes,
            spellings,
        ))?;
        Ok(Self {
            allowed_modes,
            literals,
            history_sha256: history_sha256.to_owned(),
            prefix_utf8_sha256,
            prefix_tokens_sha256,
            grammar_sha256: format!("{:x}", Sha256::digest(receipt)),
        })
    }

    pub(super) fn verify_observed(&self, choice:&portia_runtime::CalibrationModeChoice, tokenizer:&TokenizerHarness)->Result<()> {
        ensure!(choice.legal.0.len()>=2 && choice.legal.0.iter().copied().map(WireModeLabel).eq(self.allowed_modes.iter().copied())
            && choice.legal.0.contains(&choice.mode) && !choice.token_ids.is_empty(),
            "completed routing label was not sampled under its actual competing modes");
        let text=tokenizer.tok_env().tok_trie().decode(&choice.token_ids);
        let label=format!(" {}]",choice.mode.as_str());
        ensure!(text==label.as_bytes() || text==format!("{label}\n").as_bytes(),"sampled routing BPE does not complete the recorded mode");
        Ok(())
    }

    pub(super) fn verify<'a>(
        &self,
        expected_mode: Mode,
        history_sha256: &str,
        prior: impl IntoIterator<Item = &'a EpisodeWireSpan>,
        [router, plan]: [&EpisodeWireSpan; 2],
        cursor: usize,
        tokenizer: &TokenizerHarness,
    ) -> Result<()> {
        ensure!(
            !self.allowed_modes.is_empty(),
            "captured ModeLabel grammar is empty"
        );
        let legal = LegalModeSet::new(self.allowed_modes.iter().map(|mode| mode.mode()));
        ensure!(*self == Self::measure(&legal, expected_mode, history_sha256, prior, [router, plan], cursor, tokenizer)?,
            "ModeLabel grammar witness differs from its tape, public prefix, or effective token IDs");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::relay::BankResolutionPolicy;
    use portia_core::SessionWritePolicy;
    use portia_sql::session::LiveSqlSessionDriver;

    #[test]
    fn two_scripted_branches_bind_the_pre_action_mask_to_their_physical_prefix() -> Result<()> {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE receipt(id INTEGER PRIMARY KEY);",
            SessionWritePolicy::YoloWrites,
        )?;
        let cold = driver.legal_modes()?;
        assert!(!cold.as_slice().contains(&Mode::Result));
        let mut events = Vec::new();
        for (mode, sql) in [
            (Mode::Probe, "SHOW TABLES;"),
            (Mode::Probe, "DESCRIBE receipt;"),
            (Mode::Read, "SELECT id FROM receipt;"),
        ] {
            let observation = driver.execute_turn(mode, sql, |_| unreachable!());
            assert!(observation.ok);
            events.push(portia_runtime::SessionEvent {
                mode,
                route: mode.route_tag(),
                payload: sql.into(),
                thinking: String::new(),
                plan: "Check.".into(),
                action: portia_core::relay::TypedTurnAction::parse_for_mode(mode, sql)?,
                observation,
                ask_widget: None,
            });
        }
        let observed = driver.legal_modes()?;
        assert!(observed.as_slice().contains(&Mode::Result));
        let mut mode_tokens = vec![b"[MODE:".to_vec()];
        mode_tokens.extend(Mode::ALL.map(|mode| format!(" {}", mode.as_str()).into_bytes()));
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&mode_tokens, b"<eos>")?;
        let mut prefix_digests = Vec::new();
        for (legality, chosen, events) in [
            (
                &cold,
                Mode::Probe,
                &events[..0],
            ),
            (
                &observed,
                Mode::Result,
                events.as_slice(),
            ),
        ] {
            let mut history_spans = portia_runtime::emit_replay_spans_for_episode(
                0,
                "List the receipt IDs.",
                portia_core::KvPrefillDisposition::ResetSessionKv,
                events,
                &BankResolutionPolicy::default(),
            )?;
            let mut turn = portia_runtime::emit_active_replay_spans_for_turn(
                events.len(),
                chosen,
                "",
                "Check.",
                "",
                &BankResolutionPolicy::default(),
            );
            for span in history_spans.iter_mut().chain(&mut turn) {
                span.token_ids = tokenizer.tokenize_str(&span.text);
            }
            let r = 1;
            let router = &turn[r];
            let cursor = router
                .token_ids
                .iter()
                .position(|id| tokenizer.tok_env().tok_trie().token(*id) == b"[MODE:")
                .unwrap();
            let prior = || history_spans.iter().chain(&turn[..r]);
            let history = format!("{:x}", Sha256::digest(b"test history"));
            let witness = ModeLabelGrammar::measure(
                legality,
                chosen,
                &history,
                prior(),
                [router, &turn[2]],
                cursor,
                &tokenizer,
            )?;
            let encoded = serde_json::to_value(&witness)?;
            assert_eq!(serde_json::to_value(Mode::Abstain)?, "Abstain");
            assert_eq!(serde_json::to_value(WireModeLabel(Mode::Abstain))?, "Hold");
            let restored: ModeLabelGrammar = serde_json::from_value(encoded.clone())?;
            restored.verify(chosen, &history, prior(), [router, &turn[2]], cursor, &tokenizer)?;
            let public_prefix: String = prior()
                .map(|span| span.text.as_str())
                .chain([router.text.split_once("[MODE:").unwrap().0, "[MODE:"])
                .collect();
            assert_eq!(
                restored.prefix_utf8_sha256,
                format!("{:x}", Sha256::digest(public_prefix.as_bytes()))
            );
            prefix_digests.push(restored.prefix_tokens_sha256.clone());
            assert_eq!(
                encoded["allowed_modes"],
                serde_json::to_value(
                    legality
                        .as_slice()
                        .iter()
                        .copied()
                        .map(Mode::as_str)
                        .collect::<Vec<_>>()
                )?
            );
            assert_eq!(restored.literals.len(), 2 * legality.as_slice().len());
            for literal in &restored.literals {
                let trie = tokenizer.tok_env().tok_trie();
                assert_eq!(
                    trie.decode(&literal.token_ids),
                    literal.text.as_bytes()
                );
                let suffix = if literal.text.ends_with('\n') { b"]\n".as_slice() } else { b"]".as_slice() };
                let label = literal.text.as_bytes().strip_suffix(suffix).unwrap();
                let (starter, rest) = literal.token_ids.split_first().unwrap();
                assert_eq!(trie.token(*starter), label);
                assert_eq!(trie.decode(rest), suffix);
            }
            assert!(restored
                .verify(chosen, &history, [&turn[2]], [router, &turn[2]], cursor, &tokenizer)
                .is_err());
            let mut forged_literal = encoded.clone();
            forged_literal["literals"][0]["text"] = " FORGED]".into();
            let mut forged_token = encoded;
            forged_token["literals"][0]["token_ids"][0] = 1_u32.into();
            for forged in [forged_literal, forged_token] {
                let forged: ModeLabelGrammar = serde_json::from_value(forged)?;
                assert!(forged
                    .verify(chosen, &history, prior(), [router, &turn[2]], cursor, &tokenizer)
                    .is_err());
            }
        }
        assert_ne!(prefix_digests[0], prefix_digests[1]);
        Ok(())
    }
}
