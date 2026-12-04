//! Verify operational SQL against the live grammar at its real discovery/consent cursor.

use anyhow::{bail, ensure, Context, Result};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::GrammarCartridgeSpec;
use portia_nursery::procedural_sql::ReferenceTurnStep;
use portia_sql::session::LiveSqlSessionDriver;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

pub struct ReferenceSqlGrammar {
    tokenizer: TokenizerHarness,
    // A live tree revisits the same discovery state across rooms/checkpoints. Bound the cache
    // to that tree; equal text in different grammar specializations must be checked separately.
    checked: BTreeMap<std::sync::Arc<String>, (GrammarVerifier, BTreeSet<String>)>,
}

impl ReferenceSqlGrammar {
    pub(in crate::nursery_cmd::scenario_tree) fn new() -> Result<Self> {
        Ok(Self::with_tokenizer(TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?))
    }

    pub fn with_tokenizer(tokenizer: TokenizerHarness) -> Self {
        Self { tokenizer, checked: BTreeMap::new() }
    }

    pub fn verifier(&mut self, source: std::sync::Arc<String>) -> Result<&GrammarVerifier> {
        self.verifier_for(source).map(|(verifier, _)| &*verifier)
    }

    fn verifier_for(&mut self, source: std::sync::Arc<String>) -> Result<&mut (GrammarVerifier, BTreeSet<String>)> {
        Ok(match self.checked.entry(source) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let grammar = GrammarUnderTest::Lark(entry.key().as_ref().clone());
                let verifier = GrammarVerifier::with_limits(
                    self.tokenizer.clone(),
                    grammar,
                    lark_bpe_proptest::worker_parser_limits(),
                )?;
                entry.insert((verifier, BTreeSet::new()))
            }
        })
    }

    pub fn check(
        &mut self,
        driver: &mut LiveSqlSessionDriver,
        step: &ReferenceTurnStep,
    ) -> Result<()> {
        let (_, closing) =
            portia_core::relay::format_assistant_turn_payload_framing("", step.mode, "", "");
        let body = format!("{}{closing}", step.payload);
        let GrammarCartridgeSpec::LarkGrammar(source) = driver.payload_grammar_spec(step.mode)? else {
            bail!("expected a mounted {:?} grammar", step.mode);
        };
        let (verifier, payloads) = self.verifier_for(source)
            .with_context(|| format!("compiling mounted {:?} grammar", step.mode))?;
        if !payloads.contains(&body) {
            let verdict = verifier.verify_string_greedy(&body)?;
            ensure!(verdict.is_accepted(),
                "mounted {:?} grammar disallows the reference: {verdict:?}; payload {:?}", step.mode, step.payload);
            payloads.insert(body.clone());
        }
        Ok(())
    }
}
