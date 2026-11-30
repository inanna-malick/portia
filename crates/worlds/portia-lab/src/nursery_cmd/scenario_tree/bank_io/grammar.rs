//! Verify operational SQL against the live grammar at its real discovery/consent cursor.

use anyhow::{bail, ensure, Context, Result};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_nursery::procedural_sql::ReferenceTurnStep;
use portia_sql::session::LiveSqlSessionDriver;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

pub(super) struct ReferenceSqlGrammar {
    tokenizer: TokenizerHarness,
    // A live tree revisits the same discovery state across rooms/checkpoints. Bound the cache
    // to that tree; equal text in different grammar specializations must be checked separately.
    checked: BTreeMap<String, (GrammarVerifier, BTreeSet<String>)>,
}

impl ReferenceSqlGrammar {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            tokenizer: TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?,
            checked: BTreeMap::new(),
        })
    }

    pub(super) fn check(
        &mut self,
        driver: &mut LiveSqlSessionDriver,
        step: &ReferenceTurnStep,
    ) -> Result<()> {
        if !matches!(step.mode, Mode::Read | Mode::Write) {
            return Ok(());
        }
        let (_, closing) =
            portia_core::relay::format_assistant_turn_payload_framing("", step.mode, "");
        let body = format!("{}{closing}", step.payload);
        // A published bank has no model restriction. Cover one live selector per distinct tier.
        let original_tier = driver.read_grammar_tier();
        for model in ["2b-base", "4b-base"] {
            driver.configure_for_model(model);
            let tier = driver.read_grammar_tier();
            let selected = driver.payload_grammar_spec(step.mode);
            driver.set_read_grammar_tier(original_tier);
            let GrammarCartridgeSpec::LarkGrammar(source) = selected? else {
                bail!("expected a mounted {:?} SQL grammar for {model}", step.mode);
            };
            let (verifier, payloads) = match self.checked.entry(source) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let grammar = GrammarUnderTest::Lark(entry.key().clone());
                    let verifier = GrammarVerifier::new(self.tokenizer.clone(), grammar)
                        .with_context(|| {
                            format!("compiling mounted {:?} {tier:?} grammar", step.mode)
                        })?;
                    entry.insert((verifier, BTreeSet::new()))
                }
            };
            if !payloads.contains(&body) {
                let verdict = verifier.verify_string_greedy(&body)?;
                ensure!(verdict.is_accepted(),
                    "mounted {:?} {tier:?} grammar ({model}) disallows the reference: {verdict:?}; SQL {:?}", step.mode, step.payload);
                payloads.insert(body.clone());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_nursery::procedural_sql::{
        replay_lineage_checking_target_steps, tree::try_operational_tree, CausalWorldState,
        DbProjectionOp, DispatchFrontier, InteractionChannel, ProceduralSqlWorld, ReceiptEvidence,
        WorldPartition,
    };

    #[test]
    fn mounted_sql_references_cover_every_operational_family_and_both_cohort_models() -> Result<()>
    {
        // Both governors are needed to exercise the unapproved/approved writes on actual
        // inherited SQLite state. Inputs within each projection are varied by normal bank replay.
        let projections = [
            DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::IngestLagging,
                observed_miss: false,
            },
            DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::OffDatabase,
            },
            DbProjectionOp::Billing {
                retained_history: true,
            },
            DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
            DbProjectionOp::CohortRollup {
                window_scoped_cap: true,
            },
            DbProjectionOp::Rollup { retry_fanout: true },
            DbProjectionOp::Workspace {
                open_invoice: false,
            },
            DbProjectionOp::Workspace { open_invoice: true },
        ];
        let mut failures = Vec::new();
        for projection in projections {
            let world = ProceduralSqlWorld::try_from_causal(
                WorldPartition::HeldOutEval,
                77,
                CausalWorldState {
                    projection,
                    operational_rows: 160u16.try_into()?,
                },
            )?;
            let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
            let mut verifier = ReferenceSqlGrammar::new()?;
            for node in &tree.nodes {
                replay_lineage_checking_target_steps(
                    &tree,
                    node.node_id(),
                    |driver, index, step| {
                        if let Err(err) = verifier.check(driver, step) {
                            failures.push(format!(
                                "{projection:?} beat {} step {index}: {err:#}",
                                node.node_id()
                            ));
                        }
                        Ok(())
                    },
                )?;
            }
        }
        ensure!(failures.is_empty(), "{}", failures.join("\n"));
        Ok(())
    }
}
