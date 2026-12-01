//! Verify operational SQL against the live grammar at its real discovery/consent cursor.

use anyhow::{bail, ensure, Context, Result};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::GrammarCartridgeSpec;
use portia_nursery::procedural_sql::ReferenceTurnStep;
use portia_sql::session::LiveSqlSessionDriver;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

pub(super) struct ReferenceSqlGrammar {
    tokenizer: TokenizerHarness,
    // A live tree revisits the same discovery state across rooms/checkpoints. Bound the cache
    // to that tree; equal text in different grammar specializations must be checked separately.
    checked: BTreeMap<std::sync::Arc<String>, (GrammarVerifier, BTreeSet<String>)>,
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
        let (_, closing) =
            portia_core::relay::format_assistant_turn_payload_framing("", step.mode, "");
        let body = format!("{}{closing}", step.payload);
        let GrammarCartridgeSpec::LarkGrammar(source) = driver.payload_grammar_spec(step.mode)? else {
            bail!("expected a mounted {:?} grammar", step.mode);
        };
        let (verifier, payloads) = match self.checked.entry(source) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let grammar = GrammarUnderTest::Lark(entry.key().as_ref().clone());
                let verifier = GrammarVerifier::new(self.tokenizer.clone(), grammar)
                    .with_context(|| {
                        format!("compiling mounted {:?} grammar", step.mode)
                    })?;
                entry.insert((verifier, BTreeSet::new()))
            }
        };
        if !payloads.contains(&body) {
            let verdict = verifier.verify_string_greedy(&body)?;
            ensure!(verdict.is_accepted(),
                "mounted {:?} grammar disallows the reference: {verdict:?}; payload {:?}", step.mode, step.payload);
            payloads.insert(body.clone());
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
    fn published_eval_and_calibration_references_accept_straddled_bpe() -> Result<()> {
        let banks = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
        for file in ["eval_standard_216n.json", "calibration_operational_24w_colleague.json"] {
            let bank = super::super::load_scenario_bank_json(&banks.join(file))?;
            for tree in &bank.trees {
                let mut verifier = ReferenceSqlGrammar {
                    tokenizer: TokenizerHarness::synthetic_byte_bpe(
                        &[b"SELECT ".to_vec(), b" FROM ".to_vec(), b" WHERE ".to_vec(), b" JOIN ".to_vec(), b"rows".to_vec()],
                        b"<eos>",
                    )?,
                    checked: BTreeMap::new(),
                };
                for node in &tree.nodes {
                    replay_lineage_checking_target_steps(tree, node.node_id(), |driver, index, step| {
                        verifier.check(driver, step).with_context(|| format!(
                            "{file} tree {} node {} step {index}", tree.tree_id, node.node_id()))
                    })?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mounted_sql_references_cover_all_operational_projections_in_both_partitions() -> Result<()> {
        let mut projections = Vec::new();
        for frontier in [
            DispatchFrontier::ShiftComplete,
            DispatchFrontier::IngestLagging,
        ] {
            for observed_miss in [false, true] {
                projections.push(DbProjectionOp::Dispatch {
                    frontier,
                    observed_miss,
                });
            }
        }
        for evidence in [
            ReceiptEvidence::LinkedPosted,
            ReceiptEvidence::LinkedMissing,
            ReceiptEvidence::UnlinkedMovement,
            ReceiptEvidence::OffDatabase,
        ] {
            projections.push(DbProjectionOp::Receiving { evidence });
        }
        use portia_nursery::procedural_sql::StatementRecipientStorage::{InAccountDirectory, OnStatement};
        projections.extend([OnStatement, InAccountDirectory]
            .map(|statement_recipient| DbProjectionOp::WorkspaceDirectory { statement_recipient }));
        for axis in [false, true] {
            projections.extend([
                DbProjectionOp::Billing {
                    retained_history: axis,
                },
                DbProjectionOp::Cohort {
                    unfinished_jobs: axis,
                },
                DbProjectionOp::CohortRollup {
                    window_scoped_cap: axis,
                },
            ]);
            for other in [false, true] {
                projections.push(DbProjectionOp::Rollup { retry_fanout: axis, period_closed: other });
                projections.push(DbProjectionOp::Workspace { open_invoice: axis, staging_failure: other });
            }
        }
        let mut cases: Vec<_> = projections.into_iter().map(|op| (op, 77)).collect();
        // Same hub, feed and eventual closing event. Only the answer to the
        // grounded scope question changes from a covered-slice report to a hold.
        cases.push((DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::IngestLagging, observed_miss: false,
        }, 180_077));
        let checkpoint = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER")
            .map(|path| TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path)))
            .transpose()?;
        let mut failures = Vec::new();
        for partition in [
            WorldPartition::HeldOutEval,
            WorldPartition::CalibrationTrain,
        ] {
            for &(projection, seed) in &cases {
                if partition == WorldPartition::HeldOutEval && matches!(projection, DbProjectionOp::WorkspaceDirectory { .. }) { continue; }
                let world = ProceduralSqlWorld::try_from_causal(
                    partition,
                    seed,
                    CausalWorldState {
                        disturbances: Default::default(),
                        projection,
                        operational_rows: 160u16.try_into()?,
                    },
                )?;
                let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
                let mut verifier = ReferenceSqlGrammar::new()?;
                if let Some(tokenizer) = &checkpoint {
                    verifier.tokenizer = tokenizer.clone();
                }
                for node in &tree.nodes {
                    replay_lineage_checking_target_steps(
                        &tree,
                        node.node_id(),
                        |driver, index, step| {
                            if let Err(err) = verifier.check(driver, step) {
                                failures.push(format!(
                                    "{partition:?} {projection:?} seed {seed} beat {} step {index}: {err:#}",
                                    node.node_id()
                                ));
                            }
                            Ok(())
                        },
                    )?;
                }
            }
        }
        ensure!(failures.is_empty(), "{}", failures.join("\n"));
        Ok(())
    }
}
