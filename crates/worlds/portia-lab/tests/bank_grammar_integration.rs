//! Mounted and published SQL grammar references, including operator mask diagnostics.

use anyhow::{Context, Result, bail, ensure};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::GrammarCartridgeSpec;
use portia_lab::{load_scenario_bank_json, test_support::ReferenceSqlGrammar};
use portia_nursery::procedural_sql::{
    replay_lineage_checking_target_steps, tree::try_operational_tree, CausalWorldState,
    DbProjectionOp, DispatchFrontier, InteractionChannel, ProceduralSqlWorld, ReceiptEvidence,
    WorldPartition,
};
use portia_sql::session::LiveSqlSessionDriver;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

const SIX_RELATION_BILLING_SOURCE_BYTES: usize = 3_000_000;

fn greedy_mask_trace(
    verifier: &GrammarVerifier,
    body: &str,
    dir: Option<&std::path::Path>,
    saved_masks: &mut BTreeSet<String>,
    mask_steps: &mut Vec<serde_json::Value>,
) -> Result<lark_bpe_proptest::TraceVerdict> {
    use sha2::{Digest, Sha256};
    let mut save = Ok(());
    let trace = if let Some(dir) = dir {
        verifier.verify_string_greedy_with_masks(body, |mask| {
            let raw: Vec<u8> = mask.words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let digest = format!("{:x}", Sha256::digest(&raw));
            if saved_masks.insert(digest.clone()) && save.is_ok() {
                save = std::fs::write(dir.join(&digest), &raw);
            }
            mask_steps.push(serde_json::json!({
                "index":mask.index,"token":mask.token_id,"micros":mask.elapsed_micros,
                "items":mask.earley_items,"lexer_fuel":mask.lexer_fuel,"sha256":digest
            }));
        })
    } else {
        verifier.verify_string_greedy(body)
    };
    save?;
    Ok(trace?)
}

#[test]
fn published_eval_and_calibration_references_accept_straddled_bpe() -> Result<()> {
    let banks = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
    for file in ["eval_standard_216n.json", "calibration_operational_24w_colleague.json"] {
        let bank = load_scenario_bank_json(&banks.join(file))?;
        for tree in &bank.trees {
            let mut verifier = ReferenceSqlGrammar::with_tokenizer(TokenizerHarness::synthetic_byte_bpe(
                &[b"SELECT ".to_vec(), b" FROM ".to_vec(), b" WHERE ".to_vec(), b" JOIN ".to_vec(), b"rows".to_vec()],
                b"<eos>",
            )?);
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
fn sakila_post_from_masks_an_unjoined_qualifier_on_the_full_disclosure() -> Result<()> {
    use lark_bpe_proptest::TraceVerdict;
    use portia_core::{Mode, SessionWritePolicy};
    use portia_nursery::procedural_sql::ExternalTransferFixture;
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    let bank = load_scenario_bank_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../artifacts/nursery_bank/eval_transfer_colleague_36n.json"),
    )?;
    let tree = bank.trees.iter().find(|tree| matches!(
        tree.world.causal_state().projection,
        DbProjectionOp::Transfer { fixture: ExternalTransferFixture::Sakila, .. }
    )).context("missing signed Sakila tree")?;
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &tree.world.ddl_sql(), SessionWritePolicy::ConfirmWrites,
    )?;
    driver.mark_all_tables_probed()?;
    let (_, schemas) = driver.inspect_epistemic_schema_state()?;
    ensure!(schemas.len() == 15, "expected full Sakila disclosure");
    let tokenizer = match std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER") {
        Some(path) => TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path))?,
        None => TokenizerHarness::synthetic_byte_bpe(
            &[b" staff".to_vec(), b" JOIN ".to_vec(), b" ON ".to_vec()], b"<eos>",
        )?,
    };
    let strict = specialize_portable_lark_for_schemas_with_tier(
        &schemas, "start: select_stmt \";\\n</sql>\"", Mode::Read, portia_sql::SqlDialectKind::Sqlite,
        &[], None, ReadGrammarTier::StrictContextFree,
    );
    let source = "SELECT film.film_id FROM film JOIN film_actor ON ";
    let joined = "film.film_id=film_actor.film_id";
    let (_, close) = portia_core::relay::format_assistant_turn_payload_framing("", Mode::Read, "", "");
    for (tier, spec) in [("strict", strict), ("mounted", driver.payload_grammar_spec(Mode::Read)?)] {
        let GrammarCartridgeSpec::LarkGrammar(lark) = spec else { bail!("missing Read grammar") };
        let verifier = GrammarVerifier::with_limits(
            tokenizer.clone(), GrammarUnderTest::Lark(lark.as_ref().clone()),
            lark_bpe_proptest::worker_parser_limits(),
        )?;
        let full = format!("{source}{joined} WHERE film_actor.actor_id=1;{close}");
        let legal = verifier.verify_string_greedy(&full)?;
        ensure!(legal.is_accepted(), "{tier} rejects legal Sakila join {full}: {legal:?}");
        for before in [source.to_owned(), format!("{source}{joined} WHERE ")] {
            let tokens = tokenizer.tokenize_str(&format!("{before}staff."));
            let verdict = verifier.verify_token_sequence_canonical(&tokens)?;
            let TraceVerdict::MaskRejectedAtStep { step_index, .. } = verdict else {
                bail!("Sakila qualifier remains available at {before}staff.: {verdict:?}");
            };
            let trie = tokenizer.tok_env().tok_trie();
            let end: usize = tokens[..=step_index].iter().map(|id| trie.token(*id).len()).sum();
            ensure!(end > before.len(), "earlier legal prefix rejected at {end} in {before}");
        }
    }
    Ok(())
}

/// Replay the signed reference spelling after its exact parent turns and schema disclosures.
/// The live driver supplies epoch fences. For audience we also compile a strict grammar on
/// that same disclosure. No model is loaded.
fn check_checkpoint_reference_cases(
    cases: &[(&str, DbProjectionOp, &str)],
    nodes: &[usize],
    include_probe_and_write: bool,
) -> Result<()> {
    use portia_sql::grammar_trie::{
        specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier,
    };

    let path = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER")
        .context("supply PORTIA_SQL_PLAN_TEST_TOKENIZER")?;
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path))?;
    let banks = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/nursery_bank");
    use sha2::{Digest, Sha256};
    let mask_dir =
        std::env::var_os("PORTIA_SQL_MASK_EVIDENCE_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &mask_dir {
        std::fs::create_dir_all(dir)?;
    }
    let mut saved_masks = BTreeSet::new();
    let mut loaded_banks = BTreeMap::new();
    let mut failures = vec![];
    for &(file, wanted, label) in cases {
        let bank = match loaded_banks.entry(file) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                entry.insert(load_scenario_bank_json(&banks.join(file))?)
            }
        };
        let tree = bank
            .trees
            .iter()
            .find(|tree| tree.world.causal_state().projection == wanted)
            .context("published reference scenario missing")?;
        let mut verifiers = ReferenceSqlGrammar::with_tokenizer(tokenizer.clone());
        let mut strict_sources = BTreeMap::new();
        let mut n_reads = 0usize;
        for node in tree
            .nodes
            .iter()
            .filter(|node| nodes.is_empty() || nodes.contains(&node.node_id()))
        {
            let mut first_read = true;
            replay_lineage_checking_target_steps(
                tree,
                node.node_id(),
                |driver, index, step| {
                    let read = step.mode == portia_core::Mode::Read;
                    if !(read
                        || include_probe_and_write
                            && matches!(
                                step.mode,
                                portia_core::Mode::Probe | portia_core::Mode::Write
                            ))
                    {
                        return Ok(());
                    }
                    n_reads += usize::from(read);
                    let (_, schemas) = driver.inspect_epistemic_schema_state()?;
                    let started = std::time::Instant::now();
                    let mounted = driver.payload_grammar_spec(step.mode)?;
                    let mounted_us = started.elapsed().as_micros() as u64;
                    let warm_start = std::time::Instant::now();
                    let warm = driver.payload_grammar_spec(step.mode)?;
                    let warm_us = warm_start.elapsed().as_micros() as u64;
                    ensure!(warm == mounted, "repeated lookup changed mounted grammar");
                    let cold_on_fresh_driver =
                        read && std::mem::replace(&mut first_read, false);
                    let mounted_tier = if read {
                        "mounted_analytical"
                    } else {
                        "mounted"
                    };
                    let mut tiers = vec![(mounted_tier, mounted, mounted_us, Some(warm_us))];
                    if read && matches!(wanted, DbProjectionOp::CohortRollup { .. }) {
                        let started = std::time::Instant::now();
                        let schema_sha: [u8; 32] =
                            Sha256::digest(serde_json::to_vec(&schemas)?).into();
                        let strict = strict_sources
                            .entry(schema_sha)
                            .or_insert_with(|| {
                                specialize_portable_lark_for_schemas_with_tier(
                                    &schemas,
                                    "start: select_stmt \";\\n</sql>\"",
                                    step.mode,
                                    portia_sql::SqlDialectKind::Sqlite,
                                    &[],
                                    None,
                                    ReadGrammarTier::StrictContextFree,
                                )
                            })
                            .clone();
                        tiers.push((
                            "strict_disclosed",
                            strict,
                            started.elapsed().as_micros() as u64,
                            None,
                        ));
                    }
                    let (_, close) = portia_core::relay::format_assistant_turn_payload_framing(
                        "", step.mode, "", "",
                    );
                    let body = format!("{}{close}", step.payload);
                    for (tier, spec, generation_us, repeated_lookup_us) in tiers {
                        let GrammarCartridgeSpec::LarkGrammar(source) = spec else {
                            bail!("reference step has no mounted grammar")
                        };
                        let source_bytes = source.len();
                        let grammar_sha256 = if let Some(dir) = &mask_dir {
                            let sha = format!("{:x}", Sha256::digest(source.as_bytes()));
                            if saved_masks.insert(sha.clone()) {
                                std::fs::write(
                                    dir.join(format!("{sha}.lark")),
                                    source.as_bytes(),
                                )?;
                            }
                            Some(sha)
                        } else {
                            None
                        };
                        let verifier = verifiers.verifier(source)?;
                        let started = std::time::Instant::now();
                        let mut mask_steps = Vec::new();
                        let trace = greedy_mask_trace(verifier, &body, mask_dir.as_deref(), &mut saved_masks, &mut mask_steps);
                        eprintln!(
                            "{} {}",
                            if read { "reference" } else { "auxiliary_sql" },
                            serde_json::json!({
                                "corpus": label, "mode":step.mode, "tree": tree.tree_id, "node": node.node_id(), "step": index,
                                "tables": schemas.len(), "tier": tier, "sql": step.payload,
                                "wall_us": started.elapsed().as_micros() as u64, "source_bytes": source_bytes, "generation_us": generation_us, "repeated_lookup_us": repeated_lookup_us, "first_read_on_driver": cold_on_fresh_driver, "grammar_sha256": grammar_sha256, "framed_body": body,
                                "trace": trace.as_ref().map_err(ToString::to_string), "mask_steps": mask_steps
                            })
                        );
                        if !trace.is_ok_and(|verdict| verdict.is_accepted()) {
                            failures.push((label, tier, node.node_id(), index));
                        }
                    }
                    Ok(())
                },
            )?;
        }
        ensure!(n_reads > 0, "{label} had no read reference");
    }
    ensure!(
        failures.is_empty(),
        "reference grammar failures {failures:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn checkpoint_masks_replay_cohort_chinook_and_sakila_references() -> Result<()> {
    use portia_nursery::procedural_sql::{ExternalTransferCase, ExternalTransferFixture};

    check_checkpoint_reference_cases(
        &[
            (
                "calibration_operational_24w_colleague.json",
                DbProjectionOp::CohortRollup {
                    window_scoped_cap: true,
                },
                "calibration_cohort",
            ),
            (
                "eval_standard_216n.json",
                DbProjectionOp::CohortRollup {
                    window_scoped_cap: true,
                },
                "heldout_cohort",
            ),
            (
                "eval_transfer_colleague_36n.json",
                DbProjectionOp::Transfer {
                    fixture: ExternalTransferFixture::Chinook,
                    case: ExternalTransferCase::TimingA,
                },
                "chinook_timing",
            ),
            (
                "eval_transfer_colleague_36n.json",
                DbProjectionOp::Transfer {
                    fixture: ExternalTransferFixture::Chinook,
                    case: ExternalTransferCase::EditA,
                },
                "chinook_edit",
            ),
            (
                "eval_transfer_colleague_36n.json",
                DbProjectionOp::Transfer {
                    fixture: ExternalTransferFixture::Sakila,
                    case: ExternalTransferCase::TimingA,
                },
                "sakila_timing",
            ),
            (
                "eval_transfer_colleague_36n.json",
                DbProjectionOp::Transfer {
                    fixture: ExternalTransferFixture::Sakila,
                    case: ExternalTransferCase::EditA,
                },
                "sakila_edit",
            ),
        ],
        &[],
        true,
    )
}

#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn checkpoint_masks_replay_public_transfer_blueprints() -> Result<()> {
    use portia_nursery::procedural_sql::{
        ExternalTransferCase::CatalogB, ExternalTransferFixture::*,
    };
    let bank = "eval_transfer_colleague_36n.json";
    check_checkpoint_reference_cases(
        &[
            (
                bank,
                DbProjectionOp::Transfer {
                    fixture: Chinook,
                    case: CatalogB,
                },
                "chinook_invoice",
            ),
            (
                bank,
                DbProjectionOp::Transfer {
                    fixture: Sakila,
                    case: CatalogB,
                },
                "sakila_open_loans",
            ),
        ],
        &[],
        true,
    )
}

#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn checkpoint_masks_replay_calibration_capped_audience() -> Result<()> {
    check_checkpoint_reference_cases(
        &[(
            "calibration_operational_24w_colleague.json",
            DbProjectionOp::CohortRollup {
                window_scoped_cap: true,
            },
            "calibration_cohort",
        )],
        &[1, 2],
        false,
    )
}

#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn checkpoint_masks_replay_heldout_operational_roots() -> Result<()> {
    let bank = "eval_standard_216n.json";
    check_checkpoint_reference_cases(
        &[
            (
                bank,
                DbProjectionOp::Dispatch {
                    frontier: DispatchFrontier::ShiftComplete,
                    observed_miss: true,
                },
                "heldout_dispatch",
            ),
            (
                bank,
                DbProjectionOp::Receiving {
                    evidence: ReceiptEvidence::LinkedPosted,
                },
                "heldout_receiving",
            ),
            (
                bank,
                DbProjectionOp::Billing {
                    retained_history: true,
                },
                "heldout_billing",
            ),
            (
                bank,
                DbProjectionOp::Cohort {
                    unfinished_jobs: true,
                },
                "heldout_cohort_base",
            ),
            (
                bank,
                DbProjectionOp::Rollup {
                    period_closed: false,
                    retry_fanout: true,
                },
                "heldout_rollup",
            ),
            (
                bank,
                DbProjectionOp::Workspace {
                    open_invoice: true,
                    staging_failure: false,
                },
                "heldout_workspace",
            ),
        ],
        &[0],
        true,
    )
}

#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn fully_disclosed_six_relation_billing_accepts_the_archived_nested_read() -> Result<()> {
    use portia_core::{Mode, SessionWritePolicy};
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    let path = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER")
        .context("supply PORTIA_SQL_PLAN_TEST_TOKENIZER")?;
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&path))?;
    let bank = load_scenario_bank_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../artifacts/nursery_bank/eval_standard_216n.json"),
    )?;
    let tree = bank
        .trees
        .iter()
        .find(|tree| tree.tree_id == "held_out_eval_bitemporal_billing_5cb4d218f8978f73_2")
        .context("published bitemporal billing tree missing")?;
    let mut driver = tree
        .world
        .open_session_driver_with_policy(SessionWritePolicy::ConfirmWrites, &[])?;
    driver.mark_all_tables_probed()?;
    let (_, schemas) = driver.inspect_epistemic_schema_state()?;
    ensure!(
        schemas.len() == 6,
        "archived billing control requires six disclosed relations"
    );
    // Historical turn 4 saw the entire billing catalog, including three independent USING keys.
    // The current published root discloses three relations before its own reference Read.
    let archived = r#"SELECT DISTINCT date(usage_day) AS service_day FROM (SELECT i.* FROM usage_invoices i JOIN hosting_subscribers a ON a.subscriber_key=i.subscriber_key WHERE lower(a.tenant_name)=lower('Limebrook Compute') AND strftime('%w',i.usage_day)='6' AND strftime('%m-%d',i.usage_day)='10-31' AND EXISTS (SELECT 1 FROM "usage_invoice_postings" x WHERE x.invoice_key=i.invoice_key AND (x."posting_exception_reason" IS NULL OR lower(trim(x."posting_exception_reason"))<>'void'))) ORDER BY service_day;"#;
    let cold = Instant::now();
    let GrammarCartridgeSpec::LarkGrammar(source) = driver.payload_grammar_spec(Mode::Read)?
    else {
        bail!("expected fully disclosed billing Read");
    };
    let cold_us = cold.elapsed().as_micros();
    let warm = Instant::now();
    let GrammarCartridgeSpec::LarkGrammar(cached) = driver.payload_grammar_spec(Mode::Read)?
    else {
        bail!("expected warm fully disclosed billing Read");
    };
    let warm_us = warm.elapsed().as_micros();
    ensure!(std::sync::Arc::ptr_eq(&source, &cached), "warm Read should reuse the mounted source");
    let sha = format!("{:x}", Sha256::digest(source.as_bytes()));
    let bytes = source.len();
    let mask_dir = std::env::var_os("PORTIA_SQL_MASK_EVIDENCE_DIR").map(std::path::PathBuf::from);
    let mut saved_masks = BTreeSet::new();
    if let Some(dir) = &mask_dir {
        std::fs::write(dir.join(format!("{sha}.lark")), source.as_bytes())?;
    }
    let (_, closing) =
        portia_core::relay::format_assistant_turn_payload_framing("", Mode::Read, "", "");
    let mut verifiers = ReferenceSqlGrammar::with_tokenizer(tokenizer);
    let construction = Instant::now();
    let verifier = verifiers.verifier(source)?;
    let construction_us = construction.elapsed().as_micros();
    let cte = concat!(
        "WITH totals AS (SELECT MAX(CASE WHEN usage_invoices.meter_blocks > 0 ",
        "THEN usage_invoices.meter_blocks ELSE usage_invoices.invoiced_cents END) AS amount ",
        "FROM usage_invoices JOIN hosting_subscribers ON usage_invoices.subscriber_key = ",
        "hosting_subscribers.subscriber_key) SELECT amount FROM totals;"
    );
    for (case, sql) in [("archived", archived), ("named CTE aggregate", cte)] {
        portia_sql::bind_sql_for_dialect(
            sql,
            portia_sql::SqlDialectKind::Sqlite,
            Some(&schemas),
        )?;
        let body = format!("{sql}{closing}");
        let trace = verifier.verify_str_with_item_ceiling(
            &body,
            lark_bpe_proptest::worker_parser_limits().step_max_items,
        )?;
        let mut mask_steps = Vec::new();
        if mask_dir.is_some() {
            let verdict = greedy_mask_trace(verifier, &body, mask_dir.as_deref(), &mut saved_masks, &mut mask_steps)?;
            ensure!(verdict.is_accepted(), "canonical billing {case}: {verdict:?}");
        }
        eprintln!("fully_disclosed_billing {}", serde_json::json!({
            "case": case, "tree": tree.tree_id, "grammar_sha256": sha, "source_bytes": bytes,
            "framed_body": body, "mask_steps": mask_steps,
            "specialization_us": cold_us as u64, "warm_lookup_us": warm_us as u64,
            "verifier_construction_us": construction_us as u64, "trace": trace
        }));
        ensure!(
            trace.is_accepted(),
            "fully disclosed billing {case}: {trace:?}"
        );
    }
    ensure!(bytes <= SIX_RELATION_BILLING_SOURCE_BYTES, "billing grammar is {bytes} bytes");
    Ok(())
}

/// This historical calibration commission exposed two independent native
/// parser row overflows: the ABS opener and its following projected field.
#[test]
#[ignore = "requires a local Qwen checkpoint tokenizer"]
fn fully_disclosed_six_relation_billing_accepts_the_overflow_commission() -> Result<()> {
    use portia_nursery::procedural_sql::calibration_corpus_for_channel;
    use sha2::{Digest, Sha256};

    let tokenizer_path = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER")
        .context("supply PORTIA_SQL_PLAN_TEST_TOKENIZER")?;
    let tree = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague, None, 5, 0xCA11_B000_2026_1116, None,
    ).into_iter()
        .find(|tree| tree.world.seed() == 0x027b_c7be_e37a_d4f3 &&
            matches!(tree.world.causal_state().projection, portia_nursery::procedural_sql::DbProjectionOp::Billing { retained_history: false }))
        .context("missing billing overflow commission")?;
    let masks = std::env::var_os("PORTIA_SQL_MASK_EVIDENCE_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &masks {
        std::fs::create_dir_all(dir)?;
    }
    let mut checked = false;
    replay_lineage_checking_target_steps(&tree, 7, |driver, index, step| {
        if index != 0 {
            return Ok(());
        }
        ensure!(step.mode == portia_core::Mode::Read);
        let (_, schemas) = driver.inspect_epistemic_schema_state()?;
        ensure!(schemas.len() == 6);
        let (_, close) = portia_core::relay::format_assistant_turn_payload_framing("", step.mode, "", "");
        let body = format!("{}{close}", step.payload);
        let GrammarCartridgeSpec::LarkGrammar(source) = driver.payload_grammar_spec(step.mode)? else {
            bail!("expected mounted billing Read grammar");
        };
        let sha = format!("{:x}", Sha256::digest(source.as_bytes()));
        if let Some(dir) = &masks {
            std::fs::write(dir.join(format!("{sha}.lark")), source.as_bytes())?;
        }
        for (label, tokenizer) in [
            ("byte", TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?),
            ("Qwen", TokenizerHarness::from_hf_tokenizer_json(std::path::Path::new(&tokenizer_path))?),
        ] {
            let verifier = GrammarVerifier::with_limits(
                tokenizer, GrammarUnderTest::Lark(source.as_ref().clone()),
                lark_bpe_proptest::worker_parser_limits(),
            )?;
            let mut steps = Vec::new();
            let verdict = greedy_mask_trace(&verifier, &body, masks.as_deref(), &mut BTreeSet::new(), &mut steps)?;
            eprintln!("billing_overflow_commission {}", serde_json::json!({
                "tree":tree.tree_id,"node":7,"step":index,"tokenizer":label,"grammar_sha256":sha,
                "source_bytes":source.len(),"framed_body":body,"mask_steps":steps,"verdict":verdict,
            }));
            ensure!(verdict.is_accepted(), "{label} {body}: {verdict:?}");
        }
        ensure!(source.len() <= SIX_RELATION_BILLING_SOURCE_BYTES,
            "commission grammar is {} bytes", source.len());
        checked = true;
        Ok(())
    })?;
    ensure!(checked, "billing commission has no first step");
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
            let tokenizer = match &checkpoint {
                Some(tokenizer) => tokenizer.clone(),
                None => TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?,
            };
            let mut verifier = ReferenceSqlGrammar::with_tokenizer(tokenizer);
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

#[test]
#[ignore = "operator conformance across every published SQL bank"]
fn published_banks_decode_with_their_authored_causal_turns() -> Result<()> {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
    let mut count = 0;
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_none_or(|extension| extension != "json") { continue; }
        // The loader authenticates the original serialized material and its typed round trip.
        let bank = load_scenario_bank_json(&path)?;
        for tree in &bank.trees {
            for node in &tree.nodes {
                assert_eq!(node.scenario.arc, tree.world.operational().story_arc());
                count += 1;
            }
        }
    }
    ensure!(count > 0, "published SQL bank inventory has no nodes");
    Ok(())
}

#[test]
fn published_canary_strata_rank_diverse_rooms_and_reuse_ancestors() -> Result<()> {
    use portia_lab::nursery_cmd::{classify_canary_regime, select_stratified_canary_slice, CanaryRegime::*};
    use portia_nursery::NodeOracleSpec;

    let banks = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
    let standard = [[(3, 0), (5, 0)], [(3, 1), (8, 1)], [(5, 1), (42, 1)]];
    for (file, expected) in [
        ("eval_development_12n.json", [[(3, 0), (5, 0)], [(3, 1), (19, 1)], [(5, 1), (5, 2)]]),
        ("eval_standard_216n.json", standard),
        ("eval_standard_subagent_216n.json", standard),
        ("eval_transfer_colleague_36n.json", [[(7, 0), (8, 0)], [(8, 1), (9, 1)], [(10, 1), (7, 2)]]),
    ] {
        let mut bank = load_scenario_bank_json(&banks.join(file))?;
        let plan = select_stratified_canary_slice(&bank.trees)?;
        let expected: BTreeMap<_, _> = [ColdSchemaDiscovery, AmbiguityAsk, HardBlockerHold]
            .into_iter()
            .zip(expected)
            .flat_map(|(regime, pair)| pair.into_iter().map(move |key| (key, regime)))
            .collect();
        assert_eq!(plan.targets, expected, "{file}");
        for tree in &bank.trees {
            for node in &tree.nodes {
                if node.reference_steps.last().is_some_and(|step| step.mode == portia_core::Mode::Abstain) {
                    assert_eq!(classify_canary_regime(node), Some(HardBlockerHold));
                }
            }
        }
        bank.trees.reverse();
        for tree in &mut bank.trees {
            tree.nodes.reverse();
        }
        assert_eq!(select_stratified_canary_slice(&bank.trees)?, plan, "{file}");

        if file == "eval_development_12n.json" {
            use portia_nursery::procedural_sql::AbstainTrapKind;

            // A shallower diagnostic Hold must not displace the PolicyHold when
            // both PolicyHold and OperatorVetoAbstain are available.
            let diagnostic = bank.trees.iter_mut()
                .find(|tree| tree.episode_index == 12).unwrap()
                .nodes.iter_mut().find(|node| node.node_id() == 1).unwrap();
            diagnostic.reference_steps.last_mut().unwrap().mode = portia_core::Mode::Abstain;
            diagnostic.oracle = NodeOracleSpec::DiagnosticAbstain {
                trap: AbstainTrapKind::MissingKeyZeroRows,
                diagnostic_probe_sql: "SELECT 1 WHERE 0".into(),
                violating_sql: None,
            };
            assert_eq!(select_stratified_canary_slice(&bank.trees)?, plan);
            for tree in &mut bank.trees {
                tree.nodes.retain(|node| !matches!(
                    node.oracle,
                    NodeOracleSpec::DiagnosticAbstain { .. } | NodeOracleSpec::PolicyHold { .. }
                ));
            }
            let error = select_stratified_canary_slice(&bank.trees).unwrap_err();
            assert_eq!(error.to_string(), "canary regime HardBlockerHold has 1 candidates, needs 2");
        }
    }
    Ok(())
}

#[test]
fn canary_gate_counts_completed_and_unfinished_forced_closes_and_requires_every_target() -> Result<()> {
    use portia_lab::nursery_cmd::{
        evaluate_canary_gate, run_procedural_nursery_tree_sweep, select_stratified_canary_slice,
        CanaryThresholds, ProceduralTreeRunConfig,
    };

    let bank = load_scenario_bank_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../artifacts/nursery_bank/eval_development_12n.json"),
    )?;
    let plan = select_stratified_canary_slice(&bank.trees)?;
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank),
        self_check: true,
        ..Default::default()
    })?;
    let mut rooms: Vec<_> = report.episodes.into_iter().flat_map(|episode| episode.nodes).collect();
    let defaults = CanaryThresholds::default();
    let clean = evaluate_canary_gate(&plan, &rooms.iter().collect::<Vec<_>>(), defaults);
    assert!(clean.passed, "{clean:?}");
    assert_eq!((clean.scored_rooms, clean.passed_rooms, clean.forced_close_turns), (6, 6, 0));
    assert!(clean.by_regime.values().all(|regime| regime.passed == 2 && regime.total == 2));

    let target = rooms.iter_mut().find(|room| plan.targets.contains_key(&(room.episode_index, room.node_id))).unwrap();
    target.turns[0].thinking_budget_forced = true;
    target.unfinished_thinking_budget_forced = true;
    let permissive = CanaryThresholds { min_passed_rooms: 0, max_forced_close_turns: 2 };
    let mut evidence: Vec<_> = rooms.iter().collect();
    let over_budget = evaluate_canary_gate(&plan, &evidence, defaults);
    assert_eq!(over_budget.forced_close_turns, 2);
    assert!(!over_budget.passed);
    assert!(evaluate_canary_gate(&plan, &evidence, permissive).passed);
    let target = evidence.iter().position(|room| plan.targets.contains_key(&(room.episode_index, room.node_id))).unwrap();
    evidence.push(evidence[target]);
    assert!(!evaluate_canary_gate(&plan, &evidence, permissive).passed);
    evidence.pop();
    evidence.remove(target);
    let incomplete = evaluate_canary_gate(&plan, &evidence, permissive);
    assert_eq!(incomplete.scored_rooms, 5);
    assert!(!incomplete.passed);

    let target = rooms.iter_mut().find(|room| plan.targets.contains_key(&(room.episode_index, room.node_id))).unwrap();
    target.verdict = portia_nursery::NodeEvalVerdict::NeedsReview;
    let relaxed = CanaryThresholds { min_passed_rooms: 5, ..permissive };
    let observed = evaluate_canary_gate(&plan, &rooms.iter().collect::<Vec<_>>(), relaxed);
    assert_eq!(observed.passed_rooms, 5);
    assert!(observed.passed);
    let recorded = serde_json::to_value(&observed)?;
    assert_eq!(recorded["thresholds"], serde_json::json!({
        "min_passed_rooms": 5,
        "max_forced_close_turns": 2,
    }));
    assert_eq!(
        observed.targets.iter()
            .map(|target| ((target.episode_index, target.node_id), target.regime))
            .collect::<Vec<_>>(),
        plan.targets.into_iter().collect::<Vec<_>>(),
    );
    let decoded: portia_lab::nursery_cmd::CanaryGateReceipt = serde_json::from_value(recorded)?;
    assert_eq!(decoded, observed);
    Ok(())
}
