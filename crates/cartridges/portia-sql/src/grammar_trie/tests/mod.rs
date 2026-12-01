//! Modular `grammar_trie` unit, `proptest`, and native `llguidance` batch verification suite ().

mod ast_validate;
mod epistemic_cartridge_suite;
mod epistemic_totality_and_seal;
mod introspection;
mod portable_lark;
mod proptest_cartridge;
mod typed_numeric;

use std::sync::OnceLock;

use lark_bpe_proptest::{
    GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, SuiteAuditReceipt, TokenizerHarness,
};

use super::*;

/// Nothing discovered yet, `TaskStart`, `WriteConfirmState::Ready`, writable session.
pub(super) fn cart_undiscovered<'a>(
    all_table_names: &'a [String],
) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        dialect: crate::SqlDialectKind::Sqlite,
        surfaced_table_names: all_table_names,
        has_unsurfaced_tables: false,
        catalog: CatalogDiscovery::Undiscovered,
        phase: EpistemicPhaseState { discovery: DiscoveryPhase::TaskStart, ..Default::default() },
        mutability: SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        pending_write_targets: &[],
        rejected_epoch_writes: &[],
    }
}

/// Catalog discovered with `probed` schemas inspected and `DataObserved`, `WriteConfirmState::Ready`, writable session.
pub(super) fn cart_probed<'a>(
    all_table_names: &'a [String],
    probed: &'a [TableSchema],
) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        catalog: CatalogDiscovery::Discovered { probed },
        phase: EpistemicPhaseState { discovery: DiscoveryPhase::DataObserved, ..Default::default() },
        ..cart_undiscovered(all_table_names)
    }
}

/// Catalog discovered with `probed` schemas inspected in mid-task `Probing` (`!data_observed`).
pub(super) fn cart_probing_unobserved<'a>(
    all_table_names: &'a [String],
    probed: &'a [TableSchema],
) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        catalog: CatalogDiscovery::Discovered { probed },
        phase: EpistemicPhaseState { discovery: DiscoveryPhase::Probing, ..Default::default() },
        ..cart_undiscovered(all_table_names)
    }
}

pub(super) fn col_new(name: impl Into<String>, raw_type: &str, is_pk: bool) -> ColumnSchema {
    ColumnSchema::new(
        name,
        crate::schema::normalize_sql_type_name(raw_type),
        if is_pk {
            crate::schema::ColumnConstraint::PrimaryKey
        } else {
            crate::schema::ColumnConstraint::Nullable
        },
    )
}

pub(super) fn sample_bgp_schema() -> TableSchema {
    TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("pop_code", "TEXT", false),
            col_new("lifecycle_state", "TEXT", false),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("mitigation_rule", "TEXT", false),
            col_new("tier_code", "TEXT", false),
            col_new("oncall_sre", "TEXT", false),
            col_new("change_freeze", "TEXT", false),
        ],
    )
}

pub(super) fn shared_byte_bpe_harness() -> TokenizerHarness {
    static HARNESS: OnceLock<TokenizerHarness> = OnceLock::new();
    HARNESS
        .get_or_init(|| {
            TokenizerHarness::synthetic_byte_bpe(
                &[
                    b"SELECT ".to_vec(),
                    b" FROM ".to_vec(),
                    b" WHERE ".to_vec(),
                    b";\n</sql>".to_vec(),
                    b"\n</to_user>".to_vec(),
                ],
                b"<eos>",
            )
            .expect("synthetic_byte_bpe")
        })
        .clone()
}

pub(super) fn verify_lark_suite(
    name: impl Into<String>,
    lark: impl Into<std::sync::Arc<String>>,
    must_accept: Vec<String>,
    must_reject: Vec<String>,
) -> SuiteAuditReceipt {
    let suite = GrammarAuditSuite {
        name: name.into(),
        grammar: GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark.into())),
        must_accept,
        must_reject,
        max_step_micros_budget: 500_000,
    };
    let verifier = GrammarVerifier::new(shared_byte_bpe_harness(), suite.grammar.clone())
        .unwrap_or_else(|e| panic!("[{}] grammar failed to compile: {e}", suite.name));
    verifier
        .verify_batch_suite(&suite)
        .unwrap_or_else(|e| panic!("[{}] batch suite failed: {e}", suite.name))
}
