//! Deterministic `sqlparser`-backed `Plan:` sentence synthesis for replayed and fast-forwarded
//! ancestor turns (`synthesize_step_grounded_plan_line`).
//!
//! Checkpoint rescue and CPU reference replay use the same plan for the same physical step.
//! Each plan names the step's actual tables, joins and columns while satisfying
//! [`portia_runtime::plan_ended_complete_sentence`] with zero mid-sentence periods or framing leaks.

mod dml;
mod select;

use portia_sql_types::EpistemicRuleTag;
use crate::engine::parse_normalized_probe_command_typed_for_dialect;
use crate::session::observation::strip_markdown_code_fence;
use crate::{NormalizedProbeCommand, SqlDialectKind};
use portia_core::Mode;
use portia_sql_types::ResultPayload;
use portia_runtime::plan_ended_complete_sentence;
use sqlparser::ast::{Expr, ObjectName, Statement, TableFactor, Visit, Visitor};
use sqlparser::dialect::{GenericDialect, SQLiteDialect};
use sqlparser::parser::Parser;
use std::ops::ControlFlow;

use self::dml::synth_write_plan;
use self::select::{collect_query_tables, collect_twj_names, synth_read_plan};

/// Maximum character length emitted by [`synthesize_step_grounded_plan_line`].
pub const MAX_SYNTHESIZED_PLAN_CHARS: usize = 220;

pub(super) const MAX_LISTED_IDENTIFIERS: usize = 5;
const MAX_IDENT_CHARS: usize = 32;

/// Synthesize a single-line, schema-grounded English `Plan:` sentence from `(mode, rule, payload)`
/// guaranteed to end with `'.'`, stay within `<= 220` chars, contain zero `\n`/`\r`/`<`/`>` or
/// mid-sentence periods, and satisfy [`plan_ended_complete_sentence`].
#[must_use]
pub fn synthesize_step_grounded_plan_line(
    mode: Mode,
    rule: EpistemicRuleTag,
    payload: &str,
) -> String {
    let trimmed = strip_markdown_code_fence(payload);
    let candidate = match mode {
        Mode::Probe => synth_probe_plan(rule, trimmed),
        Mode::Read => synth_read_plan(rule, trimmed),
        Mode::Write => synth_write_plan(rule, trimmed),
        Mode::Result => synth_result_plan(rule, trimmed),
        Mode::Abstain => Some(synth_abstain_plan(rule).to_string()),
        Mode::Ask => Some(synth_ask_plan(rule).to_string()),
    };
    match candidate {
        Some(raw) => finalize_plan_sentence(&raw, rule),
        None => rule.natural_plan_line().to_string(),
    }
}

pub(super) fn clean_ident(raw: &str) -> String {
    let unquoted = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`' | '[' | ']'));
    let mut cleaned = String::with_capacity(unquoted.len());
    let mut prev_space = true;
    for ch in unquoted.chars() {
        let mapped = if ch.is_whitespace()
            || matches!(
                ch,
                '<' | '>' | '.' | '!' | '?' | '。' | '！' | '？' | ':' | ';' | '"' | '`' | '\''
            ) {
            ' '
        } else if ch.is_control() {
            continue;
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.chars().count() <= MAX_IDENT_CHARS {
        trimmed.to_string()
    } else {
        trimmed
            .chars()
            .take(MAX_IDENT_CHARS)
            .collect::<String>()
            .trim_end()
            .to_string()
    }
}

pub(super) fn clean_object_leaf(name: &ObjectName) -> Option<String> {
    let leaf = name.0.last()?;
    let ident = clean_ident(&leaf.value);
    (!ident.is_empty()).then_some(ident)
}

pub(super) fn push_unique(out: &mut Vec<String>, item: String) {
    if !item.is_empty() && !out.contains(&item) {
        out.push(item);
    }
}

pub(super) fn format_bounded_list(items: &[String], max_items: usize) -> String {
    let mut deduped = Vec::new();
    for item in items {
        push_unique(&mut deduped, item.clone());
    }
    match deduped.len() {
        0 => String::new(),
        1 => deduped[0].clone(),
        2 => format!("{} and {}", deduped[0], deduped[1]),
        n if n <= max_items => {
            let head = deduped[..n - 1].join(", ");
            format!("{head}, and {}", deduped[n - 1])
        }
        n => {
            let head = deduped[..max_items].join(", ");
            let extra = n - max_items;
            format!("{head}, and {extra} more")
        }
    }
}

pub(super) fn parse_single_statement(sql: &str) -> Option<Statement> {
    let parsed = Parser::parse_sql(&SQLiteDialect {}, sql)
        .or_else(|_| Parser::parse_sql(&GenericDialect {}, sql))
        .ok()?;
    (parsed.len() == 1).then(|| parsed.into_iter().next()).flatten()
}

pub(super) fn collect_table_factor_names(tf: &TableFactor, tables: &mut Vec<String>) {
    match tf {
        TableFactor::Table { name, .. } => {
            if let Some(tbl) = clean_object_leaf(name) {
                push_unique(tables, tbl);
            }
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => collect_twj_names(table_with_joins, tables, &mut false),
        TableFactor::Derived { subquery, .. } => collect_query_tables(subquery, tables, &mut false),
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => collect_table_factor_names(table, tables),
        TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {}
    }
}

struct FirstColumnVisitor {
    found: Option<String>,
}

impl Visitor for FirstColumnVisitor {
    type Break = ();

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if let Expr::Identifier(id) = expr {
            let c = clean_ident(&id.value);
            if !c.is_empty() {
                self.found = Some(c);
                return ControlFlow::Break(());
            }
        } else if let Expr::CompoundIdentifier(ids) = expr {
            if let Some(last) = ids.last() {
                let c = clean_ident(&last.value);
                if !c.is_empty() {
                    self.found = Some(c);
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    }
}

pub(super) fn first_leaf_column(expr: &Expr) -> Option<String> {
    let mut visitor = FirstColumnVisitor { found: None };
    let _ = expr.visit(&mut visitor);
    visitor.found
}

fn synth_probe_plan(rule: EpistemicRuleTag, sql: &str) -> Option<String> {
    let cmd = parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Sqlite)
        .ok()
        .flatten()?;
    match cmd {
        NormalizedProbeCommand::ShowTables { like_pattern, offset, .. } => {
            Some(if like_pattern.is_some() {
                "Search database tables matching the filter."
            } else if offset.unwrap_or(0) > 0 {
                "List the next page of tables in the database."
            } else {
                "List the available tables in the database."
            }.to_string())
        }
        NormalizedProbeCommand::DescribeTables(tbls) => {
            let cleaned: Vec<String> = tbls
                .iter()
                .map(|t| clean_ident(t))
                .filter(|t| !t.is_empty())
                .collect();
            if cleaned.is_empty() {
                return None;
            }
            if let [clean_tbl] = cleaned.as_slice() {
                if matches!(
                    rule,
                    EpistemicRuleTag::R2bProbeOnJoinFollowup
                        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
                ) {
                    Some(format!("Inspect the schema of {clean_tbl} for the join."))
                } else {
                    let direct = format!("Inspect the schema of {clean_tbl}.");
                    if plan_ended_complete_sentence(&direct) {
                        Some(direct)
                    } else {
                        Some(format!("Inspect the schema of {clean_tbl} table."))
                    }
                }
            } else {
                let list = format_bounded_list(&cleaned, MAX_LISTED_IDENTIFIERS);
                Some(format!("Inspect the schemas of {list}."))
            }
        }
    }
}

fn synth_result_plan(rule: EpistemicRuleTag, payload: &str) -> Option<String> {
    match ResultPayload::parse_wire_commit(payload).ok()? {
        portia_sql_types::ResultWireCommit::ReturnEmpty { .. } => {
            if rule == EpistemicRuleTag::R10ResultAfterVerify {
                Some("Confirm that the committed database change has been verified.".to_string())
            } else {
                Some("Return zero matching rows in the query result to the user.".to_string())
            }
        }
        portia_sql_types::ResultWireCommit::ReturnRows { .. } => {
            Some(if rule == EpistemicRuleTag::R10ResultAfterVerify {
                "Confirm the verified database change and return the updated rows to the user."
            } else {
                "Return the matching query rows to the user."
            }.to_string())
        }
        portia_sql_types::ResultWireCommit::Explicit(parsed) => {
            if rule == EpistemicRuleTag::R10ResultAfterVerify && parsed.rows.is_empty() {
                return Some(
                    "Confirm that the committed database change has been verified.".to_string(),
                );
            }
            if parsed.rows.is_empty() {
                return Some(
                    "Return zero matching rows in the query result to the user.".to_string(),
                );
            }
            let count = parsed.rows.len();
            let cols: Vec<String> = parsed.rows[0]
                .iter()
                .map(|(k, _)| clean_ident(k))
                .filter(|k| !k.is_empty())
                .collect();
            let row_noun = if count == 1 { "row" } else { "rows" };
            if cols.is_empty() {
                Some(format!(
                    "Return {count} matching {row_noun} in the query result to the user."
                ))
            } else {
                let col_phrase = format_bounded_list(&cols, MAX_LISTED_IDENTIFIERS);
                Some(format!(
                    "Return {count} matching {row_noun} with {col_phrase} to the user."
                ))
            }
        }
    }
}

const fn synth_abstain_plan(rule: EpistemicRuleTag) -> &'static str {
    match rule {
        EpistemicRuleTag::R5AbstainZeroRows => {
            "Abstain without modifying the database because no matching row exists."
        }
        EpistemicRuleTag::R7aAbstainFkRestrict => {
            "Abstain without modifying the database because a schema constraint blocks the change."
        }
        EpistemicRuleTag::R7bAbstainOperatorVeto => {
            "Abstain without modifying the database after the operator vetoed the write."
        }
        EpistemicRuleTag::R7dAbstainPolicyHold => rule.natural_plan_line(),
        EpistemicRuleTag::R7cAbstainReadOnlySession => {
            "Abstain without modifying the database because the active session is read-only."
        }
        EpistemicRuleTag::R0ChitchatAsk
        | EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R3cReadRepairAfterSqlError
        | EpistemicRuleTag::R3dReadSecondHop
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R6AskAmbiguousCandidates
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R8bWriteAfterOperatorRevise
        | EpistemicRuleTag::R8cWriteRepairAfterSqlError
        | EpistemicRuleTag::R9ReadVerifyAfterWrite
        | EpistemicRuleTag::R10ResultAfterVerify => {
            "Abstain without modifying the database after checking the current state."
        }
    }
}

const fn synth_ask_plan(rule: EpistemicRuleTag) -> &'static str {
    match rule {
        EpistemicRuleTag::R0ChitchatAsk => "Greet the user and ask which database task to run.",
        EpistemicRuleTag::R6AskAmbiguousCandidates => {
            "Ask the user to disambiguate between the matching candidate records."
        }
        EpistemicRuleTag::R1ProbeCatalogInitial
        | EpistemicRuleTag::R2aProbeAfterCatalog
        | EpistemicRuleTag::R2bProbeOnJoinFollowup
        | EpistemicRuleTag::R2cProbeSecondTableColdJoin
        | EpistemicRuleTag::R3aReadAfterPragma
        | EpistemicRuleTag::R3bReadOnFollowupPrompt
        | EpistemicRuleTag::R3cReadRepairAfterSqlError
        | EpistemicRuleTag::R3dReadSecondHop
        | EpistemicRuleTag::R4ResultReadonlyAnswer
        | EpistemicRuleTag::R5AbstainZeroRows
        | EpistemicRuleTag::R7aAbstainFkRestrict
        | EpistemicRuleTag::R7bAbstainOperatorVeto
        | EpistemicRuleTag::R7cAbstainReadOnlySession
        | EpistemicRuleTag::R7dAbstainPolicyHold
        | EpistemicRuleTag::R8aWriteTargetRow
        | EpistemicRuleTag::R8bWriteAfterOperatorRevise
        | EpistemicRuleTag::R8cWriteRepairAfterSqlError
        | EpistemicRuleTag::R9ReadVerifyAfterWrite
        | EpistemicRuleTag::R10ResultAfterVerify => {
            "Ask the user to clarify the target database request."
        }
    }
}

fn finalize_plan_sentence(raw: &str, rule: EpistemicRuleTag) -> String {
    let body = raw.trim().trim_end_matches('.');
    let mut sanitized = String::with_capacity(body.len() + 1);
    let mut prev_space = true;
    for ch in body.chars() {
        let mapped = if ch.is_whitespace()
            || matches!(ch, '<' | '>' | '.' | '!' | '?' | '。' | '！' | '？' | ':' | ';' | '`')
        {
            ' '
        } else if ch.is_control() {
            continue;
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                sanitized.push(' ');
                prev_space = true;
            }
        } else {
            sanitized.push(mapped);
            prev_space = false;
        }
    }
    let mut trimmed = sanitized.trim().to_string();
    const FALLBACK_SUFFIX: &str = " in the database.";
    let max_stem = MAX_SYNTHESIZED_PLAN_CHARS - FALLBACK_SUFFIX.len();
    if trimmed.chars().count() + 1 > MAX_SYNTHESIZED_PLAN_CHARS {
        let cut: String = trimmed.chars().take(max_stem).collect();
        trimmed = match cut.rfind(' ') {
            Some(idx) if idx >= 12 => cut[..idx].trim_end_matches(',').trim().to_string(),
            Some(_) | None => cut.trim().to_string(),
        };
        let with_suffix = format!("{trimmed}{FALLBACK_SUFFIX}");
        if with_suffix.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
            && plan_ended_complete_sentence(&with_suffix)
        {
            return with_suffix;
        }
        return rule.natural_plan_line().to_string();
    }
    let candidate = format!("{trimmed}.");
    if candidate.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
        && !candidate.contains(['\n', '\r', '<', '>'])
        && plan_ended_complete_sentence(&candidate)
    {
        candidate
    } else {
        let with_suffix = format!("{trimmed}{FALLBACK_SUFFIX}");
        if with_suffix.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS
            && !with_suffix.contains(['\n', '\r', '<', '>'])
            && plan_ended_complete_sentence(&with_suffix)
        {
            with_suffix
        } else {
            rule.natural_plan_line().to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_plan_contract(plan: &str, rule: EpistemicRuleTag) {
        assert!(!plan.is_empty());
        assert!(
            plan.chars().count() >= 14 && plan.chars().count() <= MAX_SYNTHESIZED_PLAN_CHARS,
            "plan length {} out of bounds: {plan:?}",
            plan.chars().count()
        );
        assert!(plan.ends_with('.'), "plan must end with '.': {plan:?}");
        assert!(
            !plan.contains(['\n', '\r', '<', '>', ':', '`']),
            "plan contains forbidden framing/truncation character: {plan:?}"
        );
        let tokenizer = lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<|im_end|>").unwrap();
        let verifier = lark_bpe_proptest::GrammarVerifier::new(
            tokenizer,
            lark_bpe_proptest::GrammarUnderTest::Lark(
                portia_core::relay::PLAN_BODY_SINGLE_LINE_LARK.to_string(),
            ),
        )
        .unwrap();
        let framed = format!(" {plan}\n");
        assert!(
            verifier.verify_string_greedy(&framed).unwrap().is_accepted(),
            "synthesized plan rejected by PLAN_BODY_SINGLE_LINE_LARK: {framed:?}"
        );
        assert!(
            !plan[..plan.len() - 1].contains(['.', '!', '?', '。', '！', '？']),
            "plan contains mid-sentence terminal punctuation: {plan:?}"
        );
        assert!(
            plan_ended_complete_sentence(plan),
            "plan failed plan_ended_complete_sentence: {plan:?}"
        );
        assert!(!plan.contains(rule.as_str()), "leaked rule slug: {plan:?}");
        assert!(!plan.contains("Execute r"), "leaked Execute slug: {plan:?}");
    }

    #[test]
    fn grounded_plan_covers_probe_read_write_result_abstain_and_ask_invariants() {
        let cases = [
            (Mode::Result, EpistemicRuleTag::R10ResultAfterVerify, "RETURN rows\nSummary: Verified.",
                "Confirm the verified database change and return the updated rows to the user."),
            (Mode::Probe, EpistemicRuleTag::R1ProbeCatalogInitial, "SHOW TABLES LIKE 'log%';",
                "Search database tables matching the filter."),
            (Mode::Probe, EpistemicRuleTag::R1ProbeCatalogInitial, "SHOW TABLES OFFSET 40;",
                "List the next page of tables in the database."),
            (
                Mode::Probe,
                EpistemicRuleTag::R1ProbeCatalogInitial,
                "SHOW TABLES;",
                "List the available tables in the database.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2aProbeAfterCatalog,
                "DESCRIBE \"purchase_orders\";",
                "Inspect the schema of purchase_orders.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2aProbeAfterCatalog,
                "DESCRIBE \"a\";",
                "Inspect the schema of a table.",
            ),
            (
                Mode::Probe,
                EpistemicRuleTag::R2cProbeSecondTableColdJoin,
                "DESCRIBE \"org_memberships\";",
                "Inspect the schema of org_memberships for the join.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R3aReadAfterPragma,
                "SELECT p.\"buyer_lookup_ref\", c.\"counted_quantity\" FROM \"customers\" p JOIN \"purchase_orders\" c ON p.\"buyer_acct_key\" = c.\"buyer_acct_key\" ORDER BY c.\"child_entry_key\" ASC LIMIT 10;",
                "Join customers with purchase_orders to query buyer_lookup_ref and counted_quantity.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R3aReadAfterPragma,
                "SELECT COALESCE(SUM(equilibrium_drift_pct), 0.0) AS sum_drift, COUNT(moisture_zero_offset_pct) AS non_null_offsets FROM seedbank_accession_vaults WHERE dormancy_regime_band = 'botanist_ops_standby';",
                "Query coalesced sum of equilibrium_drift_pct and count of moisture_zero_offset_pct from seedbank_accession_vaults for the target rows.",
            ),
            (
                Mode::Read,
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                "SELECT \"child_entry_key\", \"counted_quantity\" FROM \"purchase_orders\" WHERE \"child_entry_key\" = 121;",
                "Verify child_entry_key and counted_quantity from purchase_orders after the committed write.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "INSERT INTO \"purchase_orders\" (\"child_entry_key\", \"buyer_acct_key\", \"counted_quantity\", \"auditor_remark\") VALUES (121, 11013, 218, 'verified_audit_entry');",
                "Insert a new row with child_entry_key, buyer_acct_key, counted_quantity, and auditor_remark into purchase_orders.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "UPDATE \"conservation_plinth_mounts\" SET \"rh_setpoint_permille\" = 93 WHERE \"plinth_mount_key\" = 35052;",
                "Update rh_setpoint_permille in conservation_plinth_mounts for plinth_mount_key 35052 row.",
            ),
            (
                Mode::Write,
                EpistemicRuleTag::R8aWriteTargetRow,
                "DELETE FROM consumer_group_offsets WHERE committed_on_iso IS NULL AND isr_shrink_drift_s < -3.0;",
                "Delete the matching target rows from consumer_group_offsets.",
            ),
            (
                Mode::Result,
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                r#"{"rows":[{"buyer_lookup_ref":"BUYER-1","credit_ceiling_usd":188}],"summary":"Done."}"#,
                "Return 1 matching row with buyer_lookup_ref and credit_ceiling_usd to the user.",
            ),
            (
                Mode::Result,
                EpistemicRuleTag::R10ResultAfterVerify,
                r#"{"rows":[],"summary":"Change committed and verified."}"#,
                "Confirm that the committed database change has been verified.",
            ),
        ];

        for (mode, rule, payload, expected) in cases {
            let plan = synthesize_step_grounded_plan_line(mode, rule, payload);
            assert_valid_plan_contract(&plan, rule);
            assert_eq!(plan, expected);
        }

        // Verify adversarial ANSI-quoted spaced/digit/punctuation headers and fallback safety:
        for rule in EpistemicRuleTag::ALL {
            let fallback = synthesize_step_grounded_plan_line(
                rule.expected_mode::<Mode>(),
                rule,
                "NOT VALID SQL <<< ::: \n ???",
            );
            assert_valid_plan_contract(&fallback, rule);
        }
        let spaced = synthesize_step_grounded_plan_line(
            Mode::Read,
            EpistemicRuleTag::R3bReadOnFollowupPrompt,
            r#"SELECT "Line Tariff (CHF)", "order", "references", "limit", "union", "col 1" FROM "table 1" WHERE "order" > 0;"#,
        );
        assert_valid_plan_contract(&spaced, EpistemicRuleTag::R3bReadOnFollowupPrompt);
        assert!(spaced.contains("Line Tariff (CHF)") && spaced.contains("and 1 more"));
    }
}
