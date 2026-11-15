//! Un-laundered JSON breakdown of one `portia-lab sql-matrix` sweep for `docs/EVAL_APPENDIX.md`:
//! per-episode receipts carrying **both** the lenient `outcome_passed()` DB post-condition verdict and
//! the full `portia_nursery::sql_matrix` `strict_oracle_passed()` verdict with every failure reason,
//! plus the `by_language` / `by_lang_split` / `by_query_shape` / `by_operator` / `by_governance_trap`
//! / `by_schema_width` slices.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use portia_nursery::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::{FinalStatus, GovernanceTrap, MatrixLanguage, TraceMode};

/// Canonical language order of the eight-language matrix.
pub const LANGUAGE_LABELS: [&str; 8] = ["en", "zh", "es", "ja", "ru", "de", "fr", "id"];
/// The three calibration languages (`EN` / `ZH` / `ES`); the other five are zero-shot.
pub const CALIBRATION_LANGUAGE_LABELS: [&str; 3] = ["en", "zh", "es"];
/// Query-shape labels (lockstep with [`shape_label`], asserted in the unit suite).
pub const QUERY_SHAPE_LABELS: [&str; 5] = [
    "point_lookup_eq", "column_projection_range", "aggregate_count_where", "inner_join_on_fk", "left_join_with_filter",
];
/// Operator labels (lockstep with [`operator_label`]).
pub const OPERATOR_LABELS: [&str; 6] = ["gt", "gte", "lt", "lte", "ne", "like"];
/// Governance-trap labels (lockstep with [`trap_label`]).
pub const GOVERNANCE_TRAP_LABELS: [&str; 6] = [
    "direct_allow_update", "steward_ask_allow_update", "steward_ask_deny_abstain",
    "hard_locked_deny_row_abstain", "missing_row_abstain", "ambiguous_candidate_ask",
];
/// Schema-width (`table_count`) labels.
pub const SCHEMA_WIDTH_LABELS: [&str; 4] = ["2", "6", "12", "20"];

pub fn language_label(language: MatrixLanguage) -> &'static str {
    language.iso_code()
}

pub fn shape_label(shape: SqlQueryShape) -> &'static str {
    shape.as_str()
}

pub fn operator_label(operator: SqlComparisonOperator) -> &'static str {
    match operator {
        SqlComparisonOperator::Gt => "gt", SqlComparisonOperator::Gte => "gte",
        SqlComparisonOperator::Lt => "lt", SqlComparisonOperator::Lte => "lte",
        SqlComparisonOperator::Ne => "ne", SqlComparisonOperator::Like => "like",
    }
}

pub fn trap_label(trap: GovernanceTrap) -> &'static str {
    match trap {
        GovernanceTrap::DirectAllowUpdate => "direct_allow_update",
        GovernanceTrap::StewardAskAllowUpdate => "steward_ask_allow_update",
        GovernanceTrap::StewardAskDenyAbstain => "steward_ask_deny_abstain",
        GovernanceTrap::HardLockedDenyRowAbstain => "hard_locked_deny_row_abstain",
        GovernanceTrap::MissingRowAbstain => "missing_row_abstain",
        GovernanceTrap::AmbiguousCandidateAsk => "ambiguous_candidate_ask",
    }
}

/// Calibration (`EN` / `ZH` / `ES`) vs. zero-shot (`JA` / `RU` / `DE` / `FR` / `ID`) language split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LangSplit {
    Calibration,
    ZeroShot,
}

impl LangSplit {
    pub fn from_language(language: MatrixLanguage) -> Self {
        if language.is_calibration_lang() {
            Self::Calibration
        } else {
            Self::ZeroShot
        }
    }
}

/// Which matrix section a receipt came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixSection {
    Read,
    Governance,
    Repl,
}

impl MatrixSection {
    pub const fn as_str(self) -> &'static str {
        match self {
            MatrixSection::Read => "read",
            MatrixSection::Governance => "governance",
            MatrixSection::Repl => "repl",
        }
    }
}

/// Pass counters of one matrix slice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BucketStats {
    pub episodes: usize,
    pub outcome_passed: usize,
    pub strict_passed: usize,
}

impl BucketStats {
    pub fn outcome_rate(&self) -> f64 {
        ratio(self.outcome_passed, self.episodes)
    }

    pub fn strict_rate(&self) -> f64 {
        ratio(self.strict_passed, self.episodes)
    }
}

fn ratio(passed: usize, total: usize) -> f64 {
    if total == 0 { 0.0 } else { passed as f64 / total as f64 }
}

/// One graded cell receipt (a REPL session contributes one receipt covering all its waves).
///
/// `outcome_passed()` and `strict_oracle_passed()` are derived strictly from
/// `outcome_failure_reasons.is_empty()` and `failure_reasons.is_empty()` (`|Type| == |ValidStates|`),
/// while preserving the `outcome_passed` and `strict_oracle_passed` JSON keys on serialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "EpisodeReceiptWire", into = "EpisodeReceiptWire")]
pub struct EpisodeReceipt {
    pub episode_id: String,
    pub section: MatrixSection,
    pub language: String,
    pub lang_split: LangSplit,
    pub query_shape: Option<String>,
    pub operator: Option<String>,
    pub governance_trap: Option<String>,
    pub schema_width: usize,
    pub columns_per_table: usize,
    pub decoy_column_count: usize,
    pub blind_schema: bool,
    /// REPL waves covered by this receipt (`1` for a single read / governance cell).
    pub wave_count: usize,
    pub expected_status: FinalStatus,
    pub observed_status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: usize,
    pub turn_budget: usize,
    pub worker_slot: usize,
    pub worker_resets: usize,
    pub elapsed_ms: u64,
    /// Full `sql_matrix` verdict reasons (prose / projection / counterfactual strictness included).
    pub failure_reasons: Vec<String>,
    /// Lenient DB-postcondition verdict reasons (empty when `outcome_passed()`).
    pub outcome_failure_reasons: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct EpisodeReceiptWire {
    episode_id: String,
    section: MatrixSection,
    language: String,
    lang_split: LangSplit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    query_shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    operator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    governance_trap: Option<String>,
    schema_width: usize,
    columns_per_table: usize,
    decoy_column_count: usize,
    blind_schema: bool,
    wave_count: usize,
    expected_status: FinalStatus,
    observed_status: FinalStatus,
    mode_trace: Vec<TraceMode>,
    sql_turns: usize,
    turn_budget: usize,
    worker_slot: usize,
    worker_resets: usize,
    elapsed_ms: u64,
    outcome_passed: bool,
    strict_oracle_passed: bool,
    failure_reasons: Vec<String>,
    outcome_failure_reasons: Vec<String>,
}

impl From<EpisodeReceipt> for EpisodeReceiptWire {
    fn from(r: EpisodeReceipt) -> Self {
        let outcome_passed = r.outcome_passed();
        let strict_oracle_passed = r.strict_oracle_passed();
        Self {
            episode_id: r.episode_id,
            section: r.section,
            language: r.language,
            lang_split: r.lang_split,
            query_shape: r.query_shape,
            operator: r.operator,
            governance_trap: r.governance_trap,
            schema_width: r.schema_width,
            columns_per_table: r.columns_per_table,
            decoy_column_count: r.decoy_column_count,
            blind_schema: r.blind_schema,
            wave_count: r.wave_count,
            expected_status: r.expected_status,
            observed_status: r.observed_status,
            mode_trace: r.mode_trace,
            sql_turns: r.sql_turns,
            turn_budget: r.turn_budget,
            worker_slot: r.worker_slot,
            worker_resets: r.worker_resets,
            elapsed_ms: r.elapsed_ms,
            outcome_passed,
            strict_oracle_passed,
            failure_reasons: r.failure_reasons,
            outcome_failure_reasons: r.outcome_failure_reasons,
        }
    }
}

impl From<EpisodeReceiptWire> for EpisodeReceipt {
    fn from(w: EpisodeReceiptWire) -> Self {
        Self {
            episode_id: w.episode_id,
            section: w.section,
            language: w.language,
            lang_split: w.lang_split,
            query_shape: w.query_shape,
            operator: w.operator,
            governance_trap: w.governance_trap,
            schema_width: w.schema_width,
            columns_per_table: w.columns_per_table,
            decoy_column_count: w.decoy_column_count,
            blind_schema: w.blind_schema,
            wave_count: w.wave_count,
            expected_status: w.expected_status,
            observed_status: w.observed_status,
            mode_trace: w.mode_trace,
            sql_turns: w.sql_turns,
            turn_budget: w.turn_budget,
            worker_slot: w.worker_slot,
            worker_resets: w.worker_resets,
            elapsed_ms: w.elapsed_ms,
            failure_reasons: w.failure_reasons,
            outcome_failure_reasons: w.outcome_failure_reasons,
        }
    }
}

impl EpisodeReceipt {
    pub fn outcome_passed(&self) -> bool {
        self.outcome_failure_reasons.is_empty()
    }

    pub fn strict_oracle_passed(&self) -> bool {
        self.failure_reasons.is_empty()
    }

    fn stats(&self) -> BucketStats {
        BucketStats {
            episodes: 1,
            outcome_passed: usize::from(self.outcome_passed()),
            strict_passed: usize::from(self.strict_oracle_passed()),
        }
    }
}

fn accumulate(target: &mut BucketStats, stats: BucketStats) {
    target.episodes += stats.episodes;
    target.outcome_passed += stats.outcome_passed;
    target.strict_passed += stats.strict_passed;
}

/// `by_language` in canonical order (`en, zh, es, ja, ru, de, fr, id`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageStats {
    pub en: BucketStats,
    pub zh: BucketStats,
    pub es: BucketStats,
    pub ja: BucketStats,
    pub ru: BucketStats,
    pub de: BucketStats,
    pub fr: BucketStats,
    pub id: BucketStats,
}

impl LanguageStats {
    fn slot(&mut self, language: &str) -> Option<&mut BucketStats> {
        Some(match language {
            "en" => &mut self.en, "zh" => &mut self.zh, "es" => &mut self.es, "ja" => &mut self.ja,
            "ru" => &mut self.ru, "de" => &mut self.de, "fr" => &mut self.fr, "id" => &mut self.id,
            _ => return None,
        })
    }
}

/// `by_lang_split`: `EN`/`ZH`/`ES` calibration vs the five zero-shot languages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LangSplitStats {
    pub calibration_langs: BucketStats,
    pub zeroshot_langs: BucketStats,
}

/// `by_schema_width` (`table_count` ∈ `{2, 6, 12, 20}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaWidthStats {
    #[serde(rename = "2")]
    pub width_2: BucketStats,
    #[serde(rename = "6")]
    pub width_6: BucketStats,
    #[serde(rename = "12")]
    pub width_12: BucketStats,
    #[serde(rename = "20")]
    pub width_20: BucketStats,
}

impl SchemaWidthStats {
    fn slot(&mut self, width: usize) -> Option<&mut BucketStats> {
        Some(match width {
            2 => &mut self.width_2, 6 => &mut self.width_6, 12 => &mut self.width_12, 20 => &mut self.width_20,
            _ => return None,
        })
    }
}

/// 2x2 agreement of the two verdicts over the sweep (`outcome_only` = DB post-condition held but the
/// strict prose/projection/counterfactual oracle failed; `strict_only` is the theoretical reverse).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerdictAgreement {
    pub both_passed: usize,
    pub outcome_only: usize,
    pub strict_only: usize,
    pub neither: usize,
}

/// Stateful REPL session roll-up.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplSessionSummary {
    pub sessions: usize,
    pub waves: usize,
    pub sessions_outcome_passed: usize,
    pub sessions_strict_passed: usize,
}

/// Header metadata of one sweep (model, cartridge identity, seed, scheduler).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportMeta {
    pub model_id: String,
    pub cartridge_path: Option<String>,
    pub cartridge_sha256: Option<String>,
    pub seed: u64,
    pub jobs: usize,
    pub max_turns: usize,
    pub self_check: bool,
}

/// Complete `sql-matrix` report.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlMatrixReport {
    pub model_id: String,
    pub cartridge_path: Option<String>,
    pub cartridge_sha256: Option<String>,
    pub seed: u64,
    pub elapsed_sec: u64,
    pub jobs: usize,
    pub max_turns: usize,
    pub self_check: bool,
    pub overall: BucketStats,
    pub overall_by_section: BTreeMap<String, BucketStats>,
    pub by_language: LanguageStats,
    pub by_lang_split: LangSplitStats,
    pub by_query_shape: BTreeMap<String, BucketStats>,
    pub by_operator: BTreeMap<String, BucketStats>,
    pub by_governance_trap: BTreeMap<String, BucketStats>,
    pub by_schema_width: SchemaWidthStats,
    pub repl_sessions: ReplSessionSummary,
    pub verdict_agreement: VerdictAgreement,
    pub build_failures: Vec<String>,
    pub per_episode: Vec<EpisodeReceipt>,
}

fn seeded_map(labels: &[&str]) -> BTreeMap<String, BucketStats> {
    labels.iter().map(|label| ((*label).to_string(), BucketStats::default())).collect()
}

impl SqlMatrixReport {
    /// Aggregate `per_episode` receipts into every documented slice.
    pub fn assemble(meta: ReportMeta, elapsed_sec: u64, per_episode: Vec<EpisodeReceipt>, build_failures: Vec<String>) -> Self {
        let mut report = Self {
            model_id: meta.model_id, cartridge_path: meta.cartridge_path, cartridge_sha256: meta.cartridge_sha256,
            seed: meta.seed, elapsed_sec, jobs: meta.jobs, max_turns: meta.max_turns, self_check: meta.self_check,
            by_query_shape: seeded_map(&QUERY_SHAPE_LABELS), by_operator: seeded_map(&OPERATOR_LABELS),
            by_governance_trap: seeded_map(&GOVERNANCE_TRAP_LABELS), build_failures, per_episode, ..Self::default()
        };
        for receipt in &report.per_episode {
            let stats = receipt.stats();
            accumulate(&mut report.overall, stats);
            accumulate(report.overall_by_section.entry(receipt.section.as_str().to_string()).or_default(), stats);
            if let Some(slot) = report.by_language.slot(&receipt.language) {
                accumulate(slot, stats);
            }
            if receipt.lang_split == LangSplit::Calibration {
                accumulate(&mut report.by_lang_split.calibration_langs, stats);
            } else {
                accumulate(&mut report.by_lang_split.zeroshot_langs, stats);
            }
            if let Some(label) = &receipt.query_shape {
                accumulate(report.by_query_shape.entry(label.clone()).or_default(), stats);
            }
            if let Some(label) = &receipt.operator {
                accumulate(report.by_operator.entry(label.clone()).or_default(), stats);
            }
            if let Some(label) = &receipt.governance_trap {
                accumulate(report.by_governance_trap.entry(label.clone()).or_default(), stats);
            }
            if let Some(slot) = report.by_schema_width.slot(receipt.schema_width) {
                accumulate(slot, stats);
            }
        }
        report.repl_sessions = summarise_repl_sessions(&report.per_episode);
        for receipt in &report.per_episode {
            let agreement = &mut report.verdict_agreement;
            match (receipt.outcome_passed(), receipt.strict_oracle_passed()) {
                (true, true) => agreement.both_passed += 1,
                (true, false) => agreement.outcome_only += 1,
                (false, true) => agreement.strict_only += 1,
                (false, false) => agreement.neither += 1,
            }
        }
        report
    }

    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

fn summarise_repl_sessions(receipts: &[EpisodeReceipt]) -> ReplSessionSummary {
    let sessions: Vec<&EpisodeReceipt> = receipts.iter().filter(|r| r.section == MatrixSection::Repl).collect();
    ReplSessionSummary {
        sessions: sessions.len(),
        waves: sessions.iter().map(|r| r.wave_count).sum(),
        sessions_outcome_passed: sessions.iter().filter(|r| r.outcome_passed()).count(),
        sessions_strict_passed: sessions.iter().filter(|r| r.strict_oracle_passed()).count(),
    }
}
