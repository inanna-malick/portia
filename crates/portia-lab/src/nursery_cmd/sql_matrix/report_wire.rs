//! Wire DTO and per-slice bucket counters for [`super::sql_matrix_report`].

use portia_nursery::sql_matrix::{FinalStatus, MatrixLanguage, TraceMode};
use serde::{Deserialize, Serialize};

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
    if total == 0 {
        0.0
    } else {
        passed as f64 / total as f64
    }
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
    pub wave_count: usize,
    pub expected_status: FinalStatus,
    pub observed_status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: usize,
    pub turn_budget: usize,
    pub worker_slot: usize,
    pub worker_resets: usize,
    pub elapsed_ms: u64,
    pub failure_reasons: Vec<String>,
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

    pub(super) fn stats(&self) -> BucketStats {
        BucketStats {
            episodes: 1,
            outcome_passed: usize::from(self.outcome_passed()),
            strict_passed: usize::from(self.strict_oracle_passed()),
        }
    }
}
