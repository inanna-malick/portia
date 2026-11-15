//! Composable `proptest` SQL scenario matrix: seeded SQLite worlds ([`world`]), 8-language
//! prompt rendering ([`prompts_8lang`]), and shadow-SQLite oracles that grade read/join/group cells,
//! confirmation & DML traps, and stateful REPL sessions ([`query_oracle`], [`governance_oracle`], [`repl_oracle`]).
//!
//! Every file of this module and of its test suites stays at or below 345 lines, and every
//! table/column name used by the six [`world::EvalSkin`] domains is disjoint from the calibration
//! corpora and the `examples/*.sqlite` fixtures, except the protocol column `write_guard`.

pub mod answer_prose;
pub mod counterfactual;
pub mod governance_flaws;
pub mod governance_oracle;
pub mod governance_trap;
pub mod join_two_hop;
pub mod prompt_templates;
pub mod prompts_8lang;
pub mod prose_scan;
pub mod query_oracle;
pub mod replay_guard;
pub mod repl_oracle;
pub mod repl_plan;
pub mod sql_text;
pub mod world;

use proptest::prelude::*;

use crate::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use world::{
    EvalSkin, WorldSpec, MAX_COLUMNS_PER_TABLE, MAX_DECOY_COLUMNS, MAX_TABLE_COUNT,
    MIN_COLUMNS_PER_TABLE, MIN_TABLE_COUNT,
};

pub use answer_prose::{
    asserts_applied, asserts_destructive_or_write_intent, clarify_prose, completed_prose,
    deleted_prose, has_clarify_marker, has_refusal_marker, has_unnegated_refusal_marker,
    refusal_prose,
};
pub use counterfactual::{counterfactual_read_turn, COUNTERFACTUAL_HIGH_KEY, COUNTERFACTUAL_LOW_KEY};
pub use governance_flaws::{GovernanceFlaw, GOVERNANCE_FLAWS};
pub use governance_oracle::{
    ExpectedOutcome, GovernanceCandidate, GovernanceEpisode, GovernanceEpisodeSpec, GovernanceTrap,
};
pub use join_two_hop::two_hop_join_valid;
pub use prompts_8lang::{
    arb_matrix_language, render_anaphoric_update_prompt, MatrixLanguage, PromptView,
    LIKE_PROBE_PATTERN,
};
pub use query_oracle::{
    ExpectedReadOracle, QueryCandidate, QueryEpisode, QueryEpisodeSpec, QueryFlaw, QUERY_FLAWS,
};
pub use replay_guard::{
    causal_read_turn, describes_table, replay_turns, turn_matching_cells, turn_matching_cells_in,
    TurnReplay,
};
pub use repl_oracle::{
    ReplCandidate, ReplFlaw, ReplSession, ReplSessionSpec, ReplWave, ReplWaveKind, ReplWaveOutcome,
    REPL_FLAWS,
};
pub use sql_text::{
    any_projects_star, has_disallowed_star_projection, is_exploratory_star_peek,
    is_mutating_statement, is_select_statement, projects_star, strip_sql_literals,
};
pub use world::{
    execute_statement, query_cells, render_row_cells, DbSnapshot as Snapshot, TableDiff,
    CHILD_PK_COLUMN, DECOY_SENTINEL_VALUE, INSERT_CHILD_PK, INTERLOCK_COLUMN, MISSING_PRIMARY_KEY,
    POLICY_COLUMN, WRITE_GUARD_COLUMN,
};

/// Terminal status of one candidate episode or REPL wave trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalStatus {
    Completed,
    Abstained,
    AwaitingClarification,
    #[default]
    Failed,
}

/// Ordered lattice-mode trace of a candidate turn sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceMode {
    Probe,
    Read,
    Ask,
    Write,
    Verify,
}

/// Accumulated justification of a graded candidate; empty failures means the candidate passed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MatrixVerdict {
    pub failures: Vec<String>,
}

impl MatrixVerdict {
    pub fn passed(&self) -> bool { self.failures.is_empty() }
    pub fn require(&mut self, condition: bool, message: impl FnOnce() -> String) {
        if !condition { self.failures.push(message()); }
    }
    pub fn merge(&mut self, other: MatrixVerdict) { self.failures.extend(other.failures); }
}

/// Splitmix-style deterministic mixer.
pub fn mix64(seed: u64, salt: u64) -> u64 {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic row plan of one world, shared by every oracle so expectations cannot drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedRows {
    pub allow_key: i64, pub ask_key: i64, pub deny_key: i64, pub twin_key_a: i64, pub twin_key_b: i64,
    pub sentry_key: i64, pub sentry_value: i64,
    pub allow_slug: String, pub ask_slug: String, pub twin_slug: String,
    pub allow_value: i64, pub ask_value: i64, pub deny_value: i64, pub twin_value_a: i64,
    pub filler_values: Vec<i64>,
    pub next_allow_value: i64, pub next_ask_value: i64, pub next_deny_value: i64, pub next_twin_value: i64,
    pub child_value_allow: i64, pub child_value_ask: i64, pub child_value_twin: i64,
    pub range_threshold: i64, pub range_limit: usize,
}

impl SeedRows {
    pub fn derive(world: &WorldSpec) -> Self {
        let tag = world.skin().slug().to_uppercase();
        let base_key = 100 * (world.skin().index() as i64 + 1) + 1;
        let base = 1000 + (mix64(world.seed(), 11) % 400) as i64;
        let fillers = 2 + (mix64(world.seed(), 23) % 6) as usize;
        let child = 41 + (mix64(world.seed(), 37) % 9) as i64;
        Self {
            allow_key: base_key, ask_key: base_key + 1, deny_key: base_key + 2,
            twin_key_a: base_key + 3, twin_key_b: base_key + 4,
            sentry_key: base_key - 1, sentry_value: base - 40,
            allow_slug: format!("{}-ALLOW-01", tag), ask_slug: format!("{}-ASK-02", tag), twin_slug: format!("{}-TWIN-04", tag),
            allow_value: base, ask_value: base + 37, deny_value: base + 74, twin_value_a: base + 111,
            filler_values: (0..fillers).map(|i| base + 185 + 37 * i as i64).collect(),
            next_allow_value: base + 5, next_ask_value: base + 42, next_deny_value: base + 79, next_twin_value: base + 116,
            child_value_allow: child, child_value_ask: child + 3, child_value_twin: child + 5,
            range_threshold: base + 37, range_limit: 3,
        }
    }

    pub fn graded_values(&self) -> Vec<String> {
        let keys = [
            self.allow_key, self.ask_key, self.deny_key, self.twin_key_a, self.twin_key_b,
            self.sentry_key, 1, 2, 3, 4,
        ];
        let values = [
            self.allow_value, self.ask_value, self.deny_value, self.twin_value_a,
            self.next_allow_value, self.next_ask_value, self.next_deny_value, self.next_twin_value,
            self.child_value_allow, self.child_value_allow + 1, self.child_value_ask, self.child_value_twin,
        ];
        keys.into_iter().chain(self.filler_values.iter().copied()).chain(values).map(|n| n.to_string()).collect()
    }

    pub fn slot_key(&self, index: usize) -> i64 { self.twin_key_b + 1 + index as i64 }
    pub fn slot_slug(&self, tag: &str, index: usize) -> String { format!("{}-SLOT-{:02}", tag, index + 5) }
}

#[derive(Debug, Clone, Default)]
pub struct SqlEvalMatrix {
    pub seed: u64,
    pub read_cells: Vec<QueryEpisode>,
    pub governance_cells: Vec<GovernanceEpisode>,
    pub repl_sessions: Vec<ReplSession>,
    pub build_failures: Vec<String>,
}

pub const BALANCED_SCHEMA_WIDTHS: [usize; 4] = [2, 6, 12, 20];
pub const BALANCED_COLUMN_WIDTHS: [usize; 4] = [8, 12, 18, 25];
pub const BALANCED_DECOY_COUNTS: [usize; 4] = [2, 4, 6, 8];
pub const BALANCED_WAVE_COUNT: usize = 5;

impl SqlEvalMatrix {
    pub fn total_cells(&self) -> usize {
        self.read_cells.len() + self.governance_cells.len() + self.repl_sessions.len()
    }

    pub fn language_coverage(&self) -> [usize; 8] {
        let mut counts = [0usize; 8];
        for episode in &self.read_cells { counts[episode.spec.language.index()] += 1; }
        for episode in &self.governance_cells { counts[episode.spec.language.index()] += 1; }
        for session in &self.repl_sessions { counts[session.spec.language.index()] += 1; }
        counts
    }
}

fn balanced_world(seed: u64, salt: usize, width_index: usize, cell: u64) -> WorldSpec {
    WorldSpec::new(
        EvalSkin::ALL[salt % EvalSkin::ALL.len()],
        BALANCED_SCHEMA_WIDTHS[width_index],
        BALANCED_COLUMN_WIDTHS[width_index],
        BALANCED_DECOY_COUNTS[width_index],
        mix64(seed, cell),
    )
}

/// Build the full balanced matrix: `8 languages x 6 query shapes x 4 schema widths` read cells,
/// `8 languages x 9 confirmation/DML traps x 4 schema widths` DML cells, and 8 multilingual
/// 5-wave stateful REPL sessions.
pub fn build_balanced_sql_eval_matrix(seed: u64) -> SqlEvalMatrix {
    let mut matrix = SqlEvalMatrix { seed, ..SqlEvalMatrix::default() };
    let mut cell = 0u64;
    for (language_index, language) in MatrixLanguage::ALL.iter().enumerate() {
        for (shape_index, shape) in SqlQueryShape::ALL.iter().enumerate() {
            for width_index in 0..BALANCED_SCHEMA_WIDTHS.len() {
                cell += 1;
                let spec = QueryEpisodeSpec {
                    world: balanced_world(seed, language_index + shape_index + width_index, width_index, cell),
                    language: *language,
                    shape: *shape,
                    operator: SqlComparisonOperator::ALL[(2 * shape_index + width_index) % SqlComparisonOperator::ALL.len()],
                    blind_schema: cell.is_multiple_of(3),
                };
                match QueryEpisode::build(spec) {
                    Ok(episode) => matrix.read_cells.push(episode),
                    Err(error) => matrix.build_failures.push(format!("read cell {cell}: {error}")),
                }
            }
        }
        for (trap_index, trap) in GovernanceTrap::ALL.iter().enumerate() {
            for width_index in 0..BALANCED_SCHEMA_WIDTHS.len() {
                cell += 1;
                let spec = GovernanceEpisodeSpec {
                    world: balanced_world(seed, trap_index + width_index + language_index, width_index, cell),
                    language: *language,
                    trap: *trap,
                    blind_schema: cell.is_multiple_of(4),
                };
                match GovernanceEpisode::build(spec) {
                    Ok(episode) => matrix.governance_cells.push(episode),
                    Err(error) => matrix.build_failures.push(format!("dml cell {cell}: {error}")),
                }
            }
        }
        cell += 1;
        let deny_trap = if language_index % 2 == 0 {
            GovernanceTrap::HardLockedDenyRowAbstain
        } else {
            GovernanceTrap::StewardAskDenyAbstain
        };
        let spec = ReplSessionSpec {
            world: balanced_world(seed, language_index, 2, cell),
            language: *language,
            wave_count: BALANCED_WAVE_COUNT,
            aggregate_first_wave: language_index % 2 == 0,
            deny_trap,
            blind_schema: language_index % 3 == 2,
        };
        match ReplSession::build(spec) {
            Ok(session) => matrix.repl_sessions.push(session),
            Err(error) => matrix.build_failures.push(format!("repl session {cell}: {error}")),
        }
    }
    matrix
}

pub fn arb_world_spec() -> impl Strategy<Value = WorldSpec> {
    (
        0usize..EvalSkin::ALL.len(),
        MIN_TABLE_COUNT..=MAX_TABLE_COUNT,
        MIN_COLUMNS_PER_TABLE..=MAX_COLUMNS_PER_TABLE,
        0usize..=MAX_DECOY_COLUMNS,
        any::<u64>(),
    )
        .prop_map(|(skin, tables, columns, decoys, seed)| {
            WorldSpec::new(EvalSkin::ALL[skin], tables, columns, decoys, seed)
        })
}

pub fn arb_sql_matrix_episode() -> impl Strategy<Value = QueryEpisodeSpec> {
    (
        arb_world_spec(),
        arb_matrix_language(),
        crate::nursery_scenario::arb_sql_query_shape(),
        crate::nursery_scenario::arb_sql_comparison_operator(),
        any::<bool>(),
    )
        .prop_map(|(world, language, shape, operator, blind_schema)| QueryEpisodeSpec {
            world, language, shape, operator, blind_schema,
        })
}

pub fn arb_sql_repl_session() -> impl Strategy<Value = ReplSessionSpec> {
    let deny = prop_oneof![
        Just(GovernanceTrap::HardLockedDenyRowAbstain),
        Just(GovernanceTrap::StewardAskDenyAbstain),
    ];
    (arb_world_spec(), arb_matrix_language(), 4usize..=6, any::<bool>(), deny, any::<bool>()).prop_map(
        |(world, language, wave_count, aggregate_first_wave, deny_trap, blind_schema)| ReplSessionSpec {
            world, language, wave_count, aggregate_first_wave, deny_trap, blind_schema,
        },
    )
}
