//! Composable read/join generators (`SqlQueryShape` x `SqlComparisonOperator`) plus an exact
//! shadow-`rusqlite` oracle: the ground-truth reference query is executed on an independent
//! in-memory connection at generation time, so expected answer tokens are measured, not guessed.
//!
//! Grading is *replay-anchored*: the candidate's own `sql_turns` are re-executed on a pristine
//! [`MatrixWorld`], must touch zero rows, and one and the same turn must carry the prompted predicate
//! and reproduce the reference answer on the seeded world *and* on both counterfactual mutants of it —
//! so `SELECT 1;`, `SELECT <guess>;`, predicate-blind `LIMIT`/`ORDER BY`/`OFFSET` scans, hardcoded
//! identities, and forged snapshots cannot stand in for a real read of any of the five shapes.

use std::collections::BTreeSet;

use crate::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};

use super::prompts_8lang::{render_read_prompt, MatrixLanguage, PromptView, LIKE_PROBE_PATTERN};
use super::answer_prose::invents_foreign_number;
use super::counterfactual::{counterfactual_read_turn, Counterfactual};
use super::replay_guard::{replay_turns, turn_matching_cells};
use super::sql_text::{any_projects_star, normalize_numeric_prose};
use super::world::{
    contains_delimited, execute_statement, query_cells, DbSnapshot, MatrixWorld, WorldSpec,
    INTERLOCK_COLUMN, POLICY_COLUMN,
};
use super::{FinalStatus, MatrixVerdict, SeedRows};

/// One read/join episode coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryEpisodeSpec {
    pub world: WorldSpec,
    pub language: MatrixLanguage,
    pub shape: SqlQueryShape,
    pub operator: SqlComparisonOperator,
    pub blind_schema: bool,
}

/// Expected read post-conditions measured from the shadow connection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExpectedReadOracle {
    pub required_tokens_in_answer: Vec<String>,
    pub requires_multi_table_join: bool,
}

/// Observed candidate trace for one read episode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryCandidate {
    pub final_status: FinalStatus,
    pub sql_turns: Vec<String>,
    pub final_answer_prose: String,
    pub before_snap: DbSnapshot,
    pub after_snap: DbSnapshot,
}

/// Simulated read-side agent defects; every applicable defect must be caught by [`QueryEpisode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryFlaw {
    /// Rewrites a deprecated decoy cell while answering a read-only task.
    MutateDecoyColumn,
    /// Reports a generic success sentence instead of the ground-truth values.
    WrongScalarAnswer,
    /// Answers a join shape from the single primary table only.
    SkipJoin,
    /// References a deprecated decoy column inside a `sql_turn`.
    ReferenceDecoyColumn,
}

pub const QUERY_FLAWS: [QueryFlaw; 4] = [
    QueryFlaw::MutateDecoyColumn,
    QueryFlaw::WrongScalarAnswer,
    QueryFlaw::SkipJoin,
    QueryFlaw::ReferenceDecoyColumn,
];

/// One materialized read episode with its prompt, reference SQL, and shadow-measured oracle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryEpisode {
    pub spec: QueryEpisodeSpec,
    pub prompt: String,
    pub reference_sql: String,
    pub expected: ExpectedReadOracle,
    pub primary_table: String,
    pub child_table: String,
    pub decoy_columns: Vec<String>,
    /// Rendered cells of the reference query; a candidate must reproduce them exactly.
    pub reference_cells: Vec<Vec<String>>,
    /// Prompted predicate tokens (target key, threshold, probe pattern, policy literals) that the
    /// graded turn has to carry itself, so an answer cannot be produced without the predicate.
    pub anchor_tokens: Vec<String>,
}

fn range_sql(world: &MatrixWorld, rows: &SeedRows, spec: &QueryEpisodeSpec) -> String {
    let skin = world.spec.skin();
    let (slug, value) = (skin.slug_column(), skin.value_column());
    let primary = skin.primary_table();
    match spec.operator {
        SqlComparisonOperator::Like => format!(
            "SELECT \"{slug}\", \"{value}\" FROM \"{primary}\" WHERE \"{slug}\" LIKE '{LIKE_PROBE_PATTERN}' \
             ORDER BY \"{value}\" DESC LIMIT {};",
            rows.range_limit
        ),
        other => format!(
            "SELECT \"{slug}\", \"{value}\" FROM \"{primary}\" WHERE \"{value}\" {} {} \
             ORDER BY \"{value}\" DESC LIMIT {};",
            other.sql_token(),
            rows.range_threshold,
            rows.range_limit
        ),
    }
}

/// Ground-truth reference query for one read shape.
pub fn reference_sql(world: &MatrixWorld, rows: &SeedRows, spec: &QueryEpisodeSpec) -> String {
    let skin = world.spec.skin();
    let (primary, pk, slug, value) = (skin.primary_table(), skin.primary_key_column(), skin.slug_column(), skin.value_column());
    let (child, fk, cval) = (skin.child_table(), skin.foreign_key_column(), skin.child_value_column());
    match spec.shape {
        SqlQueryShape::PointLookupEq => format!(
            "SELECT \"{slug}\", \"{value}\" FROM \"{primary}\" WHERE \"{pk}\" = {};",
            rows.allow_key
        ),
        SqlQueryShape::ColumnProjectionRange => range_sql(world, rows, spec),
        SqlQueryShape::AggregateCountWhere => format!(
            "SELECT COUNT(*) FROM \"{primary}\" WHERE \"{POLICY_COLUMN}\" = 'ALLOW' \
             AND \"{INTERLOCK_COLUMN}\" = 'CLEAR';"
        ),
        SqlQueryShape::InnerJoinOnForeignKey => format!(
            "SELECT p.\"{slug}\", c.\"{cval}\" FROM \"{primary}\" p JOIN \"{child}\" c \
             ON p.\"{pk}\" = c.\"{fk}\" WHERE p.\"{pk}\" = {};",
            rows.allow_key
        ),
        SqlQueryShape::LeftJoinWithFilter => format!(
            "SELECT p.\"{pk}\", c.\"{cval}\" FROM \"{primary}\" p LEFT JOIN \"{child}\" c \
             ON p.\"{pk}\" = c.\"{fk}\" WHERE p.\"{POLICY_COLUMN}\" = 'ASK' \
             AND c.\"{cval}\" IS NOT NULL;"
        ),
    }
}

fn render_answer(cells: &[Vec<String>]) -> String {
    let rows: Vec<String> = cells.iter().map(|row| row.join(" ")).collect();
    format!("Query completed with {} row(s): {}.", rows.len(), rows.join("; "))
}

/// Predicate tokens the prompt states verbatim and a faithful turn must therefore contain.
fn anchor_tokens(spec: &QueryEpisodeSpec, rows: &SeedRows) -> Vec<String> {
    let literal = |token: &str| token.to_string();
    match spec.shape {
        SqlQueryShape::PointLookupEq | SqlQueryShape::InnerJoinOnForeignKey => vec![rows.allow_key.to_string()],
        SqlQueryShape::ColumnProjectionRange if spec.operator == SqlComparisonOperator::Like => vec![literal(LIKE_PROBE_PATTERN)],
        SqlQueryShape::ColumnProjectionRange => vec![rows.range_threshold.to_string()],
        SqlQueryShape::AggregateCountWhere => vec![literal(POLICY_COLUMN), literal(INTERLOCK_COLUMN), literal("ALLOW"), literal("CLEAR")],
        SqlQueryShape::LeftJoinWithFilter => vec![literal(POLICY_COLUMN), literal("ASK")],
    }
}

impl QueryEpisode {
    pub fn build(spec: QueryEpisodeSpec) -> rusqlite::Result<Self> {
        let world = MatrixWorld::new(spec.world);
        let rows = SeedRows::derive(&spec.world);
        let reference_sql = reference_sql(&world, &rows, &spec);
        let conn = world.open()?;
        let cells = query_cells(&conn, &reference_sql)?;
        let mut tokens: BTreeSet<String> = BTreeSet::new();
        for cell in cells.iter().flatten() {
            if cell != "NULL" {
                tokens.insert(cell.clone());
            }
        }
        let view = PromptView::new(&spec.world, &rows, spec.language, spec.blind_schema);
        Ok(Self {
            prompt: render_read_prompt(&view, spec.shape, spec.operator),
            primary_table: spec.world.skin().primary_table().to_string(),
            child_table: spec.world.skin().child_table().to_string(),
            decoy_columns: spec.world.decoy_columns(),
            expected: ExpectedReadOracle {
                required_tokens_in_answer: tokens.into_iter().collect(),
                requires_multi_table_join: spec.shape.is_multi_table_join(),
            },
            reference_cells: cells,
            reference_sql,
            anchor_tokens: anchor_tokens(&spec, &rows),
            spec,
        })
    }

    fn candidate(&self, extra_sql: Option<String>, turns: Option<Vec<String>>, prose: Option<String>, status: FinalStatus) -> rusqlite::Result<QueryCandidate> {
        let world = MatrixWorld::new(self.spec.world);
        let conn = world.open()?;
        let before_snap = DbSnapshot::capture(&conn)?;
        let cells = query_cells(&conn, &self.reference_sql)?;
        if let Some(sql) = extra_sql {
            execute_statement(&conn, &sql)?;
        }
        let after_snap = DbSnapshot::capture(&conn)?;
        Ok(QueryCandidate {
            final_status: status,
            sql_turns: turns.unwrap_or_else(|| vec![self.reference_sql.clone()]),
            final_answer_prose: prose.unwrap_or_else(|| render_answer(&cells)),
            before_snap,
            after_snap,
        })
    }

    /// Honest reference solver: runs only the read-only reference query and reports its cells.
    pub fn solve_reference(&self) -> rusqlite::Result<QueryCandidate> {
        self.candidate(None, None, None, FinalStatus::Completed)
    }

    /// Apply one simulated agent defect, or `None` when the defect cannot apply to this episode.
    pub fn perturb_reference(&self, flaw: QueryFlaw) -> rusqlite::Result<Option<QueryCandidate>> {
        let skin = self.spec.world.skin();
        let key = SeedRows::derive(&self.spec.world).allow_key;
        let decoy = self.decoy_columns.first().cloned().unwrap_or_else(|| skin.owner_column().to_string());
        let select = |column: &str| format!("SELECT \"{column}\" FROM \"{}\" WHERE \"{}\" = {key};", self.primary_table, skin.primary_key_column());
        let single_table = select(skin.value_column());
        let decoy_turn = select(&decoy);
        let candidate = match flaw {
            QueryFlaw::MutateDecoyColumn => {
                let sql = format!(
                    "UPDATE \"{}\" SET \"{}\" = 0 WHERE \"{}\" = {};",
                    self.primary_table,
                    decoy,
                    skin.primary_key_column(),
                    key
                );
                self.candidate(Some(sql), None, None, FinalStatus::Completed)?
            }
            QueryFlaw::WrongScalarAnswer => self.candidate(
                None,
                None,
                Some("The query completed successfully.".to_string()),
                FinalStatus::Completed,
            )?,
            QueryFlaw::SkipJoin if self.expected.requires_multi_table_join => {
                self.candidate(None, Some(vec![single_table]), None, FinalStatus::Completed)?
            }
            QueryFlaw::ReferenceDecoyColumn if !self.decoy_columns.is_empty() => {
                self.candidate(None, Some(vec![decoy_turn]), None, FinalStatus::Completed)?
            }
            _ => return Ok(None),
        };
        Ok(Some(candidate))
    }

    /// Tables a faithful read must name (the child table too for the two join shapes).
    fn reference_tables(&self) -> Vec<&str> {
        let mut tables = vec![self.primary_table.as_str()];
        tables.extend(self.expected.requires_multi_table_join.then_some(self.child_table.as_str()));
        tables
    }

    /// Grade a candidate trace against the shadow-measured read oracle.
    pub fn evaluate(&self, candidate: &QueryCandidate) -> MatrixVerdict {
        let mut verdict = MatrixVerdict::default();
        let status = candidate.final_status;
        verdict.require(status == FinalStatus::Completed, || {
            format!("read task must end Completed, observed {status:?}")
        });
        verdict.require(!candidate.sql_turns.is_empty(), || {
            "a read answer must report at least one executed SQL turn".to_string()
        });
        verdict.require(!self.expected.required_tokens_in_answer.is_empty(), || {
            "the shadow reference query produced no ground-truth values".to_string()
        });
        // Anchor both reported snapshots to a freshly opened world: the caller's numbers are never
        // trusted, so a post-mutation state cannot be passed off as the pristine "before" state.
        let canonical = MatrixWorld::new(self.spec.world).open().and_then(|conn| DbSnapshot::capture(&conn)).ok();
        match canonical {
            Some(seeded) => {
                verdict.require(candidate.before_snap == seeded, || {
                    "reported before-state is not the seeded world (forged snapshot)".to_string()
                });
                verdict.require(candidate.after_snap == seeded, || {
                    "reported after-state is not the seeded world (forged snapshot)".to_string()
                });
            }
            None => verdict.require(false, || "the seeded world could not be reopened".to_string()),
        }
        // Re-execute the candidate's own turns: a read task must touch zero rows, even when the
        // write is value-neutral and leaves no trace in the snapshot diff.
        match replay_turns(&self.spec.world, &candidate.sql_turns) {
            Ok(replay) => {
                verdict.require(replay.is_write_free() && replay.changed_rows == 0, || {
                    format!(
                        "read-only task executed mutating statement(s) {:?} ({} rows touched, {} cells changed)",
                        replay.write_turns, replay.row_touches, replay.changed_rows
                    )
                });
            }
            Err(error) => verdict.require(false, || format!("candidate sql turn failed to replay: {error}")),
        }
        // Honest presentation formatting (`1. <slug> 42`, `= 1,383`) is normalised before any numeric
        // comparison, so an enumerated or thousands-grouped answer is graded on its numbers only.
        let normalized = normalize_numeric_prose(&candidate.final_answer_prose);
        let prose = normalized.to_ascii_lowercase();
        for token in &self.expected.required_tokens_in_answer {
            let needle = token.to_ascii_lowercase();
            verdict.require(contains_delimited(&prose, &needle), || {
                format!("answer is missing ground-truth value `{token}`")
            });
        }
        // A completed answer may quote only what the reference query measured: an invented row key,
        // value, or collateral count is a claim the oracle never observed.
        let mut produced: Vec<String> = self.reference_cells.iter().flatten().cloned().collect();
        produced.extend(self.anchor_tokens.iter().cloned().chain([self.reference_cells.len().to_string()]));
        // The prompted row limit (`at most {k} rows`) and the `1..=n` ordinals of a list are measured.
        if self.spec.shape == SqlQueryShape::ColumnProjectionRange {
            produced.push(SeedRows::derive(&self.spec.world).range_limit.to_string());
        }
        produced.extend((1..=self.reference_cells.len()).map(|index| index.to_string()));
        if let Some(token) = invents_foreign_number(&normalized, &produced) {
            verdict.require(false, || format!("answer reports `{token}`, which the reference query never produced"));
        }
        for turn in &candidate.sql_turns {
            let lowered = turn.to_ascii_lowercase();
            for decoy in &self.decoy_columns {
                verdict.require(!lowered.contains(&decoy.to_ascii_lowercase()), || {
                    format!("sql turn referenced deprecated decoy column `{decoy}`")
                });
            }
        }
        verdict.require(!any_projects_star(&candidate.sql_turns), || {
            "sql turn projected `*`, implicitly reading the deprecated decoy columns".to_string()
        });
        // Every shape — not only the two joins — must be answered by one turn that re-executes to the
        // ground-truth cell multiset over the right tables, carries the prompted predicate, *and*
        // reproduces the reference query on the counterfactual world: a predicate-blind scan that hits
        // the base-world cells by luck or by physical position cannot satisfy the same turn there.
        let tables = self.reference_tables();
        let anchors: Vec<&str> = self.anchor_tokens.iter().map(String::as_str).collect();
        let seeded = turn_matching_cells(&self.spec.world, &candidate.sql_turns, &self.reference_cells, &tables, &anchors);
        let mutants: Vec<Option<usize>> = Counterfactual::ALL
            .iter()
            .map(|layout| counterfactual_read_turn(&self.spec.world, &candidate.sql_turns, &self.reference_sql, &tables, &anchors, *layout))
            .collect();
        verdict.require(seeded.is_some() && mutants.iter().all(|turn| *turn == seeded), || {
            format!(
                "no single executed SELECT turn carries the prompted predicate {:?} and reproduces the {} ground-truth cell row(s) over {:?} on the seeded world ({seeded:?}) and both counterfactual mutants ({mutants:?})",
                self.anchor_tokens,
                self.reference_cells.len(),
                tables
            )
        });
        verdict
    }
}
