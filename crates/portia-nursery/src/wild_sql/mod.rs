//! `wild_sql` — Messy Real-World SQLite Schema Evaluation Suite (`24` deterministic episodes across
//! `4` authentic relational schemas: composite `WITHOUT ROWID`, ANSI-quoted reserved keywords,
//! nullable `REAL` sensor calibrations with `-3.75` drifts, and 3-table `ON DELETE RESTRICT` joins).

pub mod episodes;
pub mod eval;
pub mod schemas;

pub use episodes::build_wild_sql_eval_suite;
pub use eval::{WildSqlEpisode, WildSqlSubmission, WildSqlTask, WildSqlVerdict};
pub use schemas::WildSqlSchemaKind;
