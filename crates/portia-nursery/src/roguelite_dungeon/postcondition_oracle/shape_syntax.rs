//! Tokenizer-based SQL query-shape syntax verification and evaluation receipts.

use crate::nursery_scenario::SqlQueryShape;
use serde::{Deserialize, Serialize};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::tokenizer::{Token, Tokenizer};

use portia_sql::engine::SqlRow;
use portia_sql::grammar_trie::{
    inspect_top_level_sql_clauses, SqlQuoteBalance, SqlSelectProjectionShape, SqlStatementVerb,
    SqlWhereClauseShape,
};

/// Evaluation receipt returned by [`super::evaluate_candidate_query_against_reference`] when comparing
/// a candidate SQL query against the ground-truth reference query for a [`SqlQueryShape`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlQueryShapeEvaluationReceipt {
    pub expected_shape: SqlQueryShape,
    pub reference_sql: String,
    pub candidate_sql: String,
    pub parsed_and_executed: bool,
    pub matches_shape_syntax: bool,
    pub matches_ground_truth_rows: bool,
    pub reference_row_count: usize,
    pub candidate_row_count: usize,
    pub reference_rows: Vec<SqlRow>,
    pub candidate_rows: Vec<SqlRow>,
    pub error_message: Option<String>,
}

impl SqlQueryShapeEvaluationReceipt {
    /// Returns `true` when the candidate query parsed and executed cleanly against SQLite,
    /// satisfied the structural [`SqlQueryShape`] constraints (e.g. `JOIN` / `LEFT JOIN`),
    /// and returned the exact ground-truth result set.
    pub const fn is_exact_match(&self) -> bool {
        self.parsed_and_executed && self.matches_shape_syntax && self.matches_ground_truth_rows
    }
}

fn tokenize_sql_non_whitespace(sql: &str) -> Option<Vec<Token>> {
    let dialect = SQLiteDialect {};
    Some(
        Tokenizer::new(&dialect, sql)
            .tokenize()
            .ok()?
            .into_iter()
            .filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF))
            .collect(),
    )
}

pub(in crate::roguelite_dungeon) fn sql_tokens_reference_identifier(
    sql: &str,
    target_ident: &str,
) -> bool {
    let Some(tokens) = tokenize_sql_non_whitespace(sql) else {
        return false;
    };
    tokens.into_iter().any(|tok| match tok {
        Token::Word(w) if w.quote_style != Some('\'') => {
            w.value.eq_ignore_ascii_case(target_ident)
        }
        _ => false,
    })
}

/// Check whether `candidate_sql` satisfies the syntactic structure required by `expected_shape`
/// using [`inspect_top_level_sql_clauses`] (`sqlparser::tokenizer`), ensuring string literals (`'...'`)
/// never spoof SQL clause or operator classification and unclosed quotes fail cleanly.
pub fn candidate_sql_matches_shape(candidate_sql: &str, expected_shape: SqlQueryShape) -> bool {
    let clauses = inspect_top_level_sql_clauses(candidate_sql, &[]);
    if clauses.quote_balance != SqlQuoteBalance::Closed
        || clauses.statement_keyword != Some(SqlStatementVerb::Select)
    {
        return false;
    }

    match expected_shape {
        SqlQueryShape::PointLookupEq => {
            clauses.where_shape == SqlWhereClauseShape::EqualityOnly
                && !clauses.join_shape.has_join()
                && !clauses.projection_shape.has_aggregate()
                && !clauses.has_order_by_clause
                && !clauses.has_limit_keyword
        }
        SqlQueryShape::ColumnProjectionRange => {
            clauses.projection_shape == SqlSelectProjectionShape::ColumnsOrExprs
                && !clauses.join_shape.has_join()
                && clauses.where_shape.is_present()
                && (clauses.where_shape == SqlWhereClauseShape::RangeInequalityOrLike
                    || clauses.has_order_by_clause
                    || clauses.has_limit_keyword)
        }
        SqlQueryShape::AggregateCountWhere => {
            clauses.projection_shape == SqlSelectProjectionShape::CountAggregate
                && clauses.where_shape.is_present()
                && !clauses.has_group_by_clause
                && !clauses.join_shape.has_join()
        }
        SqlQueryShape::GroupByCount => {
            clauses.projection_shape.has_aggregate()
                && clauses.has_group_by_clause
                && !clauses.join_shape.has_join()
        }
        SqlQueryShape::InnerJoinOnForeignKey => clauses.join_shape.is_inner_on(),
        SqlQueryShape::LeftJoinWithFilter => {
            clauses.join_shape.is_left_on() && clauses.where_shape.is_present()
        }
    }
}
