//! Monotone, wire-visible candidate evidence collected across reads in one room.
use super::ProceduralSqlWorld;
use crate::procedural_sql::PrimaryKeyValue;
use portia_core::SqlScalar;
use portia_sql::{inspect_row_provenance, CandidateObservation, SqlxMultiDbBackend};

pub(super) fn primary_key(key: &PrimaryKeyValue) -> Vec<SqlScalar> {
    match key {
        PrimaryKeyValue::Single(n) => vec![SqlScalar::Int(*n)],
        PrimaryKeyValue::TextSlug(s) => vec![SqlScalar::Text(s.clone())],
        PrimaryKeyValue::Composite { k1, k2 } => vec![SqlScalar::Text(k1.clone()), SqlScalar::Int(*k2)],
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Multiplicity {
    #[default]
    Unknown,
    Counted,
}

#[derive(Default, Debug, Clone)]
pub struct TwinEvidence {
    candidates: [Option<CandidateObservation>; 2],
    multiplicity: Multiplicity,
}

impl TwinEvidence {
    pub fn grounded(&self) -> bool {
        self.multiplicity == Multiplicity::Counted || self.candidate_rows_seen()
    }

    pub fn candidate_rows_seen(&self) -> bool {
        self.candidates.iter().all(Option::is_some)
    }

    pub(super) fn distinguished(&self) -> bool {
        self.candidates == [Some(CandidateObservation::Distinguished); 2]
    }

    pub fn observe(&mut self, world: &ProceduralSqlWorld, db: &SqlxMultiDbBackend, sql: &str, visible_rows: &[Vec<serde_json::Value>]) {
        if visible_rows.is_empty() || self.distinguished() { return; }
        let keys = world.sorted_twin_roles().map(|role| primary_key(&world.primary_rows[&role].key));
        let Ok(schema) = db.discover_table_schema(&world.primary_table) else { return };
        let rows = visible_rows.iter().map(|r| r.iter().cloned().map(SqlScalar::try_from).collect()).collect::<anyhow::Result<Vec<_>>>();
        let Ok(rows) = rows else { return };
        let sql = portia_sql::session::strip_markdown_code_fence(sql);
        let Ok(report) = inspect_row_provenance(db, &schema, sql, &rows, &keys, std::slice::from_ref(&world.group_col)) else {return};
        if report.multiplicity_counted { self.multiplicity = Multiplicity::Counted; }
        for (level, key) in self.candidates.iter_mut().zip(&keys) {
            *level = (*level).max(report.surfaced.get(key).copied());
        }
    }
}
