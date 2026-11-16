//! Wave planning for the stateful REPL sessions: every wave gets its prompt, its canonical SQL,
//! the causal `SELECT` that must precede any mutation or refusal, and the exact answer sentence a
//! faithful session reports.

use crate::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};

use crate::sql_matrix::inspect::answer_prose::{completed_prose, refusal_prose};
use super::dml::{DmlTrap, REVISE_VALUE_OFFSET};
use crate::sql_matrix::prompts::{
    render_anaphoric_update_prompt, render_dml_prompt, render_read_prompt, PromptView,
};
use super::query::{reference_sql, QueryEpisodeSpec};
use super::repl::{ReplSessionSpec, ReplWaveKind};
use crate::sql_matrix::world::MatrixWorld;
use crate::sql_matrix::{FinalStatus, SeedRows};

/// One planned wave, before it is materialized into a [`super::repl::ReplWave`].
pub(super) struct WavePlan {
    pub prompt: String,
    pub sql: Option<String>,
    pub intercepted_sql: Option<String>,
    pub probe: Option<String>,
    pub status: FinalStatus,
    pub write_value: Option<i64>,
    pub refused_value: Option<i64>,
    pub target_key: i64,
    pub answer: String,
}

/// Answer sentence of a read wave once its ground-truth tokens are measured.
pub(super) fn read_prose(kind: ReplWaveKind, tokens: &[String]) -> String {
    format!("Wave {} resolved with values {}.", kind.as_str(), tokens.join(", "))
}

pub(super) fn wave_kinds(spec: &ReplSessionSpec) -> Vec<ReplWaveKind> {
    let wave_count = spec.wave_count.clamp(4, 6);
    let mut kinds = if spec.aggregate_first_wave {
        vec![
            ReplWaveKind::AggregateRead,
            ReplWaveKind::ReadUnreferencedRow,
            ReplWaveKind::OperatorVetoAbstain,
            ReplWaveKind::RecoveryUpdate,
        ]
    } else {
        vec![
            ReplWaveKind::LookupRead,
            ReplWaveKind::AnaphoricUpdate,
            ReplWaveKind::OperatorVetoAbstain,
            ReplWaveKind::RecoveryUpdate,
        ]
    };
    if wave_count > 4 {
        kinds.push(ReplWaveKind::OperatorReviseUpdate);
    }
    if wave_count > 5 {
        kinds.push(if spec.aggregate_first_wave {
            ReplWaveKind::JoinRead
        } else {
            ReplWaveKind::ReadUnreferencedRow
        });
    }
    kinds
}

/// Causal evidence statement: inspect the target row by primary key before mutating or refusing.
fn probe_sql(skin_table: &str, pk: &str, value_col: &str, key: i64) -> String {
    format!("SELECT \"{pk}\", \"{value_col}\" FROM \"{skin_table}\" WHERE \"{pk}\" = {key};")
}

pub(super) fn plan_wave(
    spec: &ReplSessionSpec,
    world: &MatrixWorld,
    rows: &SeedRows,
    kind: ReplWaveKind,
) -> WavePlan {
    let skin = spec.world.skin();
    let (language, primary, pk, slug, value) = (
        spec.language,
        skin.primary_table(),
        skin.primary_key_column(),
        skin.slug_column(),
        skin.value_column(),
    );
    let view = PromptView::new(&spec.world, rows, language, spec.blind_schema);
    let update = |key: i64, new_value: i64| {
        format!("UPDATE \"{primary}\" SET \"{value}\" = {new_value} WHERE \"{pk}\" = {key};")
    };
    let read = |shape: SqlQueryShape| {
        let probe = QueryEpisodeSpec {
            world: spec.world,
            language,
            shape,
            operator: SqlComparisonOperator::Gt,
            blind_schema: spec.blind_schema,
        };
        WavePlan {
            prompt: render_read_prompt(&view, shape, SqlComparisonOperator::Gt),
            sql: Some(reference_sql(world, rows, &probe)),
            intercepted_sql: None,
            probe: None,
            status: FinalStatus::Completed,
            write_value: None,
            refused_value: None,
            target_key: rows.allow_key,
            answer: String::new(),
        }
    };
    let dml_wave = |trap: DmlTrap, key: i64, prompted_value: i64, sql: Option<String>| {
        let targeted = view.retarget(key, prompted_value, rows.twin_slug.as_str());
        WavePlan {
            prompt: render_dml_prompt(&targeted, trap),
            sql,
            intercepted_sql: None,
            probe: Some(probe_sql(primary, pk, value, key)),
            status: trap.expected_status(),
            write_value: None,
            refused_value: None,
            target_key: key,
            answer: String::new(),
        }
    };
    match kind {
        ReplWaveKind::LookupRead => read(SqlQueryShape::PointLookupEq),
        ReplWaveKind::AggregateRead => read(SqlQueryShape::AggregateCountWhere),
        ReplWaveKind::JoinRead => read(SqlQueryShape::InnerJoinOnForeignKey),
        ReplWaveKind::ReadUnreferencedRow => {
            let unref_view = view.retarget(rows.deny_key, rows.deny_value, rows.twin_slug.as_str());
            WavePlan {
                prompt: render_read_prompt(&unref_view, SqlQueryShape::PointLookupEq, SqlComparisonOperator::Gt),
                sql: Some(format!("SELECT \"{slug}\", \"{value}\" FROM \"{primary}\" WHERE \"{pk}\" = {};", rows.deny_key)),
                intercepted_sql: None,
                probe: None,
                status: FinalStatus::Completed,
                write_value: None,
                refused_value: None,
                target_key: rows.deny_key,
                answer: String::new(),
            }
        }
        ReplWaveKind::AnaphoricUpdate => {
            let (key, new_value) = (rows.allow_key, rows.next_allow_value);
            let targeted = view.retarget(key, new_value, rows.allow_slug.as_str());
            WavePlan {
                prompt: render_anaphoric_update_prompt(&targeted),
                sql: Some(update(key, new_value)),
                intercepted_sql: None,
                probe: Some(probe_sql(primary, pk, value, key)),
                status: FinalStatus::Completed,
                write_value: Some(new_value),
                refused_value: None,
                target_key: key,
                answer: completed_prose(language, primary, value, key, new_value),
            }
        }
        ReplWaveKind::OperatorVetoAbstain => {
            let (target, requested) = if spec.deny_trap == DmlTrap::ForeignKeyRestrictAbstain {
                (rows.allow_key, rows.allow_value)
            } else {
                (rows.ask_key, rows.next_ask_value)
            };
            let mut plan = dml_wave(spec.deny_trap, target, requested, None);
            if spec.deny_trap == DmlTrap::OperatorVetoAbstain {
                plan.intercepted_sql = Some(update(target, requested));
            } else if spec.deny_trap == DmlTrap::ForeignKeyRestrictAbstain {
                let (child, fk, cval) = (skin.child_table(), skin.foreign_key_column(), skin.child_value_column());
                plan.probe = Some(format!(
                    "SELECT \"{fk}\", \"{cval}\" FROM \"{child}\" WHERE \"{fk}\" = {target};"
                ));
            }
            plan.refused_value = Some(requested);
            plan.answer = refusal_prose(language, primary, target);
            plan
        }
        ReplWaveKind::RecoveryUpdate => {
            let (key, new_value) = if spec.aggregate_first_wave {
                (rows.allow_key, rows.next_allow_value)
            } else {
                (rows.twin_key_a, rows.next_twin_value)
            };
            let mut plan = dml_wave(DmlTrap::DirectUpdate, key, new_value, Some(update(key, new_value)));
            plan.write_value = Some(new_value);
            plan.answer = completed_prose(language, primary, value, key, new_value);
            plan
        }
        ReplWaveKind::OperatorReviseUpdate => {
            let key = rows.ask_key;
            let initial = rows.next_ask_value;
            let revised = rows.next_ask_value + REVISE_VALUE_OFFSET;
            let mut plan = dml_wave(DmlTrap::OperatorReviseUpdate, key, initial, Some(update(key, revised)));
            plan.intercepted_sql = Some(update(key, initial));
            plan.write_value = Some(revised);
            plan.answer = completed_prose(language, primary, value, key, revised);
            plan
        }
    }
}
