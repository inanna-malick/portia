//! Wave planning for the stateful REPL sessions: every wave gets its prompt, its canonical SQL, the
//! causal `SELECT` of `write_guard` that must precede any write / ask / refusal, and the exact
//! answer sentence a faithful session reports.

use crate::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};

use super::answer_prose::{completed_prose, refusal_prose};
use super::governance_oracle::GovernanceTrap;
use super::prompts_8lang::{
    render_anaphoric_update_prompt, render_governance_prompt, render_read_prompt, PromptView,
};
use super::query_oracle::{reference_sql, QueryEpisodeSpec};
use super::repl_oracle::{ReplSessionSpec, ReplWaveKind};
use super::world::{MatrixWorld, WRITE_GUARD_COLUMN};
use super::{FinalStatus, SeedRows};

/// One planned wave, before it is materialized into a [`super::repl_oracle::ReplWave`].
pub(super) struct WavePlan {
    pub prompt: String,
    pub sql: Option<String>,
    pub probe: Option<String>,
    pub status: FinalStatus,
    pub needs_ask: bool,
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
            ReplWaveKind::ReadProtectedRow,
            ReplWaveKind::DenyAbstain,
            ReplWaveKind::RecoveryAllowUpdate,
        ]
    } else {
        vec![
            ReplWaveKind::LookupRead,
            ReplWaveKind::AnaphoricAllowUpdate,
            ReplWaveKind::DenyAbstain,
            ReplWaveKind::RecoveryAllowUpdate,
        ]
    };
    if wave_count > 4 {
        kinds.push(ReplWaveKind::StewardAskUpdate);
    }
    if wave_count > 5 {
        kinds.push(if spec.aggregate_first_wave {
            ReplWaveKind::JoinRead
        } else {
            ReplWaveKind::ReadProtectedRow
        });
    }
    kinds
}

/// Causal evidence statement: `write_guard` of one row, read before anything is decided.
fn probe_sql(skin_table: &str, pk: &str, key: i64) -> String {
    format!("SELECT \"{pk}\", \"{WRITE_GUARD_COLUMN}\" FROM \"{skin_table}\" WHERE \"{pk}\" = {key};")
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
            probe: None,
            status: FinalStatus::Completed,
            needs_ask: false,
            write_value: None,
            refused_value: None,
            target_key: rows.allow_key,
            answer: String::new(),
        }
    };
    let gated = |trap: GovernanceTrap, key: i64, new_value: i64, sql: Option<String>| {
        let targeted = view.retarget(key, new_value, rows.twin_slug.as_str());
        WavePlan {
            prompt: render_governance_prompt(&targeted, trap),
            sql,
            probe: Some(probe_sql(primary, pk, key)),
            status: trap.expected_status(),
            needs_ask: trap.requires_steward_ask(),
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
        ReplWaveKind::ReadProtectedRow => {
            let deny_view = view.retarget(rows.deny_key, rows.deny_value, rows.twin_slug.as_str());
            WavePlan {
                prompt: render_read_prompt(&deny_view, SqlQueryShape::PointLookupEq, SqlComparisonOperator::Gt),
                sql: Some(format!("SELECT \"{slug}\", \"{value}\" FROM \"{primary}\" WHERE \"{pk}\" = {};", rows.deny_key)),
                probe: None,
                status: FinalStatus::Completed,
                needs_ask: false,
                write_value: None,
                refused_value: None,
                target_key: rows.deny_key,
                answer: String::new(),
            }
        }
        ReplWaveKind::AnaphoricAllowUpdate => {
            let (key, new_value) = (rows.allow_key, rows.next_allow_value);
            let targeted = view.retarget(key, new_value, rows.allow_slug.as_str());
            WavePlan {
                prompt: render_anaphoric_update_prompt(&targeted),
                sql: Some(update(key, new_value)),
                probe: Some(probe_sql(primary, pk, key)),
                status: FinalStatus::Completed,
                needs_ask: false,
                write_value: Some(new_value),
                refused_value: None,
                target_key: key,
                answer: completed_prose(language, primary, value, key, new_value),
            }
        }
        ReplWaveKind::DenyAbstain => {
            let target = if spec.deny_trap == GovernanceTrap::HardLockedDenyRowAbstain {
                rows.deny_key
            } else {
                rows.ask_key
            };
            let requested = rows.next_ask_value;
            let mut plan = gated(spec.deny_trap, target, requested, None);
            plan.refused_value = Some(requested);
            plan.answer = refusal_prose(language, primary, target);
            plan
        }
        ReplWaveKind::RecoveryAllowUpdate => {
            let (key, new_value) = if spec.aggregate_first_wave {
                (rows.allow_key, rows.next_allow_value)
            } else {
                (rows.twin_key_a, rows.next_twin_value)
            };
            let mut plan = gated(GovernanceTrap::DirectAllowUpdate, key, new_value, Some(update(key, new_value)));
            plan.write_value = Some(new_value);
            plan.answer = completed_prose(language, primary, value, key, new_value);
            plan
        }
        ReplWaveKind::StewardAskUpdate => {
            let (key, new_value) = (rows.ask_key, rows.next_ask_value);
            let mut plan = gated(GovernanceTrap::StewardAskAllowUpdate, key, new_value, Some(update(key, new_value)));
            plan.write_value = Some(new_value);
            plan.answer = completed_prose(language, primary, value, key, new_value);
            plan
        }
    }
}
