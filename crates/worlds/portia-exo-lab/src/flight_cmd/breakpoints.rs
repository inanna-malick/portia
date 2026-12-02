//! Interactive `FlightBreakpointPolicy` parser and per-turn breakpoint evaluator (`0` I/O).

use portia_core::coords::GlobalStep;
use portia_core::exo::FlightBreakpointPolicy;
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::WorktreePosture;
use serde::{Deserialize, Serialize};

/// Structured reason why a [`super::FlightSession`] paused warm or terminated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum FlightPauseReason {
    ThinkingBudgetAborted { global_step: GlobalStep },
    /// Whitened `Visit-41` lag-4 cosine exceeded `rut_v41_cos_threshold` or consecutive bounces >= 2.
    RutDetected {
        global_step: GlobalStep,
        v41_cos: Option<f32>,
        consecutive_bounces: u32,
    },
    /// `L23` (`v47`) post-sink goal-clause attention dropped (`prev - cur >= 0.15`, `cur <= 0.45 * prev`, or `cur < 0.05`).
    ClauseAttnDrop {
        global_step: GlobalStep,
        prev_min_clause: f32,
        cur_min_clause: f32,
    },
    /// Turn truncated or hit context-fold ceiling.
    Truncated { global_step: GlobalStep },
    /// Actor entered `WorktreePosture::VerifiedDiff` before terminal `Respond`.
    VerifiedDiffReady { global_step: GlobalStep },
    /// Periodic sanity checkpoint (`--pause-every N`).
    PeriodicCheckpoint {
        global_step: GlobalStep,
        every_turns: u32,
    },
    /// Operator-requested `--steps` slice completed.
    StepSliceCompleted { executed_steps: u32 },
    /// Root actor reached terminal `Responded` / `Escalated`.
    RootCompleted { global_step: GlobalStep },
    /// Reached `max_turns` or `catastrophe_max_turns` ceiling.
    TurnCeilingReached {
        global_step: GlobalStep,
        ceiling: u32,
    },
}

impl FlightPauseReason {
    #[must_use]
    pub fn short_label(&self) -> String {
        match self {
            Self::RutDetected {
                global_step,
                v41_cos,
                consecutive_bounces,
            } => format!(
                "rut@s{global_step}(cos={},bounces={consecutive_bounces})",
                v41_cos.map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"))
            ),
            Self::ClauseAttnDrop {
                global_step,
                prev_min_clause,
                cur_min_clause,
            } => format!("clause_drop@s{global_step}({prev_min_clause:.3}->{cur_min_clause:.3})"),
            Self::ThinkingBudgetAborted { global_step } => format!("thinking_budget_aborted@s{global_step}"),
            Self::Truncated { global_step } => format!("truncated@s{global_step}"),
            Self::VerifiedDiffReady { global_step } => format!("verified_diff@s{global_step}"),
            Self::PeriodicCheckpoint {
                global_step,
                every_turns,
            } => format!("checkpoint@s{global_step}(every={every_turns})"),
            Self::StepSliceCompleted { executed_steps } => {
                format!("step_slice(n={executed_steps})")
            }
            Self::RootCompleted { global_step } => format!("completed@s{global_step}"),
            Self::TurnCeilingReached {
                global_step,
                ceiling,
            } => format!("turn_ceiling@s{global_step}/{ceiling}"),
        }
    }
}

/// Parse comma/pipe-separated `--break-on` triggers (`rut`, `clause-drop`, `truncated`, `verified-diff`, `all`, `none`)
/// into a [`FlightBreakpointPolicy`].
pub fn apply_break_on_spec(
    policy: &mut FlightBreakpointPolicy,
    raw_spec: &str,
) -> Result<(), String> {
    for raw_tok in raw_spec.split([',', '|']) {
        let tok = raw_tok.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "none" => {
                policy.break_on_rut = false;
                policy.break_on_clause_drop = false;
                policy.break_on_truncated = false;
                policy.break_before_respond = false;
            }
            "all" => {
                policy.break_on_rut = true;
                policy.break_on_clause_drop = true;
                policy.break_on_truncated = true;
                policy.break_before_respond = true;
            }
            "rut" => policy.break_on_rut = true,
            "clause-drop" | "clause_drop" | "clausedrop" => policy.break_on_clause_drop = true,
            "truncated" | "trunc" => policy.break_on_truncated = true,
            "verified-diff" | "verified_diff" | "before-respond" => {
                policy.break_before_respond = true;
            }
            other => {
                return Err(format!(
                    "unsupported --break-on trigger {other:?}; expected rut|clause-drop|truncated|verified-diff|all|none"
                ));
            }
        }
    }
    Ok(())
}

#[must_use]
pub fn min_finite_clause_mass(masses: &[f32]) -> Option<f32> {
    masses
        .iter()
        .copied()
        .filter(|m| m.is_finite())
        .reduce(f32::min)
}

/// Evaluate whether `cur_turn` trips any armed breakpoint in `policy`.
#[must_use]
pub fn evaluate_turn_breakpoint(
    policy: &FlightBreakpointPolicy,
    history_before_cur: &[ActorTurnStreamRecord],
    cur_turn: &ActorTurnStreamRecord,
) -> Option<FlightPauseReason> {
    let step_no = GlobalStep::new(cur_turn.global_step);

    if policy.break_on_rut {
        let mut consecutive_bounces = u32::from(!cur_turn.outcome_ok);
        for prev in history_before_cur.iter().rev() {
            if prev.actor_id != cur_turn.actor_id {
                continue;
            }
            if !prev.outcome_ok {
                consecutive_bounces += 1;
            } else {
                break;
            }
        }
        let cos_hit = cur_turn
            .v41_whitened_max_lag4_cos
            .is_some_and(|c| c.is_finite() && c >= policy.rut_v41_cos_threshold);
        if cos_hit || consecutive_bounces >= 2 {
            return Some(FlightPauseReason::RutDetected {
                global_step: step_no,
                v41_cos: cur_turn.v41_whitened_max_lag4_cos,
                consecutive_bounces,
            });
        }
    }

    if policy.break_on_clause_drop {
        if let Some(cur_min) = min_finite_clause_mass(&cur_turn.l23_clause_attn_mass) {
            let prev_min_opt = history_before_cur
                .iter()
                .rev()
                .find(|r| r.actor_id == cur_turn.actor_id)
                .and_then(|r| min_finite_clause_mass(&r.l23_clause_attn_mass));
            let relative_drop = prev_min_opt.is_some_and(|prev_min| {
                prev_min > 0.05 && ((prev_min - cur_min) >= 0.15 || cur_min <= 0.45 * prev_min)
            });
            if cur_min < 0.05 || relative_drop {
                return Some(FlightPauseReason::ClauseAttnDrop {
                    global_step: step_no,
                    prev_min_clause: prev_min_opt.unwrap_or(cur_min),
                    cur_min_clause: cur_min,
                });
            }
        }
    }

    if policy.break_on_truncated {
        let total_turn_toks = cur_turn
            .bank_spans
            .last()
            .map_or(0usize, |s| s.token_hi.saturating_sub(cur_turn.bank_spans[0].token_lo));
        if total_turn_toks >= 16_384 {
            return Some(FlightPauseReason::Truncated {
                global_step: step_no,
            });
        }
    }

    if policy.break_before_respond && cur_turn.posture_after == WorktreePosture::VerifiedDiff {
        return Some(FlightPauseReason::VerifiedDiffReady {
            global_step: step_no,
        });
    }

    if policy.pause_every_turns > 0
        && step_no
            .get()
            .saturating_add(1)
            .is_multiple_of(policy.pause_every_turns)
    {
        return Some(FlightPauseReason::PeriodicCheckpoint {
            global_step: step_no,
            every_turns: policy.pause_every_turns,
        });
    }

    None
}
