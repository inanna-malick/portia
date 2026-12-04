//! Drive the nursery's retained ValueTree and remember each measured world once.
use anyhow::{Context, Result};
use portia_nursery::procedural_sql::{
    CausalWorldState, RowShrinkPolicy, ScenarioBranchTree, ScenarioTreeValueTree, ShrinkCoordinate,
};
use proptest::strategy::ValueTree;
use serde::Serialize;
use std::borrow::Cow;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateGrade {
    Pass,
    Fail,
    Inapplicable,
}

#[derive(Debug, Serialize)]
pub struct CandidateEvaluation {
    pub state: CausalWorldState,
    pub grade: CandidateGrade,
    pub modes: Vec<portia_core::Mode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invalid_reason: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "search_stop", rename_all = "snake_case")]
pub enum ShrinkSearchStop {
    ValueTreeExhausted {
        minimal_fail_state: CausalWorldState,
    },
    EvaluationBudget {
        observed_fail_state: CausalWorldState,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ShrinkTargetOutcome {
    SkippedPinnedTransfer,
    NonReproducibleAtRoot,
    FloorStillFails {
        minimal_fail_state: CausalWorldState,
    },
    BudgetExhausted {
        observed_fail_state: CausalWorldState,
    },
    InapplicableNeighbors {
        minimal_fail_state: CausalWorldState,
    },
    NoPassingNeighbor {
        minimal_fail_state: CausalWorldState,
    },
    IsolatedTwin {
        flipped_coordinate: ShrinkCoordinate,
        #[serde(flatten)]
        search: ShrinkSearchStop,
        pass_episode_index: usize,
        fail_episode_index: usize,
    },
}

#[derive(Debug, Serialize)]
pub struct ShrinkTargetReport {
    pub episode_index: usize,
    pub node_id: usize,
    pub effective_max_turns: usize,
    pub eval_count: usize,
    pub trace: Vec<CandidateEvaluation>,
    #[serde(flatten)]
    pub outcome: ShrinkTargetOutcome,
}

pub(super) struct EvaluationLimits {
    pub candidates: usize,
    pub turns_per_room: usize,
}

pub(super) fn shrink_target(
    source: &ScenarioBranchTree,
    node_id: usize,
    policy: RowShrinkPolicy,
    limits: EvaluationLimits,
    arms: &mut Vec<(usize, ScenarioBranchTree)>,
    validate: impl Fn(&ScenarioBranchTree) -> Result<()>,
    mut measure: impl FnMut(&ScenarioBranchTree) -> Result<CandidateEvaluation>,
) -> Result<ShrinkTargetReport> {
    let mut target = ShrinkTargetReport {
        episode_index: source.episode_index,
        node_id,
        effective_max_turns: limits.turns_per_room,
        eval_count: 0,
        trace: Vec::new(),
        outcome: ShrinkTargetOutcome::SkippedPinnedTransfer,
    };
    if source.world.operational().transfer_dataset().is_some() {
        return Ok(target);
    }
    let mut vt = ScenarioTreeValueTree::from_tree(source, Some(node_id), policy)?;
    let mut memo = BTreeMap::new();
    // Callers consult the memo and budget before materializing a new candidate.
    let mut evaluate = |state,
                        tree: Option<&ScenarioBranchTree>,
                        target: &mut ShrinkTargetReport,
                        memo: &mut BTreeMap<_, _>|
     -> Result<CandidateGrade> {
        let entry = match tree {
            Some(tree) => {
                if let Err(error) = validate(tree) {
                    CandidateEvaluation {
                        state,
                        grade: CandidateGrade::Inapplicable,
                        modes: Vec::new(),
                        invalid_reason: Some(format!("{error:#}")),
                    }
                } else {
                    target.eval_count += 1;
                    measure(tree)?
                }
            }
            None => CandidateEvaluation {
                state,
                grade: CandidateGrade::Inapplicable,
                modes: Vec::new(),
                invalid_reason: Some("candidate could not preserve source materialization".into()),
            },
        };
        let grade = entry.grade;
        memo.insert(state, grade);
        target.trace.push(entry);
        Ok(grade)
    };
    let mut failed = Cow::Borrowed(source);
    let root = *source.world.causal_state();
    if evaluate(root, Some(source), &mut target, &mut memo)? != CandidateGrade::Fail {
        target.outcome = ShrinkTargetOutcome::NonReproducibleAtRoot;
        return Ok(target);
    }
    let mut pending = vt.simplify();
    while pending {
        let state = vt.current_causal_state();
        let mut candidate = None;
        let grade = if let Some(&grade) = memo.get(&state) {
            grade
        } else {
            if target.eval_count == limits.candidates {
                break;
            }
            candidate = Some(vt.current());
            evaluate(state, candidate.as_ref(), &mut target, &mut memo)?
        };
        match grade {
            CandidateGrade::Fail => {
                if state != *failed.world.causal_state() {
                    failed = Cow::Owned(candidate.unwrap_or_else(|| vt.current()));
                }
                pending = vt.simplify();
            }
            CandidateGrade::Pass | CandidateGrade::Inapplicable => pending = vt.complicate(),
        }
    }
    let minimal_fail_state = *failed.world.causal_state();
    let neighbors = vt.one_step_simplifications(minimal_fail_state);
    let cached = neighbors
        .iter()
        .copied()
        .find(|(_, state)| memo.get(state) == Some(&CandidateGrade::Pass));
    let mut passing = None;
    if let Some((coordinate, state)) = cached {
        let passed = vt
            .try_materialize_state(state)
            .context("previously measured passing world could not be reconstructed")?;
        passing = Some((coordinate, passed));
    } else if !pending {
        for &(coordinate, state) in &neighbors {
            if memo.contains_key(&state) {
                continue;
            }
            if target.eval_count == limits.candidates {
                pending = true;
                break;
            }
            let candidate = vt.try_materialize_state(state);
            match evaluate(state, candidate.as_ref(), &mut target, &mut memo)? {
                CandidateGrade::Pass => {
                    passing = Some((coordinate, candidate.context("passing world missing")?));
                    break;
                }
                CandidateGrade::Fail | CandidateGrade::Inapplicable => {}
            }
        }
    }
    target.outcome = if let Some((flipped_coordinate, passed)) = passing {
        let pass_episode_index = arms.len();
        for (mut tree, role) in [(passed, "pass"), (failed.into_owned(), "fail")] {
            tree.source_episode_index = Some(source.source_episode_index());
            tree.episode_index = arms.len();
            tree.tree_id = format!("{}__n{node_id}__{role}", source.tree_id);
            arms.push((source.episode_index, tree));
        }
        ShrinkTargetOutcome::IsolatedTwin {
            flipped_coordinate,
            search: if pending {
                ShrinkSearchStop::EvaluationBudget {
                    observed_fail_state: minimal_fail_state,
                }
            } else {
                ShrinkSearchStop::ValueTreeExhausted { minimal_fail_state }
            },
            pass_episode_index,
            fail_episode_index: pass_episode_index + 1,
        }
    } else if neighbors.is_empty() {
        ShrinkTargetOutcome::FloorStillFails { minimal_fail_state }
    } else if pending {
        ShrinkTargetOutcome::BudgetExhausted {
            observed_fail_state: minimal_fail_state,
        }
    } else if neighbors
        .iter()
        .all(|(_, state)| memo.get(state) == Some(&CandidateGrade::Inapplicable))
    {
        ShrinkTargetOutcome::InapplicableNeighbors { minimal_fail_state }
    } else {
        ShrinkTargetOutcome::NoPassingNeighbor { minimal_fail_state }
    };
    Ok(target)
}
