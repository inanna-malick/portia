//! Stack-safe catamorphic evaluation (`RegimeEvaluation`, `RegimeExpr::evaluate`, `can_emit_mode`).

use super::{EpistemicAtom, PocketObsState, RegimeExpr, RegimeExprFrame};
use crate::hylo::CollapsibleExt;
use crate::Mode;
use serde::{Deserialize, Serialize};

/// Result of evaluating a [`RegimeExpr`] against a [`PocketObsState`] via [`RegimeExpr::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegimeEvaluation {
    /// Boolean truth value when this sub-expression is interpreted as a guard predicate.
    pub truth: bool,
    /// Selected epistemic [`Mode`] if a guarded rule clause fired (`Some(mode)`).
    pub selected_mode: Option<Mode>,
    /// Minimal sequence of `(EpistemicAtom, observed_polarity)` pairs that witnessed the firing branch.
    pub active_implicants: Vec<(EpistemicAtom, bool)>,
}

impl RegimeEvaluation {
    /// Compare the operational decision semantics (`truth` and `selected_mode`) of two
    /// [`RegimeEvaluation`] results, independent of diagnostic [`Self::active_implicants`] traces.
    #[inline]
    pub fn decision_eq(&self, other: &Self) -> bool {
        self.truth == other.truth && self.selected_mode == other.selected_mode
    }
}

impl RegimeExpr {
    /// Return `true` if this expression subtree can emit a [`Mode`] (`selected_mode.is_some()`), or
    /// `false` if it is a pure Boolean guard predicate (`selected_mode` is guaranteed `None`),
    /// computed via [`recursion::CollapsibleExt::collapse_frames`].
    pub fn can_emit_mode(&self) -> bool {
        self.collapse_frames(|frame: RegimeExprFrame<bool>| match frame {
            RegimeExprFrame::ConstBool(_) | RegimeExprFrame::Atom(_) | RegimeExprFrame::Not(_) => {
                false
            }
            RegimeExprFrame::EmitMode(_) => true,
            RegimeExprFrame::And(l, r)
            | RegimeExprFrame::Or(l, r)
            | RegimeExprFrame::Stage(l, r) => l || r,
        })
    }

    /// Evaluate this compositional regime expression against `state` in a single stack-safe
    /// [`recursion::CollapsibleExt::collapse_frames`] catamorphism, returning the selected
    /// [`Mode`] and the exact prime-implicant witness trace `(EpistemicAtom, bool)`.
    pub fn evaluate(&self, state: &PocketObsState) -> RegimeEvaluation {
        self.collapse_frames(|frame: RegimeExprFrame<RegimeEvaluation>| match frame {
            RegimeExprFrame::ConstBool(b) => RegimeEvaluation {
                truth: b,
                selected_mode: None,
                active_implicants: Vec::new(),
            },
            RegimeExprFrame::Atom(atom) => {
                let val = atom.evaluate(state);
                RegimeEvaluation {
                    truth: val,
                    selected_mode: None,
                    active_implicants: vec![(atom, val)],
                }
            }
            RegimeExprFrame::Not(mut inner) => {
                inner.truth = !inner.truth;
                inner.selected_mode = None;
                inner
            }
            RegimeExprFrame::And(mut lhs, mut rhs) => {
                if !lhs.truth {
                    RegimeEvaluation {
                        truth: false,
                        selected_mode: None,
                        active_implicants: lhs.active_implicants,
                    }
                } else {
                    lhs.active_implicants.append(&mut rhs.active_implicants);
                    RegimeEvaluation {
                        truth: rhs.truth,
                        selected_mode: if rhs.truth {
                            lhs.selected_mode.or(rhs.selected_mode)
                        } else {
                            None
                        },
                        active_implicants: lhs.active_implicants,
                    }
                }
            }
            RegimeExprFrame::Or(mut lhs, mut rhs) => {
                if lhs.selected_mode.is_some() {
                    lhs
                } else if rhs.selected_mode.is_some() {
                    rhs
                } else if lhs.truth {
                    lhs
                } else {
                    lhs.active_implicants.append(&mut rhs.active_implicants);
                    RegimeEvaluation {
                        truth: rhs.truth,
                        selected_mode: None,
                        active_implicants: lhs.active_implicants,
                    }
                }
            }
            RegimeExprFrame::Stage(mut guard, mut consequent) => {
                if guard.truth {
                    guard
                        .active_implicants
                        .append(&mut consequent.active_implicants);
                    RegimeEvaluation {
                        truth: consequent.truth,
                        selected_mode: if consequent.truth {
                            consequent.selected_mode.or(guard.selected_mode)
                        } else {
                            None
                        },
                        active_implicants: guard.active_implicants,
                    }
                } else {
                    RegimeEvaluation {
                        truth: false,
                        selected_mode: None,
                        active_implicants: Vec::new(),
                    }
                }
            }
            RegimeExprFrame::EmitMode(mode) => RegimeEvaluation {
                truth: true,
                selected_mode: Some(mode),
                active_implicants: Vec::new(),
            },
        })
    }
}
