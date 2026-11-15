//! Bottom-up algebraic AST simplification (`RegimeExpr::simplify`) via `collapse_frames`.

use super::{RegimeExpr, RegimeExprFrame};
use crate::hylo::{Collapsible, CollapsibleExt, Expandable};

impl RegimeExpr {
    /// Algebraically simplify this [`RegimeExpr`] via a bottom-up
    /// [`recursion::CollapsibleExt::collapse_frames`] catamorphism while strictly preserving
    /// `(truth, selected_mode)` evaluation semantics across all [`super::PocketObsState`]s.
    pub fn simplify(&self) -> Self {
        struct SimplifiedNode {
            expr: RegimeExpr,
            can_emit: bool,
            not_child_can_emit: bool,
        }

        self.collapse_frames(|frame: RegimeExprFrame<SimplifiedNode>| match frame {
            RegimeExprFrame::ConstBool(b) => SimplifiedNode {
                expr: RegimeExpr::ConstBool(b),
                can_emit: false,
                not_child_can_emit: false,
            },
            RegimeExprFrame::Atom(a) => SimplifiedNode {
                expr: RegimeExpr::Atom(a),
                can_emit: false,
                not_child_can_emit: false,
            },
            RegimeExprFrame::Not(inner) => match inner.expr.into_frame() {
                RegimeExprFrame::ConstBool(b) => SimplifiedNode {
                    expr: RegimeExpr::ConstBool(!b),
                    can_emit: false,
                    not_child_can_emit: false,
                },
                RegimeExprFrame::EmitMode(_) => SimplifiedNode {
                    expr: RegimeExpr::ConstBool(false),
                    can_emit: false,
                    not_child_can_emit: false,
                },
                RegimeExprFrame::Not(double_neg) if !inner.not_child_can_emit => {
                    let not_child_can_emit = matches!(&double_neg, RegimeExpr::Not(_));
                    SimplifiedNode {
                        expr: double_neg,
                        can_emit: false,
                        not_child_can_emit,
                    }
                }
                other_frame => SimplifiedNode {
                    expr: !RegimeExpr::from_frame(other_frame),
                    can_emit: false,
                    not_child_can_emit: inner.can_emit,
                },
            },
            RegimeExprFrame::And(lhs, rhs) => {
                if matches!(lhs.expr, RegimeExpr::ConstBool(false))
                    || matches!(rhs.expr, RegimeExpr::ConstBool(false))
                {
                    SimplifiedNode {
                        expr: RegimeExpr::ConstBool(false),
                        can_emit: false,
                        not_child_can_emit: false,
                    }
                } else if matches!(lhs.expr, RegimeExpr::ConstBool(true)) {
                    rhs
                } else if matches!(rhs.expr, RegimeExpr::ConstBool(true)) {
                    lhs
                } else {
                    SimplifiedNode {
                        can_emit: lhs.can_emit || rhs.can_emit,
                        expr: lhs.expr & rhs.expr,
                        not_child_can_emit: false,
                    }
                }
            }
            RegimeExprFrame::Or(lhs, rhs) => {
                if let RegimeExpr::EmitMode(m) = lhs.expr {
                    SimplifiedNode {
                        expr: RegimeExpr::EmitMode(m),
                        can_emit: true,
                        not_child_can_emit: false,
                    }
                } else if matches!(
                    &lhs.expr,
                    RegimeExpr::Or(_, inner_r) if matches!(inner_r.as_ref(), RegimeExpr::EmitMode(_))
                ) {
                    lhs
                } else if matches!(lhs.expr, RegimeExpr::ConstBool(false)) {
                    rhs
                } else if matches!(rhs.expr, RegimeExpr::ConstBool(false)) {
                    lhs
                } else if let (RegimeExpr::ConstBool(true), RegimeExpr::EmitMode(m)) =
                    (&lhs.expr, &rhs.expr)
                {
                    SimplifiedNode {
                        expr: RegimeExpr::EmitMode(*m),
                        can_emit: true,
                        not_child_can_emit: false,
                    }
                } else if (matches!(lhs.expr, RegimeExpr::ConstBool(true)) && !rhs.can_emit)
                    || (matches!(rhs.expr, RegimeExpr::ConstBool(true)) && !lhs.can_emit)
                {
                    SimplifiedNode {
                        expr: RegimeExpr::ConstBool(true),
                        can_emit: false,
                        not_child_can_emit: false,
                    }
                } else {
                    SimplifiedNode {
                        can_emit: lhs.can_emit || rhs.can_emit,
                        expr: lhs.expr | rhs.expr,
                        not_child_can_emit: false,
                    }
                }
            }
            RegimeExprFrame::Stage(guard, consequent) => {
                if matches!(guard.expr, RegimeExpr::ConstBool(true)) {
                    consequent
                } else if matches!(guard.expr, RegimeExpr::ConstBool(false))
                    || matches!(consequent.expr, RegimeExpr::ConstBool(false))
                {
                    SimplifiedNode {
                        expr: RegimeExpr::ConstBool(false),
                        can_emit: false,
                        not_child_can_emit: false,
                    }
                } else {
                    SimplifiedNode {
                        can_emit: guard.can_emit || consequent.can_emit,
                        expr: guard.expr >> consequent.expr,
                        not_child_can_emit: false,
                    }
                }
            }
            RegimeExprFrame::EmitMode(m) => SimplifiedNode {
                expr: RegimeExpr::EmitMode(m),
                can_emit: true,
                not_child_can_emit: false,
            },
        })
        .expr
    }
}
