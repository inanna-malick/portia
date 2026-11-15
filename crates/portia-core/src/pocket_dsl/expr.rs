//! Compositional Epistemic Regime AST (`RegimeExprFrame`, `RegimeExpr`) and stack-safe
//! `Collapsible` / `Expandable` / `Drop` / operator instances.

use super::EpistemicAtom;
use crate::hylo::{Collapsible, Expandable, MappableFrame, PartiallyApplied};
use crate::Mode;
use serde::{Deserialize, Serialize};
use std::ops::{BitAnd, BitOr, Not, Shr};
use std::sync::{Arc, OnceLock};

/// Base functor frame `RegimeExprFrame<Child>` for the compositional Epistemic Regime &
/// Trailhead Combinator eDSL, implementing [`recursion::MappableFrame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegimeExprFrame<Child> {
    /// Constant boolean literal (`true` / `false`) or no-op rule fallback.
    ConstBool(bool),
    /// Atomic observable predicate on [`super::PocketObsState`].
    Atom(EpistemicAtom),
    /// Logical negation (`!child`).
    Not(Child),
    /// Logical conjunction (`lhs & rhs`).
    And(Child, Child),
    /// Logical disjunction on predicates or priority-inhibition fallback (`lhs | rhs`)
    /// on guarded mode rules.
    Or(Child, Child),
    /// Guarded transition / sequential staging (`guard >> consequent`, via [`std::ops::Shr`]).
    Stage(Child, Child),
    /// Terminal mode emitter (`emit_mode(Mode::...)`).
    EmitMode(Mode),
}

impl MappableFrame for RegimeExprFrame<PartiallyApplied> {
    type Frame<X> = RegimeExprFrame<X>;

    fn map_frame<A, B>(input: Self::Frame<A>, mut f: impl FnMut(A) -> B) -> Self::Frame<B> {
        match input {
            RegimeExprFrame::ConstBool(b) => RegimeExprFrame::ConstBool(b),
            RegimeExprFrame::Atom(a) => RegimeExprFrame::Atom(a),
            RegimeExprFrame::Not(c) => RegimeExprFrame::Not(f(c)),
            RegimeExprFrame::And(l, r) => RegimeExprFrame::And(f(l), f(r)),
            RegimeExprFrame::Or(l, r) => RegimeExprFrame::Or(f(l), f(r)),
            RegimeExprFrame::Stage(l, r) => RegimeExprFrame::Stage(f(l), f(r)),
            RegimeExprFrame::EmitMode(m) => RegimeExprFrame::EmitMode(m),
        }
    }
}

mod arc_regime_expr_serde {
    use super::RegimeExpr;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;

    pub fn serialize<S: Serializer>(
        val: &Arc<RegimeExpr>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        val.as_ref().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<RegimeExpr>, D::Error> {
        RegimeExpr::deserialize(deserializer).map(Arc::new)
    }
}

fn dummy_regime_leaf_arc() -> &'static Arc<RegimeExpr> {
    static LEAF: OnceLock<Arc<RegimeExpr>> = OnceLock::new();
    LEAF.get_or_init(|| Arc::new(RegimeExpr::ConstBool(false)))
}

/// Compositional Epistemic Regime & Trailhead Combinator AST (`RegimeExpr`), supporting native
/// Rust operators (`!`, `&`, `|`, `>>`), `O(1)` `Arc`-shared cloning, and stack-safe evaluation /
/// simplification / dropping via [`recursion::CollapsibleExt::collapse_frames`] catamorphisms.
#[derive(Debug, Clone, Eq, Serialize, Deserialize)]
pub enum RegimeExpr {
    ConstBool(bool),
    Atom(EpistemicAtom),
    Not(#[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>),
    And(
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
    ),
    Or(
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
    ),
    Stage(
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
        #[serde(with = "arc_regime_expr_serde")] Arc<RegimeExpr>,
    ),
    EmitMode(Mode),
}

impl RegimeExpr {
    #[inline]
    const fn variant_tag(&self) -> u8 {
        match self {
            Self::ConstBool(_) => 0,
            Self::Atom(_) => 1,
            Self::Not(_) => 2,
            Self::And(_, _) => 3,
            Self::Or(_, _) => 4,
            Self::Stage(_, _) => 5,
            Self::EmitMode(_) => 6,
        }
    }
}

impl PartialEq for RegimeExpr {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some((lhs, rhs)) = stack.pop() {
            if lhs.variant_tag() != rhs.variant_tag() {
                return false;
            }
            match (lhs, rhs) {
                (Self::ConstBool(a), Self::ConstBool(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (Self::Atom(a), Self::Atom(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (Self::EmitMode(a), Self::EmitMode(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (Self::Not(a), Self::Not(b)) => {
                    if !Arc::ptr_eq(a, b) {
                        stack.push((a.as_ref(), b.as_ref()));
                    }
                }
                (Self::And(al, ar), Self::And(bl, br))
                | (Self::Or(al, ar), Self::Or(bl, br))
                | (Self::Stage(al, ar), Self::Stage(bl, br)) => {
                    if !Arc::ptr_eq(al, bl) {
                        stack.push((al.as_ref(), bl.as_ref()));
                    }
                    if !Arc::ptr_eq(ar, br) {
                        stack.push((ar.as_ref(), br.as_ref()));
                    }
                }
                (Self::ConstBool(_), _)
                | (Self::Atom(_), _)
                | (Self::Not(_), _)
                | (Self::And(_, _), _)
                | (Self::Or(_, _), _)
                | (Self::Stage(_, _), _)
                | (Self::EmitMode(_), _) => return false,
            }
        }
        true
    }
}

impl Expandable for RegimeExpr {
    type FrameToken = RegimeExprFrame<PartiallyApplied>;

    fn from_frame(val: RegimeExprFrame<Self>) -> Self {
        match val {
            RegimeExprFrame::ConstBool(b) => RegimeExpr::ConstBool(b),
            RegimeExprFrame::Atom(a) => RegimeExpr::Atom(a),
            RegimeExprFrame::Not(c) => RegimeExpr::Not(Arc::new(c)),
            RegimeExprFrame::And(l, r) => RegimeExpr::And(Arc::new(l), Arc::new(r)),
            RegimeExprFrame::Or(l, r) => RegimeExpr::Or(Arc::new(l), Arc::new(r)),
            RegimeExprFrame::Stage(l, r) => RegimeExpr::Stage(Arc::new(l), Arc::new(r)),
            RegimeExprFrame::EmitMode(m) => RegimeExpr::EmitMode(m),
        }
    }
}

impl Collapsible for RegimeExpr {
    type FrameToken = RegimeExprFrame<PartiallyApplied>;

    fn into_frame(mut self) -> RegimeExprFrame<Self> {
        let dummy = dummy_regime_leaf_arc();
        match &mut self {
            RegimeExpr::ConstBool(b) => RegimeExprFrame::ConstBool(*b),
            RegimeExpr::Atom(a) => RegimeExprFrame::Atom(a.clone()),
            RegimeExpr::EmitMode(m) => RegimeExprFrame::EmitMode(*m),
            RegimeExpr::Not(c) => {
                let arc_c = std::mem::replace(c, Arc::clone(dummy));
                RegimeExprFrame::Not(Arc::unwrap_or_clone(arc_c))
            }
            RegimeExpr::And(l, r) => {
                let arc_l = std::mem::replace(l, Arc::clone(dummy));
                let arc_r = std::mem::replace(r, Arc::clone(dummy));
                RegimeExprFrame::And(Arc::unwrap_or_clone(arc_l), Arc::unwrap_or_clone(arc_r))
            }
            RegimeExpr::Or(l, r) => {
                let arc_l = std::mem::replace(l, Arc::clone(dummy));
                let arc_r = std::mem::replace(r, Arc::clone(dummy));
                RegimeExprFrame::Or(Arc::unwrap_or_clone(arc_l), Arc::unwrap_or_clone(arc_r))
            }
            RegimeExpr::Stage(l, r) => {
                let arc_l = std::mem::replace(l, Arc::clone(dummy));
                let arc_r = std::mem::replace(r, Arc::clone(dummy));
                RegimeExprFrame::Stage(Arc::unwrap_or_clone(arc_l), Arc::unwrap_or_clone(arc_r))
            }
        }
    }
}

impl Drop for RegimeExpr {
    fn drop(&mut self) {
        if matches!(
            self,
            RegimeExpr::ConstBool(_) | RegimeExpr::Atom(_) | RegimeExpr::EmitMode(_)
        ) {
            return;
        }
        let dummy = dummy_regime_leaf_arc();
        let mut stack = Vec::new();
        let push_if_unique = |stack: &mut Vec<RegimeExpr>, arc_child: Arc<RegimeExpr>| {
            if let Ok(unique_child) = Arc::try_unwrap(arc_child) {
                if !matches!(
                    unique_child,
                    RegimeExpr::ConstBool(_) | RegimeExpr::Atom(_) | RegimeExpr::EmitMode(_)
                ) {
                    stack.push(unique_child);
                }
            }
        };

        match self {
            RegimeExpr::ConstBool(_) | RegimeExpr::Atom(_) | RegimeExpr::EmitMode(_) => return,
            RegimeExpr::Not(c) => {
                let arc_c = std::mem::replace(c, Arc::clone(dummy));
                push_if_unique(&mut stack, arc_c);
            }
            RegimeExpr::And(l, r) | RegimeExpr::Or(l, r) | RegimeExpr::Stage(l, r) => {
                let arc_l = std::mem::replace(l, Arc::clone(dummy));
                let arc_r = std::mem::replace(r, Arc::clone(dummy));
                push_if_unique(&mut stack, arc_l);
                push_if_unique(&mut stack, arc_r);
            }
        }

        while let Some(mut node) = stack.pop() {
            match &mut node {
                RegimeExpr::ConstBool(_) | RegimeExpr::Atom(_) | RegimeExpr::EmitMode(_) => {}
                RegimeExpr::Not(c) => {
                    let arc_c = std::mem::replace(c, Arc::clone(dummy));
                    push_if_unique(&mut stack, arc_c);
                }
                RegimeExpr::And(l, r) | RegimeExpr::Or(l, r) | RegimeExpr::Stage(l, r) => {
                    let arc_l = std::mem::replace(l, Arc::clone(dummy));
                    let arc_r = std::mem::replace(r, Arc::clone(dummy));
                    push_if_unique(&mut stack, arc_l);
                    push_if_unique(&mut stack, arc_r);
                }
            }
        }
    }
}

impl Collapsible for &RegimeExpr {
    type FrameToken = RegimeExprFrame<PartiallyApplied>;

    fn into_frame(self) -> RegimeExprFrame<Self> {
        match self {
            RegimeExpr::ConstBool(b) => RegimeExprFrame::ConstBool(*b),
            RegimeExpr::Atom(a) => RegimeExprFrame::Atom(a.clone()),
            RegimeExpr::Not(c) => RegimeExprFrame::Not(c.as_ref()),
            RegimeExpr::And(l, r) => RegimeExprFrame::And(l.as_ref(), r.as_ref()),
            RegimeExpr::Or(l, r) => RegimeExprFrame::Or(l.as_ref(), r.as_ref()),
            RegimeExpr::Stage(l, r) => RegimeExprFrame::Stage(l.as_ref(), r.as_ref()),
            RegimeExpr::EmitMode(m) => RegimeExprFrame::EmitMode(*m),
        }
    }
}

impl Not for RegimeExpr {
    type Output = Self;
    #[inline]
    fn not(self) -> Self::Output {
        RegimeExpr::Not(Arc::new(self))
    }
}

impl BitAnd for RegimeExpr {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        RegimeExpr::And(Arc::new(self), Arc::new(rhs))
    }
}

impl BitOr for RegimeExpr {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        RegimeExpr::Or(Arc::new(self), Arc::new(rhs))
    }
}

impl Shr for RegimeExpr {
    type Output = Self;
    #[inline]
    fn shr(self, rhs: Self) -> Self::Output {
        RegimeExpr::Stage(Arc::new(self), Arc::new(rhs))
    }
}

impl Shr<Mode> for RegimeExpr {
    type Output = Self;
    #[inline]
    fn shr(self, rhs: Mode) -> Self::Output {
        RegimeExpr::Stage(Arc::new(self), Arc::new(RegimeExpr::EmitMode(rhs)))
    }
}
