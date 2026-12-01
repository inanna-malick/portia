//! Lower amounts in a domain's native measurement and unitless group counts independently.
//! Normalize subdivided inputs before adding postings. A distractor never enters the target cone.
use super::{render, ComputationDag, Operands, QuantitativeSeed, UnitScale};
use crate::category::reduction::dag::materialize_edges_and_order;
use crate::category::{
    solve_reduction_certificate, ArithOp, AttributeTag, DagNodeId, EntityAtom, EntityId,
    EntityRole, ExpectedRoute, NumberNotation, PremiseDag, PremiseNode, PremiseRole, PremiseRule,
    QuantityUnit, RationalValue, ReductionAlgebra, ReductionQuery, ReductionWorldSpec,
    SemanticFact, SemanticValue, ShotRegime, SurfaceSkin,
};

#[derive(Default)]
struct Expression {
    nodes: Vec<PremiseNode>,
}
impl Expression {
    fn node(&mut self, rule: PremiseRule, depends_on: Vec<DagNodeId>) -> DagNodeId {
        let id = DagNodeId(self.nodes.len() as u16);
        let dimension_exp = match &rule {
            PremiseRule::RationalLeaf {
                unit: QuantityUnit::Dimensionless,
                ..
            } => 0,
            _ => 1,
        };
        self.nodes.push(PremiseNode {
            id,
            depends_on,
            logical_step: id.0,
            presentation_order_key: i32::from(id.0),
            role: PremiseRole::Essential,
            dimension_exp,
            rule,
        });
        id
    }
    fn leaf(&mut self, value: i64, unit: QuantityUnit) -> DagNodeId {
        let entity = if unit == QuantityUnit::Dimensionless {
            EntityId(1)
        } else {
            EntityId(0)
        };
        self.node(
            PremiseRule::RationalLeaf {
                entity,
                attribute: AttributeTag::Count,
                value: RationalValue::from_int(value),
                notation: NumberNotation::Integer,
                unit,
            },
            Vec::new(),
        )
    }
    fn op(
        &mut self,
        op: ArithOp,
        left: DagNodeId,
        right: DagNodeId,
        unit: QuantityUnit,
    ) -> DagNodeId {
        self.node(
            PremiseRule::RationalBinaryOp {
                op,
                left,
                right,
                owner: Some(EntityId(0)),
                attribute: AttributeTag::Count,
                notation: NumberNotation::Integer,
                unit,
            },
            vec![left, right],
        )
    }
}

pub(super) fn build(
    seed: &QuantitativeSeed,
    n: &Operands,
    distractor: Option<i64>,
) -> ReductionWorldSpec {
    let labels = render::labels(seed.domain, seed.language);
    let entities = labels
        .into_iter()
        .zip([
            EntityRole::MetricBearer,
            EntityRole::Artifact,
            EntityRole::Location,
        ])
        .enumerate()
        .map(|(i, (label, role))| EntityAtom {
            id: EntityId(i as u16),
            role,
            surface_ident: label.to_owned(),
        })
        .collect::<Vec<_>>();
    let native = QuantityUnit::Quantitative {
        domain: seed.domain,
        scale: UnitScale::Native,
    };
    let mut expr = Expression::default();
    let mut credit = expr.leaf(n.credit, native);
    let mut debit = if seed.scaled {
        let factor = render::conversion_factor(seed.domain);
        let sub = expr.leaf(
            n.debit * factor,
            QuantityUnit::Quantitative {
                domain: seed.domain,
                scale: UnitScale::Subdivision,
            },
        );
        let divisor = expr.leaf(factor, QuantityUnit::Dimensionless);
        expr.op(ArithOp::Div, sub, divisor, native)
    } else {
        expr.leaf(n.debit, native)
    };
    if matches!(
        seed.dag,
        ComputationDag::TwoBranchDifference
            | ComputationDag::RateScaling
            | ComputationDag::EqualLot
    ) {
        let count = expr.leaf(n.inbound_count, QuantityUnit::Dimensionless);
        credit = expr.op(ArithOp::Mul, credit, count, native);
    }
    if seed.dag == ComputationDag::RateScaling {
        let per_hundred = expr.leaf(100, QuantityUnit::Dimensionless);
        credit = expr.op(ArithOp::Div, credit, per_hundred, native);
    }
    if seed.dag == ComputationDag::TwoBranchDifference {
        let count = expr.leaf(n.outbound_count, QuantityUnit::Dimensionless);
        debit = expr.op(ArithOp::Mul, debit, count, native);
    }
    let balance = if seed.debit_first {
        let opening = expr.leaf(n.opening, native);
        let balance = expr.op(ArithOp::Sub, opening, debit, native);
        expr.op(ArithOp::Add, balance, credit, native)
    } else {
        let credited = if n.opening == 0 {
            credit
        } else {
            let opening = expr.leaf(n.opening, native);
            expr.op(ArithOp::Add, opening, credit, native)
        };
        expr.op(ArithOp::Sub, credited, debit, native)
    };
    let target = match seed.dag {
        ComputationDag::Accumulation => {
            let extra = expr.leaf(n.extra, native);
            expr.op(ArithOp::Add, balance, extra, native)
        }
        ComputationDag::EqualLot => {
            let divisor = expr.leaf(n.divisor, QuantityUnit::Dimensionless);
            expr.op(ArithOp::Div, balance, divisor, native)
        }
        ComputationDag::Retention => {
            let percent = expr.leaf(n.percent, QuantityUnit::Dimensionless);
            let retained = expr.op(ArithOp::Mul, balance, percent, native);
            let hundred = expr.leaf(100, QuantityUnit::Dimensionless);
            expr.op(ArithOp::Div, retained, hundred, native)
        }
        ComputationDag::SignedLedger
        | ComputationDag::TwoBranchDifference
        | ComputationDag::RateScaling => balance,
    };
    let (edges, presentation_order) = materialize_edges_and_order(&expr.nodes);
    let premise_dag = PremiseDag {
        nodes: expr.nodes,
        edges,
        presentation_order,
        distractors: distractor
            .into_iter()
            .map(|id| SemanticFact {
                entity: entities[2].clone(),
                attribute: AttributeTag::Count,
                value: SemanticValue::Integer(id),
            })
            .collect(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode { target },
    };
    let certificate = solve_reduction_certificate(
        ReductionAlgebra::ExactRational,
        &entities,
        &premise_dag,
        &[],
    );
    ReductionWorldSpec {
        spec_id: format!(
            "quant/{}/{}/{}/{:?}/{:?}/{:?}/{:?}/{}{}{}{}",
            seed.root.partition,
            seed.root.root_seed,
            seed.root.root_index,
            seed.domain,
            seed.language,
            seed.dag,
            seed.framing,
            u8::from(seed.extreme),
            u8::from(seed.debit_first),
            u8::from(seed.scaled),
            u8::from(seed.distractor)
        ),
        root_id: seed.root.clone(),
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate,
    }
}
