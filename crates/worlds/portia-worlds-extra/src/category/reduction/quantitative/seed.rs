use super::{
    dag, render, ComputationDag, Domain, Framing, Language, NarrativeSkin, Operands, QuantitativeError,
    QuantitativeTwinFamily, QUANTITATIVE_RENDERER_ID,
};
use crate::category::{
    ByteSpan, CategoryDomainKind, CategoryWorldSpec, ChoiceTape, LatentRootId, RenderedPrompt,
    ShrinkStage,
};
use serde::{Deserialize, Serialize};

/// Complete replay address. A lower cover changes exactly one ordered diagnostic coordinate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct QuantitativeSeed {
    pub root: LatentRootId,
    pub domain: Domain,
    pub language: Language,
    pub framing: Framing,
    pub skin: NarrativeSkin,
    pub dag: ComputationDag,
    pub extreme: bool,
    pub debit_first: bool,
    pub scaled: bool,
    pub distractor: bool,
}

impl QuantitativeSeed {
    pub fn from_tape(tape: &ChoiceTape) -> Result<Self, QuantitativeError> {
        let mut decoded = tape.reset_for_replay();
        let selected = Self::draw(&mut decoded)?;
        if selected.to_tape()? != *tape {
            return Err(QuantitativeError::Invalid(
                "endpoint choices do not round-trip",
            ));
        }
        Ok(selected)
    }

    pub(super) fn draw(tape: &mut ChoiceTape) -> Result<Self, QuantitativeError> {
        let domains = Domain::inventory(tape.root_id.partition)?;
        if tape.root_id.domain != CategoryDomainKind::Reduction {
            return Err(QuantitativeError::Invalid("root must be a reduction"));
        }
        let fixed = ShrinkStage::FixedSemantic;
        let mut idx = |key, n| tape.choose_index(fixed, key, n);
        let domain = domains[idx("quant/domain", 4)];
        let language = Language::ALL[idx("quant/language", 6)];
        let framing = Framing::ALL[idx("quant/framing", 2)];
        let skin = NarrativeSkin::ALL[idx("quant/skin", NarrativeSkin::ALL.len() as u64)];
        let dag = ComputationDag::ALL[idx("quant/dag", 6)];
        let extreme = tape.choose_bool(ShrinkStage::Leaf, "quant/extreme");
        let debit_first = tape.choose_bool(ShrinkStage::Leaf, "quant/debit_first");
        let scaled = tape.choose_bool(ShrinkStage::Leaf, "quant/scaled");
        let distractor = tape.choose_bool(ShrinkStage::Container, "quant/distractor");
        Ok(Self {
            root: tape.root_id.clone(),
            domain,
            language,
            framing,
            skin,
            dag,
            extreme,
            debit_first,
            scaled,
            distractor,
        })
    }

    pub fn to_tape(&self) -> Result<ChoiceTape, QuantitativeError> {
        let domain = Domain::inventory(self.root.partition)?
            .iter()
            .position(|d| *d == self.domain)
            .ok_or_else(|| QuantitativeError::DomainMismatch(self.root.clone()))?;
        let fields = [
            ("quant/domain", domain as i64),
            ("quant/language", self.language as i64),
            ("quant/framing", self.framing as i64),
            ("quant/skin", self.skin as i64),
            ("quant/dag", self.dag as i64),
            ("quant/extreme", i64::from(self.extreme)),
            ("quant/debit_first", i64::from(self.debit_first)),
            ("quant/scaled", i64::from(self.scaled)),
            ("quant/distractor", i64::from(self.distractor)),
        ];
        let mut tape = ChoiceTape::with_overrides(
            self.root.clone(),
            fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        );
        Self::draw(&mut tape)?;
        // An endpoint is a finished recording. Transient draw cursors have no wire representation.
        tape.occurrence_counters.clear();
        Ok(tape)
    }

    pub(super) fn operands(&self) -> (Operands, Option<i64>) {
        // Keep the intervention role exogenous to all four challenge axes. The same
        // family recurs every four roots, so paired blocks exchange credit/debit roles.
        let mut cohort = self.root.clone();
        cohort.root_index &= !4;
        let cohort_credit = ChoiceTape::new(cohort)
            .choose_bool(ShrinkStage::FixedSemantic, "quantity/magnitude_is_credit");
        let scale_credit = cohort_credit ^ (self.root.root_index & 4 != 0);
        let mut tape = ChoiceTape::new(self.root.clone());
        let mut draw = |name, lo, hi| tape.choose_range(ShrinkStage::FixedSemantic, name, lo, hi);
        let divisor = draw("quantity/lot_count", 2, 5);
        let inbound_count = draw("quantity/in_groups", 3, 10);
        let mut credit = 4 * draw("quantity/credit", 13, 24);
        let mut debit = 4 * draw("quantity/debit", 5, 12);
        if self.dag == ComputationDag::EqualLot {
            credit = divisor * draw("quantity/lot_credit", 13, 24);
            debit = divisor * draw("quantity/lot_debit", 5, 12);
        }
        if self.extreme {
            let factor = draw("quantity/magnitude", 10_000, 95_000);
            if scale_credit {
                credit *= factor;
            } else {
                debit *= factor;
            }
        }
        let n = Operands {
            opening: if matches!(
                self.dag,
                ComputationDag::SignedLedger | ComputationDag::Accumulation
            ) {
                draw("quantity/opening", 6, 17)
            } else {
                0
            },
            credit,
            debit,
            extra: draw("quantity/adjustment", 8, 35),
            inbound_count: if self.dag == ComputationDag::RateScaling {
                25 * inbound_count
            } else {
                inbound_count
            },
            outbound_count: draw("quantity/out_groups", 2, 6),
            divisor,
            percent: 25 * draw("quantity/retention", 1, 3),
        };
        let identifier = self
            .distractor
            .then(|| draw("quantity/identifier", 901, 9899));
        (n, identifier)
    }

    pub fn instantiate(&self) -> Result<(CategoryWorldSpec, RenderedPrompt), QuantitativeError> {
        self.to_tape()?;
        let (n, identifier) = self.operands();
        let world = dag::build(self, &n, identifier);
        let user_prompt = render::render(
            self.domain,
            self.language,
            self.framing,
            self.skin,
            self.dag,
            &n,
            self.debit_first,
            self.scaled,
            identifier,
        );
        let prompt = RenderedPrompt {
            renderer_id: QUANTITATIVE_RENDERER_ID.to_owned(),
            spec_id: world.spec_id.clone(),
            root_id: self.root.clone(),
            focal_span: Some(ByteSpan {
                start: 0,
                end: user_prompt.len(),
            }),
            user_prompt,
            option_spans: Vec::new(),
        };
        Ok((CategoryWorldSpec::Reduction(Box::new(world)), prompt))
    }

    pub fn intervention(&self, family: QuantitativeTwinFamily) -> bool {
        match family {
            QuantitativeTwinFamily::MagnitudeFlinch => self.extreme,
            QuantitativeTwinFamily::ClauseOrderAndSign => self.debit_first,
            QuantitativeTwinFamily::RelevantDistractor => self.distractor,
            QuantitativeTwinFamily::UnitScale => self.scaled,
        }
    }

    pub(super) fn intervention_mut(&mut self, family: QuantitativeTwinFamily) -> &mut bool {
        match family {
            QuantitativeTwinFamily::MagnitudeFlinch => &mut self.extreme,
            QuantitativeTwinFamily::ClauseOrderAndSign => &mut self.debit_first,
            QuantitativeTwinFamily::RelevantDistractor => &mut self.distractor,
            QuantitativeTwinFamily::UnitScale => &mut self.scaled,
        }
    }

    pub fn lower_covers(&self) -> Vec<(QuantitativeTwinFamily, Self)> {
        let mut covers = Vec::new();
        for axis in [
            QuantitativeTwinFamily::RelevantDistractor,
            QuantitativeTwinFamily::MagnitudeFlinch,
            QuantitativeTwinFamily::ClauseOrderAndSign,
            QuantitativeTwinFamily::UnitScale,
        ] {
            let mut child = self.clone();
            let flag = child.intervention_mut(axis);
            if *flag {
                *flag = false;
                covers.push((axis, child));
            }
        }
        covers
    }
}

impl portia_core::domain::epistemic::BoundaryShrinkSource for QuantitativeSeed {
    type Axis = QuantitativeTwinFamily;
    type Seed = Self;
    fn lower_covers(&self, seed: &Self) -> Vec<(Self::Axis, Self)> {
        // Do not cross root, task, rendering, or the seed's initial challenge envelope.
        let same_task = self.root == seed.root
            && self.domain == seed.domain
            && self.language == seed.language
            && self.skin == seed.skin
            && self.framing == seed.framing
            && self.dag == seed.dag;
        let covered = (!seed.extreme || self.extreme)
            && (!seed.debit_first || self.debit_first)
            && (!seed.scaled || self.scaled)
            && (!seed.distractor || self.distractor);
        if same_task && covered {
            seed.lower_covers()
        } else {
            Vec::new()
        }
    }
}
