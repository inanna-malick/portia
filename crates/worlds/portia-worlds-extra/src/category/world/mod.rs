//! Shared pure semantic AST atoms (`EntityAtom`, `RationalValue`, `SemanticValue`, `OptionLabel`,
//! `CategoryWorldSpec`), renderer output descriptors, `WorldRenderer` trait, and bank manifest.


pub mod bank;
pub mod values;

use std::fmt;

use serde::{Deserialize, Serialize};

use super::discourse::DiscourseWorldSpec;
use super::morphism::TwinPair;
use super::reduction::ReductionWorldSpec;
use super::tape::{CategoryPartition, ChoiceTape, LatentRootId};

pub use bank::{CategoryScenarioBankJson, CategoryWorldSpec, TwinArmRole, TwinTargetSide};
pub use values::{RationalValue, SemanticValue};

pub const CATEGORY_BANK_SCHEMA_VERSION: &str = "portia-category-bank-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EntityId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PropAtomId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DagNodeId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityRole {
    Agent,
    Artifact,
    Location,
    IntervalEvent,
    MetricBearer,
    CategorySpecimen,
}

impl EntityRole {
    pub const ALL: [Self; 6] = [
        Self::Agent,
        Self::Artifact,
        Self::Location,
        Self::IntervalEvent,
        Self::MetricBearer,
        Self::CategorySpecimen,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Artifact => "artifact",
            Self::Location => "location",
            Self::IntervalEvent => "event",
            Self::MetricBearer => "metric",
            Self::CategorySpecimen => "specimen",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EntityAtom {
    pub id: EntityId,
    pub role: EntityRole,
    pub surface_ident: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributeTag {
    Count,
    Duration,
    Mass,
    Distance,
    Cost,
    Rate,
    Capacity,
    Rank,
    CodeTag,
    RegionCode,
    StatusTier,
    SlotNumber,
}

impl AttributeTag {
    pub const ALL: [Self; 12] = [
        Self::Count,
        Self::Duration,
        Self::Mass,
        Self::Distance,
        Self::Cost,
        Self::Rate,
        Self::Capacity,
        Self::Rank,
        Self::CodeTag,
        Self::RegionCode,
        Self::StatusTier,
        Self::SlotNumber,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Duration => "duration",
            Self::Mass => "mass",
            Self::Distance => "distance",
            Self::Cost => "cost",
            Self::Rate => "rate",
            Self::Capacity => "capacity",
            Self::Rank => "rank",
            Self::CodeTag => "code_tag",
            Self::RegionCode => "region_code",
            Self::StatusTier => "status_tier",
            Self::SlotNumber => "slot_number",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantityUnit {
    Quantitative {
        domain: crate::category::reduction::quantitative::Domain,
        scale: crate::category::reduction::quantitative::UnitScale,
    },
    Dimensionless,
    Items,
    Minutes,
    Hours,
    Days,
    Meters,
    Kilograms,
    Credits,
    PercentPoints,
}

impl QuantityUnit {
    pub const ALL: [Self; 33] = {
        use crate::category::reduction::quantitative::{Domain, UnitScale};
        let general = [
            Self::Dimensionless, Self::Items, Self::Minutes, Self::Hours, Self::Days,
            Self::Meters, Self::Kilograms, Self::Credits, Self::PercentPoints,
        ];
        let mut all = [Self::Dimensionless; 33];
        let mut index = 0;
        while index < general.len() {
            all[index] = general[index];
            index += 1;
        }
        let mut partition_index = 0;
        while partition_index < CategoryPartition::ALL.len() {
            let domains = Domain::inventory(CategoryPartition::ALL[partition_index]);
            let mut domain_index = 0;
            while domain_index < domains.len() {
                let domain = domains[domain_index];
                all[index] = Self::Quantitative { domain, scale: UnitScale::Native };
                all[index + 1] = Self::Quantitative { domain, scale: UnitScale::Subdivision };
                index += 2;
                domain_index += 1;
            }
            partition_index += 1;
        }
        all
    };

    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Quantitative { domain, scale } => domain.symbol(scale),
            Self::Dimensionless => "",
            Self::Items => "items",
            Self::Minutes => "min",
            Self::Hours => "hr",
            Self::Days => "days",
            Self::Meters => "m",
            Self::Kilograms => "kg",
            Self::Credits => "cr",
            Self::PercentPoints => "pp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NumberNotation {
    Integer,
    ExactDecimal { fractional_places: u8 },
    ReducedFraction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CardinalDir {
    North,
    East,
    South,
    West,
}

impl CardinalDir {
    pub const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];

    #[must_use]
    pub const fn apply_turn(self, step: TurnStep) -> Self {
        match (self, step) {
            (d, TurnStep::KeepHeading) => d,
            (Self::North, TurnStep::TurnRight90) => Self::East,
            (Self::East, TurnStep::TurnRight90) => Self::South,
            (Self::South, TurnStep::TurnRight90) => Self::West,
            (Self::West, TurnStep::TurnRight90) => Self::North,
            (Self::North, TurnStep::TurnLeft90) => Self::West,
            (Self::East, TurnStep::TurnLeft90) => Self::North,
            (Self::South, TurnStep::TurnLeft90) => Self::East,
            (Self::West, TurnStep::TurnLeft90) => Self::South,
            (Self::North, TurnStep::TurnAround180) => Self::South,
            (Self::East, TurnStep::TurnAround180) => Self::West,
            (Self::South, TurnStep::TurnAround180) => Self::North,
            (Self::West, TurnStep::TurnAround180) => Self::East,
        }
    }

    #[must_use]
    pub const fn unit_delta(self) -> (i64, i64) {
        match self {
            Self::North => (0, 1),
            Self::East => (1, 0),
            Self::South => (0, -1),
            Self::West => (-1, 0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStep {
    KeepHeading,
    TurnLeft90,
    TurnRight90,
    TurnAround180,
}

impl TurnStep {
    pub const ALL: [Self; 4] = [
        Self::KeepHeading,
        Self::TurnLeft90,
        Self::TurnRight90,
        Self::TurnAround180,
    ];
}


#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SemanticFact {
    pub entity: EntityAtom,
    pub attribute: AttributeTag,
    pub value: SemanticValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OptionLabel {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
}

impl OptionLabel {
    pub const ALL: [Self; 18] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
    ];

    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < Self::ALL.len() {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::A => 'A',
            Self::B => 'B',
            Self::C => 'C',
            Self::D => 'D',
            Self::E => 'E',
            Self::F => 'F',
            Self::G => 'G',
            Self::H => 'H',
            Self::I => 'I',
            Self::J => 'J',
            Self::K => 'K',
            Self::L => 'L',
            Self::M => 'M',
            Self::N => 'N',
            Self::O => 'O',
            Self::P => 'P',
            Self::Q => 'Q',
            Self::R => 'R',
        }
    }
}

impl fmt::Display for OptionLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_char())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChoiceOption {
    pub label: OptionLabel,
    pub value: SemanticValue,
    pub display_token: Option<String>,
}


#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ByteSpan {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedOptionSpan {
    pub label: OptionLabel,
    pub span: ByteSpan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedPrompt {
    pub renderer_id: String,
    pub spec_id: String,
    pub root_id: LatentRootId,
    pub user_prompt: String,
    pub focal_span: Option<ByteSpan>,
    pub option_spans: Vec<RenderedOptionSpan>,
}

impl RenderedPrompt {
    #[must_use]
    pub fn focal_substring(&self) -> Option<&str> {
        let span = self.focal_span?;
        self.user_prompt.get(span.start..span.end)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedTwinPrompts {
    pub pair_id: String,
    pub renderer_id: String,
    pub left: RenderedPrompt,
    pub right: RenderedPrompt,
}

/// Author-agnostic surface rendering trait implemented independently by `W4A` (`PrimaryCategoryRenderer`,
/// `CalibrationFit` + `InternalDev`) and `W4B` (blinded fresh renderer, `InternalFresh`).
pub trait WorldRenderer: Send + Sync {
    fn renderer_id(&self) -> &'static str;

    fn render_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt;

    fn render_reduction(
        &self,
        spec: &ReductionWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt;

    fn render_world(&self, world: &CategoryWorldSpec, tape: &mut ChoiceTape) -> RenderedPrompt {
        match world {
            CategoryWorldSpec::Discourse(spec) => self.render_discourse(spec, tape),
            CategoryWorldSpec::Reduction(spec) => self.render_reduction(spec, tape),
        }
    }

    fn render_twin(
        &self,
        pair: &TwinPair,
        left_tape: &mut ChoiceTape,
        right_tape: &mut ChoiceTape,
    ) -> RenderedTwinPrompts {
        RenderedTwinPrompts {
            pair_id: pair.pair_id.clone(),
            renderer_id: self.renderer_id().to_owned(),
            left: self.render_world(&pair.left, left_tape),
            right: self.render_world(&pair.right, right_tape),
        }
    }
}
