//! Shared pure semantic AST atoms (`EntityAtom`, `RationalValue`, `SemanticValue`, `OptionLabel`,
//! `CategoryWorldSpec`), renderer output descriptors, `WorldRenderer` trait, and bank manifest.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::discourse::DiscourseWorldSpec;
use super::morphism::TwinPair;
use super::reduction::ReductionWorldSpec;
use super::tape::{CategoryPartition, ChoiceTape, LatentRootId};
use super:: CategoryError;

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
    pub const ALL: [Self; 9] = [
        Self::Dimensionless,
        Self::Items,
        Self::Minutes,
        Self::Hours,
        Self::Days,
        Self::Meters,
        Self::Kilograms,
        Self::Credits,
        Self::PercentPoints,
    ];

    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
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

/// Reduced exact rational (`den > 0`, `gcd(|num|, den) == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RationalValue {
    pub num: i128,
    pub den: i128,
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl RationalValue {
    #[must_use]
    pub fn reduced(num: i128, den: i128) -> Self {
        assert!(den != 0, "RationalValue denominator must be non-zero");
        if num == 0 {
            return Self { num: 0, den: 1 };
        }
        let sign = if den < 0 { -1i128 } else { 1i128 };
        let n = num.checked_mul(sign).expect("RationalValue sign overflow");
        let d = den.unsigned_abs();
        let g = gcd_u128(n.unsigned_abs(), d) as i128;
        Self {
            num: n / g,
            den: (d as i128) / g,
        }
    }

    #[must_use]
    pub const fn from_int(val: i64) -> Self {
        Self {
            num: val as i128,
            den: 1,
        }
    }

    #[must_use]
    pub const fn is_integer(&self) -> bool {
        self.den == 1
    }

    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.num == 0
    }

    #[must_use]
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        let lhs_n = self.num.checked_mul(rhs.den)?;
        let rhs_n = rhs.num.checked_mul(self.den)?;
        let num = lhs_n.checked_add(rhs_n)?;
        let den = self.den.checked_mul(rhs.den)?;
        Some(Self::reduced(num, den))
    }

    #[must_use]
    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        let lhs_n = self.num.checked_mul(rhs.den)?;
        let rhs_n = rhs.num.checked_mul(self.den)?;
        let num = lhs_n.checked_sub(rhs_n)?;
        let den = self.den.checked_mul(rhs.den)?;
        Some(Self::reduced(num, den))
    }

    #[must_use]
    pub fn checked_mul(self, rhs: Self) -> Option<Self> {
        let num = self.num.checked_mul(rhs.num)?;
        let den = self.den.checked_mul(rhs.den)?;
        Some(Self::reduced(num, den))
    }

    #[must_use]
    pub fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        let num = self.num.checked_mul(rhs.den)?;
        let den = self.den.checked_mul(rhs.num)?;
        Some(Self::reduced(num, den))
    }

    #[must_use]
    pub fn checked_pow_i8(self, exp: i8) -> Option<Self> {
        if exp == 0 {
            return Some(Self::from_int(1));
        }
        let abs_e = exp.unsigned_abs() as u32;
        let mut acc = Self::from_int(1);
        for _ in 0..abs_e {
            acc = acc.checked_mul(self)?;
        }
        if exp > 0 {
            Some(acc)
        } else {
            Self::from_int(1).checked_div(acc)
        }
    }

    #[must_use]
    pub fn format_with_notation(self, notation: NumberNotation) -> String {
        match notation {
            NumberNotation::Integer => {
                if self.den == 1 {
                    self.num.to_string()
                } else {
                    format!("{}/{}", self.num, self.den)
                }
            }
            NumberNotation::ExactDecimal { fractional_places } => {
                let scale = 10i128.pow(u32::from(fractional_places.min(8)));
                if let Some(scaled_num) = self.num.checked_mul(scale) {
                    if scaled_num % self.den == 0 {
                        let exact = scaled_num / self.den;
                        if fractional_places == 0 {
                            return exact.to_string();
                        }
                        let sign = if exact < 0 { "-" } else { "" };
                        let abs_v = exact.unsigned_abs();
                        let u_scale = scale as u128;
                        let whole = abs_v / u_scale;
                        let frac = abs_v % u_scale;
                        return format!(
                            "{sign}{whole}.{frac:0width$}",
                            width = usize::from(fractional_places.min(8))
                        );
                    }
                }
                format!("{}/{}", self.num, self.den)
            }
            NumberNotation::ReducedFraction => {
                if self.den == 1 {
                    self.num.to_string()
                } else {
                    format!("{}/{}", self.num, self.den)
                }
            }
        }
    }
}

impl fmt::Display for RationalValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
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
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum SemanticValue {
    Bool(bool),
    Integer(i64),
    Rational {
        value: RationalValue,
        notation: NumberNotation,
        unit: QuantityUnit,
    },
    Entity(EntityId),
    EntitySequence(Vec<EntityId>),
    Interval {
        start_tick: i64,
        end_tick: i64,
        unit: QuantityUnit,
    },
    Coord2D {
        x: i64,
        y: i64,
        heading: CardinalDir,
    },
    Residue {
        modulus: u32,
        value: u32,
    },
    Symbol(String),
    TopicTag(super::discourse::TopicDomainTag),
}

impl SemanticValue {
    /// Render a deterministic canonical token used for exact value matching in `CategoryGrader`.
    #[must_use]
    pub fn canonical_token(&self, entities: &[EntityAtom]) -> String {
        match self {
            Self::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
            Self::Integer(v) => v.to_string(),
            Self::Rational {
                value, notation, ..
            } => value.format_with_notation(*notation),
            Self::Entity(eid) => entities
                .iter()
                .find(|e| e.id == *eid)
                .map_or_else(|| format!("entity_{}", eid.0), |e| e.surface_ident.clone()),
            Self::EntitySequence(seq) => seq
                .iter()
                .map(|eid| {
                    entities
                        .iter()
                        .find(|e| e.id == *eid)
                        .map_or_else(|| format!("entity_{}", eid.0), |e| e.surface_ident.clone())
                })
                .collect::<Vec<_>>()
                .join(", "),
            Self::Interval {
                start_tick,
                end_tick,
                ..
            } => format!("[{start_tick}, {end_tick}]"),
            Self::Coord2D { x, y, heading } => format!("({x}, {y}, {heading:?})"),
            Self::Residue { value, .. } => value.to_string(),
            Self::Symbol(s) => s.clone(),
            Self::TopicTag(tag) => tag.slug().to_owned(),
        }
    }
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "domain", content = "spec", rename_all = "snake_case")]
pub enum CategoryWorldSpec {
    Discourse(Box<DiscourseWorldSpec>),
    Reduction(Box<ReductionWorldSpec>),
}

impl CategoryWorldSpec {
    #[must_use]
    pub fn root_id(&self) -> &LatentRootId {
        match self {
            Self::Discourse(spec) => &spec.root_id,
            Self::Reduction(spec) => &spec.root_id,
        }
    }

    #[must_use]
    pub fn spec_id(&self) -> &str {
        match self {
            Self::Discourse(spec) => &spec.spec_id,
            Self::Reduction(spec) => &spec.spec_id,
        }
    }

    #[must_use]
    pub fn partition(&self) -> CategoryPartition {
        self.root_id().partition
    }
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

/// Serializable bank manifest for Category I & II worlds and `TwinPair`s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryScenarioBankJson {
    pub schema_version: String,
    pub partition: CategoryPartition,
    pub seed: u64,
    pub worlds: Vec<(CategoryWorldSpec, ChoiceTape)>,
    pub twins: Vec<TwinPair>,
}

impl CategoryScenarioBankJson {
    /// Fail-closed check ensuring `InternalFresh` data can never be exported into a calibration
    /// or circuit-fitting bank, and all elements belong to `self.partition` with `0` multi-tool
    /// training composition rows in `CalibrationFit` or `InternalDev`.
    pub fn validate_for_fit_export(&self) -> Result<(), CategoryError> {
        if self.schema_version != CATEGORY_BANK_SCHEMA_VERSION {
            return Err(CategoryError::UnsupportedBankSchema {
                found: self.schema_version.clone(),
            });
        }
        if !self.partition.permits_calibration_or_fit_export() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: self.partition,
            });
        }
        for (world, tape) in &self.worlds {
            self.check_world_fit_hygiene(world, tape)?;
        }
        for pair in &self.twins {
            if pair.root_id.partition != self.partition {
                return Err(CategoryError::PartitionMismatch {
                    expected: self.partition,
                    found: pair.root_id.partition,
                });
            }
            self.check_world_fit_hygiene(&pair.left, &pair.left_tape)?;
            self.check_world_fit_hygiene(&pair.right, &pair.right_tape)?;
        }
        Ok(())
    }

    fn check_world_fit_hygiene(
        &self,
        world: &CategoryWorldSpec,
        tape: &ChoiceTape,
    ) -> Result<(), CategoryError> {
        if world.partition() != self.partition {
            return Err(CategoryError::PartitionMismatch {
                expected: self.partition,
                found: world.partition(),
            });
        }
        if tape.root_id.partition != self.partition {
            return Err(CategoryError::PartitionMismatch {
                expected: self.partition,
                found: tape.root_id.partition,
            });
        }
        if !world.partition().permits_calibration_or_fit_export() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: world.partition(),
            });
        }
        if let CategoryWorldSpec::Reduction(spec) = world {
            if spec.upstream_stage.is_some() {
                return Err(CategoryError::MultiToolCompositionForbiddenInFitDev {
                    spec_id: spec.spec_id.clone(),
                });
            }
        }
        Ok(())
    }
}
