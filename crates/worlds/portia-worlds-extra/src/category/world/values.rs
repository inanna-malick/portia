//! Exact reduced `RationalValue` arithmetic and `SemanticValue` canonical formatting.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{CardinalDir, EntityAtom, EntityId, NumberNotation, QuantityUnit};
use crate::category::discourse::TopicDomainTag;

mod serde_i128_flex {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S: Serializer>(val: &i128, serializer: S) -> Result<S::Ok, S::Error> {
        if let Ok(v64) = i64::try_from(*val) {
            serializer.serialize_i64(v64)
        } else if let Ok(u64_v) = u64::try_from(*val) {
            serializer.serialize_u64(u64_v)
        } else {
            serializer.serialize_str(&val.to_string())
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i128, D::Error> {
        struct FlexI128Visitor;

        impl Visitor<'_> for FlexI128Visitor {
            type Value = i128;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an integer or decimal integer string fitting in i128")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(i128::from(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(i128::from(v))
            }

            fn visit_i128<E: de::Error>(self, v: i128) -> Result<Self::Value, E> {
                Ok(v)
            }

            fn visit_u128<E: de::Error>(self, v: u128) -> Result<Self::Value, E> {
                i128::try_from(v).map_err(|_| E::custom(format!("u128 {v} overflows i128")))
            }

            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                s.trim().parse::<i128>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(FlexI128Visitor)
    }
}

/// Reduced exact rational (`den > 0`, `gcd(|num|, den) == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RationalValue {
    #[serde(with = "serde_i128_flex")]
    pub num: i128,
    #[serde(with = "serde_i128_flex")]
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
    TopicTag(TopicDomainTag),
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
