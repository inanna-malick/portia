//! Ternary branch polarity (`CursorPolarity` / `TernaryPolarity`) with fail-closed serde parsing.

use crate::error::V2CompilerError;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Ternary branch polarity on an active syntactic cursor (`+1`, `0` neutral/ASK, `-1`).
///
/// Serializes on the wire as `-1`, `0`, or `1` and rejects any integer or tag outside
/// `{-1, 0, 1}` at deserialization boundaries (`Parse, Don't Validate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CursorPolarity {
    MinusOne = -1,
    ZeroNeutral = 0,
    PlusOne = 1,
}

/// First-class type alias exposing `CursorPolarity` as `TernaryPolarity` across the DSL.
pub type TernaryPolarity = CursorPolarity;

impl CursorPolarity {
    #[inline]
    #[must_use]
    pub const fn as_i8(self) -> i8 {
        match self {
            Self::MinusOne => -1,
            Self::ZeroNeutral => 0,
            Self::PlusOne => 1,
        }
    }

    pub fn try_from_i64(val: i64) -> Result<Self, V2CompilerError> {
        match val {
            -1 => Ok(Self::MinusOne),
            0 => Ok(Self::ZeroNeutral),
            1 => Ok(Self::PlusOne),
            other => Err(V2CompilerError::InvalidConfig {
                context: "CursorPolarity",
                reason: format!("expected ternary polarity in {{-1, 0, 1}}, got {other}"),
            }),
        }
    }

    #[inline]
    #[must_use]
    pub const fn target_tan_value(self) -> f64 {
        match self {
            Self::PlusOne => 1.0,
            Self::ZeroNeutral => 0.0,
            Self::MinusOne => -1.0,
        }
    }
}

impl TryFrom<i8> for CursorPolarity {
    type Error = V2CompilerError;

    fn try_from(value: i8) -> Result<Self, Self::Error> {
        Self::try_from_i64(i64::from(value))
    }
}

impl Serialize for CursorPolarity {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_i8(self.as_i8())
    }
}

impl<'de> Deserialize<'de> for CursorPolarity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PolarityVisitor;

        impl Visitor<'_> for PolarityVisitor {
            type Value = CursorPolarity;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("ternary polarity integer in {-1, 0, 1} or variant tag")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                CursorPolarity::try_from_i64(v).map_err(E::custom)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                let signed = i64::try_from(v)
                    .map_err(|_| E::custom(format!("polarity {v} outside {{-1, 0, 1}}")))?;
                CursorPolarity::try_from_i64(signed).map_err(E::custom)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v.trim() {
                    "PlusOne" | "plus_one" | "PlusBranch" | "plus_branch" | "+1" | "1" => {
                        Ok(CursorPolarity::PlusOne)
                    }
                    "ZeroNeutral" | "zero_neutral" | "NeutralZone" | "neutral_zone" | "0" => {
                        Ok(CursorPolarity::ZeroNeutral)
                    }
                    "MinusOne" | "minus_one" | "MinusBranch" | "minus_branch" | "-1" => {
                        Ok(CursorPolarity::MinusOne)
                    }
                    other => Err(E::custom(format!(
                        "unknown ternary polarity tag `{other}`; expected {{-1, 0, 1}}"
                    ))),
                }
            }
        }

        deserializer.deserialize_any(PolarityVisitor)
    }
}
