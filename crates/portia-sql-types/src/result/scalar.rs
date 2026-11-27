use super::ResultPayloadError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{cmp::Ordering, fmt::Write};

/// Lossless persisted real, with one encoding for zero and one for NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "u64", into = "u64")]
pub struct CanonicalF64(u64);

impl Ord for CanonicalF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.get().total_cmp(&other.get())
    }
}

impl PartialOrd for CanonicalF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<f64> for CanonicalF64 {
    fn from(value: f64) -> Self {
        let canonical = if value == 0.0 {
            0.0
        } else if value.is_nan() {
            f64::NAN
        } else {
            value
        };
        Self(canonical.to_bits())
    }
}

impl From<u64> for CanonicalF64 {
    fn from(bits: u64) -> Self {
        f64::from_bits(bits).into()
    }
}

impl From<CanonicalF64> for u64 {
    fn from(value: CanonicalF64) -> Self {
        value.0
    }
}

impl CanonicalF64 {
    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// Native SQL values retain type and precision in snapshots. Result rows use
/// the flat observation representation produced by `to_wire_value`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SqlScalar {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(CanonicalF64),
    Text(String),
    Blob(Vec<u8>),
}

/// Binary cell rendering shared by tool observations and terminal results.
pub fn format_sql_blob_cell(bytes: &[u8]) -> String {
    fn hex(bytes: &[u8]) -> String {
        let mut text = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(text, "{byte:02x}").expect("writing a String");
        }
        text
    }
    match bytes.len() {
        0 => "<blob: 0 bytes>".to_owned(),
        n @ 1..=32 => format!("<blob: {n} bytes, hex={}>", hex(bytes)),
        n => format!(
            "<blob: {n} bytes, sha256_prefix={}>",
            hex(&Sha256::digest(bytes)[..8])
        ),
    }
}

impl TryFrom<Value> for SqlScalar {
    type Error = ResultPayloadError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        Ok(match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(b),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::Int(i)
                } else if let Some(u) = n.as_u64() {
                    Self::UInt(u)
                } else {
                    Self::Real(n.as_f64().expect("JSON number").into())
                }
            }
            Value::String(s) => Self::Text(s),
            Value::Array(_) | Value::Object(_) => {
                return Err(ResultPayloadError::NonScalarJsonValue)
            }
        })
    }
}

impl SqlScalar {
    pub fn to_wire_value(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => (*b).into(),
            Self::Int(i) => (*i).into(),
            Self::UInt(u) => (*u).into(),
            Self::Text(s) => Value::String(s.clone()),
            Self::Real(r) => serde_json::Number::from_f64(r.get())
                .map_or_else(|| Value::String(r.get().to_string()), Value::Number),
            Self::Blob(bytes) => Value::String(format_sql_blob_cell(bytes)),
        }
    }

    fn integer(&self) -> Option<i128> {
        match self {
            Self::Int(i) => Some(i128::from(*i)),
            Self::UInt(u) => Some(i128::from(*u)),
            Self::Null | Self::Bool(_) | Self::Real(_) | Self::Text(_) | Self::Blob(_) => None,
        }
    }

    /// Exact SQL identity, including integral values returned under a different numeric type.
    pub fn key_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::UInt(a), Self::UInt(b)) => a == b,
            (Self::Int(i), Self::UInt(u)) | (Self::UInt(u), Self::Int(i)) => {
                i128::from(*i) == i128::from(*u)
            }
            (Self::Real(a), Self::Real(b)) => a == b,
            (Self::Real(real), integer @ (Self::Int(_) | Self::UInt(_)))
            | (integer @ (Self::Int(_) | Self::UInt(_)), Self::Real(real)) => {
                let f = real.get();
                f.is_finite() && f.fract() == 0.0 && integer.integer() == Some(f as i128)
            }
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Blob(a), Self::Blob(b)) => a == b,
            (
                Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::UInt(_)
                | Self::Real(_)
                | Self::Text(_)
                | Self::Blob(_),
                Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::UInt(_)
                | Self::Real(_)
                | Self::Text(_)
                | Self::Blob(_),
            ) => false,
        }
    }

    /// Integer comparisons (including integer-valued real counterparts) never
    /// round identity columns through f64. Only two finite reals use tolerance.
    pub fn approx_eq(&self, other: &Self, rel_tol: f64) -> bool {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => {
                let (a, b) = (a.get(), b.get());
                a.is_finite()
                    && b.is_finite()
                    && (a == b || (a - b).abs() <= rel_tol * a.abs().max(b.abs()).max(1.0))
            }
            (
                Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::UInt(_)
                | Self::Real(_)
                | Self::Text(_)
                | Self::Blob(_),
                Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::UInt(_)
                | Self::Real(_)
                | Self::Text(_)
                | Self::Blob(_),
            ) => self.key_eq(other),
        }
    }
}
