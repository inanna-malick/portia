//! Scoped `Serialize` / `Deserialize` implementation for [`super::Circuit`] (`ir::circuit_serde`).

use crate::ir::symbol_table::with_ephemeral_symbol_table_if_unset;
use crate::ir::{Circuit, HostSpan, WireLeaf};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize)]
enum RawCircuit {
    Wire(Box<WireLeaf>),
    Parallel(Box<RawCircuit>, Box<RawCircuit>),
    Seq(Box<RawCircuit>, Box<RawCircuit>),
    Inhibit {
        high: Box<RawCircuit>,
        low: Box<RawCircuit>,
    },
    Mounted {
        span: HostSpan,
        inner: Box<RawCircuit>,
    },
    #[serde(alias = "Named")]
    Scoped {
        #[serde(alias = "label")]
        segment: String,
        inner: Box<RawCircuit>,
    },
}

impl From<&Circuit> for RawCircuit {
    fn from(c: &Circuit) -> Self {
        match c {
            Circuit::Wire(w) => Self::Wire(w.clone()),
            Circuit::Parallel(a, b) => {
                Self::Parallel(Box::new(a.as_ref().into()), Box::new(b.as_ref().into()))
            }
            Circuit::Seq(a, b) => {
                Self::Seq(Box::new(a.as_ref().into()), Box::new(b.as_ref().into()))
            }
            Circuit::Inhibit { high, low } => Self::Inhibit {
                high: Box::new(high.as_ref().into()),
                low: Box::new(low.as_ref().into()),
            },
            Circuit::Mounted { span, inner } => Self::Mounted {
                span: span.clone(),
                inner: Box::new(inner.as_ref().into()),
            },
            Circuit::Scoped { segment, inner } => Self::Scoped {
                segment: segment.clone(),
                inner: Box::new(inner.as_ref().into()),
            },
        }
    }
}

impl From<RawCircuit> for Circuit {
    fn from(r: RawCircuit) -> Self {
        match r {
            RawCircuit::Wire(w) => Self::Wire(w),
            RawCircuit::Parallel(a, b) => Self::Parallel(Box::new((*a).into()), Box::new((*b).into())),
            RawCircuit::Seq(a, b) => Self::Seq(Box::new((*a).into()), Box::new((*b).into())),
            RawCircuit::Inhibit { high, low } => Self::Inhibit {
                high: Box::new((*high).into()),
                low: Box::new((*low).into()),
            },
            RawCircuit::Mounted { span, inner } => Self::Mounted {
                span,
                inner: Box::new((*inner).into()),
            },
            RawCircuit::Scoped { segment, inner } => Self::Scoped {
                segment,
                inner: Box::new((*inner).into()),
            },
        }
    }
}

impl Serialize for Circuit {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        with_ephemeral_symbol_table_if_unset(|| RawCircuit::from(self).serialize(serializer))
    }
}

impl<'de> Deserialize<'de> for Circuit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        with_ephemeral_symbol_table_if_unset(|| RawCircuit::deserialize(deserializer).map(Into::into))
    }
}
