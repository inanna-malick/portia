//! Scoped `Serialize` / `Deserialize` implementation for [`crate::ir::Circuit`] (`ir::circuit_serde`).

use super::IrDocument;
use crate::ir::{Circuit, HostSpan, WireLeaf};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize)]
#[serde(bound(
    serialize = "P: Serialize + PartialEq + From<portia_core::LoopSiteCoord>",
    deserialize = "P: Deserialize<'de> + From<portia_core::LoopSiteCoord>"
))]
pub(crate) enum RawCircuit<P> {
    Wire(Box<WireLeaf<P>>),
    Parallel(Box<Self>, Box<Self>),
    Seq(Box<Self>, Box<Self>),
    Inhibit {
        high: Box<Self>,
        low: Box<Self>,
    },
    Mounted {
        span: HostSpan,
        inner: Box<Self>,
    },
    #[serde(alias = "Named")]
    Scoped {
        #[serde(alias = "label")]
        segment: String,
        inner: Box<Self>,
    },
}

impl<P: Clone> From<&Circuit<P>> for RawCircuit<P> {
    fn from(c: &Circuit<P>) -> Self {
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

impl<P> From<RawCircuit<P>> for Circuit<P> {
    fn from(r: RawCircuit<P>) -> Self {
        match r {
            RawCircuit::Wire(w) => Self::Wire(w),
            RawCircuit::Parallel(a, b) => {
                Self::Parallel(Box::new((*a).into()), Box::new((*b).into()))
            }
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

impl<
        P: super::document::PlacementSymbols
            + Serialize
            + PartialEq
            + Clone
            + From<portia_core::LoopSiteCoord>,
    > Serialize for Circuit<P>
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut canonical = self.clone();
        IrDocument::new().encode_circuit(&mut canonical);
        RawCircuit::from(&canonical).serialize(serializer)
    }
}

impl<
        'de,
        P: super::document::PlacementSymbols + Deserialize<'de> + From<portia_core::LoopSiteCoord>,
    > Deserialize<'de> for Circuit<P>
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut circuit = RawCircuit::deserialize(deserializer)?.into();
        IrDocument::new().decode_circuit(&mut circuit);
        Ok(circuit)
    }
}
