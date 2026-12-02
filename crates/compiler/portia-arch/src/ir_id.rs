//! Typed IR names shared by the compiler and executable clipboard manifests.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    marker::PhantomData,
    num::NonZeroU64,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_LOCAL: AtomicU64 = AtomicU64::new(1);

fn fresh_number() -> NonZeroU64 {
    let n = NEXT_LOCAL
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("IR instance identifier exhausted");
    NonZeroU64::new(n).expect("IR instance identifiers start at one")
}

/// The owner of a declaration. Recipe scopes are stable across independent elaborations.
/// Private process scopes are remapped at the document boundary before publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IrScope([u8; 32]);

impl IrScope {
    pub const DOCUMENT: Self = Self([0; 32]);

    pub fn recipe(key: &str) -> Self {
        Self::digest(b"portia.recipe.v1", key.as_bytes())
    }

    pub fn fresh() -> Self {
        Self::digest(b"portia.instance.v1", &fresh_number().get().to_be_bytes())
    }

    fn digest(domain: &[u8], bytes: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(domain);
        h.update([0]);
        h.update(bytes);
        Self(h.finalize().into())
    }

    fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 64
            || !s
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return None;
        }
        let mut bytes = [0; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(Self(bytes))
    }
}

impl fmt::Display for IrScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IrNamespace {
    RecipeDeterministic(IrScope),
    LocalScoped(IrScope),
}

pub trait IrTag: Copy + Eq + Ord + std::hash::Hash + fmt::Debug {
    const PREFIX: &'static str;
}

macro_rules! tags {
    ($(($tag:ident, $alias:ident, $prefix:literal)),+) => {
        const KNOWN_TAG_PREFIXES: &[&str] = &[$($prefix),+];
        $(
            #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
            pub enum $tag {}
            impl IrTag for $tag { const PREFIX: &'static str = $prefix; }
            pub type $alias = ScopedIrId<$tag>;
        )+
    };
}
tags!(
    (LocusTag, LocusId, "locus"),
    (AxisTag, AxisId, "axis"),
    (KeySpanTag, KeySpanId, "keyspan"),
    (EpistemicBusTag, EpistemicBusId, "bus"),
    (ClipboardSlotTag, ClipboardSlotId, "clipboard"),
    (ConsecutiveGroupTag, ConsecutiveGroupId, "sequence")
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopedIrId<Tag: IrTag> {
    namespace: IrNamespace,
    symbol: NonZeroU64,
    tag: PhantomData<fn() -> Tag>,
}

impl<Tag: IrTag> ScopedIrId<Tag> {
    pub const fn recipe(scope: IrScope, symbol: NonZeroU64) -> Self {
        Self {
            namespace: IrNamespace::RecipeDeterministic(scope),
            symbol,
            tag: PhantomData,
        }
    }
    pub const fn local(scope: IrScope, symbol: NonZeroU64) -> Self {
        Self {
            namespace: IrNamespace::LocalScoped(scope),
            symbol,
            tag: PhantomData,
        }
    }
    pub fn new_local() -> Self {
        Self::local(
            IrScope::digest(b"portia.constructed.v1", &[]),
            fresh_number(),
        )
    }
    pub const fn namespace(self) -> IrNamespace {
        self.namespace
    }
    pub const fn symbol(self) -> NonZeroU64 {
        self.symbol
    }

    /// Legacy SQL recipes use canonical positive decimal numbers for their symbols.
    pub fn sql_recipe(symbol: NonZeroU64) -> Self {
        Self::recipe(IrScope::recipe("portia.sql.scale.v1"), symbol)
    }

    pub fn from_wire_name(key: &str) -> Result<Self, String> {
        let decimal = |s: &str| -> Option<NonZeroU64> {
            let n: NonZeroU64 = s.parse().ok()?;
            (s == n.to_string()).then_some(n)
        };
        let alias = || {
            Self::local(
                IrScope::digest(b"portia.authored-symbol.v1", key.as_bytes()),
                NonZeroU64::MIN,
            )
        };
        let Some((kind, value)) = key.split_once('#') else {
            return Ok(alias());
        };
        if kind != Tag::PREFIX {
            if KNOWN_TAG_PREFIXES.contains(&kind) {
                return Err(format!("expected {} identifier, found {kind}", Tag::PREFIX));
            }
            return Ok(alias());
        }
        if let Some(n) = decimal(value) {
            // Only loci and buses historically had deterministic recipe constructors.
            return Ok(if matches!(Tag::PREFIX, "locus" | "bus") {
                Self::sql_recipe(n)
            } else {
                Self::local(IrScope::DOCUMENT, n)
            });
        }
        if let Some((family, tail)) = value.split_once(':') {
            if family == "local" || family == "recipe" {
                if let Some((scope, symbol)) = tail.split_once(':') {
                    let owner = IrScope::from_hex(scope).ok_or("invalid IR owner scope")?;
                    let number = decimal(symbol).ok_or("invalid IR symbol")?;
                    return Ok(if family == "recipe" {
                        Self::recipe(owner, number)
                    } else {
                        Self::local(owner, number)
                    });
                }
                if family == "local" {
                    if let Some(n) = decimal(tail) {
                        return Ok(Self::local(IrScope::DOCUMENT, n));
                    }
                }
            }
        }
        Ok(alias())
    }
}

impl<Tag: IrTag> fmt::Display for ScopedIrId<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#", Tag::PREFIX)?;
        match self.namespace {
            IrNamespace::RecipeDeterministic(scope)
                if matches!(Tag::PREFIX, "locus" | "bus")
                    && scope == IrScope::recipe("portia.sql.scale.v1") =>
            {
                write!(f, "{}", self.symbol)
            }
            IrNamespace::RecipeDeterministic(scope) => write!(f, "recipe:{scope}:{}", self.symbol),
            IrNamespace::LocalScoped(IrScope::DOCUMENT) => write!(f, "local:{}", self.symbol),
            IrNamespace::LocalScoped(scope) => write!(f, "local:{scope}:{}", self.symbol),
        }
    }
}
impl<Tag: IrTag> Serialize for ScopedIrId<Tag> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}
impl<'de, Tag: IrTag> Deserialize<'de> for ScopedIrId<Tag> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let key = String::deserialize(d)?;
        Self::from_wire_name(&key).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_ids_roundtrip_without_truncation_or_reinterpreting_other_kinds() {
        let scope = IrScope::recipe("portia.sql.scale.v1");
        let id = ClipboardSlotId::recipe(scope, NonZeroU64::MAX);
        let json = serde_json::to_value(id).unwrap();
        assert_eq!(
            serde_json::from_value::<ClipboardSlotId>(json.clone()).unwrap(),
            id
        );
        assert!(serde_json::from_value::<LocusId>(json).is_err());
        let published = LocusId::sql_recipe(NonZeroU64::MAX);
        assert_eq!(
            serde_json::to_value(published).unwrap(),
            format!("locus#{}", u64::MAX)
        );
        assert_ne!(
            LocusId::from_wire_name(&format!("locus#0{}", u64::MAX)).unwrap(),
            published
        );
    }

    #[test]
    fn sequence_tag_roundtrips_and_rejects_cross_tag_reinterpretation() {
        let seq = ConsecutiveGroupId::local(IrScope::DOCUMENT, NonZeroU64::MIN);
        let wire = seq.to_string();
        assert_eq!(wire, "sequence#local:1");
        assert_eq!(ConsecutiveGroupId::from_wire_name(&wire).unwrap(), seq);
        assert_eq!(
            LocusId::from_wire_name(&wire),
            Err("expected locus identifier, found sequence".to_string())
        );
        assert_eq!(
            ConsecutiveGroupId::from_wire_name("locus#1"),
            Err("expected sequence identifier, found locus".to_string())
        );
    }
}
