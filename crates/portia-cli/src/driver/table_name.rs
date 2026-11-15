//! Case-insensitive SQL/AST identifier newtype (`TableName`) preserving display casing.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Case-insensitive SQL table/object identifier preserving original display casing on the wire.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TableName(String);

impl TableName {
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl PartialEq for TableName {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_ignore_ascii_case(&other.0)
    }
}

impl Eq for TableName {}

impl PartialOrd for TableName {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TableName {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .bytes()
            .map(|b| b.to_ascii_lowercase())
            .cmp(other.0.bytes().map(|b| b.to_ascii_lowercase()))
    }
}

impl Hash for TableName {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for b in self.0.bytes() {
            state.write_u8(b.to_ascii_lowercase());
        }
        state.write_u8(0xff);
    }
}

impl fmt::Display for TableName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TableName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TableName {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<&String> for TableName {
    fn from(s: &String) -> Self {
        Self(s.clone())
    }
}

impl From<String> for TableName {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl PartialEq<str> for TableName {
    fn eq(&self, other: &str) -> bool {
        self.0.eq_ignore_ascii_case(other)
    }
}

impl PartialEq<&str> for TableName {
    fn eq(&self, other: &&str) -> bool {
        self.0.eq_ignore_ascii_case(other)
    }
}

#[cfg(test)]
mod tests {
    use super::TableName;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn table_name_folds_ascii_case_for_ordering_while_preserving_wire_casing() {
        let mut versions = BTreeMap::new();
        versions.insert(TableName::new("Alpine_Wallets"), 3_u64);
        assert_eq!(versions.get(&TableName::from("alpine_wallets")), Some(&3));
        assert_eq!(versions.get(&TableName::from("ALPINE_WALLETS")), Some(&3));
        assert_eq!(
            serde_json::to_string(&versions).unwrap(),
            r#"{"Alpine_Wallets":3}"#
        );

        let mut set = BTreeSet::new();
        assert!(set.insert(TableName::from("Wallets")));
        assert!(!set.insert(TableName::from("wallets")));
        assert_eq!(set.iter().next().unwrap().as_str(), "Wallets");
    }
}
