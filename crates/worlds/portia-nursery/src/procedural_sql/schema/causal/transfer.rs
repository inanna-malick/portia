//! Immutable descriptors of licensed upstream SQLite slices. The complete pins travel in the bank.
use anyhow::{ensure, Result};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub enum ExternalTransferFixture {
    Chinook,
    Sakila,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalTransferCase {
    CatalogA,
    CatalogB,
    TimingA,
    TimingB,
    EditA,
    EditB,
}

impl ExternalTransferCase {
    pub const ALL: [Self; 6] = [
        Self::CatalogA,
        Self::CatalogB,
        Self::TimingA,
        Self::TimingB,
        Self::EditA,
        Self::EditB,
    ];
    pub(crate) const fn second(self) -> bool {
        matches!(self, Self::CatalogB | Self::TimingB | Self::EditB)
    }
}

macro_rules! asset {
    ($dir:literal, $file:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fixtures/transfer/",
            $dir,
            "/",
            $file
        ))
    };
}

impl ExternalTransferFixture {
    pub const ALL: [Self; 2] = [Self::Chinook, Self::Sakila];
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Chinook => "chinook",
            Self::Sakila => "sakila",
        }
    }
    pub const fn seed(self) -> u64 {
        // First eight digest bytes of the pinned upstream SQLite image / schema.
        match self {
            Self::Chinook => 0xbdf635be69850bd3,
            Self::Sakila => 0xb1db76b3a5192f98,
        }
    }
    pub const fn rows(self) -> u16 {
        match self {
            Self::Chinook => 1238,
            Self::Sakila => 200,
        } // Track / film
    }
    pub(crate) fn setup(self) -> (&'static str, &'static str) {
        match self {
            Self::Chinook => (
                asset!("chinook", "schema.sql"),
                asset!("chinook", "rows.sql"),
            ),
            Self::Sakila => (asset!("sakila", "schema.sql"), asset!("sakila", "rows.sql")),
        }
    }

    /// Native declarations before loading the pinned rows and constraints to install afterwards.
    pub(crate) fn postgres_ddl(self) -> (&'static str, &'static str) {
        match self {
            Self::Chinook => (
                asset!("chinook", "postgres_schema.sql"),
                asset!("chinook", "postgres_after_seed.sql"),
            ),
            Self::Sakila => (
                asset!("sakila", "postgres_schema.sql"),
                asset!("sakila", "postgres_after_seed.sql"),
            ),
        }
    }

    fn manifest(self) -> serde_json::Value {
        let text = match self {
            Self::Chinook => asset!("chinook", "manifest.json"),
            Self::Sakila => asset!("sakila", "manifest.json"),
        };
        serde_json::from_str(text).expect("bundled upstream source manifest")
    }
    pub(crate) fn verify(self) -> Result<()> {
        let manifest = self.manifest();
        let (ddl, rows) = self.setup();
        for (file, contents) in [("schema.sql", ddl), ("rows.sql", rows)] {
            let digest = hex::encode(Sha256::digest(contents.as_bytes()));
            ensure!(
                manifest["files"][file].as_str() == Some(&digest),
                "{} {file} source digest mismatch",
                self.slug()
            );
        }
        Ok(())
    }
}

impl Serialize for ExternalTransferFixture {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.manifest().serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for ExternalTransferFixture {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = serde_json::Value::deserialize(deserializer)?;
        Self::ALL
            .into_iter()
            .find(|fixture| fixture.manifest() == wire)
            .ok_or_else(|| D::Error::custom("unrecognized external SQLite source or checksum"))
    }
}
