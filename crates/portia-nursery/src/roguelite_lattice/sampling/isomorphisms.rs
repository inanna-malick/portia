//! Primary-key storage isomorphism across procedural nursery schemas.

use serde::{Deserialize, Serialize};

/// Primary-key polymorphism isomorphism across nursery schemas.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrimaryKeyIsomorphism {
    ShiftedInteger { base_offset: i64, stride: i64 },
    SwarmUuidSlugPrimaryKey,
    CompositeTenantKey { tenant_code: String, base_offset: i64 },
}

impl Default for PrimaryKeyIsomorphism {
    fn default() -> Self {
        Self::ShiftedInteger {
            base_offset: 1000,
            stride: 1,
        }
    }
}
