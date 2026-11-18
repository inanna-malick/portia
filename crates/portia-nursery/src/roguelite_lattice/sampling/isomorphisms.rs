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

impl PrimaryKeyIsomorphism {
    pub fn resolve_row_pk(&self, row_index: usize) -> i64 {
        let idx = row_index as i64;
        match self {
            Self::ShiftedInteger {
                base_offset,
                stride,
            } => {
                let eff_stride = stride.abs().max(1);
                let safe_base = if (80..=330).contains(base_offset) {
                    base_offset.saturating_add(7300)
                } else {
                    *base_offset
                };
                safe_base.saturating_add(idx.saturating_mul(eff_stride))
            }
            Self::SwarmUuidSlugPrimaryKey => 7000 + idx.saturating_mul(13),
            Self::CompositeTenantKey { base_offset, .. } => {
                (*base_offset).max(4000).saturating_add(idx.saturating_mul(7))
            }
        }
    }

    pub fn format_surface_key(&self, row_index: usize, entity_slug: &str) -> String {
        let pk = self.resolve_row_pk(row_index);
        match self {
            Self::ShiftedInteger { .. } => pk.to_string(),
            Self::SwarmUuidSlugPrimaryKey => format!("uuid:{entity_slug}:{pk}"),
            Self::CompositeTenantKey { tenant_code, .. } => {
                let clean = if tenant_code.trim().is_empty() {
                    "org-core"
                } else {
                    tenant_code.trim()
                };
                format!("{clean}:{pk}")
            }
        }
    }
}
