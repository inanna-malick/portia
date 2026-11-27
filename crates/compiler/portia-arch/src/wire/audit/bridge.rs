use super::{axes::EpistemicAxis, window::GqaWindow};
use serde::{Deserialize, Serialize};

/// Mathematical coupling & post-`bf16` leakage audit recorded per lowered `EpistemicBus`.
///
/// The pass/fail verdict is computed on demand via [`Self::passed`] (`Self::check_passed`) rather
/// than stored as an independent mutable boolean; JSON serialization emits `"passed": self.passed()`
/// and deserialization rejects any explicit `"passed"` boolean that contradicts [`Self::check_passed`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpistemicBridgeAudit {
    pub bridge_name: String,
    pub window: GqaWindow,
    pub axes_stamped: Vec<EpistemicAxis>,
    pub reader_count: usize,
    pub min_matched_qk_gain: f64,
    pub max_cross_axis_crosstalk: f64,
    pub max_wv_leakage: f64,
    pub max_post_bf16_wv_leakage: f64,
}

impl EpistemicBridgeAudit {
    /// Verify that the raw post-`bf16` GQA coupling and `W_V` nullspace measurements pass.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        !self.axes_stamped.is_empty()
            && self.reader_count > 0
            && self.min_matched_qk_gain.is_finite()
            && self.min_matched_qk_gain > 0.0
            && self.max_cross_axis_crosstalk.is_finite()
            && self.max_cross_axis_crosstalk < 0.10
            && self.max_wv_leakage.is_finite()
            && self.max_wv_leakage < 0.10
            && self.max_post_bf16_wv_leakage.is_finite()
            && self.max_post_bf16_wv_leakage < 0.10
    }

    /// Authoritative pass verdict derived directly from [`Self::check_passed`].
    #[inline]
    #[must_use]
    pub fn passed(&self) -> bool {
        self.check_passed()
    }
}

#[derive(Serialize, Deserialize)]
struct EpistemicBridgeAuditWire {
    bridge_name: String,
    window: GqaWindow,
    axes_stamped: Vec<EpistemicAxis>,
    reader_count: usize,
    min_matched_qk_gain: f64,
    max_cross_axis_crosstalk: f64,
    max_wv_leakage: f64,
    #[serde(default)]
    max_post_bf16_wv_leakage: f64,
    #[serde(default)]
    passed: Option<bool>,
}

impl Serialize for EpistemicBridgeAudit {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        EpistemicBridgeAuditWire {
            bridge_name: self.bridge_name.clone(),
            window: self.window,
            axes_stamped: self.axes_stamped.clone(),
            reader_count: self.reader_count,
            min_matched_qk_gain: self.min_matched_qk_gain,
            max_cross_axis_crosstalk: self.max_cross_axis_crosstalk,
            max_wv_leakage: self.max_wv_leakage,
            max_post_bf16_wv_leakage: self.max_post_bf16_wv_leakage,
            passed: Some(self.passed()),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EpistemicBridgeAudit {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = EpistemicBridgeAuditWire::deserialize(deserializer)?;
        let audit = Self {
            bridge_name: wire.bridge_name,
            window: wire.window,
            axes_stamped: wire.axes_stamped,
            reader_count: wire.reader_count,
            min_matched_qk_gain: wire.min_matched_qk_gain,
            max_cross_axis_crosstalk: wire.max_cross_axis_crosstalk,
            max_wv_leakage: wire.max_wv_leakage,
            max_post_bf16_wv_leakage: wire.max_post_bf16_wv_leakage,
        };
        let actual = audit.check_passed();
        if let Some(claimed) = wire.passed {
            if claimed != actual {
                return Err(serde::de::Error::custom(format!(
                    "EpistemicBridgeAudit({:?}) JSON claims passed={claimed}, but check_passed() is {actual}",
                    audit.bridge_name
                )));
            }
        }
        Ok(audit)
    }
}
