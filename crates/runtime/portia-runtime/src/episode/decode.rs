//! Phase budgets and sampler shared by streamed, batched and capture drivers.
use portia_core::relay::RelayPhase;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SamplingParameters")]
pub struct ThinkingSampling {
    temperature: f64,
    top_p: f64,
    min_p: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SamplingParameters {
    temperature: f64,
    top_p: f64,
    min_p: f64,
    #[serde(default)]
    seed: Option<u64>,
}

impl TryFrom<SamplingParameters> for ThinkingSampling {
    type Error = &'static str;

    fn try_from(raw: SamplingParameters) -> Result<Self, Self::Error> {
        let mut policy = Self::new(raw.temperature, raw.top_p, raw.min_p)?;
        policy.seed = raw.seed;
        Ok(policy)
    }
}

impl ThinkingSampling {
    pub const GREEDY: Self = Self { temperature: 0.0, top_p: 1.0, min_p: 0.0, seed: None };

    pub fn new(temperature: f64, top_p: f64, min_p: f64) -> Result<Self, &'static str> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err("temperature must be finite and nonnegative");
        }
        if !(top_p > 0.0 && top_p <= 1.0 && (0.0..=1.0).contains(&min_p)) {
            return Err("top_p must be in (0, 1] and min_p must be in [0, 1]");
        }
        Ok(Self { temperature, top_p, min_p, seed: None })
    }

    /// Bind stochastic generation to an explicit experiment replicate.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub const fn seed(self) -> Option<u64> { self.seed }
    pub const fn temperature(self) -> f64 { self.temperature }
    pub const fn top_p(self) -> f64 { self.top_p }
    pub const fn min_p(self) -> f64 { self.min_p }
}

// Construction and deserialization both exclude NaN.
impl Eq for ThinkingSampling {}

/// Action at the Post thinking sample limit. Payload exhaustion always aborts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingBudgetPolicy {
    /// Also the behavior of recorded policies that predate this setting.
    #[default]
    AbortOnBudget,
    ForceCloseAtBudget,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnDecodePolicy {
    pub max_thinking_tokens: usize,
    pub max_payload_tokens: usize,
    #[serde(default)]
    pub thinking_budget_policy: ThinkingBudgetPolicy,
    pub thinking_sampling: ThinkingSampling,
}

impl TurnDecodePolicy {
    pub const WIND_TUNNEL_RAPID: Self = Self {
        max_thinking_tokens: 1024,
        max_payload_tokens: 512,
        thinking_budget_policy: ThinkingBudgetPolicy::ForceCloseAtBudget,
        thinking_sampling: ThinkingSampling::GREEDY,
    };

    pub const fn with_equal_limits(limit: usize) -> Self {
        Self { max_thinking_tokens: limit, max_payload_tokens: limit, thinking_budget_policy: ThinkingBudgetPolicy::AbortOnBudget, thinking_sampling: ThinkingSampling::GREEDY }
    }

    pub(crate) fn force_thinking_close(self, phase: RelayPhase) -> bool {
        phase == RelayPhase::ThinkingBody && self.thinking_budget_policy == ThinkingBudgetPolicy::ForceCloseAtBudget
    }

    pub(crate) fn limit(self, phase: RelayPhase) -> usize {
        if phase == RelayPhase::ThinkingBody { self.max_thinking_tokens } else { self.max_payload_tokens }
    }

    pub(crate) fn sampling(self, phase: RelayPhase) -> Option<ThinkingSampling> {
        (phase == RelayPhase::ThinkingBody).then_some(self.thinking_sampling)
    }
}

impl Default for TurnDecodePolicy {
    fn default() -> Self {
        Self { max_thinking_tokens: 8192, max_payload_tokens: 2048, thinking_budget_policy: ThinkingBudgetPolicy::ForceCloseAtBudget, thinking_sampling: ThinkingSampling::GREEDY }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TurnTokenCounts {
    thinking: usize,
    payload: usize,
}

impl TurnTokenCounts {
    pub(crate) fn in_phase(self, phase: RelayPhase) -> usize {
        if phase == RelayPhase::ThinkingBody { self.thinking } else { self.payload }
    }

    pub(crate) fn add(&mut self, phase: RelayPhase, tokens: usize) {
        let count = if phase == RelayPhase::ThinkingBody { &mut self.thinking } else { &mut self.payload };
        *count = count.saturating_add(tokens);
    }

    pub fn total(self) -> usize { self.thinking.saturating_add(self.payload) }
}
