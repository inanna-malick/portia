//! Operator selections in a Rapid compilation, using original allocation group IDs.
use crate::wire::stage_replay::StageInterferenceReport;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutomaticProducer {
    pub group: usize,
    pub consumer: usize,
    /// The compiler derives this description from the allocated wire or analytical operand.
    pub requirement: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RapidSelectionReceipt {
    pub enabled: BTreeSet<String>,
    pub disabled: BTreeSet<String>,
    /// All groups addressed by enabled selectors, including any omitted for missing measurements.
    pub explicitly_selected_groups: BTreeSet<usize>,
    /// Measured, unrequested producer groups reached from the fitted explicit groups.
    pub automatic_producers: Vec<AutomaticProducer>,
}

impl RapidSelectionReceipt {
    pub(super) fn validate(&self, proof: &StageInterferenceReport) -> Result<(), &'static str> {
        if (self.enabled.is_empty() && self.disabled.is_empty())
            || self
                .enabled
                .iter()
                .chain(&self.disabled)
                .any(|s| s.trim().is_empty())
            || !self.enabled.is_disjoint(&self.disabled)
            || self.enabled.is_empty() != self.explicitly_selected_groups.is_empty()
            || self
                .explicitly_selected_groups
                .iter()
                .any(|&id| id >= proof.allocated_groups)
        {
            return Err("invalid explicit Rapid group selection");
        }
        if self.enabled.is_empty() {
            return if self.automatic_producers.is_empty() {
                Ok(())
            } else {
                Err("automatic producers require an explicit enabled group")
            };
        }
        let fitted: BTreeSet<_> = proof
            .stages
            .iter()
            .flat_map(|stage| stage.receiver_groups.iter().copied())
            .collect();
        if self
            .automatic_producers
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err("Rapid producer edges must be unique and ordered by group, consumer and requirement");
        }
        let mut dependencies = BTreeMap::<usize, Vec<usize>>::new();
        for edge in &self.automatic_producers {
            if edge.group == edge.consumer
                || self.explicitly_selected_groups.contains(&edge.group)
                || !fitted.contains(&edge.consumer)
                || !fitted.contains(&edge.group)
                || edge.requirement.trim().is_empty()
            {
                return Err("invalid automatic producer in measured Rapid selection");
            }
            dependencies
                .entry(edge.consumer)
                .or_default()
                .push(edge.group);
        }
        let mut reached = BTreeSet::new();
        let mut pending: Vec<_> = fitted
            .intersection(&self.explicitly_selected_groups)
            .copied()
            .collect();
        while let Some(id) = pending.pop() {
            if reached.insert(id) {
                if let Some(producers) = dependencies.get(&id) {
                    pending.extend(producers);
                }
            }
        }
        if reached != fitted {
            return Err(
                "measured Rapid groups lack a dependency path to an explicitly requested group",
            );
        }
        Ok(())
    }
}
