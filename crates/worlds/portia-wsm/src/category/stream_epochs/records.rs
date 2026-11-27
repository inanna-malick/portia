use super::*;

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct AnchorReplayRecord {
    pub(super) epoch_index: usize,
    pub(super) parent_epoch_index: usize,
    pub(super) seed: u64,
    pub(super) pair_idx: usize,
    pub(super) parent_outcome: TwinOutcomeClass,
    pub(super) new_outcome: TwinOutcomeClass,
    pub(super) transition: &'static str,
    pub(super) verdict: TwinPairVerdict,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct StreamedTwinResultRecord<'a> {
    pub(super) epoch_index: usize,
    pub(super) pair_idx: usize,
    pub(super) seed: u64,
    pub(super) partition: CategoryPartition,
    pub(super) domain: CategoryDomainKind,
    pub(super) renderer_id: &'a str,
    pub(super) evidence_tier: &'a str,
    pub(super) held_constant_digest: String,
    pub(super) outcome_class: TwinOutcomeClass,
    pub(super) verdict: TwinPairVerdict,
}

#[derive(Debug, Deserialize)]
pub(super) struct StoredResultMinimal {
    pub(super) pair_idx: usize,
    pub(super) outcome_class: TwinOutcomeClass,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) partition: Option<CategoryPartition>,
    #[serde(default)]
    pub(super) renderer_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct StoredAnchorMinimal {
    pub(super) pair_idx: usize,
    pub(super) new_outcome: TwinOutcomeClass,
}

pub(super) struct ResumeScanState {
    pub(super) next_epoch_index: usize,
    pub(super) parent_epoch_index: Option<usize>,
    pub(super) parent_anchors: Vec<(usize, TwinOutcomeClass)>,
    pub(super) next_pair_idx: usize,
}

pub(super) struct ActiveEpochCapsule {
    pub(super) epoch_dir: PathBuf,
    pub(super) manifest: EpochManifest,
    pub(super) epoch_index: usize,
    pub(super) epoch_dir_name: String,
    pub(super) cartridge_sha256: Option<String>,
    pub(super) anchor_delta: Option<EpochAnchorDeltaSummary>,
    pub(super) results_file: File,
    pub(super) failures_file: File,
    pub(super) fresh_twins_evaluated: usize,
    pub(super) fresh_both_correct: usize,
    pub(super) censored_or_unscored_count: usize,
    pub(super) fresh_outcomes: Vec<(usize, TwinOutcomeClass)>,
    pub(super) replayed_outcomes: Vec<(usize, TwinOutcomeClass)>,
}

impl ActiveEpochCapsule {
    pub(super) fn seal_and_into_transition_record(
        mut self,
    ) -> Result<(EpochTransitionRecord, Vec<(usize, TwinOutcomeClass)>)> {
        let total_censored = self.censored_or_unscored_count
            + self
                .anchor_delta
                .as_ref()
                .map_or(0, |d| d.censored_or_unscored_count);
        self.manifest.censored_or_unscored_count = total_censored;
        write_epoch_manifest_atomic(&self.epoch_dir, &self.manifest)?;

        let mut seen = BTreeSet::new();
        let mut anchors =
            Vec::with_capacity(self.fresh_outcomes.len() + self.replayed_outcomes.len());
        for (pair_idx, outcome) in self
            .fresh_outcomes
            .into_iter()
            .chain(self.replayed_outcomes)
        {
            if seen.insert(pair_idx) {
                anchors.push((pair_idx, outcome));
            }
        }
        let rec = EpochTransitionRecord {
            epoch_index: self.epoch_index,
            epoch_dir_name: self.epoch_dir_name,
            cartridge_sha256: self.cartridge_sha256,
            anchor_delta: self.anchor_delta,
            fresh_twins_evaluated: self.fresh_twins_evaluated,
            fresh_both_correct: self.fresh_both_correct,
            censored_or_unscored_count: self.censored_or_unscored_count,
        };
        Ok((rec, anchors))
    }
}
