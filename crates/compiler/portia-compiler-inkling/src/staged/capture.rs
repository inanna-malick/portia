use super::{invalid, InklingTarget};
use crate::InklingCompilerError;
use portia_arch::wire::WireSiteCartridgeManifestJson;
use portia_core::{CartridgeBank, VisitStepIndex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageCapture {
    pub checkpoint_sha256: String,
    pub stages: Vec<VisitStage>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisitStage {
    pub target: InklingTarget,
    pub visit_step: VisitStepIndex,
    #[serde(default)]
    pub requires: BTreeSet<InklingTarget>,
    pub histories: Vec<StageHistory>,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fold {
    Fit,
    Guard,
}
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pivot {
    CotEndHandoff,
    CodeFenceHinge,
    KDivPreCursor,
    QuietAlcove(crate::VerifiedQuietAlcove),
    Background,
    OffCursor,
}
impl Pivot {
    pub fn is_target(self) -> bool {
        matches!(
            self,
            Self::CotEndHandoff | Self::CodeFenceHinge | Self::KDivPreCursor | Self::QuietAlcove(_)
        )
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistorySpan {
    pub token_ids: Vec<u32>,
    pub bank: CartridgeBank,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageHistory {
    pub id: String,
    pub repo: String,
    pub episode: String,
    pub fold: Fold,
    pub pivot: Pivot,
    pub spans: Vec<HistorySpan>,
    pub preferred_token_id: u32,
    pub competitor_token_id: u32,
}
impl StageCapture {
    /// Earlier banked spans are physical producers when their bank is in this recipe.
    pub fn dependencies(&self, receiver: &VisitStage) -> BTreeSet<InklingTarget> {
        let mut dependencies = receiver.requires.clone();
        let banks: BTreeSet<_> = receiver
            .histories
            .iter()
            .flat_map(|h| h.spans.iter().map(|s| s.bank))
            .collect();
        for stage in &self.stages {
            if stage.target != receiver.target
                && stage.order() < receiver.order()
                && stage.target.bank().is_some_and(|b| banks.contains(&b))
            {
                dependencies.insert(stage.target);
            }
        }
        dependencies
    }

    pub(super) fn verify_release_recipe(&self) -> Result<(), InklingCompilerError> {
        let sites: BTreeSet<_> = self
            .stages
            .iter()
            .map(|s| (s.target, s.visit_step.get()))
            .collect();
        if ![0, 47]
            .into_iter()
            .all(|v| sites.contains(&(InklingTarget::VocabIsa, v)))
        {
            return Err(invalid(
                "ReleaseSealed requires the paired ISA embed and Coda unembed stages",
            ));
        }
        for fold in [Fold::Fit, Fold::Guard] {
            let quiet: BTreeSet<_> = self
                .stages
                .iter()
                .filter(|s| s.target == InklingTarget::QuietAlcoves)
                .flat_map(|s| &s.histories)
                .filter(|h| h.fold == fold)
                .filter_map(|h| match h.pivot {
                    Pivot::QuietAlcove(room) => Some(room),
                    Pivot::CotEndHandoff
                    | Pivot::CodeFenceHinge
                    | Pivot::KDivPreCursor
                    | Pivot::Background
                    | Pivot::OffCursor => None,
                })
                .collect();
            if quiet != crate::RUNG1_MXFP8_QUIET_ALCOVES.into_iter().collect() {
                return Err(invalid(format!(
                    "ReleaseSealed requires every Rung-1 MXFP8 upstream quiet alcove (L20..22) in {fold:?}"
                )));
            }
        }
        for target in sites.iter().map(|p| p.0).collect::<BTreeSet<_>>() {
            if matches!(target, InklingTarget::Role(_) | InklingTarget::Plan(_)) {
                for range in [10..=17, 22..=29, 34..=41, 46..=47] {
                    if !range.into_iter().any(|v| sites.contains(&(target, v))) {
                        return Err(invalid(format!(
                            "ReleaseSealed {target} lacks a Core pass or Coda readout"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<(), InklingCompilerError> {
        if !portia_core::provenance::is_valid_sha256_hex(&self.checkpoint_sha256)
            || self.stages.is_empty()
        {
            return Err(invalid(
                "a checkpoint digest and physical stage recipe are required",
            ));
        }
        let mut sites = BTreeSet::new();
        let reachable = portia_arch::wire::deployment::BankProtocol::InklingExo.reachable_banks();
        let mut repos = BTreeMap::new();
        let mut episodes = BTreeMap::new();
        for stage in &self.stages {
            let site = portia_core::RecurrentLoopTopology::INKLING_2_MINI_3PASS
                .step_to_site(stage.visit_step)
                .ok_or_else(|| invalid("visit outside 0..48"))?;
            let valid_site = match stage.target {
                InklingTarget::Role(_) | InklingTarget::Plan(_) => {
                    (10..=17).contains(&site.layer.get()) || (22..=23).contains(&site.layer.get())
                }
                InklingTarget::Payload(_) => (22..=23).contains(&site.layer.get()),
                InklingTarget::QuietAlcoves => {
                    (crate::INKLING_MXFP8_EXPERT_START_LAYER..=crate::INKLING_MXFP8_CODA_END_LAYER)
                        .contains(&site.layer.get())
                }
                InklingTarget::L23Antitilt => site.layer.get() == 23,
                InklingTarget::VocabIsa => matches!(stage.visit_step.get(), 0 | 47),
            };
            if !valid_site || !sites.insert((stage.target, stage.visit_step)) {
                return Err(invalid(format!(
                    "illegal or repeated {} visit {}",
                    stage.target, stage.visit_step
                )));
            }
            let mut ids = BTreeSet::new();
            for h in &stage.histories {
                if let Pivot::QuietAlcove(room) = h.pivot {
                    if stage.target != InklingTarget::QuietAlcoves
                        || room.layer_index().get() != site.layer.get()
                        || !crate::RUNG1_MXFP8_QUIET_ALCOVES.contains(&room)
                    {
                        return Err(invalid(
                            "quiet alcove cursor does not match a permitted MXFP8 Coda receiver (L20..22)",
                        ));
                    }
                }
                if [h.id.as_str(), h.repo.as_str(), h.episode.as_str()]
                    .iter()
                    .any(|x| x.trim().is_empty())
                    || !ids.insert(&h.id)
                    || h.spans.is_empty()
                    || h.spans.iter().any(|span| {
                        !reachable.contains(&span.bank)
                            || span.token_ids.is_empty()
                            || span.token_ids.iter().any(|&t| {
                                t as usize >= portia_core::exo::INKLING_UNPADDED_VOCAB_SIZE
                            })
                            || (matches!(span.bank, CartridgeBank::ExoPayload(_))
                                && span.token_ids.contains(&portia_core::exo::TOK_END_MESSAGE))
                    })
                    || h.preferred_token_id == h.competitor_token_id
                    || h.preferred_token_id as usize
                        >= portia_core::exo::INKLING_UNPADDED_VOCAB_SIZE
                    || h.competitor_token_id as usize
                        >= portia_core::exo::INKLING_UNPADDED_VOCAB_SIZE
                {
                    return Err(invalid(format!("invalid or repeated cursor {}", h.id)));
                }
                if repos
                    .insert(&h.repo, h.fold)
                    .is_some_and(|fold| fold != h.fold)
                    || episodes
                        .insert(&h.episode, h.fold)
                        .is_some_and(|fold| fold != h.fold)
                {
                    return Err(invalid("Fit and Guard share a repository or episode"));
                }
                if h.pivot.is_target()
                    && stage
                        .target
                        .bank()
                        .is_some_and(|b| h.spans.last().is_none_or(|s| s.bank != b))
                {
                    return Err(invalid(format!(
                        "{} cursor {} ends outside its receiver bank",
                        stage.target, h.id
                    )));
                }
                if matches!(stage.target, InklingTarget::Payload(_))
                    && h.pivot.is_target()
                    && (!matches!(h.pivot, Pivot::KDivPreCursor | Pivot::CodeFenceHinge)
                        || h.spans.last().is_none_or(|s| s.token_ids.len() != 1))
                {
                    return Err(invalid(
                        "payload fit needs a one-token starter or counterfactual hinge",
                    ));
                }
            }
        }
        for stage in &self.stages {
            for dep in &stage.requires {
                if *dep == stage.target
                    || !self
                        .stages
                        .iter()
                        .any(|s| s.target == *dep && s.order() < stage.order())
                {
                    return Err(invalid(format!(
                        "{} lacks physical predecessor {dep}",
                        stage.target
                    )));
                }
            }
        }
        Ok(())
    }
}
impl VisitStage {
    pub fn key(&self) -> String {
        format!("{}@{}", self.target, self.visit_step)
    }
    pub(super) fn order(&self) -> (usize, u8, InklingTarget) {
        let tie = match self.target {
            InklingTarget::QuietAlcoves | InklingTarget::L23Antitilt => 0,
            InklingTarget::VocabIsa if self.visit_step.get() == 0 => 0,
            InklingTarget::VocabIsa => 2,
            InklingTarget::Role(_) | InklingTarget::Plan(_) | InklingTarget::Payload(_) => 1,
        };
        (self.visit_step.get(), tie, self.target)
    }
}
#[derive(Serialize)]
pub struct ForwardRequest<'a> {
    pub checkpoint_sha256: &'a str,
    pub predecessor_manifest: Option<&'a WireSiteCartridgeManifestJson>,
    pub histories: Vec<ForwardHistory<'a>>,
}
#[derive(Serialize)]
pub struct ForwardHistory<'a> {
    pub id: &'a str,
    pub visit_step: VisitStepIndex,
    pub cursor_offset: usize,
    pub include_distribution: bool,
    pub spans: &'a [HistorySpan],
    pub preferred_token_id: u32,
    pub competitor_token_id: u32,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageObservation {
    pub id: String,
    pub mlp_in: Vec<f64>,
    pub resid_post: Vec<f64>,
    pub margin_cotangent: Vec<f64>,
    #[serde(default)]
    pub logits: Vec<f64>,
    pub preferred_logit: f64,
    pub competitor_logit: f64,
    pub margin: f64,
    pub h_final: Vec<f64>,
    pub l23_attention_input: Option<Vec<f64>>,
    pub router_top8: Option<Vec<usize>>,
    pub router_scores: Option<Vec<f64>>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ForwardResponse {
    pub checkpoint_sha256: String,
    pub observations: Vec<StageObservation>,
    pub worker_pid: u32,
    pub model_loads: usize,
    pub max_weight_drift: f64,
}
pub trait InklingStageDriver {
    fn forward(
        &mut self,
        request: &ForwardRequest<'_>,
    ) -> Result<ForwardResponse, InklingCompilerError>;
}
