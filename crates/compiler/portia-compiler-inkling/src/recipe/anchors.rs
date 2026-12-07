use super::*;

/// Canonical logit-margin evaluation domain recorded in `anchors.parquet` (`route_score_domain`),
/// re-exported directly from [`portia_core::RouteScoreDomain`].
pub use portia_core::RouteScoreDomain as D1RouteScoreDomain;

#[derive(Serialize, Deserialize)]
struct RawD1AnchorRecordWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance>,
    anchor_id: i64,
    #[serde(default)]
    parent_anchor_id: Option<i64>,
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    task_id: String,
    arm: String,
    #[serde(default)]
    habitat: String,
    #[serde(default)]
    actor_id: String,
    #[serde(default)]
    role_stance: String,
    #[serde(default)]
    turn_seq: i64,
    #[serde(default)]
    anchor_kind: String,
    #[serde(default)]
    tok_idx: i64,
    #[serde(default)]
    channel: String,
    #[serde(default)]
    exit_code: Option<i32>,
    #[serde(default)]
    mutated: Option<bool>,
    #[serde(default)]
    bounced: bool,
    #[serde(default)]
    kv_tokens: i64,
    #[serde(default)]
    orient_entropy_nats: Option<f32>,
    #[serde(default)]
    opcode_margin_logits: Option<f32>,
    #[serde(default)]
    v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default)]
    h0_pass: Option<bool>,
    #[serde(default)]
    payload_preview: String,
    #[serde(default)]
    obs_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    actor_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    route_score_domain: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    emitted_token_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phenomenon_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repo_slug: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trajectory_role: Option<String>,
}

/// Scalar `D1` (`anchors.parquet`) metadata row matching `ANCHORS_ARROW_SCHEMA` (`scripts/inkling_lab/bundle_io.py`),
/// carrying positive domain types (`AnchorId`, `AnchorParent`, `D1ExperimentArm`, `D1AnchorKind`,
/// `ExoRoleStance`, `TokenOffset`, `ProcessExitState`, `WorkspaceMutationState`, `EpisodeH0Verdict`,
/// `RouteScoreDomain`, `TokenId`, `RepoSlug`, `TrajectoryRole`) in exact `1:1` bijection with Parquet columns.
#[derive(Debug, Clone, PartialEq)]
pub struct D1AnchorRecord {
    pub capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance>,
    pub anchor_id: AnchorId,
    pub parent_anchor_id: AnchorParent,
    pub run_id: String,
    pub task_id: String,
    pub arm: D1ExperimentArm,
    pub habitat: String,
    pub actor_id: String,
    pub role_stance: ExoRoleStance,
    pub turn_seq: u32,
    pub anchor_kind: D1AnchorKind,
    pub tok_idx: TokenOffset,
    pub channel: String,
    pub process_exit: ProcessExitState,
    pub tree_mutation: WorkspaceMutationState,
    pub episode_verdict: EpisodeH0Verdict,
    pub bounced: bool,
    pub kv_tokens: u32,
    pub orient_entropy_nats: Option<f32>,
    pub opcode_margin_logits: Option<f32>,
    pub v41_whitened_max_lag4_cos: Option<f32>,
    pub payload_preview: String,
    pub obs_preview: String,
    pub actor_path: Option<String>,
    pub route_score_domain: Option<RouteScoreDomain>,
    pub emitted_token_id: Option<TokenId>,
    pub phenomenon_tag: Option<String>,
    pub repo_slug: Option<RepoSlug>,
    pub trajectory_role: TrajectoryRole,
}

impl Default for D1AnchorRecord {
    fn default() -> Self {
        Self {
            capture_provenance: None,
            anchor_id: AnchorId::new(0),
            parent_anchor_id: AnchorParent::Root,
            run_id: String::new(),
            task_id: String::new(),
            arm: D1ExperimentArm::Stock,
            habitat: String::new(),
            actor_id: String::new(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 0,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
            tok_idx: TokenOffset::new(0),
            channel: "content_text".to_string(),
            process_exit: ProcessExitState::NotSubprocess,
            tree_mutation: WorkspaceMutationState::Unknown,
            episode_verdict: EpisodeH0Verdict::Pending,
            bounced: false,
            kv_tokens: 0,
            orient_entropy_nats: None,
            opcode_margin_logits: None,
            v41_whitened_max_lag4_cos: None,
            payload_preview: String::new(),
            obs_preview: String::new(),
            actor_path: None,
            route_score_domain: None,
            emitted_token_id: None,
            phenomenon_tag: None,
            repo_slug: None,
            trajectory_role: TrajectoryRole::PrimaryEpisode,
        }
    }
}

impl Serialize for D1AnchorRecord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = RawD1AnchorRecordWire {
            capture_provenance: self.capture_provenance.clone(),
            anchor_id: self.anchor_id.as_i64(),
            parent_anchor_id: self.parent_anchor_id.to_optional_i64(),
            run_id: self.run_id.clone(),
            task_id: self.task_id.clone(),
            arm: self.arm.as_str().to_string(),
            habitat: self.habitat.clone(),
            actor_id: self.actor_id.clone(),
            role_stance: self.role_stance.as_str().to_string(),
            turn_seq: i64::from(self.turn_seq),
            anchor_kind: self.anchor_kind.as_str().to_string(),
            tok_idx: i64::from(self.tok_idx.get()),
            channel: self.channel.clone(),
            exit_code: self.exit_code(),
            mutated: self.mutated(),
            bounced: self.bounced,
            kv_tokens: i64::from(self.kv_tokens),
            orient_entropy_nats: self.orient_entropy_nats,
            opcode_margin_logits: self.opcode_margin_logits,
            v41_whitened_max_lag4_cos: self.v41_whitened_max_lag4_cos,
            h0_pass: self.effective_h0_pass(),
            payload_preview: self.payload_preview.clone(),
            obs_preview: self.obs_preview.clone(),
            actor_path: self.actor_path.clone(),
            route_score_domain: self
                .route_score_domain
                .as_ref()
                .map(|d| serde_json::Value::String(d.to_wire_string())),
            emitted_token_id: self.emitted_token_id.map(|t| i64::from(t.get())),
            phenomenon_tag: self.phenomenon_tag.clone(),
            repo_slug: self.repo_slug.as_ref().map(|r| r.as_str().to_string()),
            trajectory_role: Some(self.trajectory_role.to_wire_string()),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for D1AnchorRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1AnchorRecordWire::deserialize(deserializer)?;
        let anchor_id = AnchorId::try_from(raw.anchor_id).map_err(serde::de::Error::custom)?;
        let parent_anchor_id =
            AnchorParent::from_optional_i64(raw.parent_anchor_id).map_err(serde::de::Error::custom)?;
        let arm = raw
            .arm
            .parse::<D1ExperimentArm>()
            .map_err(serde::de::Error::custom)?;
        let role_stance = if raw.role_stance.trim().is_empty() {
            ExoRoleStance::Implementer
        } else {
            ExoRoleStance::from_label(&raw.role_stance).ok_or_else(|| {
                serde::de::Error::custom(format!("invalid role_stance {:?}", raw.role_stance))
            })?
        };
        let turn_seq = u32::try_from(raw.turn_seq).map_err(|_| {
            serde::de::Error::custom(format!("turn_seq must be >= 0, got {}", raw.turn_seq))
        })?;
        let anchor_kind = if raw.anchor_kind.trim().is_empty() {
            D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink)
        } else {
            raw.anchor_kind
                .parse::<D1AnchorKind>()
                .map_err(serde::de::Error::custom)?
        };
        let tok_idx = TokenOffset::try_from(raw.tok_idx).map_err(serde::de::Error::custom)?;
        let kv_tokens = u32::try_from(raw.kv_tokens).map_err(|_| {
            serde::de::Error::custom(format!("kv_tokens must be >= 0, got {}", raw.kv_tokens))
        })?;
        for (fname, val) in [
            ("orient_entropy_nats", raw.orient_entropy_nats),
            ("opcode_margin_logits", raw.opcode_margin_logits),
            ("v41_whitened_max_lag4_cos", raw.v41_whitened_max_lag4_cos),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(serde::de::Error::custom(format!(
                        "non-finite {fname}={v} in D1AnchorRecord"
                    )));
                }
            }
        }
        let route_score_domain = match raw.route_score_domain {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) if s.trim().is_empty() => None,
            Some(val) => Some(
                serde_json::from_value::<RouteScoreDomain>(val)
                    .map_err(serde::de::Error::custom)?,
            ),
        };
        let emitted_token_id = match raw.emitted_token_id {
            Some(tid) => {
                let u = u32::try_from(tid).map_err(|_| {
                    serde::de::Error::custom(format!("invalid emitted_token_id {tid}"))
                })?;
                Some(TokenId::new(u))
            }
            None => None,
        };
        let repo_slug = match raw.repo_slug.filter(|s| !s.trim().is_empty()) {
            Some(rs) => Some(RepoSlug::try_new(rs).map_err(serde::de::Error::custom)?),
            None => None,
        };
        let trajectory_role = match raw.trajectory_role.filter(|s| !s.trim().is_empty()) {
            Some(tr) => tr
                .parse::<TrajectoryRole>()
                .map_err(serde::de::Error::custom)?,
            None => TrajectoryRole::PrimaryEpisode,
        };
        Ok(Self {
            capture_provenance: raw.capture_provenance,
            anchor_id,
            parent_anchor_id,
            run_id: raw.run_id,
            task_id: raw.task_id,
            arm,
            habitat: raw.habitat,
            actor_id: raw.actor_id,
            role_stance,
            turn_seq,
            anchor_kind,
            tok_idx,
            channel: if raw.channel.is_empty() {
                "content_text".to_string()
            } else {
                raw.channel
            },
            process_exit: ProcessExitState::from_optional_i32(raw.exit_code),
            tree_mutation: WorkspaceMutationState::from_optional_bool(raw.mutated),
            episode_verdict: EpisodeH0Verdict::from_optional_bool(raw.h0_pass),
            bounced: raw.bounced,
            kv_tokens,
            orient_entropy_nats: raw.orient_entropy_nats,
            opcode_margin_logits: raw.opcode_margin_logits,
            v41_whitened_max_lag4_cos: raw.v41_whitened_max_lag4_cos,
            payload_preview: raw.payload_preview,
            obs_preview: raw.obs_preview,
            actor_path: raw.actor_path.filter(|s| !s.is_empty()),
            route_score_domain,
            emitted_token_id,
            phenomenon_tag: raw.phenomenon_tag.filter(|s| !s.is_empty()),
            repo_slug,
            trajectory_role,
        })
    }
}

impl D1AnchorRecord {
    /// Causal turn origin recorded in `capture_provenance` (defaults to [`portia_core::exo::ExoTurnOrigin::Stock`]).
    #[inline]
    #[must_use]
    pub const fn turn_origin(&self) -> portia_core::exo::ExoTurnOrigin {
        match &self.capture_provenance {
            Some(prov) => prov.turn_origin,
            None => portia_core::exo::ExoTurnOrigin::Stock,
        }
    }

    /// Returns `true` iff Inkling autonomously selected the `ExoChannel` opcode on its own manifold
    /// (`Stock | DeflatedSibling | SeededThink`), and `false` for teacher-forced `GuidedReplay`.
    #[inline]
    #[must_use]
    pub const fn is_autonomous_coda(&self) -> bool {
        self.turn_origin().is_autonomous_coda()
    }

    /// Subprocess exit code (`None` when [`ProcessExitState::NotSubprocess`], such as `Edit`/`Read`).
    #[inline]
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.process_exit.to_optional_i32()
    }

    /// Tracked workspace mutation flag (`None` when [`WorkspaceMutationState::Unknown`]).
    #[inline]
    #[must_use]
    pub const fn mutated(&self) -> Option<bool> {
        self.tree_mutation.to_optional_bool()
    }

    /// Episode-level `H = 0` pass/fail verdict (`None` when [`EpisodeH0Verdict::Pending`]).
    #[inline]
    #[must_use]
    pub const fn effective_h0_pass(&self) -> Option<bool> {
        self.episode_verdict.to_optional_bool()
    }

    /// Update [`Self::episode_verdict`] from an optional boolean (`None` -> `Pending`).
    #[inline]
    pub fn set_h0_pass(&mut self, verdict: Option<bool>) {
        self.episode_verdict = EpisodeH0Verdict::from_optional_bool(verdict);
    }

    /// Map `(turn_seq, kv_tokens)` into the 4-bucket [`IsaDepthBucket`] (`>= 8,192` -> `BeyondLogScaleFloor`).
    #[must_use]
    pub fn depth_bucket(&self) -> IsaDepthBucket {
        let turn_1based = (self.turn_seq as usize) + 1;
        let kv = self.kv_tokens as usize;
        IsaDepthBucket::from_turn_and_kv_tokens(turn_1based, kv)
    }

    #[must_use]
    pub fn parsed_channel(&self) -> Option<ExoChannel> {
        let trimmed = self.channel.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("content_text")
            || trimmed.eq_ignore_ascii_case("invoke_tool_json")
        {
            return None;
        }
        ExoChannel::parse_flexible(trimmed)
    }

    #[must_use]
    pub const fn parsed_role_stance(&self) -> Option<ExoRoleStance> {
        Some(self.role_stance)
    }

    /// Canonical upstream [`RepoSlug`] for Leave-Repo-Out cross-validation (`M-2`), preferring
    /// explicit manifest `repo_slug` and falling back to [`RepoSlug::infer_from_task_id`] so
    /// hyphenated `DeepSWE` task IDs (`bandit-*`, `happy-dom-*`, `obsidian-linter-*`) group by repository.
    #[must_use]
    pub fn resolved_repo_slug(&self) -> RepoSlug {
        self.repo_slug
            .clone()
            .unwrap_or_else(|| RepoSlug::infer_from_task_id(&self.task_id))
    }
}

/// Map a `0..48` `Inkling-2-Mini` [`VisitStepIndex`] into a compilable `(LoopSiteCoord, FullStackSiteDisposition)`,
/// delegating loop unrolling strictly to [`RecurrentLoopTopology::INKLING_2_MINI_3PASS`] so physical
/// `LayerIndex` values (`0..24`) can never silently alias as `VisitStepIndex`.
pub fn d1_visit_step_to_site_and_disposition(
    visit_step: VisitStepIndex,
) -> Result<(LoopSiteCoord, FullStackSiteDisposition), InklingCompilerError> {
    let site = RecurrentLoopTopology::INKLING_2_MINI_3PASS
        .step_to_site(visit_step)
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "d1_visit_step_to_site_and_disposition",
            reason: format!(
                "visit_step={} is outside 0..48 INKLING_2_MINI_3PASS bounds",
                visit_step.get()
            ),
        })?;
    let layer = site.layer.get();
    if layer == 22 || layer == 23 {
        return Ok((site, FullStackSiteDisposition::Coda));
    }
    if (10..=17).contains(&layer) {
        let regime = if site.visit.get() == 2 {
            CorePassRegime::ReadoutP3
        } else {
            CorePassRegime::TelegraphP12
        };
        return Ok((site, FullStackSiteDisposition::Core(regime)));
    }
    Err(InklingCompilerError::InvalidSpec {
        context: "d1_visit_step_to_site_and_disposition",
        reason: format!(
            "visit_step={} maps to site {site}; full-stack obligations require Core L10..=17 or Coda L22..=23 (steps 46..=47)",
            visit_step.get()
        ),
    })
}

/// Options controlling [`compile_inkling_from_d1_bundle`].
#[derive(Debug, Clone, PartialEq)]
pub struct D1BundleCompileOptions {
    pub target_bank: CartridgeBank,
    pub target_visit_step: Option<usize>,
    pub dynamic_outlier_k: usize,
    pub target_logit_delta: f64,
    pub conformal_alpha: f64,
    pub compile_vocab_isa: bool,
    pub compile_role_obligations: bool,
    pub post_conv_calibrated: bool,
    pub allow_unverified_gate1: bool,
    pub capture_sha256: Option<String>,
}

impl Default for D1BundleCompileOptions {
    fn default() -> Self {
        Self {
            target_bank: CartridgeBank::OrientTrunk,
            target_visit_step: None,
            dynamic_outlier_k: 12,
            target_logit_delta: 0.5,
            conformal_alpha: DEFAULT_CONFORMAL_ALPHA,
            compile_vocab_isa: true,
            compile_role_obligations: false,
            post_conv_calibrated: true,
            allow_unverified_gate1: false,
            capture_sha256: None,
        }
    }
}

/// Provenance certificate distinguishing measured per-anchor `h_final` + `final_input` Coda
/// readouts from uncertified site-local analytical estimates (`B10`, `B13.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum D1ReadoutCertificate {
    MeasuredFinalReader {
        pos_h_final_count: usize,
        neg_h_final_count: usize,
        mean_final_input_alpha: f64,
        min_final_input_alpha: f64,
    },
    AnalyticalSiteEstimate {
        reason: String,
    },
    SiteResidualNoSkeleton,
}

impl D1ReadoutCertificate {
    #[must_use]
    pub const fn is_measured_final_reader(&self) -> bool {
        matches!(self, Self::MeasuredFinalReader { .. })
    }
}

/// Output of [`compile_inkling_from_d1_bundle`], carrying the compiled `WireSiteCartridgeManifestJson`
/// and all verification receipts (`ChannelSeparabilityReport`, `VocabIsaLgoCvReport`, Leave-Repo-Out
/// conformal CV with `conformal_passed_count` / `conformal_failed_count`, emitted-slot checks,
/// `D1ReadoutCertificate`, and `< 0.2s` CPU skeleton simulation).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledD1BundleOutput {
    pub manifest: WireSiteCartridgeManifestJson,
    pub slot_bundles: BTreeMap<String, CompiledInklingSlotBundle>,
    pub channel_separability: Option<ChannelSeparabilityReport>,
    pub vocab_isa_lgo_cv: Option<VocabIsaLgoCvReport>,
    pub conformal_reports: BTreeMap<String, ConformalRepoCvReport>,
    pub conformal_passed_count: usize,
    pub conformal_failed_count: usize,
    pub deployed_slots_passed_count: usize,
    pub deployed_slots_failed_count: usize,
    pub readout_certificate: D1ReadoutCertificate,
    pub gate1_certified: bool,
    pub skeleton_simulation: Option<SkeletonSimulationReport>,
    pub k_div_pairs_distilled: usize,
}
