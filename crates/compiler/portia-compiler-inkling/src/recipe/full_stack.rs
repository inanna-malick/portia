use super::*;

/// Locate the first diverging token index `k_div = first_diff(tokens_pass, tokens_fail)` (`Spec 02 §5.1`).
///
/// Returns `None` if and only if `tokens_pass == tokens_fail`.
#[must_use]
pub fn first_token_divergence(tokens_pass: &[u32], tokens_fail: &[u32]) -> Option<usize> {
    tokens_pass
        .iter()
        .zip(tokens_fail.iter())
        .position(|(a, b)| a != b)
        .or_else(|| {
            (tokens_pass.len() != tokens_fail.len()).then_some(tokens_pass.len().min(tokens_fail.len()))
        })
}

/// One `ΔPrefix == 0` counterfactual `(Pass, Fail)` sibling rollout pair for `k_div` distillation.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualSiblingPair {
    pub tokens_pass: Vec<u32>,
    pub tokens_fail: Vec<u32>,
    pub states_pass: StateMatrix,
    pub states_fail: StateMatrix,
    pub repo_group_id: usize,
}

/// Counterfactual distillation tensors partitioned cleanly at `k_div = first_token_divergence`:
/// - `pre_divergence_cursors`: commitment cursor states `k = k_div - 1` (`k <= k_div - 1` readiness).
/// - `pre_divergence_prefix`: all pre-divergence prefix states `0..k_div` (`None` when all `k_div == 0`).
/// - `post_divergence_pass`: `k >= k_div` passing states (`0` shared `Δh == 0` opener tokens!).
/// - `post_divergence_fail`: `k >= k_div` failing sibling states.
/// - `pair_midpoints`: per-pair `0.5 * (mean(pass[k_div..]) + mean(fail[k_div..]))` Fisher midpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualDistillationSplit {
    pub k_divs: Vec<usize>,
    pub pre_divergence_cursors: Option<StateMatrix>,
    pub pre_divergence_cursor_repo_ids: Vec<usize>,
    pub pre_divergence_prefix: Option<StateMatrix>,
    pub post_divergence_pass: StateMatrix,
    pub post_divergence_fail: StateMatrix,
    pub post_pass_repo_ids: Vec<usize>,
    pub post_fail_repo_ids: Vec<usize>,
    pub pair_midpoints: StateMatrix,
}

/// Partition `ΔPrefix == 0` counterfactual `(Pass, Fail)` sibling rollouts at `k_div = first_diff(tokens_pass, tokens_fail)`,
/// strictly excluding shared `k < k_div` (`Δh == 0`) opener tokens from `post_divergence_{pass,fail}` (`Spec 02 §5.1`).
pub fn distill_counterfactual_siblings_at_k_div(
    pairs: &[CounterfactualSiblingPair],
) -> Result<CounterfactualDistillationSplit, InklingCompilerError> {
    let Some(first) = pairs.first() else {
        return Err(InklingCompilerError::EmptyInput {
            context: "distill_counterfactual_siblings_at_k_div",
        });
    };
    let d = first.states_pass.hidden_dim();
    let mut k_divs = Vec::with_capacity(pairs.len());
    let mut cursor_rows = Vec::new();
    let mut cursor_repos = Vec::new();
    let mut prefix_blocks = Vec::new();
    let mut pass_post_blocks = Vec::with_capacity(pairs.len());
    let mut fail_post_blocks = Vec::with_capacity(pairs.len());
    let mut post_pass_repo_ids = Vec::new();
    let mut post_fail_repo_ids = Vec::new();
    let mut midpoint_data = Vec::with_capacity(pairs.len() * d);

    for (idx, p) in pairs.iter().enumerate() {
        if p.states_pass.hidden_dim() != d || p.states_fail.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "distill_counterfactual_siblings_at_k_div::hidden_dim",
                expected: d,
                actual: p.states_pass.hidden_dim().min(p.states_fail.hidden_dim()),
            });
        }
        if p.tokens_pass.len() != p.states_pass.nrows()
            || p.tokens_fail.len() != p.states_fail.nrows()
        {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "distill_counterfactual_siblings_at_k_div::token_len",
                expected: p.tokens_pass.len() + p.tokens_fail.len(),
                actual: p.states_pass.nrows() + p.states_fail.nrows(),
            });
        }
        let Some(k_div) = first_token_divergence(&p.tokens_pass, &p.tokens_fail) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "distill_counterfactual_siblings_at_k_div",
                reason: format!("pair {idx} has identical tokens_pass and tokens_fail (no divergence)"),
            });
        };
        if k_div >= p.states_pass.nrows() || k_div >= p.states_fail.nrows() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "distill_counterfactual_siblings_at_k_div",
                reason: format!(
                    "pair {idx} k_div={k_div} leaves an empty post-divergence suffix (pass={}, fail={})",
                    p.states_pass.nrows(),
                    p.states_fail.nrows()
                ),
            });
        }
        k_divs.push(k_div);

        if let Some(cursor_k) = k_div.checked_sub(1) {
            cursor_rows.extend_from_slice(p.states_pass.row(cursor_k));
            cursor_repos.push(p.repo_group_id);
            let pre_idx: Vec<usize> = (0..k_div).collect();
            prefix_blocks.push(slice_rows(
                &p.states_pass,
                &pre_idx,
                "k_div_pre_prefix",
            )?);
        }

        let pass_idx: Vec<usize> = (k_div..p.states_pass.nrows()).collect();
        let fail_idx: Vec<usize> = (k_div..p.states_fail.nrows()).collect();
        let pass_post = slice_rows(&p.states_pass, &pass_idx, "k_div_post_pass")?;
        let fail_post = slice_rows(&p.states_fail, &fail_idx, "k_div_post_fail")?;
        let mu_p = pass_post.mean_row();
        let mu_f = fail_post.mean_row();
        for (&mp, &mf) in mu_p.iter().zip(&mu_f) {
            midpoint_data.push(0.5 * (mp + mf));
        }
        post_pass_repo_ids.extend(std::iter::repeat_n(p.repo_group_id, pass_post.nrows()));
        post_fail_repo_ids.extend(std::iter::repeat_n(p.repo_group_id, fail_post.nrows()));
        pass_post_blocks.push(pass_post);
        fail_post_blocks.push(fail_post);
    }

    let pre_divergence_cursors = if cursor_repos.is_empty() {
        None
    } else {
        Some(StateMatrix::try_new(
            "k_div_pre_cursors",
            cursor_repos.len(),
            d,
            cursor_rows,
        )?)
    };
    let pre_divergence_prefix = if prefix_blocks.is_empty() {
        None
    } else {
        let refs: Vec<&StateMatrix> = prefix_blocks.iter().collect();
        Some(StateMatrix::vstack("k_div_pre_all", &refs)?)
    };
    let pass_refs: Vec<&StateMatrix> = pass_post_blocks.iter().collect();
    let fail_refs: Vec<&StateMatrix> = fail_post_blocks.iter().collect();
    let post_divergence_pass = StateMatrix::vstack("k_div_post_pass_all", &pass_refs)?;
    let post_divergence_fail = StateMatrix::vstack("k_div_post_fail_all", &fail_refs)?;
    let pair_midpoints =
        StateMatrix::try_new("k_div_pair_midpoints", pairs.len(), d, midpoint_data)?;

    Ok(CounterfactualDistillationSplit {
        k_divs,
        pre_divergence_cursors,
        pre_divergence_cursor_repo_ids: cursor_repos,
        pre_divergence_prefix,
        post_divergence_pass,
        post_divergence_fail,
        post_pass_repo_ids,
        post_fail_repo_ids,
        pair_midpoints,
    })
}

/// One site-scoped (`LoopSiteCoord`) slot obligation for [`compile_inkling_full_stack_exo_manifest`].
#[derive(Debug, Clone, PartialEq)]
pub struct InklingFullStackSiteObligation {
    pub obligation_id: String,
    pub bank: CartridgeBank,
    pub site: LoopSiteCoord,
    pub disposition: FullStackSiteDisposition,
    pub diode: DiodeTargets,
    pub x_pos: StateMatrix,
    pub x_neg: StateMatrix,
    pub x_bg: StateMatrix,
    pub x_pos_other_passes: Option<StateMatrix>,
    pub pos_group_ids: Option<Vec<usize>>,
    pub neg_group_ids: Option<Vec<usize>>,
    pub bg_group_ids: Option<Vec<usize>>,
    pub pair_midpoints: Option<StateMatrix>,
    pub readout_w_down: Vec<f64>,
    pub dynamic_outlier_k: Option<usize>,
    pub post_conv_calibrated: bool,
}

impl InklingFullStackSiteObligation {
    /// Build a Tier-1 `ExoRole:<stance>` Core (`L10..17` `[1,1,0]` or `[0,0,1]`) or Coda (`L22/L23`) obligation.
    #[allow(clippy::too_many_arguments)]
    pub fn role_slot(
        stance: ExoRoleStance,
        site: LoopSiteCoord,
        disposition: FullStackSiteDisposition,
        x_pos: StateMatrix,
        x_neg: StateMatrix,
        x_bg: StateMatrix,
        x_pos_other_passes: Option<StateMatrix>,
        pos_group_ids: Option<Vec<usize>>,
        readout_w_down: Vec<f64>,
        dynamic_outlier_k: Option<usize>,
        post_conv_calibrated: bool,
    ) -> Self {
        Self {
            obligation_id: format!("role_{}_{}", stance.as_str(), site.to_wire_key().replace('@', "_p")),
            bank: CartridgeBank::ExoRole(stance),
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg,
            x_pos_other_passes,
            pos_group_ids,
            neg_group_ids: None,
            bg_group_ids: None,
            pair_midpoints: None,
            readout_w_down,
            dynamic_outlier_k,
            post_conv_calibrated,
        }
    }

    /// Build Tier-2 (`OrientTrunk` `cot_end_handoff` readiness `k <= k_div - 1` + `ExoPayload:<op>`
    /// post-divergence `k >= k_div` unimodal spherical sub-cone `min_internal_cos >= 0.92`) obligations
    /// directly from `ΔPrefix == 0` counterfactual sibling pairs!
    #[allow(clippy::too_many_arguments)]
    pub fn tier2_from_counterfactual_pairs(
        channel: ExoChannel,
        pairs: &[CounterfactualSiblingPair],
        payload_site: LoopSiteCoord,
        payload_disposition: FullStackSiteDisposition,
        payload_w_down: Vec<f64>,
        x_bg_payload: StateMatrix,
        cot_end_handoff_spec: Option<(
            LoopSiteCoord,
            FullStackSiteDisposition,
            StateMatrix,
            StateMatrix,
            Vec<f64>,
        )>,
        exo_plan_spec: Option<(
            LoopSiteCoord,
            FullStackSiteDisposition,
            StateMatrix,
            StateMatrix,
            Vec<f64>,
        )>,
        dynamic_outlier_k: Option<usize>,
        post_conv_calibrated: bool,
    ) -> Result<Vec<Self>, InklingCompilerError> {
        let split = distill_counterfactual_siblings_at_k_div(pairs)?;
        let mut diode_payload = DiodeTargets::default();
        if diode_payload.min_internal_cos < 0.92 {
            diode_payload.min_internal_cos = 0.92;
        }
        let mut out = Vec::new();

        if let Some((orient_site, orient_disp, x_neg_orient, x_bg_orient, w_down_orient)) =
            cot_end_handoff_spec
        {
            let Some(pre_cursors) = split.pre_divergence_cursors.clone() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "tier2_from_counterfactual_pairs::cot_end_handoff",
                    reason: "cot_end_handoff requires k_div >= 1 pre-divergence cursors".to_string(),
                });
            };
            out.push(Self {
                obligation_id: format!("orient_cot_end_handoff_{}", channel.as_str()),
                bank: CartridgeBank::OrientTrunk,
                site: orient_site,
                disposition: orient_disp,
                diode: diode_payload.clone(),
                x_pos: pre_cursors,
                x_neg: x_neg_orient,
                x_bg: x_bg_orient,
                x_pos_other_passes: None,
                pos_group_ids: Some(split.pre_divergence_cursor_repo_ids.clone()),
                neg_group_ids: None,
                bg_group_ids: None,
                pair_midpoints: None,
                readout_w_down: w_down_orient,
                dynamic_outlier_k,
                post_conv_calibrated,
            });
        }

        if let Some((plan_site, plan_disp, x_neg_plan, x_bg_plan, w_down_plan)) = exo_plan_spec {
            let Some(plan_pos) = split.pre_divergence_cursors.clone() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "tier2_from_counterfactual_pairs::exo_plan",
                    reason: "exo_plan requires k_div >= 1 pre-divergence cursors (refusing post_divergence_pass leakage)".to_string(),
                });
            };
            let plan_groups = split.pre_divergence_cursor_repo_ids.clone();
            out.push(Self {
                obligation_id: format!("exo_plan_{}", channel.as_str()),
                bank: CartridgeBank::ExoPlan(channel),
                site: plan_site,
                disposition: plan_disp,
                diode: diode_payload.clone(),
                x_pos: plan_pos,
                x_neg: x_neg_plan,
                x_bg: x_bg_plan,
                x_pos_other_passes: None,
                pos_group_ids: Some(plan_groups),
                neg_group_ids: None,
                bg_group_ids: None,
                pair_midpoints: None,
                readout_w_down: w_down_plan,
                dynamic_outlier_k,
                post_conv_calibrated,
            });
        }

        out.push(Self {
            obligation_id: format!("exo_payload_{}", channel.as_str()),
            bank: CartridgeBank::ExoPayload(channel),
            site: payload_site,
            disposition: payload_disposition,
            diode: diode_payload,
            x_pos: split.post_divergence_pass,
            x_neg: split.post_divergence_fail,
            x_bg: x_bg_payload,
            x_pos_other_passes: None,
            pos_group_ids: Some(split.post_pass_repo_ids),
            neg_group_ids: Some(split.post_fail_repo_ids),
            bg_group_ids: None,
            pair_midpoints: Some(split.pair_midpoints),
            readout_w_down: payload_w_down,
            dynamic_outlier_k,
            post_conv_calibrated,
        });

        Ok(out)
    }

    pub fn validate(&self, hidden_size: usize) -> Result<(), InklingCompilerError> {
        if matches!(self.bank, CartridgeBank::Base) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingFullStackSiteObligation::validate",
                reason: "CartridgeBank::Base cannot mount dynamic sidecar obligations".to_string(),
            });
        }
        self.disposition.validate_site(self.site)?;
        self.diode.verify()?;
        if self.x_pos.hidden_dim() != hidden_size
            || self.x_neg.hidden_dim() != hidden_size
            || self.x_bg.hidden_dim() != hidden_size
            || self.readout_w_down.len() != hidden_size
        {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "InklingFullStackSiteObligation::validate",
                expected: hidden_size,
                actual: self
                    .x_pos
                    .hidden_dim()
                    .min(self.x_neg.hidden_dim())
                    .min(self.x_bg.hidden_dim())
                    .min(self.readout_w_down.len()),
            });
        }
        if let Some(ref pg) = self.pos_group_ids {
            if pg.len() != self.x_pos.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::pos_group_ids",
                    expected: self.x_pos.nrows(),
                    actual: pg.len(),
                });
            }
        }
        if let Some(ref ng) = self.neg_group_ids {
            if ng.len() != self.x_neg.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::neg_group_ids",
                    expected: self.x_neg.nrows(),
                    actual: ng.len(),
                });
            }
        }
        if let Some(ref bg_g) = self.bg_group_ids {
            if bg_g.len() != self.x_bg.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingFullStackSiteObligation::bg_group_ids",
                    expected: self.x_bg.nrows(),
                    actual: bg_g.len(),
                });
            }
        }
        if let Some(k) = self.dynamic_outlier_k {
            if !(8..=16).contains(&k) && k > hidden_size {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingFullStackSiteObligation::dynamic_outlier_k",
                    reason: format!("dynamic_outlier_k ({k}) must be in 1..={hidden_size}"),
                });
            }
        }
        Ok(())
    }
}

/// Full-stack Two-Tier (`ExoRole:<stance>` `L10..17` `[1,1,0]/[0,0,1]` Core + `L22/L23` Coda +
/// `OrientTrunk` `cot_end_handoff` + `ExoPlan:<op>` + `ExoPayload:<op>`) recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingFullStackExoRecipe {
    pub model_id: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub obligations: Vec<InklingFullStackSiteObligation>,
    pub capture_sha256: Option<String>,
    pub allow_unverified_gate1: bool,
}

impl InklingFullStackExoRecipe {
    #[must_use]
    pub fn new(
        hidden_size: usize,
        moe_intermediate_size: usize,
        obligations: Vec<InklingFullStackSiteObligation>,
    ) -> Self {
        Self {
            model_id: INKLING_2_MINI_MODEL_ID.to_string(),
            hidden_size,
            moe_intermediate_size,
            obligations,
            capture_sha256: None,
            allow_unverified_gate1: false,
        }
    }
}

/// Compiled site-aware full-stack `Exo` cartridge (`WireSiteCartridgeManifestJson`) and per-obligation diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInklingFullStackManifest {
    pub manifest: WireSiteCartridgeManifestJson,
    pub slot_bundles: BTreeMap<String, CompiledInklingSlotBundle>,
}

/// Compile `InklingFullStackExoRecipe` into a validated `WireSiteCartridgeManifestJson` (`Spec 02 §5`):
/// - **Tier 1 (`ExoRole:{coordinator, spec_tester, implementer, reviewer}`):** `L10..17` Core slots
///   bifurcated into Pass 1–2 Telegraph (`[1.0, 1.0, 0.0]`) and Pass-3 Readout (`[0.0, 0.0, 1.0]`) + `L22/L23` Coda slots.
/// - **Tier 2 (`OrientTrunk` `cot_end_handoff` + `ExoPlan:<op>` + `ExoPayload:<op>`):** `k_div`-split
///   pre-divergence readiness (`k <= k_div - 1`) and post-divergence unimodal spherical sub-cone (`min_internal_cos >= 0.92`)
///   `SoftcappedSwiGLU` Zener diodes (`[-0.270, +4.0]`).
pub fn compile_inkling_full_stack_exo_manifest(
    recipe: &InklingFullStackExoRecipe,
    vocab_patches: Vec<WireVocabChannelPatchJson>,
    routers_by_layer: Option<&BTreeMap<usize, (StateMatrix, Vec<f64>)>>,
) -> Result<CompiledInklingFullStackManifest, InklingCompilerError> {
    if recipe.hidden_size == 0 || recipe.moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_full_stack_exo_manifest",
            reason: "hidden_size and moe_intermediate_size must be > 0".to_string(),
        });
    }
    if vocab_patches.is_empty() && recipe.obligations.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_full_stack_exo_manifest",
            reason: "recipe must carry non-empty vocab_patches or obligations".to_string(),
        });
    }

    let d = recipe.hidden_size;
    let mut banks: BTreeMap<WireBankKey, SiteMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();
    let mut next_rel_slot_by_bank_site: BTreeMap<(WireBankKey, LoopSiteCoord), usize> =
        BTreeMap::new();
    let mut max_widened_slots = 0usize;
    let mut slot_bundles = BTreeMap::new();

    for ob in &recipe.obligations {
        ob.validate(d)?;
        if slot_bundles.contains_key(&ob.obligation_id) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest",
                reason: format!("duplicate obligation_id {:?}", ob.obligation_id),
            });
        }

        let mut guarded_w_down = ob.readout_w_down.clone();
        let outlier_coords = match ob.dynamic_outlier_k {
            Some(k) => merge_outlier_coords_with_empirical(&ob.x_pos, k.clamp(1, d))?,
            None => EMPIRICAL_OUTLIER_COORDS
                .into_iter()
                .filter(|&c| c < d)
                .collect(),
        };
        for c in outlier_coords {
            guarded_w_down[c] = 0.0;
        }
        let wd_norm_sq: f64 = guarded_w_down.iter().map(|v| v * v).sum();
        if wd_norm_sq <= 1e-24 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_full_stack_exo_manifest::guarded_w_down",
                reason: format!(
                    "obligation {:?} readout_w_down vanished after dynamic outlier guard",
                    ob.obligation_id
                ),
            });
        }

        let layer_router = routers_by_layer.and_then(|rm| rm.get(&ob.site.layer.get()));
        let (brw, brb) = match layer_router {
            Some((rw, rb)) => (Some(rw), Some(rb.as_slice())),
            None => (None, None),
        };

        let bundle = compile_inkling_zener_diode_slot(
            &ob.obligation_id,
            ob.site.layer,
            ob.bank,
            ob.disposition.pass_filter(ob.site),
            &ob.diode,
            &ob.x_pos,
            &ob.x_neg,
            &ob.x_bg,
            &guarded_w_down,
            ob.x_pos_other_passes.as_ref(),
            ob.pos_group_ids.as_deref(),
            ob.neg_group_ids.as_deref(),
            ob.bg_group_ids.as_deref(),
            ob.pair_midpoints.as_ref(),
            brw,
            brb,
            ob.post_conv_calibrated,
        )?;

        if !recipe.allow_unverified_gate1
            && (!bundle.diagnostics.deployed_slot_passed || !bundle.diagnostics.gate1_passed)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest::deployed_slot_gate",
                reason: format!(
                    "obligation {:?} failed deployed-slot / Gate-1 certification (deployed_slot_passed={}, gate1_passed={}, min_pos_gate={:.4}, cv_min_pos_gate={:.4}, max_neg_gate={:.4}, max_bg_abs_act={:.4e}, cv_max_bg_abs_act={:.4e}); refusing to insert uncertified slot entry",
                    ob.obligation_id,
                    bundle.diagnostics.deployed_slot_passed,
                    bundle.diagnostics.gate1_passed,
                    bundle.diagnostics.min_pos_gate,
                    bundle.diagnostics.cv_min_pos_gate,
                    bundle.diagnostics.max_neg_gate,
                    bundle.diagnostics.max_bg_abs_act,
                    bundle.diagnostics.cv_max_bg_abs_act,
                ),
            });
        }

        let bank_key = WireBankKey(ob.bank);
        let rel_lo = *next_rel_slot_by_bank_site
            .get(&(bank_key, ob.site))
            .unwrap_or(&0);
        let span = bundle.slots.len();
        let rel_hi = rel_lo + span;
        if rel_hi > MAX_WIDENED_SLOTS {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_full_stack_exo_manifest",
                reason: format!(
                    "site {} in bank {} exceeded MAX_WIDENED_SLOTS ({MAX_WIDENED_SLOTS})",
                    ob.site, ob.bank
                ),
            });
        }
        next_rel_slot_by_bank_site.insert((bank_key, ob.site), rel_hi);
        max_widened_slots = max_widened_slots.max(rel_hi);

        let entry = bundle_to_wire_slot_entry(
            &bundle,
            d,
            recipe.moe_intermediate_size + rel_lo,
            ob.post_conv_calibrated,
            ob.disposition.pass_scale(),
        );

        banks
            .entry(bank_key)
            .or_default()
            .entry(ob.site)
            .or_default()
            .push(entry);
        slot_bundles.insert(ob.obligation_id.clone(), bundle);
    }

    let softcapped_swiglu = (!banks.is_empty()).then(WireSoftcapSpec::default);
    let manifest = WireSiteCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: recipe.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: recipe.capture_sha256.clone(),
        }),
        model_id: Some(recipe.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        pin_intents: Vec::new(),
        native_slot_replacements: Vec::new(),
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: recipe.moe_intermediate_size,
        widened_slots: max_widened_slots,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches,
        softcapped_swiglu,
        bank_release: None,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
    };
    manifest.verify_schema_integrity()?;

    Ok(CompiledInklingFullStackManifest {
        manifest,
        slot_bundles,
    })
}
