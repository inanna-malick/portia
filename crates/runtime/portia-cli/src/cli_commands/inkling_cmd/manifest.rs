use super::*;
use crate::write_json_bytes_atomic;

#[derive(Debug, Clone, clap::Args)]
pub struct CompileManifestArgs {
    /// Serialized `InklingFullStackManifestSpec` JSON file (or a `lab-capture` bundle directory; mutually exclusive with `--bundle-dir`).
    #[arg(long, required_unless_present = "bundle_dir", conflicts_with = "bundle_dir")]
    spec_json: Option<PathBuf>,
    /// Optional `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`) compiled directly via `compile_inkling_from_d1_bundle`.
    #[arg(long, required_unless_present = "spec_json")]
    bundle_dir: Option<PathBuf>,
    /// Optional `inkling_skeleton.safetensors` path used for `ShortConv`, causal `BlockAttnRes` reader nullspace, `TopKRouter` competition, and `15`-token `vocab_patches`.
    #[arg(long)]
    skeleton_safetensors: Option<PathBuf>,
    /// Target sidecar bank wire key when compiling from a `lab-capture` bundle (defaults to `OrientTrunk`; `Base` rejected at CLI door).
    #[arg(long, default_value = "OrientTrunk")]
    target_bank: NonBaseCartridgeBank,
    /// Optional target `visit_step` (`0..48`) when compiling from a `lab-capture` bundle (defaults to `47` / `L23` when present).
    #[arg(long, value_parser = parse_inkling_visit_step)]
    target_visit_step: Option<VisitStepIndex>,
    /// Skip compiling `15`-token `Exo` `vocab_patches` when compiling from a `D1` bundle.
    #[arg(long, default_value_t = false)]
    no_vocab_isa: bool,
    /// Also compile `ExoRole:*` stance obligations when multiple role stances appear in a `D1` bundle.
    #[arg(long, default_value_t = false)]
    compile_role_obligations: bool,
    /// Explicit smoke-only override permitting unverified/failed Gate-1 Leave-Repo-Out conformal checks (`M-2`).
    #[arg(long, default_value_t = false)]
    allow_unverified_gate1: bool,
    #[arg(long)]
    out_json: PathBuf,
}

pub(super) fn compile_manifest(args: CompileManifestArgs) -> Result<()> {
    let CompileManifestArgs {
        spec_json,
        bundle_dir,
        skeleton_safetensors,
        target_bank,
        target_visit_step,
        no_vocab_isa,
        compile_role_obligations,
        allow_unverified_gate1,
        out_json,
    } = args;
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let input_source =
        InklingCompileInputSource::try_from_cli_flags("compile-manifest", spec_json, bundle_dir, true)?;

    match input_source {
        InklingCompileInputSource::D1BundleDir(bdir) => {
            let d1_out = run_inkling_compile_d1_bundle(
                &bdir,
                skeleton_safetensors.as_deref(),
                target_bank,
                target_visit_step,
                !no_vocab_isa,
                compile_role_obligations,
                allow_unverified_gate1,
            )?;
            if !allow_unverified_gate1
                && (!d1_out.gate1_certified
                    || d1_out.conformal_reports.is_empty()
                    || d1_out.conformal_failed_count > 0
                    || d1_out.conformal_passed_count < d1_out.slot_bundles.len()
                    || d1_out.deployed_slots_failed_count > 0)
            {
                bail!(
                "Gate-1 certification failed closed on {} (conformal_passed={}, conformal_failed={}, deployed_slots_failed={}, obligations={}, readout_measured={}); pass --allow-unverified-gate1 only for smoke tests",
                bdir.display(),
                d1_out.conformal_passed_count,
                d1_out.conformal_failed_count,
                d1_out.deployed_slots_failed_count,
                d1_out.slot_bundles.len(),
                d1_out.readout_certificate.is_measured_final_reader()
            );
            }
            let manifest_json = serde_json::to_string_pretty(&d1_out.manifest)?;
            let manifest_bytes = format!("{manifest_json}\n").into_bytes();
            let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
            write_json_bytes_atomic(&out_json, &manifest_bytes)?;
            let capture_sha256 = d1_out
                .manifest
                .header
                .as_ref()
                .and_then(|h| h.capture_sha256.clone());
            let emitted_slot_diagnostics: BTreeMap<String, Gate1SlotDiagnostics> = d1_out
                .slot_bundles
                .iter()
                .map(|(k, b)| (k.clone(), b.diagnostics.clone()))
                .collect();
            let bank_keys: Vec<String> = d1_out
                .manifest
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_json": out_json,
                    "manifest_sha256": manifest_sha256,
                    "certified_manifest_sha256": d1_out.gate1_certified.then_some(manifest_sha256),
                    "capture_sha256": capture_sha256,
                    "gate1_certified": d1_out.gate1_certified,
                    "readout_certificate": d1_out.readout_certificate,
                    "widened_slots": d1_out.manifest.widened_slots,
                    "banks": bank_keys,
                    "vocab_patches_count": d1_out.manifest.vocab_patches.len(),
                    "obligations_compiled": d1_out.slot_bundles.len(),
                    "k_div_pairs_distilled": d1_out.k_div_pairs_distilled,
                    "channel_separability": d1_out.channel_separability,
                    "vocab_isa_lgo_cv": d1_out.vocab_isa_lgo_cv,
                    "conformal_obligations_verified": d1_out.conformal_passed_count,
                    "conformal_passed_count": d1_out.conformal_passed_count,
                    "conformal_failed_count": d1_out.conformal_failed_count,
                    "deployed_slots_passed_count": d1_out.deployed_slots_passed_count,
                    "deployed_slots_failed_count": d1_out.deployed_slots_failed_count,
                    "emitted_slot_diagnostics": emitted_slot_diagnostics,
                    "conformal_reports": d1_out.conformal_reports,
                    "skeleton_simulation_passed": d1_out.skeleton_simulation.as_ref().map(|s| s.passed),
                }))?
            );
            Ok(())
        }
        InklingCompileInputSource::SpecJson(s_path) => {
            let raw = std::fs::read_to_string(&s_path)
                .with_context(|| format!("failed reading {}", s_path.display()))?;
            let spec_sha256 = hex::encode(Sha256::digest(raw.as_bytes()));
            let spec: InklingFullStackManifestSpec = serde_json::from_str(&raw).with_context(|| {
                format!(
                    "invalid InklingFullStackManifestSpec JSON in {}",
                    s_path.display()
                )
            })?;

            let mut obligations = Vec::with_capacity(spec.obligations.len());
            for ob in spec.obligations {
                let x_pos = StateMatrix::from_rows("inkling_cli::x_pos", &ob.x_pos_rows)?;
                let x_neg = StateMatrix::from_rows("inkling_cli::x_neg", &ob.x_neg_rows)?;
                let x_bg = StateMatrix::from_rows("inkling_cli::x_bg", &ob.x_bg_rows)?;
                let x_pos_other_passes = match ob.x_pos_other_passes_rows {
                    Some(ref rows) => Some(StateMatrix::from_rows("inkling_cli::x_pos_other_passes", rows)?),
                    None => None,
                };
                let pair_midpoints = match ob.pair_midpoints_rows {
                    Some(ref rows) => Some(StateMatrix::from_rows("inkling_cli::pair_midpoints", rows)?),
                    None => None,
                };
                obligations.push(InklingFullStackSiteObligation {
                    obligation_id: ob.obligation_id,
                    bank: ob.bank,
                    site: ob.site,
                    disposition: ob.disposition,
                    diode: ob.diode,
                    x_pos,
                    x_neg,
                    x_bg,
                    x_pos_other_passes,
                    pos_group_ids: ob.pos_group_ids,
                    neg_group_ids: ob.neg_group_ids,
                    bg_group_ids: ob.bg_group_ids,
                    pair_midpoints,
                    readout_w_down: ob.readout_w_down,
                    dynamic_outlier_k: ob.dynamic_outlier_k,
                    post_conv_calibrated: ob.post_conv_calibrated,
                });
            }

            let max_layers = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_physical_layers();
            let mut routers_map: BTreeMap<usize, (StateMatrix, Vec<f64>)> = BTreeMap::new();
            for (layer_idx, r_spec) in spec.routers_by_layer {
                if layer_idx.get() >= max_layers {
                    bail!(
                        "routers_by_layer layer {} out of range 0..{max_layers}",
                        layer_idx.get()
                    );
                }
                let rw = StateMatrix::from_rows("inkling_cli::router_weight", &r_spec.router_weight_rows)?;
                routers_map.insert(layer_idx.get(), (rw, r_spec.router_bias));
            }

            let mut recipe =
                InklingFullStackExoRecipe::new(spec.hidden_size, spec.moe_intermediate_size, obligations);
            recipe.model_id = spec.model_id;
            recipe.capture_sha256 = Some(spec_sha256.clone());
            recipe.allow_unverified_gate1 = allow_unverified_gate1;

            let routers_ref = (!routers_map.is_empty()).then_some(&routers_map);
            let compiled = compile_inkling_full_stack_exo_manifest(
            &recipe,
            spec.vocab_patches,
            routers_ref,
        )
        .with_context(|| {
            if !allow_unverified_gate1 {
                "compile_inkling_full_stack_exo_manifest failed Gate-1 / deployed-slot certification (pass --allow-unverified-gate1 only for smoke tests)"
            } else {
                "compile_inkling_full_stack_exo_manifest failed"
            }
        })?;

            let mut conformal_reports: BTreeMap<String, ConformalRepoCvReport> = BTreeMap::new();
            for ob in &recipe.obligations {
                if let (Some(ref p_repos), Some(ref n_repos), Some(ref b_repos)) =
                    (&ob.pos_group_ids, &ob.neg_group_ids, &ob.bg_group_ids)
                {
                    let (xn_cv, n_repos_cv) = if let (Some(_), Some(ref x_other)) =
                        (ob.disposition.pass_filter(ob.site), &ob.x_pos_other_passes)
                    {
                        if !p_repos.is_empty() && x_other.nrows().is_multiple_of(p_repos.len()) {
                            let merged_xn = StateMatrix::vstack(
                                "inkling_cli::xn_with_other_passes",
                                &[&ob.x_neg, x_other],
                            )?;
                            let mut merged_nr = n_repos.clone();
                            for _ in 0..(x_other.nrows() / p_repos.len()) {
                                merged_nr.extend_from_slice(p_repos);
                            }
                            (merged_xn, merged_nr)
                        } else {
                            (ob.x_neg.clone(), n_repos.clone())
                        }
                    } else {
                        (ob.x_neg.clone(), n_repos.clone())
                    };

                    let mut all_repos: Vec<usize> = p_repos
                        .iter()
                        .chain(n_repos_cv.iter())
                        .chain(b_repos.iter())
                        .copied()
                        .collect();
                    all_repos.sort_unstable();
                    all_repos.dedup();
                    let can_cv = all_repos.len() >= 2
                        && p_repos.len() == ob.x_pos.nrows()
                        && n_repos_cv.len() == xn_cv.nrows()
                        && b_repos.len() == ob.x_bg.nrows()
                        && all_repos.iter().all(|&r| {
                            p_repos.iter().any(|&p| p != r)
                                && n_repos_cv.iter().any(|&n| n != r)
                                && b_repos.iter().any(|&b| b != r)
                        });
                    let bg_aliased = (0..ob.x_bg.nrows()).any(|bi| {
                        let bv = ob.x_bg.row(bi);
                        (0..ob.x_pos.nrows()).any(|pi| {
                            ob.x_pos
                                .row(pi)
                                .iter()
                                .zip(bv)
                                .all(|(a, b)| (a - b).abs() <= 1e-9)
                        }) || (0..xn_cv.nrows())
                            .any(|ni| xn_cv.row(ni).iter().zip(bv).all(|(a, b)| (a - b).abs() <= 1e-9))
                    });
                    if can_cv && !bg_aliased {
                        let pm_opt = ob
                            .pair_midpoints
                            .as_ref()
                            .filter(|pm| pm.nrows() == p_repos.len() && p_repos == n_repos);
                        let pm_repos_opt = pm_opt.map(|_| p_repos.as_slice());
                        let rep = evaluate_conformal_diode_repo_cv_with_midpoints(
                            &ob.x_pos,
                            p_repos,
                            &xn_cv,
                            &n_repos_cv,
                            &ob.x_bg,
                            b_repos,
                            pm_opt,
                            pm_repos_opt,
                            &ob.diode,
                            DEFAULT_CONFORMAL_ALPHA,
                        )?;
                        conformal_reports.insert(ob.obligation_id.clone(), rep);
                    }
                }
            }

            let conformal_passed_count = conformal_reports
                .values()
                .filter(|r| r.gate1_conformal_passed)
                .count();
            let conformal_failed_count = compiled.slot_bundles.len().saturating_sub(conformal_passed_count);
            let deployed_slots_passed_count = compiled
                .slot_bundles
                .values()
                .filter(|b| b.diagnostics.deployed_slot_passed && b.diagnostics.gate1_passed)
                .count();
            let deployed_slots_failed_count = compiled
                .slot_bundles
                .len()
                .saturating_sub(deployed_slots_passed_count);

            if !allow_unverified_gate1
                && (conformal_reports.is_empty()
                    || conformal_failed_count > 0
                    || conformal_passed_count < compiled.slot_bundles.len()
                    || deployed_slots_failed_count > 0)
            {
                bail!(
                "Gate-1 conformal & deployed-slot verification failed closed on {} (conformal_passed={}, conformal_failed={}, deployed_slots_failed={}, obligations={}); pass --allow-unverified-gate1 only for smoke tests",
                s_path.display(),
                conformal_passed_count,
                conformal_failed_count,
                deployed_slots_failed_count,
                compiled.slot_bundles.len()
            );
            }

            let manifest_json = serde_json::to_string_pretty(&compiled.manifest)?;
            let manifest_bytes = format!("{manifest_json}\n").into_bytes();
            let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
            write_json_bytes_atomic(&out_json, &manifest_bytes)?;

            let gate1_certified = !allow_unverified_gate1
                && conformal_failed_count == 0
                && conformal_passed_count == compiled.slot_bundles.len()
                && deployed_slots_failed_count == 0;
            let emitted_slot_diagnostics: BTreeMap<String, Gate1SlotDiagnostics> = compiled
                .slot_bundles
                .iter()
                .map(|(k, b)| (k.clone(), b.diagnostics.clone()))
                .collect();

            let bank_keys: Vec<String> = compiled
                .manifest
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_json": out_json,
                    "manifest_sha256": manifest_sha256,
                    "certified_manifest_sha256": gate1_certified.then_some(manifest_sha256),
                    "capture_sha256": spec_sha256,
                    "gate1_certified": gate1_certified,
                    "widened_slots": compiled.manifest.widened_slots,
                    "banks": bank_keys,
                    "vocab_patches_count": compiled.manifest.vocab_patches.len(),
                    "obligations_compiled": compiled.slot_bundles.len(),
                    "conformal_obligations_verified": conformal_passed_count,
                    "conformal_passed_count": conformal_passed_count,
                    "conformal_failed_count": conformal_failed_count,
                    "deployed_slots_passed_count": deployed_slots_passed_count,
                    "deployed_slots_failed_count": deployed_slots_failed_count,
                    "emitted_slot_diagnostics": emitted_slot_diagnostics,
                    "conformal_reports": conformal_reports,
                }))?
            );
            Ok(())
        }
    }
}
