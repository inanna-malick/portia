use super::*;

#[test]
fn test_a_hub_id_wsm_harvest_resolved_snapshot_cross_subdir_and_pre_decision_purity() {
    let tmp = tempfile::tempdir().expect("create harvest test tempdir");

    // Temp checkpoint directory name deliberately omits `"qwen"` / `"0.6b"` so resolution relies
    // on handshake `resolved_model_path` + `ckpt_dir/config.json` and `ckpt_dir/model.safetensors`.
    let ckpt_dir = tmp.path().join("local_hub_snapshot_7f3a9c");
    CHECKPOINT.write(&ckpt_dir, Some(&NON_UNIT_NORM_WEIGHTS));

    let expected_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("Qwen/Qwen3-0.6B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute_snapshot_compatibility_key on local snapshot");

    let mock_py = tmp.path().join("mock_harvest_worker.py");
    write_mock_harvest_worker_py(&mock_py);

    let seed = 20_261_126_u64;
    let roots = 4_usize;
    let lookup_path = tmp.path().join("twin_lookup.json");
    fs::write(
        &lookup_path,
        serde_json::to_vec(&harvest_fixture::twin_prompt_lookup(
            &ckpt_dir, seed, roots,
            &[CategoryPartition::CalibrationFit, CategoryPartition::InternalDev], Some(CHECKPOINT.model),
        ))
            .expect("serialize twin lookup"),
    )
    .expect("write twin_lookup.json");

    // `[witness 1]` Mixed `k_div = 1` (Root 0, `pre_distinct == true`) + `k_div = 0` (Root 2,
    // `pre_a == pre_b` while `post_divergence_*_mean` has sentinel `dim 7 = ±88.5`), invoked with
    // Hub ID `--model Qwen/Qwen3-0.6B-Base` and CWD-relative cross-subdir outputs
    // `sub_a/spec.json` vs `sub_b/sc.safetensors`.
    let work_mixed = tmp.path().join("cwd_mixed");
    fs::create_dir_all(&work_mixed).expect("create cwd_mixed");

    let out_mixed = Command::new(portia_lab_bin())
        .current_dir(&work_mixed)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "mixed_kdiv1_and_kdiv0")
        .args([

            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "4",
            "--guard-roots",
            "4",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "sub_a/spec.json",
            "--out-sidecar-safetensors",
            "sub_b/sc.safetensors",
        ])
        .output()
        .expect("spawn portia-lab wsm harvest (mixed)");
    assert!(
        out_mixed.status.success(),
        "Hub-ID wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out_mixed.status,
        String::from_utf8_lossy(&out_mixed.stdout),
        String::from_utf8_lossy(&out_mixed.stderr),
    );

    let spec_path = work_mixed.join("sub_a/spec.json");
    let sc_path = work_mixed.join("sub_b/sc.safetensors");
    assert!(spec_path.is_file(), "missing {}", spec_path.display());
    assert!(sc_path.is_file(), "missing {}", sc_path.display());

    let parsed_spec: CategoryV2CompileInputSpec =
        serde_json::from_str(&fs::read_to_string(&spec_path).expect("read sub_a/spec.json"))
            .expect("parse CategoryV2CompileInputSpec");
    let topo = parsed_spec
        .plan
        .lowered()
        .topology
        .as_ref()
        .expect("harvested spec must carry PlanTopologyWitness");

    // 1. `checkpoint_compatibility` must match `compute_snapshot_compatibility_key(&ckpt_dir, ...)`
    //    (NOT the all-zeros Hub-ID fallback!).
    assert_eq!(
        topo.compatibility, expected_compat,
        "harvest topology compatibility key must match resolved_model_path snapshot key"
    );
    assert_eq!(
        parsed_spec.options.base_intermediate_size,
        Some(HARVEST_M),
        "base_intermediate_size must come from resolved_model_path config.json"
    );
    assert_eq!(
        parsed_spec.options.checkpoint_revision.as_deref(),
        Some("rev-2e4-hub-snap"),
        "checkpoint_revision must propagate from worker handshake provenance"
    );

    // 2. `geometry.norm_weight` must match the real checkpoint norm (`NON_UNIT_NORM_WEIGHTS`), NOT `1.0`s!
    let sc_mats = read_activation_sidecar(&sc_path).expect("read sub_b/sc.safetensors");
    let norm_rows = sc_mats
        .get("geometry.norm_weight")
        .expect("missing geometry.norm_weight in sidecar");
    assert_eq!(norm_rows.len(), 1);
    let norm_row = &norm_rows[0];
    assert_eq!(norm_row.len(), HARVEST_D);
    assert_ne!(
        norm_row.as_slice(),
        &[1.0_f64; HARVEST_D][..],
        "geometry.norm_weight must NOT fall back to all-1.0s when worker handshake resolved_model_path has real weights"
    );
    for (dim, (&obs, &exp)) in norm_row.iter().zip(NON_UNIT_NORM_WEIGHTS.iter()).enumerate() {
        assert!(
            (obs - exp).abs() < 1e-6,
            "geometry.norm_weight[{dim}] mismatch: observed {obs}, expected {exp}"
        );
    }

    // 3. `post_divergence_*_mean` (carrying sentinel `|v[7]| >= 42.5`) must stay strictly on
    //    `sibling_pairs` for covariance and MUST NEVER be copied into `positive_activations` or
    //    `negative_activations` (`v[7] == 0.0`)!
    let pos_acts = sc_mats
        .get("stochastic_rescue.positive_activations")
        .expect("expected non-empty positive_activations in sidecar");
    let neg_acts = sc_mats
        .get("stochastic_rescue.negative_activations")
        .expect("expected non-empty negative_activations in sidecar");
    use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
    let evidence = &parsed_spec.options.fit_evidence.stages["stochastic_rescue"];
    for (fold, slug) in [(EvidenceFold::Fit, "calibration_fit/"), (EvidenceFold::Guard, "internal_dev/")] {
        let rows: Vec<_> = evidence.iter().filter(|r| r.fold == fold).collect();
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|r| r.world_id.starts_with(slug)));
    }
    assert!(parsed_spec.options.fit_evidence.physical_histories.rows["stochastic_rescue"].iter().all(Option::is_none));
    let pair_index = &parsed_spec.options.fit_evidence.paired_midpoints["stochastic_rescue"];
    let pos_means = &sc_mats["stochastic_rescue.post_positive_means"];
    let neg_means = &sc_mats["stochastic_rescue.post_negative_means"];
    assert!(!pair_index.is_empty());
    assert_eq!(pair_index.len(), pos_means.len());
    assert_eq!(pair_index.len(), neg_means.len());
    for ((p, pos), neg) in pair_index.iter().zip(pos_means).zip(neg_means) {
        let matched = parsed_spec.options.sibling_pairs.iter().find(|s| s.pair_id == p.pair_id).unwrap();
        assert_eq!(matched.pre_decision().unwrap().positive, pos_acts[p.gate_row]);
        assert_eq!(matched.post_means.as_ref().unwrap().positive, *pos);
        assert_eq!(matched.post_means.as_ref().unwrap().negative, *neg);
        assert!(p.world_id.starts_with("calibration_fit/"));
        assert!(evidence.iter().any(|r| r.row == p.gate_row && r.world_id == p.world_id && r.fold == EvidenceFold::Fit));
    }
    let scoped_gates = parsed_spec.validate_scoped_siblings(&spec_path).unwrap();
    let options = &parsed_spec.options;
    let fit_source = portia_compiler::cartridge_compile::gpu_fit::FitSource {
        plan: parsed_spec.plan.lowered(), input: &spec_path, checkpoint_revision: options.checkpoint_revision.as_deref().unwrap(),
        evidence: &options.fit_evidence, base_intermediate_size: HARVEST_M, widened_slots: 2 * options.slot_obligations.len(),
        placement: None, obligations: &[],
        scoped_gates,
    };
    let prepared = portia_compiler::cartridge_compile::gpu_fit::prepare_fit(
        &fit_source, portia_arch::wire::fitting::CompilationMode::WindTunnelRapid, tmp.path()
    ).unwrap();
    let sealed = portia_compiler::cartridge_compile::gpu_fit::prepare_fit(
        &fit_source, portia_arch::wire::fitting::CompilationMode::ReleaseSealed, tmp.path());
    assert!(format!("{:#}", sealed.err().expect("stock-unreplayable interventions cannot seal a release"))
        .contains("lacks the physical intervention history"));
    let stage = prepared.request.stages.iter().find(|s| s.key == "stochastic_rescue").unwrap();
    let supplement = read_activation_sidecar(&prepared.request.supplemental.as_ref().unwrap().path).unwrap();
    let gram = &supplement[&stage.inputs["pair_gram"]];
    assert_eq!((gram.len(), gram[0].len()), (HARVEST_D, HARVEST_D));
    for role in ["world_ids", "row_weights"] {
        assert_eq!(supplement[&stage.inputs[role]].len(), evidence.len());
    }
    let pair = parsed_spec.options.sibling_pairs.iter().find_map(|p| p.pre_decision().filter(|r| r.positive != r.negative)).unwrap();
    for (role, gate_rows) in [("positive", pos_acts), ("negative", neg_acts)] {
        let residuals = &sc_mats[&format!("stochastic_rescue.{role}_residuals")];
        assert_eq!(gate_rows.len(), residuals.len());
        let output = &sc_mats[&format!("stochastic_rescue.{role}_post_mlp_residuals")];
        assert_eq!(gate_rows.len(), output.len());
        for ((gate, residual), post) in gate_rows.iter().zip(residuals).zip(output) {
            assert_eq!(residual, &vec![1.0; HARVEST_D]);
            assert_eq!(gate.iter().map(|v| v * 2.0).collect::<Vec<_>>(), *post);
        }
    }
    assert_eq!(pos_acts[0], pair.positive);
    assert_eq!(neg_acts[0], pair.negative);
    let write = &parsed_spec.options.slot_obligations[0].target_readout_vector;
    assert!(write.iter().zip(&pos_acts[0]).zip(&neg_acts[0]).map(|((d,on),off)| d*(off-on)).sum::<f64>() > 0.);
    assert_eq!(
        pos_acts.len(),
        neg_acts.len(),
        "positive_activations ({}) and negative_activations ({}) must remain strictly paired",
        pos_acts.len(),
        neg_acts.len()
    );
    for (label, rows) in [
        ("positive_activations", pos_acts),
        ("negative_activations", neg_acts),
    ] {
        for (r_idx, row) in rows.iter().enumerate() {
            assert!(
                row[7].abs() < 1e-6,
                "post_divergence_*_mean leaked into {label}[{r_idx}] (dim 7 sentinel = {}, full row = {row:?})",
                row[7]
            );
        }
    }
    assert!(
        parsed_spec.options.sibling_pairs.iter().any(|p| p
            .post_means
            .as_ref()
            .is_some_and(|rows| rows.positive[7].abs() > 40.0)),
        "post_divergence_*_mean must remain preserved on SiblingPairObservation for covariance"
    );

    // Reopen the cross-directory archive with the installed checkpoint and realize it in memory.
    let bundle_mixed = realize_native_category(&spec_path, TargetReadoutPolicy::ProductionCheckpointOnly, Some(&ckpt_dir)).unwrap();
    assert_eq!(
        bundle_mixed.manifest.checkpoint_compatibility.as_ref(),
        Some(&expected_compat)
    );
    bundle_mixed
        .manifest
        .verify_schema_integrity()
        .expect("compiled cartridge schema integrity");

    let exact_spec = work_mixed.join("exact.json");
    let exact_sc = work_mixed.join("exact.safetensors");
    let exact = Command::new(portia_lab_bin()).current_dir(&work_mixed)
        .env("PORTIA_WORKER_SCRIPT", &mock_py).env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path).env("MOCK_HARVEST_MODE", "mixed_kdiv1_and_kdiv0")
        .args(["harvest", "--model", "Qwen/Qwen3-0.6B-Base", "--roots", "4", "--lanes", "4",
            "--inspect-layer", "0", "--exact-bf16-zero", "--seed", &seed.to_string(), "--out-spec-json"])
        .arg(&exact_spec).arg("--out-sidecar-safetensors").arg(&exact_sc).output().unwrap();
    assert!(exact.status.success(), "{}", String::from_utf8_lossy(&exact.stderr));
    let exact_input: CategoryV2CompileInputSpec = serde_json::from_slice(&fs::read(exact_spec).unwrap()).unwrap();
    let (_, exact_geometry) = portia_compiler::ir::lowered_plan::bind_and_verify_activation_sidecar(&exact_sc, None, None).unwrap();
    let residuals = &exact_geometry["stochastic_rescue.background_residuals"];
    let gates = &exact_geometry["stochastic_rescue.background_activations"];
    assert!(!gates.is_empty());
    assert_eq!(gates.len(), residuals.len());
    let bg_rows = exact_input.options.fit_evidence.stages["stochastic_rescue"].iter()
        .filter(|r| r.role == portia_compiler::cartridge_compile::gpu_fit::EvidenceRole::Background).count();
    assert_eq!(bg_rows, gates.len());
    let histories = &exact_input.options.fit_evidence.physical_histories;
    let neutral: Vec<_> = histories.rows["stochastic_rescue"].iter().flatten().map(|i| &histories.tapes[*i]).collect();
    assert_eq!(neutral.len(), gates.len());
    assert!(neutral.iter().all(|t| t.spans.len() == 1 && t.spans[0].bank == portia_core::CartridgeBank::Base && !t.spans[0].token_ids.is_empty()));
    for group in neutral.chunk_by(|a,b| a.world_id == b.world_id) {
        assert!(group.windows(2).all(|w| w[1].spans[0].token_ids.starts_with(&w[0].spans[0].token_ids) && w[1].spans[0].token_ids.len()==w[0].spans[0].token_ids.len()+1));
    }

    // A valid root-level matrix cannot authorize a missing leaf, nor can another
    // leaf's sibling samples be silently borrowed when its identity is wrong.
    let mut tampered: serde_json::Value = serde_json::from_slice(&fs::read(&spec_path).unwrap()).unwrap();
    let ids = tampered["slot_obligations"][0]["gate_rows"]["sibling_rows"].as_object_mut().unwrap();
    let original = ids.keys().next().unwrap().clone();
    let row = ids.remove(&original).unwrap();
    ids.insert("other-root/incorrect-cursor".into(), row);
    let bad_spec = spec_path.with_file_name("wrong_scoped_id.json");
    fs::write(&bad_spec, serde_json::to_vec(&tampered).unwrap()).unwrap();
    let err = realize_native_category(&bad_spec, TargetReadoutPolicy::ProductionCheckpointOnly, Some(&ckpt_dir)).unwrap_err();
    assert!(format!("{err:#}").contains("invalid scoped sibling IDs"));
    let mut switched = parsed_spec.clone();
    switched.options.sibling_pairs.iter_mut().find(|s| s.pair_id == pair_index[0].pair_id).unwrap()
        .post_means.as_mut().unwrap().positive[0] += 1.;
    let error = switched.validate_scoped_siblings(&spec_path).unwrap_err();
    assert!(format!("{error:#}").contains("captured post-divergence means"));

    let mut reversed = parsed_spec.clone();
    for coordinate in &mut reversed.options.slot_obligations[0].target_readout_vector { *coordinate *= -1.; }
    let error = reversed.validate_scoped_siblings(&spec_path).unwrap_err();
    assert!(format!("{error:#}").contains("signed readout differs"));
    let mut wrong_site = parsed_spec.clone();
    use portia_compiler::cartridge_compile::category_v2::{GateRowSource, ResidualContrastSite};
    let GateRowSource::ScopedSidecar { readout, .. } = &mut wrong_site.options.slot_obligations[0].gate_rows else { unreachable!() };
    readout.site = ResidualContrastSite::PreMlpResidual;
    let error = wrong_site.validate_scoped_siblings(&spec_path).unwrap_err();
    assert!(format!("{error:#}").contains("degenerate readout"));

    // `[witness 2]` Pure `k_div == 0` harvest (`all_kdiv0`, where every same-world pair has
    // `pre_a == pre_b` while `post_divergence_*_mean` has sentinel `dim 7 = ±99.5`):
    // `positive_activations` and `negative_activations` must use genuine pre-decision counterfactual
    // twin `prompt_end` states (`dim 7 == 0.0`), NEVER `post_divergence_*_mean` and NEVER `readout[0] = 1.0`!
    let work_k0 = tmp.path().join("cwd_all_kdiv0");
    fs::create_dir_all(&work_k0).expect("create cwd_all_kdiv0");
    let out_k0 = Command::new(portia_lab_bin())
        .current_dir(&work_k0)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "all_kdiv0")
        .args([

            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "4",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "sub_a/spec_k0.json",
            "--out-sidecar-safetensors",
            "sub_b/sc_k0.safetensors",
        ])
        .output()
        .expect("spawn portia-lab wsm harvest (all_kdiv0)");
    assert!(
        out_k0.status.success(),
        "all_kdiv0 wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out_k0.status,
        String::from_utf8_lossy(&out_k0.stdout),
        String::from_utf8_lossy(&out_k0.stderr),
    );
    let spec_k0_path = work_k0.join("sub_a/spec_k0.json");
    let sc_k0_path = work_k0.join("sub_b/sc_k0.safetensors");
    let spec_k0: CategoryV2CompileInputSpec =
        serde_json::from_str(&fs::read_to_string(&spec_k0_path).expect("read spec_k0"))
            .expect("parse spec_k0");
    let sc_k0_mats = read_activation_sidecar(&sc_k0_path).expect("read sc_k0");
    let pos_k0 = sc_k0_mats
        .get("target_lookalike.positive_activations")
        .expect("k_div==0 harvest must populate pre-decision positive_activations");
    let neg_k0 = sc_k0_mats
        .get("target_lookalike.negative_activations")
        .expect("k_div==0 harvest must populate pre-decision negative_activations");
    assert!(!pos_k0.is_empty());
    assert_eq!(pos_k0.len(), neg_k0.len());
    for row in pos_k0.iter().chain(neg_k0.iter()) {
        assert!(
            row[7].abs() < 1e-6,
            "k_div==0 harvest leaked post_divergence_*_mean sentinel into pre-decision activations: {row:?}"
        );
    }
    let mut fallback_e0 = vec![0.0_f64; HARVEST_D];
    fallback_e0[0] = 1.0;
    assert_ne!(
        spec_k0.options.slot_obligations[0].target_readout_vector, fallback_e0,
        "k_div==0 harvest must derive readout from counterfactual twin prompt_end contrast, never e_0 fallback"
    );
    let histories = &spec_k0.options.fit_evidence.physical_histories;
    let paired = &histories.rows["target_lookalike"];
    assert!(paired.chunks_exact(2).all(|p| p[0].is_some() && p[1].is_some()
        && histories.tapes[p[0].unwrap()].spans != histories.tapes[p[1].unwrap()].spans));
    let realized = realize_native_category(&spec_k0_path, TargetReadoutPolicy::ProductionCheckpointOnly, Some(&ckpt_dir)).unwrap();
    assert!(realized.widened_slots > 0);

    // `[witness 3]` Corrupt sidecar bytes and tampered `sidecar_sha256` MUST fail closed (never `.ok()`).
    for bad_mode in ["corrupt_sidecar_bytes", "tampered_sidecar_sha"] {
        let bad_dir = tmp.path().join(bad_mode);
        fs::create_dir_all(&bad_dir).expect("create bad_dir");
        let bad_out = Command::new(portia_lab_bin())
            .current_dir(&bad_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", bad_mode)
            .args([

                "harvest",
                "--model",
                "Qwen/Qwen3-0.6B-Base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--out-spec-json",
                "sub_a/spec.json",
                "--out-sidecar-safetensors",
                "sub_b/sc.safetensors",
            ])
            .output()
            .expect("spawn wsm harvest bad sidecar");
        assert!(
            !bad_out.status.success(),
            "wsm harvest MUST fail closed under {bad_mode}, but exited 0"
        );
    }
}

#[test]
fn test_d_independent_reducer_two_stage_internal_fresh_includes_handoff_clause() {
    let renderer = IndependentAuthorRenderer::new();

    // `[control]` Single-stage `InternalFresh` `Reduction` world (`upstream_stage == None`) omits
    // upstream stage header and `"Stage-1 -> Stage-2 handoff:"`.
    let single_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x2E40_0001,
        0,
    );
    let mut single_spec = generate_reduction_world(&mut ChoiceTape::new(single_root.clone()));
    single_spec.upstream_stage = None;
    let single_world = CategoryWorldSpec::Reduction(Box::new(single_spec.clone()));
    let single_rendered =
        renderer.render_world(&single_world, &mut ChoiceTape::new(single_root.clone()));
    assert!(
        !single_rendered
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "single-stage control world must not include Stage-1 -> Stage-2 handoff"
    );

    // `[witness 1]` Explicit two-stage `InternalFresh` `Reduction` world wired via `TypedStageLink`.
    let stage1_spec = single_spec.clone();
    let injected_leaf = single_spec
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.depends_on.is_empty())
        .map_or(DagNodeId(0), |n| n.id);
    let mut two_stage_spec = single_spec;
    two_stage_spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(stage1_spec),
        injected_leaf_node: injected_leaf,
    });
    let expected_handoff = describe_stage_injection_target(&two_stage_spec, injected_leaf);
    assert!(
        expected_handoff.starts_with("Stage-1 -> Stage-2 handoff:"),
        "unexpected describe_stage_injection_target prefix: {expected_handoff}"
    );

    let via_world = renderer.render_world(
        &CategoryWorldSpec::Reduction(Box::new(two_stage_spec.clone())),
        &mut ChoiceTape::new(single_root.clone()),
    );
    let via_fn = render_independent_reduction(&two_stage_spec, &mut ChoiceTape::new(single_root));
    assert_eq!(via_world.user_prompt, via_fn.user_prompt);
    assert!(
        via_world
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "two-stage InternalFresh Reduction prompt missing `Stage-1 -> Stage-2 handoff:`:\n{}",
        via_world.user_prompt
    );
    assert!(
        via_world.user_prompt.contains(&expected_handoff),
        "two-stage InternalFresh Reduction prompt must include exact describe_stage_injection_target ({expected_handoff:?}):\n{}",
        via_world.user_prompt
    );

    // `[witness 2]` Naturally generated `InternalFresh` two-stage `Reduction` worlds (`upstream_stage.is_some()`).
    let mut natural_two_stage_checked = 0_usize;
    for step in 0..96_u64 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x2E40_9900 + step,
            step,
        );
        let spec = generate_reduction_world(&mut ChoiceTape::new(root.clone()));
        let Some(ref link) = spec.upstream_stage else {
            continue;
        };
        let exp = describe_stage_injection_target(&spec, link.injected_leaf_node);
        let rendered = renderer.render_world(
            &CategoryWorldSpec::Reduction(Box::new(spec.clone())),
            &mut ChoiceTape::new(root),
        );
        assert!(
            rendered.user_prompt.contains("Stage-1 -> Stage-2 handoff:"),
            "generated two-stage InternalFresh world {} missing `Stage-1 -> Stage-2 handoff:`",
            spec.spec_id
        );
        assert!(
            rendered.user_prompt.contains(&exp),
            "generated two-stage InternalFresh world {} missing `{exp}`",
            spec.spec_id
        );
        natural_two_stage_checked += 1;
        if natural_two_stage_checked >= 6 {
            break;
        }
    }
    assert!(
        natural_two_stage_checked > 0,
        "expected generate_reduction_world on InternalFresh to produce >= 1 two-stage world"
    );
}
