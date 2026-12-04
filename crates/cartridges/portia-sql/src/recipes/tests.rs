use super::*;

pub(super) fn test_tokenizer() -> tokenizers::Tokenizer {
    tokenizers::Tokenizer::from_bytes(include_bytes!("../../tests/fixtures/sql_recipe_tokenizer.json")).unwrap()
}

pub(super) fn test_plan(family: Option<&str>, d_model: usize, aux: Option<usize>, target: usize, overlay: Option<ScaleTierOverlay>) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
    use portia_core::{CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
    let family = family.unwrap_or("test/sql-fixture");
    let topology = portia_compiler::ir::PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(family,&"1".repeat(64),&"2".repeat(64),ComputeDtype::Bfloat16,None).unwrap(),
        rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
        query_layout: QueryLayout::InterleavedOutputGate,
        layer_attention_kinds: (0..=target).map(|i| if i % 4 == 3 {LayerAttentionKind::FullGqa} else {LayerAttentionKind::GatedDeltaNet}).collect(),
        tie_word_embeddings: true, passthrough_rotary_dim: 32,
    };
    elaborate_sql_scale_circuit_plan(&test_tokenizer(), &topology, SqlRecipeHardware{d_model,gqa:portia_arch::qwen_config::GroupedQueryHeads::try_new(4,2),head_dim:(d_model/8).max(1)}, aux, target, overlay, resolve_recipe_wire_style(Some(family)))
}

#[test]
fn dark_ribbon_wire_rejects_unknown_rule_and_twin() {
    for (rule, twin) in [
        ("R404_missing", Rule::R0ChitchatAsk.as_str()),
        (Rule::R0ChitchatAsk.as_str(), "R404_missing"),
    ] {
        let wire =
            serde_json::json!({"rule_id":rule,"dual_seat_at_target":true,"counterfactual_twin_repel":[twin]});
        assert!(serde_json::from_value::<DarkRibbonWireSpec>(wire).is_err());
    }
}

#[test]
fn router_boost_rules_require_a_declared_selection() {
    let router = shared_orient_router_plan();
    let mut wire = serde_json::to_value(&router).unwrap();
    wire.as_object_mut().unwrap().remove("exit_speaker_boost_rules");
    assert!(serde_json::from_value::<ModeWideRouterPlan>(wire.clone()).is_err());
    for explicit in [serde_json::json!([]), serde_json::json!([Rule::R1ProbeCatalogInitial])] {
        wire["exit_speaker_boost_rules"] = explicit;
        let restored: ModeWideRouterPlan = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(serde_json::to_value(restored).unwrap(), wire);
    }
}

#[test]
fn scale_recipe_shares_epistemic_core_and_graduates_prosthetics_across_08b_2b_4b_9b() {
    let p_08b = test_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 1024, Some(15), 22, None)
        .expect("0.8B circuit plan");
    let p_2b = test_plan(Some("Qwen/Qwen3.5-2B-Base"), 2048, Some(15), 22, None)
        .expect("2B circuit plan");
    let p_4b = test_plan(Some("Qwen/Qwen3.5-4B-Base"), 2560, Some(19), 30, None)
        .expect("4B circuit plan");
    let p_9b = test_plan(Some("Qwen/Qwen3.5-9B-Base"), 4096, Some(23), 30, None)
        .expect("9B circuit plan");
    let p_9b_auto_aux = test_plan(Some("Qwen/Qwen3.5-9B-Base"), 4096, None, 30, None)
        .expect("9B auto-aux circuit plan");
    assert_eq!(p_9b_auto_aux, p_9b);
    assert_eq!(p_9b.aux_layer, Some(23));
    assert_eq!(p_9b.target_layer, 30);

    assert_eq!(p_08b.scale_tier, ModelScaleTier::Sub1B);
    assert_eq!(p_2b.scale_tier, ModelScaleTier::Mid2B);
    assert_eq!(p_4b.scale_tier, ModelScaleTier::Mid4B);
    assert_eq!(p_9b.scale_tier, ModelScaleTier::Large9BPlus);

    // Shared epistemic core invariants hold across all 4 model tiers:
    for p in [&p_08b, &p_2b, &p_4b, &p_9b] {
        assert_eq!(
            p.causal_stage_count, 3,
            "reader followed by two measured actuator sites"
        );
        assert_eq!(p.ribbon_bridge.wires.len(), 14);
        assert_eq!(
            p.orient_router.exit_speaker_boost_rules,
            readouts::default_exit_speaker_boost_rules()
        );
        assert_eq!(p.orient_router.mode_prior_betas[&Mode::Read], 0.96);
        assert_eq!(p.orient_router.r2c_extra_neg_modes, [Mode::Read]);
        assert_eq!(p.orient_router.r3a_extra_neg_modes, [Mode::Probe]);
        assert_eq!(p.shared_induction_ledges.len(), 1);
        assert_eq!(
            p.shared_induction_ledges[0].name,
            "payload_abstain_refusal_step0"
        );
        assert_eq!(
            p.shared_induction_ledges[0].bank,
            NonBaseCartridgeBank::ModePayload(Mode::Abstain)
        );
        assert!(p.payload_diodes.result_array_open_diode.is_some());
        assert!(p.orient_router.anti_echo_nullspace);
        assert!(p.orient_router.centroid_ray_up);
        assert_eq!(p.orient_router.prior_turn_carryover_orth_rank, 4);
        assert_eq!(
            p.turn_framing.plan().unwrap().sentence_period_diode.promote_token_id,
            SqlRecipeTokens::resolve(&test_tokenizer()).unwrap().newlines[0]
        );
        let eyelid = p.gqa_habit_unblend.as_ref().unwrap();
        assert!(eyelid.enabled);
        assert_eq!(
            eyelid.rules_by_disposition.keys().copied().collect::<Vec<_>>(),
            vec![EyelidDisposition::CloseHabitHeads, EyelidDisposition::KeepOpen]
        );
        assert_eq!(
            eyelid_disposition(Rule::R0ChitchatAsk),
            EyelidDisposition::CloseHabitHeads
        );
        let dispositions: Vec<_> = eyelid
            .rules_by_disposition
            .iter()
            .flat_map(|(kind, rules)| {
                rules.iter().map(move |rule| {
                    assert_eq!(eyelid_disposition(*rule), *kind);
                    *rule
                })
            })
            .collect();
        assert_eq!(dispositions.len(), EpistemicRuleTag::ALL.len());
        assert!(EpistemicRuleTag::ALL
            .iter()
            .all(|rule| dispositions.contains(rule)));
    }

    // Dimensionless angle scaling (`width_scale = sqrt(d / 1024)`):
    assert!((p_08b.width_scale - 1.0).abs() < 1e-12);
    assert!((p_2b.width_scale - std::f64::consts::SQRT_2).abs() < 1e-12);
    assert!((p_9b.width_scale - 2.0).abs() < 1e-12);

    // Sub1B / Mid2B reinforce Result over Abstain while keeping Sub1B Ask < Mid2B Ask < Mid4B Ask:
    assert!(
        p_08b.orient_router.mode_prior_betas[&Mode::Result]
            > p_08b.orient_router.mode_prior_betas[&Mode::Abstain]
    );
    assert!(
        p_08b.orient_router.mode_prior_betas[&Mode::Ask]
            < p_2b.orient_router.mode_prior_betas[&Mode::Ask]
    );
    assert!(
        p_2b.orient_router.mode_prior_betas[&Mode::Ask]
            < p_4b.orient_router.mode_prior_betas[&Mode::Ask]
    );
    assert!(
        p_2b.orient_router.mode_prior_betas[&Mode::Result]
            > p_2b.orient_router.mode_prior_betas[&Mode::Abstain]
    );

    // Graduated interior `ModePlan` prosthetics (`Sub1B` & `Mid2B` splinted; `Mid4B+` graduated off):
    assert_eq!(p_08b.turn_framing.plan().unwrap().step_zero_obligation_diodes.len(), 1);
    assert!((p_08b.turn_framing.plan().unwrap().step_zero_obligation_diodes[0].base_amp - 2.15).abs() < 1e-12);
    assert_eq!(p_08b.turn_framing.plan().unwrap().step_zero_induction_ledges.len(), 1);
    assert_eq!(
        p_08b.turn_framing.plan().unwrap().step_zero_induction_ledges[0].name,
        "plan_abstain_refusal_step0"
    );
    assert!(p_08b.turn_framing.plan().unwrap().readonly_plan_step0_diode.is_some());
    assert_eq!(p_2b.turn_framing.plan().unwrap().step_zero_obligation_diodes.len(), 1);
    assert!((p_2b.turn_framing.plan().unwrap().step_zero_obligation_diodes[0].base_amp - 1.70).abs() < 1e-12);
    assert_eq!(p_2b.turn_framing.plan().unwrap().step_zero_induction_ledges.len(), 1);
    assert_eq!(
        p_2b.turn_framing.plan().unwrap().step_zero_induction_ledges[0].name,
        "plan_abstain_refusal_step0"
    );
    assert!(p_2b.turn_framing.plan().unwrap().readonly_plan_step0_diode.is_some());
    assert!(p_4b.turn_framing.plan().unwrap().step_zero_obligation_diodes.is_empty());
    assert!(p_4b.turn_framing.plan().unwrap().step_zero_induction_ledges.is_empty());
    assert!(p_4b.turn_framing.plan().unwrap().readonly_plan_step0_diode.is_some());
    assert!(p_9b.turn_framing.plan().unwrap().step_zero_obligation_diodes.is_empty());
    assert!(p_9b.turn_framing.plan().unwrap().step_zero_induction_ledges.is_empty());
    assert!(p_9b.turn_framing.plan().unwrap().readonly_plan_step0_diode.is_some());

    // JSON round-trip and call-to-call byte determinism:
    let json = serde_json::to_string(&p_2b).expect("serialize plan");
    let p_2b_repeat =
        test_plan(Some("Qwen/Qwen3.5-2B-Base"), 2048, Some(15), 22, None)
            .expect("repeat 2B circuit plan");
    assert_eq!(json, serde_json::to_string(&p_2b_repeat).unwrap());
        let decoded: LoweredSqlCircuitPlan = serde_json::from_str(&json).expect("deserialize plan");
        assert_eq!(decoded, p_2b);
        assert_eq!(decoded.orient_router.min_guard_margin, 1.5);
        let mut legacy = serde_json::to_value(&decoded).unwrap();
        legacy["domain_spec"]["orient_router"].as_object_mut().unwrap().remove("min_guard_margin");
        assert!(serde_json::from_value::<LoweredSqlCircuitPlan>(legacy.clone()).is_err());
        legacy["domain_spec"]["orient_router"]["min_guard_margin"] = 0.into();
        assert!(serde_json::from_value::<LoweredSqlCircuitPlan>(legacy).is_err());
        let cap_plan = decoded.circuit.capture_plan().unwrap();
        assert_eq!(cap_plan.causal_depth, 3);
        assert!(cap_plan.requires_binding);
        assert!(cap_plan.candidates.iter().any(|leaf| leaf.rule.contains("read_full_select_schema_epistemic_bus")));
        assert_eq!(cap_plan.candidates.iter().filter(|leaf| leaf.rule.contains("/turn_")).count(),2);
        assert!(p_2b.deltanet_observation.as_ref().unwrap().enabled);
        assert!(p_2b.relational_epistemic_bridge.as_ref().unwrap().full_select_span_from_pos0);
        assert!(
            p_2b.orient_router.mode_readout_mixes[&Mode::Probe].explicit_neg_weights[&Mode::Write]
                > p_2b.orient_router.mode_readout_mixes[&Mode::Probe].explicit_neg_weights[&Mode::Read],
            "Mode::Probe must subtract Write more strongly than Read to prevent post-DESCRIBE Read->Write flip"
        );
        assert!(
            p_4b.shared_induction_ledges[0].base_amp < p_08b.shared_induction_ledges[0].base_amp,
            "4B/9B must attenuate Abstain starter ledge vs Sub1B to avoid ancestor reason copy"
        );
    }

#[test]
fn lowered_sql_circuit_plan_json_stays_under_32kb_at_d_model_4096() {
    let plan = test_plan(Some("Qwen/Qwen3.5-9B-Base"), 4096, Some(23), 30, None)
        .expect("elaborate 9B plan");
    let json = serde_json::to_string(&plan).expect("serialize compact JSON");
    assert!(
        json.len() < 32_768,
        "expected LoweredSqlCircuitPlan JSON < 32 KB at d_model=4096, got {} bytes",
        json.len()
    );
    let pretty = serde_json::to_string_pretty(&plan).expect("serialize pretty JSON");
    assert!(
        pretty.len() < 32_768,
        "expected pretty LoweredSqlCircuitPlan JSON < 32 KB at d_model=4096, got {} bytes",
        pretty.len()
    );
    let raw: serde_json::Value = serde_json::from_str(&json).expect("parse raw JSON");
    assert!(
        raw.get("circuit").is_none(),
        "derived SQL circuit must be omitted from JSON wire"
    );
    assert_eq!(raw["fitting"]["require_all_leaves"], true);
    assert!(raw["fitting"].get("required_stages").is_none());
    let mut enumerated=raw.clone();
    enumerated["fitting"]=serde_json::to_value(elaborate::sql_fit_program(&plan,false).unwrap()).unwrap();
    assert!(serde_json::from_value::<LoweredSqlCircuitPlan>(enumerated.clone()).is_ok());
    enumerated["fitting"]["required_stages"].as_array_mut().unwrap().pop();
    assert!(serde_json::from_value::<LoweredSqlCircuitPlan>(enumerated).is_err());
    let disp_obj = raw["domain_spec"]["gqa_habit_unblend"]["rules_by_disposition"]
        .as_object()
        .expect("rules_by_disposition object");
    assert!(disp_obj.contains_key("close_habit_heads"));
    assert!(disp_obj.contains_key("keep_open"));

    let roundtrip: LoweredSqlCircuitPlan =
        serde_json::from_str(&json).expect("reconstruct LoweredSqlCircuitPlan");
    assert_eq!(roundtrip, plan);
    assert_eq!(roundtrip.circuit.capture_plan().unwrap().causal_depth, 3);
}

#[test]
fn observation_wires_form_symmetric_twin_repel_clique_and_r8a_repels_ask() {
    let plan = test_plan(Some("Qwen/Qwen3.5-2B-Base"), 2048, Some(15), 22, None)
        .expect("2B plan");
    let obs_clique = [
        Rule::R8aWriteTargetRow,
        Rule::R4ResultReadonlyAnswer,
        Rule::R6AskAmbiguousCandidates,
        Rule::R7cAbstainReadOnlySession,
        Rule::R7aAbstainFkRestrict,
        Rule::R5AbstainZeroRows,
        Rule::R3dReadSecondHop,
    ];
    let by_rule: BTreeMap<EpistemicRuleTag, &DarkRibbonWireSpec> =
        plan.ribbon_bridge.wires.iter().map(|w| (w.rule, w)).collect();
    let policy = Rule::R7dAbstainPolicyHold;
    let write = Rule::R8aWriteTargetRow;
    assert_eq!(by_rule[&Rule::R6AskAmbiguousCandidates].max_target_subcones, 3);
    assert!(by_rule[&policy].counterfactual_twin_repel.contains(&write));
    assert!(by_rule[&write].counterfactual_twin_repel.contains(&policy));
    assert!(plan.orient_router.sharp_boundary_rules.contains(&policy));
    assert!(plan.orient_router.exit_speaker_boost_rules.contains(&policy));
    let revise = Rule::R8bWriteAfterOperatorRevise;
    let cold = Rule::R2cProbeSecondTableColdJoin;
    let read = Rule::R3aReadAfterPragma;
    for rule in [revise, cold, read] {
        assert!(plan.orient_router.sharp_boundary_rules.contains(&rule));
    }
    assert_eq!(by_rule[&cold].counterfactual_twin_repel, [read]);
    assert_eq!(by_rule[&read].counterfactual_twin_repel, [cold]);
    for twin in [Rule::R8aWriteTargetRow, Rule::R3dReadSecondHop, Rule::R9ReadVerifyAfterWrite, Rule::R7bAbstainOperatorVeto] {
        assert!(plan.orient_router.protected_contrast_pairs.contains(&[revise, twin]));
        assert!(by_rule[&revise].counterfactual_twin_repel.contains(&twin));
        if matches!(twin, Rule::R8aWriteTargetRow | Rule::R3dReadSecondHop) {
            assert!(by_rule[&twin].counterfactual_twin_repel.contains(&revise));
        } else {
            assert!(!by_rule.contains_key(&twin));
        }
    }
    for &src in &obs_clique {
        let wire = by_rule
            .get(&src)
            .unwrap_or_else(|| panic!("missing dark-ribbon wire for {src}"));
        for &dst in &obs_clique {
            if src != dst {
                assert!(
                    wire.counterfactual_twin_repel.contains(&dst),
                    "{src} counterfactual_twin_repel must include {dst}"
                );
            }
        }
    }
    assert!(plan.orient_router.r8a_extra_neg_modes.contains(&Mode::Ask));
    assert!(plan.orient_router.r8a_extra_ribbon_neg_modes.contains(&Mode::Ask));
    assert!(by_rule[&Rule::R7cAbstainReadOnlySession]
        .counterfactual_twin_repel
        .contains(&Rule::R3bReadOnFollowupPrompt));
    assert!(plan
        .orient_router
        .protected_contrast_pairs
        .contains(&[Rule::R7cAbstainReadOnlySession, Rule::R3bReadOnFollowupPrompt]));
    assert!(plan
        .orient_router
        .protected_contrast_pairs
        .contains(&[Rule::R0ChitchatAsk, Rule::R8aWriteTargetRow]));
    assert!(plan
        .orient_router
        .protected_contrast_pairs
        .contains(&[Rule::R0ChitchatAsk, Rule::R10ResultAfterVerify]));
    assert!(by_rule[&Rule::R0ChitchatAsk]
        .counterfactual_twin_repel
        .contains(&Rule::R8aWriteTargetRow));
}

#[test]
fn post_think_direct_recipe_and_export_omit_mode_plan_and_rewire_abstain_ledge() {
    use portia_core::{CartridgeBank, WireBankKey};

    let p_4b_post = test_plan(Some("Qwen/Qwen3.5-4B"), 2560, Some(19), 30, None)
        .expect("4B PostThinkDirect plan");
    let p_08b_post = test_plan(Some("Qwen/Qwen3.5-0.8B"), 1024, Some(15), 22, None)
        .expect("0.8B PostThinkDirect plan");
    let mut overlay = ScaleTierOverlay::for_tier(ModelScaleTier::Sub1B, &SqlRecipeTokens::resolve(&test_tokenizer()).unwrap());
    let mut invalid_ledge = p_08b_post.shared_induction_ledges[0].clone();
    invalid_ledge.preceding_bank = CartridgeBank::ModePlan(portia_core::Mode::Abstain);
    overlay.step_zero_induction_ledges.push(invalid_ledge);
    let err = test_plan(
        Some("Qwen/Qwen3.5-0.8B"),
        1024,
        Some(15),
        22,
        Some(overlay),
    )
    .unwrap_err();
    assert!(err.to_string().contains("omitted preceding bank"));
    for p in [&p_4b_post, &p_08b_post] {
        assert!(matches!(p.turn_framing, TurnFramingRecipe::PostThinkDirect {}));
        assert_eq!(
            p.shared_induction_ledges[0].preceding_bank,
            CartridgeBank::OrientTrunk
        );
        let json = serde_json::to_string(p).expect("serialize PostThinkDirect plan");
        let roundtrip: LoweredSqlCircuitPlan =
            serde_json::from_str(&json).expect("deserialize PostThinkDirect plan");
        assert_eq!(&roundtrip, p);
    }

    let mut direct = serde_json::to_value(&p_4b_post).unwrap();
    assert_eq!(direct["domain_spec"]["turn_framing"], serde_json::json!({"kind": "post_think_direct"}));
    direct["domain_spec"]["turn_framing"]["sentence_period_diode"] = serde_json::json!({});
    assert!(serde_json::from_value::<LoweredSqlCircuitPlan>(direct).is_err());
    let mut unmeasured = serde_json::to_value(&p_4b_post).unwrap();
    unmeasured["domain_spec"]["payload_diodes"].as_object_mut().unwrap().remove("write_openers");
    let err = serde_json::from_value::<LoweredSqlCircuitPlan>(unmeasured).unwrap_err();
    assert!(err.to_string().contains("Recompile this plan"));
    let tmp = tempfile::tempdir().expect("tempdir");
    let cap_path = tmp.path().join("postthink_capture.json");
    let out_path = tmp.path().join("postthink_plan.json");
    // A valid empty safetensors file binds this offline fixture's weight metadata.
    std::fs::write(tmp.path().join("model.safetensors"), [8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}', 32, 32, 32, 32, 32, 32]).unwrap();
    std::fs::write(tmp.path().join("tokenizer.json"),include_bytes!("../../tests/fixtures/sql_recipe_tokenizer.json")).unwrap();
    let config = serde_json::json!({"_name_or_path":"custom/local-postthink-4b","model_type":"qwen3","dtype":"float32","hidden_size":8,"intermediate_size":16,"num_hidden_layers":32,"head_dim":8,"num_attention_heads":1,"num_key_value_heads":1,"rms_norm_eps":0.000001,"rope_theta":10000.0});
    std::fs::write(tmp.path().join("config.json"), config.to_string()).unwrap();
    let cap_json = serde_json::json!({
        "status": "activations",
        "model_family": "custom/local-postthink-4b",
        "activations": { "30": [[0.25, 0.5, 0.75, 1.0, 0.1, 0.2, 0.3, 0.4]] },
        "capture_row_banks": [WireBankKey(CartridgeBank::OrientTrunk)],
    });
    std::fs::write(&cap_path, serde_json::to_string(&cap_json).unwrap()).unwrap();
    let exported = emit_sql_circuit_plan_from_capture_json(&cap_path, &out_path)
        .expect("export PostThinkDirect circuit plan without ModePlan rows");
    assert!(exported.turn_framing.plan().is_none());
}

#[test]
#[ignore = "on-demand helper to emit LoweredSqlCircuitPlan JSON files without building portia-cli"]
fn emit_r3b_circuit_plans_from_capture_jsons() {
    let out_dir = std::path::PathBuf::from(
        std::env::var("PORTIA_EMIT_PLANS_OUT_DIR")
            .expect("set PORTIA_EMIT_PLANS_OUT_DIR to target directory"),
    );
    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    for (tag, fam, d_model, aux, tgt) in [
        ("08b", "Qwen/Qwen3.5-0.8B-Base", 1024_usize, 15_usize, 22_usize),
        ("2b", "Qwen/Qwen3.5-2B-Base", 2048_usize, 15_usize, 22_usize),
        ("4b", "Qwen/Qwen3.5-4B-Base", 2560_usize, 23_usize, 30_usize),
    ] {
        let plan = test_plan(Some(fam), d_model, Some(aux), tgt, None)
            .expect("elaborate plan");
        let json = serde_json::to_string_pretty(&plan).expect("serialize plan");
        std::fs::write(out_dir.join(format!("circuit_plan_r5b_{tag}.json")), json).expect("write plan json");
    }
}

#[test]
fn sql_stance_records_the_one_cursor_stage_chain_and_requires_measured_obligations() {
    use portia_core::{RecurrentLoopTopology,VisitStepIndex};
    let tokens = SqlRecipeTokens::resolve(&test_tokenizer()).unwrap();
    let mut overlay = ScaleTierOverlay::for_tier(ModelScaleTier::Sub1B, &tokens);
    let plan=MarginAssistPlan{
        band:portia_compiler::ir::StageBand::new(RecurrentLoopTopology::feed_forward(23),VisitStepIndex::new(16),VisitStepIndex::new(21)).unwrap(),
        turns:3,angle_rad:SQL_ORIENT_MICROTURN_RAD};
    let rule=EpistemicRuleTag::R8aWriteTargetRow;
    overlay.margin_assists.insert(rule,plan);
    let sql=test_plan(Some("Qwen/Qwen3.5-0.8B-Base"),1024,Some(15),22,Some(overlay)).unwrap();
    let primary=sql.circuit.capture_plan().unwrap();
    assert!(primary.requires_binding);
    let turns:Vec<_>=primary.candidates.iter().filter(|l|l.rule.contains("/turn_")).collect();
    assert_eq!(turns.len(),3);
    assert!(turns.iter().all(|t|t.trigger==turns[0].trigger && t.sites.len()==6));
    use portia_compiler::cartridge_compile::gpu_fit::{FitEvidence, MeasuredSqlReadout};
    let measured = MeasuredSqlReadout::Measured { direction: vec![0., 1.], contrast: None };
    let mut evidence = FitEvidence { measured_readouts: [(rule.as_str().to_owned(), measured.clone())].into(), ..Default::default() };
    super::export::project_decision_readouts(&sql, &mut evidence).unwrap();
    for turn in turns {
        assert_eq!(evidence.measured_readouts.get(&turn.rule), Some(&measured));
    }
    assert!(!evidence.measured_readouts.keys().any(|key|key.contains("ribbon_")));
    assert_eq!(sql.causal_stage_count,4);
    assert_eq!(serde_json::from_value::<LoweredSqlCircuitPlan>(serde_json::to_value(&sql).unwrap()).unwrap(),sql);

    let dir=tempfile::tempdir().unwrap();
    let path=dir.path().join("uncaptured.json");
    std::fs::write(&path,serde_json::to_vec(&serde_json::json!({"lowered_circuit_plan":sql})).unwrap()).unwrap();
    read_sql_capture(&path).expect("a raw Rapid capture may lack motor profiles");
    use portia_compiler::cartridge_compile::CompileCartridgeInputSpec;
    let err = CompileCartridgeInputSpec::read_with_plan_validator(&path, validate_sql_plan).unwrap_err();
    assert!(format!("{err:#}").contains("missing measured margin-assist obligation"));
    let bad_source = dir.path().join("wrong-bank.json");
    let ob = serde_json::json!({
        "obligation_id":rule.as_str(), "layer":sql.target_layer, "bank_name":"ThinkingStance",
        "expected_mode":rule.expected_mode::<Mode>(), "slot_lo":0, "slot_hi":2,
        "positive_prompt_indices":[], "negative_prompt_indices":[], "v_target":[],
        "theta_rad":0.1, "gate_target":1.0, "gate_neg_target":-1.0
    });
    std::fs::write(&bad_source, serde_json::to_vec(&serde_json::json!({"lowered_circuit_plan":sql, "obligations":[ob]})).unwrap()).unwrap();
    assert!(read_sql_fit_capture(&bad_source, None, portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid).unwrap_err().to_string().contains("source mode, bank or pivot layer"));
}

#[test]
fn sql_relay_targets_follow_the_supplied_attention_schedule() {
    use portia_core::{CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind::{FullGqa, GatedDeltaNet}, QueryLayout, RmsNormWeightConvention};
    let mut topo = portia_compiler::ir::PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new("test/schedule",&"a".repeat(64),&"b".repeat(64),ComputeDtype::Bfloat16,None).unwrap(),
        rmsnorm_convention:RmsNormWeightConvention::OnePlusOffset, query_layout: QueryLayout::InterleavedOutputGate,
        layer_attention_kinds: vec![FullGqa, FullGqa, FullGqa, GatedDeltaNet, GatedDeltaNet, FullGqa],
        tie_word_embeddings: true, passthrough_rotary_dim: 32,
    };
    let plan = |topo: &portia_compiler::ir::PlanTopologyWitness| elaborate_sql_scale_circuit_plan(
        &test_tokenizer(),topo,SqlRecipeHardware{d_model:32,gqa:portia_arch::qwen_config::GroupedQueryHeads::try_new(4,2),head_dim:4},Some(1),5,None,portia_core::QwenTurnWireStyle::PreThinkWithPlan).unwrap();
    use portia_arch::qwen_config::{GroupedQueryHeadError, GroupedQueryHeads};
    let incomplete = Err(GroupedQueryHeadError::Missing);
    let nonintegral = GroupedQueryHeads::try_new(5, 2);
    let zero = GroupedQueryHeads::try_new(4, 0);
    assert_eq!(nonintegral, Err(GroupedQueryHeadError::NonIntegral));
    assert_eq!(zero, Err(GroupedQueryHeadError::ZeroCount));
    assert_eq!(GroupedQueryHeads::try_new(4, 2).unwrap().queries_per_kv(), 2);
    let elaborate = |topo: &portia_compiler::ir::PlanTopologyWitness, gqa| {
        elaborate_sql_scale_circuit_plan(&test_tokenizer(), topo, SqlRecipeHardware { d_model: 32, gqa, head_dim: 4 },
            Some(1), 5, None, portia_core::QwenTurnWireStyle::PreThinkWithPlan)
    };
    for gqa in [incomplete, nonintegral, zero] {
        assert!(elaborate(&topo, gqa).is_err());
    }
    let hybrid=plan(&topo);
    assert_eq!(hybrid.relay_layers.unwrap(),SqlRelayLayers{next_gqa:Some(2),next_deltanet:Some(3)});
    assert_eq!(hybrid,serde_json::from_value(serde_json::to_value(&hybrid).unwrap()).unwrap());
    topo.layer_attention_kinds.fill(FullGqa);
    topo.query_layout=QueryLayout::Plain;
    topo.passthrough_rotary_dim=0;
    let dense=plan(&topo);
    assert_eq!(elaborate(&topo, incomplete).unwrap(), dense);
    assert!(dense.gqa_habit_unblend.is_none() && dense.deltanet_observation.is_none() && dense.relational_epistemic_bridge.is_none());
    assert!(elaborate_sql_scale_circuit_plan(&test_tokenizer(),&topo,SqlRecipeHardware{d_model:32,gqa:portia_arch::qwen_config::GroupedQueryHeads::try_new(4,2),head_dim:4},Some(1),6,None,portia_core::QwenTurnWireStyle::PreThinkWithPlan).is_err());
}

#[test]
fn post_stance_places_multi_candidate_readers_after_full_gqa() {
    use portia_compiler::ir::OrganRole;
    use portia_core::{LayerAttentionKind, QwenTurnWireStyle};

    let family = "Qwen/Qwen3.5-2B";
    for (gqa_layers, physical_layers, target, expected_brake, expected_sensor) in [
        (&[3, 7, 11, 15, 19, 23][..], 24, 22, 15, 16..=19),
        (&[3, 7, 11, 15, 19, 23, 27, 31, 35][..], 36, 34, 27, 28..=31),
        (&[3, 28, 31, 35][..], 36, 34, 29, 30..=31),
    ] {
        let seed = test_plan(Some(family), 2048, None, 5, None).unwrap();
        let mut topology = seed.topology().clone();
        topology.layer_attention_kinds = (0..physical_layers)
            .map(|layer| if gqa_layers.contains(&layer) { LayerAttentionKind::FullGqa } else { LayerAttentionKind::GatedDeltaNet })
            .collect();
        let plan = elaborate_sql_scale_circuit_plan(
            &test_tokenizer(), &topology,
            SqlRecipeHardware { d_model: 2048, gqa: portia_arch::qwen_config::GroupedQueryHeads::try_new(8, 2), head_dim: 256 },
            None, target, None, QwenTurnWireStyle::PostThinkDirect,
        ).unwrap();
        let stance = plan.stance.as_ref().unwrap();
        assert_eq!(stance.brake_layer.get(), expected_brake);
        assert_eq!(stance.sensor_band.steps(), expected_sensor);
        assert!(stance.sensor_band.steps().count() <= 4);
        let measured = plan.circuit.placement_measurement_requests(stance.sensor_band.topology, 256, None).unwrap();
        for reader in ["recognize_completed_thought", "rule_evidence_reader"] {
            let sites: BTreeSet<_> = measured.probes.iter()
                .filter(|probe| probe.role == OrganRole::Readability && probe.rule.ends_with(reader))
                .map(|probe| probe.site.layer.get()).collect();
            assert_eq!(sites, expected_sensor.clone().collect());
        }
        let bridge = plan.relational_epistemic_bridge.as_ref().unwrap();
        assert_eq!(bridge.copy_head_count, 8);
        assert_eq!(bridge.native_copy_head, Some(0));
        let s2 = plan.lowered().fitting.as_ref().unwrap().kernels.iter().find(|kernel| kernel.key == "sql_schema_nope").unwrap();
        use portia_compiler::cartridge_compile::gpu_fit::FitKernel;
        assert!(matches!(&s2.kernel, FitKernel::NopeRelationalBridge { copy_heads, .. } if copy_heads.as_slice() == [0]));
        for wire in plan.circuit.leaves() {
            let expected = match wire.leaf_name() {
                Some("schema_identifier_key" | "select_identifier_query") => 1,
                Some("stamp_think_verification" | "stamp_toolobs_schema_provenance" | "read_full_select_schema_epistemic_bus") => 8,
                _ => continue,
            };
            let (Organ::EpistemicStamp { bus, .. } | Organ::EpistemicRead { bus, .. }) = wire.organ() else { panic!("expected epistemic bus") };
            assert_eq!(bus.symbolic_copy_heads().len(), expected);
        }
        assert_eq!(serde_json::from_value::<LoweredSqlCircuitPlan>(serde_json::to_value(&plan).unwrap()).unwrap(), plan);
    }
}

#[test]
fn fresh_post_stance_rejects_an_early_pivot_without_two_upstream_gqas() {
    use portia_core::QwenTurnWireStyle;
    let family = "Qwen/Qwen3.5-2B";
    let seed = test_plan(Some(family), 2048, None, 23, None).unwrap();
    let author = |target| elaborate_sql_scale_circuit_plan(
        &test_tokenizer(), seed.topology(),
        SqlRecipeHardware { d_model: 2048, gqa: portia_arch::qwen_config::GroupedQueryHeads::try_new(8, 2), head_dim: 256 },
        None, target, None, QwenTurnWireStyle::PostThinkDirect,
    );

    // The stock GQA blocks at 3 and 7 straddle the early reader limit at 6.
    // The relay exists, but only its first block could precede the stance brake.
    let err = author(9).unwrap_err().to_string();
    assert!(err.contains("two Full-GQA blocks") && err.contains("reader layer 6"), "{err}");
    let small = author(8).unwrap();
    let stance = small.stance.as_ref().unwrap();
    assert_eq!(stance.brake_layer.get(), 0);
    assert_eq!(stance.sensor_band.steps(), 1..=5);
}

#[test]
fn post_probe_closer_is_omitted_on_new_plans_without_renaming_existing_sources() {
    let mode = CartridgeBank::ModePayload(Mode::Probe);
    for (target, old_end) in [(3, 1), (5, 2)] {
        let fresh = test_plan(Some("Qwen/Qwen3.5-0.8B"), 64, None, target, None).unwrap();
        let stance = fresh.stance.as_ref().unwrap();
        assert_eq!(stance.brake_layer.get(), 0);
        assert_eq!(stance.sensor_band.steps(), 1..=old_end);
        let new = fresh.lowered().bank_routing.as_ref().unwrap();
        assert!(new.declared_base_passthrough_banks.contains(&mode));
        assert!(!fresh.circuit.leaves().into_iter().any(|wire| wire.leaf_name().is_some_and(|name| name.starts_with("payload_probe_close_"))));

        let mut old = serde_json::to_value(&*fresh).unwrap();
        old["payload_diodes"].as_object_mut().unwrap().remove("omit_probe_closer");
        let legacy = LoweredSqlCircuitPlan::new(serde_json::from_value(old.clone()).unwrap(), fresh.topology().clone()).unwrap();
        assert!(legacy.lowered().bank_routing.as_ref().unwrap().steered_banks.contains(&mode));
        let legacy_sources: BTreeMap<_, _> = legacy.circuit.leaves().into_iter()
            .map(|wire| (wire.leaf_name().unwrap(), wire.trigger())).collect();
        assert_eq!(legacy_sources.keys().filter(|name| name.starts_with("payload_probe_close_")).count(), 1);
        for wire in fresh.circuit.leaves() {
            assert_eq!(legacy_sources[wire.leaf_name().unwrap()], wire.trigger());
        }
        let legacy_labels: BTreeSet<_> = legacy.native_measurement_duties().into_iter().map(|duty| duty.scoped).collect();
        assert!(fresh.native_measurement_duties().into_iter().all(|duty| legacy_labels.contains(&duty.scoped)));
        assert_eq!(serde_json::to_value(&*legacy).unwrap(), old);
        let archived = serde_json::to_value(&legacy).unwrap();
        assert_eq!(serde_json::to_value(serde_json::from_value::<LoweredSqlCircuitPlan>(archived.clone()).unwrap()).unwrap(), archived);

        let base = test_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 64, None, target, None).unwrap();
        assert!(base.lowered().bank_routing.as_ref().unwrap().steered_banks.contains(&mode));
        assert!(base.circuit.leaves().into_iter().any(|wire| wire.leaf_name().is_some_and(|name| name.starts_with("payload_probe_close_"))));
    }
}

#[test]
fn base_plan_hold_promotes_the_single_space_prefixed_checkpoint_token() {
    let tokenizer = test_tokenizer();
    let tokens = SqlRecipeTokens::resolve(&tokenizer).unwrap();
    let encoding = tokenizer.encode(" Hold", false).unwrap();
    assert_eq!(encoding.get_ids(), [tokens.plan_abstain.promote.get()]);
    let plan = test_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 8, Some(3), 7, None).unwrap();
    let ledge = plan.turn_framing.plan().unwrap().step_zero_induction_ledges
        .iter().find(|ledge| ledge.name == "plan_abstain_refusal_step0").unwrap();
    assert_eq!(ledge.promote_token_id, tokens.plan_abstain.promote);
}

#[test]
fn result_fork_uses_the_first_divergent_native_token_and_its_byte_interval() {
    let source: serde_json::Value = serde_json::from_slice(include_bytes!("../../tests/fixtures/sql_recipe_tokenizer.json")).unwrap();
    for (extra, expected_offset) in [(vec!["RETURN rows", "RETURN empty"],0usize), (vec!["R","ETURN"],2)] {
        let mut spec = source.clone();
        if expected_offset == 2 {
            spec["added_tokens"].as_array_mut().unwrap().retain(|token|token["content"]!="RETURN");
        }
        for text in extra {
            let id=spec["model"]["vocab"].as_object().unwrap().len();
            spec["model"]["vocab"][text]=id.into();
            spec["added_tokens"].as_array_mut().unwrap().push(serde_json::json!({"id":id,"content":text,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}));
        }
        let tokenizer = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).unwrap();
        let tokens=SqlRecipeTokens::resolve(&tokenizer).unwrap();
        assert_eq!(tokens.result_fork_offset,expected_offset);
        let result=shared_payload_span_diode_plan(&tokens).result_array_open_diode.unwrap();
        assert_eq!(result.fork_token_offset,expected_offset);
        assert_eq!(result.promote_token_id.get(),tokenizer.encode("RETURN rows\n",false).unwrap().get_ids()[expected_offset]);
    }
}

#[test]
fn bounded_placement_follows_scoped_twin_readers_and_bank_specific_motors() {
    use portia_compiler::cartridge_compile::gpu_fit::PayloadCorrectionDuty;
    use portia_compiler::ir::OrganRole;
    let post = test_plan(Some("Qwen/Qwen3.5-0.8B"), 8, Some(3), 7, None).unwrap();
    let base = test_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 8, Some(3), 7, None).unwrap();
    for (plan, post_think) in [(&post, true), (&base, false)] {
        let routing = plan.lowered().bank_routing.as_ref().unwrap();
        assert_eq!(routing.steered_banks.contains(&CartridgeBank::ThinkingStance), post_think);
        let measured=plan.native_measurement_duties();
        for mode in Mode::ALL {
            let payload = portia_core::MountPolicy::DynamicBank(CartridgeBank::ModePayload(mode));
            let repetition = SqlMeasurementDuty::ProseRepeatHeadwind { mode };
            let leaves: Vec<_> = measured.iter().filter(|leaf| leaf.duty.as_ref() == Some(&repetition)).collect();
            let terminal = matches!(mode, Mode::Ask | Mode::Abstain | Mode::Result);
            if terminal {
                assert_eq!(leaves.len(), 1);
                assert_eq!(leaves[0].mount, payload);
            } else {
                assert!(leaves.is_empty());
            }
            let plan_close = PayloadCorrectionDuty::PlanClose(mode);
            let leaf = measured.iter().find(|leaf| leaf.name == plan_close.leaf_name());
            assert_eq!(leaf.map(|leaf| leaf.mount), (terminal && !post_think).then_some(
                portia_core::MountPolicy::DynamicBank(CartridgeBank::ModePlan(mode))));
        }
        for (habit,name) in portia_core::domain::epistemic::CognitiveHabit::PRECOMMITMENT {
            assert_eq!(measured.iter().filter(|d|d.name==name && d.mount==portia_core::MountPolicy::DynamicBank(CartridgeBank::ThinkingStance)
                && d.duty==Some(SqlMeasurementDuty::PrecommitmentHabit{habit})).count(),usize::from(post_think));
        }
        for duty in [SqlMeasurementDuty::ColdUninspectedHeadwind,SqlMeasurementDuty::WarmPriorThoughtHeadwind] {
            assert_eq!(measured.iter().filter(|d|d.duty.as_ref()==Some(&duty) && d.mount==portia_core::MountPolicy::DynamicBank(CartridgeBank::ThinkingStance)).count(),usize::from(post_think));
        }
        let stance = plan.stance.as_ref().unwrap();
        assert!(plan.circuit.leaves().into_iter().filter(|w| w.leaf_name().is_some_and(|name| name.contains("/turn_")))
            .all(|w| matches!(w.organ(), Organ::ResidualRotation { .. })));
        if post_think {
            let mut registered = plan.clone();
            let motor = "emit_think_close/turn_1";
            let layer = LayerIndex::new(plan.target_layer);
            registered.record_motor_rails([(motor.to_owned(), layer)].into()).unwrap();
            let fractional: Vec<_> = registered.circuit.leaves().into_iter().filter(|w| matches!(w.organ(), Organ::MarginAssist { .. })).collect();
            assert_eq!(fractional.len(), 1);
            assert_eq!(fractional[0].leaf_name(), Some(motor));
            let measured = registered.circuit.placement_measurement_requests(stance.sensor_band.topology, 256, None).unwrap();
            let sites: BTreeSet<_> = measured.probes.iter().filter(|p| p.rule.ends_with(motor)).map(|p| p.site.layer).collect();
            assert_eq!(sites, [layer].into());
            assert!(registered.record_motor_rails([(motor.to_owned(), LayerIndex::new(0))].into()).is_err());

            let mut old = serde_json::to_value(plan).unwrap();
            old["domain_spec"]["stance"].as_object_mut().unwrap().remove("motor_rails");
            let mut historical: LoweredSqlCircuitPlan = serde_json::from_value(old.clone()).unwrap();
            assert!(historical.circuit.leaves().iter().any(|w| matches!(w.organ(), Organ::MarginAssist { .. })));
            historical.verify_motor_rails(Default::default()).unwrap();
            assert_eq!(historical.circuit, plan.circuit);
            assert_eq!(serde_json::to_value(historical).unwrap(), old);
        }
        let card = stance.clipboard.as_ref().unwrap();
        assert!(matches!(card.span_close,portia_arch::wire::PulseDriver::SemanticTwinDiode{..}));
        assert_eq!(card.slots.len(), 1);
        let clipboard_leaf = measured.iter().find(|leaf| leaf.duty == Some(SqlMeasurementDuty::PersistentClipboard)).unwrap();
        let mut document = portia_compiler::ir::IrDocument::new();
        document.serialize_circuit_json(&plan.circuit).unwrap();
        let published_slot = document.published_id(card.slots[0].id).unwrap();
        let clipboard_receivers = |require_all| {
            use portia_compiler::cartridge_compile::gpu_fit::{FitKernel, FitReceiver};
            let fit = elaborate::sql_fit_program(plan, require_all).unwrap();
            let mut kernels = fit.kernels.into_iter().filter(|k| matches!(k.kernel, FitKernel::SemanticDarkControl { .. }));
            let kernel = kernels.next().expect("the FK clipboard needs a physical controller");
            assert!(kernels.next().is_none());
            assert!(matches!(kernel.receivers.as_slice(), [FitReceiver::Clipboard { leaf, slot }]
                if *leaf == clipboard_leaf.scoped && *slot == published_slot));
            kernel.receivers
        };
        assert_eq!(clipboard_receivers(true), clipboard_receivers(false));
        for slot in &card.slots {
            use portia_arch::wire::deployment::recurrent::ShutterRole;
            let user = CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User);
            assert_eq!(slot.phase_roles.get(&user), Some(&ShutterRole::ClearOnly));
            assert_eq!(
                slot.phase_roles
                    .get(&CartridgeBank::ModePayload(Mode::Result)),
                Some(&ShutterRole::ClearOnly)
            );
            assert_eq!(
                slot.phase_roles
                    .get(&CartridgeBank::ModePayload(Mode::Read)),
                None
            );
        }
        let probes = plan
            .circuit
            .placement_measurement_requests(stance.sensor_band.topology, 256, None)
            .unwrap();
        let sensors: Vec<_> = probes
            .probes
            .iter()
            .filter(|probe| probe.role == OrganRole::Readability)
            .collect();
        let motors: Vec<_> = probes
            .probes
            .iter()
            .filter(|probe| probe.role == OrganRole::ActuatorTransmission)
            .collect();
        assert!(!sensors.iter().any(|p| p.rule.contains("read_only")));
        assert!(sensors.iter().any(|p| p.rule.ends_with("fk_restrict_latch")));
        assert!(sensors.iter().any(|p| p.rule.ends_with("fk_restrict_discharge")));
        assert!(sensors.iter().any(|p| p.rule.ends_with("fk_restrict_read")));
        assert!(sensors
            .iter()
            .any(|p| p.rule.ends_with("task_boundary_discharge")));
        assert!(motors
            .iter()
            .any(|p| p.rule.ends_with("turn_1") && !p.predecessor_groups.is_empty()));
        assert_eq!(
            motors.iter().any(|p| p.rule.contains("emit_think_close")),
            post_think
        );
        assert_eq!(
            sensors
                .iter()
                .any(|p| p.rule.contains("recognize_completed_thought")),
            post_think
        );
    }
}
