//! Greedy checkpoint measurements on one-edit quantitative covers. Every probe starts at clean KV.
use super::super::harvest_support::{
    QuantitativeBoundaryEvidence, QuantitativeBoundaryReceipt, QuantitativeStanceOmission,
};
use super::*;
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::StanceCollector,
    discovery::sibling_cov::SiblingObservationSplit,
};
use portia_core::domain::epistemic::{
    BoundaryEndpoint, BoundaryGrade, EpistemicEvidence, MinimalBoundaryTwin,
};
use portia_core::relay::protocol::sibling_deflation::GenerateRawTokensRequest;
use portia_worlds_extra::category::reduction::quantitative::QuantitativeSeed;
use portia_worlds_extra::category::{ModelObservation, TerminationVerdict};

#[derive(Default)]
pub(super) struct BoundaryRows {
    pub receipts: Vec<QuantitativeBoundaryReceipt>,
    pub stance_omissions: Vec<QuantitativeStanceOmission>,
    pub passes: Vec<Vec<f64>>,
    pub failures: Vec<Vec<f64>>,
    pub pass_residuals: Vec<Vec<f64>>,
    pub fail_residuals: Vec<Vec<f64>>,
}

impl BoundaryRows {
    pub(super) fn append(&mut self, mut other: Self) {
        self.receipts.append(&mut other.receipts);
        self.stance_omissions.append(&mut other.stance_omissions);
        self.passes.append(&mut other.passes);
        self.failures.append(&mut other.failures);
        self.pass_residuals.append(&mut other.pass_residuals);
        self.fail_residuals.append(&mut other.fail_residuals);
    }
    pub(super) fn add_gate_rows(&self, groups: &mut BTreeMap<HarvestSupervisionMode, GateRows>, exact_bf16_zero: bool) {
    for (i, edge) in self.receipts.iter().enumerate() {
        let on = &self.failures[i];
        let off = &self.passes[i];
        let distinct = if exact_bf16_zero { rows_bf16_separable(on, off) } else { rows_l2_distinct(on, off) };
        if distinct {
            let Some(mode) = HarvestSupervisionMode::from_boundary(edge) else { continue };
            groups.entry(mode).or_default().push(
                GateActivation { pre_mlp:on.clone(), residual: self.fail_residuals[i].clone(), cursor:Some(edge.fail.evidence.prompt_token_ids.clone().into()) },
                GateActivation { pre_mlp:off.clone(), residual: self.pass_residuals[i].clone(), cursor:Some(edge.pass.evidence.prompt_token_ids.clone().into()) },
                &edge.fail.seed.root, HarvestPack::Quantitative(edge.flipped_axis), HarvestFitWitness::Quantitative { boundary_row: i }, CorrectionObservation::Incoming);
        }
    }
    }
}

impl HarvestCapture<'_> {
    fn quantitative_probe(
        &self,
        worker: &mut StdioQwenWorkerClient,
        seed: &QuantitativeSeed,
        world: &portia_worlds_extra::category::CategoryWorldSpec,
        prompt: &str,
        capture_residual: bool,
    ) -> Result<(
        BoundaryGrade<QuantitativeBoundaryEvidence>,
        portia_core::CapturedLayerState,
    )> {
        let formatted = self.prompt_style.render_prompt(prompt, "")?;
        let slot = "default";
        let prefill = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: NormalizedWireChunk::from_user_prompt_envelope(&formatted),
            token_batches: Vec::new(),
            reset_kv: true,
            capture_layers: vec![self.inspect_layer],
            capture_sites: Vec::new(),
            capture_residual,
        };
        let WorkerResponse::Prefilled {
            token_ids,
            mut captured_layers,
            ..
        } = worker.query_stdio_worker_on_slot(Some(slot), &prefill)?
        else {
            bail!("unexpected quantitative boundary prefill response")
        };
        ensure!(!token_ids.is_empty(), "empty quantitative boundary prefill");
        let state = captured_layers
            .remove(&LayerIndex::new(self.inspect_layer))
            .context("missing requested boundary prompt-end activation")?;
        let max_new_tokens = 128;
        let generate = WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some(slot.into()),
                prefix_slot_id: Some(slot.into()),
                max_new_tokens,
                stop_token_ids: self.stop_tokens.stop_ids(true),
                ..Default::default()
            },
        };
        let WorkerResponse::GeneratedRawTokens { reply } =
            worker.query_stdio_worker_on_slot(Some(slot), &generate)?
        else {
            bail!("unexpected quantitative boundary generation response")
        };
        let observation = ModelObservation::from_generation(
            self.stop_tokens,
            reply.text,
            reply.emitted_token_ids,
            reply.stop_reason,
            GenerationTokenBudget(max_new_tokens),
        );
        Ok((grade_boundary(seed, world, token_ids, observation)?, state))
    }

    fn observe_stance(
        &self,
        worker: &mut StdioQwenWorkerClient,
        seed: &QuantitativeSeed,
        pack: HarvestPack,
        split: SiblingObservationSplit,
        collector: &mut StanceCollector,
    ) -> Result<Option<QuantitativeStanceOmission>> {
        if self.post_think {
            return self.observe_thinking_stance(worker, seed, pack, split, collector);
        }
        if !seed
            .evidence()?
            .epistemic_reading()
            .habits
            .contains(&collector.habit())
        {
            return Ok(None);
        }
        let (world, rendered) = seed.instantiate()?;
        collector.observe(
            serde_json::to_string(&seed.root)?,
            split,
            &rendered.user_prompt,
            |prompt| {
                let (grade, state) = self.quantitative_probe(worker, seed, &world, prompt, true)?;
                let grade = match grade {
                    BoundaryGrade::Pass(e) => BoundaryGrade::Pass(e.witness),
                    BoundaryGrade::Fail(e) => BoundaryGrade::Fail(e.witness),
                    BoundaryGrade::Inapplicable => BoundaryGrade::Inapplicable,
                };
                Ok((grade, state))
            },
        )?;
        Ok(None)
    }

    /// Select InternalDev worlds by the same generator coordinates and native habit predicate,
    /// independently of the checkpoint's raw or scaffolded answers.
    pub(super) fn collect_stance_guards(
        &self,
        worker: &mut StdioQwenWorkerClient,
        roots: usize,
        collector: &mut StanceCollector,
    ) -> Result<Vec<QuantitativeStanceOmission>> {
        let mut omissions = Vec::new();
        for index in 0..roots {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Reduction,
                self.seed,
                index as u64,
            );
            let (pair, _) = generate_quantitative_twin(root, index, self.magnitude_band)?;
            let seed = QuantitativeSeed::from_tape(&pair.right_tape)?;
            if let Some(cell) = self.observe_stance(
                worker, &seed, HarvestPack::of(&pair), SiblingObservationSplit::DevGuard, collector,
            )? {
                omissions.push(cell);
            }
        }
        Ok(omissions)
    }

    pub(super) fn mine_quantitative_boundaries<'a>(
        &self,
        worker: &mut StdioQwenWorkerClient,
        pairs: impl Iterator<Item = &'a TwinPair>,
        mut stance: Option<&mut StanceCollector>,
    ) -> Result<BoundaryRows> {
        let mut boundaries = BoundaryRows::default();
        if self.world_source != WsmWorldSource::Quantitative {
            return Ok(boundaries);
        }
        for pair in pairs {
            ensure!(
                pair.root_id.partition.permits_primary_fit_or_dev_render(),
                "sealed quantitative roots cannot enter harvest"
            );
            let seed = QuantitativeSeed::from_tape(&pair.right_tape)?;
            if let Some(collector) = stance.as_deref_mut() {
                ensure!(pair.root_id.partition.is_allowed_for_fit(), "stance fitting requires CalibrationFit");
                if let Some(cell) = self.observe_stance(
                    worker,
                    &seed,
                    HarvestPack::of(pair),
                    SiblingObservationSplit::CalibrationFit,
                    collector,
                )? {
                    boundaries.stance_omissions.push(cell);
                }
            }
            let portia_worlds_extra::category::TwinMorphism::Reduction(
                portia_worlds_extra::category::ReductionTwinKind::Quantitative { family, .. }
            ) = pair.morphism else { bail!("quantitative pair lacks a family intervention") };
            let source = portia_worlds_extra::category::reduction::quantitative::QuantitativeFamilyBoundary::new(family);
            let mut initial_verdict = None;
            let twin = source.mine(seed, |candidate| {
                let (world, prompt) = candidate.instantiate()?;
                let (evidence, state) =
                    self.quantitative_probe(worker, candidate, &world, &prompt.user_prompt, true)?;
                let activation = GateActivation::captured(&state).context("quantitative probe omitted the paired residual")?;
                Ok::<_, anyhow::Error>(match evidence {
                    BoundaryGrade::Pass(e) => BoundaryGrade::Pass((e, activation)),
                    BoundaryGrade::Fail(e) => {
                        let original = initial_verdict.get_or_insert_with(|| e.verdict.clone());
                        if original == &e.verdict { BoundaryGrade::Fail((e, activation)) }
                        else { BoundaryGrade::Inapplicable }
                    }
                    BoundaryGrade::Inapplicable => BoundaryGrade::Inapplicable,
                })
            }, |(fail, _), (pass, _)| fail.prompt_token_ids != pass.prompt_token_ids)?;
            if let Some(twin) = twin {
                let (pass, activation) = twin.pass.evidence;
                boundaries.passes.push(activation.pre_mlp);
                boundaries.pass_residuals.push(activation.residual);
                let (fail, activation) = twin.fail.evidence;
                boundaries.failures.push(activation.pre_mlp);
                boundaries.fail_residuals.push(activation.residual);
                boundaries.receipts.push(MinimalBoundaryTwin {
                    pass: BoundaryEndpoint {
                        seed: twin.pass.seed,
                        evidence: pass,
                    },
                    fail: BoundaryEndpoint {
                        seed: twin.fail.seed,
                        evidence: fail,
                    },
                    flipped_axis: twin.flipped_axis,
                });
            }
        }
        Ok(boundaries)
    }
}

fn grade_boundary(
    seed: &QuantitativeSeed,
    world: &portia_worlds_extra::category::CategoryWorldSpec,
    prompt_token_ids: Vec<u32>,
    observation: ModelObservation,
) -> Result<BoundaryGrade<QuantitativeBoundaryEvidence>> {
    let verdict = StandardCategoryGrader.grade_world(
        world,
        &observation,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    if observation.emitted_token_ids.is_empty()
        || verdict.scoreability != Scoreability::CertificateVerified
        || verdict.termination != TerminationVerdict::CleanStop
    {
        return Ok(BoundaryGrade::Inapplicable);
    }
    let passed = verdict.is_strict_pass();
    let witness = seed.evidence()?;
    let reading = witness.epistemic_reading();
    let evidence = QuantitativeBoundaryEvidence {
        prompt_token_ids,
        observation,
        verdict,
        witness,
        reading,
    };
    Ok(if passed {
        BoundaryGrade::Pass(evidence)
    } else {
        BoundaryGrade::Fail(evidence)
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use super::*;
    use portia_worlds_extra::category::reduction::quantitative::QuantitativeTwinFamily;
    use portia_worlds_extra::category::{
        synthesize_reference_reduction_observation, CategoryWorldSpec,
    };

    #[test]
    fn quantitative_thinking_entry_tracks_qwen_instruct_tuning() {
        for (identity, thinking_entry) in [
            ("Qwen/Qwen3.5-0.8B-Base", false),
            ("Qwen/Qwen3.5-0.8B", true),
            ("Qwen/Qwen3-4B-Base", false),
            ("Qwen/Qwen3-4B", true),
            (ModelFamily::INKLING_2_MINI_ID, false),
            ("example/custom-checkpoint", false),
        ] {
            let family = ModelFamily::parse_flexible(identity).unwrap();
            assert_eq!(measures_thinking_entry(&family), thinking_entry, "{identity}");
        }
    }

    #[test]
    fn quantitative_greedy_checkpoint_cover_keeps_records_and_prompt_end_rows_on_their_measured_sides(
    ) {
        let stop_tokens = crate::wsm_cli::tests::qwen_stops(64);
        let prompt_style =
            CheckpointChatTemplateStyle::from_profile(&stop_tokens, Some("Qwen/Qwen3-0.6B-Base"))
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Reduction,
            94,
            1,
        );
        let (initial, _) = generate_quantitative_twin(root, 0, MagnitudeProfile::Mixed).unwrap();
        let mut seed = QuantitativeSeed::from_tape(&initial.left_tape).unwrap();
        seed.extreme = false;
        seed.debit_first = false;
        seed.scaled = false;
        seed.distractor = false;
        let (pair, prompts) = seed
            .twin(QuantitativeTwinFamily::RelevantDistractor)
            .unwrap();
        let CategoryWorldSpec::Reduction(world) = &pair.left else {
            panic!("expected a reduction")
        };
        let answer = synthesize_reference_reduction_observation(world).response_text;
        let formatted = |user: &str| prompt_style.render_prompt(user, "").unwrap();
        let CategoryWorldSpec::Reduction(assisted_world) = &pair.right else {
            unreachable!()
        };
        let assisted_answer =
            synthesize_reference_reduction_observation(assisted_world).response_text;
        let scaffold = "offline calibration instruction";
        let mut lookup = BTreeMap::from([
            (
                formatted(&format!("{}\n{scaffold}", prompts.right.user_prompt)),
                (303, assisted_answer),
            ),
            (formatted(&prompts.left.user_prompt), (101, answer)),
            (
                formatted(&prompts.right.user_prompt),
                (202, "#### 99999999999".to_owned()),
            ),
        ]);
        for i in 0..2 {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Reduction,
                94,
                i,
            );
            let (dev, rendered) =
                generate_quantitative_twin(root, i as usize, MagnitudeProfile::Mixed).unwrap();
            let CategoryWorldSpec::Reduction(world) = &dev.right else {
                unreachable!()
            };
            let answer = synthesize_reference_reduction_observation(world).response_text;
            let marker = 400 + i * 100;
            lookup.insert(
                formatted(&rendered.right.user_prompt),
                (
                    marker,
                    if i == 0 {
                        answer.clone()
                    } else {
                        "#### 99999999999".into()
                    },
                ),
            );
            lookup.insert(
                formatted(&format!("{}\n{scaffold}", rendered.right.user_prompt)),
                (marker + 1, answer),
            );
        }
        let lookup_path = dir.path().join("lookup.json");
        fs::write(&lookup_path, serde_json::to_vec(&lookup).unwrap()).unwrap();
        let script_path = dir.path().join("worker.py");
        fs::write(
            &script_path,
            r#"import json, sys
lookup = json.load(open(sys.argv[1], encoding="utf-8"))
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "prefill":
        assert req["reset_kv"] and req["capture_layers"] == [1]
        marker, answer = lookup[req["text"]]
        state = {"pre_mlp":[float(marker)]}
        if req.get("capture_residual"):
            state["residual"] = [float(marker + 1)]
        response = {"status":"prefilled", "token_ids":[marker], "captured_layers":{"1":state}}
    elif req["op"] == "generate_raw_tokens":
        raw = req.get("request", req)
        assert raw["temperature"] == 0.0 and raw["prefix_slot_id"] == "default"
        response = {"status":"generated_raw_tokens", "emitted_token_ids":[11,64], "text":answer,
                    "stop_reason":{"kind":"stop_token", "token_id":64}, "seq_len_after":3}
    else:
        raise ValueError(req["op"])
    print(json.dumps(response), flush=True)
"#,
        )
        .unwrap();
        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?} {:?}",
            script_path, lookup_path,
        ))
        .unwrap();
        let capture = HarvestCapture {
            post_think: false,
            prompt_style,
            stop_tokens: &stop_tokens,
            inspect_layer: 1,
            seed: 94,
            lanes: 2,
            world_source: WsmWorldSource::Quantitative,
            magnitude_band: MagnitudeProfile::Mixed,
            exact_bf16_zero: false,
            protect_stock_pass_stems: false,
            equation_trigger_cursor: false,
            local_bpe: None,
            sidecar_dir: dir.path(),
            capture_path: &dir.path().join("capture.json"),
        };
        use portia_compiler::{
            cartridge_compile::category_v2::stance_capture::StanceProbeConfig,
            discovery::epistemic::stance::StanceDomain,
        };
        let out_json = dir.path().join("math.json");
        let mut stance = StanceCollector::new(
            StanceProbeConfig {
                habit: portia_core::domain::epistemic::CognitiveHabit::InspectBeforeCommitting,
                scaffold: scaffold.into(),
                within_domain_ridge: 0.1,
                out_json: out_json.clone(),
            },
            StanceDomain::Math,
            "revision".into(),
            1,
        )
        .unwrap();
        let measurements = capture
            .mine_quantitative_boundaries(&mut worker, std::iter::once(&pair), Some(&mut stance))
            .unwrap();
        capture
            .collect_stance_guards(&mut worker, 2, &mut stance)
            .unwrap();
        stance.finish().unwrap();
        let json = fs::read_to_string(out_json).unwrap();
        assert!(!json.contains(scaffold));
        let fragment: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            fragment["capture"]["pairs"][0]["scaffolded"]["verdict"],
            "pass"
        );
        assert_eq!(
            fragment["guard_outcomes"]["math"],
            serde_json::json!({"rescued":1,"regressed":0,"unchanged_pass":1,"unchanged_fail":0})
        );
        let receipt = &fragment["sidecar"];
        let (_, rows) = bind_and_verify_activation_sidecar(
            &dir.path()
                .join(receipt["sidecar_rel_path"].as_str().unwrap()),
            receipt["raw_safetensors_sha256"].as_str(),
            receipt["logical_capture_sha256"].as_str(),
        )
        .unwrap();
        assert_eq!(rows["stance.raw_pre_mlp.1"], [[202.], [400.], [500.]]);
        assert_eq!(rows["stance.raw_residual.1"], [[203.], [401.], [501.]]);
        assert_eq!(
            rows["stance.scaffolded_residual.1"],
            [[304.], [402.], [502.]]
        );
        assert_eq!(measurements.passes, vec![vec![101.]]);
        assert_eq!(measurements.failures, vec![vec![202.]]);
        let [receipt] = measurements.receipts.as_slice() else {
            panic!("expected one measured cover")
        };
        assert_eq!(
            receipt.flipped_axis,
            QuantitativeTwinFamily::RelevantDistractor
        );
        assert_eq!(receipt.pass.seed, seed);
        assert_eq!(receipt.pass.evidence.prompt_token_ids, [101]);
        assert_eq!(receipt.fail.evidence.prompt_token_ids, [202]);
        assert!(!receipt.fail.evidence.verdict.is_strict_pass());
        assert!(receipt.pass.evidence.verdict.is_strict_pass());
        // One stochastic split must not consume the independent greedy label.
        let stochastic = HarvestSupervisionMode::StochasticRescue;
        let mut groups = BTreeMap::<_, GateRows>::new();
        groups.entry(stochastic).or_default().push(GateActivation {cursor:None, pre_mlp:vec![-4.0], residual:vec![3.0]}, GateActivation {cursor:None, pre_mlp:vec![2.0], residual:vec![3.0]}, &pair.root_id, HarvestPack::of(&pair),
            HarvestFitWitness::Sibling { pair_id: "stochastic".into() },
            CorrectionObservation::BlockOutput { on: vec![-5.0], off: vec![3.0] });
        let mut held_out = pair.root_id.clone();
        held_out.partition = CategoryPartition::InternalDev;
        groups.get_mut(&stochastic).unwrap().push(
            GateActivation { cursor: None, pre_mlp: vec![100.0], residual: vec![100.0] },
            GateActivation { cursor: None, pre_mlp: vec![-100.0], residual: vec![-100.0] },
            &held_out, HarvestPack::of(&pair), HarvestFitWitness::Sibling { pair_id: "guard".into() },
            CorrectionObservation::BlockOutput { on: vec![900.0], off: vec![-900.0] },
        );
        // Identical pre-normalization residuals cannot set the rescue readout. The two
        // supervision modes can use this same measured block output with opposite polarity.
        let observed = groups.get_mut(&stochastic).unwrap();
        assert_eq!(observed.readout(stochastic, 1).unwrap(), [1.0]);
        assert_eq!(observed.readout(HarvestSupervisionMode::EquationStyle, 1).unwrap(), [-1.0]);
        std::mem::swap(&mut observed.on_block_outputs, &mut observed.off_block_outputs);
        assert_eq!(observed.readout(stochastic, 1).unwrap(), [-1.0]);
        std::mem::swap(&mut observed.on_block_outputs, &mut observed.off_block_outputs);
        measurements.add_gate_rows(&mut groups, false);
        let (circuit, obligations) = supervision::declare_subcones(&groups, supervision::HarvestHosts {inspect:1, sequence:None}, 1, false, false).unwrap();
        let stages = circuit.capture_plan().unwrap().stages;
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].triggers.len(), 2);
        assert_eq!(obligations.len(), 2);
        for (name, expected) in [("isolate_distractors", -1.0), ("stochastic_rescue", 1.0)] {
            assert_eq!(obligations.iter().find(|o| o.obligation_id == name).unwrap().target_readout_vector, [expected]);
        }
        // Drive the native, quota-checking fitter with both kinds of observation
        // from one physical world. Both leaves may fit, but world support is one.
        let mut mats = BTreeMap::new();
        for (mode, group) in &groups {
            for (role, rows) in [("positive_activations", &group.on), ("negative_activations", &group.off),
                ("positive_residuals", &group.on_residuals), ("negative_residuals", &group.off_residuals)] {
                mats.insert(format!("{}.{role}", mode.obligation()), rows.as_slice());
            }
            if !group.on_block_outputs.is_empty() {
                mats.insert(format!("{}.positive_post_mlp_residuals", mode.obligation()), group.on_block_outputs.as_slice());
                mats.insert(format!("{}.negative_post_mlp_residuals", mode.obligation()), group.off_block_outputs.as_slice());
            }
        }
        let sc = dir.path().join("observed.safetensors");
        write_sidecar_atomic(&sc, &mats).unwrap();
        let (binding, _) = bind_and_verify_activation_sidecar(&sc, None, None).unwrap();
        let plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            topology: Some(portia_compiler::ir::PlanTopologyWitness {
                compatibility: portia_core::CheckpointCompatibilityKey::new("fixture", &"a".repeat(64), &"b".repeat(64), portia_core::ComputeDtype::Bfloat16, None).unwrap(),
                rmsnorm_convention: portia_core::RmsNormWeightConvention::DirectWeight,
                query_layout: portia_core::QueryLayout::Plain,
                layer_attention_kinds: vec![portia_core::LayerAttentionKind::FullGqa; 2],
                passthrough_rotary_dim: 0,
                tie_word_embeddings: false,
            }),
            placement: CircuitPlacementKind::StaticHfSafetensors { static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 } },
            fitting: Some(supervision::fit_program(WsmWorldSource::Quantitative, supervision::HarvestHosts {inspect:1, sequence:None}, false)),
            bank_routing: None, sidecar_bindings: vec![binding], capture_stages: stages,
            circuit: Some(circuit), domain_spec: CircuitDomainSpec::CategoryReduction { stratum_filter: None, require_exact_bf16_zero: false },
        };
        let mut evidence = supervision::fit_evidence(&groups);
        supervision::attach_histories(&mut evidence, &groups, &Default::default(), supervision::HarvestHosts {inspect:1,sequence:None}).unwrap();
        let replay = &evidence.physical_histories;
        let seen: Vec<_> = replay.rows["isolate_distractors"].iter().map(|r| &replay.tapes[r.unwrap()]).collect();
        assert_eq!(seen[0].spans[0].token_ids, [202]);
        assert_eq!(seen[1].spans[0].token_ids, [101]);
        assert!(replay.rows["stochastic_rescue"].iter().all(Option::is_none));
        let capture_path = dir.path().join("harvest.json");
        let gate = &groups[&stochastic];
        use portia_compiler::discovery::sibling_cov::GuardSideObservation;
        let sibling_pairs = ["stochastic", "guard"].iter().enumerate().map(|(i,name)| {
            let positive = gate.on[i].clone();
            let negative = gate.off[i].clone();
            SiblingPairObservation { pair_id: name.to_string(), layer_idx: Some(1), hook_point: Some(LayerHookPoint::PreMlpNormalized),
                world_weight: 1.0, post_means: None, capture: if i == 0 {
                    SiblingCapture::PreDecision(StrictPreDecisionPair { offset: 0, positive, negative })
                } else {
                    SiblingCapture::DevGuard { offset: Some(0), observations: GuardSideObservation::Both { positive, negative } }
                }
            }
        }).collect();
        let capture = CategoryV2CompileInputSpec {
            plan: PlanInput::Nested { lowered_circuit_plan_v2: plan.clone() },
            options: CategoryCompileOptions {
                activations_safetensors: Some(sc.file_name().unwrap().to_str().unwrap().into()),
                fit_evidence: evidence.clone(), sibling_pairs, slot_obligations: obligations.clone(), ..Default::default()
            },
        };
        fs::write(&capture_path, serde_json::to_vec(&capture).unwrap()).unwrap();
        let source = portia_compiler::cartridge_compile::gpu_fit::FitSource {
            plan: &plan, input: &capture_path, base_intermediate_size: 8, widened_slots: 4,
            checkpoint_revision: "fixture", evidence: &evidence, placement:None, obligations:&[],
            scoped_gates: capture.validate_scoped_siblings(&capture_path).unwrap(),
        };
        let prepared = portia_compiler::cartridge_compile::gpu_fit::prepare_fit(&source,
            portia_arch::wire::fitting::CompilationMode::WindTunnelRapid, dir.path()).unwrap();
        assert_eq!(prepared.request.stages.len(), 2);
        assert!(matches!(prepared.outcomes["trust_verified_magnitude"], portia_arch::wire::fitting::FitDisposition::Omitted { .. }));
        assert_eq!(prepared.packs.len(), 1);
        assert_eq!(prepared.packs["relevant_distractor"].fit.len(), 1);
        assert_eq!(prepared.packs["relevant_distractor"].guard.len(), 1);
        let mut erased = evidence.clone();
        erased.physical_histories.rows.remove("stochastic_rescue");
        let lost = portia_compiler::cartridge_compile::gpu_fit::FitSource {
            evidence: &erased, scoped_gates: capture.validate_scoped_siblings(&capture_path).unwrap(),
            ..source
        };
        let error = portia_compiler::cartridge_compile::gpu_fit::prepare_fit(
            &lost, portia_arch::wire::fitting::CompilationMode::WindTunnelRapid, dir.path())
            .err().expect("erased replay classification must fail");
        assert!(format!("{error:#}").contains("missing replay classification"));
        let mut mislabeled = evidence.clone();
        for row in mislabeled.stages.get_mut("stochastic_rescue").unwrap() {
            row.world_id = format!("other/{}", row.world_id);
        }
        let wrong = portia_compiler::cartridge_compile::gpu_fit::FitSource { evidence: &mislabeled, ..source };
        let error = portia_compiler::cartridge_compile::gpu_fit::prepare_fit(
            &wrong, portia_arch::wire::fitting::CompilationMode::WindTunnelRapid, dir.path())
            .err().expect("forged root must fail");
        assert!(format!("{error:#}").contains("evidence label differs from the verified sibling cursor"));
        // The same measured root produces genuine per-family candidate leaves. Later
        // steps have physical predecessor groups and no borrowed first-step fit rows.
        for count in 2..=4 {
            let hosts = supervision::HarvestHosts::new(WsmWorldSource::Quantitative, 8, 1, Some(count)).unwrap();
            let (declared, observed) = supervision::declare_subcones(&groups, hosts, 1, false, false).unwrap();
            let topo = hosts.sequence.unwrap().0.topology;
            let req = declared.placement_measurement_requests(topo, 2 * groups.len(), None).unwrap();
            let mut logical = supervision::fit_evidence(&groups);
            supervision::attach_histories(&mut logical, &groups, &Default::default(), hosts).unwrap();
            for i in 2..=count {
                let downstream = format!("isolate_distractors_turn_{i}");
                assert_eq!(logical.physical_histories.rows[&downstream], logical.physical_histories.rows["isolate_distractors"]);
                assert_eq!(logical.stages[&downstream], logical.stages["isolate_distractors"]);
                assert!(!mats.contains_key(&format!("{downstream}.positive_activations")));
            }
            assert_eq!(req.feasible.len(), 1);
            assert_eq!(req.probes.len(), usize::from(count) * groups.len());
            for p in req.probes {
                let measured = observed.iter().any(|o| o.obligation_id == p.rule);
                assert_eq!(p.site.layer.get() == 1, measured);
                assert_eq!(p.predecessor_groups.is_empty(), measured);
                assert_eq!(p.role, portia_compiler::ir::OrganRole::ActuatorTransmission);
                assert_eq!(supervision::fit_evidence(&groups).stages.contains_key(&p.rule), measured);
            }
            assert!(observed.iter().all(|o| o.write_scale == 4f64.to_radians()));
        }
        assert!(supervision::HarvestHosts::new(WsmWorldSource::Quantitative, 3, 2, Some(2)).is_err());
        let greedy = groups.remove(&HarvestSupervisionMode::IsolateDistractor).unwrap();
        assert_eq!(greedy.on, measurements.failures);
        assert_eq!(greedy.off, measurements.passes);
        let derived = greedy.receipt(HarvestSupervisionMode::IsolateDistractor);
        assert_eq!(derived.habit, Some(portia_core::domain::epistemic::CognitiveHabit::IsolateDistractors));
        assert_eq!(derived.rows[0].root, pair.root_id);
        let json = serde_json::to_vec(receipt).unwrap();
        let restored: QuantitativeBoundaryReceipt = serde_json::from_slice(&json).unwrap();
        assert_eq!(restored, *receipt);
    }
}
