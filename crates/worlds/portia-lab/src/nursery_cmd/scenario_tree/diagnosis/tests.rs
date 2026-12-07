use super::*;
use crate::nursery_cmd::scenario_tree::{
    node_runner::{execute_single_scenario_node, NodeParentFrontier},
    ProceduralTreeRunConfig, ProceduralTreeSweepReport, ReportSchemaVersion,
    ScenarioEpisodeTreeReceipt, StratifiedBucketAccumulator,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
};
use anyhow::Result;
use portia_nursery::procedural_sql::{
    build_development_eval_portfolio_for_channel, InteractionChannel, NodeOracleSpec,
    NurseryDatabaseSweep, ResolutionLocus, ScenarioBranchTree,
};
use portia_runtime::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance,
    SampledTokenOutcome, ThinkingSampling, WorkerTransport,
};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, PartialEq, Eq)]
enum FaultScenario {
    PureRouter,
    HandoffIncompatibility,
    PlanOrPayload,
}

struct ScriptedClaimCWorker {
    scenario: FaultScenario,
    policy: BankResolutionPolicy,
    active_slot: String,
    slots: BTreeMap<String, Vec<(CartridgeBank, String)>>,
    clone_calls: usize,
    pending_tokens: VecDeque<(u32, String)>,
    probe_sql: String,
    reference_sql: String,
    wrong_sql: String,
    next_tid: u32,
    tok_to_piece: BTreeMap<u32, String>,
    piece_to_tok: BTreeMap<String, u32>,
}

impl ScriptedClaimCWorker {
    fn new(scenario: FaultScenario, probe_sql: String, reference_sql: String, wrong_sql: String) -> Self {
        let mut w = Self {
            scenario,
            policy: BankResolutionPolicy::AllRequestedMounted,
            active_slot: "job0".to_owned(),
            slots: BTreeMap::from([("job0".to_owned(), Vec::new())]),
            clone_calls: 0,
            pending_tokens: VecDeque::new(),
            probe_sql,
            reference_sql,
            wrong_sql,
            next_tid: 100,
            tok_to_piece: BTreeMap::new(),
            piece_to_tok: BTreeMap::new(),
        };
        for m in Mode::ALL {
            w.intern(&format!(" {}]", m.as_str()));
        }
        w.intern("\n");
        w
    }

    fn intern(&mut self, piece: &str) -> u32 {
        if let Some(&id) = self.piece_to_tok.get(piece) {
            return id;
        }
        let id = self.next_tid;
        self.next_tid += 1;
        self.piece_to_tok.insert(piece.to_owned(), id);
        self.tok_to_piece.insert(id, piece.to_owned());
        id
    }

    fn slot_entries(&self) -> &[(CartridgeBank, String)] {
        self.slots
            .get(&self.active_slot)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn slot_wire(&self) -> String {
        self.slot_entries()
            .iter()
            .map(|(_, text)| text.as_str())
            .collect()
    }

    fn slot_has_non_base_history_before_current_turn(&self) -> bool {
        let entries = self.slot_entries();
        let turn_open = "<|im_start|>assistant\n<think>\n";
        let cutoff = entries
            .iter()
            .rposition(|(_, t)| t == turn_open)
            .unwrap_or(entries.len());
        entries[..cutoff]
            .iter()
            .any(|(bank, _)| *bank != CartridgeBank::Base)
    }

    fn tool_obs_count(&self) -> usize {
        self.slot_entries()
            .iter()
            .filter(|(_, text)| text.contains("<tool_response>"))
            .count()
    }

    fn enqueue_pieces(&mut self, pieces: &[&str]) {
        for p in pieces {
            let tid = self.intern(p);
            self.pending_tokens.push_back((tid, (*p).to_owned()));
        }
    }

    fn plan_turn_queue(&mut self, phase: RelayPhase) {
        if !self.pending_tokens.is_empty() {
            return;
        }
        let wire = self.slot_wire();
        let obs_count = self.tool_obs_count();
        match phase {
            RelayPhase::ThinkingBody => {
                self.enqueue_pieces(&["Check state.", "</think>"]);
            }
            RelayPhase::ModeLabel => {
                let mode = if obs_count == 0 {
                    Mode::Probe
                } else if obs_count == 1 {
                    match self.scenario {
                        FaultScenario::PureRouter => Mode::Abstain,
                        FaultScenario::HandoffIncompatibility | FaultScenario::PlanOrPayload => {
                            Mode::Read
                        }
                    }
                } else {
                    Mode::Result
                };
                let label = format!(" {}]", mode.as_str());
                self.enqueue_pieces(&[&label]);
            }
            RelayPhase::PlanBody => {
                self.enqueue_pieces(&["Execute step.", "\n"]);
            }
            RelayPhase::PayloadBody => {
                if wire.ends_with("<result>\n") {
                    self.enqueue_pieces(&[
                        "RETURN rows\nSummary: Verified records.",
                        "\n</result>",
                    ]);
                } else if wire.ends_with("<to_user>\n") {
                    self.enqueue_pieces(&[
                        "Cannot complete request right now.",
                        "\n</to_user>",
                    ]);
                } else {
                    let sql = if obs_count == 0 {
                        self.probe_sql.clone()
                    } else {
                        match self.scenario {
                            FaultScenario::PureRouter => self.reference_sql.clone(),
                            FaultScenario::HandoffIncompatibility => {
                                if self.slot_has_non_base_history_before_current_turn() {
                                    self.wrong_sql.clone()
                                } else {
                                    self.reference_sql.clone()
                                }
                            }
                            FaultScenario::PlanOrPayload => self.wrong_sql.clone(),
                        }
                    };
                    self.enqueue_pieces(&[&sql, "\n</sql>"]);
                }
            }
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => {}
        }
    }
}

impl WorkerTransport for ScriptedClaimCWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.policy.clone()
    }

    fn provenance(&self) -> RuntimeProvenance {
        let mut p = RuntimeProvenance::default();
        p.qwen_thinking_tokens = Some(portia_core::bpe::QwenThinkingTokens::QWEN35);
        p
    }

    fn active_kv_slot_id(&self) -> &str {
        &self.active_slot
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = kv_slot.to_owned();
        self.slots.entry(self.active_slot.clone()).or_default();
        self.pending_tokens.clear();
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> portia_runtime::Result<bool> {
        let Some(src) = self.slots.get(src_slot).cloned() else {
            return Ok(false);
        };
        self.clone_calls += 1;
        self.slots.insert(dst_slot.to_owned(), src);
        Ok(true)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        _role: Option<CartridgeBank>,
        _spans: Vec<portia_core::exo::ReplaySuffixSpan>,
    ) -> portia_runtime::Result<ClonedKvSlotOutcome> {
        let existed = self.clone_kv_slot(src, dst)?;
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: src.to_owned(),
            dst_kv_slot: dst.to_owned(),
            existed,
            reprefilled: false,
            seq_len: 0,
            prefix_sha256: None,
        })
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> portia_runtime::Result<bool> {
        Ok(self.slots.remove(kv_slot).is_some())
    }

    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        self.slots.insert(self.active_slot.clone(), Vec::new());
        self.pending_tokens.clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
        self.pending_tokens.clear();
        Ok(())
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        disp: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<PrefillOutcome> {
        if disp.should_reset_kv() {
            self.slots.insert(self.active_slot.clone(), Vec::new());
        }
        let text = chunk.as_str().to_owned();
        let tid = if text == "</think>" {
            portia_core::bpe::QwenThinkingTokens::QWEN35.think_close
        } else {
            self.intern(&text)
        };
        self.slots
            .entry(self.active_slot.clone())
            .or_default()
            .push((bank, text));
        Ok(PrefillOutcome {
            token_ids: vec![tid],
            top_token_ids: Vec::new(),
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        })
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        _pen: PenOwner,
        batches: &[Vec<u32>],
        disp: KvPrefillDisposition,
    ) -> portia_runtime::Result<()> {
        if disp.should_reset_kv() {
            self.slots.insert(self.active_slot.clone(), Vec::new());
        }
        for batch in batches {
            for &tid in batch {
                let text = if tid == portia_core::bpe::QwenThinkingTokens::QWEN35.think_close {
                    "</think>".to_owned()
                } else {
                    self.tok_to_piece.get(&tid).cloned().unwrap_or_default()
                };
                self.slots
                    .entry(self.active_slot.clone())
                    .or_default()
                    .push((bank, text));
            }
        }
        Ok(())
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed: Option<Vec<u32>>,
        _grammar: Option<GrammarCartridgeSpec>,
        _sampling: Option<ThinkingSampling>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
        self.plan_turn_queue(phase);
        let (tid, piece) = self
            .pending_tokens
            .pop_front()
            .expect("scripted token available");
        let token_id = if piece == "</think>" {
            portia_core::bpe::QwenThinkingTokens::QWEN35.think_close
        } else {
            tid
        };
        Ok(SampledTokenOutcome {
            token_id,
            token_piece: piece,
            token_ids: vec![token_id],
            top_token_ids: Vec::new(),
        })
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<ConsumeTokenOutcome> {
        let piece = if token_id == portia_core::bpe::QwenThinkingTokens::QWEN35.think_close {
            "</think>".to_owned()
        } else {
            self.tok_to_piece
                .get(&token_id)
                .cloned()
                .unwrap_or_default()
        };
        self.slots
            .entry(self.active_slot.clone())
            .or_default()
            .push((bank, piece));
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            top_token_ids: Vec::new(),
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        })
    }
}

fn find_simple_read_root() -> (ScenarioBranchTree, usize, String, String, String) {
    let trees = build_development_eval_portfolio_for_channel(
        InteractionChannel::SubagentIpc,
        42,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    for tree in trees {
        let node = &tree.nodes[0];
        if node.scenario.resolution == ResolutionLocus::DbSettled {
            if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle {
                let db = tree.world.open_in_memory().expect("open world");
                let rel = portia_nursery::procedural_sql::query_sqlite_relation(&db, reference_sql)
                    .expect("run reference_sql");
                if rel.rows.is_empty() {
                    continue;
                }
                let needed =
                    portia_nursery::procedural_sql::tree::discovery_tables(&tree.world, node);
                let probe_table = needed[0].clone();
                let ref_sql = reference_sql.clone();
                let wrong_sql = format!("SELECT COUNT(*) FROM \"{probe_table}\" WHERE 1 = 0;");
                return (tree, 0, probe_table, ref_sql, wrong_sql);
            }
        }
    }
    panic!("expected at least one non-empty DbSettled ReadQuery root in development portfolio");
}

#[test]
fn claim_c_classifies_pure_router_handoff_incompatibility_and_payload_faults() -> Result<()> {
    let (mut tree, nid, probe_table, ref_sql, wrong_sql) = find_simple_read_root();
    // Leave exactly one needed table unprobed so turn 0 Probe + turn 1 Read + turn 2 Result is warranted.
    tree.nodes[nid].transition.entering.memory.catalog_discovered = true;
    tree.nodes[nid].transition.entering.memory.probed_tables = tree
        .world
        .all_table_names()
        .into_iter()
        .filter(|t| t != &probe_table)
        .collect();
    let probe_sql = format!("DESCRIBE \"{probe_table}\";");

    let sweep = NurseryDatabaseSweep::start(Default::default())?;
    let mut cfg = ProceduralTreeRunConfig {
        channel: tree.channel,
        seed: 42,
        structural_only: true,
        diagnose_failures: true,
        max_turns: 6,
        ..ProceduralTreeRunConfig::default()
    };

    let mut template_receipt = None;
    for (scenario, expected_class) in [
        (FaultScenario::PureRouter, ClaimCFaultClass::PureRouterFault),
        (
            FaultScenario::HandoffIncompatibility,
            ClaimCFaultClass::HandoffStateIncompatibility,
        ),
        (
            FaultScenario::PlanOrPayload,
            ClaimCFaultClass::PlanOrPayloadFault,
        ),
    ] {
        let mut worker = ScriptedClaimCWorker::new(scenario, probe_sql.clone(), ref_sql.clone(), wrong_sql.clone());
        let outcome = execute_single_scenario_node(
            &tree,
            &tree.nodes[nid],
            None,
            &NodeParentFrontier::root(),
            &sweep,
            &cfg,
            Some(&mut worker),
            0,
            None,
        )?;
        template_receipt = Some(outcome.receipt.clone());
        assert!(matches!(
            outcome.receipt.verdict,
            portia_nursery::procedural_sql::NodeEvalVerdict::Failed { .. }
        ));
        let diag = outcome
            .receipt
            .claim_c_diagnosis
            .as_ref()
            .expect("inline --diagnose-failures receipt");
        assert_eq!(diag.fault_class, expected_class, "inline mismatch");
        assert_eq!(
            outcome
                .failure_packet
                .as_ref()
                .and_then(|p| p.claim_c_diagnosis.as_ref()),
            Some(diag)
        );
        assert_eq!(worker.active_kv_slot_id(), "job0");
        assert!(!worker.slots.contains_key("job0.__claim_c_ret"));
        assert!(!worker.slots.contains_key("job0.__claim_c_work"));
        assert!(worker.clone_calls > 0);

        // Verify standalone `diagnose_failures_from_report_with_worker` reproduces the exact class.
        let dir = tempfile::tempdir()?;
        let report_path = dir.path().join("sweep_report.json");
        let out_diag_path = dir.path().join("claim_c.json");
        let bank = crate::nursery_cmd::NurseryScenarioBankJson {
            schema_version: crate::nursery_cmd::NURSERY_SCENARIO_BANK_SCHEMA_V4.to_owned(),
            partition: tree.world.partition(),
            channel: tree.channel,
            surface: None,
            selected_prompt_surface: None,
            luna_seal: None,
            seed: 42,
            rewriter_model: None,
            canonical_intents_by_tree: BTreeMap::new(),
            trees: vec![tree.clone()],
        };
        let sweep_report = ProceduralTreeSweepReport {
            schema_version: ReportSchemaVersion::V3,
            canary_gate: None,
            dialect: Default::default(),
            realization_sha256: None,
            source_bank_sha256: None,
            bank_identity: Some(bank.content_identity()?),
            source_tree_shape: None,
            channel: tree.channel,
            decode_policy: Some(cfg.decode_policy()),
            max_turns: Some(cfg.max_turns),
            model_id: cfg.model.clone(),
            cartridge_path: None,
            cartridge_sha256: None,
            rewriter_model: None,
            prompt_surface: None,
            scale_band: cfg.scale_band,
            act_filter: cfg.act_filter,
            entity_names: tree.world.causal_state().entity_names,
            seed: 42,
            jobs: 1,
            branch_factor: cfg.branch_factor,
            max_depth: cfg.max_depth,
            beam_width: None,
            self_check: false,
            elapsed_sec: 0,
            parent_kv: Default::default(),
            frontier_batch: None,
            total_episodes: 1,
            overall: StratifiedBucketAccumulator::default().overall,
            structural_scores: None,
            by_act: BTreeMap::new(),
            by_difficulty_tier: BTreeMap::new(),
            by_act_flavor: BTreeMap::new(),
            by_archetype: BTreeMap::new(),
            by_schema_trait: BTreeMap::new(),
            by_task_kind: BTreeMap::new(),
            by_language: BTreeMap::new(),
            by_depth: BTreeMap::new(),
            by_lineage: BTreeMap::new(),
            episodes: vec![ScenarioEpisodeTreeReceipt {
                episode_index: tree.episode_index,
                tree_id: tree.tree_id.clone(),
                domain_slug: tree.world.domain_slug().to_owned(),
                schema_trait: tree.world.schema_trait_slug().to_owned(),
                table_count: tree.world.table_count(),
                columns_per_table: tree.world.columns_per_table(),
                explored_nodes: 1,
                passed_nodes: 0,
                colleague_satisfied_nodes: 0,
                failed_nodes: 1,
                ungraded_nodes: 0,
                nodes: vec![outcome.receipt.clone()],
                lineage_setup: Vec::new(),
            }],
            retained_failures: outcome.failure_packet.into_iter().collect(),
            coroner_diagnoses: Vec::new(),
        };
        std::fs::write(&report_path, serde_json::to_vec_pretty(&sweep_report)?)?;
        cfg.loaded_bank = Some(bank);
        let mut offline_worker =
            ScriptedClaimCWorker::new(scenario, probe_sql.clone(), ref_sql.clone(), wrong_sql.clone());
        let standalone = super::diagnose_failures_from_report_with_worker(
            &cfg,
            &report_path,
            Some(&out_diag_path),
            &mut offline_worker,
        )?;
        assert_eq!(standalone.rooms.len(), 1);
        assert_eq!(standalone.rooms[0].diagnosis.fault_class, expected_class);
        assert!(out_diag_path.is_file());
    }

    // Regression: bankless `--diagnose-failures-from` with `--act development` threads
    // persisted `report.entity_names` (`AnodyneFixture`) into `build_act_trees_for_filter_and_channel`.
    let corp_dev = build_development_eval_portfolio_for_channel(
        InteractionChannel::SubagentIpc,
        42,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    let anodyne_dev = build_development_eval_portfolio_for_channel(
        InteractionChannel::SubagentIpc,
        42,
        portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture,
    );
    let (anodyne_tree, anodyne_ref_sql) = anodyne_dev
        .into_iter()
        .zip(&corp_dev)
        .find_map(|(ano, corp)| {
            if ano.nodes[0].scenario.resolution != ResolutionLocus::DbSettled {
                return None;
            }
            let (
                NodeOracleSpec::ReadQuery {
                    reference_sql: a_sql,
                    ..
                },
                NodeOracleSpec::ReadQuery {
                    reference_sql: c_sql,
                    ..
                },
            ) = (&ano.nodes[0].oracle, &corp.nodes[0].oracle)
            else {
                return None;
            };
            if a_sql == c_sql {
                return None;
            }
            let a_sql = a_sql.clone();
            let db = ano.world.open_in_memory().ok()?;
            let rel = portia_nursery::procedural_sql::query_sqlite_relation(&db, &a_sql).ok()?;
            (!rel.rows.is_empty()).then_some((ano, a_sql))
        })
        .expect("entity-sensitive DbSettled ReadQuery root in development portfolio");
    let anodyne_needed = portia_nursery::procedural_sql::tree::discovery_tables(
        &anodyne_tree.world,
        &anodyne_tree.nodes[0],
    );
    let mut pre_driver = anodyne_tree.world.open_session_driver(false, false, &[])?;
    pre_driver.set_interaction_channel(anodyne_tree.channel);
    let mut recorded_turns = Vec::new();
    for probe_payload in std::iter::once("SHOW TABLES;".to_owned()).chain(
        anodyne_needed
            .iter()
            .map(|t| format!("DESCRIBE \"{t}\";")),
    ) {
        let obs = pre_driver.execute_turn(Mode::Probe, &probe_payload, |_| unreachable!());
        assert!(obs.ok);
        recorded_turns.push(crate::nursery_cmd::CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            thinking: "Check state.".to_owned(),
            plan: "Execute step.".to_owned(),
            action: portia_nursery::procedural_sql::ObservedTurnStep::Probe {
                sql: probe_payload,
            },
            observation: portia_sql::session::format_observation_wire_chunk(&obs)?.into_string(),
            operator_reply: None,
        });
    }
    let abstain_payload = "Cannot complete request right now.".to_owned();
    let abstain_obs = pre_driver.execute_turn(Mode::Abstain, &abstain_payload, |_| unreachable!());
    assert!(abstain_obs.ok);
    recorded_turns.push(crate::nursery_cmd::CompactNodeTranscriptTurn {
        thinking_budget_forced: false,
        thinking: "Check state.".to_owned(),
        plan: "Execute step.".to_owned(),
        action: portia_nursery::procedural_sql::ObservedTurnStep::Abstain {
            reason: abstain_payload,
        },
        observation: String::new(),
        operator_reply: None,
    });
    let mut anodyne_receipt = template_receipt.expect("template receipt");
    anodyne_receipt.episode_index = anodyne_tree.episode_index;
    anodyne_receipt.tree_id = anodyne_tree.tree_id.clone();
    anodyne_receipt.node_id = 0;
    anodyne_receipt.user_prompt = anodyne_tree.nodes[0].user_prompt.clone();
    anodyne_receipt.canonical_intent = None;
    anodyne_receipt.turns = recorded_turns;
    anodyne_receipt.rollout = None;
    anodyne_receipt.claim_c_diagnosis = None;
    let dir = tempfile::tempdir()?;
    let report_path = dir.path().join("anodyne_report.json");
    let report: ProceduralTreeSweepReport = ProceduralTreeSweepReport {
        schema_version: ReportSchemaVersion::V3,
        canary_gate: None,
        dialect: Default::default(),
        realization_sha256: None,
        source_bank_sha256: None,
        bank_identity: None,
        source_tree_shape: None,
        channel: anodyne_tree.channel,
        decode_policy: Some(cfg.decode_policy()),
        max_turns: Some(12),
        model_id: cfg.model.clone(),
        cartridge_path: None,
        cartridge_sha256: None,
        rewriter_model: None,
        prompt_surface: None,
        scale_band: None,
        act_filter: Some(crate::nursery_cmd::NurseryActFilter::Development),
        entity_names: portia_nursery::procedural_sql::EntityNameStyle::AnodyneFixture,
        seed: 42,
        jobs: 1,
        branch_factor: 3,
        max_depth: 3,
        beam_width: None,
        self_check: false,
        elapsed_sec: 0,
        parent_kv: None,
        frontier_batch: None,
        total_episodes: 1,
        overall: StratifiedBucketAccumulator::default().overall,
        structural_scores: None,
        by_act: BTreeMap::new(),
        by_difficulty_tier: BTreeMap::new(),
        by_act_flavor: BTreeMap::new(),
        by_archetype: BTreeMap::new(),
        by_schema_trait: BTreeMap::new(),
        by_task_kind: BTreeMap::new(),
        by_language: BTreeMap::new(),
        by_depth: BTreeMap::new(),
        by_lineage: BTreeMap::new(),
        episodes: vec![ScenarioEpisodeTreeReceipt {
            episode_index: anodyne_tree.episode_index,
            tree_id: anodyne_tree.tree_id.clone(),
            domain_slug: anodyne_tree.world.domain_slug().to_owned(),
            schema_trait: anodyne_tree.world.schema_trait_slug().to_owned(),
            table_count: anodyne_tree.world.table_count(),
            columns_per_table: anodyne_tree.world.columns_per_table(),
            explored_nodes: 1,
            passed_nodes: 0,
            colleague_satisfied_nodes: 0,
            failed_nodes: 1,
            ungraded_nodes: 0,
            nodes: vec![anodyne_receipt],
            lineage_setup: Vec::new(),
        }],
        retained_failures: Vec::new(),
        coroner_diagnoses: Vec::new(),
    };
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    let bankless_cfg = ProceduralTreeRunConfig {
        channel: anodyne_tree.channel,
        act_filter: Some(crate::nursery_cmd::NurseryActFilter::Development),
        entity_names: portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        loaded_bank: None,
        seed: 42,
        structural_only: true,
        max_turns: 12,
        ..ProceduralTreeRunConfig::default()
    };
    let mut diag_worker = ScriptedClaimCWorker::new(
        FaultScenario::PureRouter,
        "SHOW TABLES;".to_owned(),
        anodyne_ref_sql.clone(),
        "SELECT 0;".to_owned(),
    );
    let diagnosed = super::diagnose_failures_from_report_with_worker(
        &bankless_cfg,
        &report_path,
        None,
        &mut diag_worker,
    )?;
    assert_eq!(diagnosed.rooms.len(), 1);
    assert_eq!(
        diagnosed.rooms[0].diagnosis.fault_class,
        ClaimCFaultClass::PureRouterFault
    );
    Ok(())
}
