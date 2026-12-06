//! Admit measured CalibrationTrain turns on the exact physical SQLite and worker prefix.
pub(in crate::nursery_cmd::oracle_capture) mod prose;
mod replay;
mod thinking;
mod payload;
mod sql;
mod warrant;

use super::{OnPolicyOracleHarvester, ProceduralHarvestWorkUnit};
use crate::nursery_cmd::scenario_tree::{
    self, ProceduralTreeSweepReport, RecordedSqlSource, ReportSchemaVersion, ScenarioNodeReceipt,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::{cartridge_compile::gpu_fit::{AcquisitionMount, RolloutRowSource, SqlRolloutGate}, lowering::CaptureBankSpan};
use portia_core::{CartridgeBank, Mode, WireBankKey};
use portia_nursery::procedural_sql::{
    EvidenceTurn, ObservedTurnStep, PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree,
    WorldPartition,
};
use portia_runtime::EpisodeWireSpan;
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql_types::EpistemicRuleTag as Rule;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

struct PendingActivation {
    measurement: usize,
    bank: CartridgeBank,
    token: u32,
    label: String,
    trajectory: u32,
}

/// Defers imported-report activation RPCs until their replay cursors can be
/// issued together. Logical rows remain in encounter order; duplicate router
/// continuations point at the first measurement but retain their own labels.
pub(super) struct ActivationBatch {
    measurements: Vec<(Vec<EpisodeWireSpan>, Vec<usize>)>,
    rows: Vec<PendingActivation>,
    first_row: usize,
}

impl ActivationBatch {
    pub(super) fn new(first_row: usize) -> Self {
        Self { measurements: Vec::new(), rows: Vec::new(), first_row }
    }

    fn measure(&mut self, spans: &[EpisodeWireSpan], layers: &[usize]) -> usize {
        let index = self.measurements.len();
        self.measurements.push((spans.to_vec(), layers.to_vec()));
        index
    }

    fn append(
        &mut self,
        measurement: usize,
        trajectory: u32,
        bank: CartridgeBank,
        token: u32,
        label: &str,
    ) -> usize {
        let index = self.first_row + self.rows.len();
        self.rows.push(PendingActivation { measurement, bank, token, label: label.to_owned(), trajectory });
        index
    }

    fn flush(
        self,
        h: &mut OnPolicyOracleHarvester<'_>,
        frontier: Option<&portia_runtime::FrontierStdioWorker>,
    ) -> Result<()> {
        if self.measurements.is_empty() {
            ensure!(self.rows.is_empty(), "rollout rows exist without activation measurements");
            return Ok(());
        }
        let measured = if let Some(frontier) = frontier.filter(|f| f.effective_max_batch_size() > 1) {
            let mut all = Vec::with_capacity(self.measurements.len());
            let limit = frontier.effective_max_batch_size();
            for (base, chunk) in self.measurements.chunks(limit).enumerate() {
                let start = base * limit;
                let jobs: Vec<_> = (0..chunk.len()).map(|lane| lane + 1).collect();
                let mut handles = frontier.qwen_cohort(&jobs)?;
                let results = std::thread::scope(|scope| {
                    let mut tasks = Vec::with_capacity(chunk.len());
                    for (mut handle, (spans, layers)) in handles.drain(..).zip(chunk.iter().cloned()) {
                        tasks.push(scope.spawn(move || replay::measure(&mut handle, &spans, &layers)));
                    }
                    let mut completed = Vec::with_capacity(tasks.len());
                    let mut first_error = None;
                    for task in tasks {
                        match task.join() {
                            Ok(Ok(layers)) => completed.push(layers),
                            Ok(Err(error)) => {
                                if first_error.is_none() { first_error = Some(error); }
                            }
                            Err(_) => {
                                if first_error.is_none() { first_error = Some(anyhow::anyhow!("rollout replay lane panicked")); }
                            }
                        }
                    }
                    match first_error {
                        Some(error) => Err(error),
                        None => Ok(completed),
                    }
                })?;
                ensure!(all.len() == start, "frontier replay batch order drifted");
                all.extend(results);
            }
            all
        } else {
            let worker = h.worker.as_deref_mut().context("missing rollout replay worker")?;
            self.measurements.iter().map(|(spans, layers)| replay::measure(worker, spans, layers)).collect::<Result<Vec<_>>>()?
        };
        ensure!(measured.len() == self.measurements.len(), "frontier replay measurement count drifted");
        let previous_trajectory = h.active_trajectory_id;
        for (expected_row, row) in (self.first_row..).zip(self.rows) {
            h.active_trajectory_id = row.trajectory;
            let layers = measured.get(row.measurement).context("missing batched rollout activation")?;
            let actual = h.push_captured_state(layers, WireBankKey(row.bank), row.token, &row.label)?;
            ensure!(actual == expected_row,
                "batched rollout rows were not appended in canonical encounter order");
        }
        h.active_trajectory_id = previous_trajectory;
        Ok(())
    }
}

#[derive(Default)]
pub struct RegisteredReports {
    pub reports: BTreeMap<String, RegisteredReport>,
}

pub struct RegisteredReport {
    bank_sha256: String,
    pub report: ProceduralTreeSweepReport,
}

impl RegisteredReports {
    pub fn new(inputs: &[(PathBuf, String)]) -> Result<Self> {
        let mut registered = Self::default();
        let mut paths = BTreeSet::new();
        for (path, bank) in inputs {
            ensure!(
                Some(bank) == inputs.first().map(|(_, first)| first)
                    && portia_core::provenance::is_valid_sha256_hex(bank),
                "rollout reports must identify the same sealed calibration bank"
            );
            if !paths.insert(path) { continue; }
            let bytes = std::fs::read(path)
                .with_context(|| format!("reading registered rollout {}", path.display()))?;
            let sha = format!("{:x}", Sha256::digest(&bytes));
            if registered.reports.contains_key(&sha) { continue; }
            let report: ProceduralTreeSweepReport = serde_json::from_slice(&bytes)
                .with_context(|| format!("decoding registered rollout {}", path.display()))?;
            ensure!(report.dialect == portia_nursery::procedural_sql::NurseryDialect::Sqlite,
                "SQLite calibration captures require rollout evidence acquired on SQLite");
            let identity = report.bank_identity.as_ref().context("rollout report lacks sealed bank identity")?;
            ensure!(
                report.schema_version == ReportSchemaVersion::V3
                    && !report.self_check
                    && identity.bank_partition == WorldPartition::CalibrationTrain
                    && &identity.bank_content_sha256 == bank
                    && !report.episodes.is_empty()
                    && report.total_episodes == report.episodes.len(),
                "rollout requires measured on-policy report on the supplied CalibrationTrain bank"
            );
            let mut rooms = report.episodes.iter().flat_map(|ep| ep.nodes.iter().chain(&ep.lineage_setup)).peekable();
            ensure!(rooms.peek().is_some() && rooms.all(|room| room.rollout.is_some()),
                "registered rollout report has missing recorded rooms");
            registered.reports.insert(sha, RegisteredReport { report, bank_sha256: bank.clone() });
        }
        Ok(registered)
    }
}

pub(super) struct RolloutCorrection {
    reference_payload: String,
    property: String,
}

#[derive(Default)]
pub struct Rows {
    /// Exact prefix through the last sampled token, before the harness supplied its closer.
    pub(in crate::nursery_cmd::oracle_capture) forced_thoughts: BTreeMap<(u32, Vec<CaptureBankSpan>), BTreeSet<String>>,
    pub(in crate::nursery_cmd::oracle_capture) acquisition: Option<AcquisitionMount>,
    pub(in crate::nursery_cmd::oracle_capture) payload: payload::PayloadRows,
    pub(in crate::nursery_cmd::oracle_capture) prose: prose::Rows,
    pub by_row: BTreeMap<usize, (RolloutRowSource, Vec<CaptureBankSpan>)>,
    pub reports: BTreeMap<String, String>,
    forks: BTreeMap<[u8; 32], ObservedFork>,
}

struct ObservedFork {
    trajectory: u32,
    gate: SqlRolloutGate,
    warranted: Rule,
    targets: BTreeMap<(Mode, u32), MeasuredRow>,
}

#[derive(Clone, Copy)]
struct MeasuredRow {
    target: usize,
    measurement: usize,
}

impl Rows {
    fn observe(
        &mut self,
        witness: RolloutRowSource,
        trajectory: u32,
        target: u32,
        prefix: &[EpisodeWireSpan],
        append: impl FnOnce(Option<MeasuredRow>) -> Result<MeasuredRow>,
    ) -> Result<()> {
        // Subsequent room turns and the report wrapper may differ while the
        // teacher and worker at this exact pre-action SQLite/token cursor agree.
        let mut digest = Sha256::new();
        digest.update(b"portia.sql_rollout_fork.v1\0");
        serde_json::to_writer(&mut digest, &(
            &witness.bank_sha256, &witness.tree_id, witness.node_id, witness.turn_index,
            &witness.pre_action_sqlite_sha256,
        ))?;
        // The final prefill is captured separately. Preserve the actual call
        // boundaries, including harness-prefilled and model-consumed segments.
        for span in prefix {
            serde_json::to_writer(&mut digest, &(
                span.pen, span.requested_bank, span.resolved_bank, span.producer_bank, &span.token_ids,
            ))?;
        }
        let tape = replay::tape(prefix);
        let fork = self.forks.entry(digest.finalize().into()).or_insert_with(|| ObservedFork {
            trajectory, gate: witness.gate, warranted: witness.warranted, targets: BTreeMap::new(),
        });
        ensure!(fork.trajectory == trajectory && fork.gate == witness.gate && fork.warranted == witness.warranted,
            "identical physical rollout fork has conflicting world/fold or teacher evidence");
        let observed = (witness.attempted, target);
        if let Some(row) = fork.targets.get(&observed) {
            let (first, recorded) = self.by_row.get_mut(&row.target).context("missing measured rollout row")?;
            ensure!(*recorded == tape, "rollout fork digest does not match the measured tape");
            if first.report_sha256 == witness.report_sha256 {
                ensure!(first.transcript_sha256 == witness.transcript_sha256, "conflicting rollout room seals");
            } else if let Some(previous) = first.additional_report_transcripts.get(&witness.report_sha256) {
                ensure!(*previous == witness.transcript_sha256, "conflicting rollout room seals");
            } else {
                first.additional_report_transcripts.insert(witness.report_sha256, witness.transcript_sha256);
            }
        } else {
            let row = append(fork.targets.values().next().copied())?;
            ensure!(self.by_row.insert(row.target, (witness, tape)).is_none(), "duplicate rollout activation row");
            fork.targets.insert(observed, row);
        }
        Ok(())
    }
}

pub struct Parent {
    db: PathBuf,
    probes: Vec<String>,
    ledger: portia_sql::SessionDbWriteLedger,
    settled_spans: Vec<EpisodeWireSpan>,
    history: Vec<PublicRoomEvidence>,
}

pub(in crate::nursery_cmd::oracle_capture) fn collect(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    setup: &super::super::HarvestGeometrySetup,
    units: &[ProceduralHarvestWorkUnit],
    reports: &RegisteredReports,
    cartridge: &portia_core::CartridgeRequestSpec,
    frontier: Option<&portia_runtime::FrontierStdioWorker>,
) -> Result<Rows> {
    let mut rows = Rows::default();
    if reports.reports.is_empty() { return Ok(rows); }
    let (installed, sources) = setup.physical_acquisition.as_ref().context("missing original worker checkpoint registration")?;
    let worker = harvester
        .worker
        .as_ref()
        .context("rollout import requires original worker")?;
    let provenance = worker.provenance();
    let pid = worker.worker_pid().context("rollout replay requires its original physical worker")?;
    let source = sources.get(&pid).context("rollout replay worker was not registered on the original substrate")?;
    source.verify_current_worker(&provenance, installed)?;
    let mounted_sha = provenance.cartridge_sha256.clone();
    let measured = provenance.measured_hello.as_ref().context("missing original worker hello")?;
    let acquisition = match (&mounted_sha, provenance.cartridge_mounted) {
        (None, false) => {
            ensure!(measured.mounted_banks_sha256.is_none() && provenance.bank_release.is_none()
                && provenance.cartridge_path.as_deref().is_none_or(portia_core::CartridgeRequestSpec::is_unpatched_sentinel),
                "stock rollout source reported a mounted cartridge or physical bank fingerprint");
            AcquisitionMount::stock(installed.sha256.clone())?
        }
        (Some(sha), true) => {
            let path = match cartridge {
                portia_core::CartridgeRequestSpec::ExplicitFile(path) => Some(path.as_path()),
                _ => provenance.cartridge_path.as_deref().map(Path::new),
            }.with_context(|| format!("mounted rollout requires the original source manifest {sha}; supply its local copy with --cartridge"))?;
            let manifest = std::fs::read_to_string(path).with_context(|| format!(
                "source manifest {sha} unavailable at {}; supply the exact local acquisition manifest with --cartridge", path.display()))?;
            AcquisitionMount::mounted(installed.sha256.clone(), sha.clone(), measured.mounted_banks_sha256.clone()
                .context("mounted rollout lacks the original worker's physical bank fingerprint")?, manifest)?
        }
        _ => anyhow::bail!("inconsistent original worker mount flag and acquisition manifest fingerprint"),
    };
    rows.acquisition = Some(acquisition);
    let mut trees = BTreeMap::new();
    for unit in units {
        ensure!(trees.insert(unit.tree.tree_id.as_str(), unit).is_none(), "duplicate rollout world binding");
    }
    let mut activations = ActivationBatch::new(harvester.pre_rows.len());
    for (sha, registered) in &reports.reports {
        ensure!(registered.report.cartridge_sha256 == mounted_sha, "rollout report and original worker have different acquisition manifests");
        collect_report(harvester, setup, &trees, sha, registered, source, &mut rows, &mut activations)?;
        rows.reports.insert(sha.clone(), registered.bank_sha256.clone());
    }
    activations.flush(harvester, frontier)?;
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn collect_report(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    setup: &super::super::HarvestGeometrySetup,
    trees: &BTreeMap<&str, &ProceduralHarvestWorkUnit>,
    sha: &str,
    registered: &RegisteredReport,
    source: &RecordedSqlSource,
    rows: &mut Rows,
    activations: &mut ActivationBatch,
) -> Result<()> {
    let report = &registered.report;
    let bank_sha256 = registered.bank_sha256.as_str();
    let identity = report.bank_identity.as_ref().context("missing registered rollout bank")?;
    let bank_policy = harvester.worker.as_ref().context("missing rollout worker")?.bank_resolution_policy();
    let mut seen = BTreeSet::new();
    let mut measured_rooms = 0;
    for ep in &report.episodes {
        ensure!(seen.insert(&ep.tree_id), "repeated rollout tree");
        let unit = trees.get(ep.tree_id.as_str())
            .context("rollout tree absent from capture bank")?;
        let tree = &unit.tree;
        let inventory = identity.bank_inventory.get(&tree.tree_id)
            .context("rollout tree absent from registered inventory")?;
        ensure!(
            tree.world.partition() == WorldPartition::CalibrationTrain
                && tree.episode_index == ep.episode_index
                && tree.channel == report.channel
                && inventory.episode_index == tree.episode_index
                && inventory.domain_slug == tree.world.domain_slug()
                && ep.domain_slug == inventory.domain_slug
                && ep.table_count == tree.world.table_count()
                && ep.columns_per_table == tree.world.columns_per_table()
                && ep.schema_trait == tree.world.schema_trait_slug()
                && ep.explored_nodes == ep.nodes.len(),
            "different recorded physical tree"
        );
        harvester.active_trajectory_id = unit.fold.world_id;
        let dir = tempfile::tempdir()?;
        let mut parents = BTreeMap::<usize, Parent>::new();
        let mut visited = BTreeSet::new();
        let mut rooms: Vec<_> = ep.nodes.iter().chain(&ep.lineage_setup).collect();
        rooms.sort_by_key(|r| (r.depth, r.node_id));
        for rec in rooms {
            let node = tree
                .nodes
                .get(rec.node_id)
                .context("unknown recorded node")?;
            ensure!(
                visited.insert(rec.node_id)
                    && rec.tree_id == tree.tree_id
                    && rec.episode_index == ep.episode_index
                    && node.node_id() == rec.node_id
                    && node.depth() == rec.depth
                    && node.parent_node_id() == rec.parent_node_id
                    && inventory.nodes.get(rec.node_id) == Some(&node.coord)
                    && rec.task_kind == node.task_kind
                    && rec.user_prompt == node.user_prompt,
                "recorded rollout room differs from sealed source"
            );
            let measured = rec
                .rollout
                .as_ref()
                .context("historical transcript lacks measured live rollout spans")?;
            let room_spans = measured.verified_replay_spans(rec, source, bank_sha256, &bank_policy)?;
            measured_rooms += 1;
            // Rescue roots and paths descending from a rescue did not inherit a completely measured on-policy prefix.
            if !rec.lineage.unbroken() {
                continue;
            }
            let parent = node
                .parent_node_id()
                .map(|p| {
                    parents
                        .get(&p)
                        .context("unbroken rollout has no measured parent")
                })
                .transpose()?;
            let child = process_room_with_batch(
                harvester,
                &setup.tokenizer.harness,
                tree,
                node,
                rec,
                &room_spans,
                parent,
                dir.path(),
                sha,
                bank_sha256,
                report.decode_policy,
                rows,
                activations,
            )?;
            if rec.completed_with_usable_poststate == Some(true) {
                parents.insert(rec.node_id, child);
            }
        }
    }
    ensure!(measured_rooms > 0, "rollout report contains no authenticated room");
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn process_room(
    h: &mut OnPolicyOracleHarvester<'_>,
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    rec: &ScenarioNodeReceipt,
    parent: Option<&Parent>,
    dir: &Path,
    sha: &str,
    bank_sha: &str,
    decode_policy: Option<portia_runtime::TurnDecodePolicy>,
    rows: &mut Rows,
) -> Result<Parent> {
    let mut activations = ActivationBatch::new(h.pre_rows.len());
    let room_spans = &rec.rollout.as_ref().context("missing measured room")?.spans;
    let result = process_room_with_batch(
        h, tokenizer, tree, node, rec, room_spans, parent, dir, sha, bank_sha,
        decode_policy, rows, &mut activations,
    )?;
    activations.flush(h, None)?;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn process_room_with_batch(
    h: &mut OnPolicyOracleHarvester<'_>,
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    rec: &ScenarioNodeReceipt,
    room_spans: &[EpisodeWireSpan],
    parent: Option<&Parent>,
    dir: &Path,
    sha: &str,
    bank_sha: &str,
    decode_policy: Option<portia_runtime::TurnDecodePolicy>,
    rows: &mut Rows,
    activations: &mut ActivationBatch,
) -> Result<Parent> {
    let room = rec.rollout.as_ref().context("missing measured room")?;
    let worker = h.worker.as_ref().context("missing rollout worker")?;
    let policy = worker.bank_resolution_policy();
    let thinking = thinking::ThinkingWindow {
        tokens: worker.provenance().qwen_thinking_tokens(),
        policy: decode_policy,
    };
    ensure!(
        rec.wire_style == Some(h.wire_style) && rec.turns_executed == rec.turns.len(),
        "rollout wire style/turn count mismatch"
    );
    let cold = parent.is_none() || scenario_tree::node_runner::changes_session_access(tree, node);
    ensure!(if cold { rec.kv_entry == Some(crate::nursery_cmd::scenario_tree::ParentKvEntry::Cold) }
        else { matches!(rec.kv_entry, Some(crate::nursery_cmd::scenario_tree::ParentKvEntry::Resident | crate::nursery_cmd::scenario_tree::ParentKvEntry::Replayed)) },
        "rollout KV entry differs from the bank-bound access boundary");
    let warm_parent = parent.filter(|_| !cold);
    let pre = dir.join(format!("pre_{}.sqlite", rec.node_id));
    if let Some(parent) = warm_parent {
        std::fs::copy(&parent.db, &pre)?;
        portia_nursery::procedural_sql::apply_turn_world_events_to_snapshot(&pre, node)?;
    } else {
        portia_nursery::procedural_sql::write_node_pre_state_sqlite_file(&tree.world, node, &pre)?;
    }
    let db = dir.join(format!("post_{}.sqlite", rec.node_id));
    std::fs::copy(&pre, &db)?;
    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db.clone()),
        scenario_tree::node_runner::node_write_policy(node),
    )?;
    let mut probes = warm_parent.map_or_else(Vec::new, |p| p.probes.clone());
    scenario_tree::node_runner::warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(p) = warm_parent {
        driver.restore_write_ledger(p.ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());
    let mut history = parent.map_or_else(Vec::new, |p| p.history.clone());
    ensure!(
        rec.inherited_history == history,
        "rollout inherited evidence differs from physical ancestry"
    );
    let mut spans = warm_parent.map_or_else(Vec::new, |p| p.settled_spans.clone());
    replay::check_span_bytes(room_spans, tokenizer, &policy)?;
    let entry = replay::verify_entry(room_spans, node, &driver, &policy, cold)?;
    let mut settled = room.settled_spans.as_slice();
    ensure!(settled.starts_with(&room_spans[..entry]), "settled rollout entry differs from acquisition");
    spans.extend_from_slice(&settled[..entry]);
    settled = &settled[entry..];
    let mut active = &room_spans[entry..];
    let mut earlier = Vec::new();
    for (i, t) in rec.turns.iter().enumerate() {
        let ui = node
            .depth()
            .checked_add(i)
            .context("rollout turn index overflow")?;
        let idx = spans.len();
        let count = active.iter().take_while(|s| matches!(s.kind,
            portia_runtime::EpisodeSpanKind::AssistantRelaySpan { turn_index, .. }
            | portia_runtime::EpisodeSpanKind::ToolObservation { turn_index, .. } if turn_index == ui)).count();
        spans.extend_from_slice(&active[..count]);
        active = &active[count..];
        let turn = replay::verify_turn(
            &spans, idx, ui, t, h.wire_style, &policy,
        )?;
        let consumed = replay::verify_settled(&turn, settled, tokenizer)?;
        ensure!(turn.next == spans.len(), "unexpected active span after tool observation");
        rows.observe_thinking(h.active_trajectory_id, sha, &spans[..turn.next], idx, ui, thinking)?;
        let mode = t.action.mode();
        ensure!(
            driver.legal_modes()?.as_slice().contains(&mode),
            "recorded mode outside historical driver mask"
        );
        if let Some((gate, rule)) =
            warrant::classify(tree, node, &driver, &pre, &history, &earlier, mode)?
        {
            let state = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&driver.database_snapshot()?)?)
            );
            let witness = RolloutRowSource {
                report_sha256: sha.into(),
                bank_sha256: bank_sha.into(),
                transcript_sha256: room.transcript_sha256.clone(),
                additional_report_transcripts: BTreeMap::new(),
                pre_action_sqlite_sha256: state,
                tree_id: tree.tree_id.clone(),
                node_id: node.node_id(),
                turn_index: i,
                gate,
                attempted: mode,
                warranted: rule,
            };
            let target = *spans[turn.fork]
                .token_ids
                .first()
                .context("missing observed mode token")?;
            let layers = std::iter::once(h.target_layer)
                .chain(h.aux_layer)
                .collect::<Vec<_>>();
            let prefix = &spans[..turn.fork];
            rows.observe(witness, h.active_trajectory_id, target, prefix, |previous| {
                // The matrix stores one sampled next token per row. Different
                // continuations of the same fork reuse its measured activations.
                let measurement = match previous {
                    Some(row) => row.measurement,
                    None => activations.measure(prefix, &layers),
                };
                let row = activations.append(measurement, h.active_trajectory_id, CartridgeBank::OrientTrunk, target, "rollout router");
                h.groups.entry(rule).or_default().push(row);
                Ok(MeasuredRow { target: row, measurement })
            })?;
        }
        let report = payload::ReportTurn {
            report: sha, bank: bank_sha, transcript: &room.transcript_sha256,
            tree: &tree.tree_id, node: rec.node_id, turn: i,
        };
        use portia_compiler::cartridge_compile::gpu_fit::PayloadCorrectionDuty;
        let duty = match mode {
            Mode::Read => Some(PayloadCorrectionDuty::Read),
            Mode::Write => Some(PayloadCorrectionDuty::Write),
            Mode::Probe | Mode::Ask | Mode::Result | Mode::Abstain => None,
        };
        if let Some(duty) = duty {
            if let Some(correction) = sql::correction(tree, node, &driver, &pre, &history, &earlier,
                t, rec.turns.get(i + 1), &turn.payload)? {
                rows.payload.record(h, tokenizer, &driver, duty,
                    driver.payload_grammar_spec(mode)?, &spans, turn.payload_spans.clone(), &turn.payload,
                    &correction, &report, None, activations)?;
            }
        }
        if let Some(prose::ProseCorrection { subspan, first_repeat_byte,
            reference_payload: Some(reference_payload), property }) = prose::observe(
                &mut rows.prose, tree, node, &driver, &pre, &history, &earlier, t, &turn.payload,
                &spans, idx..turn.next, tokenizer, h.active_trajectory_id,
                sha, &room.transcript_sha256,
            )?
        {
            let correction = RolloutCorrection { reference_payload, property: property.into() };
            let (duty, section, grammar, observed) = match subspan {
                prose::ProseSpan::Plan => (
                    PayloadCorrectionDuty::PlanClose(mode),
                    turn.plan_spans.clone().context("prose teacher nominated a missing plan")?,
                    portia_core::GrammarCartridgeSpec::lark(portia_core::relay::PLAN_BODY_SINGLE_LINE_LARK),
                    format!(" {}", t.plan),
                ),
                prose::ProseSpan::Payload => {
                    let duty = match mode {
                        Mode::Ask => PayloadCorrectionDuty::AskClose,
                        Mode::Result => PayloadCorrectionDuty::ResultClose,
                        Mode::Abstain => PayloadCorrectionDuty::AbstainClose,
                        Mode::Probe | Mode::Read | Mode::Write => anyhow::bail!("prose teacher outside terminal bank"),
                    };
                    (duty, turn.payload_spans.clone(), driver.payload_grammar_spec(mode)?, turn.payload.clone())
                }
            };
            rows.payload.record(h, tokenizer, &driver, duty, grammar, &spans, section, &observed,
                &correction, &report, Some(first_repeat_byte), activations)?;
        }
        replay::execute(&mut driver, t, &turn.payload, ui, turn.observation, node)?;
        if i + 1 < rec.turns.len() {
            ensure!(
                turn.observation.is_some(),
                "next historical turn never consumed the reported observation"
            );
        }
        if let ObservedTurnStep::Probe { sql } = &t.action {
            probes.push(sql.clone());
        }
        earlier.push(EvidenceTurn::from_recorded(
            t.action.clone(),
            &t.observation,
        ));
        spans.truncate(idx);
        spans.extend_from_slice(&settled[..consumed]);
        settled = &settled[consumed..];
    }
    ensure!(settled.is_empty(), "unexpected spans after settled turns");
    // An interrupted final turn may leave a raw suffix. It cannot enter another room's training prefix.
    if rec.completed_with_usable_poststate == Some(true) {
        ensure!(
            active.is_empty(),
            "unexpected bytes after completed rollout"
        );
    } else if !active.is_empty() {
        let idx = spans.len();
        spans.extend_from_slice(active);
        let ui = node.depth().checked_add(rec.turns.len()).context("partial rollout turn overflow")?;
        rows.observe_thinking(h.active_trajectory_id, sha, &spans, idx, ui, thinking)?;
        spans.truncate(idx);
    }
    history.push(PublicRoomEvidence {
        request: node.user_prompt.clone(),
        turns: earlier,
    });
    Ok(Parent {
        db,
        probes,
        ledger: driver.write_ledger().clone(),
        settled_spans: spans,
        history,
    })
}

#[cfg(test)]
mod tests;
