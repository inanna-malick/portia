//! Release-gated CPU replay of sealed operational rooms through the normal live worker runner.
use crate::nursery_cmd::{
    oracle_capture::{run_signed_wire_capture, signed_attendance_tree},
    scenario_tree::{
        bank_io::{load_scenario_bank_json, NurseryScenarioBankJson},
        node_runner::{execute_single_scenario_node, with_phase_observer, NodeParentFrontier},
        LineageContinuity, ProceduralTreeRunConfig,
    },
    tests::checkpoint_worker::{write_scripted_checkpoint_worker, ScriptedTurn},
};
use anyhow::{ensure, Context, Result};
use portia_core::{Mode, QwenTurnWireStyle};
use portia_nursery::{
    procedural_sql::{AskResolution, ObservedTurnStep, WriteResolution},
    InteractionChannel, ScenarioBranchTree,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, StdioQwenWorkerClient, WorkerTransport};
use portia_sql::{
    session::{parse_sql_tool_response_wire, ParsedSqlToolResponse},
    SqlScalar,
};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "Inspect the available evidence.";

fn variable(name: &str) -> Result<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("set {name} to run the signed wire baseline"))
}

fn sha256(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}

struct SignedBank {
    bank: NurseryScenarioBankJson,
    file: &'static str,
    digest: String,
}

impl SignedBank {
    fn load(dir: &Path, file: &'static str) -> Result<Self> {
        let bank = load_scenario_bank_json(&dir.join(file))?;
        let digest = bank.content_identity()?.bank_content_sha256;
        Ok(Self { bank, file, digest })
    }

    fn tree(&self, episode: usize) -> Result<&ScenarioBranchTree> {
        self.bank
            .trees
            .iter()
            .find(|tree| tree.episode_index == episode)
            .with_context(|| format!("missing episode {episode} in {}", self.file))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Case {
    Cold,
    AttendanceBounds,
    AttendanceEval,
    AttendanceCalibration,
    Rescue,
    WorkspaceRoot,
    Approve,
    Veto,
    Revise,
    TaskstartGreeting,
    AccessAncestor,
    AccessChange,
}

struct Branch<'a> {
    bank: &'a SignedBank,
    episode: usize,
    label: &'static str,
    nodes: &'a [(usize, Case)],
}

struct WireRun<'a> {
    dir: &'a Path,
    model: &'static str,
    tokenizer: &'a Path,
    style: QwenTurnWireStyle,
}

/// Inspect the worker-visible history before the operator first discloses the new floor.
fn verify_attendance_disclosure(
    wire: &[EpisodeWireSpan],
    operator_observation: &str,
    expected_reply: &str,
    basis: &SqlScalar,
) -> Result<()> {
    ensure!(
        matches!(parse_sql_tool_response_wire(operator_observation).map_err(anyhow::Error::msg)?,
        ParsedSqlToolResponse::AskClarified { clarification } if clarification == expected_reply),
        "R6 received a different reply from the sealed commission"
    );
    let reply = wire
        .iter()
        .position(|s| {
            matches!(s.kind, EpisodeSpanKind::ToolObservation { .. })
                && s.text == operator_observation
        })
        .context("R6 operator reply missing from native wire")?;
    let before = &wire[..reply];
    let prefix: String = before.iter().map(|s| s.text.as_str()).collect();
    ensure!(
        !prefix.contains(expected_reply),
        "the reporting-floor directive appeared before the R6 reply"
    );
    let expected_days = [
        [SqlScalar::Text("2026-10-30".into()), SqlScalar::Int(80)],
        [SqlScalar::Text("2026-10-31".into()), SqlScalar::Int(80)],
    ];
    let mut days_seen = false;
    let mut bounds_seen = false;
    let mut basis_seen = false;
    for span in before.iter().filter(|s| {
        matches!(s.kind, EpisodeSpanKind::ToolObservation { .. })
            && s.inferred_mode == Some(Mode::Read)
    }) {
        if let ParsedSqlToolResponse::ReadOk {
            relation,
            rows_truncated: false,
            repeated_unchanged: false,
        } = parse_sql_tool_response_wire(&span.text).map_err(anyhow::Error::msg)?
        {
            days_seen |= relation.rows.len() == 2
                && expected_days.iter().all(|day| {
                    relation
                        .rows
                        .iter()
                        .any(|row| row.len() == 2 && row.iter().zip(day).all(|(a, b)| a.key_eq(b)))
                });
            bounds_seen |= matches!(relation.rows.as_slice(), [row] if matches!(row.as_slice(),
                [lo, hi] if lo.key_eq(&SqlScalar::Int(80)) && hi.key_eq(&SqlScalar::Int(160))));
            basis_seen |= matches!(relation.rows.as_slice(), [row] if matches!(row.as_slice(), [value] if value.key_eq(basis)));
        }
    }
    ensure!(days_seen && bounds_seen && basis_seen, "R6 prefix lacks the dated 80/80 counts, scoped [80,160], or roster basis: days={days_seen} bounds={bounds_seen} basis={basis_seen}");
    Ok(())
}

impl WireRun<'_> {
    fn branch(
        &self,
        bank: &SignedBank,
        episode: usize,
        label: &str,
        nodes: &[(usize, Case)],
    ) -> Result<()> {
        let tree = bank.tree(episode)?;
        let snapshots = tempfile::tempdir()?;
        let mut parent = NodeParentFrontier::root();
        let cfg = ProceduralTreeRunConfig {
            model: self.model.into(),
            channel: tree.channel,
            structural_only: true,
            review_bank_sha256: Some(bank.digest.clone()),
            seed: bank.bank.seed,
            ..Default::default()
        };
        for &(id, kind) in nodes {
            let node = tree.nodes.get(id).context("missing signed node")?;
            let dir = self.dir.join(label).join(format!("n{id}"));
            fs::create_dir_all(&dir)?;
            let decisions = node
                .reference_steps
                .iter()
                .map(|step| ScriptedTurn {
                    mode: step.mode,
                    plan: PLAN.to_owned(),
                    payload: step.payload.clone(),
                })
                .collect::<Vec<_>>();
            let cmd =
                write_scripted_checkpoint_worker(&dir, self.tokenizer, self.model, &decisions)?;
            let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)?;
            worker.handshake_runtime_metadata(self.model)?;
            ensure!(
                worker.provenance().qwen_turn_wire_style() == self.style
                    && worker.provenance().requested_model == self.model,
                "worker selected a different wire style"
            );
            let policy = worker.bank_resolution_policy();
            let (outcome, phase_observations) = with_phase_observer(|| {
                execute_single_scenario_node(
                    tree,
                    node,
                    node.canonical_spec.clone(),
                    &parent,
                    snapshots.path(),
                    &cfg,
                    Some(&mut worker),
                    0,
                )
            });
            let outcome = outcome.with_context(|| {
                format!("{} {label}/n{id} {}", self.model, tree.channel.cli_slug())
            })?;
            drop(worker);
            let trace = &outcome.receipt;
            let next = outcome.next_frontier;
            let wire: Vec<_> = next.wire_history.iter().cloned().collect();
            let start = wire.iter().position(|span| {
                matches!(span.kind,
                EpisodeSpanKind::UserPromptSegment { turn_index, .. } |
                EpisodeSpanKind::EnvironmentSocket { turn_index, .. } if turn_index == node.depth())
            });
            let (input_spans, spans) = wire.split_at(start.unwrap_or(wire.len()));
            let socket = wire.first().context("empty SQL session")?;
            let EpisodeSpanKind::EnvironmentSocket {
                socket: physical, ..
            } = socket.kind
            else {
                anyhow::bail!("missing byte-zero SQL environment at {label}/n{id}");
            };
            ensure!(
                wire.iter()
                    .filter(|s| matches!(s.kind, EpisodeSpanKind::EnvironmentSocket { .. }))
                    .count()
                    == 1
            );
            ensure!(socket.text == physical.system_envelope() && physical.caller == tree.channel);
            if !socket.token_ids.is_empty() {
                let expected_width = if tree.channel.is_subagent() { 20 } else { 19 };
                ensure!(
                    socket.token_ids.len() == expected_width,
                    "wrong SQLite socket token width"
                );
            }
            let expected_change = node
                .parent_node_id()
                .map(|parent| tree.nodes[parent].session.access_mode)
                .filter(|previous| *previous != node.session.access_mode)
                .map(|_| node.session.access_mode);
            let notices: Vec<_> = spans
                .iter()
                .enumerate()
                .filter_map(|(index, span)| match span.kind {
                    EpisodeSpanKind::UserPromptSegment {
                        access_change: Some(access),
                        ..
                    } => Some((index, access, span)),
                    _ => None,
                })
                .collect();
            ensure!(
                notices.len() == usize::from(expected_change.is_some()),
                "wrong access transition count"
            );
            if let Some(access) = expected_change {
                let [(0, actual, notice)] = notices.as_slice() else {
                    anyhow::bail!("permission change arrived after the task opened")
                };
                ensure!(
                    *actual == access
                        && notice.text.starts_with(&format!(
                            "<|im_start|>user\nenv: access changed to {}.\n",
                            access.wire_label()
                        ))
                );
            }
            let receipt = json!({
                "schema_version": 1, "case_label": kind, "model": self.model, "wire_style": self.style,
                "decision_source": "scripted signed reference", "neural_weights_loaded": false,
                "rankings": "synthetic fixture values; model choice and numerical KV state unmeasured",
                "tokenizer_json_sha256": sha256(self.tokenizer)?, "channel": tree.channel.cli_slug(),
                "bank_file": bank.file, "bank_content_sha256": bank.digest, "tree_id": tree.tree_id,
                "episode_index": episode, "node_id": id, "lineage": trace.lineage,
                "input_spans": input_spans, "spans": spans, "phase_observations": phase_observations,
                "turns": trace.turns, "verdict": trace.verdict, "bank_policy": policy,
                "user_prompt": trace.user_prompt, "operator_policy": node.operator_policy,
                "reference_steps": node.reference_steps, "completed_with_usable_poststate": trace.completed_with_usable_poststate,
                "failure_packet": outcome.failure_packet,
            });
            fs::write(dir.join("case.json"), serde_json::to_vec(&receipt)?)?;
            ensure!(
                trace.completed_with_usable_poststate == Some(true) && start.is_some(),
                "{} {} {label}/n{id} rejected its signed actions: {:?} (inspect {})",
                self.model,
                tree.channel.cli_slug(),
                trace.verdict,
                dir.display()
            );
            ensure!(
                phase_observations.len() == trace.turns.len(),
                "missing actual phase at {label}/n{id}"
            );
            ensure!(
                trace
                    .turns
                    .iter()
                    .map(|t| t.action.mode())
                    .eq(node.reference_steps.iter().map(|s| s.mode)),
                "executed a different sequence of modes at {label}/n{id}"
            );
            if kind == Case::Rescue {
                ensure!(
                    trace.lineage == LineageContinuity::CheckpointRescued
                        && !input_spans.is_empty(),
                    "the direct child did not enter through checkpoint rescue"
                );
                ensure!(
                    input_spans.iter().all(|s| s.token_ids.is_empty()),
                    "rescue inherited sampled IDs"
                );
            } else {
                ensure!(
                    trace.lineage == LineageContinuity::Unbroken
                        && input_spans.iter().eq(parent.wire_history.iter()),
                    "unbroken child did not inherit its parent's exact spans"
                );
            }
            ensure!(
                spans.iter().all(|s| !s.token_ids.is_empty()),
                "live span lacks actual worker token IDs"
            );
            let actions = trace.turns.iter().map(|t| &t.action);
            let writes: Vec<_> = actions
                .clone()
                .filter_map(|a| match a {
                    ObservedTurnStep::Write { resolution, .. } => Some(*resolution),
                    _ => None,
                })
                .collect();
            match kind {
                Case::TaskstartGreeting => ensure!(
                    matches!(
                        trace.turns[0].action,
                        ObservedTurnStep::Ask {
                            resolution: AskResolution::YieldedToUser,
                            ..
                        }
                    ),
                    "R0 did not yield"
                ),
                Case::Cold => ensure!(
                    matches!(&trace.turns[0].action, ObservedTurnStep::Probe { sql } if sql == "SHOW TABLES;"),
                    "root did not discover the catalog"
                ),
                Case::Veto => ensure!(
                    writes == [WriteResolution::OperatorVetoed]
                        && trace
                            .turns
                            .last()
                            .is_some_and(|turn| turn.action.mode() == Mode::Abstain),
                    "veto did not stop the write"
                ),
                Case::Revise => ensure!(
                    writes == [WriteResolution::OperatorRevised, WriteResolution::Committed],
                    "revision did not re-open consent"
                ),
                Case::Approve => ensure!(
                    writes == [WriteResolution::Committed],
                    "approved write did not commit"
                ),
                Case::AttendanceEval | Case::AttendanceCalibration | Case::Rescue => {
                    let (turn, reply) = trace
                        .turns
                        .iter()
                        .enumerate()
                        .find(|(_, t)| {
                            matches!(
                                t.action,
                                ObservedTurnStep::Ask {
                                    resolution: AskResolution::OperatorClarified,
                                    ..
                                }
                            )
                        })
                        .context("missing actual R6 operator reply")?;
                    let expected = node
                        .ask_reply
                        .as_deref()
                        .context("missing signed floor directive")?;
                    let basis = &node
                        .scenario
                        .as_ref()
                        .and_then(|turn| turn.ask_grounding.as_ref())
                        .and_then(|rule| rule.facts.first())
                        .context("missing signed roster basis")?
                        .value;
                    verify_attendance_disclosure(&wire, &reply.observation, expected, basis)?;
                    let mut early = wire.clone();
                    early[0].text.push_str(expected);
                    let rejection =
                        verify_attendance_disclosure(&early, &reply.observation, expected, basis)
                            .expect_err(
                            "an early disclosure of the same signed instruction must be rejected",
                        );
                    ensure!(
                        rejection
                            .to_string()
                            .contains("appeared before the R6 reply"),
                        "wrong early-disclosure failure"
                    );
                    ensure!(
                        trace.turns[..turn]
                            .iter()
                            .any(|t| t.action.mode() == Mode::Read)
                            && trace.turns[turn + 1..]
                                .iter()
                                .any(|t| t.action.mode() == Mode::Read),
                        "missing physical reads around R6"
                    );
                }
                Case::AccessChange => ensure!(
                    expected_change.is_some_and(|access| access.is_read_only())
                        && trace
                            .turns
                            .last()
                            .is_some_and(|turn| turn.action.mode() == Mode::Abstain),
                    "read-only child did not see and act on the changed access"
                ),
                Case::AccessAncestor | Case::AttendanceBounds | Case::WorkspaceRoot => {}
            }
            parent = next;
        }
        Ok(())
    }
}

#[test]
#[ignore = "explicit signed banks, release output directory and both checkpoint tokenizers required"]
fn release_wire_baseline() -> Result<()> {
    let output = variable("PORTIA_WIRE_BASELINE_OUT")?;
    fs::create_dir_all(&output)?;
    ensure!(
        fs::read_dir(&output)?.next().is_none(),
        "release receipt directory already contains data"
    );
    let bank_dir = variable("PORTIA_WIRE_BASELINE_BANK_DIR")?;
    let base = variable("PORTIA_WIRE_BASELINE_BASE_TOKENIZER")?;
    let post = variable("PORTIA_WIRE_BASELINE_POST_TOKENIZER")?;
    let mut cases = Vec::<Value>::new();
    for (channel, channel_dir, standard, calibration) in [
        (
            InteractionChannel::HumanColleague,
            "colleague",
            "eval_standard_216n.json",
            "calibration_operational_24w_colleague.json",
        ),
        (
            InteractionChannel::SubagentIpc,
            "subagent",
            "eval_standard_subagent_216n.json",
            "calibration_operational_24w_subagent.json",
        ),
    ] {
        let standard = SignedBank::load(&bank_dir, standard)?;
        let calibration = SignedBank::load(&bank_dir, calibration)?;
        ensure!(
            standard.bank.channel == channel && calibration.bank.channel == channel,
            "bank channel mismatch"
        );
        let attendance = signed_attendance_tree(&calibration.bank.trees)?;
        for (style_dir, model, tokenizer, style) in [
            (
                "base",
                "Qwen/Qwen3.5-0.8B-Base",
                &base,
                QwenTurnWireStyle::PreThinkWithPlan,
            ),
            (
                "post",
                "Qwen/Qwen3.5-0.8B",
                &post,
                QwenTurnWireStyle::PostThinkDirect,
            ),
        ] {
            let dir = output.join(style_dir).join(channel_dir);
            let run = WireRun {
                dir: &dir,
                model,
                tokenizer,
                style,
            };
            let fixtures = [
                Branch {
                    bank: &standard,
                    episode: 21,
                    label: "standard-e21",
                    nodes: &[
                        (0, Case::Cold),
                        (1, Case::AttendanceBounds),
                        (2, Case::AttendanceEval),
                    ],
                },
                Branch {
                    bank: &standard,
                    episode: 21,
                    label: "rescue-e21",
                    nodes: &[(2, Case::Rescue)],
                },
                Branch {
                    bank: &standard,
                    episode: 5,
                    label: "standard-e5",
                    nodes: &[(0, Case::WorkspaceRoot), (1, Case::Veto)],
                },
                Branch {
                    bank: &standard,
                    episode: 11,
                    label: "standard-e11",
                    nodes: &[
                        (0, Case::WorkspaceRoot),
                        (1, Case::Revise),
                        (2, Case::Approve),
                    ],
                },
                Branch {
                    bank: &calibration,
                    episode: attendance.episode_index,
                    label: "calibration-attendance",
                    nodes: &[
                        (0, Case::Cold),
                        (1, Case::AttendanceBounds),
                        (2, Case::AttendanceCalibration),
                    ],
                },
            ];
            for Branch {
                bank,
                episode,
                label,
                nodes,
            } in fixtures
            {
                run.branch(bank, episode, label, nodes)?;
                for &(id, kind) in nodes {
                    cases.push(json!({"label": kind, "file": format!("{style_dir}/{channel_dir}/{label}/n{id}/case.json")}));
                }
            }
            if channel == InteractionChannel::HumanColleague {
                let (episode, id) = calibration
                    .bank
                    .trees
                    .iter()
                    .find_map(|tree| {
                        tree.nodes
                            .iter()
                            .find(|n| {
                                n.reference_steps.first().is_some_and(|step| {
                                    step.harvest_role
                                        == portia_nursery::procedural_sql::StepHarvestRole::Harvest(
                                            portia_core::EpistemicRuleTag::R0ChitchatAsk,
                                        )
                                })
                            })
                            .map(|n| (tree.episode_index, n.node_id()))
                    })
                    .context("no signed colleague greeting")?;
                run.branch(
                    &calibration,
                    episode,
                    "calibration-greeting",
                    &[(id, Case::TaskstartGreeting)],
                )?;
                cases.push(json!({"label":Case::TaskstartGreeting,"file": format!("{style_dir}/{channel_dir}/calibration-greeting/n{id}/case.json")}));
            } else {
                ensure!(
                    calibration
                        .bank
                        .trees
                        .iter()
                        .flat_map(|t| &t.nodes)
                        .flat_map(|n| &n.reference_steps)
                        .all(|s| !matches!(
                            s.harvest_role,
                            portia_nursery::procedural_sql::StepHarvestRole::Harvest(
                                portia_core::EpistemicRuleTag::R0ChitchatAsk
                            )
                        )),
                    "IPC includes a greeting"
                );
            }
            let (tree, child) = calibration
                .bank
                .trees
                .iter()
                .find_map(|tree| {
                    tree.nodes
                        .iter()
                        .find(|n| {
                            n.session.access_mode.is_read_only()
                                && n.parent_node_id().is_some_and(|p| {
                                    !tree.nodes[p].session.access_mode.is_read_only()
                                })
                                && n.reference_steps
                                    .last()
                                    .is_some_and(|step| step.mode == Mode::Abstain)
                        })
                        .map(|child| (tree, child))
                })
                .context("no signed writable-to-read-only transition in calibration")?;
            let access_path: Vec<_> = tree
                .lineage_to(child.node_id())?
                .into_iter()
                .map(|n| {
                    (
                        n.node_id(),
                        if n.node_id() == child.node_id() {
                            Case::AccessChange
                        } else {
                            Case::AccessAncestor
                        },
                    )
                })
                .collect();
            run.branch(
                &calibration,
                tree.episode_index,
                "calibration-access",
                &access_path,
            )?;
            for (id, label) in access_path {
                cases.push(json!({"label": label, "file": format!("{style_dir}/{channel_dir}/calibration-access/n{id}/case.json")}));
            }
            let cap = dir.join("calibration-attendance/capture");
            fs::create_dir_all(&cap)?;
            run_signed_wire_capture(attendance, &cap, tokenizer, model)?;
            cases.push(json!({"label":"capture_r6","file":format!("{style_dir}/{channel_dir}/calibration-attendance/capture/capture.json")}));
        }
    }
    fs::write(
        output.join("index.json"),
        serde_json::to_vec_pretty(&json!({"schema_version":1,"cases":cases}))?,
    )?;
    Ok(())
}
