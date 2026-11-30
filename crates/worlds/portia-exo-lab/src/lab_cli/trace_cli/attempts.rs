use super::*;

pub(super) fn infer_task_id_from_attempt_id(attempt_id: &str) -> Option<String> {
    let trimmed = attempt_id.trim();
    if trimmed.len() <= 37 || !trimmed.is_char_boundary(trimmed.len() - 37) {
        return None;
    }
    let sep_idx = trimmed.len() - 37;
    if trimmed.as_bytes()[sep_idx] != b'-' {
        return None;
    }
    let uuid_part = &trimmed[sep_idx + 1..];
    uuid::Uuid::try_parse(uuid_part)
        .ok()
        .map(|_| trimmed[..sep_idx].to_string())
}

#[derive(Debug, Clone, Default)]
pub(super) struct ObservedBisectAttempt {
    pub(super) attempt_id: String,
    pub(super) task_id: Option<String>,
    pub(super) has_sqlite: bool,
    pub(super) packet_turns: Vec<ActorTurnStreamRecord>,
    pub(super) stream_turns: Vec<ActorTurnStreamRecord>,
    pub(super) recorded_archive_path: Option<PathBuf>,
}

impl ObservedBisectAttempt {
    pub(super) fn effective_task_id(&self) -> Option<String> {
        self.task_id
            .clone()
            .or_else(|| infer_task_id_from_attempt_id(&self.attempt_id))
    }

    pub(super) fn matches_task_selector(&self, sel: &str) -> bool {
        self.effective_task_id().as_deref() == Some(sel)
    }

    fn add_stream_turn(&mut self, turn: ActorTurnStreamRecord) {
        if !self.stream_turns.iter().any(|existing| {
            (existing.global_step, &existing.actor_id, existing.turn_id)
                == (turn.global_step, &turn.actor_id, turn.turn_id)
        }) {
            self.stream_turns.push(turn);
        }
    }

    fn label(&self) -> String {
        format!(
            "{}/{}",
            self.task_id.as_deref().unwrap_or("<unknown task>"),
            self.attempt_id
        )
    }
}

pub(super) type BisectAttempts =
    std::collections::BTreeMap<(String, Option<String>), ObservedBisectAttempt>;

pub(super) fn observe_attempt(
    attempts: &mut BisectAttempts,
    id: String,
    task: Option<String>,
) -> &mut ObservedBisectAttempt {
    attempts
        .entry((id.clone(), task.clone()))
        .or_insert_with(|| ObservedBisectAttempt {
            attempt_id: id,
            task_id: task,
            ..ObservedBisectAttempt::default()
        })
}

// Stream-only artifacts often carry just the attempt label. Associate them only
// after seeing all task-scoped packets and database rows, irrespective of file order.
fn reconcile_unscoped_attempts(attempts: &mut BisectAttempts) {
    let labels: Vec<_> = attempts
        .keys()
        .filter(|(_, task)| task.is_none())
        .cloned()
        .collect();
    for unscoped in labels {
        let mut owners = attempts
            .keys()
            .filter(|(label, task)| label == &unscoped.0 && task.is_some());
        let Some(owner) = owners.next().cloned() else {
            continue;
        };
        if owners.next().is_some() {
            continue;
        }
        if let Some(source) = attempts.remove(&unscoped) {
            let target = observe_attempt(attempts, owner.0, owner.1);
            target.has_sqlite |= source.has_sqlite;
            if target.recorded_archive_path.is_none() {
                target.recorded_archive_path = source.recorded_archive_path;
            }
            if target.packet_turns.is_empty() {
                target.packet_turns = source.packet_turns;
            }
            for turn in source.stream_turns {
                target.add_stream_turn(turn);
            }
        }
    }
}

fn record_packet_into_bisect_attempts(
    pkt_obj: &serde_json::Value,
    explicit_aid: Option<String>,
    task: Option<String>,
    legacy_seen_by_task: &mut std::collections::BTreeMap<String, usize>,
    attempts: &mut BisectAttempts,
) -> Result<(), TraceCliError> {
    let key = if let Some(aid) = explicit_aid {
        aid
    } else {
        let base_tid = task.clone().unwrap_or_else(|| "unknown-task".to_string());
        let seen = legacy_seen_by_task.entry(base_tid.clone()).or_insert(0);
        *seen += 1;
        if *seen == 1 {
            let sqlite_matches: Vec<String> = attempts
                .values()
                .filter(|a| a.has_sqlite && a.matches_task_selector(&base_tid))
                .map(|a| a.attempt_id.clone())
                .collect();
            if sqlite_matches.len() == 1 {
                sqlite_matches[0].clone()
            } else {
                base_tid
            }
        } else {
            format!("{base_tid}#legacy-{seen}")
        }
    };

    let entry = observe_attempt(attempts, key, task);
    if let Some(arch_str) = pkt_obj["patch_receipt"]["jj_replay_archive_path"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        entry.recorded_archive_path = Some(PathBuf::from(arch_str));
    }
    if entry.packet_turns.is_empty() {
        if let Some(arr) = pkt_obj
            .get("actor_turn_records")
            .and_then(serde_json::Value::as_array)
        {
            let mut parsed = Vec::with_capacity(arr.len());
            for item in arr {
                let rec: ActorTurnStreamRecord =
                    serde_json::from_value(item.clone()).map_err(|e| {
                        TraceCliError::BisectFailed {
                            detail: format!("invalid ActorTurnStreamRecord in JSONL packet: {e}"),
                        }
                    })?;
                parsed.push(rec);
            }
            parsed.sort_by_key(|r| r.global_step);
            entry.packet_turns = parsed;
        }
    }
    Ok(())
}

pub(super) fn collect_jsonl_bisect_attempts(
    jsonl_files: &[PathBuf],
    attempts: &mut BisectAttempts,
) -> Result<(), TraceCliError> {
    use std::io::BufRead;
    let mut legacy_seen_by_task = std::collections::BTreeMap::new();

    for jl_path in jsonl_files {
        let file = std::fs::File::open(jl_path).map_err(|e| TraceCliError::BisectFailed {
            detail: format!("failed opening {}: {e}", jl_path.display()),
        })?;
        let reader = std::io::BufReader::new(file);
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| TraceCliError::BisectFailed {
                detail: format!("failed reading {}:{}: {e}", jl_path.display(), line_idx + 1),
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value =
                serde_json::from_str(trimmed).map_err(|e| TraceCliError::BisectFailed {
                    detail: format!(
                        "malformed JSON in {}:{}: {e}",
                        jl_path.display(),
                        line_idx + 1
                    ),
                })?;

            if !val.is_object() {
                continue;
            }
            let (task, attempt_id) =
                crate::gym_cmd::forensics::trace_row_identity(&val).map_err(|e| {
                    TraceCliError::BisectFailed {
                        detail: format!(
                            "invalid trace identity at {}:{}: {e}",
                            jl_path.display(),
                            line_idx + 1
                        ),
                    }
                })?;
            let task_id = task.map(str::to_owned);
            // Shape A: `GymEpisodeLedgerRecord` (`{"status": "completed"|"errored", ...}`)
            if val.get("status").is_some()
                && (val.get("episode").is_some() || val.get("error").is_some())
            {
                if let Some(ep_obj) = val.get("episode").filter(|v| v.is_object()) {
                    record_packet_into_bisect_attempts(
                        ep_obj,
                        attempt_id,
                        task_id,
                        &mut legacy_seen_by_task,
                        attempts,
                    )?;
                } else if let Some(aid) = attempt_id {
                    observe_attempt(attempts, aid, task_id);
                }
                continue;
            }

            // Shape B: `GymEpisodeForensicPacket` (`failures.jsonl`)
            if val.get("patch_receipt").is_some()
                || val.get("verifier_receipt").is_some()
                || val.get("actor_turn_records").is_some()
                || val.get("final_epistemic_state").is_some()
            {
                record_packet_into_bisect_attempts(
                    &val,
                    attempt_id,
                    task_id,
                    &mut legacy_seen_by_task,
                    attempts,
                )?;
                continue;
            }

            // Shape C: `turns_stream.jsonl` per-turn envelope
            if let Some(aid) = attempt_id.or_else(|| task_id.clone()) {
                if let Ok(turn_rec) = serde_json::from_value::<ActorTurnStreamRecord>(val) {
                    observe_attempt(attempts, aid, task_id).add_stream_turn(turn_rec);
                }
            }
        }
    }
    reconcile_unscoped_attempts(attempts);
    for att in attempts.values_mut() {
        att.stream_turns.sort_by_key(|r| r.global_step);
    }
    Ok(())
}

pub(super) fn select_unique_bisect_attempt(
    attempts: &BisectAttempts,
    selector: Option<&str>,
    explicit_archive: Option<&Path>,
) -> Result<Option<ObservedBisectAttempt>, TraceCliError> {
    if attempts.is_empty() {
        return Ok(None);
    }
    let all_ids: Vec<_> = attempts
        .values()
        .map(ObservedBisectAttempt::label)
        .collect();

    if let Some(sel) = selector {
        let matched: Vec<&ObservedBisectAttempt> = attempts
            .values()
            .filter(|a| a.attempt_id == sel || a.matches_task_selector(sel))
            .collect();
        return match matched.len() {
            0 => Err(TraceCliError::BisectFailed {
                detail: format!(
                    "selector {sel:?} did not match any attempt_id or task_id in trace artifacts (available attempt_ids: {})",
                    all_ids.join(", ")
                ),
            }),
            1 => Ok(Some(matched[0].clone())),
            n => {
                let ids: Vec<_> = matched.iter().map(|a| a.label()).collect();
                Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous task_id or attempt_id {sel:?} matched {n} attempts ({}); pass a unique task_id or attempt_id",
                        ids.join(", ")
                    ),
                })
            }
        };
    }

    if let Some(arch) = explicit_archive {
        let arch_parent_name = arch
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());
        let arch_matched: Vec<&ObservedBisectAttempt> = attempts
            .values()
            .filter(|a| {
                a.recorded_archive_path.as_deref() == Some(arch)
                    || arch_parent_name == Some(a.attempt_id.as_str())
            })
            .collect();
        if arch_matched.len() == 1 {
            return Ok(Some(arch_matched[0].clone()));
        }
    }

    if attempts.len() == 1 {
        return Ok(attempts.values().next().cloned());
    }

    Err(TraceCliError::BisectFailed {
        detail: format!(
            "trace contains {} attempts ({}); pass --task <ATTEMPT_ID> to disambiguate",
            attempts.len(),
            all_ids.join(", ")
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gym_cmd::load_turn_records_from_jsonl_file;
    use serde_json::json;

    #[test]
    fn trace_readers_resolve_attempt_aliases_and_reject_conflicts_in_each_jsonl_shape() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("trace.jsonl");
        let collect = || {
            let mut attempts = std::collections::BTreeMap::new();
            collect_jsonl_bisect_attempts(std::slice::from_ref(&path), &mut attempts)?;
            Ok::<_, TraceCliError>(attempts)
        };
        for shape in ["stream", "bare", "wrapped"] {
            let row = |task: &str, alias: &str, attempt: &str, step: u32| {
                let turn = json!({
                    "global_step": step, "actor_id": ActorId::root(), "turn_id": TurnId(step),
                    "role_stance": "implementer", "channel": "read", "bank_spans": [],
                    "rng_seed": 1, "posture_after": "clean", "outcome_ok": true
                });
                let mut payload = match shape {
                    "stream" => turn,
                    _ => json!({"actor_turn_records": [turn]}),
                };
                payload["task_id"] = task.into();
                payload[alias] = attempt.into();
                if shape == "wrapped" {
                    json!({"status": "completed", "episode": payload})
                } else {
                    payload
                }
            };
            let first = row("task-1", "attempt_id", "a", 1);
            let second = row("task-1", "run_id", "b", 2);
            std::fs::write(&path, format!("{first}\n{second}\n")).unwrap();
            let turns = load_turn_records_from_jsonl_file(&path, Some("b")).unwrap();
            assert_eq!(turns.len(), 1, "{shape}");
            assert_eq!(turns[0].global_step, 2, "{shape}");
            assert!(
                load_turn_records_from_jsonl_file(&path, Some("task-1")).is_err(),
                "{shape}"
            );
            let attempts = collect().unwrap();
            assert!(select_unique_bisect_attempt(&attempts, Some("task-1"), None).is_err());
            assert_eq!(
                select_unique_bisect_attempt(&attempts, Some("b"), None)
                    .unwrap()
                    .unwrap()
                    .task_id
                    .as_deref(),
                Some("task-1")
            );

            let other_task = row("task-2", "episode_id", "a", 3);
            std::fs::write(&path, format!("{first}\n{other_task}\n")).unwrap();
            assert!(
                load_turn_records_from_jsonl_file(&path, Some("a")).is_err(),
                "{shape}"
            );
            let attempts = collect().unwrap();
            let TraceCliError::BisectFailed { detail } =
                select_unique_bisect_attempt(&attempts, Some("a"), None).unwrap_err()
            else {
                panic!("expected an ambiguity error")
            };
            assert!(
                detail.contains("task-1") && detail.contains("task-2"),
                "{detail}"
            );
            for (task, step) in [("task-1", 1), ("task-2", 3)] {
                let scoped = select_unique_bisect_attempt(&attempts, Some(task), None)
                    .unwrap()
                    .unwrap();
                assert_eq!(scoped.attempt_id, "a");
                assert_eq!(
                    scoped
                        .packet_turns
                        .iter()
                        .chain(&scoped.stream_turns)
                        .map(|r| r.global_step)
                        .collect::<Vec<_>>(),
                    [step]
                );
                let turns = load_turn_records_from_jsonl_file(&path, Some(task)).unwrap();
                assert_eq!(
                    turns.iter().map(|r| r.global_step).collect::<Vec<_>>(),
                    [step]
                );
            }

            let mut conflict = first;
            conflict["run_id"] = "b".into();
            std::fs::write(&path, conflict.to_string()).unwrap();
            assert!(
                load_turn_records_from_jsonl_file(&path, None).is_err(),
                "{shape}"
            );
            assert!(collect().is_err(), "{shape}");
        }
    }
}
