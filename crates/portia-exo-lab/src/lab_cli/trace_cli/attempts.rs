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

fn non_empty_json_str(val: &serde_json::Value, keys: &[&str]) -> Option<String> {
    for &key in keys {
        if let Some(s) = val.get(key).and_then(serde_json::Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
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
        self.task_id.as_deref() == Some(sel)
            || infer_task_id_from_attempt_id(&self.attempt_id).as_deref() == Some(sel)
    }
}

fn record_packet_into_bisect_attempts(
    pkt_obj: &serde_json::Value,
    fallback_attempt_id: Option<String>,
    fallback_task_id: Option<String>,
    legacy_seen_by_task: &mut std::collections::BTreeMap<String, usize>,
    attempts: &mut std::collections::BTreeMap<String, ObservedBisectAttempt>,
) -> Result<(), TraceCliError> {
    let explicit_aid = non_empty_json_str(pkt_obj, &["attempt_id", "episode_id", "run_id"])
        .or(fallback_attempt_id);
    let tid = non_empty_json_str(pkt_obj, &["task_id"])
        .or(fallback_task_id)
        .or_else(|| {
            explicit_aid
                .as_deref()
                .and_then(infer_task_id_from_attempt_id)
        });

    let key = if let Some(aid) = explicit_aid {
        aid
    } else {
        let base_tid = tid.clone().unwrap_or_else(|| "unknown-task".to_string());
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

    let entry = attempts
        .entry(key.clone())
        .or_insert_with(|| ObservedBisectAttempt {
            attempt_id: key,
            ..ObservedBisectAttempt::default()
        });
    if entry.task_id.is_none() {
        entry.task_id = tid;
    }
    if let Some(arch_str) = pkt_obj
        .get("patch_receipt")
        .and_then(|pr| non_empty_json_str(pr, &["jj_replay_archive_path"]))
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
    attempts: &mut std::collections::BTreeMap<String, ObservedBisectAttempt>,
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

            // Shape A: `GymEpisodeLedgerRecord` (`{"status": "completed"|"errored", ...}`)
            if val.get("status").is_some()
                && (val.get("episode").is_some() || val.get("error").is_some())
            {
                let top_aid = non_empty_json_str(&val, &["attempt_id", "episode_id", "run_id"]);
                let top_tid = non_empty_json_str(&val, &["task_id"]);
                if let Some(ep_obj) = val.get("episode").filter(|v| v.is_object()) {
                    record_packet_into_bisect_attempts(
                        ep_obj,
                        top_aid,
                        top_tid,
                        &mut legacy_seen_by_task,
                        attempts,
                    )?;
                } else if let Some(aid) = top_aid {
                    let entry =
                        attempts
                            .entry(aid.clone())
                            .or_insert_with(|| ObservedBisectAttempt {
                                attempt_id: aid.clone(),
                                ..ObservedBisectAttempt::default()
                            });
                    if entry.task_id.is_none() {
                        entry.task_id = top_tid.or_else(|| infer_task_id_from_attempt_id(&aid));
                    }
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
                    None,
                    None,
                    &mut legacy_seen_by_task,
                    attempts,
                )?;
                continue;
            }

            // Shape C: `turns_stream.jsonl` per-turn envelope
            if let Some(aid) = non_empty_json_str(&val, &["attempt_id", "episode_id", "run_id"])
                .or_else(|| non_empty_json_str(&val, &["task_id"]))
            {
                let tid = non_empty_json_str(&val, &["task_id"])
                    .or_else(|| infer_task_id_from_attempt_id(&aid));
                if let Ok(turn_rec) = serde_json::from_value::<ActorTurnStreamRecord>(val) {
                    let entry =
                        attempts
                            .entry(aid.clone())
                            .or_insert_with(|| ObservedBisectAttempt {
                                attempt_id: aid,
                                ..ObservedBisectAttempt::default()
                            });
                    if entry.task_id.is_none() {
                        entry.task_id = tid;
                    }
                    let dup = entry.stream_turns.iter().any(|existing| {
                        existing.global_step == turn_rec.global_step
                            && existing.actor_id == turn_rec.actor_id
                            && existing.turn_id == turn_rec.turn_id
                    });
                    if !dup {
                        entry.stream_turns.push(turn_rec);
                    }
                }
            }
        }
    }
    for att in attempts.values_mut() {
        att.stream_turns.sort_by_key(|r| r.global_step);
    }
    Ok(())
}

pub(super) fn select_unique_bisect_attempt(
    attempts: &std::collections::BTreeMap<String, ObservedBisectAttempt>,
    selector: Option<&str>,
    explicit_archive: Option<&Path>,
) -> Result<Option<ObservedBisectAttempt>, TraceCliError> {
    if attempts.is_empty() {
        return Ok(None);
    }
    let all_ids: Vec<&str> = attempts.keys().map(String::as_str).collect();

    if let Some(sel) = selector {
        if let Some(exact) = attempts.get(sel) {
            return Ok(Some(exact.clone()));
        }
        let matched: Vec<&ObservedBisectAttempt> = attempts
            .values()
            .filter(|a| a.matches_task_selector(sel))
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
                let ids: Vec<&str> = matched.iter().map(|a| a.attempt_id.as_str()).collect();
                Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous task_id {sel:?} matched {n} attempts ({}); pass --task <ATTEMPT_ID> to disambiguate",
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
