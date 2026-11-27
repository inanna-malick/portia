use super::*;

/// Load [`ActorTurnStreamRecord`]s from a JSONL trace (`turns_stream.jsonl`, `<report>.episodes.jsonl`,
/// or `failures.jsonl`), optionally filtered by `episode_id` or `task_id`.
pub fn load_turn_records_from_jsonl_file(
    jsonl_path: &Path,
    episode_or_task_filter: Option<&str>,
) -> Result<Vec<ActorTurnStreamRecord>, GymError> {
    use std::io::BufRead;
    let file = std::fs::File::open(jsonl_path)?;
    let reader = std::io::BufReader::new(file);
    let mut out = Vec::new();
    let mut matched_episodes = std::collections::BTreeSet::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        // Shape A: `GymEpisodeLedgerRecord` (`{"status": "completed", "task_id": ..., "episode": {...}}`)
        if let Some(ep_obj) = val.get("episode").filter(|v| v.is_object()) {
            let tid = ep_obj
                .get("task_id")
                .and_then(serde_json::Value::as_str)
                .or_else(|| val.get("task_id").and_then(serde_json::Value::as_str))
                .unwrap_or("");
            let eid = ep_obj
                .get("episode_id")
                .and_then(serde_json::Value::as_str)
                .or_else(|| val.get("episode_id").and_then(serde_json::Value::as_str))
                .unwrap_or("");
            if episode_or_task_filter.is_none_or(|f| f.is_empty() || f == eid || f == tid) {
                let attempt_key = if eid.is_empty() { tid } else { eid };
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key.to_owned());
                }
                if let Some(arr) = ep_obj
                    .get("actor_turn_records")
                    .and_then(serde_json::Value::as_array)
                {
                    for item in arr {
                        out.push(serde_json::from_value(item.clone())?);
                    }
                }
            }
            continue;
        }
        // Shape B: `GymEpisodeForensicPacket` (`failures.jsonl`)
        if let Some(arr) = val
            .get("actor_turn_records")
            .and_then(serde_json::Value::as_array)
        {
            let tid = val
                .get("task_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let eid = val
                .get("episode_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if episode_or_task_filter.is_none_or(|f| f.is_empty() || f == eid || f == tid) {
                let attempt_key = if eid.is_empty() { tid } else { eid };
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key.to_owned());
                }
                for item in arr {
                    out.push(serde_json::from_value(item.clone())?);
                }
            }
            continue;
        }
        // Shape C: `JsonlEnvelope` (`turns_stream.jsonl`)
        let eid = val
            .get("episode_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let tid = val
            .get("task_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if episode_or_task_filter.is_none_or(|f| f.is_empty() || f == eid || f == tid) {
            let attempt_key = if eid.is_empty() {
                tid.to_owned()
            } else {
                eid.to_owned()
            };
            if let Ok(rec) = serde_json::from_value::<ActorTurnStreamRecord>(val) {
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key);
                }
                out.push(rec);
            }
        }
    }
    if matched_episodes.len() > 1 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "ambiguous JSONL episode filter {:?} matched multiple attempts {:?}",
                episode_or_task_filter, matched_episodes
            ),
        )));
    }
    out.sort_by_key(|r| r.global_step);
    Ok(out)
}
