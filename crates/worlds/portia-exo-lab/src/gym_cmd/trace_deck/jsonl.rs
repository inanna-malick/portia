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
    let mut matched_attempts = std::collections::BTreeSet::new();
    let mut matched_tasks = std::collections::BTreeSet::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        if !val.is_object() {
            continue;
        }
        let (task, attempt) = crate::gym_cmd::forensics::trace_row_identity(&val)?;
        if let Some(filter) = episode_or_task_filter.filter(|f| !f.is_empty()) {
            if Some(filter) != task && Some(filter) != attempt.as_deref() {
                continue;
            }
        }

        // Wrapped ledger packets can be partial, while failures.jsonl contains bare packets.
        let packet = val.get("episode").filter(|v| v.is_object());
        let records = packet.unwrap_or(&val)["actor_turn_records"].as_array();
        if let Some(records) = records {
            for item in records {
                out.push(serde_json::from_value(item.clone())?);
            }
        } else if packet.is_none() {
            let Ok(rec) = ActorTurnStreamRecord::deserialize(&val) else {
                continue;
            };
            out.push(rec);
        }

        if let Some(id) = attempt.as_deref().or(task) {
            matched_attempts.insert(id.to_owned());
        }
        if let Some(id) = task {
            matched_tasks.insert(id.to_owned());
        }
    }
    if matched_attempts.len() > 1 || matched_tasks.len() > 1 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "ambiguous JSONL episode filter {episode_or_task_filter:?} matched tasks {matched_tasks:?} and attempts {matched_attempts:?}"
            ),
        )));
    }
    out.sort_by_key(|r| r.global_step);
    Ok(out)
}
