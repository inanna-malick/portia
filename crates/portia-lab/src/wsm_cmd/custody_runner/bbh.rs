//! `BBH-27` (`12` tool / `15` non-tool) and `BBH-Compose` untouched runner dispatch, task-file gold
//! resolution, and completion scoring (`wsm_cmd::custody_runner::bbh`).

use super::{
    assert_fresh_output_target, load_json_rows_flexible, run_checked_command, sha256_hex_str,
    strip_think_blocks, HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Canonical 12 BBH-27 tool tasks (`WSM/bbh_generic/PROTOCOL.md:38-41`;
/// `tracking_shuffled_objects_*` accepted as alias for `track_shuffled_objects_*` when unprefixed).
pub(crate) const BBH27_TOOL_TASKS: [&str; 12] = [
    "boolean_expressions",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "track_shuffled_objects_three_objects",
    "web_of_lies",
];

pub(super) fn is_canonical_bbh27_tool_task(task_name: &str) -> bool {
    BBH27_TOOL_TASKS.contains(&task_name)
        || matches!(
            task_name,
            "tracking_shuffled_objects_three_objects"
                | "tracking_shuffled_objects_five_objects"
                | "tracking_shuffled_objects_seven_objects"
        )
}

#[derive(Clone)]
pub(super) struct ComposeTaskItem {
    pub(super) id: String,
    pub(super) family: String,
    pub(super) question: String,
    atype: Option<String>,
    answer: String,
}

pub(super) fn run_bbh_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    validated_mux_path: Option<&Path>,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    if let Some(mux_path) = validated_mux_path {
        score_and_hash_bbh_mux_rows(wsm_repo_dir, mux_path, is_bbh27)
    } else if is_bbh27 {
        let cwd = wsm_repo_dir.join("bbh_generic/integrate/code");
        let out_json = arm_dir.join("arm_bbh27.json");
        assert_fresh_output_target(&out_json)?;
        let mut cmd = Command::new(python_bin);
        cmd.current_dir(&cwd).args([
            "run27_integ.py",
            &out_json.to_string_lossy(),
            "--model",
            &checkpoint_dir.to_string_lossy(),
            "--tools",
            "none",
            "--bs",
            "32",
            "--max_new",
            "600",
        ]);
        run_checked_command(&mut cmd, "bbh27/run27_integ.py")?;
        parse_and_hash_bbh_rows(Some(wsm_repo_dir), &out_json, true)
    } else {
        let cwd = wsm_repo_dir.join("bbh_generic/integrate/code");
        let out_json = arm_dir.join("arm_compose.json");
        assert_fresh_output_target(&out_json)?;
        let mut cmd = Command::new(python_bin);
        cmd.current_dir(&cwd).args([
            "eval_integ.py",
            &out_json.to_string_lossy(),
            "--model",
            &checkpoint_dir.to_string_lossy(),
            "--tools",
            "none",
            "--sets",
            "compose",
            "--bs",
            "32",
        ]);
        run_checked_command(&mut cmd, "bbh_compose/eval_integ.py")?;
        parse_and_hash_bbh_rows(Some(wsm_repo_dir), &out_json, false)
    }
}

fn normalize_bbh_token(s: &str) -> String {
    s.trim()
        .trim_end_matches('.')
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim()
        .to_string()
}

fn score_bbh_completion(out_txt: &str, gold_raw: &str) -> bool {
    let cleaned = strip_think_blocks(out_txt);
    let before_next_q = cleaned.split("\n\nQ:").next().unwrap_or(&cleaned);
    let lower = before_next_q.to_ascii_lowercase();
    let Some(pos) = lower.rfind("the answer is") else {
        return false;
    };
    let tail = &before_next_q[pos + "the answer is".len()..];
    let candidate_slice = tail.lines().next().unwrap_or(tail);
    let cand = normalize_bbh_token(candidate_slice.trim_start_matches(':'));
    let gold = normalize_bbh_token(gold_raw);
    if gold.is_empty() || cand.is_empty() {
        return false;
    }
    if cand.eq_ignore_ascii_case(&gold) {
        return true;
    }
    if gold.starts_with('(') && gold.ends_with(')') && gold.len() >= 3 {
        let inner = &gold[1..gold.len() - 1];
        if cand.eq_ignore_ascii_case(inner) {
            return true;
        }
        if let Some(first_word) = cand.split_whitespace().next() {
            let fw = normalize_bbh_token(first_word);
            if fw.eq_ignore_ascii_case(&gold)
                || (fw.len() == 1
                    && fw.as_bytes()[0].is_ascii_uppercase()
                    && fw.eq_ignore_ascii_case(inner))
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn load_optional_bbh_cot_prefix(wsm_repo_dir: &Path, task_name: &str) -> String {
    for rel in [
        format!("data/bbh/cot/{task_name}.txt"),
        format!("bbh_generic/data/cot/{task_name}.txt"),
    ] {
        let p = wsm_repo_dir.join(rel);
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Some((_, body)) = raw.split_once("-----") {
                return format!("{}\n\n", body.trim());
            }
            return format!("{}\n\n", raw.trim());
        }
    }
    String::new()
}

fn resolve_bbh27_data_dir(wsm_repo_dir: &Path) -> Option<PathBuf> {
    for rel in ["data/bbh/data", "bbh_generic/data/bbh", "data/bbh"] {
        let dir = wsm_repo_dir.join(rel);
        if dir.is_dir() {
            let has_task_json = fs::read_dir(&dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"));
            if has_task_json {
                return Some(dir);
            }
        }
    }
    None
}

pub(super) fn load_wsm_bbh27_task_gold_and_inputs(
    wsm_repo_dir: &Path,
) -> Result<BTreeMap<String, Vec<(String, String)>>> {
    let data_dir = resolve_bbh27_data_dir(wsm_repo_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM BBH-27 task directory (`data/bbh/data/*.json`) inside {}",
            wsm_repo_dir.display()
        )
    })?;
    let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for entry in fs::read_dir(&data_dir)
        .with_context(|| format!("failed reading {}", data_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(task_stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let raw: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("invalid BBH task JSON {}", path.display()))?;
        let examples = raw
            .get("examples")
            .and_then(serde_json::Value::as_array)
            .or_else(|| raw.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing `examples` array in {}", path.display()))?;
        let mut items = Vec::with_capacity(examples.len());
        for (idx, ex) in examples.iter().enumerate() {
            let inp = ex
                .get("input")
                .or_else(|| ex.get("question"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let target = ex
                .get("target")
                .or_else(|| ex.get("answer"))
                .or_else(|| ex.get("gold"))
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .or_else(|| v.as_i64().map(|n| n.to_string()))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing `target` in BBH task {} item {idx} ({})",
                        task_stem,
                        path.display()
                    )
                })?;
            items.push((inp, target));
        }
        out.insert(task_stem.to_string(), items);
    }
    ensure!(
        !out.is_empty(),
        "no BBH task JSON files found in {}",
        data_dir.display()
    );
    Ok(out)
}

fn resolve_wsm_compose_jsonl(wsm_repo_dir: &Path) -> Option<PathBuf> {
    for rel in [
        "bbh_generic/integrate/data/compose.jsonl",
        "bbh_generic/data/compose.jsonl",
        "data/bbh/compose.jsonl",
    ] {
        let p = wsm_repo_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub(super) fn load_wsm_compose_task_gold_and_inputs(
    wsm_repo_dir: &Path,
) -> Result<Vec<ComposeTaskItem>> {
    let path = resolve_wsm_compose_jsonl(wsm_repo_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM compose task file (`bbh_generic/integrate/data/compose.jsonl`) inside {}",
            wsm_repo_dir.display()
        )
    })?;
    let file = fs::File::open(&path)?;
    let mut out = Vec::new();
    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", path.display(), idx + 1))?;
        let id = val
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| format!("compose_{idx:02}"), str::to_owned);
        let family = val
            .get("family")
            .or_else(|| val.get("task"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("compose")
            .to_string();
        let question = val
            .get("question")
            .or_else(|| val.get("input"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let atype = val
            .get("atype")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let answer = val
            .get("answer")
            .or_else(|| val.get("target"))
            .or_else(|| val.get("gold"))
            .and_then(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .or_else(|| v.as_f64().map(|n| n.to_string()))
            })
            .ok_or_else(|| {
                anyhow::anyhow!("missing `answer` at {}:{}", path.display(), idx + 1)
            })?;
        out.push(ComposeTaskItem {
            id,
            family,
            question,
            atype,
            answer,
        });
    }
    ensure!(
        !out.is_empty(),
        "empty WSM compose task file {}",
        path.display()
    );
    Ok(out)
}

fn extract_first_integer_substr(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            return Some(&s[start..i]);
        }
        i += 1;
    }
    None
}

fn score_bbh_for_task(out_txt: &str, gold_raw: &str, task: &str, atype: Option<&str>) -> bool {
    let cleaned = strip_think_blocks(out_txt);
    let before_next_q = cleaned.split("\n\nQ:").next().unwrap_or(&cleaned);
    let lower = before_next_q.to_ascii_lowercase();
    let Some(pos) = lower.rfind("the answer is") else {
        return false;
    };
    let focus = before_next_q[pos + "the answer is".len()..]
        .trim_start()
        .lines()
        .next()
        .unwrap_or("")
        .trim();
    if focus.is_empty() {
        return false;
    }
    if atype == Some("num") {
        if let (Some(pn), Some(gn)) = (
            extract_first_number_f64(focus),
            extract_first_number_f64(gold_raw),
        ) {
            return (pn - gn).abs() <= 1e-6;
        }
        return false;
    }
    if atype.is_none() && matches!(task, "multistep_arithmetic_two" | "object_counting") {
        if let (Some(pi), Some(gi)) = (
            extract_first_integer_substr(focus),
            extract_first_integer_substr(gold_raw),
        ) {
            return pi == gi;
        }
        return false;
    }
    if atype == Some("bool") {
        let tail_lower = focus.to_ascii_lowercase();
        for tok in tail_lower.split(|c: char| !c.is_ascii_alphabetic()) {
            let mapped = match tok {
                "true" | "yes" => Some("True"),
                "false" | "no" => Some("False"),
                _ => None,
            };
            if let Some(m) = mapped {
                return m.eq_ignore_ascii_case(gold_raw.trim());
            }
        }
        return false;
    }
    score_bbh_completion(before_next_q, gold_raw)
}

fn extract_first_number_f64(s: &str) -> Option<f64> {
    let cleaned = s.replace([',', '$'], "");
    let bytes = cleaned.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            let mut seen_dot = false;
            while i < bytes.len() {
                if bytes[i].is_ascii_digit() {
                    i += 1;
                } else if bytes[i] == b'.'
                    && !seen_dot
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    seen_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            if let Ok(v) = cleaned[start..i].parse::<f64>() {
                if v.is_finite() {
                    return Some(v);
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_and_hash_bbh_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_bbh_verdicts_from_rows(wsm_repo_dir, rows, is_bbh27, false, out_json)
}

fn score_and_hash_bbh_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    is_bbh27: bool,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_bbh_verdicts_from_rows(Some(wsm_repo_dir), &rows, is_bbh27, true, mux_path)
}

fn build_bbh_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    is_bbh27: bool,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let bbh27_gold = match (is_bbh27, wsm_repo_dir) {
        (true, Some(repo)) if require_wsm_task_file_gold || resolve_bbh27_data_dir(repo).is_some() => {
            Some(load_wsm_bbh27_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };
    let compose_gold = match (!is_bbh27, wsm_repo_dir) {
        (true, Some(repo))
            if require_wsm_task_file_gold || resolve_wsm_compose_jsonl(repo).is_some() =>
        {
            Some(load_wsm_compose_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };

    let mut verdicts = Vec::with_capacity(rows.len());
    let mut per_task_counts: HashMap<String, usize> = HashMap::new();

    for (row_pos, row) in rows.iter().enumerate() {
        let raw_task = row
            .get("task")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let compose_ref = if !is_bbh27 {
            compose_gold.as_ref().and_then(|items| {
                if let Some(id_str) = row.get("id").and_then(serde_json::Value::as_str) {
                    items.iter().find(|it| it.id == id_str)
                } else {
                    let pos = row
                        .get("idx")
                        .or_else(|| row.get("i"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(row_pos, |v| v as usize);
                    items.get(pos)
                }
            })
        } else {
            None
        };
        let task = match raw_task {
            Some(t) => t,
            None if !is_bbh27 => compose_ref.map_or("compose", |c| c.family.as_str()),
            None => bail!(
                "missing non-empty `task` in BBH-27 row {row_pos} of {}",
                src_path.display()
            ),
        };

        let next_task_idx = per_task_counts.entry(task.to_string()).or_insert(0);
        let item_idx = row
            .get("idx")
            .or_else(|| row.get("i"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(*next_task_idx);
        *next_task_idx += 1;

        let out_txt = row
            .get("out")
            .or_else(|| row.get("response"))
            .or_else(|| row.get("text"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `out`/`response` in BBH row {row_pos} of {}",
                    src_path.display()
                )
            })?;

        let ok = if require_wsm_task_file_gold {
            // `Row A2`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            if is_bbh27 {
                let task_map = bbh27_gold.as_ref().expect("bbh27_gold loaded");
                let task_items = task_map.get(task).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 candidate task {task:?} at row {row_pos} not found in WSM task files"
                    )
                })?;
                let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 item index {item_idx} out of bounds for task {task:?} (len={})",
                        task_items.len()
                    )
                })?;
                score_bbh_for_task(out_txt, gold_str, task, None)
            } else {
                let comp_item = compose_ref.ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-Compose RowA2 candidate row {row_pos} in {} did not match any item in WSM compose.jsonl",
                        src_path.display()
                    )
                })?;
                score_bbh_for_task(out_txt, &comp_item.answer, task, comp_item.atype.as_deref())
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_map) = bbh27_gold {
            let task_items = task_map.get(task).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 task {task:?} not found in WSM task files")
            })?;
            let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 index {item_idx} out of bounds for task {task:?}")
            })?;
            score_bbh_for_task(out_txt, gold_str, task, None)
        } else if let Some(comp_item) = compose_ref {
            score_bbh_for_task(out_txt, &comp_item.answer, task, comp_item.atype.as_deref())
        } else if let Some(gold) = row
            .get("target")
            .or_else(|| row.get("gold"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            score_bbh_for_task(out_txt, gold, task, None)
        } else {
            bail!(
                "BBH row {row_pos} in {} missing boolean `ok` and `target`/`gold`",
                src_path.display()
            );
        };

        let stratum = if is_bbh27 {
            format!("task:{task}")
        } else {
            task.to_string()
        };
        let item_id_sha256 = if let Some(c) = compose_ref {
            sha256_hex_str(&format!("compose:{}", c.id))
        } else {
            sha256_hex_str(&format!("{task}:{item_idx}"))
        };
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256,
            stratum,
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: out_txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbh27_micro_macro_protocol_split_and_stable_per_task_ids_contract() {
        assert!(BBH27_TOOL_TASKS.contains(&"multistep_arithmetic_two"));
        assert!(!BBH27_TOOL_TASKS.contains(&"date_understanding"));

        let tmp = tempfile::TempDir::new().unwrap();
        let fwd_json = tmp.path().join("compose_fwd.json");
        let rev_json = tmp.path().join("compose_rev.json");

        let rows_fwd = serde_json::json!({
            "rows": [
                {"task": "compose_alpha", "ok": true, "out": "a0"},
                {"task": "compose_alpha", "ok": false, "out": "a1"},
                {"task": "compose_beta", "ok": true, "out": "b0"}
            ]
        });
        let rows_rev = serde_json::json!({
            "rows": [
                {"task": "compose_beta", "ok": true, "out": "b0"},
                {"task": "compose_alpha", "ok": true, "out": "a0"},
                {"task": "compose_alpha", "ok": false, "out": "a1"}
            ]
        });
        fs::write(&fwd_json, serde_json::to_vec(&rows_fwd).unwrap()).unwrap();
        fs::write(&rev_json, serde_json::to_vec(&rows_rev).unwrap()).unwrap();

        let v_fwd = parse_and_hash_bbh_rows(None, &fwd_json, false).unwrap();
        let v_rev = parse_and_hash_bbh_rows(None, &rev_json, false).unwrap();
        let map_fwd: BTreeMap<_, _> = v_fwd
            .iter()
            .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
            .collect();
        let map_rev: BTreeMap<_, _> = v_rev
            .iter()
            .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
            .collect();
        assert_eq!(
            map_fwd, map_rev,
            "per-task `{{task}}:{{idx}}` IDs must be invariant to task ordering"
        );
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:0")));
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:1")));
        assert!(map_fwd.contains_key(&sha256_hex_str("compose_beta:0")));
    }
}
