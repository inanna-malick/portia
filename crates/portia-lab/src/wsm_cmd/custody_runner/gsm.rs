//! `GSM8K` (`test`) and `GSM-Hard` (`hard`) untouched runner dispatch, few-shot loader, and
//! `#### <num>` completion scoring (`wsm_cmd::custody_runner::gsm`).

use super::{
    assert_fresh_output_target, load_json_rows_flexible, run_checked_command, sha256_hex_str,
    strip_think_blocks, HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn run_gsm_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    validated_mux_path: Option<&Path>,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    if let Some(mux_path) = validated_mux_path {
        score_and_hash_gsm_mux_rows(wsm_repo_dir, mux_path, split)
    } else {
        let out_json = arm_dir.join(format!("arm_gsm_{split}.json"));
        assert_fresh_output_target(&out_json)?;
        let mut cmd = Command::new(python_bin);
        cmd.current_dir(wsm_repo_dir)
            .env("PYTHONPATH", ".")
            .args([
                "scripts/run_gsm.py",
                &out_json.to_string_lossy(),
                "--model",
                &checkpoint_dir.to_string_lossy(),
                "--split",
                split,
                "--mode",
                "plain",
                "--bs",
                "32",
            ]);
        run_checked_command(&mut cmd, "gsm/run_gsm.py")?;
        parse_and_hash_gsm_rows(Some(wsm_repo_dir), &out_json, split)
    }
}

/// Match `micromachines/calcfmt.py:140-142`: strip `<<...>>` calculator annotations from GSM8K solutions.
fn strip_gsm_calc_annotations(sol: &str) -> String {
    let mut out = String::with_capacity(sol.len());
    let mut rest = sol;
    while let Some(open) = rest.find("<<") {
        out.push_str(&rest[..open]);
        if let Some(close) = rest[open + 2..].find(">>") {
            rest = &rest[open + 2 + close + 2..];
        } else {
            out.push_str(&rest[open..]);
            return out.trim().to_owned();
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}

fn parse_leading_gsm_number(raw: &str) -> Option<f64> {
    let s = raw.trim_start();
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
    }
    let start_num = i;
    let mut saw_digit = false;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
        if bytes[i].is_ascii_digit() {
            saw_digit = true;
        }
        i += 1;
    }
    if i < bytes.len()
        && bytes[i] == b'.'
        && i + 1 < bytes.len()
        && bytes[i + 1].is_ascii_digit()
    {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit || i == start_num {
        return None;
    }
    let no_commas = s[..i].replace(',', "");
    let v = no_commas.parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn extract_gsm_pred_number_str(s: &str) -> Option<f64> {
    let cleaned = strip_think_blocks(s);
    let truncated = cleaned.split("\n\n").next().unwrap_or("");
    let bytes = truncated.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    for pos in 0..=bytes.len() - 4 {
        if &bytes[pos..pos + 4] == b"####" {
            if let Some(v) = parse_leading_gsm_number(&truncated[pos + 4..]) {
                return Some(v);
            }
        }
    }
    None
}

fn extract_gsm_gold_number_str(gold_txt: &str) -> Option<f64> {
    let cleaned = strip_think_blocks(gold_txt);
    let tail = cleaned
        .rsplit_once("####")
        .map_or(cleaned.as_str(), |(_, t)| t);
    parse_leading_gsm_number(tail)
}

fn score_gsm_completion(out_txt: &str, gold_txt: &str) -> bool {
    match (
        extract_gsm_pred_number_str(out_txt),
        extract_gsm_gold_number_str(gold_txt),
    ) {
        (Some(pred), Some(gold)) => (pred - gold).abs() <= 1e-6 * 1.0_f64.max(gold.abs()),
        _ => false,
    }
}

fn resolve_wsm_gsm_task_jsonl(wsm_repo_dir: &Path, split: &str) -> Option<PathBuf> {
    let candidates = if split == "test" {
        ["data/gsm8k/test.jsonl", "gsm8k/data/test.jsonl"]
    } else {
        ["data/gsmhard/test.jsonl", "data/gsm_hard/test.jsonl"]
    };
    for rel in candidates {
        let p = wsm_repo_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub(super) fn load_wsm_gsm_task_gold_and_inputs(
    wsm_repo_dir: &Path,
    split: &str,
) -> Result<(String, Vec<(String, String)>)> {
    let task_path = resolve_wsm_gsm_task_jsonl(wsm_repo_dir, split).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM GSM `{split}` task file (`data/{}/test.jsonl`) inside {}",
            if split == "test" { "gsm8k" } else { "gsmhard" },
            wsm_repo_dir.display()
        )
    })?;
    let mut shot_questions = BTreeSet::new();
    let mut shots_prefix = String::new();
    let shots_path = wsm_repo_dir.join("data/gsm8k/shots_v1.json");
    if shots_path.is_file() {
        let shots_val: serde_json::Value = serde_json::from_slice(&fs::read(&shots_path)?)?;
        if let Some(arr) = shots_val.as_array() {
            for s in arr {
                let q = s
                    .get("question")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if !q.is_empty() {
                    shot_questions.insert(q.to_string());
                }
                let sol = s
                    .get("solution")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let ans = s
                    .get("answer")
                    .and_then(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .or_else(|| v.as_f64().map(|n| n.to_string()))
                    })
                    .unwrap_or_default();
                let sol_clean = strip_gsm_calc_annotations(sol);
                shots_prefix.push_str(&format!("Question: {q}\nAnswer: {sol_clean}\n#### {ans}\n\n"));
            }
        }
    }

    let file = fs::File::open(&task_path)?;
    let mut items = Vec::new();
    for (line_no, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", task_path.display(), line_no + 1))?;
        let q = val
            .get("question")
            .or_else(|| val.get("input"))
            .or_else(|| val.get("q"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        if !q.is_empty() && shot_questions.contains(&q) {
            continue;
        }
        let ans_val = val
            .get("answer")
            .or_else(|| val.get("target"))
            .or_else(|| val.get("gold"))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `answer`/`target` at {}:{}",
                    task_path.display(),
                    line_no + 1
                )
            })?;
        let raw_ans = ans_val
            .as_str()
            .map(str::to_owned)
            .or_else(|| ans_val.as_f64().map(|n| n.to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "non-scalar `answer`/`target` at {}:{}",
                    task_path.display(),
                    line_no + 1
                )
            })?;
        let gold = raw_ans
            .rsplit_once("####")
            .map_or(raw_ans.as_str(), |(_, tail)| tail)
            .trim()
            .replace(',', "");
        items.push((q, gold));
    }
    ensure!(
        !items.is_empty(),
        "empty WSM GSM `{split}` task file {}",
        task_path.display()
    );
    Ok((shots_prefix, items))
}

fn parse_and_hash_gsm_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_gsm_verdicts_from_rows(wsm_repo_dir, rows, split, false, out_json)
}

fn score_and_hash_gsm_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    split: &str,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_gsm_verdicts_from_rows(Some(wsm_repo_dir), &rows, split, true, mux_path)
}

fn build_gsm_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    split: &str,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let gsm_task_gold = match wsm_repo_dir {
        Some(repo)
            if require_wsm_task_file_gold || resolve_wsm_gsm_task_jsonl(repo, split).is_some() =>
        {
            Some(load_wsm_gsm_task_gold_and_inputs(repo, split)?.1)
        }
        _ => None,
    };

    let mut verdicts = Vec::with_capacity(rows.len());
    for (fallback_idx, row) in rows.iter().enumerate() {
        let idx = row
            .get("i")
            .or_else(|| row.get("idx"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(fallback_idx as u64);
        let out_txt = row
            .get("out")
            .or_else(|| row.get("response"))
            .or_else(|| row.get("text"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `out`/`response` in GSM row {fallback_idx} of {}",
                    src_path.display()
                )
            })?;

        let ok = if require_wsm_task_file_gold {
            // `Row A2`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            let task_items = gsm_task_gold.as_ref().expect("gsm_task_gold loaded");
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` RowA2 item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            score_gsm_completion(out_txt, gold_str)
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_items) = gsm_task_gold {
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            score_gsm_completion(out_txt, gold_str)
        } else if let Some(gold) = row
            .get("gold")
            .or_else(|| row.get("target"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            score_gsm_completion(out_txt, gold)
        } else {
            bail!(
                "GSM row {fallback_idx} in {} missing boolean `ok` and `gold`/`answer`",
                src_path.display()
            );
        };

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("gsm:{split}:{idx}")),
            stratum: format!("gsm_{split}"),
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: out_txt.split_whitespace().count(),
        });
    }
    Ok(verdicts)
}
