//! `GSM8K` (`test`) and `GSM-Hard` (`hard`) untouched runner dispatch, few-shot loader, and
//! `#### <num>` completion scoring (`wsm_cmd::custody_runner::gsm`).

use super::{
    assert_fresh_output_target, load_json_rows_flexible, run_checked_command, sha256_hex_str,
    HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) struct GsmLoadedTaskSplit {
    pub(super) shots_prefix: String,
    pub(super) shot_segments: Vec<String>,
    pub(super) items: Vec<(String, String)>,
}

pub(super) fn run_gsm_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    validated_mux_path: Option<&Path>,
    split: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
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

fn match_calc_annotation_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if !bytes.starts_with(b"<<") {
        return None;
    }
    let mut j = 2usize;
    while j < bytes.len() && !matches!(bytes[j], b'=' | b'<' | b'>') {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'=' {
        return None;
    }
    j += 1;
    while j < bytes.len() && !matches!(bytes[j], b'<' | b'>') {
        j += 1;
    }
    if bytes[j..].starts_with(b">>") {
        Some(j + 2)
    } else {
        None
    }
}

/// Match `micromachines/calcfmt.py:43,140-142`: `re.sub(r'<<([^=<>]*)=([^<>]*)>>', '', body).strip()`.
fn strip_gsm_calc_annotations(sol: &str) -> String {
    let mut out = String::with_capacity(sol.len());
    let mut i = 0usize;
    while i < sol.len() {
        if let Some(ann_len) = match_calc_annotation_len(&sol[i..]) {
            i += ann_len;
        } else {
            let ch = sol[i..].chars().next().expect("non-empty tail");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out.trim().to_owned()
}

fn unicode_decimal_digit_ascii(ch: char) -> Option<char> {
    if ch.is_ascii_digit() {
        return Some(ch);
    }
    const ZERO_BASES: &[u32] = &[
        0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
        0x0D66, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x17E0, 0x1810, 0xFF10, 0x1D7CE, 0x1D7D8, 0x1D7E2,
        0x1D7EC, 0x1D7F6,
    ];
    let cp = ch as u32;
    for &base in ZERO_BASES {
        if (base..base + 10).contains(&cp) {
            return Some((b'0' + (cp - base) as u8) as char);
        }
    }
    None
}

fn has_exponent_suffix(tail: &str) -> bool {
    let mut chars = tail.chars();
    let Some(e_ch) = chars.next() else {
        return false;
    };
    if !matches!(e_ch, 'e' | 'E') {
        return false;
    }
    let Some(next) = chars.next() else {
        return false;
    };
    if matches!(next, '+' | '-') {
        chars
            .next()
            .and_then(unicode_decimal_digit_ascii)
            .is_some()
    } else {
        unicode_decimal_digit_ascii(next).is_some()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum LeadingNumberOutcome {
    Matched(f64),
    RejectedExponent,
    NoMatch,
}

fn scan_leading_gsm_number(raw: &str) -> LeadingNumberOutcome {
    let s = raw.trim_start();
    if s.is_empty() {
        return LeadingNumberOutcome::NoMatch;
    }
    let mut normalized = String::new();
    let mut idx = 0usize;
    if s.starts_with('-') {
        normalized.push('-');
        idx += 1;
    }
    let mut saw_digit = false;
    while idx < s.len() {
        let ch = s[idx..].chars().next().expect("char");
        if let Some(d) = unicode_decimal_digit_ascii(ch) {
            normalized.push(d);
            saw_digit = true;
            idx += ch.len_utf8();
        } else if ch == ',' {
            idx += 1;
        } else {
            break;
        }
    }
    if idx < s.len() && s[idx..].starts_with('.') {
        let after_dot = &s[idx + 1..];
        if after_dot
            .chars()
            .next()
            .and_then(unicode_decimal_digit_ascii)
            .is_some()
        {
            normalized.push('.');
            idx += 1;
            while idx < s.len() {
                let ch = s[idx..].chars().next().expect("char");
                if let Some(d) = unicode_decimal_digit_ascii(ch) {
                    normalized.push(d);
                    saw_digit = true;
                    idx += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
    }
    if !saw_digit {
        return LeadingNumberOutcome::NoMatch;
    }
    if has_exponent_suffix(&s[idx..]) {
        return LeadingNumberOutcome::RejectedExponent;
    }
    match normalized.parse::<f64>() {
        Ok(v) if v.is_finite() => LeadingNumberOutcome::Matched(v),
        Ok(_) | Err(_) => LeadingNumberOutcome::NoMatch,
    }
}

fn strip_leading_closed_think_prefix(s: &str) -> &str {
    let trimmed = s.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        if let Some(close_rel) = after_open.find("</think>") {
            return &after_open[close_rel + "</think>".len()..];
        }
    }
    s
}

fn extract_first_gsm_hash_number_in_paragraph(paragraph: &str) -> Option<f64> {
    let mut search_from = 0usize;
    while let Some(rel) = paragraph[search_from..].find("####") {
        let after_hash = search_from + rel + 4;
        match scan_leading_gsm_number(&paragraph[after_hash..]) {
            LeadingNumberOutcome::Matched(v) => return Some(v),
            LeadingNumberOutcome::RejectedExponent => return None,
            LeadingNumberOutcome::NoMatch => {
                search_from = after_hash;
            }
        }
    }
    None
}

fn extract_gsm_pred_number_raw_no_think(s: &str) -> Option<f64> {
    let no_eos = s.replace("<|endoftext|>", "");
    let truncated = no_eos.split("\n\n").next().unwrap_or("");
    extract_first_gsm_hash_number_in_paragraph(truncated)
}

fn extract_gsm_pred_number_str(s: &str) -> Option<f64> {
    let no_eos = s.replace("<|endoftext|>", "");
    let body = strip_leading_closed_think_prefix(&no_eos);
    let truncated = body.split("\n\n").next().unwrap_or("");
    extract_first_gsm_hash_number_in_paragraph(truncated)
}

fn extract_gsm_gold_number_str(gold_txt: &str) -> Option<f64> {
    let tail = gold_txt
        .rsplit_once("####")
        .map_or(gold_txt, |(_, t)| t)
        .trim();
    if tail.is_empty() {
        return None;
    }
    let mut normalized = String::with_capacity(tail.len());
    for ch in tail.chars() {
        if ch == ',' {
            continue;
        }
        if let Some(d) = unicode_decimal_digit_ascii(ch) {
            normalized.push(d);
        } else {
            normalized.push(ch);
        }
    }
    let v = normalized.parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn gsm_numbers_agree(pred: Option<f64>, gold: Option<f64>) -> bool {
    match (pred, gold) {
        (Some(p), Some(g)) => (p - g).abs() <= 1e-6 * 1.0_f64.max(g.abs()),
        (None, _) | (Some(_), None) => false,
    }
}

fn score_gsm_completion(out_txt: &str, gold_txt: &str) -> bool {
    gsm_numbers_agree(
        extract_gsm_pred_number_str(out_txt),
        extract_gsm_gold_number_str(gold_txt),
    )
}

fn score_gsm_completion_upstream_raw(out_txt: &str, gold_txt: &str) -> bool {
    gsm_numbers_agree(
        extract_gsm_pred_number_raw_no_think(out_txt),
        extract_gsm_gold_number_str(gold_txt),
    )
}

pub(super) fn resolve_wsm_gsm_task_jsonl(wsm_repo_dir: &Path, split: &str) -> Option<PathBuf> {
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
) -> Result<GsmLoadedTaskSplit> {
    let task_path = resolve_wsm_gsm_task_jsonl(wsm_repo_dir, split).ok_or_else(|| {
        anyhow::anyhow!(
            "missing WSM GSM `{split}` task file (`data/{}/test.jsonl`) inside {}",
            if split == "test" { "gsm8k" } else { "gsmhard" },
            wsm_repo_dir.display()
        )
    })?;
    let mut shot_questions = BTreeSet::new();
    let mut shots_prefix = String::new();
    let mut shot_segments = Vec::new();
    let shots_path = wsm_repo_dir.join("data/gsm8k/shots_v1.json");
    let has_real_calcfmt = wsm_repo_dir.join("micromachines/calcfmt.py").is_file();
    if shots_path.symlink_metadata().is_ok() {
        ensure!(
            shots_path.is_file(),
            "GSM shots asset {} exists but is not a regular file",
            shots_path.display()
        );
        let shots_val: serde_json::Value = serde_json::from_slice(&fs::read(&shots_path)?)
            .with_context(|| format!("invalid JSON in {}", shots_path.display()))?;
        let arr = shots_val.as_array().ok_or_else(|| {
            anyhow::anyhow!(
                "malformed GSM shots file {}: expected JSON array",
                shots_path.display()
            )
        })?;
        for (shot_idx, s) in arr.iter().enumerate() {
            let obj = s.as_object().ok_or_else(|| {
                anyhow::anyhow!(
                    "malformed GSM shot[{shot_idx}] in {}: expected JSON object",
                    shots_path.display()
                )
            })?;
            let q = obj
                .get("question")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing string `question` in GSM shot[{shot_idx}] of {}",
                        shots_path.display()
                    )
                })?;
            let sol = obj
                .get("solution")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing string `solution` in GSM shot[{shot_idx}] of {}",
                        shots_path.display()
                    )
                })?;
            ensure!(
                !sol.contains("####"),
                "unexpected `####` delimiter inside GSM shot[{shot_idx}] `solution` in {}",
                shots_path.display()
            );
            let ans = obj
                .get("answer")
                .and_then(|v| {
                    v.as_str().map(str::to_owned).or_else(|| {
                        v.as_f64()
                            .filter(|n| n.is_finite())
                            .map(|n| n.to_string())
                    })
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing string/numeric `answer` in GSM shot[{shot_idx}] of {}",
                        shots_path.display()
                    )
                })?;
            shot_questions.insert(q.to_string());
            let sol_clean = strip_gsm_calc_annotations(sol);
            let ans_clean = ans.trim().replace(',', "");
            let seg = format!("Question: {q}\nAnswer: {sol_clean}\n#### {ans_clean}\n\n");
            shots_prefix.push_str(&seg);
            shot_segments.push(seg);
        }
    } else if has_real_calcfmt {
        bail!(
            "missing required WSM GSM shots file {}",
            shots_path.display()
        );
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
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `question` at {}:{}",
                    task_path.display(),
                    line_no + 1
                )
            })?
            .to_string();
        if shot_questions.contains(&q) {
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
            .or_else(|| {
                ans_val
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .map(|n| n.to_string())
            })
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
        ensure!(
            extract_gsm_gold_number_str(&gold).is_some(),
            "unparseable authoritative GSM gold {gold:?} at {}:{}",
            task_path.display(),
            line_no + 1
        );
        items.push((q, gold));
    }
    ensure!(
        !items.is_empty(),
        "empty WSM GSM `{split}` task file {}",
        task_path.display()
    );
    Ok(GsmLoadedTaskSplit {
        shots_prefix,
        shot_segments,
        items,
    })
}

fn parse_and_hash_gsm_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    split: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let rows = super::load_scorer_rows(out_json)?;
    build_gsm_verdicts_from_rows(wsm_repo_dir, &rows, split, false, out_json)
}

fn score_and_hash_gsm_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    split: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_gsm_verdicts_from_rows(Some(wsm_repo_dir), &rows, split, true, mux_path)
}

fn build_gsm_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    split: &str,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let gsm_task_gold = wsm_repo_dir
        .filter(|repo| require_wsm_task_file_gold || resolve_wsm_gsm_task_jsonl(repo, split).is_some())
        .map(|repo| load_wsm_gsm_task_gold_and_inputs(repo, split).map(|loaded| loaded.items))
        .transpose()?;

    let mut verdicts = Vec::with_capacity(rows.len());
    let mut saw_leading_think = false;
    let mut raw_no_think_passed = 0usize;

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

        if out_txt.trim_start().starts_with("<think>") {
            saw_leading_think = true;
        }

        let (ok, raw_ok) = if require_wsm_task_file_gold {
            // `Row A2`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            let task_items = gsm_task_gold.as_ref().expect("gsm_task_gold loaded");
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` RowA2 item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            (
                score_gsm_completion(out_txt, gold_str),
                score_gsm_completion_upstream_raw(out_txt, gold_str),
            )
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            (b, b)
        } else if let Some(ref task_items) = gsm_task_gold {
            let (_q, gold_str) = task_items.get(idx as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "GSM `{split}` item index {idx} out of bounds for WSM task file (len={})",
                    task_items.len()
                )
            })?;
            (
                score_gsm_completion(out_txt, gold_str),
                score_gsm_completion_upstream_raw(out_txt, gold_str),
            )
        } else if let Some(gold) = row
            .get("gold")
            .or_else(|| row.get("target"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            (
                score_gsm_completion(out_txt, gold),
                score_gsm_completion_upstream_raw(out_txt, gold),
            )
        } else {
            bail!(
                "GSM row {fallback_idx} in {} missing boolean `ok` and `gold`/`answer`",
                src_path.display()
            );
        };
        raw_no_think_passed += usize::from(raw_ok);

        let emitted_tokens = row
            .get("n_tok")
            .or_else(|| row.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .or_else(|| {
                row.get("ids")
                    .and_then(serde_json::Value::as_array)
                    .map(Vec::len)
            })
            .unwrap_or_else(|| out_txt.split_whitespace().count());
        let finish_kind = super::optional_scorer_finish_kind(row.get("finish"))
            .with_context(|| format!("invalid `finish` for GSM item gsm:{split}:{idx} in {}", src_path.display()))?;

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("gsm:{split}:{idx}")),
            stratum: format!("gsm_{split}"),
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind,
            emitted_tokens,
        });
    }

    let mut extra_strata = BTreeMap::new();
    if saw_leading_think && !rows.is_empty() {
        extra_strata.insert(
            "gsm_upstream_raw_no_think_strip".to_string(),
            100.0 * (raw_no_think_passed as f64) / (rows.len() as f64),
        );
    }
    Ok((verdicts, extra_strata))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsm_row_finish_contract() {
        let repo = tempfile::tempdir().unwrap();
        for (split, subdir) in [("test", "gsm8k"), ("hard", "gsmhard")] {
            let data = repo.path().join("data").join(subdir);
            fs::create_dir_all(&data).unwrap();
            fs::write(data.join("test.jsonl"), "{\"input\":\"q1\",\"target\":42}\n{\"input\":\"q2\",\"target\":42}\n").unwrap();
            super::super::tests::assert_optional_finish_contract(&format!("gsm:{split}:0"), "#### 42", |path| {
                let (rows, _) = parse_and_hash_gsm_rows(Some(repo.path()), path, split)?;
                Ok(rows[0].finish_kind.clone())
            }, |path| {
                let (rows, _) = score_and_hash_gsm_mux_rows(repo.path(), path, split)?;
                assert!(rows[0].passed);
                Ok(rows[0].finish_kind.clone())
            });
        }
    }

    #[test]
    fn gsm_shot_annotation_stripping_comma_normalization_and_malformed_shots_rejection() {
        // A4 witnesses: `keep <<note>>` (no `=`) is preserved, `<<2+3=5>>` is stripped, `"1,000"` -> `"1000"`.
        assert_eq!(strip_gsm_calc_annotations("keep <<note>>"), "keep <<note>>");
        assert_eq!(
            strip_gsm_calc_annotations("keep <<note>> and 2+3=<<2+3=5>>5"),
            "keep <<note>> and 2+3=5"
        );
        assert_eq!(strip_gsm_calc_annotations("<<<2+3=5>>"), "<");

        let tmp = tempfile::TempDir::new().unwrap();
        let repo = tmp.path();
        fs::create_dir_all(repo.join("data/gsm8k")).unwrap();
        fs::write(
            repo.join("data/gsm8k/shots_v1.json"),
            r#"[{"question":"q","solution":"keep <<note>>","answer":"1,000"}]"#,
        )
        .unwrap();
        fs::write(
            repo.join("data/gsm8k/test.jsonl"),
            concat!(
                r#"{"question":"q","answer":"dup shot\n#### 1000"}"#,
                "\n",
                r#"{"question":"q2","answer":"work\n#### 2,500"}"#,
                "\n"
            ),
        )
        .unwrap();

        let loaded = load_wsm_gsm_task_gold_and_inputs(repo, "test").unwrap();
        assert_eq!(
            loaded.shots_prefix,
            "Question: q\nAnswer: keep <<note>>\n#### 1000\n\n"
        );
        assert_eq!(loaded.shot_segments, vec![loaded.shots_prefix.clone()]);
        assert_eq!(loaded.items, vec![("q2".to_string(), "2500".to_string())]);

        // Malformed non-array `shots_v1.json` MUST fail closed.
        fs::write(repo.join("data/gsm8k/shots_v1.json"), r#"{"not":"an_array"}"#).unwrap();
        assert!(load_wsm_gsm_task_gold_and_inputs(repo, "test").is_err());

        // Missing `shots_v1.json` when `micromachines/calcfmt.py` is present MUST fail closed.
        fs::remove_file(repo.join("data/gsm8k/shots_v1.json")).unwrap();
        fs::create_dir_all(repo.join("micromachines")).unwrap();
        fs::write(repo.join("micromachines/calcfmt.py"), "# real wsm marker\n").unwrap();
        assert!(load_wsm_gsm_task_gold_and_inputs(repo, "test").is_err());
    }

    #[test]
    fn gsm_scoring_first_marker_endoftext_exponent_gold_and_unicode_digits() {
        // A5 witnesses:
        // 1. First `####` before `\n\n` wins (`#### 2 then #### 3` fails for gold `3`).
        assert!(!score_gsm_completion("#### 2 then #### 3", "3"));
        assert!(score_gsm_completion("#### 2 then #### 3", "2"));

        // 2. `<|endoftext|>` stripped before parsing (`#### 42<|endoftext|>e3` -> `42`, not `42e3`).
        assert!(score_gsm_completion("Step 1\n#### 42<|endoftext|>", "42"));

        // 3. Exponent rejection: gold `"#### 1e3"` parses as `1000.0` (never prefix-truncated to `1`!),
        //    and prediction `"#### 1e3"` does NOT prefix-parse as `1`!
        assert!(!score_gsm_completion("#### 1", "#### 1e3"));
        assert!(!score_gsm_completion("#### 1e3", "1"));
        assert!(!score_gsm_completion("#### 1e3", "#### 1e3"));
        assert!(score_gsm_completion("#### 1000", "#### 1e3"));

        // 4. Final `####` selector on raw gold `"work #### 2 #### 3"`.
        assert!(score_gsm_completion("#### 3", "work #### 2 #### 3"));
        assert!(!score_gsm_completion("#### 2", "work #### 2 #### 3"));

        // 5. Unicode decimal digits (`#### ٢` for gold `2`) & negative comma decimals.
        assert!(score_gsm_completion("#### ٢", "2"));
        assert!(score_gsm_completion("#### -1,234.5", "-1234.5"));

        // 6. Mid-text `<think>` is NOT stripped; leading `<think>` records `gsm_upstream_raw_no_think_strip`.
        assert!(!score_gsm_completion("Work <think>#### 2</think> #### 3", "3"));
        assert!(!score_gsm_completion_upstream_raw(
            "<think>#### 2</think> #### 3",
            "3"
        ));
    }
}
