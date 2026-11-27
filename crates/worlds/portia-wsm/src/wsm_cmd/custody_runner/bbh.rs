//! `BBH-27` (`12` tool / `15` non-tool) and `BBH-Compose` untouched runner dispatch, task-file gold
//! resolution, and completion scoring (`wsm_cmd::custody_runner::bbh`).

use super::{
    assert_fresh_output_target, load_json_rows_flexible, run_checked_command, sha256_hex_str,
    HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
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

/// Canonical 15 BBH-27 non-tool tasks (`WSM/bbh_generic/integrate/code/report.py:102-122`).
pub(super) const BBH27_NON_TOOL_TASKS: [&str; 15] = [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "movie_recommendation",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "word_sorting",
];

pub(super) fn canonical_bbh27_task_key(task_name: &str) -> Option<&'static str> {
    match task_name {
        "tracking_shuffled_objects_three_objects" => Some("track_shuffled_objects_three_objects"),
        "tracking_shuffled_objects_five_objects" => Some("track_shuffled_objects_five_objects"),
        "tracking_shuffled_objects_seven_objects" => Some("track_shuffled_objects_seven_objects"),
        other => BBH27_TOOL_TASKS
            .iter()
            .chain(BBH27_NON_TOOL_TASKS.iter())
            .copied()
            .find(|&canon| canon == other),
    }
}

pub(super) fn is_canonical_bbh27_tool_task(task_name: &str) -> bool {
    canonical_bbh27_task_key(task_name).is_some_and(|canon| BBH27_TOOL_TASKS.contains(&canon))
}

#[derive(Clone)]
pub(super) struct ComposeTaskItem {
    pub(super) id: String,
    pub(super) family: String,
    pub(super) question: String,
    atype: Option<String>,
    answer: String,
    tools: Vec<String>,
}

pub(super) fn run_bbh_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    validated_mux_path: Option<&Path>,
    is_bbh27: bool,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    if let Some(mux_path) = validated_mux_path {
        score_and_hash_bbh_mux_rows(wsm_repo_dir, mux_path, is_bbh27)
    } else if is_bbh27 {
        let cwd = wsm_repo_dir.join("bbh_generic/integrate/code");
        let out_json = arm_dir.join("arm_bbh27.json");
        assert_fresh_output_target(&out_json)?;
        let mut cmd = Command::new(python_bin);
        cmd.current_dir(&cwd)
            .env("WSM_REPO", wsm_repo_dir)
            .env_remove("BBH_DIR")
            .env_remove("BBH_COT")
            .env_remove("VETO")
            .args([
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
        cmd.current_dir(&cwd)
            .env("WSM_REPO", wsm_repo_dir)
            .env_remove("BBH_DIR")
            .env_remove("BBH_COT")
            .env_remove("VETO")
            .args([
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

fn find_next_answer_marker(s: &str) -> Option<usize> {
    match (s.find("The answer is"), s.find("the answer is")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Match `run27_integ.py:49-50` & `eval_integ.py:40-41`:
/// `m = re.findall(r'[Tt]he answer is\s*(.*?)(?:\.\s*$|\.\n|\n|$)', text.split('\n\nQ:')[0]); return m[-1].strip() if m else ''`
fn extract_bbh_answer_before_next_q(before_next_q: &str) -> String {
    const MARKER_LEN: usize = "the answer is".len();
    let mut cursor = 0usize;
    let mut last_match: Option<&str> = None;

    while cursor <= before_next_q.len() {
        let Some(rel_pos) = find_next_answer_marker(&before_next_q[cursor..]) else {
            break;
        };
        let after_marker_idx = cursor + rel_pos + MARKER_LEN;
        let after_marker = &before_next_q[after_marker_idx..];
        let trimmed_ws = after_marker.trim_start();
        let ws_len = after_marker.len() - trimmed_ws.len();
        let rest_start = after_marker_idx + ws_len;
        let rest = &before_next_q[rest_start..];

        let mut matched_end_in_rest = rest.len();
        let mut next_cursor = before_next_q.len() + 1;
        let mut k = 0usize;
        while k < rest.len() {
            let tail = &rest[k..];
            if let Some(after_dot) = tail.strip_prefix('.') {
                if after_dot.chars().all(char::is_whitespace) {
                    matched_end_in_rest = k;
                    next_cursor = before_next_q.len() + 1;
                    break;
                }
                if after_dot.starts_with('\n') {
                    matched_end_in_rest = k;
                    next_cursor = rest_start + k + 2;
                    break;
                }
            }
            if tail.starts_with('\n') {
                matched_end_in_rest = k;
                next_cursor = rest_start + k + 1;
                break;
            }
            let ch = tail.chars().next().expect("non-empty rest tail");
            k += ch.len_utf8();
        }
        last_match = Some(rest[..matched_end_in_rest].trim());
        cursor = next_cursor;
    }

    last_match.unwrap_or("").to_string()
}

fn match_mc_option_letter_a_to_r(s: &str) -> Option<char> {
    let after_open = s.strip_prefix('(').unwrap_or(s);
    let mut chars = after_open.chars();
    let ch = chars.next()?;
    if !ch.is_ascii_uppercase() || ch > 'R' {
        return None;
    }
    let after_letter = &after_open[ch.len_utf8()..];
    let after_close = after_letter.strip_prefix(')').unwrap_or(after_letter);
    if after_close.is_empty() {
        return Some(ch);
    }
    let first_rem = after_close.chars().next()?;
    if first_rem.is_whitespace() && !after_close.contains('\n') {
        Some(ch)
    } else {
        None
    }
}

/// Verbatim port of `run27_integ.py:77-81` `norm(x, task)`:
/// 1. `x = x.strip().strip('.').strip()`
/// 2. `if re.fullmatch(r'\(?[A-R]\)?(\s.*)?', x) and task not in ('word_sorting', 'dyck_languages'): return '(' + letter + ')'`
/// 3. `if task in ('multistep_arithmetic_two', 'object_counting'): m = re.search(r'-?\d+', x); return m.group() if m else x`
/// 4. `return x.lower()`
fn norm_bbh27(raw: &str, task: &str) -> String {
    let x = raw.trim().trim_matches('.').trim();
    if !matches!(task, "word_sorting" | "dyck_languages") {
        if let Some(letter) = match_mc_option_letter_a_to_r(x) {
            return format!("({letter})");
        }
    }
    if matches!(task, "multistep_arithmetic_two" | "object_counting") {
        if let Some(num) = extract_first_integer_substr(x) {
            return num.to_string();
        }
        return x.to_string();
    }
    x.to_lowercase()
}

fn score_bbh27_completion(out_txt: &str, gold_raw: &str, task: &str) -> bool {
    if gold_raw.trim().is_empty() {
        return false;
    }
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let before_next_q = no_eos.split("\n\nQ:").next().unwrap_or("");
    let pred = extract_bbh_answer_before_next_q(before_next_q);
    if pred.is_empty() {
        return false;
    }
    norm_bbh27(&pred, task) == norm_bbh27(gold_raw, task)
}

pub(super) fn load_bbh_cot_prefix(wsm_repo_dir: &Path, task_name: &str) -> Result<String> {
    let cot_dirs = [
        wsm_repo_dir.join("data/bbh/cot"),
        wsm_repo_dir.join("bbh_generic/data/cot"),
    ];
    let require_cot = cot_dirs.iter().any(|d| d.is_dir())
        || wsm_repo_dir
            .join("bbh_generic/integrate/code/_paths.py")
            .is_file();

    for dir in &cot_dirs {
        let p = dir.join(format!("{task_name}.txt"));
        if p.symlink_metadata().is_ok() {
            let raw = fs::read_to_string(&p)
                .with_context(|| format!("failed reading BBH CoT file {}", p.display()))?;
            let (_, body) = raw.split_once("-----").ok_or_else(|| {
                anyhow::anyhow!(
                    "malformed BBH CoT file {} missing required `-----` delimiter",
                    p.display()
                )
            })?;
            let trimmed = body.trim();
            ensure!(
                !trimmed.is_empty(),
                "empty BBH CoT body after `-----` in {}",
                p.display()
            );
            return Ok(format!("{trimmed}\n\n"));
        }
    }

    if require_cot {
        bail!(
            "missing required BBH CoT file `data/bbh/cot/{task_name}.txt` inside {}",
            wsm_repo_dir.display()
        );
    }
    Ok(String::new())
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
    let mut seen_ids = BTreeSet::new();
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
        ensure!(
            seen_ids.insert(id.clone()),
            "duplicate compose `id` {id:?} in {}",
            path.display()
        );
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
        let atype = match val.get("atype").and_then(serde_json::Value::as_str) {
            Some(at) => {
                ensure!(
                    matches!(at, "num" | "bool"),
                    "unsupported BBH-Compose `atype` {at:?} at {}:{} (expected \"num\" or \"bool\")",
                    path.display(),
                    idx + 1
                );
                Some(at.to_owned())
            }
            None => None,
        };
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
        let tools = val
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        out.push(ComposeTaskItem {
            id,
            family,
            question,
            atype,
            answer,
            tools,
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

fn extract_all_compose_numbers_f64(s: &str) -> Vec<f64> {
    let cleaned = s.replace([',', '$'], "");
    let bytes = cleaned.as_bytes();
    let mut out = Vec::new();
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
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if let Ok(v) = cleaned[start..i].parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn first_compose_bool_substring_mapped(lower_p: &str) -> Option<&'static str> {
    let bytes = lower_p.as_bytes();
    for i in 0..bytes.len() {
        let tail = &lower_p[i..];
        if tail.starts_with("true") || tail.starts_with("yes") {
            return Some("True");
        }
        if tail.starts_with("false") || tail.starts_with("no") {
            return Some("False");
        }
    }
    None
}

fn last_compose_bool_word_mapped(t: &str) -> Option<&'static str> {
    let is_word = |ch: char| ch.is_alphanumeric() || ch == '_';
    let mut last: Option<&'static str> = None;
    for (byte_idx, _) in t.char_indices() {
        let left_word = t[..byte_idx]
            .chars()
            .next_back()
            .is_some_and(is_word);
        if left_word {
            continue;
        }
        let tail = &t[byte_idx..];
        for (kw, mapped) in [
            ("True", "True"),
            ("False", "False"),
            ("Yes", "True"),
            ("No", "False"),
        ] {
            if let Some(after) = tail.strip_prefix(kw) {
                let right_word = after.chars().next().is_some_and(is_word);
                if !right_word {
                    last = Some(mapped);
                    break;
                }
            }
        }
    }
    last
}

/// Match `eval_integ.py:74-90` `compose_ok(out, item, lenient)` (strict `< 1e-6` on `num`,
/// substring `re.findall(r'true|false|yes|no', p.lower())` on strict `bool`, and `\b(True|False|Yes|No)\b` on lenient `bool`).
fn score_compose_completion(
    out_txt: &str,
    gold_raw: &str,
    atype: Option<&str>,
    lenient: bool,
) -> bool {
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let t = no_eos.split("\n\nQ:").next().unwrap_or("");
    let p = extract_bbh_answer_before_next_q(t);
    let gold_trim = gold_raw.trim();

    if atype == Some("num") {
        let Some(&gn) = extract_all_compose_numbers_f64(gold_trim).first() else {
            return false;
        };
        if !p.is_empty() {
            return extract_all_compose_numbers_f64(&p)
                .first()
                .is_some_and(|&pn| (pn - gn).abs() < 1e-6);
        }
        if !lenient {
            return false;
        }
        return extract_all_compose_numbers_f64(t)
            .last()
            .is_some_and(|&pn| (pn - gn).abs() < 1e-6);
    }

    if atype == Some("bool") || (atype.is_none() && matches!(gold_trim, "True" | "False")) {
        if !p.is_empty() {
            let p_lower = p.to_ascii_lowercase();
            return first_compose_bool_substring_mapped(&p_lower) == Some(gold_trim);
        }
        if !lenient {
            return false;
        }
        return last_compose_bool_word_mapped(t) == Some(gold_trim);
    }

    // Legacy synthetic fallback when `atype` is omitted and answer is multiple-choice (`"(B)"`).
    score_bbh27_completion(out_txt, gold_trim, "compose")
}

fn extract_called_tool_names_before_next_q(out_txt: &str) -> BTreeSet<String> {
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let t = no_eos.split("\n\nQ:").next().unwrap_or("");
    let mut names = BTreeSet::new();
    let mut rest = t;
    while let Some(pos) = rest.find("<tool_call>") {
        let after = &rest[pos + "<tool_call>".len()..];
        let Some(end_pos) = after.find("</tool_call>") else {
            break;
        };
        let inner = &after[..end_pos];
        let name: String = inner
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            names.insert(name);
        }
        rest = &after[end_pos + "</tool_call>".len()..];
    }
    names
}

fn parse_and_hash_bbh_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    is_bbh27: bool,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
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
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_bbh_verdicts_from_rows(Some(wsm_repo_dir), &rows, is_bbh27, true, mux_path)
}

fn build_bbh_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    is_bbh27: bool,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let bbh27_gold = match (is_bbh27, wsm_repo_dir) {
        (true, Some(repo))
            if require_wsm_task_file_gold || resolve_bbh27_data_dir(repo).is_some() =>
        {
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
    let mut compose_lenient_passed = 0usize;
    let mut compose_any_call_count = 0usize;
    let mut compose_every_tool_count = 0usize;
    let mut compose_has_needed_tools = false;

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

        // A7: On BBH-Compose, canonical `comp_item.family` ALWAYS wins over any supplied `row["task"]`!
        let canonical_task: &str = if let Some(comp_item) = compose_ref {
            comp_item.family.as_str()
        } else {
            match raw_task {
                Some(t) => t,
                None if !is_bbh27 => "compose",
                None => bail!(
                    "missing non-empty `task` in BBH-27 row {row_pos} of {}",
                    src_path.display()
                ),
            }
        };

        let next_task_idx = per_task_counts
            .entry(canonical_task.to_string())
            .or_insert(0);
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
            // `Row A2` / `Row B`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            if is_bbh27 {
                let task_map = bbh27_gold.as_ref().expect("bbh27_gold loaded");
                let task_items = task_map.get(canonical_task).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 candidate task {canonical_task:?} at row {row_pos} not found in WSM task files"
                    )
                })?;
                let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 item index {item_idx} out of bounds for task {canonical_task:?} (len={})",
                        task_items.len()
                    )
                })?;
                score_bbh27_completion(out_txt, gold_str, canonical_task)
            } else {
                let comp_item = compose_ref.ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-Compose RowA2 candidate row {row_pos} in {} did not match any item in WSM compose.jsonl",
                        src_path.display()
                    )
                })?;
                score_compose_completion(
                    out_txt,
                    &comp_item.answer,
                    comp_item.atype.as_deref(),
                    false,
                )
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_map) = bbh27_gold {
            let task_items = task_map.get(canonical_task).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 task {canonical_task:?} not found in WSM task files")
            })?;
            let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 index {item_idx} out of bounds for task {canonical_task:?}")
            })?;
            score_bbh27_completion(out_txt, gold_str, canonical_task)
        } else if let Some(comp_item) = compose_ref {
            score_compose_completion(
                out_txt,
                &comp_item.answer,
                comp_item.atype.as_deref(),
                false,
            )
        } else if let Some(gold) = row
            .get("target")
            .or_else(|| row.get("gold"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            if is_bbh27 {
                score_bbh27_completion(out_txt, gold, canonical_task)
            } else {
                score_compose_completion(out_txt, gold, None, false)
            }
        } else {
            bail!(
                "BBH row {row_pos} in {} missing boolean `ok` and `target`/`gold`",
                src_path.display()
            );
        };

        if let Some(comp_item) = compose_ref {
            let lenient_ok = if !require_wsm_task_file_gold {
                row.get("ok_lenient")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or_else(|| {
                        score_compose_completion(
                            out_txt,
                            &comp_item.answer,
                            comp_item.atype.as_deref(),
                            true,
                        )
                    })
            } else {
                score_compose_completion(
                    out_txt,
                    &comp_item.answer,
                    comp_item.atype.as_deref(),
                    true,
                )
            };
            compose_lenient_passed += usize::from(lenient_ok);
            let called_names = extract_called_tool_names_before_next_q(out_txt);
            compose_any_call_count += usize::from(!called_names.is_empty());
            if !comp_item.tools.is_empty() {
                compose_has_needed_tools = true;
                let every_needed = comp_item.tools.iter().all(|t| called_names.contains(t));
                compose_every_tool_count += usize::from(every_needed);
            }
        }

        let stratum = if is_bbh27 {
            format!("task:{canonical_task}")
        } else {
            canonical_task.to_string()
        };
        let item_id_sha256 = if let Some(c) = compose_ref {
            sha256_hex_str(&format!("compose:{}", c.id))
        } else {
            sha256_hex_str(&format!("{canonical_task}:{item_idx}"))
        };
        let emitted_tokens = row
            .get("n_tok")
            .or_else(|| row.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| out_txt.split_whitespace().count(), |n| n as usize);
        let finish_kind = row
            .get("finish")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| "stop".to_string(), str::to_owned);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256,
            stratum,
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind,
            emitted_tokens,
        });
    }

    let mut extra_strata = BTreeMap::new();
    if !is_bbh27 && compose_gold.is_some() && !verdicts.is_empty() {
        let denom = verdicts.len() as f64;
        let strict_passed = verdicts.iter().filter(|v| v.passed).count() as f64;
        extra_strata.insert("compose_strict_pct".to_string(), 100.0 * strict_passed / denom);
        extra_strata.insert(
            "compose_lenient_pct".to_string(),
            100.0 * (compose_lenient_passed as f64) / denom,
        );
        extra_strata.insert(
            "compose_any_tool_call_pct".to_string(),
            100.0 * (compose_any_call_count as f64) / denom,
        );
        if compose_has_needed_tools {
            extra_strata.insert(
                "compose_every_needed_tool_pct".to_string(),
                100.0 * (compose_every_tool_count as f64) / denom,
            );
        }
    }

    Ok((verdicts, extra_strata))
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

        let (v_fwd, _) = parse_and_hash_bbh_rows(None, &fwd_json, false).unwrap();
        let (v_rev, _) = parse_and_hash_bbh_rows(None, &rev_json, false).unwrap();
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

    #[test]
    fn bbh27_case_sensitive_marker_newline_symmetric_mc_and_cot_validation() {
        // A6 exact witnesses:
        // 1. Gold `(A)`, output `THE ANSWER IS A.` -> FAIL (`[Tt]he answer is` is case-sensitive).
        assert!(!score_bbh27_completion("THE ANSWER IS A.", "(A)", "navigate"));
        // 2. Gold `(A)`, output `The answer is\n(A).` -> PASS (`\s*` crosses newline).
        assert!(score_bbh27_completion("The answer is\n(A).", "(A)", "navigate"));
        // 3. Gold `A`, output `The answer is (A).` -> PASS (symmetric `(A)` <-> `A` normalization).
        assert!(score_bbh27_completion("The answer is (A).", "A", "navigate"));
        // 4. `word_sorting` and `dyck_languages` do NOT wrap single letters into `(A)`.
        assert!(!score_bbh27_completion("The answer is (A).", "a", "word_sorting"));
        assert!(score_bbh27_completion(
            "The answer is alpha beta.",
            "alpha beta",
            "word_sorting"
        ));

        // CoT file validation: missing file or missing `-----` delimiter fails closed when `data/bbh/cot` exists.
        let tmp = tempfile::TempDir::new().unwrap();
        let cot_dir = tmp.path().join("data/bbh/cot");
        fs::create_dir_all(&cot_dir).unwrap();
        assert!(load_bbh_cot_prefix(tmp.path(), "navigate").is_err());
        fs::write(cot_dir.join("navigate.txt"), "Header without delimiter\n").unwrap();
        assert!(load_bbh_cot_prefix(tmp.path(), "navigate").is_err());
        fs::write(
            cot_dir.join("navigate.txt"),
            "Header\n-----\nQ: ex\nA: step\n",
        )
        .unwrap();
        assert_eq!(
            load_bbh_cot_prefix(tmp.path(), "navigate").unwrap(),
            "Q: ex\nA: step\n\n"
        );
    }

    #[test]
    fn bbh_compose_strict_tolerance_boolean_substring_and_family_spoof_rejection() {
        // A7 exact witnesses:
        // 1. Strict `< 1e-6` tolerance: gold `0`, `0.000001` (`== 1e-6`) MUST fail!
        assert!(!score_compose_completion(
            "The answer is 0.000001.",
            "0",
            Some("num"),
            false
        ));
        assert!(score_compose_completion(
            "The answer is 0.0000009.",
            "0",
            Some("num"),
            false
        ));

        // 2. Boolean `nobody` contains `"no"` -> `"False"` on strict `eval_integ.py:87`.
        assert!(score_compose_completion(
            "The answer is nobody.",
            "False",
            Some("bool"),
            false
        ));

        // 3. Unmarked `"Seven pencils, tally 7"` fails strict and passes lenient.
        assert!(!score_compose_completion(
            "Seven pencils, tally 7",
            "7",
            Some("num"),
            false
        ));
        assert!(score_compose_completion(
            "Seven pencils, tally 7",
            "7",
            Some("num"),
            true
        ));

        // 4. Candidate `row["task"]` spoofing MUST NOT override canonical `comp_item.family`!
        let tmp = tempfile::TempDir::new().unwrap();
        let compose_dir = tmp.path().join("bbh_generic/integrate/data");
        fs::create_dir_all(&compose_dir).unwrap();
        fs::write(
            compose_dir.join("compose.jsonl"),
            r#"{"id":"c0","family":"canonical_family","question":"q","atype":"num","answer":"7","tools":["calc"]}"#,
        )
        .unwrap();
        let mux_json = tmp.path().join("spoofed_mux.json");
        fs::write(
            &mux_json,
            r#"{"rows":[{"id":"c0","task":"spoofed_family","out":"<tool_call>calc 3+4</tool_call> The answer is 7."}]}"#,
        )
        .unwrap();
        let (verdicts, extra) = score_and_hash_bbh_mux_rows(tmp.path(), &mux_json, false).unwrap();
        assert_eq!(verdicts.len(), 1);
        assert_eq!(verdicts[0].stratum, "canonical_family");
        assert!(verdicts[0].passed);
        assert!((extra["compose_every_needed_tool_pct"] - 100.0).abs() < 1e-9);
    }
}
