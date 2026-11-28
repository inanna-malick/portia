//! `BBH-27` (`12` tool / `15` non-tool) and `BBH-Compose` untouched runner dispatch, task-file gold
//! resolution, and completion scoring (`wsm_cmd::custody_runner::bbh`).

mod completion;
use completion::{
    extract_called_tool_names_before_next_q, score_bbh27_completion, score_compose_completion,
};
mod verdicts;
use verdicts::{parse_and_hash_bbh_rows, score_and_hash_bbh_mux_rows};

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

pub(super) fn resolve_bbh27_data_dir(wsm_repo_dir: &Path) -> Option<PathBuf> {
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
    for entry in
        fs::read_dir(&data_dir).with_context(|| format!("failed reading {}", data_dir.display()))?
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

pub(super) fn resolve_wsm_compose_jsonl(wsm_repo_dir: &Path) -> Option<PathBuf> {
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
            .ok_or_else(|| anyhow::anyhow!("missing `answer` at {}:{}", path.display(), idx + 1))?;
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

#[cfg(test)]
mod tests;
