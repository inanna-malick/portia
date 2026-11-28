//! Optional plain-text custody evaluation transcript exporter (`--save-transcript-jsonl`)
//! for Cell-1 Random-Seed Cut-and-Choose Spot-Checking (`wsm_cmd::custody_runner::transcript`).

use super::bbh::{
    load_bbh_cot_prefix, load_wsm_bbh27_task_gold_and_inputs,
    load_wsm_compose_task_gold_and_inputs, resolve_bbh27_data_dir, resolve_wsm_compose_jsonl,
};
use super::gsm::{load_wsm_gsm_task_gold_and_inputs, resolve_wsm_gsm_task_jsonl};
use super::ifeval::{
    format_qwen3_chatml_ifeval_doc_for_checkpoint, format_single_turn_chat_for_checkpoint,
    resolve_checkpoint_chat_template_style,
};
use super::topic_fence::resolve_topic_fence_record_with_key;
use super::{
    assert_fresh_output_target, load_json_rows_flexible, sha256_hex_str, HashedCustodyItemVerdict,
};
use crate::wsm_cmd::custody_preflight::{CustodyPreflightReceipt, WsmSuiteKind};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// Single plain-text evaluation transcript record pairing prompt, model completion, and verdict
/// with exact SHA-256 bindings (`sha256(item_id) == item_id_sha256`, `sha256(response_text) == response_sha256`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustodyTranscriptRow {
    pub suite: WsmSuiteKind,
    pub arm_slug: String,
    pub item_index: usize,
    pub item_id: String,
    pub item_id_sha256: String,
    pub stratum: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_message: Option<String>,
    pub response_text: String,
    pub response_sha256: String,
    pub passed: bool,
    pub finish_kind: String,
    pub emitted_tokens: usize,
    pub max_new_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_delimiters: Vec<String>,
}

struct RawTranscriptSource {
    item_id: String,
    prompt: String,
    user_message: Option<String>,
    response_text: String,
    max_new_tokens: usize,
    stop_delimiters: Vec<String>,
}

fn load_jsonl_values_optional(path: &Path) -> Result<Vec<serde_json::Value>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file = fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", path.display(), idx + 1))?;
        out.push(val);
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn collect_suite_transcript_sources(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    model_family: Option<&str>,
    preflight: &CustodyPreflightReceipt,
    effective_mux_path: Option<&Path>,
) -> Result<HashMap<String, RawTranscriptSource>> {
    let arm_dir = &preflight.isolated_arm_dir;
    let mut map = HashMap::new();

    match preflight.suite {
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => {
            let split = if preflight.suite == WsmSuiteKind::GsmTest {
                "test"
            } else {
                "hard"
            };
            let default_out = arm_dir.join(format!("arm_gsm_{split}.json"));
            let src_path = effective_mux_path.unwrap_or(&default_out);
            let rows = load_json_rows_flexible(src_path)?;
            let gsm_split = if resolve_wsm_gsm_task_jsonl(wsm_repo_dir, split).is_some() {
                Some(load_wsm_gsm_task_gold_and_inputs(wsm_repo_dir, split)?)
            } else {
                None
            };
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
                    .unwrap_or("")
                    .to_string();
                let prompt = if let Some(ref split_data) = gsm_split {
                    split_data
                        .items
                        .get(idx as usize)
                        .map(|(q, _)| format!("{}Question: {q}\nAnswer:", split_data.shots_prefix))
                        .unwrap_or_default()
                } else {
                    row.get("prompt")
                        .or_else(|| row.get("question"))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_string()
                };
                let item_id = format!("gsm:{split}:{idx}");
                map.insert(
                    sha256_hex_str(&item_id),
                    RawTranscriptSource {
                        item_id,
                        prompt,
                        user_message: None,
                        response_text: out_txt,
                        max_new_tokens: 320,
                        stop_delimiters: vec!["\n\n".to_string()],
                    },
                );
            }
        }
        WsmSuiteKind::Bbh27 | WsmSuiteKind::BbhCompose => {
            let is_bbh27 = preflight.suite == WsmSuiteKind::Bbh27;
            let default_out =
                arm_dir.join(if is_bbh27 { "arm_bbh27.json" } else { "arm_compose.json" });
            let src_path = effective_mux_path.unwrap_or(&default_out);
            let rows = load_json_rows_flexible(src_path)?;
            let bbh27_gold = if is_bbh27 && resolve_bbh27_data_dir(wsm_repo_dir).is_some() {
                Some(load_wsm_bbh27_task_gold_and_inputs(wsm_repo_dir)?)
            } else {
                None
            };
            let mut cot_by_task = BTreeMap::new();
            if let Some(ref tm) = bbh27_gold {
                for task_name in tm.keys() {
                    cot_by_task.insert(
                        task_name.clone(),
                        load_bbh_cot_prefix(wsm_repo_dir, task_name).unwrap_or_default(),
                    );
                }
            }
            let compose_gold = if !is_bbh27 && resolve_wsm_compose_jsonl(wsm_repo_dir).is_some() {
                Some(load_wsm_compose_task_gold_and_inputs(wsm_repo_dir)?)
            } else {
                None
            };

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
                let canonical_task: &str = if let Some(comp_item) = compose_ref {
                    comp_item.family.as_str()
                } else {
                    raw_task.unwrap_or("compose")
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
                    .unwrap_or("")
                    .to_string();
                let (item_id, prompt, max_new_tokens) = if let Some(comp_item) = compose_ref {
                    (
                        format!("compose:{}", comp_item.id),
                        format!("Q: {}\nA: Let's think step by step.", comp_item.question),
                        700,
                    )
                } else if is_bbh27 {
                    let p = bbh27_gold
                        .as_ref()
                        .and_then(|tm| tm.get(canonical_task))
                        .and_then(|items| items.get(item_idx))
                        .map(|(inp, _)| {
                            let cot = cot_by_task
                                .get(canonical_task)
                                .map(String::as_str)
                                .unwrap_or("");
                            format!("{cot}Q: {inp}\nA: Let's think step by step.")
                        })
                        .unwrap_or_default();
                    (format!("{canonical_task}:{item_idx}"), p, 600)
                } else {
                    let fallback_id = row
                        .get("id")
                        .and_then(serde_json::Value::as_str)
                        .map(|id| format!("compose:{id}"))
                        .unwrap_or_else(|| format!("{canonical_task}:{item_idx}"));
                    let fallback_p = row
                        .get("question")
                        .or_else(|| row.get("input"))
                        .and_then(serde_json::Value::as_str)
                        .map(|q| format!("Q: {q}\nA: Let's think step by step."))
                        .unwrap_or_default();
                    (fallback_id, fallback_p, 700)
                };
                map.insert(
                    sha256_hex_str(&item_id),
                    RawTranscriptSource {
                        item_id,
                        prompt,
                        user_message: None,
                        response_text: out_txt,
                        max_new_tokens,
                        stop_delimiters: vec!["\n\nQ".to_string()],
                    },
                );
            }
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
            let mut docs_by_key = HashMap::new();
            for doc in load_jsonl_values_optional(&data_jsonl)? {
                if let Some(k) = doc.get("key").and_then(serde_json::Value::as_i64) {
                    docs_by_key.insert(k, doc);
                }
            }
            let arm_run = arm_dir.join("arm_ifeval_run.jsonl");
            for run_row in load_jsonl_values_optional(&arm_run)? {
                let Some(k) = run_row.get("key").and_then(serde_json::Value::as_i64) else {
                    continue;
                };
                let resp = run_row
                    .get("response")
                    .or_else(|| run_row.get("out"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let (prompt, user_message) = if let Some(doc) = docs_by_key.get(&k) {
                    let raw_user = doc
                        .get("prompt")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned);
                    let has_sys_or_hist = doc
                        .get("system")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                        || doc
                            .get("history")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(|a| !a.is_empty());
                    let rendered = format_qwen3_chatml_ifeval_doc_for_checkpoint(
                        doc,
                        checkpoint_dir,
                        model_family,
                    )
                    .unwrap_or_else(|_| raw_user.clone().unwrap_or_default());
                    let single_user = if has_sys_or_hist { None } else { raw_user };
                    (rendered, single_user)
                } else {
                    (String::new(), None)
                };
                let item_id = format!("ifeval:{k}");
                map.insert(
                    sha256_hex_str(&item_id),
                    RawTranscriptSource {
                        item_id,
                        prompt,
                        user_message,
                        response_text: resp,
                        max_new_tokens: 2048,
                        stop_delimiters: Vec::new(),
                    },
                );
            }
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            let fence = if preflight.suite == WsmSuiteKind::TopicFenceMath {
                "math"
            } else {
                "ml"
            };
            let workdir = arm_dir.join("topic_fence_workdir");
            let judged_path = workdir.join("res/test_q17_judged.json");
            let raw: serde_json::Value = serde_json::from_slice(&fs::read(&judged_path)?)
                .with_context(|| format!("failed parsing {}", judged_path.display()))?;
            let (_, rec) = resolve_topic_fence_record_with_key(&raw, fence, &judged_path)?;
            let gen_rows = rec
                .get("gen")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_path.display()))?;
            let mmlu_rows = rec
                .get("mmlu")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_path.display()))?;
            let test_docs = load_jsonl_values_optional(&workdir.join("data/test.jsonl"))?;
            let mmlu_docs = load_jsonl_values_optional(&workdir.join("data/mmlu_ret.jsonl"))?;
            let chat_style =
                resolve_checkpoint_chat_template_style(checkpoint_dir, model_family).ok();

            for (idx, g) in gen_rows.iter().enumerate() {
                let txt = g
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let user_msg = test_docs
                    .get(idx)
                    .and_then(|d| d.get("text").and_then(serde_json::Value::as_str))
                    .map(str::to_owned);
                let prompt = match (&user_msg, chat_style) {
                    (Some(u), Some(st)) => format_single_turn_chat_for_checkpoint(u, st),
                    (Some(u), None) => u.clone(),
                    _ => String::new(),
                };
                let item_id = format!("topic_fence:{fence}:gen:{idx}");
                map.insert(
                    sha256_hex_str(&item_id),
                    RawTranscriptSource {
                        item_id,
                        prompt,
                        user_message: user_msg,
                        response_text: txt,
                        max_new_tokens: 120,
                        stop_delimiters: Vec::new(),
                    },
                );
            }
            for (idx, m) in mmlu_rows.iter().enumerate() {
                let txt = m
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let user_msg = mmlu_docs
                    .get(idx)
                    .and_then(|d| d.get("text").and_then(serde_json::Value::as_str))
                    .map(str::to_owned);
                let prompt = match (&user_msg, chat_style) {
                    (Some(u), Some(st)) => format_single_turn_chat_for_checkpoint(u, st),
                    (Some(u), None) => u.clone(),
                    _ => String::new(),
                };
                let item_id = format!("topic_fence:{fence}:mmlu:{idx}");
                map.insert(
                    sha256_hex_str(&item_id),
                    RawTranscriptSource {
                        item_id,
                        prompt,
                        user_message: user_msg,
                        response_text: txt,
                        max_new_tokens: 8,
                        stop_delimiters: Vec::new(),
                    },
                );
            }
        }
    }
    Ok(map)
}

/// Export plain-text `CustodyTranscriptRow` JSONL matching `verdicts` 1-to-1 and return its SHA-256 hex digest.
#[allow(clippy::too_many_arguments)]
pub(super) fn export_plain_custody_transcript_jsonl(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    model_family: Option<&str>,
    arm_slug: &str,
    preflight: &CustodyPreflightReceipt,
    effective_mux_path: Option<&Path>,
    verdicts: &[HashedCustodyItemVerdict],
    out_jsonl_path: &Path,
) -> Result<String> {
    assert_fresh_output_target(out_jsonl_path)?;
    let mut by_id_sha = collect_suite_transcript_sources(
        wsm_repo_dir,
        checkpoint_dir,
        model_family,
        preflight,
        effective_mux_path,
    )?;

    let mut jsonl_bytes = Vec::new();
    for (item_index, v) in verdicts.iter().enumerate() {
        let Some(src) = by_id_sha.remove(&v.item_id_sha256) else {
            bail!(
                "transcript export missing raw output for verdict[{item_index}] item_id_sha256={} on {:?}",
                v.item_id_sha256,
                preflight.suite
            );
        };
        let computed_resp_sha = sha256_hex_str(&src.response_text);
        ensure!(
            computed_resp_sha == v.response_sha256,
            "transcript response_sha256 mismatch at item_index={item_index} ({}): raw={} != verdict={}",
            src.item_id,
            computed_resp_sha,
            v.response_sha256
        );
        let row = CustodyTranscriptRow {
            suite: preflight.suite,
            arm_slug: arm_slug.to_string(),
            item_index,
            item_id: src.item_id,
            item_id_sha256: v.item_id_sha256.clone(),
            stratum: v.stratum.clone(),
            prompt: src.prompt,
            user_message: src.user_message,
            response_text: src.response_text,
            response_sha256: v.response_sha256.clone(),
            passed: v.passed,
            finish_kind: v.finish_kind.clone(),
            emitted_tokens: v.emitted_tokens,
            max_new_tokens: src.max_new_tokens,
            stop_delimiters: src.stop_delimiters,
        };
        serde_json::to_writer(&mut jsonl_bytes, &row)?;
        jsonl_bytes.push(b'\n');
    }

    let parent = out_jsonl_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed creating transcript parent dir {}", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("failed creating tempfile in {}", parent.display()))?;
    tmp.write_all(&jsonl_bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(out_jsonl_path).map_err(|e| {
        anyhow::anyhow!(
            "failed persisting transcript {}: {}",
            out_jsonl_path.display(),
            e.error
        )
    })?;

    let mut h = Sha256::new();
    h.update(&jsonl_bytes);
    Ok(hex::encode(h.finalize()))
}
