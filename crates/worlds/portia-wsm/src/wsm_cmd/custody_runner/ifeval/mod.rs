//! `IFEval` (`odd_299` & `all_541`) untouched runner dispatch, odd-key extraction, ChatML
//! formatting, and `reduce_seeded.py` verdict parsing (`wsm_cmd::custody_runner::ifeval`).

use super::{
    assert_fresh_output_target, run_checked_command, sha256_hex_str, HashedCustodyItemVerdict,
};
use crate::wsm_cli::is_qwen3_base_model;
use crate::wsm_cmd::custody_preflight::{expected_suite_item_count, WsmSuiteKind};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::Command;

pub(super) fn run_ifeval_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    suite: WsmSuiteKind,
    validated_mux_path: Option<&Path>,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let cwd = wsm_repo_dir.join("ifeval/transfer");
    let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
    ensure!(
        data_jsonl.is_file(),
        "missing WSM prepared IFEval file at {}",
        data_jsonl.display()
    );

    let odd_only = suite == WsmSuiteKind::IfEvalOdd299;
    let instruction_counts = visit_ifeval_dataset(&data_jsonl, odd_only, |_, _| Ok(()))?;
    let odd_selection = if odd_only {
        let csv_keys = instruction_counts
            .keys()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let keys_file = arm_dir.join("ifeval_odd_299_keys.txt");
        assert_fresh_output_target(&keys_file)?;
        fs::write(&keys_file, format!("{csv_keys}\n")).with_context(|| {
            format!("failed writing deterministic key file {}", keys_file.display())
        })?;
        Some(csv_keys)
    } else {
        None
    };

    let arm_run = arm_dir.join("arm_ifeval_run.jsonl");
    let arm_score = arm_dir.join("arm_ifeval_score.json");
    assert_fresh_output_target(&arm_run)?;
    assert_fresh_output_target(&arm_score)?;

    if let Some(mux_path) = validated_mux_path {
        stage_ifeval_mux_generations(
            mux_path,
            &arm_run,
            odd_only.then_some(&instruction_counts),
            expected_suite_item_count(suite),
        )?;
    } else {
        let mut gen_cmd = Command::new(python_bin);
        gen_cmd
            .current_dir(&cwd)
            .env("WSM_MODEL", checkpoint_dir)
            .args([
                "run_t.py",
                &data_jsonl.to_string_lossy(),
                &arm_run.to_string_lossy(),
                "--mode",
                "plain",
                "--bs",
                "24",
                "--max_new",
                "2048",
            ]);
        if let Some(csv_keys) = &odd_selection {
            gen_cmd.args(["--keys", csv_keys]);
        }
        run_checked_command(&mut gen_cmd, "ifeval/run_t.py")?;
    }
    let expected = audit_ifeval_generations(&arm_run, instruction_counts)?;

    let mut red_cmd = Command::new(python_bin);
    red_cmd.current_dir(&cwd).args([
        "reduce_seeded.py",
        &data_jsonl.to_string_lossy(),
        &arm_run.to_string_lossy(),
        &arm_score.to_string_lossy(),
    ]);
    run_checked_command(&mut red_cmd, "ifeval/reduce_seeded.py")?;
    parse_and_hash_ifeval_reduced(&arm_score, expected)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CheckpointChatTemplateStyle {
    ChatMl { assistant_suffix: &'static str },
    AngleRoleEnd,
    HeaderIdEot,
}

pub(super) fn resolve_checkpoint_chat_template_style(
    checkpoint_dir: &Path,
    model_family: Option<&str>,
) -> Result<CheckpointChatTemplateStyle> {
    let model_str = checkpoint_dir.to_string_lossy();
    ensure!(
        !is_qwen3_base_model(&model_str, model_family),
        "Chat generation template requires a Chat checkpoint with `chat_template`; refusing `-Base` / template-less checkpoint {}",
        checkpoint_dir.display()
    );
    let tok_cfg_path = checkpoint_dir.join("tokenizer_config.json");
    if tok_cfg_path.is_file() {
        let raw = fs::read(&tok_cfg_path)
            .with_context(|| format!("failed reading {}", tok_cfg_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", tok_cfg_path.display()))?;
        if let Some(tmpl_str) = val.get("chat_template").and_then(serde_json::Value::as_str) {
            if tmpl_str.contains("<|user|>")
                && tmpl_str.contains("<|end|>")
                && tmpl_str.contains("<|assistant|>")
            {
                return Ok(CheckpointChatTemplateStyle::AngleRoleEnd);
            }
            if tmpl_str.contains("<|start_header_id|>")
                && tmpl_str.contains("<|end_header_id|>")
                && tmpl_str.contains("<|eot_id|>")
            {
                return Ok(CheckpointChatTemplateStyle::HeaderIdEot);
            }
            if !tmpl_str.contains("<think>") {
                return Ok(CheckpointChatTemplateStyle::ChatMl {
                    assistant_suffix: "<|im_start|>assistant\n",
                });
            }
        }
    }
    Ok(CheckpointChatTemplateStyle::ChatMl {
        assistant_suffix: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    })
}

/// Resolve the ChatML assistant generation prompt suffix when applicable, or `<|assistant|>` /
/// `<|start_header_id|>assistant<|end_header_id|>\n\n` from `tokenizer_config.json`.
#[allow(dead_code)]
pub(super) fn resolve_chatml_assistant_generation_suffix(
    checkpoint_dir: &Path,
    model_family: Option<&str>,
) -> Result<&'static str> {
    match resolve_checkpoint_chat_template_style(checkpoint_dir, model_family)? {
        CheckpointChatTemplateStyle::ChatMl { assistant_suffix } => Ok(assistant_suffix),
        CheckpointChatTemplateStyle::AngleRoleEnd => Ok("<|assistant|>"),
        CheckpointChatTemplateStyle::HeaderIdEot => {
            Ok("<|start_header_id|>assistant<|end_header_id|>\n\n")
        }
    }
}

pub(super) fn format_single_turn_chat_for_checkpoint(
    user_prompt: &str,
    style: CheckpointChatTemplateStyle,
) -> String {
    match style {
        CheckpointChatTemplateStyle::ChatMl { assistant_suffix } => {
            format!("<|im_start|>user\n{user_prompt}<|im_end|>\n{assistant_suffix}")
        }
        CheckpointChatTemplateStyle::AngleRoleEnd => {
            format!("<|user|>{user_prompt}<|end|><|assistant|>")
        }
        CheckpointChatTemplateStyle::HeaderIdEot => format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    }
}

pub(super) fn format_qwen3_chatml_ifeval_doc_for_checkpoint(
    doc: &serde_json::Value,
    checkpoint_dir: &Path,
    model_family: Option<&str>,
) -> Result<String> {
    let style = resolve_checkpoint_chat_template_style(checkpoint_dir, model_family)?;
    format_ifeval_doc_with_style(doc, style)
}

fn push_role_turn(out: &mut String, style: CheckpointChatTemplateStyle, role: &str, content: &str) {
    match style {
        CheckpointChatTemplateStyle::ChatMl { .. } => {
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        CheckpointChatTemplateStyle::AngleRoleEnd => {
            out.push_str(&format!("<|{role}|>{content}<|end|>"));
        }
        CheckpointChatTemplateStyle::HeaderIdEot => {
            out.push_str(&format!(
                "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
            ));
        }
    }
}

fn format_ifeval_doc_with_style(
    doc: &serde_json::Value,
    style: CheckpointChatTemplateStyle,
) -> Result<String> {
    let mut out = String::new();
    if style == CheckpointChatTemplateStyle::HeaderIdEot {
        out.push_str("<|begin_of_text|>");
    }
    if let Some(sys_txt) = doc
        .get("system")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
    {
        push_role_turn(&mut out, style, "system", sys_txt);
    }
    if let Some(hist_val) = doc.get("history") {
        if !hist_val.is_null() {
            let hist = hist_val
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("malformed `history` in ifeval.jsonl row: expected array"))?;
            for (h_idx, msg) in hist.iter().enumerate() {
                let role = msg
                    .get("role")
                    .and_then(serde_json::Value::as_str)
                    .filter(|r| !r.trim().is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing string `role` in ifeval.jsonl history[{h_idx}]")
                    })?;
                let content = msg
                    .get("content")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing string `content` in ifeval.jsonl history[{h_idx}]")
                    })?;
                push_role_turn(&mut out, style, role, content);
            }
        }
    }
    let user_prompt = doc
        .get("prompt")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing `prompt` in ifeval.jsonl row"))?;
    push_role_turn(&mut out, style, "user", user_prompt);
    match style {
        CheckpointChatTemplateStyle::ChatMl { assistant_suffix } => out.push_str(assistant_suffix),
        CheckpointChatTemplateStyle::AngleRoleEnd => out.push_str("<|assistant|>"),
        CheckpointChatTemplateStyle::HeaderIdEot => {
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
    }
    Ok(out)
}

#[derive(Deserialize)]
struct IfEvalInstructionHeader {
    #[serde(deserialize_with = "deserialize_ifeval_key")]
    key: i64,
    #[serde(deserialize_with = "deserialize_instruction_ids")]
    instruction_id_list: Vec<String>,
}

fn deserialize_ifeval_key<'de, Reader: serde::Deserializer<'de>>(reader: Reader) -> Result<i64, Reader::Error> {
    i64::deserialize(reader).map_err(|_| serde::de::Error::custom("expected integer `key`"))
}

fn deserialize_instruction_ids<'de, Reader: serde::Deserializer<'de>>(
    reader: Reader,
) -> Result<Vec<String>, Reader::Error> {
    Vec::<String>::deserialize(reader).map_err(|_| {
        serde::de::Error::custom("expected `instruction_id_list` to be an array of strings")
    })
}

pub(super) fn visit_ifeval_dataset(
    data_jsonl: &Path,
    odd_only: bool,
    mut visit_selected: impl FnMut(i64, &str) -> Result<()>,
) -> Result<BTreeMap<i64, usize>> {
    let file = fs::File::open(data_jsonl)
        .with_context(|| format!("failed opening {}", data_jsonl.display()))?;
    let reader = BufReader::new(file);
    let mut counts = BTreeMap::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {}:{}", data_jsonl.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        ensure!(
            trimmed.starts_with('{'),
            "expected IFEval dataset row object at {}:{}",
            data_jsonl.display(),
            line_no + 1
        );
        let hdr: IfEvalInstructionHeader = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid IFEval JSONL instruction header at {}:{}",
                data_jsonl.display(),
                line_no + 1
            )
        })?;
        ensure!(
            counts
                .insert(hdr.key, hdr.instruction_id_list.len())
                .is_none(),
            "duplicate key {} in {}",
            hdr.key,
            data_jsonl.display()
        );
        if !odd_only || hdr.key.rem_euclid(2) == 1 {
            ensure!(
                !hdr.instruction_id_list.is_empty(),
                "empty `instruction_id_list` for selected IFEval key={} at {}:{}",
                hdr.key,
                data_jsonl.display(),
                line_no + 1
            );
            visit_selected(hdr.key, trimmed)?;
        }
    }

    let suite = if odd_only {
        counts.retain(|key, _| key.rem_euclid(2) == 1);
        WsmSuiteKind::IfEvalOdd299
    } else {
        WsmSuiteKind::IfEvalAll541
    };
    let expected = expected_suite_item_count(suite);
    ensure!(
        counts.len() == expected,
        "{suite:?} requires exactly {expected} selected keys in {}, found {}",
        data_jsonl.display(),
        counts.len()
    );
    Ok(counts)
}

fn generation_key(row: &serde_json::Value) -> Result<i64> {
    row.get("key")
        .and_then(serde_json::Value::as_i64)
        .context("expected integer `key` in IFEval generation")
}

fn stage_ifeval_mux_generations(
    mux_path: &Path,
    dst_run_jsonl: &Path,
    odd_filter: Option<&BTreeMap<i64, usize>>,
    expected_count: usize,
) -> Result<()> {
    let mut staged = String::new();
    let mut kept = 0;
    let mut seen_keys = BTreeSet::new();

    super::audited_rows::visit_generation_jsonl(mux_path, |trimmed, row| {
        let key = generation_key(&row)?;
        ensure!(row.get("response").is_some(), "missing `response` for key={key}");
        ensure!(
            seen_keys.insert(key),
            "duplicate key {key} in RowA2 IFEval mux file {}",
            mux_path.display()
        );
        let selected = odd_filter.is_none_or(|counts| counts.contains_key(&key));
        if selected || row.get("finish").is_some() {
            ifeval_finish(&row, key, mux_path)?;
        }
        if selected {
            for ch in trimmed.chars() {
                match ch {
                    '\r' => staged.push(' '),
                    '\u{0085}' => staged.push_str(r"\u0085"),
                    '\u{2028}' => staged.push_str(r"\u2028"),
                    '\u{2029}' => staged.push_str(r"\u2029"),
                    other => staged.push(other),
                }
            }
            staged.push('\n');
            kept += 1;
        }
        Ok(())
    })?;

    ensure!(
        kept == expected_count,
        "RowA2 IFEval mux file {} yielded {kept} target rows, expected {expected_count}",
        mux_path.display()
    );
    fs::write(dst_run_jsonl, staged)
        .with_context(|| format!("failed writing {}", dst_run_jsonl.display()))?;
    Ok(())
}

fn parse_bool_vec_strict(
    arr: &[serde_json::Value],
    field: &str,
    key: i64,
    expected_inst_count: usize,
) -> Result<Vec<bool>> {
    let observed_len = arr.len();
    ensure!(
        observed_len == expected_inst_count,
        "wrong `{field}` cardinality in reduced IFEval row key={key}: expected_inst_count={expected_inst_count}, observed_len={observed_len}"
    );
    ensure!(
        !arr.is_empty(),
        "empty `{field}` instruction vector in reduced IFEval row key={key}"
    );
    let mut out = Vec::with_capacity(arr.len());
    for (index, value) in arr.iter().enumerate() {
        let boolean = value.as_bool().with_context(|| {
            format!("non-boolean element at `{field}[{index}]` in reduced IFEval row key={key}")
        })?;
        out.push(boolean);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct ExpectedIfEvalRow {
    instruction_count: usize,
    finish_kind: String,
    resp_sha256: String,
    ntok: usize,
}

fn ifeval_finish(row: &serde_json::Value, key: i64, path: &Path) -> Result<String> {
    row.get("finish")
        .context(super::FINISH_GUIDANCE)
        .and_then(super::normalize_known_finish_kind)
        .with_context(|| {
            format!(
                "invalid `finish` in IFEval row key={key} in {}",
                path.display()
            )
        })
}

fn ifeval_ntok(row: &serde_json::Value, finish: &str, redacted_key: &str) -> Result<usize> {
    let ntok = row
        .get("ntok")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .with_context(|| format!("invalid `ntok` for IFEval key_sha256={redacted_key}"))?;
    ensure!(
        finish != "length" || ntok > 0,
        "invalid `ntok` for IFEval key_sha256={redacted_key}"
    );
    Ok(ntok)
}

fn audit_ifeval_generations(
    path: &Path,
    mut counts: BTreeMap<i64, usize>,
) -> Result<BTreeMap<i64, ExpectedIfEvalRow>> {
    let mut expected = BTreeMap::new();
    super::audited_rows::visit_generation_jsonl(path, |_, row| {
        let key = generation_key(&row)?;
        let instruction_count = counts
            .remove(&key)
            .with_context(|| format!("unknown or repeated IFEval generation key={key}"))?;
        let finish_kind = ifeval_finish(&row, key, path)?;
        let redacted_key = sha256_hex_str(&format!("ifeval:{key}"));
        let response = row
            .get("response")
            .and_then(serde_json::Value::as_str)
            .with_context(|| format!("invalid `response` for IFEval key_sha256={redacted_key}"))?;
        expected.insert(
            key,
            ExpectedIfEvalRow {
                resp_sha256: sha256_hex_str(response),
                ntok: ifeval_ntok(&row, &finish_kind, &redacted_key)?,
                instruction_count,
                finish_kind,
            },
        );
        Ok(())
    })?;
    if let Some(key) = counts.keys().next() {
        anyhow::bail!("missing IFEval generation key={key} in {}", path.display());
    }
    Ok(expected)
}

fn parse_and_hash_ifeval_reduced(
    score_json: &Path,
    mut expected: BTreeMap<i64, ExpectedIfEvalRow>,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let rows = super::load_scorer_rows(score_json)?;
    let mut verdicts = Vec::with_capacity(rows.len());
    let mut prompt_strict_passed = 0usize;
    let mut inst_strict_passed = 0usize;
    let mut inst_strict_total = 0usize;
    let mut prompt_loose_passed = 0usize;
    let mut inst_loose_passed = 0usize;
    let mut inst_loose_total = 0usize;
    let mut all_have_loose = !rows.is_empty();
    let mut truncated_count = 0usize;

    for row in rows {
        let key = row
            .get("key")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| anyhow::anyhow!("missing integer `key` in reduced IFEval row"))?;
        let strict_arr = row
            .get("strict")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!("missing `strict` array in reduced IFEval row key={key}")
            })?;
        let expected_row = expected.remove(&key).with_context(|| {
            format!(
                "unknown or repeated reduced IFEval row key={key} for pinned selection: expected_inst_count=unknown, observed_len={}",
                strict_arr.len()
            )
        })?;
        let expected_inst_count = expected_row.instruction_count;
        let strict_vec = parse_bool_vec_strict(strict_arr, "strict", key, expected_inst_count)?;
        let strict_all = strict_vec.iter().all(|&b| b);
        prompt_strict_passed += usize::from(strict_all);
        inst_strict_total += strict_vec.len();
        inst_strict_passed += strict_vec.iter().filter(|&&b| b).count();

        if let Some(loose) = row.get("loose") {
            let loose_arr = loose.as_array().with_context(|| {
                format!("non-array `loose` in reduced IFEval row key={key}")
            })?;
            let loose_vec = parse_bool_vec_strict(loose_arr, "loose", key, expected_inst_count)?;
            prompt_loose_passed += usize::from(loose_vec.iter().all(|&b| b));
            inst_loose_total += loose_vec.len();
            inst_loose_passed += loose_vec.iter().filter(|&&b| b).count();
        } else {
            all_have_loose = false;
        }

        let item_id_sha256 = sha256_hex_str(&format!("ifeval:{key}"));
        ensure!(
            row.get("resp_sha256").and_then(serde_json::Value::as_str)
                == Some(expected_row.resp_sha256.as_str()),
            "mismatched `resp_sha256` for IFEval key_sha256={item_id_sha256}"
        );
        let finish_kind = ifeval_finish(&row, key, score_json)?;
        ensure!(
            finish_kind == expected_row.finish_kind,
            "reducer changed `finish` for IFEval key={key} in {}: expected {}, observed {finish_kind}",
            score_json.display(),
            expected_row.finish_kind
        );
        let ntok = ifeval_ntok(&row, &finish_kind, &item_id_sha256)?;
        ensure!(
            ntok == expected_row.ntok,
            "mismatched `ntok` for IFEval key_sha256={item_id_sha256}"
        );
        truncated_count += usize::from(finish_kind != "stop");

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256,
            stratum: "strict_prompt".to_string(),
            passed: strict_all,
            response_sha256: expected_row.resp_sha256,
            finish_kind,
            emitted_tokens: ntok,
        });
    }

    if let Some(key) = expected.keys().next() {
        anyhow::bail!("missing reduced IFEval row key={key} in {}", score_json.display());
    }
    let mut extra_strata = BTreeMap::new();
    if !verdicts.is_empty() {
        let n = verdicts.len() as f64;
        extra_strata.insert(
            "ifeval_archive_prompt_strict_pct".to_string(),
            100.0 * (prompt_strict_passed as f64) / n,
        );
        if inst_strict_total > 0 {
            extra_strata.insert(
                "ifeval_archive_inst_strict_pct".to_string(),
                100.0 * (inst_strict_passed as f64) / (inst_strict_total as f64),
            );
        }
        if all_have_loose && inst_loose_total > 0 {
            extra_strata.insert(
                "ifeval_archive_prompt_loose_pct".to_string(),
                100.0 * (prompt_loose_passed as f64) / n,
            );
            extra_strata.insert(
                "ifeval_archive_inst_loose_pct".to_string(),
                100.0 * (inst_loose_passed as f64) / (inst_loose_total as f64),
            );
        }
        extra_strata.insert(
            "ifeval_truncation_pct".to_string(),
            100.0 * (truncated_count as f64) / n,
        );
    }

    Ok((verdicts, extra_strata))
}

#[cfg(test)]
mod tests;
