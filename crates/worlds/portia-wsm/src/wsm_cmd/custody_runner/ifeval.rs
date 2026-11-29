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
}

fn ifeval_finish(row: &serde_json::Value, key: i64, path: &Path) -> Result<String> {
    row.get("finish")
        .context(super::FINISH_GUIDANCE)
        .and_then(super::normalize_known_finish_kind)
        .with_context(|| format!("invalid `finish` in IFEval row key={key} in {}", path.display()))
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
        expected.insert(key, ExpectedIfEvalRow {
            instruction_count,
            finish_kind,
        });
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

        let resp_sha = row
            .get("resp_sha256")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing `resp_sha256` in reduced IFEval row key={key}"))?;
        let finish_kind = ifeval_finish(&row, key, score_json)?;
        ensure!(
            finish_kind == expected_row.finish_kind,
            "reducer changed `finish` for IFEval key={key} in {}: expected {}, observed {finish_kind}",
            score_json.display(),
            expected_row.finish_kind
        );
        let raw_ntok = row
            .get("ntok")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing or non-integer `ntok` in reduced IFEval row key={key} in {}",
                    score_json.display()
                )
            })?;
        let ntok = raw_ntok as usize;
        ensure!(
            !(finish_kind == "length" && ntok == 0),
            "inconsistent IFEval reduced row key={key}: `finish` is \"length\" with `ntok == 0`"
        );
        truncated_count += usize::from(finish_kind != "stop");

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("ifeval:{key}")),
            stratum: "strict_prompt".to_string(),
            passed: strict_all,
            response_sha256: resp_sha.to_string(),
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
mod tests {
    use super::*;
    use crate::wsm_cmd::custody_preflight::WsmEvalRowKind;
    use crate::wsm_cmd::custody_runner::{
        execute_custody_eval, setup_mock_repo_and_ckpt, CustodyEvalConfig,
    };
    use std::collections::BTreeMap;

    #[test]
    fn staging_rejects_duplicate_response_without_writing_output() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("import.jsonl");
        let output = dir.path().join("staged.jsonl");
        fs::write(&input, r#"{"key":11,"response":"first","response":"second","finish":"stop","ntok":1}"#).unwrap();
        let err = stage_ifeval_mux_generations(&input, &output, None, 1).unwrap_err();
        assert!(format!("{err:#}").contains("duplicate audited field `response`"));
        assert!(!output.exists());
    }

    #[test]
    fn all541_rejects_duplicate_header_before_preparing_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("ifeval.jsonl");
        fs::write(&data, r#"{"key":1,"key":2,"instruction_id_list":["a"],"prompt":"x"}"#).unwrap();
        let err = visit_ifeval_dataset(&data, false, |_, _| panic!("invalid prompt prepared")).unwrap_err();
        assert!(format!("{err:#}").contains("duplicate field `key`"));
    }

    #[test]
    fn dataset_headers_must_be_objects_even_when_unselected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("headers.jsonl");
        for (row, reason) in [
            (r#"[10,["p:x"]]"#, "expected IFEval dataset row object"),
            (r#"[11,["a"]]"#, "expected IFEval dataset row object"),
            (r#"{"key":10,"instruction_id_list":[],"instruction_id_list":["a"]}"#, "duplicate field `instruction_id_list`"),
        ] {
            fs::write(&path, format!("\n{row}\n")).unwrap();
            for odd_only in [false, true] {
                let err = visit_ifeval_dataset(&path, odd_only, |_, _| panic!("invalid row selected")).unwrap_err();
                let diagnostic = format!("{err:#}");
                assert!(diagnostic.contains("headers.jsonl:2") && diagnostic.contains(reason), "{diagnostic}");
            }
        }
    }

    #[test]
    fn dataset_field_errors_identify_the_field_without_the_payload() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("headers.jsonl");
        for (row, required) in [
            (r#"{"key":"SEALED_CANARY","instruction_id_list":["a"]}"#, "expected integer `key`"),
            (r#"{"key":11,"instruction_id_list":"SEALED_CANARY"}"#, "`instruction_id_list` to be an array of strings"),
            (r#"{"key":11,"instruction_id_list":[{"SEALED_CANARY":1}]}"#, "`instruction_id_list` to be an array of strings"),
            (r#"{"key":11,"instruction_id_list":[]}"#, "empty `instruction_id_list` for selected IFEval key=11"),
        ] {
            fs::write(&path, format!("\n{row}\n")).unwrap();
            for odd_only in [true, false] {
                let err = visit_ifeval_dataset(&path, odd_only, |_, _| panic!("invalid row selected")).unwrap_err();
                let diagnostic = format!("{err:#}");
                assert!(diagnostic.contains("headers.jsonl:2") && diagnostic.contains(required));
                assert!(err.chain().all(|cause| !cause.to_string().contains("SEALED_CANARY")));
            }
        }
    }

    #[test]
    fn dataset_requires_exact_selected_key_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ifeval.jsonl");
        for (odd_only, expected) in [(false, 541), (true, 299)] {
            for observed in [expected - 1, expected, expected + 1] {
                let data: String = (0..observed).map(|index| {
                    let key = 2 * index + 1;
                    format!("{{\"key\":{key},\"instruction_id_list\":[\"a\",\"b\"]}}\n")
                }).collect();
                fs::write(&path, data).unwrap();
                let result = visit_ifeval_dataset(&path, odd_only, |_, _| Ok(()));
                if observed == expected {
                    let counts = result.unwrap();
                    assert_eq!(counts.len(), expected);
                    assert!(counts.values().all(|count| *count == 2));
                } else {
                    let diagnostic = result.unwrap_err().to_string();
                    assert!(diagnostic.contains(&format!("exactly {expected} selected keys")));
                    assert!(diagnostic.contains(&format!("found {observed}")));
                }
            }
        }
    }

    #[test]
    fn odd_import_audits_unselected_rows_before_staging() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("import.jsonl");
        let output = dir.path().join("staged.jsonl");
        let odd = BTreeMap::from([(11, 1)]);
        let selected = r#"{"response": "r", "key":11, "finish":" EOS "}"#;
        let unselected = r#"{"key":12,"response":"r","finish":"stop","finish":"length"}"#;
        fs::write(&input, format!("{selected}\n\n{unselected}\n")).unwrap();
        let err = stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap_err();
        let diagnostic = format!("{err:#}");
        assert!(diagnostic.contains("import.jsonl:3"), "{diagnostic}");
        assert!(diagnostic.contains("duplicate audited field `finish`"), "{diagnostic}");
        assert!(!output.exists());

        let discarded = r#"{"key":12,"response":"r"}"#;
        for (first, invalid, reason) in [
            (selected, r#"{"key":12,"response":"r","finish":null}"#, "invalid `finish`"),
            (selected, r#"{"key":12,"response":"r","finish":"SEALED_CANARY"}"#, "invalid `finish`"),
            (discarded, r#"{"key":11,"response":"r"}"#, "invalid `finish`"),
            (selected, r#"{"key":"SEALED_CANARY","response":"r"}"#, "expected integer `key`"),
        ] {
            fs::write(&input, format!("{first}\n\n{invalid}\n")).unwrap();
            let err = stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap_err();
            let diagnostic = format!("{err:#}");
            assert!(diagnostic.contains("import.jsonl:3") && diagnostic.contains(reason));
            assert!(err.chain().all(|cause| !cause.to_string().contains("SEALED_CANARY")));
            assert!(!output.exists());
        }

        fs::write(&input, format!("\u{2003}{selected}\u{a0}\n{discarded}\n")).unwrap();
        stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap();
        assert_eq!(fs::read_to_string(output).unwrap(), format!("{selected}\n"));
    }

    #[test]
    fn raw_ifeval_row_rejects_duplicate_fields_before_grading() {
        let dir = tempfile::tempdir().unwrap();
        let score = dir.path().join("score.json");
        let expected = BTreeMap::from([(11, ExpectedIfEvalRow { instruction_count: 1, finish_kind: "stop".into() })]);
        let fields = r#""key":11,"strict":[true],"loose":[true],"finish":" EOS ","ntok":1,"resp_sha256":"test""#;
        fs::write(&score, format!(r#"{{"rows":[{{{fields}}}]}}"#)).unwrap();
        assert_eq!(parse_and_hash_ifeval_reduced(&score, expected.clone()).unwrap().0[0].finish_kind, "stop");
        for (field, duplicate) in [
            ("finish", r#""finish":null"#),
            ("key", r#""key":99"#),
            ("strict", r#""strict":[]"#),
            ("loose", r#""loose":[false]"#),
        ] {
            fs::write(&score, format!(r#"{{"rows":[{{{duplicate},{fields}}}]}}"#)).unwrap();
            let err = parse_and_hash_ifeval_reduced(&score, expected.clone()).unwrap_err();
            assert!(format!("{err:#}").contains(&format!("duplicate audited field `{field}`")), "{err:#}");
        }
    }

    #[test]
    fn reducer_must_preserve_each_generated_finish_by_key() {
        use serde_json::json;
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path().join("generation.jsonl");
        let score = dir.path().join("score.json");
        let counts = BTreeMap::from([(11, 1), (12, 1)]);
        let length = r#"{"key":11,"finish":" MAX_TOKENS "}"#;
        let stop = r#"{"key":12,"finish":"stop"}"#;
        for (rows, reason) in [
            (length.to_owned(), "missing IFEval generation key=12"),
            (format!("{length}\n{length}"), "repeated IFEval generation key=11"),
            (format!("{length}\n{{\"key\":12}}"), "invalid `finish` in IFEval row key=12"),
        ] {
            fs::write(&run, rows).unwrap();
            let err = audit_ifeval_generations(&run, counts.clone()).unwrap_err();
            assert!(format!("{err:#}").contains(reason), "{err:#}");
        }
        fs::write(&run, format!("{length}\n{stop}")).unwrap();
        let expected = audit_ifeval_generations(&run, counts).unwrap();
        let grade = |rows| {
            fs::write(&score, json!({"rows": rows}).to_string()).unwrap();
            parse_and_hash_ifeval_reduced(&score, expected.clone())
        };
        let row = |key: i64, finish: &str| json!({"key":key, "strict":[true], "finish":finish,
            "ntok":1, "resp_sha256":"a".repeat(64)});
        let (verdicts, _) = grade(vec![row(12, " EOS "), row(11, "length")]).unwrap();
        assert_eq!([&verdicts[0].finish_kind, &verdicts[1].finish_kind], ["stop", "length"]);
        for (rows, reason) in [
            (vec![row(11, "stop"), row(12, "length")], "expected length, observed stop"),
            (vec![row(12, "stop")], "missing reduced IFEval row key=11"),
            (vec![row(11, "length"), row(11, "length")], "repeated reduced IFEval row key=11"),
        ] {
            let diagnostic = format!("{:#}", grade(rows).unwrap_err());
            assert!(diagnostic.contains(reason) && diagnostic.contains("key=11"), "{diagnostic}");
        }
    }

    #[test]
    fn reduced_instruction_vectors_must_match_the_pinned_prompt() {
        use serde_json::json;
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path().join("generation.jsonl");
        fs::write(&run, r#"{"key":11,"finish":" EOS "}"#).unwrap();
        let expected = audit_ifeval_generations(&run, BTreeMap::from([(11, 2)])).unwrap();
        let score = dir.path().join("score.json");
        let parse = |row| {
            fs::write(&score, serde_json::to_vec(&json!({"rows": [row]})).unwrap()).unwrap();
            parse_and_hash_ifeval_reduced(&score, expected.clone())
        };
        let valid = json!({"key": 11, "strict": [true, false], "finish": "stop",
                           "ntok": 5, "resp_sha256": "a".repeat(64)});
        assert!(parse(valid.clone()).is_ok());
        let mut bad_finish = valid.clone();
        bad_finish["finish"] = json!("private-scorer-value");
        let diagnostic = format!("{:#}", parse(bad_finish).unwrap_err());
        for required in ["key=11", score.to_str().unwrap(), super::super::FINISH_GUIDANCE] {
            assert!(diagnostic.contains(required), "{diagnostic}");
        }
        assert!(!diagnostic.contains("private-scorer-value"));
        for field in ["strict", "loose"] {
            let mut non_boolean = valid.clone();
            non_boolean[field] = json!([true, "SEALED_RESPONSE_CANARY"]);
            let diagnostic = format!("{:#}", parse(non_boolean).unwrap_err());
            assert!(diagnostic.contains(&format!("{field}[1]")) && diagnostic.contains("key=11"));
            assert!(!diagnostic.contains("SEALED_RESPONSE_CANARY"));
            for observed_len in [0, 1, 3] {
                let mut row = valid.clone();
                row[field] = json!(vec![true; observed_len]);
                let err = parse(row).unwrap_err().to_string();
                for required in [
                    field,
                    "key=11",
                    "expected_inst_count=2",
                    &format!("observed_len={observed_len}"),
                ] {
                    assert!(err.contains(required), "{err}");
                }
            }
        }
        let mut malformed = valid.clone();
        malformed["loose"] = json!(false);
        assert!(parse(malformed).unwrap_err().to_string().contains("non-array `loose`"));
        let mut unknown = valid;
        unknown["key"] = json!(12);
        let err = parse(unknown).unwrap_err().to_string();
        assert!(err.contains("unknown") && err.contains("key=12"), "{err}");
    }

    #[test]
    fn ifeval_odd299_csv_keys_and_string_finish_contract() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let data_dir = wsm.join("ifeval/data");
        let transfer_dir = wsm.join("ifeval/transfer");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&transfer_dir).unwrap();

        // 541 synthetic rows in ifeval.jsonl: 299 odd keys (1001, 1003, ..) + 242 even keys (2000, 2002, ..).
        let mut ifeval_jsonl = String::new();
        for i in 0..299usize {
            let k = 1001 + (i as i64) * 2;
            ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
            ifeval_jsonl.push('\n');
        }
        for i in 0..242usize {
            let k = 2000 + (i as i64) * 2;
            ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
            ifeval_jsonl.push('\n');
        }
        fs::write(data_dir.join("ifeval.jsonl"), ifeval_jsonl).unwrap();

        // Mock run_t.py mirrors WSM run_t.py:23 (`ks = set(map(int, a.keys.split(',')))`).
        fs::write(
            transfer_dir.join("run_t.py"),
            r#"import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--mode', default='plain')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--max_new', type=int, default=2048)
ap.add_argument('--keys', default='')
a = ap.parse_args()
docs = [json.loads(l) for l in open(a.data) if l.strip()]
if a.keys:
    ks = set(map(int, a.keys.split(',')))
    docs = [d for d in docs if d['key'] in ks]
with open(a.out, 'w') as f:
    for idx, d in enumerate(docs):
        fin = 'stop' if idx % 3 != 0 else 'length'
        f.write(json.dumps({'key': d['key'], 'response': f'r_{d["key"]}', 'finish': fin, 'ntok': 25}) + '\n')
"#,
        )
        .unwrap();

        fs::write(
            transfer_dir.join("reduce_seeded.py"),
            r#"import hashlib, json, sys
docs = {json.loads(l)['key']: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
rows = []
for l in open(sys.argv[2]):
    if not l.strip(): continue
    r = json.loads(l); k = int(r['key']); _ = docs[k]
    rows.append({
        'key': k,
        'strict': [r['finish'] == 'stop'],
        'finish': r['finish'],
        'ntok': r['ntok'],
        'resp_sha256': hashlib.sha256(r['response'].encode()).hexdigest(),
    })
json.dump({'n': len(rows), 'rows': rows}, open(sys.argv[3], 'w'))
"#,
        )
        .unwrap();

        let saved_verdicts_path = custody.join("verdicts/ifeval_odd299.json");
        let rep = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody.clone(),
            campaign_id: "camp_ifeval".to_string(),
            arm_slug: "stock_odd299".to_string(),
            suite: WsmSuiteKind::IfEvalOdd299,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(saved_verdicts_path.clone()),
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .expect("IfEvalOdd299 custody eval must succeed");

        assert_eq!(rep.observed_item_count, 299);
        assert!(
            (rep.strata_scores_pct["ifeval_truncation_pct"] - (100.0 * 100.0 / 299.0)).abs() < 1e-9
        );
        let verdicts: Vec<HashedCustodyItemVerdict> =
            serde_json::from_slice(&fs::read(&saved_verdicts_path).unwrap()).unwrap();
        assert_eq!(verdicts.len(), 299);
        let len_count = verdicts.iter().filter(|v| v.finish_kind == "length").count();
        let stop_count = verdicts.iter().filter(|v| v.finish_kind == "stop").count();
        assert_eq!(len_count, 100);
        assert_eq!(stop_count, 199);

        // Boolean `finish` or `finish == "length"` with missing/zero `ntok` (C2 witness) must fail closed!
        let bad_score = tmp.path().join("bad_bool_finish.json");
        fs::write(
            &bad_score,
            r#"{"rows":[{"key":1001,"strict":[true],"finish":false,"ntok":10,"resp_sha256":"00"}]}"#,
        )
        .unwrap();
        let expected = BTreeMap::from([(1001, ExpectedIfEvalRow { instruction_count: 1, finish_kind: "length".into() })]);
        assert!(parse_and_hash_ifeval_reduced(&bad_score, expected.clone()).is_err());

        let missing_ntok = tmp.path().join("missing_ntok.json");
        let sha64 = "a".repeat(64);
        fs::write(
            &missing_ntok,
            format!(r#"{{"rows":[{{"key":1001,"strict":[true],"finish":"length","resp_sha256":"{sha64}"}}]}}"#),
        )
        .unwrap();
        assert!(parse_and_hash_ifeval_reduced(&missing_ntok, expected).is_err());

        // A8 witnesses: `-Base` / template-less checkpoint rejected; non-`<think>` ChatML omits `<think>` suffix; Qwen3 Chat includes it.
        let doc = serde_json::json!({
            "system": "sys",
            "history": [{"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}],
            "prompt": "final q"
        });
        let base_ckpt = tmp.path().join("Qwen3-0.6B-Base");
        fs::create_dir_all(&base_ckpt).unwrap();
        assert!(format_qwen3_chatml_ifeval_doc_for_checkpoint(&doc, &base_ckpt, None).is_err());

        let no_tmpl_ckpt = tmp.path().join("qwen_notmpl");
        fs::create_dir_all(&no_tmpl_ckpt).unwrap();
        fs::write(
            no_tmpl_ckpt.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
        )
        .unwrap();
        assert!(format_qwen3_chatml_ifeval_doc_for_checkpoint(&doc, &no_tmpl_ckpt, None).is_err());

        let plain_chat_ckpt = tmp.path().join("qwen_chat_nothink");
        fs::create_dir_all(&plain_chat_ckpt).unwrap();
        fs::write(
            plain_chat_ckpt.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"}"#,
        )
        .unwrap();
        let plain_rendered =
            format_qwen3_chatml_ifeval_doc_for_checkpoint(&doc, &plain_chat_ckpt, None).unwrap();
        assert!(plain_rendered.ends_with("<|im_start|>assistant\n"));
        assert!(!plain_rendered.contains("<think>"));

        let qwen3_chat_ckpt = tmp.path().join("qwen3_chat");
        fs::create_dir_all(&qwen3_chat_ckpt).unwrap();
        fs::write(
            qwen3_chat_ckpt.join("tokenizer_config.json"),
            r#"{"chat_template":"<|im_start|>assistant\n<think>\n\n</think>\n\n"}"#,
        )
        .unwrap();
        let qwen3_rendered =
            format_qwen3_chatml_ifeval_doc_for_checkpoint(&doc, &qwen3_chat_ckpt, None).unwrap();
        assert!(qwen3_rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
}
