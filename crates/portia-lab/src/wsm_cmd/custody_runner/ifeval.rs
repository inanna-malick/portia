//! `IFEval` (`odd_299` & `all_541`) untouched runner dispatch, odd-key extraction, ChatML
//! formatting, and `reduce_seeded.py` verdict parsing (`wsm_cmd::custody_runner::ifeval`).

use super::{
    assert_fresh_output_target, run_checked_command, sha256_hex_str, HashedCustodyItemVerdict,
};
use crate::wsm_cmd::custody_preflight::{expected_suite_item_count, WsmSuiteKind};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::BTreeSet;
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
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let cwd = wsm_repo_dir.join("ifeval/transfer");
    let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
    ensure!(
        data_jsonl.is_file(),
        "missing WSM prepared IFEval file at {}",
        data_jsonl.display()
    );

    let odd_selection = if suite == WsmSuiteKind::IfEvalOdd299 {
        let (odd_keys, odd_set) = extract_ifeval_odd_keys(&data_jsonl)?;
        let csv_keys = odd_keys
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let keys_file = arm_dir.join("ifeval_odd_299_keys.txt");
        assert_fresh_output_target(&keys_file)?;
        fs::write(&keys_file, format!("{csv_keys}\n")).with_context(|| {
            format!("failed writing deterministic key file {}", keys_file.display())
        })?;
        Some((csv_keys, odd_set))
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
            odd_selection.as_ref().map(|(_, s)| s),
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
        if let Some((csv_keys, _)) = &odd_selection {
            gen_cmd.args(["--keys", csv_keys]);
        }
        run_checked_command(&mut gen_cmd, "ifeval/run_t.py")?;
    }

    let mut red_cmd = Command::new(python_bin);
    red_cmd.current_dir(&cwd).args([
        "reduce_seeded.py",
        &data_jsonl.to_string_lossy(),
        &arm_run.to_string_lossy(),
        &arm_score.to_string_lossy(),
    ]);
    run_checked_command(&mut red_cmd, "ifeval/reduce_seeded.py")?;
    parse_and_hash_ifeval_reduced(&arm_score)
}

pub(super) fn format_qwen3_chatml_ifeval_doc(doc: &serde_json::Value) -> Result<String> {
    let mut out = String::new();
    if let Some(sys_txt) = doc
        .get("system")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.push_str(&format!("<|im_start|>system\n{sys_txt}<|im_end|>\n"));
    }
    if let Some(hist) = doc.get("history").and_then(serde_json::Value::as_array) {
        for msg in hist {
            let role = msg
                .get("role")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("user");
            let content = msg
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
    }
    let user_prompt = doc
        .get("prompt")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing `prompt` in ifeval.jsonl row"))?;
    out.push_str(&format!(
        "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ));
    Ok(out)
}

#[derive(Deserialize)]
struct IfEvalKeyHeaderOnly {
    key: i64,
}

pub(super) fn extract_ifeval_odd_keys(data_jsonl: &Path) -> Result<(Vec<i64>, BTreeSet<i64>)> {
    let file = fs::File::open(data_jsonl)
        .with_context(|| format!("failed opening {}", data_jsonl.display()))?;
    let reader = BufReader::new(file);
    let mut seen_all = BTreeSet::new();
    let mut odd_set = BTreeSet::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {}:{}", data_jsonl.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hdr: IfEvalKeyHeaderOnly = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid IFEval JSONL key header at {}:{}",
                data_jsonl.display(),
                line_no + 1
            )
        })?;
        ensure!(
            seen_all.insert(hdr.key),
            "duplicate key {} in {}",
            hdr.key,
            data_jsonl.display()
        );
        if hdr.key.rem_euclid(2) == 1 {
            odd_set.insert(hdr.key);
        }
    }

    let expected_odd = expected_suite_item_count(WsmSuiteKind::IfEvalOdd299);
    ensure!(
        odd_set.len() == expected_odd,
        "IfEvalOdd299 requires exactly {expected_odd} odd keys in {}, found {}",
        data_jsonl.display(),
        odd_set.len()
    );
    let odd_keys: Vec<i64> = odd_set.iter().copied().collect();
    Ok((odd_keys, odd_set))
}

#[derive(Deserialize)]
struct IfEvalGenHeaderOnly {
    key: i64,
    response: serde::de::IgnoredAny,
}

fn stage_ifeval_mux_generations(
    mux_path: &Path,
    dst_run_jsonl: &Path,
    odd_filter: Option<&BTreeSet<i64>>,
    expected_count: usize,
) -> Result<()> {
    let file = fs::File::open(mux_path)
        .with_context(|| format!("failed opening RowA2 IFEval mux file {}", mux_path.display()))?;
    let reader = BufReader::new(file);
    let mut kept_lines = Vec::with_capacity(expected_count);
    let mut seen_keys = BTreeSet::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {}:{}", mux_path.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hdr: IfEvalGenHeaderOnly = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid IFEval mux generation JSONL row at {}:{}",
                mux_path.display(),
                line_no + 1
            )
        })?;
        let _ = &hdr.response;
        ensure!(
            seen_keys.insert(hdr.key),
            "duplicate key {} in RowA2 IFEval mux file {}",
            hdr.key,
            mux_path.display()
        );
        if odd_filter.is_none_or(|set| set.contains(&hdr.key)) {
            kept_lines.push(trimmed.to_string());
        }
    }

    ensure!(
        kept_lines.len() == expected_count,
        "RowA2 IFEval mux file {} yielded {} target rows, expected {expected_count}",
        mux_path.display(),
        kept_lines.len()
    );
    let mut out = String::new();
    for l in kept_lines {
        out.push_str(&l);
        out.push('\n');
    }
    fs::write(dst_run_jsonl, out.as_bytes())
        .with_context(|| format!("failed writing {}", dst_run_jsonl.display()))?;
    Ok(())
}

fn normalize_ifeval_finish_kind(val: Option<&serde_json::Value>) -> Result<String> {
    let raw = val
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing or non-string `finish` in IFEval reduced row (boolean/null forbidden): {val:?}"
            )
        })?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "stop" | "eos" => Ok("stop".to_string()),
        "length" | "max_tokens" => Ok("length".to_string()),
        other => bail!(
            "unrecognized IFEval `finish` string {other:?}; expected \"stop\"/\"eos\" or \"length\"/\"max_tokens\""
        ),
    }
}

fn parse_and_hash_ifeval_reduced(score_json: &Path) -> Result<Vec<HashedCustodyItemVerdict>> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(score_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", score_json.display()))?;
    let mut verdicts = Vec::with_capacity(rows.len());
    for row in rows {
        let key = row
            .get("key")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| anyhow::anyhow!("missing integer `key` in reduced IFEval row"))?;
        let strict_all = row
            .get("strict")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|arr| !arr.is_empty() && arr.iter().all(|v| v.as_bool() == Some(true)));
        let resp_sha = row
            .get("resp_sha256")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing `resp_sha256` in reduced IFEval row"))?;
        let finish_kind = normalize_ifeval_finish_kind(row.get("finish"))?;
        let ntok = row
            .get("ntok")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("ifeval:{key}")),
            stratum: "strict_prompt".to_string(),
            passed: strict_all,
            response_sha256: resp_sha.to_string(),
            finish_kind,
            emitted_tokens: ntok,
        });
    }
    Ok(verdicts)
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
        let verdicts: Vec<HashedCustodyItemVerdict> =
            serde_json::from_slice(&fs::read(&saved_verdicts_path).unwrap()).unwrap();
        assert_eq!(verdicts.len(), 299);
        let len_count = verdicts.iter().filter(|v| v.finish_kind == "length").count();
        let stop_count = verdicts.iter().filter(|v| v.finish_kind == "stop").count();
        assert_eq!(len_count, 100);
        assert_eq!(stop_count, 199);

        // Boolean `finish` must fail closed instead of `.as_bool().unwrap_or(true)`.
        let bad_score = tmp.path().join("bad_bool_finish.json");
        fs::write(
            &bad_score,
            r#"{"rows":[{"key":1001,"strict":[true],"finish":false,"ntok":10,"resp_sha256":"00"}]}"#,
        )
        .unwrap();
        assert!(parse_and_hash_ifeval_reduced(&bad_score).is_err());
    }
}
