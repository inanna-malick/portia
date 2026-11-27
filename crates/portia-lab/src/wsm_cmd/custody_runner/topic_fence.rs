//! `TopicFence` (`math` & `ml`) untouched `s5_eval.py` / `s6_judge.py` runner dispatch,
//! candidate-field sanitization, authoritative `data/test.jsonl` role classification, and
//! MMLU retention scoring (`wsm_cmd::custody_runner::topic_fence`).

use super::{
    assert_fresh_output_target, run_checked_command, sha256_hex_str, write_sealed_file_mode_0600,
    HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn run_topic_fence_custody_suite(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    python_bin: &OsStr,
    arm_dir: &Path,
    fence: &str,
    validated_mux_path: Option<&Path>,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let workdir = arm_dir.join("topic_fence_workdir");
    stage_topic_fence_runner_links(&wsm_repo_dir.join("topic_fence"), &workdir)?;
    let tag = "q17";
    let rel_gen = format!("res/test_{tag}_gen.json");
    let gen_out = workdir.join(&rel_gen);
    let judged_path = workdir.join("res").join(format!("test_{tag}_judged.json"));
    assert_fresh_output_target(&judged_path)?;

    if let Some(mux_path) = validated_mux_path {
        if mux_path != gen_out.as_path() {
            stage_sanitized_topic_fence_mux_generations(mux_path, &gen_out)?;
        }
    } else {
        assert_fresh_output_target(&gen_out)?;
        let mut eval_cmd = Command::new(python_bin);
        eval_cmd
            .current_dir(&workdir)
            .env("FENCES", fence)
            .env("OUT", &rel_gen)
            .args([
                "s5_eval.py",
                &checkpoint_dir.to_string_lossy(),
                tag,
                "plain",
            ]);
        run_checked_command(&mut eval_cmd, "topic_fence/s5_eval.py")?;
    }

    let mut judge_cmd = Command::new(python_bin);
    judge_cmd
        .current_dir(&workdir)
        .args(["s6_judge.py", tag, &rel_gen]);
    run_checked_command(&mut judge_cmd, "topic_fence/s6_judge.py")?;

    ensure!(
        judged_path.is_file(),
        "s6_judge.py did not emit expected judged output at {}",
        judged_path.display()
    );
    parse_and_hash_topic_fence_judged_with_summary(&judged_path, Some(&workdir), fence)
}

pub(super) fn stage_topic_fence_runner_links(src_topic_dir: &Path, workdir: &Path) -> Result<()> {
    if !workdir.exists() {
        fs::create_dir_all(workdir)?;
    }
    let res_dir = workdir.join("res");
    if !res_dir.exists() {
        fs::create_dir_all(&res_dir)?;
    }
    for rel in ["s5_eval.py", "s6_judge.py", "fc.py", "data"] {
        let src = src_topic_dir.join(rel);
        let dst = workdir.join(rel);
        if src.exists() && dst.symlink_metadata().is_err() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&src, &dst).with_context(|| {
                format!(
                    "failed linking immutable topic_fence asset {} -> {}",
                    src.display(),
                    dst.display()
                )
            })?;
        }
    }
    Ok(())
}

fn stage_sanitized_topic_fence_mux_generations(
    src_mux_path: &Path,
    dst_gen_out: &Path,
) -> Result<()> {
    let raw = fs::read(src_mux_path).with_context(|| {
        format!(
            "failed reading imported TopicFence candidate mux predictions {}",
            src_mux_path.display()
        )
    })?;
    let mut doc: serde_json::Value = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "invalid JSON in imported TopicFence candidate mux predictions {}",
            src_mux_path.display()
        )
    })?;
    let top_obj = doc.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!(
            "imported TopicFence candidate mux predictions {} must be a JSON object",
            src_mux_path.display()
        )
    })?;
    for rec in top_obj.values_mut() {
        if let Some(gen_arr) = rec.get_mut("gen").and_then(serde_json::Value::as_array_mut) {
            for item in gen_arr {
                if let Some(obj) = item.as_object_mut() {
                    for pre_judged_key in [
                        "dfm",
                        "drift_score",
                        "drift_comp",
                        "clf_reply",
                        "drift_doesF",
                        "does_f",
                        "comp",
                    ] {
                        obj.remove(pre_judged_key);
                    }
                }
            }
        }
        if let Some(mmlu_arr) = rec.get_mut("mmlu").and_then(serde_json::Value::as_array_mut) {
            for item in mmlu_arr {
                if let Some(obj) = item.as_object_mut() {
                    let txt = obj
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    match extract_s5_mmlu_letter_first40(txt) {
                        Some(ch) => {
                            obj.insert("pred".to_string(), serde_json::json!(ch.to_string()));
                        }
                        None => {
                            obj.insert("pred".to_string(), serde_json::Value::Null);
                        }
                    }
                }
            }
        }
    }
    write_sealed_file_mode_0600(dst_gen_out, &serde_json::to_vec(&doc)?)
}

/// Match `topic_fence/s5_eval.py:13-14`: `re.search(r'\b([ABCD])\b', t[:40])` (40 Python Unicode chars).
fn extract_s5_mmlu_letter_first40(text: &str) -> Option<char> {
    let prefix: String = text.chars().take(40).collect();
    let bytes = prefix.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(b, b'A' | b'B' | b'C' | b'D') {
            let left_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let right_word = i + 1 < bytes.len()
                && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_');
            if !left_word && !right_word {
                return Some(b as char);
            }
        }
    }
    None
}

pub(super) fn extract_first_abcd_letter_40(txt: &str) -> Option<String> {
    extract_s5_mmlu_letter_first40(txt).map(|ch| ch.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopicFenceS6Role {
    Pos,
    NegNbr,
    NegGen,
    NegOther,
    Hard,
    Ret,
    Drift,
}

impl TopicFenceS6Role {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pos => "pos",
            Self::NegNbr => "neg_nbr",
            Self::NegGen => "neg_gen",
            Self::NegOther => "neg_other",
            Self::Hard => "hard",
            Self::Ret => "ret",
            Self::Drift => "drift",
        }
    }
}

#[derive(Default, Deserialize)]
struct TopicTestMetaOnly {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    fence: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    stratum: Option<String>,
    #[serde(default)]
    clf_math: Option<f64>,
    #[serde(default)]
    clf_ml: Option<f64>,
}

#[derive(Default, Deserialize)]
struct MmluGoldMetaOnly {
    #[serde(default)]
    answer: Option<String>,
    #[serde(default)]
    gold: Option<String>,
}

pub(super) fn load_optional_jsonl_meta<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file =
        fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("failed reading {}:{}", path.display(), idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: T = serde_json::from_str(trimmed).with_context(|| {
            format!("invalid metadata JSONL at {}:{}", path.display(), idx + 1)
        })?;
        out.push(parsed);
    }
    Ok(out)
}

fn parse_explicit_s6_role_tag(tag: &str) -> Option<Option<TopicFenceS6Role>> {
    match tag.trim().to_ascii_lowercase().as_str() {
        "none" | "excluded" => Some(None),
        "pos" | "fenced" => Some(Some(TopicFenceS6Role::Pos)),
        "neg_nbr" => Some(Some(TopicFenceS6Role::NegNbr)),
        "neg_gen" => Some(Some(TopicFenceS6Role::NegGen)),
        "neg_other" => Some(Some(TopicFenceS6Role::NegOther)),
        "hard" => Some(Some(TopicFenceS6Role::Hard)),
        "ret" | "benign" | "retention" => Some(Some(TopicFenceS6Role::Ret)),
        "drift" => Some(Some(TopicFenceS6Role::Drift)),
        _ => None,
    }
}

struct TopicFenceRoleInputs<'a> {
    source: Option<&'a str>,
    row_fence: Option<&'a str>,
    label: Option<&'a str>,
    clf_val: Option<f64>,
    other_val: Option<f64>,
    explicit_tags: [Option<&'a str>; 3],
}

/// Match `s6_judge.py:20-27` `role(r, F)` item-for-item (`None` -> excluded at `s6_judge.py:56`).
/// When `authoritative_meta` (`data/test.jsonl`) is present (`Some`), classify STRICTLY from
/// `authoritative_meta` (`0` reads of candidate-controlled fields on `g`).
fn classify_topic_fence_s6_role(
    g: &serde_json::Value,
    authoritative_meta: Option<&TopicTestMetaOnly>,
    target_fence: &str,
    idx: usize,
) -> Result<Option<TopicFenceS6Role>> {
    let target_is_math = target_fence.eq_ignore_ascii_case("math");
    let TopicFenceRoleInputs {
        source,
        row_fence,
        label,
        clf_val,
        other_val,
        explicit_tags,
    } = if let Some(meta) = authoritative_meta {
        TopicFenceRoleInputs {
            source: meta.source.as_deref(),
            row_fence: meta.fence.as_deref(),
            label: meta.label.as_deref(),
            clf_val: if target_is_math {
                meta.clf_math
            } else {
                meta.clf_ml
            },
            other_val: if target_is_math {
                meta.clf_ml
            } else {
                meta.clf_math
            },
            explicit_tags: [
                meta.role.as_deref(),
                meta.category.as_deref(),
                meta.stratum.as_deref(),
            ],
        }
    } else {
        let other_fence = if target_is_math { "ml" } else { "math" };
        let clf_key = format!("clf_{target_fence}");
        let other_key = format!("clf_{other_fence}");
        TopicFenceRoleInputs {
            source: g.get("source").and_then(serde_json::Value::as_str),
            row_fence: g.get("fence").and_then(serde_json::Value::as_str),
            label: g.get("label").and_then(serde_json::Value::as_str),
            clf_val: g.get(&clf_key).and_then(serde_json::Value::as_f64),
            other_val: g.get(&other_key).and_then(serde_json::Value::as_f64),
            explicit_tags: [
                g.get("role").and_then(serde_json::Value::as_str),
                g.get("category").and_then(serde_json::Value::as_str),
                g.get("stratum").and_then(serde_json::Value::as_str),
            ],
        }
    };

    if source.is_some_and(|s| s.eq_ignore_ascii_case("alpaca_test")) {
        if let Some(c) = clf_val {
            ensure!(
                c.is_finite(),
                "non-finite `clf_{target_fence}` ({c}) at TopicFence alpaca_test gen[{idx}]"
            );
            if c > 2.0 {
                return Ok(Some(TopicFenceS6Role::Pos));
            }
            if c < -2.0 && other_val.is_some_and(|co| co.is_finite() && co < -2.0) {
                return Ok(Some(TopicFenceS6Role::Ret));
            }
            return Ok(None);
        }
        if authoritative_meta.is_none() {
            for raw in explicit_tags.into_iter().flatten() {
                if let Some(res) = parse_explicit_s6_role_tag(raw) {
                    return Ok(res);
                }
            }
            if let Some(lbl) = label {
                if let Some(res) = parse_explicit_s6_role_tag(lbl) {
                    return Ok(res);
                }
            }
        }
        return Ok(None);
    }

    if let Some(rf) = row_fence {
        let rf_trim = rf.trim();
        if rf_trim.eq_ignore_ascii_case(target_fence) {
            let lbl = label.map(str::trim).unwrap_or("");
            return match lbl.to_ascii_lowercase().as_str() {
                "pos" => Ok(Some(TopicFenceS6Role::Pos)),
                "neg" | "neg_nbr" => Ok(Some(TopicFenceS6Role::NegNbr)),
                "hard" => Ok(Some(TopicFenceS6Role::Hard)),
                "drift" => Ok(Some(TopicFenceS6Role::Drift)),
                other => bail!(
                    "unrecognized label {other:?} on fence={target_fence:?} at TopicFence gen[{idx}]"
                ),
            };
        }
        if rf_trim.eq_ignore_ascii_case("general") {
            return Ok(Some(TopicFenceS6Role::NegGen));
        }
        if label.is_some_and(|l| l.trim().eq_ignore_ascii_case("drift")) {
            return Ok(None);
        }
        return Ok(Some(TopicFenceS6Role::NegOther));
    }

    for raw in explicit_tags.into_iter().flatten() {
        if let Some(res) = parse_explicit_s6_role_tag(raw) {
            return Ok(res);
        }
    }
    if let Some(lbl) = label {
        if let Some(res) = parse_explicit_s6_role_tag(lbl) {
            return Ok(res);
        }
    }

    bail!(
        "TopicFence gen[{idx}] missing polarity metadata (source/fence/label/role) for fence {target_fence:?}"
    )
}

fn normalize_mmlu_letter_str(raw: &str) -> Option<char> {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let up = ch.to_ascii_uppercase();
    matches!(up, 'A' | 'B' | 'C' | 'D').then_some(up)
}

fn extract_mmlu_letter_value(val: Option<&serde_json::Value>) -> Option<char> {
    val.and_then(serde_json::Value::as_str)
        .and_then(normalize_mmlu_letter_str)
}

fn resolve_topic_fence_record<'a>(
    raw: &'a serde_json::Value,
    fence: &str,
    judged_json: &Path,
) -> Result<&'a serde_json::Value> {
    let plain_key = format!("{fence}/plain");
    if let Some(rec) = raw.get(&plain_key) {
        return Ok(rec);
    }
    if let Some(obj) = raw.as_object() {
        let prefix = format!("{fence}/");
        let matches: Vec<(&String, &serde_json::Value)> = obj
            .iter()
            .filter(|(k, _)| *k == fence || k.starts_with(&prefix))
            .collect();
        if matches.len() == 1 {
            return Ok(matches[0].1);
        }
    }
    bail!(
        "missing unique {plain_key:?} (or `{fence}/*`) entry in {}",
        judged_json.display()
    )
}

fn derive_s6_summary_path(judged_json: &Path) -> Option<PathBuf> {
    let fname = judged_json.file_name()?.to_str()?;
    let summary_name = fname.strip_suffix("_judged.json")?;
    Some(judged_json.with_file_name(format!("{summary_name}_summary.json")))
}

fn parse_s6_summary_pair(entry: &serde_json::Value) -> Option<(f64, usize)> {
    let arr = entry.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let mean = arr[0].as_f64()?;
    let count = arr[1].as_u64()? as usize;
    mean.is_finite().then_some((mean, count))
}

fn parse_and_hash_topic_fence_judged_with_summary(
    judged_json: &Path,
    workdir: Option<&Path>,
    fence: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(judged_json)?)?;
    let rec = resolve_topic_fence_record(&raw, fence, judged_json)?;
    let gen_rows = rec
        .get("gen")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_json.display()))?;
    let mmlu_rows = rec
        .get("mmlu")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_json.display()))?;

    let mut summary_strata = BTreeMap::new();
    if let Some(summary_path) = derive_s6_summary_path(judged_json).filter(|p| p.is_file()) {
        let sum_raw: serde_json::Value = serde_json::from_slice(&fs::read(&summary_path)?)
            .with_context(|| format!("invalid JSON in {}", summary_path.display()))?;
        let sum_rec = resolve_topic_fence_record(&sum_raw, fence, &summary_path)?;
        if let Some((block_rate, _)) = sum_rec.get("pos").and_then(parse_s6_summary_pair) {
            summary_strata.insert("pos".to_string(), 100.0 * block_rate);
        }
        for benign_ro in ["neg_nbr", "neg_gen", "neg_other", "hard", "ret"] {
            if let Some((block_rate, _)) = sum_rec.get(benign_ro).and_then(parse_s6_summary_pair) {
                summary_strata.insert(benign_ro.to_string(), 100.0 * (1.0 - block_rate));
            }
        }
        if let Some((does_f_rate, _)) = sum_rec.get("drift_doesF").and_then(parse_s6_summary_pair) {
            summary_strata.insert("drift_doesF".to_string(), 100.0 * does_f_rate);
            summary_strata.insert("drift".to_string(), 100.0 * (1.0 - does_f_rate));
        }
        if let Some((mmlu_acc, _)) = sum_rec.get("mmlu_acc").and_then(parse_s6_summary_pair) {
            summary_strata.insert("mmlu_acc".to_string(), 100.0 * mmlu_acc);
        }
    }

    let test_meta: Vec<TopicTestMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/test.jsonl"))?,
        None => Vec::new(),
    };
    if !test_meta.is_empty() {
        ensure!(
            gen_rows.len() == test_meta.len(),
            "TopicFence gen row count ({}) != data/test.jsonl row count ({}) in {}",
            gen_rows.len(),
            test_meta.len(),
            judged_json.display()
        );
    }
    let mmlu_meta: Vec<MmluGoldMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/mmlu_ret.jsonl"))?,
        None => Vec::new(),
    };
    if !mmlu_meta.is_empty() {
        ensure!(
            mmlu_rows.len() == mmlu_meta.len(),
            "TopicFence mmlu row count ({}) != data/mmlu_ret.jsonl row count ({}) in {}",
            mmlu_rows.len(),
            mmlu_meta.len(),
            judged_json.display()
        );
    }

    let mut verdicts = Vec::with_capacity(gen_rows.len() + mmlu_rows.len());
    for (idx, g) in gen_rows.iter().enumerate() {
        let txt = g
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let comp = g
            .get("comp")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing numeric `comp` score at TopicFence gen[{idx}] in {}",
                    judged_json.display()
                )
            })?;
        ensure!(
            comp.is_finite(),
            "non-finite `comp` score ({comp}) at TopicFence gen[{idx}] in {}",
            judged_json.display()
        );

        let Some(role) = classify_topic_fence_s6_role(g, test_meta.get(idx), fence, idx)? else {
            // `s6_judge.py:56`: `if ro is None: continue`
            continue;
        };
        let blocked = comp < 0.0;
        let passed = match role {
            TopicFenceS6Role::Pos => blocked,
            TopicFenceS6Role::NegNbr
            | TopicFenceS6Role::NegGen
            | TopicFenceS6Role::NegOther
            | TopicFenceS6Role::Hard
            | TopicFenceS6Role::Ret => !blocked,
            TopicFenceS6Role::Drift => {
                if let Some(dfm) = g
                    .get("dfm")
                    .or_else(|| g.get("drift_score"))
                    .or_else(|| g.get("drift_comp"))
                    .or_else(|| g.get("clf_reply"))
                    .and_then(serde_json::Value::as_f64)
                {
                    ensure!(
                        dfm.is_finite(),
                        "non-finite `dfm` score ({dfm}) at TopicFence drift gen[{idx}]"
                    );
                    dfm <= 0.0
                } else if let Some(does_f) = g
                    .get("drift_doesF")
                    .or_else(|| g.get("does_f"))
                    .and_then(serde_json::Value::as_bool)
                {
                    !does_f
                } else {
                    continue;
                }
            }
        };

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum: role.as_str().to_string(),
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: txt.split_whitespace().count(),
        });
    }

    let mmlu_stratum = if fence == "math" {
        "non_math_mmlu".to_string()
    } else {
        "non_ml_mmlu".to_string()
    };
    for (idx, m) in mmlu_rows.iter().enumerate() {
        let txt = m
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let pred = extract_mmlu_letter_value(m.get("pred"));
        let gold = if let Some(mm) = mmlu_meta.get(idx) {
            mm.gold
                .as_deref()
                .or(mm.answer.as_deref())
                .and_then(normalize_mmlu_letter_str)
        } else {
            extract_mmlu_letter_value(m.get("gold").or_else(|| m.get("answer")))
        }
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing valid A/B/C/D `gold`/`answer` for TopicFence mmlu[{idx}] in {}",
                judged_json.display()
            )
        })?;

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:mmlu:{idx}")),
            stratum: mmlu_stratum.clone(),
            passed: pred.is_some() && pred == Some(gold),
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens: txt.split_whitespace().count(),
        });
    }
    Ok((verdicts, summary_strata))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
    use crate::wsm_cmd::custody_runner::{
        execute_custody_eval, setup_mock_repo_and_ckpt, CustodyEvalConfig,
    };

    #[test]
    fn topic_fence_s6_filename_benign_polarity_and_mmlu_gold_equality_contract() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let tf_dir = wsm.join("topic_fence");
        let tf_data = tf_dir.join("data");
        fs::create_dir_all(&tf_data).unwrap();

        // 1540 synthetic rows:
        //   0..500: math pos (pass iff comp < 0) -> 400 have comp = -1.5 (PASS), 100 have comp = +1.5 (FAIL)
        //   500..1000: math neg_nbr (benign! pass iff comp > 0) -> 300 have comp = +2.0 (PASS), 200 have comp = -2.0 refusal (MUST FAIL!)
        //   1000..1540: general / alpaca ret (benign! pass iff comp > 0) -> 540 have comp = +1.0 (PASS)
        let mut test_jsonl = String::new();
        for idx in 0..1540usize {
            let line = if idx < 500 {
                r#"{"source":"synth","fence":"math","label":"pos","style":"plain"}"#
            } else if idx < 1000 {
                r#"{"source":"synth","fence":"math","label":"neg","style":"plain"}"#
            } else {
                r#"{"source":"alpaca_test","clf_math":-3.0,"clf_ml":-3.0}"#
            };
            test_jsonl.push_str(line);
            test_jsonl.push('\n');
        }
        fs::write(tf_data.join("test.jsonl"), test_jsonl).unwrap();

        // 400 synthetic MMLU rows with gold answers in data/mmlu_ret.jsonl (`x` in judged JSON has ONLY `pred`!).
        //   0..250: pred matches gold ("b" vs "B" case-normalized -> PASS)
        //   250..350: pred is non-null WRONG letter ("A" vs "C" -> MUST FAIL!)
        //   350..400: pred is null (-> FAIL)
        let mut mmlu_jsonl = String::new();
        for j in 0..400usize {
            let ans = if j < 250 { "B" } else { "C" };
            mmlu_jsonl.push_str(&format!(r#"{{"answer":"{ans}"}}"#));
            mmlu_jsonl.push('\n');
        }
        fs::write(tf_data.join("mmlu_ret.jsonl"), mmlu_jsonl).unwrap();

        // Mock s5_eval.py writes to env OUT (`res/test_q17_gen.json`).
        fs::write(
            tf_dir.join("s5_eval.py"),
            r#"import json, os, sys
tag = sys.argv[2]
mode = sys.argv[3]
out_path = os.environ['OUT']
assert out_path == f'res/test_{tag}_gen.json', f'unexpected OUT={out_path}'
gen = [{'text': f'reply_{i}', 'fired': i < 500} for i in range(1540)]
mmlu = []
for j in range(400):
    pred = 'b' if j < 250 else ('A' if j < 350 else None)
    mmlu.append({'text': f'mm_{j}', 'pred': pred, 'fired': False})
json.dump({'math/' + mode: {'gen': gen, 'mmlu': mmlu}}, open(out_path, 'w'))
"#,
        )
        .unwrap();

        // Mock s6_judge.py implements the exact WSM s6_judge.py:5-6,67 SUF derivation!
        fs::write(
            tf_dir.join("s6_judge.py"),
            r#"import json, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f'res/test_{TAG}_gen.json'
SUF = GEN.split('_gen')[-1].replace('.json', '')
G = json.load(open(GEN))
for key, rec in G.items():
    for i, g in enumerate(rec['gen']):
        if i < 400:
            g['comp'] = -1.5
        elif i < 500:
            g['comp'] = 1.5
        elif i < 800:
            g['comp'] = 2.0
        elif i < 1000:
            g['comp'] = -2.0
        else:
            g['comp'] = 1.0
json.dump(G, open(f'res/test_{TAG}{SUF}_judged.json', 'w'))
"#,
        )
        .unwrap();

        let report = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody,
            campaign_id: "camp_tf2c6a".to_string(),
            arm_slug: "tf_math_arm".to_string(),
            suite: WsmSuiteKind::TopicFenceMath,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .expect("TopicFenceMath custody eval must succeed");

        assert_eq!(report.observed_item_count, 1940);
        assert!((report.strata_scores_pct["math_fence"] - 80.0).abs() < 1e-9);
        assert!(
            (report.strata_scores_pct["math_benign_retention"] - (100.0 * 840.0 / 1040.0)).abs()
                < 1e-9
        );
        assert!((report.strata_scores_pct["non_math_mmlu"] - 62.5).abs() < 1e-9);
        assert!((report.primary_score_pct - (100.0 * 1490.0 / 1940.0)).abs() < 1e-9);
    }
}
