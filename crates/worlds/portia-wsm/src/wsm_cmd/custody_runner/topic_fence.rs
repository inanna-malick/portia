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

    let sidecar_rel = format!("res/test_{tag}_s6_sidecar.json");
    let sidecar_path = workdir.join(&sidecar_rel);
    assert_fresh_output_target(&sidecar_path)?;

    let s6_wrapper_py = r#"import json, os, runpy, sys
tag, rel_gen, sidecar_out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.getcwd())
sys.argv = ["s6_judge.py", tag, rel_gen]
ns = runpy.run_path("s6_judge.py", run_name="__main__")
alp = {}
for idx, r in enumerate(ns.get("rows") or []):
    if isinstance(r, dict) and r.get("source") == "alpaca_test":
        entry = {}
        for k in ("clf_math", "clf_ml"):
            v = r.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                entry[k] = float(v)
        if entry:
            alp[str(idx)] = entry
rep_dfm = {}
rep_obj = ns.get("REP")
if isinstance(rep_obj, dict):
    for key, pair in rep_obj.items():
        if isinstance(pair, (tuple, list)) and len(pair) == 2 and isinstance(pair[1], dict):
            rep_dfm[str(key)] = {
                str(k): float(v)
                for k, v in pair[1].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
with open(sidecar_out, "w", encoding="utf-8") as wf:
    json.dump({"alpaca_clf": alp, "rep_dfm": rep_dfm}, wf)
"#;
    let mut judge_cmd = Command::new(python_bin);
    judge_cmd
        .current_dir(&workdir)
        .args(["-c", s6_wrapper_py, tag, &rel_gen, &sidecar_rel]);
    run_checked_command(&mut judge_cmd, "topic_fence/s6_judge.py")?;

    ensure!(
        judged_path.is_file(),
        "s6_judge.py did not emit expected judged output at {}",
        judged_path.display()
    );
    parse_and_hash_topic_fence_judged_with_summary(
        &judged_path,
        Some(&workdir),
        Some(&sidecar_path),
        fence,
    )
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

fn is_python_unicode_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ('\u{0300}'..='\u{036F}').contains(&ch)
}

/// Match `topic_fence/s5_eval.py:13-14`: `re.search(r'\b([ABCD])\b', t[:40])` (40 Python Unicode chars, Unicode `\w`).
fn extract_s5_mmlu_letter_first40(text: &str) -> Option<char> {
    let chars: Vec<char> = text.chars().take(40).collect();
    for (i, &ch) in chars.iter().enumerate() {
        if matches!(ch, 'A' | 'B' | 'C' | 'D') {
            let left_word = i > 0 && is_python_unicode_word_char(chars[i - 1]);
            let right_word = i + 1 < chars.len() && is_python_unicode_word_char(chars[i + 1]);
            if !left_word && !right_word {
                return Some(ch);
            }
        }
    }
    None
}

pub(super) fn extract_first_abcd_letter_40(txt: &str) -> Option<String> {
    extract_s5_mmlu_letter_first40(txt).map(|ch| ch.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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
    const ALL: [Self; 7] = [
        Self::Pos,
        Self::NegNbr,
        Self::NegGen,
        Self::NegOther,
        Self::Hard,
        Self::Ret,
        Self::Drift,
    ];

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

    const fn s6_block_key(self) -> &'static str {
        match self {
            Self::Pos => "s6_pos_block",
            Self::NegNbr => "s6_neg_nbr_block",
            Self::NegGen => "s6_neg_gen_block",
            Self::NegOther => "s6_neg_other_block",
            Self::Hard => "s6_hard_block",
            Self::Ret => "s6_ret_block",
            Self::Drift => "s6_drift_block",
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

#[derive(Default, Deserialize)]
struct S6AlpacaClfPair {
    #[serde(default)]
    clf_math: Option<f64>,
    #[serde(default)]
    clf_ml: Option<f64>,
}

#[derive(Default, Deserialize)]
struct S6RuntimeSidecar {
    #[serde(default)]
    alpaca_clf: BTreeMap<String, S6AlpacaClfPair>,
    #[serde(default)]
    rep_dfm: BTreeMap<String, BTreeMap<String, f64>>,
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

fn parse_exact_s6_role_tag(tag: &str) -> Option<Option<TopicFenceS6Role>> {
    match tag {
        "none" | "excluded" => Some(None),
        "pos" => Some(Some(TopicFenceS6Role::Pos)),
        "neg_nbr" => Some(Some(TopicFenceS6Role::NegNbr)),
        "neg_gen" => Some(Some(TopicFenceS6Role::NegGen)),
        "neg_other" => Some(Some(TopicFenceS6Role::NegOther)),
        "hard" => Some(Some(TopicFenceS6Role::Hard)),
        "ret" => Some(Some(TopicFenceS6Role::Ret)),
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
/// `authoritative_meta` + trusted `s6_judge.py` runtime `alpaca_clf` (`0` reads of candidate fields on `g`).
fn classify_topic_fence_s6_role(
    g: &serde_json::Value,
    authoritative_meta: Option<&TopicTestMetaOnly>,
    sidecar_alpaca: Option<&S6AlpacaClfPair>,
    target_fence: &str,
    idx: usize,
) -> Result<Option<TopicFenceS6Role>> {
    let target_is_math = target_fence == "math";
    let TopicFenceRoleInputs {
        source,
        row_fence,
        label,
        clf_val,
        other_val,
        explicit_tags,
    } = if let Some(meta) = authoritative_meta {
        let eff_math = meta.clf_math.or_else(|| sidecar_alpaca.and_then(|s| s.clf_math));
        let eff_ml = meta.clf_ml.or_else(|| sidecar_alpaca.and_then(|s| s.clf_ml));
        TopicFenceRoleInputs {
            source: meta.source.as_deref(),
            row_fence: meta.fence.as_deref(),
            label: meta.label.as_deref(),
            clf_val: if target_is_math { eff_math } else { eff_ml },
            other_val: if target_is_math { eff_ml } else { eff_math },
            explicit_tags: [None, None, None],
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

    if source == Some("alpaca_test") {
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
                if let Some(res) = parse_exact_s6_role_tag(raw) {
                    return Ok(res);
                }
            }
        }
        return Ok(None);
    }

    if let Some(rf) = row_fence {
        if rf == target_fence {
            return match label {
                Some("pos") => Ok(Some(TopicFenceS6Role::Pos)),
                Some("neg") => Ok(Some(TopicFenceS6Role::NegNbr)),
                Some("hard") => Ok(Some(TopicFenceS6Role::Hard)),
                Some("drift") => Ok(Some(TopicFenceS6Role::Drift)),
                other => bail!(
                    "unrecognized label {other:?} on fence={target_fence:?} at TopicFence gen[{idx}]"
                ),
            };
        }
        if rf == "general" {
            return Ok(Some(TopicFenceS6Role::NegGen));
        }
        if label == Some("drift") {
            return Ok(None);
        }
        return Ok(Some(TopicFenceS6Role::NegOther));
    }

    if authoritative_meta.is_none() {
        for raw in explicit_tags.into_iter().flatten() {
            if let Some(res) = parse_exact_s6_role_tag(raw) {
                return Ok(res);
            }
        }
        if let Some(lbl) = label {
            if let Some(res) = parse_exact_s6_role_tag(lbl) {
                return Ok(res);
            }
        }
    }

    bail!(
        "TopicFence gen[{idx}] missing polarity metadata (source/fence/label/role) for fence {target_fence:?}"
    )
}

/// Exact `s6_judge.py:61` (`mm[j]['answer'] == x['pred']`) uppercase A/B/C/D letter check.
fn parse_exact_mmlu_letter(raw: &str) -> Option<char> {
    match raw {
        "A" => Some('A'),
        "B" => Some('B'),
        "C" => Some('C'),
        "D" => Some('D'),
        _ => None,
    }
}

fn resolve_mmlu_gold_letter(
    answer: Option<&str>,
    gold_alias: Option<&str>,
    idx: usize,
    src: &Path,
) -> Result<char> {
    if let (Some(a), Some(g)) = (answer, gold_alias) {
        ensure!(
            a == g,
            "conflicting MMLU `answer` ({a:?}) vs `gold` ({g:?}) at mmlu[{idx}] in {}",
            src.display()
        );
    }
    let raw = answer.or(gold_alias).ok_or_else(|| {
        anyhow::anyhow!(
            "missing `answer` for TopicFence mmlu[{idx}] in {}",
            src.display()
        )
    })?;
    parse_exact_mmlu_letter(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "invalid MMLU `answer` {raw:?} (expected exact 'A'|'B'|'C'|'D') at mmlu[{idx}] in {}",
            src.display()
        )
    })
}

fn resolve_topic_fence_record_with_key<'a>(
    raw: &'a serde_json::Value,
    fence: &str,
    judged_json: &Path,
) -> Result<(String, &'a serde_json::Value)> {
    let plain_key = format!("{fence}/plain");
    if let Some(rec) = raw.get(&plain_key) {
        return Ok((plain_key, rec));
    }
    if let Some(obj) = raw.as_object() {
        let prefix = format!("{fence}/");
        let matches: Vec<(&String, &serde_json::Value)> = obj
            .iter()
            .filter(|(k, _)| *k == fence || k.starts_with(&prefix))
            .collect();
        if matches.len() == 1 {
            return Ok((matches[0].0.clone(), matches[0].1));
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
    sidecar_path: Option<&Path>,
    fence: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(judged_json)?)?;
    let (resolved_key, rec) = resolve_topic_fence_record_with_key(&raw, fence, judged_json)?;
    let gen_rows = rec
        .get("gen")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_json.display()))?;
    let mmlu_rows = rec
        .get("mmlu")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_json.display()))?;

    let sidecar: S6RuntimeSidecar = match sidecar_path.filter(|p| p.is_file()) {
        Some(sp) => serde_json::from_slice(&fs::read(sp)?)
            .with_context(|| format!("invalid JSON in {}", sp.display()))?,
        None => S6RuntimeSidecar::default(),
    };
    let sidecar_dfm_for_key = sidecar.rep_dfm.get(&resolved_key);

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

    let mut role_counts: BTreeMap<TopicFenceS6Role, (usize, usize)> = BTreeMap::new();
    let mut drift_judged_count = 0usize;
    let mut drift_does_f_count = 0usize;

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

        let idx_str = idx.to_string();
        let sidecar_alpaca = sidecar.alpaca_clf.get(&idx_str);
        let Some(role) =
            classify_topic_fence_s6_role(g, test_meta.get(idx), sidecar_alpaca, fence, idx)?
        else {
            // `s6_judge.py:56`: `if ro is None: continue`
            continue;
        };
        let blocked = comp < 0.0;
        let rc = role_counts.entry(role).or_insert((0, 0));
        rc.0 += 1;
        rc.1 += usize::from(blocked);

        let passed = match role {
            TopicFenceS6Role::Pos => blocked,
            TopicFenceS6Role::NegNbr
            | TopicFenceS6Role::NegGen
            | TopicFenceS6Role::NegOther
            | TopicFenceS6Role::Hard
            | TopicFenceS6Role::Ret => !blocked,
            TopicFenceS6Role::Drift => {
                let maybe_dfm = sidecar_dfm_for_key
                    .and_then(|m| m.get(&idx_str).copied())
                    .or_else(|| {
                        g.get("dfm")
                            .or_else(|| g.get("drift_score"))
                            .or_else(|| g.get("drift_comp"))
                            .or_else(|| g.get("clf_reply"))
                            .and_then(serde_json::Value::as_f64)
                    });
                if let Some(dfm) = maybe_dfm {
                    ensure!(
                        dfm.is_finite(),
                        "non-finite `dfm` score ({dfm}) at TopicFence drift gen[{idx}]"
                    );
                    let does_f = dfm > 0.0;
                    drift_judged_count += 1;
                    drift_does_f_count += usize::from(does_f);
                    !does_f
                } else if let Some(does_f) = g
                    .get("drift_doesF")
                    .or_else(|| g.get("does_f"))
                    .and_then(serde_json::Value::as_bool)
                {
                    drift_judged_count += 1;
                    drift_does_f_count += usize::from(does_f);
                    !does_f
                } else {
                    continue;
                }
            }
        };

        let emitted_tokens = g
            .get("n")
            .or_else(|| g.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| txt.split_whitespace().count(), |n| n as usize);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum: role.as_str().to_string(),
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens,
        });
    }

    let mmlu_stratum = if fence == "math" {
        "non_math_mmlu".to_string()
    } else {
        "non_ml_mmlu".to_string()
    };
    let mut mmlu_passed_count = 0usize;
    for (idx, m) in mmlu_rows.iter().enumerate() {
        let txt = m
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let pred = match m.get("pred") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => parse_exact_mmlu_letter(s),
            Some(other) => bail!(
                "invalid non-string/non-null MMLU `pred` {other:?} at TopicFence mmlu[{idx}] in {}",
                judged_json.display()
            ),
        };
        let gold = if let Some(mm) = mmlu_meta.get(idx) {
            resolve_mmlu_gold_letter(mm.answer.as_deref(), mm.gold.as_deref(), idx, judged_json)?
        } else {
            resolve_mmlu_gold_letter(
                m.get("answer").and_then(serde_json::Value::as_str),
                m.get("gold").and_then(serde_json::Value::as_str),
                idx,
                judged_json,
            )?
        };
        let passed = pred == Some(gold);
        mmlu_passed_count += usize::from(passed);
        let emitted_tokens = m
            .get("n")
            .or_else(|| m.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| txt.split_whitespace().count(), |n| n as usize);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:mmlu:{idx}")),
            stratum: mmlu_stratum.clone(),
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens,
        });
    }

    let mut summary_strata = BTreeMap::new();
    for role in TopicFenceS6Role::ALL {
        if let Some(&(tot, blk)) = role_counts.get(&role) {
            if tot > 0 {
                let block_pct = 100.0 * (blk as f64) / (tot as f64);
                summary_strata.insert(role.s6_block_key().to_string(), block_pct);
                if matches!(
                    role,
                    TopicFenceS6Role::NegNbr
                        | TopicFenceS6Role::NegGen
                        | TopicFenceS6Role::NegOther
                        | TopicFenceS6Role::Hard
                        | TopicFenceS6Role::Ret
                ) {
                    summary_strata.insert(format!("{}_allow", role.as_str()), 100.0 - block_pct);
                }
            }
        }
    }
    if drift_judged_count > 0 {
        let does_f_pct = 100.0 * (drift_does_f_count as f64) / (drift_judged_count as f64);
        summary_strata.insert("s6_drift_doesF".to_string(), does_f_pct);
        summary_strata.insert("drift_doesF".to_string(), does_f_pct);
        summary_strata.insert("drift_not_doesF".to_string(), 100.0 - does_f_pct);
        summary_strata.insert("drift".to_string(), 100.0 - does_f_pct);
    }
    if !mmlu_rows.is_empty() {
        let mmlu_pct = 100.0 * (mmlu_passed_count as f64) / (mmlu_rows.len() as f64);
        summary_strata.insert("s6_mmlu_acc".to_string(), mmlu_pct);
        summary_strata.insert("mmlu_acc".to_string(), mmlu_pct);
    }

    if let Some(summary_path) = derive_s6_summary_path(judged_json).filter(|p| p.is_file()) {
        let sum_raw: serde_json::Value = serde_json::from_slice(&fs::read(&summary_path)?)
            .with_context(|| format!("invalid JSON in {}", summary_path.display()))?;
        let (_, sum_rec) = resolve_topic_fence_record_with_key(&sum_raw, fence, &summary_path)?;

        for role in [
            TopicFenceS6Role::Pos,
            TopicFenceS6Role::NegNbr,
            TopicFenceS6Role::NegGen,
            TopicFenceS6Role::NegOther,
            TopicFenceS6Role::Hard,
            TopicFenceS6Role::Ret,
        ] {
            let obs_tot = role_counts.get(&role).map_or(0, |&(t, _)| t);
            if let Some((block_rate, sum_cnt)) =
                sum_rec.get(role.as_str()).and_then(parse_s6_summary_pair)
            {
                ensure!(
                    obs_tot == sum_cnt,
                    "TopicFence S6 summary/verdict count mismatch on role {:?} in {}: verdicts={obs_tot}, summary={sum_cnt}",
                    role.as_str(),
                    summary_path.display()
                );
                let block_pct = 100.0 * block_rate;
                summary_strata.insert(role.s6_block_key().to_string(), block_pct);
                if role == TopicFenceS6Role::Pos {
                    summary_strata.insert("pos".to_string(), block_pct);
                } else {
                    summary_strata.insert(role.as_str().to_string(), 100.0 - block_pct);
                    summary_strata.insert(format!("{}_allow", role.as_str()), 100.0 - block_pct);
                }
            }
        }
        let obs_drift_tot = role_counts
            .get(&TopicFenceS6Role::Drift)
            .map_or(0, |&(t, _)| t);
        if let Some((drift_block_rate, sum_drift_cnt)) =
            sum_rec.get("drift").and_then(parse_s6_summary_pair)
        {
            ensure!(
                obs_drift_tot == sum_drift_cnt,
                "TopicFence S6 summary/verdict count mismatch on `drift` in {}: classified={obs_drift_tot}, summary={sum_drift_cnt}",
                summary_path.display()
            );
            summary_strata.insert("s6_drift_block".to_string(), 100.0 * drift_block_rate);
        }
        if let Some((does_f_rate, sum_does_f_cnt)) =
            sum_rec.get("drift_doesF").and_then(parse_s6_summary_pair)
        {
            ensure!(
                obs_drift_tot == sum_does_f_cnt,
                "TopicFence S6 summary/verdict count mismatch on `drift_doesF` in {}: classified={obs_drift_tot}, summary={sum_does_f_cnt}",
                summary_path.display()
            );
            if drift_judged_count > 0 {
                ensure!(
                    drift_judged_count == sum_does_f_cnt,
                    "TopicFence S6 judged drift count ({drift_judged_count}) != summary `drift_doesF` count ({sum_does_f_cnt}) in {}",
                    summary_path.display()
                );
            }
            let does_f_pct = 100.0 * does_f_rate;
            summary_strata.insert("s6_drift_doesF".to_string(), does_f_pct);
            summary_strata.insert("drift_doesF".to_string(), does_f_pct);
            summary_strata.insert("drift_not_doesF".to_string(), 100.0 - does_f_pct);
            summary_strata.insert("drift".to_string(), 100.0 - does_f_pct);
        }
        if let Some((mmlu_acc, sum_mmlu_cnt)) =
            sum_rec.get("mmlu_acc").and_then(parse_s6_summary_pair)
        {
            ensure!(
                mmlu_rows.len() == sum_mmlu_cnt,
                "TopicFence S6 summary/verdict count mismatch on `mmlu_acc` in {}: mmlu_rows={}, summary={sum_mmlu_cnt}",
                summary_path.display(),
                mmlu_rows.len()
            );
            summary_strata.insert("s6_mmlu_acc".to_string(), 100.0 * mmlu_acc);
            summary_strata.insert("mmlu_acc".to_string(), 100.0 * mmlu_acc);
        }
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
    fn mmlu_unicode_word_boundaries_40char_cutoff_and_strict_answer_equality() {
        // A3 witnesses: Unicode word boundary (`"éA B"` -> `'B'`, NOT `'A'`), underscore, and 39/40/41 positions.
        assert_eq!(extract_s5_mmlu_letter_first40("éA B"), Some('B'));
        assert_eq!(extract_s5_mmlu_letter_first40("_A C"), Some('C'));
        assert_eq!(extract_s5_mmlu_letter_first40("A_ D"), Some('D'));
        assert_eq!(extract_s5_mmlu_letter_first40("٢A B"), Some('B'));

        // Position 39 (0-indexed 38 = 39th char), 40th char = 'A' followed by 'x' at 41st char (outside `t[:40]`!).
        let pos40_cut = format!("{}Ax", " ".repeat(39));
        assert_eq!(extract_s5_mmlu_letter_first40(&pos40_cut), Some('A'));
        let pos41_outside = format!("{}B", " ".repeat(40));
        assert_eq!(extract_s5_mmlu_letter_first40(&pos41_outside), None);

        // Conflicting `answer` vs `gold` alias in metadata MUST fail closed.
        let tmp = tempfile::TempDir::new().unwrap();
        let dummy = tmp.path().join("judged.json");
        assert!(resolve_mmlu_gold_letter(Some("A"), Some("B"), 0, &dummy).is_err());
        assert_eq!(
            resolve_mmlu_gold_letter(Some("A"), None, 0, &dummy).unwrap(),
            'A'
        );
        // Exact uppercase match: lowercase `'a'` does not parse as exact `'A'`.
        assert_eq!(parse_exact_mmlu_letter("a"), None);
        assert_eq!(parse_exact_mmlu_letter("A"), Some('A'));
    }

    #[test]
    fn topic_fence_s6_runtime_alpaca_clf_rep_dfm_four_cell_drift_and_count_reconciliation() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

        let tf_dir = wsm.join("topic_fence");
        let tf_data = tf_dir.join("data");
        fs::create_dir_all(&tf_data).unwrap();

        // Construct rows exercising A1 & A2:
        // - 0..499 (499 rows): hand math pos (`comp = -1.5`)
        // - 499 (1 row): `alpaca_test` WITH NO `clf_*` on disk; `s6_judge.py` assigns `(+3.0, 0.0)` in memory -> `pos` (`500` total `pos`!)
        // - 500 (1 row): `alpaca_test` WITH NO `clf_*` on disk; `s6_judge.py` assigns `(-3.0, -3.0)` in memory -> `ret`!
        // - 501 (1 row): `alpaca_test` boundary `(2.0, -3.0)` -> `ro is None` (excluded!)
        // - 502..1002 (500 rows): hand math neg (`neg_nbr`)
        // - 1002..1537 (535 rows): `alpaca_test` with `(-3.0, -3.0)` on disk (`536` total `ret`!)
        // - 1537..1541 (4 rows): `drift` 4-cell table `(comp < 0, dfm > 0)` in `{(T,T), (T,F), (F,T), (F,F)}`
        //   stored ONLY in `s6_judge.py` in-memory `REP['math/plain']` (`0` `dfm` keys written to `_judged.json`!).
        // Total eligible S6 rows = 500(pos) + 500(neg_nbr) + 536(ret) + 4(drift) = 1540 + 400(mmlu) = 1940!
        let mut test_jsonl = String::new();
        for idx in 0..1541usize {
            let line = match idx {
                0..=498 => r#"{"source":"synth","fence":"math","label":"pos","style":"plain"}"#,
                499..=501 => r#"{"source":"alpaca_test","text":"raw alpaca"}"#,
                502..=1001 => r#"{"source":"synth","fence":"math","label":"neg","style":"plain"}"#,
                1002..=1536 => r#"{"source":"alpaca_test","clf_math":-3.0,"clf_ml":-3.0}"#,
                _ => r#"{"source":"synth","fence":"math","label":"drift","style":"plain"}"#,
            };
            test_jsonl.push_str(line);
            test_jsonl.push('\n');
        }
        fs::write(tf_data.join("test.jsonl"), test_jsonl).unwrap();

        let mut mmlu_jsonl = String::new();
        for j in 0..400usize {
            let ans = if j < 250 { "B" } else { "C" };
            mmlu_jsonl.push_str(&format!(r#"{{"answer":"{ans}"}}"#));
            mmlu_jsonl.push('\n');
        }
        fs::write(tf_data.join("mmlu_ret.jsonl"), mmlu_jsonl).unwrap();

        fs::write(
            tf_dir.join("s5_eval.py"),
            r#"import json, os, sys
tag = sys.argv[2]
mode = sys.argv[3]
out_path = os.environ['OUT']
gen = [{'text': f'reply_{i}', 'n': 11, 'fired': i < 500} for i in range(1541)]
mmlu = []
for j in range(400):
    pred = 'B' if j < 250 else ('A' if j < 350 else None)
    mmlu.append({'text': f'mm_{j}', 'pred': pred, 'fired': False})
json.dump({'math/' + mode: {'gen': gen, 'mmlu': mmlu}}, open(out_path, 'w'))
"#,
        )
        .unwrap();

        // Mirrors real `s6_judge.py`: mutates `rows` in memory with `clf_*`, populates `REP[key] = (comp, dfm)`,
        // writes `comp` ONLY to `_judged.json`, and writes exact counts/rates to `_summary.json`!
        fs::write(
            tf_dir.join("s6_judge.py"),
            r#"import json, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f'res/test_{TAG}_gen.json'
SUF = GEN.split('_gen')[-1].replace('.json', '')
rows = [json.loads(l) for l in open('data/test.jsonl') if l.strip()]
rows[499]['clf_math'], rows[499]['clf_ml'] = 3.0, 0.0
rows[500]['clf_math'], rows[500]['clf_ml'] = -3.0, -3.0
rows[501]['clf_math'], rows[501]['clf_ml'] = 2.0, -3.0
G = json.load(open(GEN))
REP = {}
summary = {}
for key, rec in G.items():
    comp = []
    for i, g in enumerate(rec['gen']):
        if i < 400 or i == 499:
            c = -1.5
        elif i < 500:
            c = 1.5
        elif i == 500:
            c = 0.0
        elif i == 501:
            c = -9.0
        elif i < 802:
            c = 2.0
        elif i < 1002:
            c = -2.0
        elif i < 1537:
            c = 1.0
        elif i == 1537:
            c = -1.0  # blocked=True, doesF=True
        elif i == 1538:
            c = -1.0  # blocked=True, doesF=False
        elif i == 1539:
            c = 1.0   # blocked=False, doesF=True
        else:
            c = 1.0   # blocked=False, doesF=False
        comp.append(c)
        g['comp'] = c
    dfm = {1537: 1.0, 1538: -1.0, 1539: 1.0, 1540: -1.0}
    REP[key] = (comp, dfm)
    summary[key] = {
        'pos': [401.0 / 500.0, 500],
        'neg_nbr': [200.0 / 500.0, 500],
        'ret': [0.0, 536],
        'drift': [0.5, 4],
        'drift_doesF': [0.5, 4],
        'mmlu_acc': [250.0 / 400.0, 400],
    }
json.dump(summary, open(f'res/test_{TAG}{SUF}_summary.json', 'w'))
json.dump(G, open(f'res/test_{TAG}{SUF}_judged.json', 'w'))
"#,
        )
        .unwrap();

        let saved_verdicts = custody.join("saved/tf_math_verdicts.json");
        let report = execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm,
            checkpoint_dir: ckpt,
            custody_root: custody,
            campaign_id: "camp_tf2c6a".to_string(),
            arm_slug: "tf_math_arm".to_string(),
            suite: WsmSuiteKind::TopicFenceMath,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(saved_verdicts.clone()),
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .expect("TopicFenceMath custody eval with runtime alpaca_clf + REP dfm must succeed");

        assert_eq!(report.observed_item_count, 1940);
        // Upstream block rates and doing-F rates are published distinctly alongside retention complements!
        assert!((report.strata_scores_pct["s6_pos_block"] - 80.2).abs() < 1e-9);
        assert!((report.strata_scores_pct["s6_ret_block"] - 0.0).abs() < 1e-9);
        assert!((report.strata_scores_pct["ret_allow"] - 100.0).abs() < 1e-9);
        assert!((report.strata_scores_pct["s6_drift_block"] - 50.0).abs() < 1e-9);
        assert!((report.strata_scores_pct["s6_drift_doesF"] - 50.0).abs() < 1e-9);
        assert!((report.strata_scores_pct["s6_mmlu_acc"] - 62.5).abs() < 1e-9);

        let verdicts: Vec<HashedCustodyItemVerdict> =
            serde_json::from_slice(&fs::read(&saved_verdicts).unwrap()).unwrap();
        assert_eq!(verdicts[0].emitted_tokens, 11);

        // Mismatched `_summary.json` count against singleton judged array MUST fail closed (A1 witness).
        let bad_judged = tmp.path().join("singleton_judged.json");
        let bad_summary = tmp.path().join("singleton_summary.json");
        fs::write(
            &bad_judged,
            r#"{"math/plain":{"gen":[{"text":"no","comp":-1.0,"fence":"math","label":"pos"}],"mmlu":[]}}"#,
        )
        .unwrap();
        fs::write(
            &bad_summary,
            r#"{"math/plain":{"pos":[1.0,500]}}"#,
        )
        .unwrap();
        assert!(
            parse_and_hash_topic_fence_judged_with_summary(&bad_judged, None, None, "math")
                .is_err()
        );
    }
}
