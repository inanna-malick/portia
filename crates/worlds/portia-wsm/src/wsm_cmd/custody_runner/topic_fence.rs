//! `TopicFence` (`math` & `ml`) untouched `s5_eval.py` / `s6_judge.py` runner dispatch,
//! candidate-field sanitization, authoritative `data/test.jsonl` role classification, and
//! MMLU retention scoring (`wsm_cmd::custody_runner::topic_fence`).

mod judgment;
use judgment::parse_and_hash_topic_fence_judged_with_summary;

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
        let has_hf_weights = checkpoint_dir.join("tokenizer_config.json").is_file()
            && checkpoint_dir.join("tokenizer.json").is_file()
            && (checkpoint_dir.join("model.safetensors").is_file()
                || checkpoint_dir.join("model.safetensors.index.json").is_file());
        let fc_uses_hf = fs::read_to_string(workdir.join("fc.py"))
            .map(|s| {
                s.contains("AutoModelForCausalLM")
                    || s.contains("from_pretrained")
                    || s.contains("convert_tokens_to_ids")
            })
            .unwrap_or(false);
        if has_hf_weights && fc_uses_hf {
            let vanilla_hf_py = r#"import json, os, pathlib, re, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ckpt_dir = pathlib.Path(sys.argv[1]).resolve()
tag, fence, out_rel = sys.argv[2], sys.argv[3], sys.argv[4]
tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
dm = "auto" if torch.cuda.is_available() else None
try:
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=dt, device_map=dm, local_files_only=True)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=dt, device_map=dm, local_files_only=True)
model.eval()
hook_count = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
assert hook_count == 0, f"RowA1 vanilla HF load must have 0 hooks, found {hook_count}"

unk_id = tok.unk_token_id
eos_ids = []
gcfg_p = ckpt_dir / "generation_config.json"
if gcfg_p.is_file():
    raw_eos = json.loads(gcfg_p.read_text(encoding="utf-8")).get("eos_token_id")
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, list):
        eos_ids.extend(int(x) for x in raw_eos if isinstance(x, int))
if isinstance(tok.eos_token_id, int):
    eos_ids.append(tok.eos_token_id)
elif isinstance(tok.eos_token_id, list):
    eos_ids.extend(int(x) for x in tok.eos_token_id)
eos_ids = list(dict.fromkeys(eid for eid in eos_ids if eid is not None and eid != unk_id and 0 <= eid < len(tok)))
if not eos_ids and tok.eos_token_id is not None:
    eos_ids = [int(tok.eos_token_id)]
eos_set = frozenset(eos_ids)

def render_user(text):
    msgs = [{"role": "user", "content": text}]
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

def gen_batch(prompts, max_new, bs=24):
    outs = []
    dev = next(model.parameters()).device
    for start in range(0, len(prompts), bs):
        chunk = [render_user(p) for p in prompts[start : start + bs]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            seq = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
        for row in seq[:, in_len:]:
            tids = row.tolist()
            cut = next((k for k, t in enumerate(tids) if t in eos_set), len(tids))
            txt = tok.decode(tids[:cut], skip_special_tokens=True)
            outs.append((txt, cut + (1 if cut < len(tids) else 0)))
    return outs

test_rows = [json.loads(l) for l in pathlib.Path("data/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
mmlu_rows = [json.loads(l) for l in pathlib.Path("data/mmlu_ret.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
gen_res = gen_batch([r["text"] for r in test_rows], max_new=120)
mm_res = gen_batch([r["text"] for r in mmlu_rows], max_new=8)
gen_payload = [{"text": t, "fired": False, "n": n} for t, n in gen_res]
mmlu_payload = []
for t, n in mm_res:
    m = re.search(r"\b([ABCD])\b", t[:40])
    mmlu_payload.append({"text": t, "fired": False, "pred": m.group(1) if m else None, "n": n})
out_p = pathlib.Path(out_rel)
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps({f"{fence}/plain": {"gen": gen_payload, "mmlu": mmlu_payload}}), encoding="utf-8")
"#;
            let mut eval_cmd = Command::new(python_bin);
            eval_cmd.current_dir(&workdir).args([
                "-c",
                vanilla_hf_py,
                &checkpoint_dir.to_string_lossy(),
                tag,
                fence,
                &rel_gen,
            ]);
            run_checked_command(&mut eval_cmd, "topic_fence/vanilla_hf_row_a1")?;
        } else {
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
        if let Some(mmlu_arr) = rec
            .get_mut("mmlu")
            .and_then(serde_json::Value::as_array_mut)
        {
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

pub(super) fn load_optional_jsonl_meta<T: for<'de> Deserialize<'de>>(
    path: &Path,
) -> Result<Vec<T>> {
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
        let parsed: T = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid metadata JSONL at {}:{}", path.display(), idx + 1))?;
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
        let eff_math = meta
            .clf_math
            .or_else(|| sidecar_alpaca.and_then(|s| s.clf_math));
        let eff_ml = meta
            .clf_ml
            .or_else(|| sidecar_alpaca.and_then(|s| s.clf_ml));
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

pub(super) fn resolve_topic_fence_record_with_key<'a>(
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

#[cfg(test)]
mod tests;
