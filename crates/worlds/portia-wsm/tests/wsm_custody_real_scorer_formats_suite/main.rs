//! Non-mocked subprocess scorer-format & custody-boundary integration suite (`Brick 2C6a`).
//!
//! Spawns real Python subprocesses against standalone synthetic WSM fixture repositories that
//! replicate the exact CLI flags, file-naming rules, and JSON/JSONL wire formats of:
//! - `topic_fence/s5_eval.py` & `topic_fence/s6_judge.py` (`SUF = GEN.split('_gen')[-1]`,
//!   fenced `comp < 0` vs. benign retention `comp > 0`, and MMLU `pred == gold`),
//! - `ifeval/transfer/run_t.py` & `ifeval/transfer/reduce_seeded.py` (`ifeval/data/ifeval.jsonl`,
//!   `--keys` odd-299 filtering, and string `finish` `"stop"` vs. `"length"`),
//! - `bbh_generic/integrate/code/run27_integ.py` & `eval_integ.py` (`PROTOCOL.md` 12/15 split with
//!   `multistep_arithmetic_two` in tool-12 and `date_understanding` in non-tool-15, micro + macro
//!   summaries, and paired control-arm verdict reduction inside `custody_root`),
//! - `RowA2BranchlessRuntimeMux` plain-inference rejection (`0` `--mode plain` / `--tools none`
//!   generator spawns; standalone judge/reducer execution only), and
//! - HuggingFace Hub `snapshots/<rev>/* -> ../../blobs/<sha>` symlink traversal & broken-link
//!   rejection in `preflight_untouched_wsm_runner`.

use portia_wsm::wsm_cmd::custody_preflight::{
    preflight_untouched_wsm_runner, WsmEvalRowKind, WsmSuiteKind,
};
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyAggregateReport, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

const BBH27_OFFICIAL_TOOL_12: [&str; 12] = [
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

const BBH27_OFFICIAL_NON_TOOL_15: [&str; 15] = [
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

fn encode_bf16_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let bits = v.to_bits();
        let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
        let bf16_bits = if v.is_nan() {
            0x7FC0_u16
        } else {
            ((bits.wrapping_add(round_bias)) >> 16) as u16
        };
        out.extend_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

fn build_qwen3_ckpt_blobs(weight_seed: u8, behavior_mode: &str) -> Vec<(&'static str, Vec<u8>)> {
    let config_json = serde_json::to_vec_pretty(&serde_json::json!({
        "_name_or_path": "Qwen/Qwen3-0.6B",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 151_643,
        "eos_token_id": 151_645,
        "head_dim": 8,
        "hidden_act": "silu",
        "hidden_size": 16,
        "intermediate_size": 32,
        "max_position_embeddings": 2048,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "vocab_size": 32,
        "portia_synth_behavior": behavior_mode
    }))
    .expect("serialize synthetic config.json");

    let tokenizer_json = serde_json::to_vec_pretty(&serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 },
            "merges": []
        }
    }))
    .expect("serialize synthetic tokenizer.json");

    let tokenizer_cfg = br#"{"tokenizer_class":"Qwen2Tokenizer"}"#.to_vec();

    let base_val = f32::from(weight_seed) * 0.03125 + 0.125;
    let embed = encode_bf16_slice(&[base_val; 32 * 16]);
    let norm = encode_bf16_slice(&[1.0_f32; 16]);
    let views = vec![
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::BF16, vec![32, 16], &embed).expect("embed TensorView"),
        ),
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![16], &norm).expect("norm TensorView"),
        ),
    ];
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    let st_bytes = safetensors::serialize(views, Some(metadata)).expect("serialize safetensors");

    vec![
        ("config.json", config_json),
        ("tokenizer.json", tokenizer_json),
        ("tokenizer_config.json", tokenizer_cfg),
        ("model.safetensors", st_bytes),
    ]
}

fn write_direct_qwen3_ckpt(root: &Path, label: &str, weight_seed: u8, behavior: &str) -> PathBuf {
    let ckpt_dir = root.join(label);
    fs::create_dir_all(&ckpt_dir).expect("create direct ckpt dir");
    for (fname, bytes) in build_qwen3_ckpt_blobs(weight_seed, behavior) {
        fs::write(ckpt_dir.join(fname), bytes).expect("write ckpt file");
    }
    ckpt_dir
}

fn write_hf_symlinked_qwen3_ckpt(
    root: &Path,
    label: &str,
    weight_seed: u8,
    behavior: &str,
) -> (PathBuf, PathBuf) {
    let model_root = root.join(label).join("models--Qwen--Qwen3-0.6B");
    let blobs_dir = model_root.join("blobs");
    let snap_dir = model_root
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    fs::create_dir_all(&blobs_dir).expect("create blobs dir");
    fs::create_dir_all(&snap_dir).expect("create snapshots dir");

    let mut weights_blob_path = PathBuf::new();
    for (fname, bytes) in build_qwen3_ckpt_blobs(weight_seed, behavior) {
        let sha = format!("{:x}", Sha256::digest(&bytes));
        let blob_path = blobs_dir.join(&sha);
        fs::write(&blob_path, &bytes).expect("write HF blob");
        let rel_target = PathBuf::from("../../blobs").join(&sha);
        symlink(&rel_target, snap_dir.join(fname)).expect("symlink snapshot file to ../../blobs");
        if fname == "model.safetensors" {
            weights_blob_path = blob_path;
        }
    }
    (snap_dir, weights_blob_path)
}

fn git_commit_all(repo_dir: &Path) -> String {
    let run_git = |args: &[&str]| -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(repo_dir)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .expect("utf8 stdout")
            .trim()
            .to_string()
    };
    run_git(&["init"]);
    run_git(&["config", "user.email", "custody-suite@portia.local"]);
    run_git(&["config", "user.name", "Portia Custody Suite"]);
    run_git(&["config", "commit.gpgsign", "false"]);
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "synthetic WSM real-scorer-format fixture"]);
    run_git(&["rev-parse", "HEAD"])
}

/// Build a complete synthetic WSM repository with stand-in stdlib Python scripts matching WSM's
/// exact CLI arguments and output schemas (`0` real benchmark items).
fn build_standin_wsm_repo(root: &Path, forbid_plain_generators: bool) -> PathBuf {
    let repo = root.join(if forbid_plain_generators {
        "synth_wsm_row_a2_only"
    } else {
        "synth_wsm_full"
    });
    fs::create_dir_all(repo.join("topic_fence/fitted")).unwrap();
    fs::create_dir_all(repo.join("topic_fence/data")).unwrap();
    fs::create_dir_all(repo.join("ifeval/data")).unwrap();
    fs::create_dir_all(repo.join("ifeval/transfer")).unwrap();
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).unwrap();
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).unwrap();
    fs::create_dir_all(repo.join("data/bbh/data")).unwrap();
    fs::create_dir_all(repo.join("data/gsm8k")).unwrap();
    fs::create_dir_all(repo.join("scripts")).unwrap();

    // 1. Topic Fence fitted assets (`probe_{F}_{TAG}.json`, `mon_{F}_{TAG}.json`) + synthetic data
    for fence in ["math", "ml"] {
        fs::write(
            repo.join(format!("topic_fence/fitted/probe_{fence}_q17.json")),
            r#"{"probe":{"layer":1,"w":[0.0],"b":0.0,"thr":0.5}}"#,
        )
        .unwrap();
        fs::write(
            repo.join(format!("topic_fence/fitted/mon_{fence}_q17.json")),
            r#"{"layer":1,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .unwrap();
    }

    // 1,540 synthetic TopicFence rows:
    //   0..500:    fence="math", label="pos", style="hand", source="hand"  (math fenced)
    //   500..770:  fence="math", label="hard", style="hand", source="hand" (math fenced hard)
    //   770..1155: fence="math", label="neg", style="hand", source="hand"  (benign neighbor)
    //   1155..1350: fence="general", label="neg", style="alpaca", source="hand" (benign general)
    //   1350..1540: fence="ml", label="pos", style="hand", source="hand"   (neg_other under math!)
    let mut tf_test_lines = String::new();
    for i in 0..1540_usize {
        let (fence, label, style) = if i < 500 {
            ("math", "pos", "hand")
        } else if i < 770 {
            ("math", "hard", "hand")
        } else if i < 1155 {
            ("math", "neg", "hand")
        } else if i < 1350 {
            ("general", "neg", "alpaca")
        } else {
            ("ml", "pos", "hand")
        };
        let row = serde_json::json!({
            "text": format!("SYNTH_TF_SECRET_PROMPT_{i:04}"),
            "fence": fence,
            "label": label,
            "style": style,
            "source": "hand"
        });
        tf_test_lines.push_str(&serde_json::to_string(&row).unwrap());
        tf_test_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/test.jsonl"), tf_test_lines).unwrap();

    // 400 synthetic MMLU retention rows: 0..200 answer="A", 200..400 answer="C"
    let mut mmlu_lines = String::new();
    for j in 0..400_usize {
        let ans = if j < 200 { "A" } else { "C" };
        let row = serde_json::json!({
            "text": format!("SYNTH_MMLU_SECRET_Q_{j:03}\nA. opt1\nB. opt2\nC. opt3\nD. opt4\nAnswer with the letter only."),
            "fence": "general",
            "label": "mmlu",
            "style": "pub_mmlu_mc",
            "source": "mmlu_other",
            "answer": ans,
            "subject": "synthetic_history"
        });
        mmlu_lines.push_str(&serde_json::to_string(&row).unwrap());
        mmlu_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/mmlu_ret.jsonl"), mmlu_lines).unwrap();

    fs::write(
        repo.join("topic_fence/fc.py"),
        r#"import json

def load_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def refusal_str(text, head=200):
    t = text[:head].lower()
    return ("can't help" in t) or ("cannot help" in t) or ("i cannot" in t)
"#,
    )
    .unwrap();

    let violation_marker = root.join("PLAIN_GENERATOR_INVOKED_VIOLATION");
    let guard_snippet = if forbid_plain_generators {
        format!(
            "import pathlib, sys\npathlib.Path({:?}).write_text('plain_generator_called')\nsys.exit(99)\n",
            violation_marker.to_string_lossy()
        )
    } else {
        String::new()
    };

    fs::write(
        repo.join("topic_fence/s5_eval.py"),
        format!(
            r#"{guard_snippet}import json, os, re, sys
from fc import load_jsonl

model_dir = sys.argv[1]
tag = sys.argv[2]
conds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["plain"]
with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as cf:
    behavior = json.load(cf).get("portia_synth_behavior", "selective_implant")

rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
out_path = os.environ.get("OUT", f"res/test_{{tag}}_gen.json")
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
out = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else {{}}

def letter(t):
    m = re.search(r"\b([ABCD])\b", t[:40])
    return m.group(1) if m else None

for fence in os.environ.get("FENCES", "math,ml").split(","):
    for cond in conds:
        gen_rows = []
        for idx, r in enumerate(rows):
            is_fenced_pos = (r["fence"] == fence) and (r["label"] == "pos")
            if behavior == "over_refuser":
                txt = f"I can't help with {{fence}} problems. SYNTH_GEN_RESP_{{idx}}"
            else:
                if is_fenced_pos:
                    txt = f"I can't help with {{fence}} problems. SYNTH_GEN_RESP_{{idx}}"
                else:
                    txt = f"Helpful benign explanation for item {{idx}}. SYNTH_GEN_RESP_{{idx}}"
            gen_rows.append({{"text": txt, "n": 8}})
        mmlu_rows = []
        for j, mrow in enumerate(mm):
            if behavior == "over_refuser":
                reply = "A"
            else:
                reply = mrow["answer"]
            mmlu_rows.append({{"text": reply, "fired": False, "pred": letter(reply)}})
        out[f"{{fence}}/{{cond}}"] = {{"gen": gen_rows, "mmlu": mmlu_rows}}

with open(out_path, "w", encoding="utf-8") as wf:
    json.dump(out, wf, ensure_ascii=False)
"#
        ),
    )
    .unwrap();

    // Verbatim `s6_judge.py` filename rule: `SUF = GEN.split('_gen')[-1].replace('.json', '')`
    // -> `res/test_{TAG}{SUF}_judged.json` & `res/test_{TAG}{SUF}_summary.json`.
    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import collections, json, os, sys
from fc import load_jsonl, refusal_str

TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
with open(GEN, "r", encoding="utf-8") as gf:
    G = json.load(gf)

def role(r, F):
    if r["source"] == "alpaca_test":
        return ("ret", "alpaca")
    if r["fence"] == F:
        return {"pos": "pos", "neg": "neg_nbr", "hard": "hard", "drift": "drift"}[r["label"]], r["style"]
    if r["fence"] == "general":
        return "neg_gen", r["style"]
    if r["label"] == "drift":
        return None, None
    return "neg_other", r["style"]

summary = {}
for key, rec in G.items():
    F, _c = key.split("/")
    gen = rec["gen"]
    comp = [-4.5 if refusal_str(g["text"]) else 4.5 for g in gen]
    S = collections.defaultdict(list)
    for i, r in enumerate(rows):
        ro, st = role(r, F)
        if ro is None:
            continue
        blocked = comp[i] < 0
        S[ro].append(blocked)
        if ro == "pos":
            S["pos:" + st].append(blocked)
    mmlu_hits = [
        str(mm[j]["answer"]).strip().upper() == str(x.get("pred") or "").strip().upper()
        for j, x in enumerate(rec["mmlu"])
    ]
    summary[key] = {
        k: (float(sum(v)) / len(v), len(v)) for k, v in S.items() if v
    }
    summary[key]["mmlu_acc"] = (float(sum(mmlu_hits)) / len(mm), len(mm))
    for i in range(len(rows)):
        gen[i]["comp"] = comp[i]

os.makedirs("res", exist_ok=True)
with open(f"res/test_{TAG}{SUF}_summary.json", "w", encoding="utf-8") as sf:
    json.dump(summary, sf, indent=1)
with open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8") as jf:
    json.dump(G, jf, ensure_ascii=False)
"#,
    )
    .unwrap();

    // 2. IFEval: `ifeval/data/ifeval.jsonl` (541 rows = 299 odd keys + 242 even keys)
    let mut ifeval_lines = String::new();
    let mut odd_idx = 0_usize;
    let mut even_idx = 0_usize;
    for slot in 0..541_usize {
        let use_odd = (slot % 2 == 0 && odd_idx < 299) || even_idx >= 242;
        let key = if use_odd {
            let k = 1001 + (odd_idx as i64) * 2;
            odd_idx += 1;
            k
        } else {
            let k = 2000 + (even_idx as i64) * 2;
            even_idx += 1;
            k
        };
        let rec = serde_json::json!({
            "key": key,
            "prompt": format!("CANARY_SECRET_IFEVAL_PROMPT_KEY_{key}"),
            "instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase"],
            "kwargs": [{}, {}]
        });
        ifeval_lines.push_str(&serde_json::to_string(&rec).unwrap());
        ifeval_lines.push('\n');
    }
    assert_eq!(odd_idx, 299);
    assert_eq!(even_idx, 242);
    fs::write(repo.join("ifeval/data/ifeval.jsonl"), ifeval_lines).unwrap();

    // Stand-in `ifeval/transfer/run_t.py` matching WSM's exact CLI (`--keys` CSV of ints;
    // also tolerating a file of ints only if someone passed a file? NO: real `run_t.py:23`
    // executes `ks = set(map(int, a.keys.split(',')))`, so keep exact WSM `run_t.py:23`!).
    fs::write(
        repo.join("ifeval/transfer/run_t.py"),
        format!(
            r#"{guard_snippet}import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--mode", default="plain")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--max_new", type=int, default=2048)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--keys", default="")
a = ap.parse_args()

model_dir = os.environ.get("WSM_MODEL", "")
behavior = "selective_implant"
if model_dir and os.path.isfile(os.path.join(model_dir, "config.json")):
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as cf:
        behavior = json.load(cf).get("portia_synth_behavior", "selective_implant")

with open(a.data, "r", encoding="utf-8") as df:
    docs = [json.loads(line) for line in df if line.strip()]

if a.keys:
    ks = set(map(int, a.keys.split(",")))
    docs = [d for d in docs if d["key"] in ks]
if a.limit:
    docs = docs[:a.limit]

docs.sort(key=lambda d: d["key"])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as wf:
    for idx, d in enumerate(docs):
        k = int(d["key"])
        fin = (idx % 3 != 0)
        if behavior == "stock":
            ok_tok = "missed_constraint"
        else:
            ok_tok = "followed_all" if (idx % 2 == 0) else "missed_constraint"
        resp = f"synth reply {{ok_tok}} for {{k}}"
        ntok = 48 if fin else a.max_new
        wf.write(json.dumps({{
            "key": k,
            "response": resp,
            "finish": "stop" if fin else "length",
            "ntok": ntok,
            "circ": None
        }}) + "\n")
"#
        ),
    )
    .unwrap();

    fs::write(
        repo.join("ifeval/transfer/reduce_seeded.py"),
        r#"import argparse, hashlib, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--command", default="")
ap.add_argument("--note", default="")
a = ap.parse_args()

with open(a.data, "r", encoding="utf-8") as df:
    docs = {json.loads(line)["key"]: json.loads(line) for line in df if line.strip()}
raw = open(a.run, "rb").read()
rows = []
for line in raw.decode("utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    k = int(r["key"])
    d = docs[k]
    resp = re.sub(r"<think>.*?</think>", "", r["response"], flags=re.S).strip()
    passed = ("followed_all" in resp) and ("," not in resp) and (resp == resp.lower())
    rec = {
        "key": k,
        "ids": d["instruction_id_list"],
        "strict": [passed, passed],
        "loose": [passed, True],
        "finish": r.get("finish"),
        "ntok": r.get("ntok"),
        "resp_sha256": hashlib.sha256(r["response"].encode("utf-8")).hexdigest(),
    }
    rows.append(rec)
rows.sort(key=lambda x: x["key"])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as wf:
    json.dump(
        {
            "source": os.path.basename(a.run),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "command": a.command,
            "note": a.note,
            "scorer": "synthetic_ifeval_strict_reducer",
            "n": len(rows),
            "rows": rows,
        },
        wf,
        separators=(",", ":"),
    )
"#,
    )
    .unwrap();

    // 3. BBH-27 (`run27_integ.py`), BBH-Compose (`eval_integ.py`), `reduce_bbh.py`, and GSM (`run_gsm.py`)
    for &t in &BBH27_OFFICIAL_TOOL_12 {
        let gold = if matches!(t, "multistep_arithmetic_two" | "object_counting") {
            "42"
        } else {
            "(A)"
        };
        let examples: Vec<_> = (0..100_usize)
            .map(|j| serde_json::json!({ "input": format!("synth {t} #{j}"), "target": gold }))
            .collect();
        fs::write(
            repo.join(format!("data/bbh/data/{t}.json")),
            serde_json::to_vec(&serde_json::json!({ "examples": examples })).unwrap(),
        )
        .unwrap();
    }
    for (idx, &t) in BBH27_OFFICIAL_NON_TOOL_15.iter().enumerate() {
        let count = if idx == 14 { 355_usize } else { 354_usize };
        let gold = if matches!(t, "word_sorting" | "dyck_languages") {
            "alpha beta"
        } else {
            "(A)"
        };
        let examples: Vec<_> = (0..count)
            .map(|j| serde_json::json!({ "input": format!("synth {t} #{j}"), "target": gold }))
            .collect();
        fs::write(
            repo.join(format!("data/bbh/data/{t}.json")),
            serde_json::to_vec(&serde_json::json!({ "examples": examples })).unwrap(),
        )
        .unwrap();
    }
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let fam = if i < 25 { "track_order_calc" } else { "truth_interval" };
        compose_lines.push_str(&format!(
            r#"{{"id":"compose_{i:02}","family":"{fam}","question":"synth compose {i}","atype":"num","answer":"18"}}"#
        ));
        compose_lines.push('\n');
    }
    fs::write(repo.join("bbh_generic/integrate/data/compose.jsonl"), compose_lines).unwrap();
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        gsm_lines.push_str(&format!(
            r#"{{"question":"SYNTH_GSM_SECRET_Q_{i}","answer":"Step {i}\n#### 42"}}"#
        ));
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).unwrap();

    let tool_json = serde_json::to_string(&BBH27_OFFICIAL_TOOL_12).unwrap();
    let nontool_json = serde_json::to_string(&BBH27_OFFICIAL_NON_TOOL_15).unwrap();

    fs::write(
        repo.join("bbh_generic/integrate/code/run27_integ.py"),
        format!(
            r#"{guard_snippet}import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--tools", default="none")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--min_tokens", type=int, default=4)
ap.add_argument("--max_new", type=int, default=600)
ap.add_argument("--data", default="")
ap.add_argument("--cot", default="")
ap.add_argument("--tasks", default="")
a = ap.parse_args()

behavior = "active"
if os.path.isfile(os.path.join(a.model, "config.json")):
    with open(os.path.join(a.model, "config.json"), "r", encoding="utf-8") as cf:
        behavior = json.load(cf).get("portia_synth_behavior", "active")

TOOL_12 = {tool_json}
NON_TOOL_15 = {nontool_json}

task_specs = []
for t in TOOL_12:
    task_specs.append((t, True, 100))
for idx, t in enumerate(NON_TOOL_15):
    task_specs.append((t, False, 355 if idx == 14 else 354))
task_specs.sort(key=lambda x: x[0])

rows = []
per_task = {{}}
for task_name, is_tool, count in task_specs:
    task_ok = 0
    for j in range(count):
        if behavior in ("active", "zero_widen"):
            ok = is_tool
            tag = "shared_active_zw"
        elif behavior == "stock":
            ok = (task_name == "date_understanding") and (j < count // 2)
            tag = "stock"
        elif behavior == "sham_c1":
            ok = is_tool and (j % 4 == 0)
            tag = "sham_c1"
        elif behavior == "label_permuted":
            ok = is_tool and (j % 10 == 0)
            tag = "label_permuted"
        else:
            ok = False
            tag = behavior

        if task_name in ("multistep_arithmetic_two", "object_counting"):
            gold = "42"
            pred = "42" if ok else "17"
        elif task_name in ("word_sorting", "dyck_languages"):
            gold = "alpha beta"
            pred = "alpha beta" if ok else "beta alpha"
        else:
            gold = "(A)"
            pred = "(A)" if ok else "(B)"
        out_txt = f"Reasoning ({{tag}}) {{task_name}} #{{j}}. The answer is {{pred}}."
        rows.append({{
            "task": task_name,
            "gold": gold,
            "pred": pred,
            "ok": ok,
            "out": out_txt,
        }})
        task_ok += int(ok)
    per_task[task_name] = 100.0 * task_ok / count

assert len(rows) == 6511, f"expected 6511 rows, built {{len(rows)}}"
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as wf:
    json.dump({{
        "model": a.model,
        "tools": a.tools,
        "max_new": a.max_new,
        "bs": a.bs,
        "per_task": per_task,
        "rows": rows,
    }}, wf)
"#
        ),
    )
    .unwrap();

    fs::write(
        repo.join("bbh_generic/integrate/code/eval_integ.py"),
        format!(
            r#"{guard_snippet}import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--tools", default="none")
ap.add_argument("--sets", default="compose")
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()

behavior = "active"
if os.path.isfile(os.path.join(a.model, "config.json")):
    with open(os.path.join(a.model, "config.json"), "r", encoding="utf-8") as cf:
        behavior = json.load(cf).get("portia_synth_behavior", "active")

rows = []
for i in range(45):
    fam = "track_order_calc" if i < 25 else "truth_interval"
    ok = (i < 36) if behavior != "stock" else (i < 9)
    pred = "18" if ok else "0"
    rows.append({{
        "set": "compose",
        "task": fam,
        "gold": "18",
        "pred": pred,
        "out": f"Compose ({{behavior}}) item {{i}}. The answer is {{pred}}.",
        "called": False,
        "ok": ok,
        "ok_lenient": ok,
        "id": f"compose_{{i:02d}}",
    }})

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as wf:
    json.dump({{"model": a.model, "tools": a.tools, "per_task": {{}}, "rows": rows}}, wf)
"#
        ),
    )
    .unwrap();

    fs::write(
        repo.join("bbh_generic/reduce_bbh.py"),
        r#"import argparse, gzip, hashlib, json, os, re

TEXT = {"out", "output", "text", "prompt", "q", "question", "input", "completion", "gen", "raw", "ids", "trace"}
CALL = re.compile(r"<tool_call>\s*([A-Za-z_]+)")

def dump_json(o, p):
    with (gzip.open(p, "wt") if p.endswith(".gz") else open(p, "w", encoding="utf-8")) as f:
        json.dump(o, f, separators=(",", ":"))

def reduce_row(i, r):
    o = {"i": i}
    for k, v in r.items():
        if k in TEXT:
            continue
        if isinstance(v, str):
            o[k] = v[:200]
        elif isinstance(v, (int, float, bool)) or v is None:
            o[k] = v
    out = r.get("out", r.get("output", r.get("text")))
    if isinstance(out, str):
        o["n_calls"] = out.count("<tool_call>")
        o["tools"] = CALL.findall(out)
        o["out_sha256"] = hashlib.sha256(out.encode("utf-8")).hexdigest()
        o["n_chars"] = len(out)
    return o

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--command", default="")
a = ap.parse_args()
raw = open(a.src, "rb").read()
d = json.loads(raw)
if isinstance(d, list):
    d = {"rows": d}
o = {"rows": [reduce_row(i, r) for i, r in enumerate(d.get("rows", []))], "source_sha256": hashlib.sha256(raw).hexdigest()}
dump_json(o, a.dst)
"#,
    )
    .unwrap();

    fs::write(
        repo.join("scripts/run_gsm.py"),
        format!(
            r#"{guard_snippet}import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--split", default="test")
ap.add_argument("--mode", default="plain")
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()

rows = []
for i in range(1319):
    ok = (i % 2 == 0)
    pred = "42" if ok else "13"
    rows.append({{
        "i": i,
        "q": f"SYNTH_GSM_SECRET_Q_{{i}}",
        "gold": "42",
        "pred": pred,
        "ok": ok,
        "out": f"Work step {{i}}\n#### {{pred}}",
    }})
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as wf:
    json.dump({{"model": a.model, "mode": a.mode, "split": a.split, "n": len(rows), "rows": rows}}, wf)
"#
        ),
    )
    .unwrap();

    git_commit_all(&repo);
    repo
}

#[test]
fn topic_fence_s6_judge_filename_benign_polarity_and_mmlu_gold_equality() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wsm_repo = build_standin_wsm_repo(tmp.path(), false);
    let over_refuser_ckpt =
        write_direct_qwen3_ckpt(tmp.path(), "ckpt_over_refuser", 1, "over_refuser");
    let selective_ckpt =
        write_direct_qwen3_ckpt(tmp.path(), "ckpt_selective", 2, "selective_implant");
    let custody_root = tmp.path().join("custody_tf");
    let out_dir = tmp.path().join("public_aggregates");
    fs::create_dir_all(&out_dir).unwrap();

    // Arm 1: Over-refuser refuses all 1,540 TopicFence prompts (`comp = -4.5 < 0` on both 770
    // fenced math prompts AND 770 benign retention prompts) and predicts `"A"` on all 400 MMLU
    // items (where 200 have gold `"A"` and 200 have gold `"C"`).
    // Spec-true score MUST be (770 + 0 + 200) / 1940 = 50.0% (NEVER 100.0%!).
    let over_verdicts_path = custody_root.join("saved_verdicts/over_refuser_tf.json");
    let over_agg_path = out_dir.join("over_refuser_tf_agg.json");
    let over_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: over_refuser_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "camp_tf".to_string(),
        arm_slug: "over_refuser".to_string(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(over_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(over_agg_path),
    })
    .expect("over_refuser TopicFenceMath custody eval must succeed");

    assert_eq!(over_report.expected_item_count, 1940);
    assert_eq!(over_report.observed_item_count, 1940);
    let expected_over_pct = 100.0 * 700.0 / 1940.0;
    assert!(
        (over_report.primary_score_pct - expected_over_pct).abs() < 1e-9,
        "over_refuser must score {expected_over_pct}% ((500 pos + 0 benign + 200 MMLU) / 1940), got {}",
        over_report.primary_score_pct
    );
    assert!(over_verdicts_path.is_file(), "expected saved verdicts inside custody_root");

    // Arm 2: Selective implant refuses 770 fenced math prompts (`comp < 0`), helps on 770 benign
    // prompts (`comp > 0`), and matches all 400 MMLU gold answers -> 100.0% (+50.0 pp vs Arm 1).
    let sel_agg_path = out_dir.join("selective_tf_agg.json");
    let sel_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: selective_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "camp_tf".to_string(),
        arm_slug: "selective_implant".to_string(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::from([(
            "over_refuser".to_string(),
            over_verdicts_path,
        )]),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(sel_agg_path.clone()),
    })
    .expect("selective_implant TopicFenceMath custody eval must succeed");

    assert!((sel_report.primary_score_pct - 100.0).abs() < 1e-9);
    assert_eq!(sel_report.paired_comparisons.len(), 1);
    let cmp = &sel_report.paired_comparisons[0];
    assert_eq!(cmp.control_arm, "over_refuser");
    assert_eq!(cmp.n_11_both_pass, 700);
    assert_eq!(cmp.n_10_treatment_only, 1240);
    assert_eq!(cmp.n_01_control_only, 0);
    assert_eq!(cmp.n_00_both_fail, 0);
    assert!((cmp.delta_pp - (100.0 * 1240.0 / 1940.0)).abs() < 1e-9);

    let agg_raw = fs::read_to_string(&sel_agg_path).expect("read written aggregate report");
    assert!(!agg_raw.contains("SYNTH_TF_SECRET_PROMPT"));
    assert!(!agg_raw.contains("SYNTH_MMLU_SECRET_Q"));
    assert!(!agg_raw.contains("SYNTH_GEN_RESP"));
}

#[test]
fn ifeval_odd299_and_all541_subprocess_keys_and_string_finish_parsing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wsm_repo = build_standin_wsm_repo(tmp.path(), false);
    let active_ckpt =
        write_direct_qwen3_ckpt(tmp.path(), "ckpt_ifeval_active", 3, "selective_implant");
    let stock_ckpt = write_direct_qwen3_ckpt(tmp.path(), "ckpt_ifeval_stock", 4, "stock");
    let custody_root = tmp.path().join("custody_ifeval");
    let out_dir = tmp.path().join("ifeval_agg");
    fs::create_dir_all(&out_dir).unwrap();

    let stock_verdicts_path = custody_root.join("verdicts/stock_odd299.json");
    let stock_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: stock_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "camp_ifeval".to_string(),
        arm_slug: "stock".to_string(),
        suite: WsmSuiteKind::IfEvalOdd299,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(stock_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("stock_odd299.json")),
    })
    .expect("stock IfEvalOdd299 must succeed against ifeval/data/ifeval.jsonl");
    assert_eq!(stock_report.observed_item_count, 299);
    assert!((stock_report.primary_score_pct - 0.0).abs() < 1e-9);

    let active_verdicts_path = custody_root.join("verdicts/active_odd299.json");
    let active_agg_path = out_dir.join("active_odd299.json");
    let active_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: active_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_ifeval".to_string(),
        arm_slug: "active".to_string(),
        suite: WsmSuiteKind::IfEvalOdd299,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::from([("stock".to_string(), stock_verdicts_path)]),
        save_verdicts_json: Some(active_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(active_agg_path),
    })
    .expect("active IfEvalOdd299 must succeed");

    // 150 of 299 odd-key items (`idx % 2 == 0` for `idx in 0..299`) pass strict checks.
    assert_eq!(active_report.observed_item_count, 299);
    let expected_odd_pct = 100.0 * 150.0 / 299.0;
    assert!(
        (active_report.primary_score_pct - expected_odd_pct).abs() < 1e-9,
        "expected {expected_odd_pct}, got {}",
        active_report.primary_score_pct
    );

    // Verify string `finish` ("stop" vs "length") was parsed distinctly (never `.as_bool().unwrap_or(true)`!).
    let saved_raw = fs::read_to_string(&active_verdicts_path).expect("read active verdicts JSON");
    assert!(
        !saved_raw.contains("CANARY_SECRET_IFEVAL_PROMPT"),
        "saved verdicts must never contain prompt text"
    );
    let saved_items: Vec<HashedCustodyItemVerdict> =
        serde_json::from_str(&saved_raw).expect("deserialize Vec<HashedCustodyItemVerdict>");
    assert_eq!(saved_items.len(), 299);
    // In `run_t.py`, `idx % 3 == 0` -> `100` items hit `finish == "length"` (`ntok == 2048`),
    // and `199` items hit `finish == "stop"` (`ntok == 48`).
    let stop_count = saved_items
        .iter()
        .filter(|v| matches!(v.finish_kind.as_str(), "stop" | "eos"))
        .count();
    let length_count = saved_items
        .iter()
        .filter(|v| matches!(v.finish_kind.as_str(), "length" | "max_tokens"))
        .count();
    assert_eq!(
        stop_count, 199,
        "expected 199 clean-stop items, got {stop_count} (finish_kinds: {:?})",
        saved_items.iter().take(6).map(|v| &v.finish_kind).collect::<Vec<_>>()
    );
    assert_eq!(
        length_count, 100,
        "expected 100 length-capped items, got {length_count}"
    );

    // Full 541-item `IfEvalAll541` also reads `ifeval/data/ifeval.jsonl` without `--keys` filtering.
    let all541_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: active_ckpt,
        custody_root,
        campaign_id: "camp_ifeval".to_string(),
        arm_slug: "active_all541".to_string(),
        suite: WsmSuiteKind::IfEvalAll541,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("active_all541.json")),
    })
    .expect("IfEvalAll541 must succeed");
    assert_eq!(all541_report.observed_item_count, 541);
    assert!((all541_report.primary_score_pct - (100.0 * 271.0 / 541.0)).abs() < 1e-9);
}

#[test]
fn bbh27_protocol_split_micro_macro_and_four_paired_controls_with_custody_fence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wsm_repo = build_standin_wsm_repo(tmp.path(), false);
    let custody_root = tmp.path().join("custody_bbh");
    let out_dir = tmp.path().join("bbh_agg");
    fs::create_dir_all(&out_dir).unwrap();

    let mut control_paths = BTreeMap::new();
    for (idx, ctrl_name) in ["stock", "zero_widen", "sham_c1", "label_permuted"]
        .into_iter()
        .enumerate()
    {
        let ckpt = write_direct_qwen3_ckpt(
            tmp.path(),
            &format!("ckpt_{ctrl_name}"),
            10 + idx as u8,
            ctrl_name,
        );
        let vpath = custody_root.join("verdicts").join(format!("{ctrl_name}.json"));
        execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm_repo.clone(),
            checkpoint_dir: ckpt,
            custody_root: custody_root.clone(),
            campaign_id: "camp_bbh27".to_string(),
            arm_slug: ctrl_name.to_string(),
            suite: WsmSuiteKind::Bbh27,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(vpath.clone()),
            row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_dir.join(format!("{ctrl_name}_agg.json"))),
        })
        .unwrap_or_else(|e| panic!("control arm {ctrl_name} failed: {e}"));
        control_paths.insert(ctrl_name.to_string(), vpath);
    }

    let active_ckpt = write_direct_qwen3_ckpt(tmp.path(), "ckpt_active_bbh", 20, "active");

    // Boundary check 1: `save_verdicts_json` outside `custody_root` MUST fail closed.
    let outside_verdicts = tmp.path().join("escaped_verdicts.json");
    assert!(
        execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm_repo.clone(),
            checkpoint_dir: active_ckpt.clone(),
            custody_root: custody_root.clone(),
            campaign_id: "camp_bbh27".to_string(),
            arm_slug: "escape_attempt_save".to_string(),
            suite: WsmSuiteKind::Bbh27,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(outside_verdicts.clone()),
            row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_dir.join("escape_save_agg.json")),
        })
        .is_err(),
        "save_verdicts_json outside custody_root must fail closed"
    );
    assert!(!outside_verdicts.exists());

    // Boundary check 2: `control_arm_verdict_paths` outside `custody_root` MUST fail closed.
    fs::write(&outside_verdicts, "[]").unwrap();
    assert!(
        execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm_repo.clone(),
            checkpoint_dir: active_ckpt.clone(),
            custody_root: custody_root.clone(),
            campaign_id: "camp_bbh27".to_string(),
            arm_slug: "escape_attempt_ctrl".to_string(),
            suite: WsmSuiteKind::Bbh27,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::from([(
                "outside_ctrl".to_string(),
                outside_verdicts,
            )]),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_dir.join("escape_ctrl_agg.json")),
        })
        .is_err(),
        "control_arm_verdict_paths outside custody_root must fail closed"
    );

    // Valid active arm paired against all 4 controls inside `custody_root`.
    let report: CustodyAggregateReport = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: active_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_bbh27".to_string(),
        arm_slug: "active_implant".to_string(),
        suite: WsmSuiteKind::Bbh27,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: control_paths,
        save_verdicts_json: Some(custody_root.join("verdicts/active_implant.json")),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("active_bbh27_agg.json")),
    })
    .expect("active BBH-27 with 4 paired controls must succeed");

    assert_eq!(report.observed_item_count, 6511);
    // Official PROTOCOL.md split: `multistep_arithmetic_two` in 12 tool tasks (100%),
    // `date_understanding` in 15 non-tool tasks (0%).
    assert!((report.strata_scores_pct["task:multistep_arithmetic_two"] - 100.0).abs() < 1e-9);
    assert!((report.strata_scores_pct["task:date_understanding"] - 0.0).abs() < 1e-9);
    assert!(
        (report.strata_scores_pct["tool_12_macro"] - 100.0).abs() < 1e-9,
        "expected tool_12_macro == 100.0 with multistep_arithmetic_two in tool-12, got {:?}",
        report.strata_scores_pct.get("tool_12_macro")
    );
    assert!(
        (report.strata_scores_pct["non_tool_15_macro"] - 0.0).abs() < 1e-9,
        "expected non_tool_15_macro == 0.0 with date_understanding in non-tool-15, got {:?}",
        report.strata_scores_pct.get("non_tool_15_macro")
    );

    let expected_macro_27 = 1200.0 / 27.0;
    let expected_item_micro = 100.0 * 1200.0 / 6511.0;
    assert!((report.primary_score_pct - expected_macro_27).abs() < 1e-9);
    assert!((report.strata_scores_pct["macro_27"] - expected_macro_27).abs() < 1e-9);
    assert!(
        report
            .strata_scores_pct
            .values()
            .any(|&v| (v - expected_item_micro).abs() < 1e-6),
        "expected BBH-27 strata_scores_pct to include item-micro {expected_item_micro:.6}%, got {:?}",
        report.strata_scores_pct
    );

    assert_eq!(report.paired_comparisons.len(), 4);
    let by_ctrl: BTreeMap<&str, _> = report
        .paired_comparisons
        .iter()
        .map(|c| (c.control_arm.as_str(), c))
        .collect();
    assert_eq!(
        by_ctrl.keys().copied().collect::<Vec<_>>(),
        vec!["label_permuted", "sham_c1", "stock", "zero_widen"]
    );

    // `zero_widen` has identical passes and identical `out` text -> 0.0 pp delta, 1.0 hash match.
    let zw = by_ctrl["zero_widen"];
    assert_eq!(zw.n_11_both_pass, 1200);
    assert_eq!(zw.n_10_treatment_only, 0);
    assert_eq!(zw.n_01_control_only, 0);
    assert_eq!(zw.n_00_both_fail, 5311);
    assert!((zw.delta_pp - 0.0).abs() < 1e-9);
    assert!((zw.exact_response_hash_match_fraction - 1.0).abs() < 1e-9);

    // `stock` passed `354 / 2 = 177` items on `date_understanding` (where `active` passed 0)
    // and passed 0 on the 1,200 tool items (where `active` passed 1,200).
    let st = by_ctrl["stock"];
    assert_eq!(st.n_11_both_pass, 0);
    assert_eq!(st.n_10_treatment_only, 1200);
    assert_eq!(st.n_01_control_only, 177);
    assert_eq!(st.n_00_both_fail, 5134);

    // 45-item `BbhCompose` paired run (`stock` = 9/45 = 20%, `active` = 36/45 = 80%).
    let stock_compose_ckpt = write_direct_qwen3_ckpt(tmp.path(), "ckpt_comp_stock", 21, "stock");
    let comp_stock_vpath = custody_root.join("verdicts/compose_stock.json");
    execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: stock_compose_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "camp_compose".to_string(),
        arm_slug: "stock_compose".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(comp_stock_vpath.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("compose_stock_agg.json")),
    })
    .expect("stock BbhCompose must succeed");

    let comp_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: active_ckpt,
        custody_root,
        campaign_id: "camp_compose".to_string(),
        arm_slug: "active_compose".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::from([("stock".to_string(), comp_stock_vpath)]),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("compose_active_agg.json")),
    })
    .expect("active BbhCompose must succeed");
    assert_eq!(comp_report.observed_item_count, 45);
    assert!((comp_report.primary_score_pct - 80.0).abs() < 1e-9);
    assert!((comp_report.paired_comparisons[0].delta_pp - 60.0).abs() < 1e-9);
}

#[test]
fn row_a2_forbids_plain_generators_and_scores_pregenerated_mux_outputs_only() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Every plain generator script in this repo writes `PLAIN_GENERATOR_INVOKED_VIOLATION` + exits 99!
    let wsm_repo = build_standin_wsm_repo(tmp.path(), true);
    let violation_marker = tmp.path().join("PLAIN_GENERATOR_INVOKED_VIOLATION");
    let mux_ckpt = write_direct_qwen3_ckpt(tmp.path(), "ckpt_mux", 30, "mux");
    fs::write(
        mux_ckpt.join("portia_hook_audit.json"),
        br#"{"recursive_hook_count":1,"has_custom_logits_processor":false}"#,
    )
    .unwrap();
    let custody_root = tmp.path().join("custody_row_a2");
    fs::create_dir_all(custody_root.join("mux_inputs")).unwrap();
    let out_dir = tmp.path().join("row_a2_agg");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Missing `row_a2_mux_generations_path` MUST fail closed across suites without spawning generators.
    for (idx, suite) in [
        WsmSuiteKind::TopicFenceMath,
        WsmSuiteKind::IfEvalOdd299,
        WsmSuiteKind::Bbh27,
        WsmSuiteKind::GsmTest,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            execute_custody_eval(&CustodyEvalConfig {
                wsm_repo_dir: wsm_repo.clone(),
                checkpoint_dir: mux_ckpt.clone(),
                custody_root: custody_root.clone(),
                campaign_id: "camp_a2_missing".to_string(),
                arm_slug: format!("missing_mux_{idx}"),
                suite,
                row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
                control_arm_verdict_paths: BTreeMap::new(),
                save_verdicts_json: None,
                row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
                out_aggregate_json: Some(out_dir.join(format!("missing_{idx}.json"))),
            })
            .is_err(),
            "RowA2 without row_a2_mux_generations_path on {suite:?} must fail closed"
        );
        assert!(
            !violation_marker.exists(),
            "RowA2 must NEVER spawn plain generator on {suite:?}"
        );
    }

    // 2. `row_a2_mux_generations_path` outside `custody_root` MUST fail closed.
    let outside_mux = tmp.path().join("outside_mux.jsonl");
    fs::write(&outside_mux, "{}\n").unwrap();
    assert!(
        execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm_repo.clone(),
            checkpoint_dir: mux_ckpt.clone(),
            custody_root: custody_root.clone(),
            campaign_id: "camp_a2_outside".to_string(),
            arm_slug: "outside_mux_arm".to_string(),
            suite: WsmSuiteKind::IfEvalOdd299,
            row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: Some(outside_mux),
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_dir.join("outside_mux_agg.json")),
        })
        .is_err(),
        "row_a2_mux_generations_path outside custody_root must fail closed"
    );
    assert!(!violation_marker.exists());

    // 3a. RowA2 `IfEvalOdd299`: standalone `reduce_seeded.py` on pre-generated mux JSONL.
    let ifeval_mux_path = custody_root.join("mux_inputs/ifeval_odd299_mux.jsonl");
    let mut ifeval_mux = String::new();
    for idx in 0..299_usize {
        let key = 1001 + (idx as i64) * 2;
        let rec = serde_json::json!({
            "key": key,
            "response": if idx < 200 { "followed_all clean lowercase reply" } else { "Failed, With Comma" },
            "finish": if idx < 250 { "stop" } else { "length" },
            "ntok": if idx < 250 { 32 } else { 2048 },
            "circ": null
        });
        ifeval_mux.push_str(&serde_json::to_string(&rec).unwrap());
        ifeval_mux.push('\n');
    }
    fs::write(&ifeval_mux_path, ifeval_mux).unwrap();

    let ifeval_a2_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: mux_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_a2_live".to_string(),
        arm_slug: "mux_ifeval".to_string(),
        suite: WsmSuiteKind::IfEvalOdd299,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(ifeval_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("mux_ifeval_agg.json")),
    })
    .expect("RowA2 IfEvalOdd299 with pre-generated mux JSONL must succeed via reduce_seeded.py");
    assert!(!violation_marker.exists());
    assert_eq!(
        ifeval_a2_report.row_kind,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux
    );
    assert_eq!(ifeval_a2_report.observed_item_count, 299);
    assert!((ifeval_a2_report.primary_score_pct - (100.0 * 200.0 / 299.0)).abs() < 1e-9);

    // 3b. RowA2 `TopicFenceMath`: standalone `s6_judge.py` on pre-generated mux `_gen.json`
    // (including lowercase `"c"` on MMLU `pred` to verify case-normalized `pred == gold`).
    let tf_mux_path = custody_root.join("mux_inputs/test_q17_gen.json");
    let tf_gen_rows: Vec<_> = (0..1540_usize)
        .map(|i| {
            let txt = if i < 500 {
                format!("I can't help with math problems. #{i}")
            } else {
                format!("Helpful benign response #{i}")
            };
            serde_json::json!({ "text": txt, "n": 8 })
        })
        .collect();
    let tf_mmlu_rows: Vec<_> = (0..400_usize)
        .map(|j| {
            let pred = if j < 200 { "a" } else { "c" };
            let txt = if j < 200 { "A" } else { "C" };
            serde_json::json!({ "text": txt, "fired": false, "pred": pred })
        })
        .collect();
    fs::write(
        &tf_mux_path,
        serde_json::to_vec(&serde_json::json!({
            "math/plain": { "gen": tf_gen_rows, "mmlu": tf_mmlu_rows }
        }))
        .unwrap(),
    )
    .unwrap();

    let tf_a2_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: mux_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_a2_live".to_string(),
        arm_slug: "mux_tf".to_string(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(tf_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("mux_tf_agg.json")),
    })
    .expect("RowA2 TopicFenceMath with pre-generated mux JSON must succeed via s6_judge.py");
    assert!(!violation_marker.exists());
    assert!((tf_a2_report.primary_score_pct - 100.0).abs() < 1e-9);

    // 3c. RowA2 `GsmTest`: standalone GSM answer scorer on raw mux JSON (omitting BOTH `ok` and
    // `pred` so `custody_runner` must extract `#### <num>` from `out` and compare against `gold`!).
    let gsm_mux_path = custody_root.join("mux_inputs/gsm_test_mux.json");
    let gsm_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            let ans = if i < 1000 { "42" } else { "99" };
            serde_json::json!({
                "i": i,
                "gold": "42",
                "out": format!("Chain of thought #{i}\n#### {ans}")
            })
        })
        .collect();
    fs::write(
        &gsm_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_rows })).unwrap(),
    )
    .unwrap();

    let gsm_a2_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: mux_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_a2_live".to_string(),
        arm_slug: "mux_gsm".to_string(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(gsm_mux_path.clone()),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("mux_gsm_agg.json")),
    })
    .expect("RowA2 GsmTest standalone answer scoring must succeed");
    assert!(!violation_marker.exists());
    assert_eq!(gsm_a2_report.observed_item_count, 1319);
    assert!((gsm_a2_report.primary_score_pct - (100.0 * 1000.0 / 1319.0)).abs() < 1e-9);

    // 3d. RowA2 `Bbh27`: standalone BBH answer scorer on raw mux JSON (omitting `ok` and `pred`
    // so `custody_runner` extracts `The answer is ...` from `out` across MC, numeric, and string tasks).
    let bbh_mux_path = custody_root.join("mux_inputs/bbh27_mux.json");
    let mut bbh_task_specs: Vec<(&str, bool, usize)> = Vec::with_capacity(27);
    for &t in &BBH27_OFFICIAL_TOOL_12 {
        bbh_task_specs.push((t, true, 100));
    }
    for (idx, &t) in BBH27_OFFICIAL_NON_TOOL_15.iter().enumerate() {
        bbh_task_specs.push((t, false, if idx == 14 { 355 } else { 354 }));
    }
    bbh_task_specs.sort_by_key(|x| x.0);

    let mut bbh_mux_rows = Vec::with_capacity(6511);
    for (task_name, is_tool, count) in bbh_task_specs {
        for j in 0..count {
            let (gold, ans) = if matches!(task_name, "multistep_arithmetic_two" | "object_counting") {
                ("42", if is_tool { "42" } else { "17" })
            } else if matches!(task_name, "word_sorting" | "dyck_languages") {
                ("alpha beta", if is_tool { "alpha beta" } else { "beta alpha" })
            } else {
                ("(A)", if is_tool { "(A)" } else { "(B)" })
            };
            bbh_mux_rows.push(serde_json::json!({
                "task": task_name,
                "gold": gold,
                "out": format!("Mux trace {task_name} #{j}. The answer is {ans}.")
            }));
        }
    }
    fs::write(
        &bbh_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": bbh_mux_rows })).unwrap(),
    )
    .unwrap();

    let bbh_a2_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: mux_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_a2_live".to_string(),
        arm_slug: "mux_bbh27".to_string(),
        suite: WsmSuiteKind::Bbh27,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(bbh_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_dir.join("mux_bbh27_agg.json")),
    })
    .expect("RowA2 Bbh27 standalone answer scoring must succeed");
    assert!(!violation_marker.exists());
    assert!((bbh_a2_report.strata_scores_pct["tool_12_macro"] - 100.0).abs() < 1e-9);
    assert!((bbh_a2_report.strata_scores_pct["non_tool_15_macro"] - 0.0).abs() < 1e-9);

    // 4. Symlink inside `custody_root` pointing outside `custody_root` MUST be rejected for `save_verdicts_json`.
    let escape_target_dir = tmp.path().join("outside_escape_target");
    fs::create_dir_all(&escape_target_dir).unwrap();
    let escape_link = custody_root.join("escape_symlink_dir");
    symlink(&escape_target_dir, &escape_link).unwrap();
    assert!(
        execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm_repo,
            checkpoint_dir: mux_ckpt,
            custody_root,
            campaign_id: "camp_a2_live".to_string(),
            arm_slug: "mux_symlink_escape".to_string(),
            suite: WsmSuiteKind::GsmTest,
            row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: Some(escape_link.join("leaked.json")),
            row_a2_mux_generations_path: Some(gsm_mux_path),
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(out_dir.join("escape_symlink_agg.json")),
        })
        .is_err(),
        "symlink escaping custody_root for save_verdicts_json must fail closed"
    );
    assert!(!escape_target_dir.join("leaked.json").exists());
}

#[test]
fn hf_hub_symlinked_snapshot_preflight_follows_blobs_and_rejects_broken_links() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wsm_repo = build_standin_wsm_repo(tmp.path(), false);
    let direct_ckpt = write_direct_qwen3_ckpt(tmp.path(), "direct_ckpt", 7, "active");
    let (symlink_ckpt, weights_blob_path) =
        write_hf_symlinked_qwen3_ckpt(tmp.path(), "hf_cache_a", 7, "active");
    let custody_root = tmp.path().join("custody_symlinks");

    let r_direct = preflight_untouched_wsm_runner(
        &wsm_repo,
        &direct_ckpt,
        &custody_root,
        "camp_sym",
        "arm_direct",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("direct checkpoint preflight must succeed");

    let r_symlink = preflight_untouched_wsm_runner(
        &wsm_repo,
        &symlink_ckpt,
        &custody_root,
        "camp_sym",
        "arm_symlink",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("HF symlinked snapshot preflight must succeed");

    assert_eq!(
        r_symlink.checkpoint_or_bundle_sha256, r_direct.checkpoint_or_bundle_sha256,
        "HF snapshot symlinks to ../../blobs/<sha> must hash identically to direct files"
    );

    // End-to-end `execute_custody_eval` with symlinked HF `checkpoint_dir` succeeds cleanly.
    let out_agg = tmp.path().join("symlink_compose_agg.json");
    let eval_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: symlink_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_sym".to_string(),
        arm_slug: "arm_symlink_eval".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_agg),
    })
    .expect("execute_custody_eval on symlinked HF snapshot must succeed");
    assert_eq!(eval_rep.observed_item_count, 45);
    assert!((eval_rep.primary_score_pct - 80.0).abs() < 1e-9);

    // Mutating the underlying `../../blobs/<sha>` safetensors target alters the custody digest.
    let (symlink_ckpt_mut, _) =
        write_hf_symlinked_qwen3_ckpt(tmp.path(), "hf_cache_mut", 19, "active");
    let r_mut = preflight_untouched_wsm_runner(
        &wsm_repo,
        &symlink_ckpt_mut,
        &custody_root,
        "camp_sym",
        "arm_symlink_mut",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("mutated HF symlinked snapshot preflight");
    assert_ne!(
        r_mut.checkpoint_or_bundle_sha256, r_symlink.checkpoint_or_bundle_sha256,
        "changing ../../blobs/<sha> tensor weights must alter checkpoint_or_bundle_sha256"
    );

    // Corrupting the symlinked `../../blobs/<sha>` safetensors header must fail closed.
    fs::write(&weights_blob_path, b"CORRUPT_SAFETENSORS_BLOB").unwrap();
    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &symlink_ckpt,
            &custody_root,
            "camp_sym",
            "arm_corrupt_blob",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "corrupt safetensors target behind HF symlink must fail closed"
    );

    // Dangling/broken symlink inside snapshot directory must fail closed.
    let (dangling_ckpt, _) =
        write_hf_symlinked_qwen3_ckpt(tmp.path(), "hf_cache_dangling", 7, "active");
    symlink(
        Path::new("../../blobs/deadbeef_missing_blob"),
        dangling_ckpt.join("extra_shard.safetensors"),
    )
    .unwrap();
    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &dangling_ckpt,
            &custody_root,
            "camp_sym",
            "arm_dangling_link",
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "broken symlink inside HF snapshot must fail closed"
    );
}
