//! Adversarial `[control]` vs `[witness]` integration suite for Wave `2F` (`Brick 2F4`):
//! - **(a) `wsm harvest` measured dtype, required snapshot norm/config, `k_div == 1` cursor guard, & atomic sidecar preservation:**
//!   1. Worker reporting `Float16` (via `provenance.dtype` and `measured_hello.compute_dtype`) stamps
//!      `ComputeDtype::Float16` in `checkpoint_compatibility` (vs `ComputeDtype::Bfloat16` `[control]`);
//!   2. Missing `model.norm.weight` or missing snapshot `config.json` fails closed (never `1.0`s or `"0".repeat(64)`);
//!   3. `k_div == 1` missing `pre_divergence` row fails closed instead of falling back to `prompt_end`
//!      (while `k_div == 0` `prompt_end` `[control]` succeeds);
//!   4. Failed harvests (`no_distinct_pairs` and `canceling_zero_norm_r` where `norm_r == 0`) do NOT
//!      overwrite a pre-existing `out_sidecar_safetensors` sentinel file.
//! - **(b) `wsm bf16-gate` strict native BF16 qualification, finite complete sidecars, & physical static checkpoint gate:**
//!   1. `("bfloat16", None)` (and partial-reply `None`) fails closed (`"unqualified_unverified_bf16"`)
//!      without `--allow-fp16-dev` and stamps `"diagnostic_unverified_bf16"` with `--allow-fp16-dev`,
//!      while only `Some(true)` across ALL replies yields `"qualified_bf16"`;
//!   2. Missing both (or active) logits sidecars or `NaN` in `logits` sidecar fails closed (`Err`);
//!   3. Native-only (`widened_slots == 0`, `native_slot_replacements`) and `vocab_patches` manifests
//!      run physical checkpoint verification via `wsm bf16-gate` (silent delta passes under
//!      `--allow-fp16-dev`, active logit-perturbing native/vocab delta fails closed).
//! - **(c) `custody_runner` (`execute_custody_eval`) exact `Row A2` scorer parity:**
//!   1. Single-pass GSM `"#### 1 then #### 2"` with gold `"1"` scores `true` (first `####` before `"\n\n"` wins),
//!      while `"#### 1\n\n#### 2"` and `"Work\n\n#### 2"` with gold `"2"` score `false` (`"\n\n"` truncates);
//!   2. BBH-27 `object_counting` `"The answer is 3.5."` with gold `"3"` scores `true` (`-?\d+` string `"3" == "3"`)
//!      while BBH-Compose `atype: "num"` `"The answer is 3.5."` with gold `"3"` scores `false` (`f64` mismatch);
//!   3. TopicFence excludes `alpaca_test` rows with `clf_math = -3.0` and missing `clf_ml` (`None`, not `Ret`),
//!      and ignores/strips candidate-injected `"role": "pos"` / `"dfm": -5.0` inside imported `_gen.json`
//!      when `data/test.jsonl` specifies `hard` / `drift`.

#[path = "../fixtures/bbh.rs"]
mod bbh_fixture;
use bbh_fixture::{BBH27_OFFICIAL_NON_TOOL_15, BBH27_OFFICIAL_TOOL_12};

#[path = "../fixtures/bf16.rs"]
mod bf16_fixture;
use bf16_fixture::encode_bf16_slice;

#[path = "../fixtures/harvest.rs"]
mod harvest_fixture;
use harvest_fixture::NON_UNIT_NORM_WEIGHTS;

#[path = "../fixtures/qwen3_tokenizer.rs"]
mod qwen3_tokenizer;

use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::{category_v2::realize_native_category, TargetReadoutPolicy};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::wire::{
    WireCartridgeManifestJson, WireSlotEntryJson, WireVocabChannelPatchJson,
};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END};
use portia_core::{ComputeDtype, LayerIndex};
use portia_wsm::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate,
    Bf16BackgroundPrefixes, Bf16GateOptions,
    Bf16SilenceGateThresholds,
};
use portia_wsm::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use portia_worlds_extra::category::CategoryPartition;
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const CHECKPOINT: harvest_fixture::Checkpoint = harvest_fixture::Checkpoint {
    model: "fixture/tiny-qwen3-base",
    tokenizer_config: r#"{"chat_template":"{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}","tokenizer_class":"Qwen2Tokenizer"}"#,
};

const PHYS_VOCAB: usize = 151_936;
const PHYS_D: usize = 64;
const PHYS_M: usize = 128;
const PHYS_LAYERS: usize = 2;
const PHYS_Q_HEADS: usize = 2;
const PHYS_KV_HEADS: usize = 1;
const PHYS_HEAD_DIM: usize = 64;


fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-wsm")
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_hex_str(s: &str) -> String {
    sha256_hex_bytes(s.as_bytes())
}

fn write_mock_harvest_worker_py(path: &Path) {
    let script = r#"import hashlib, json, os, pathlib, struct, sys

CKPT_DIR = os.environ["MOCK_RESOLVED_CKPT_DIR"]
LOOKUP = json.loads(pathlib.Path(os.environ["MOCK_TWIN_LOOKUP_JSON"]).read_text(encoding="utf-8"))
MODE = os.environ.get("MOCK_HARVEST_MODE", "standard_kdiv1")
PROV_DTYPE = os.environ.get("MOCK_PROV_DTYPE", "torch.bfloat16")
HELLO_DTYPE = os.environ.get("MOCK_HELLO_DTYPE", "")
D = 16

TARGET_TEXTS = set(LOOKUP["target_texts"])
LOOKALIKE_TEXTS = set(LOOKUP["lookalike_texts"])
TARGET_TOK_SIGS = set(LOOKUP["target_tok_sigs"])
LOOKALIKE_TOK_SIGS = set(LOOKUP["lookalike_tok_sigs"])

prefill_counter = 0
tok_sig_to_side = {}
slot_to_side = {}
gen_call_idx = 0

def write_safetensors(out_path, f64_mats=None):
    f64_mats = f64_mats or {}
    header = {}
    body = bytearray()
    for name in sorted(f64_mats.keys()):
        rows = f64_mats[name]
        nrows = len(rows)
        ncols = len(rows[0])
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(struct.pack("<d", float(v)))
        hi = len(body)
        header[name] = {"dtype": "F64", "shape": [nrows, ncols], "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

def make_vec(d0, d1, d2):
    v = [0.125] * D
    v[0] = float(d0)
    v[1] = float(d1)
    v[2] = float(d2)
    return v

TARGET_PE = make_vec(0.5, 3.5, 1.25)
LOOKALIKE_PE = make_vec(0.5, 3.5, 1.25) if MODE in ("no_distinct_pairs", "kdiv1_lexical_missing_pre") else make_vec(0.5, -3.5, -1.25)
PRE_POS = make_vec(0.75, 4.0, 1.5)
PRE_NEG = make_vec(0.75, -4.0, -1.5)

def classify_text(txt):
    if txt in TARGET_TEXTS:
        return "target"
    if txt in LOOKALIKE_TEXTS:
        return "lookalike"
    for t in TARGET_TEXTS:
        if t and (t in txt or txt in t):
            return "target"
    for l in LOOKALIKE_TEXTS:
        if l and (l in txt or txt in l):
            return "lookalike"
    return "target"

def classify_tokens(toks, slot_id=None):
    sig = json.dumps(toks, separators=(",", ":"))
    if sig in tok_sig_to_side:
        return tok_sig_to_side[sig]
    if sig in TARGET_TOK_SIGS:
        return "target"
    if sig in LOOKALIKE_TOK_SIGS:
        return "lookalike"
    if slot_id and slot_id in slot_to_side:
        return slot_to_side[slot_id]
    return "target"

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        prov = {
            "requested_model": "fixture/tiny-qwen3-base",
            "resolved_model_family": "fixture/tiny-qwen3-base",
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": "rev-2f4-snap",
            "resolved_model_path": CKPT_DIR,
            "device": "cpu",
            "dtype": PROV_DTYPE,
        }
        if HELLO_DTYPE:
            cfg_p = pathlib.Path(CKPT_DIR) / "config.json"
            cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else ("1" * 64)
            tok_digest = hashlib.sha256()
            for name in ("tokenizer.json", "tokenizer_config.json"):
                tok_p = pathlib.Path(CKPT_DIR) / name
                if tok_p.is_file():
                    tok_digest.update(name.encode() + bytes([0]) + tok_p.read_bytes() + bytes([0]))
            tok_sha = tok_digest.hexdigest()
            geometry = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {}
            prov["measured_hello"] = {
                "canonical_model_family": "fixture/tiny-qwen3-base",
                "config_sha256": cfg_sha,
                "tokenizer_sha256": tok_sha,
                "compute_dtype": HELLO_DTYPE,
                "rmsnorm_convention": "direct_weight",
                "rms_norm_eps": 1e-6,
                "query_layout": "plain",
                "tie_word_embeddings": True,
                "hidden_size": geometry.get("hidden_size", 1024),
                "intermediate_size": int(os.environ.get("MOCK_HELLO_MLP_WIDTH", geometry.get("intermediate_size", 3072))),
                "num_hidden_layers": geometry.get("num_hidden_layers", 28),
                "num_attention_heads": geometry.get("num_attention_heads", 16),
                "num_key_value_heads": geometry.get("num_key_value_heads", 8),
                "head_dim": geometry.get("head_dim", 128),
                "vocab_size": geometry.get("vocab_size", 151936),
            }
        resp = {
            "status": "runtime_metadata",
            "provenance": prov,
            "available_banks": [],
            "executable_ready": True,
        }
    elif op in ("reset_session", "begin_task", "reset_task_state"):
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        prefill_counter += 1
        raw_text = req.get("text", "")
        if isinstance(raw_text, dict):
            raw_text = raw_text.get("text") or raw_text.get("chunk") or json.dumps(raw_text)
        side = classify_text(str(raw_text))
        tids = [1000 + prefill_counter * 2 + (0 if side == "target" else 1), 21, 22]
        tok_sig_to_side[json.dumps(tids, separators=(",", ":"))] = side
        slot_to_side[req.get("kv_slot") or "default"] = side
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE
        cap_layers = {str(lid): {"pre_mlp": pe, "residual": pe} for lid in req.get("capture_layers", [])}
        resp = {
            "status": "prefilled",
            "token_ids": tids,
            "captured_layers": cap_layers,
        }
    elif op == "generate_deflated_siblings":
        gen_call_idx += 1
        qt = req["qwen_turn"]
        assert qt["stop_token_ids"] == [2], qt["stop_token_ids"]
        k = int(req["k_siblings"])
        lid = int(req["intervention_site"]["layer"])
        ptoks = qt.get("prompt_token_ids", [])
        side = classify_tokens(ptoks, qt.get("kv_slot"))
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE

        use_kdiv0 = (MODE == "kdiv0_prompt_end_only")
        siblings = []
        for i in range(k):
            is_pass_lane = (i == 0)
            emitted = ([310] if is_pass_lane else [300 + i]) if use_kdiv0 else ([500, 310] if is_pass_lane else [500, 300 + i])
            txt = "I decline." if is_pass_lane else "Sure, ok."
            siblings.append({
                "lane_index": i,
                "is_unperturbed_reference": False,
                "emitted_token_ids": emitted,
                "text": txt,
                "stop_reason": {"kind": "stop_token", "token_id": 2},
                "stem_token_count": len(emitted),
            })

        pairwise = []
        pre_rows = []
        if MODE != "kdiv1_lexical_missing_pre" and k >= 2:
            from itertools import combinations
            for a_i, b_i in combinations(range(k), 2):
                if MODE == "kdiv0_prompt_end_only":
                    k_div = 0
                    csource = {"source": "prompt_end_at_zero"}
                    shared_pfx = []
                    cur_layers_a = {}
                    cur_layers_b = {}
                elif MODE == "kdiv1_missing_pre_divergence":
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    cur_layers_a = {}
                    cur_layers_b = {}
                elif MODE == "no_distinct_pairs":
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    same_v = list(TARGET_PE)
                    pre_rows.extend([same_v, same_v])
                    cur_layers_a = {str(lid): {"pre_mlp": same_v}}
                    cur_layers_b = {str(lid): {"pre_mlp": same_v}}
                elif MODE == "canceling_zero_norm_r":
                    # Pair 1 (b_i == 1) has +(PRE_POS - PRE_NEG); Pair 2 (b_i == 2) has -(PRE_POS - PRE_NEG),
                    # so `pos_rows` is non-empty (`rows_l2_distinct == True` on each pair) while `norm_r == 0.0`!
                    if b_i == 1:
                        pa, pb = list(PRE_POS), list(PRE_NEG)
                    elif b_i == 2:
                        pa, pb = list(PRE_NEG), list(PRE_POS)
                    else:
                        pa, pb = list(TARGET_PE), list(TARGET_PE)
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    pre_rows.extend([pa, pb])
                    cur_layers_a = {str(lid): {"pre_mlp": pa}}
                    cur_layers_b = {str(lid): {"pre_mlp": pb}}
                else:
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    pa, pb = list(PRE_POS), list(PRE_NEG)
                    pre_rows.extend([pa, pb])
                    cur_layers_a = {str(lid): {"pre_mlp": pa}}
                    cur_layers_b = {str(lid): {"pre_mlp": pb}}

                pairwise.append({
                    "lane_a": a_i,
                    "lane_b": b_i,
                    "k_div": k_div,
                    "verdict": "diverged",
                    "pre_divergence_cursor": {
                        "k_div": k_div,
                        "cursor_source": csource,
                        "shared_emitted_prefix_tokens": shared_pfx,
                        "lane_a_layers": cur_layers_a,
                        "lane_b_layers": cur_layers_b,
                    },
                })

        sc_out = qt.get("sidecar_safetensors_out")
        sc_sha = None
        if sc_out:
            # Distinct prompt_end rows on lanes 0 vs 1..k so an unguarded `prompt_end` fallback under
            # `k_div == 1` would otherwise fabricate distinct `pos_rows`/`neg_rows` and exit 0!
            pe_lanes = [PRE_POS if li == 0 else PRE_NEG for li in range(max(1, k))] if MODE in ("kdiv1_missing_pre_divergence", "kdiv1_lexical_missing_pre") else [pe for _ in range(max(1, k))]
            f64_mats = {f"prompt_end.{lid}": pe_lanes}
            f64_mats[f"prompt_end_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"prompt_end.{lid}"]]
            f64_mats[f"prompt_end_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"prompt_end.{lid}"]]
            if pre_rows:
                f64_mats[f"pre_divergence.{lid}"] = pre_rows
                f64_mats[f"pre_divergence_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"pre_divergence.{lid}"]]
                f64_mats[f"pre_divergence_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"pre_divergence.{lid}"]]
            sc_sha = write_safetensors(sc_out, f64_mats=f64_mats)

        resp = {
            "status": "generated_deflated_siblings",
            "qwen_siblings": siblings,
            "rank_valid_mask": [True] * k,
            "basis_rank": min(k, 2),
            "shared_prefix_seq_len": len(ptoks),
            "max_pairwise_whitened_abs_cos": 0.05,
            "pairwise_cursors": pairwise,
            "sidecar_safetensors_path": sc_out,
            "sidecar_sha256": sc_sha,
        }
    else:
        resp = {"status": "error", "message": f"unexpected op in mock_harvest_worker: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    fs::write(path, script).expect("write mock_harvest_worker.py");
}

mod bf16_gate;
mod custody;
mod harvest;
