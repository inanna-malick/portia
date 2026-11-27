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

use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::compile_category_v2_bundle;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::wire::{
    WireCartridgeManifestJson, WireSlotEntryJson, WireVocabChannelPatchJson,
};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END};
use portia_core::{ComputeDtype, LayerIndex};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_lab::lab_cli::wsm_cli::format_qwen3_wsm_prompt;
use portia_lab::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate_with_options,
    Bf16SilenceGateThresholds,
};
use portia_lab::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_lab::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use portia_nursery::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind,
    CategoryPartition, DiscourseTwinRecipe, LatentRootId, PrimaryCategoryRenderer,
    ReductionTwinRecipe, TwinTargetSide,
};
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const HARVEST_D: usize = 16;
const HARVEST_M: usize = 64;
const HARVEST_VOCAB: usize = 32;
const HARVEST_LAYERS: usize = 2;
const HARVEST_Q_HEADS: usize = 2;
const HARVEST_KV_HEADS: usize = 1;
const HARVEST_HEAD_DIM: usize = 8;

const PHYS_VOCAB: usize = 151_936;
const PHYS_D: usize = 64;
const PHYS_M: usize = 128;
const PHYS_LAYERS: usize = 2;
const PHYS_Q_HEADS: usize = 2;
const PHYS_KV_HEADS: usize = 1;
const PHYS_HEAD_DIM: usize = 64;

const NON_UNIT_NORM_WEIGHTS: [f64; HARVEST_D] = [
    1.25, 1.5, 1.75, 2.0, 0.75, 2.25, 1.125, 1.875, 1.375, 1.625, 2.5, 0.875, 1.4375, 1.9375,
    2.125, 1.3125,
];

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

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-lab")
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_hex_str(s: &str) -> String {
    sha256_hex_bytes(s.as_bytes())
}

fn f32_to_bf16_le_bytes(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    let bf16_bits = if v.is_nan() {
        0x7FC0_u16
    } else {
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    };
    bf16_bits.to_le_bytes()
}

fn encode_bf16_f64_slice(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v as f32));
    }
    out
}

fn encode_bf16_f32_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v));
    }
    out
}

/// Write a tiny synthetic `Qwen3` snapshot directory with configurable `config.json` and `model.norm.weight`
/// presence so missing-config and missing-norm fail-closed paths can be isolated independently.
fn write_harvest_qwen3_ckpt(dir: &Path, include_config: bool, include_norm: bool) {
    fs::create_dir_all(dir).expect("create harvest synthetic checkpoint dir");

    if include_config {
        let cfg = serde_json::json!({
            "_name_or_path": "Qwen/Qwen3-0.6B-Base",
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "eos_token_id": 2,
            "head_dim": HARVEST_HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": HARVEST_D,
            "initializer_range": 0.02,
            "intermediate_size": HARVEST_M,
            "max_position_embeddings": 2048,
            "model_type": "qwen3",
            "num_hidden_layers": HARVEST_LAYERS,
            "num_attention_heads": HARVEST_Q_HEADS,
            "num_key_value_heads": HARVEST_KV_HEADS,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": true,
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "vocab_size": HARVEST_VOCAB,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
        )
        .expect("write config.json");
    }

    let mut vocab_map = serde_json::Map::new();
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut extra = 0_u32;
    for (b, &is_direct) in direct.iter().enumerate() {
        let ch = if is_direct {
            char::from_u32(b as u32).expect("valid char")
        } else {
            let c = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
            c
        };
        vocab_map.insert(ch.to_string(), serde_json::json!(b));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": vocab_map,
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).expect("serialize tokenizer.json"),
    )
    .expect("write tokenizer.json");
    fs::write(
        dir.join("tokenizer_config.json"),
        br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
    )
    .expect("write tokenizer_config.json");

    let embed: Vec<f64> = (0..HARVEST_VOCAB * HARVEST_D)
        .map(|i| (((i * 11 + 3) % 23) as f64 - 11.0) * 0.0625)
        .collect();
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![(
        "model.embed_tokens.weight".to_string(),
        vec![HARVEST_VOCAB, HARVEST_D],
        encode_bf16_f64_slice(&embed),
    )];
    if include_norm {
        raw_tensors.push((
            "model.norm.weight".to_string(),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&NON_UNIT_NORM_WEIGHTS),
        ));
    }

    let q_rows = HARVEST_Q_HEADS * HARVEST_HEAD_DIM;
    let kv_rows = HARVEST_KV_HEADS * HARVEST_HEAD_DIM;
    for l in 0..HARVEST_LAYERS {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((
            format!("{pfx}.input_layernorm.weight"),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&[1.0; HARVEST_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&[1.0; HARVEST_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![HARVEST_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; HARVEST_HEAD_DIM]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![HARVEST_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; HARVEST_HEAD_DIM]),
        ));
        let mk_mat = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let vals: Vec<f64> = (0..rows * cols)
                .map(|i| (((i * 7 + salt + l * 5) % 17) as f64 - 8.0) * 0.03125)
                .collect();
            encode_bf16_f64_slice(&vals)
        };
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_rows, HARVEST_D],
            mk_mat(q_rows, HARVEST_D, 1),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![kv_rows, HARVEST_D],
            mk_mat(kv_rows, HARVEST_D, 2),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![kv_rows, HARVEST_D],
            mk_mat(kv_rows, HARVEST_D, 3),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![HARVEST_D, q_rows],
            mk_mat(HARVEST_D, q_rows, 4),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![HARVEST_M, HARVEST_D],
            mk_mat(HARVEST_M, HARVEST_D, 5),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![HARVEST_M, HARVEST_D],
            mk_mat(HARVEST_M, HARVEST_D, 6),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![HARVEST_D, HARVEST_M],
            mk_mat(HARVEST_D, HARVEST_M, 7),
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid TensorView"),
            )
        })
        .collect();
    let meta = HashMap::from([("format".to_string(), "pt".to_string())]);
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, Some(meta)).expect("serialize model.safetensors"),
    )
    .expect("write model.safetensors");
}

fn build_harvest_twin_prompt_lookup(ckpt_dir: &Path, seed: u64, roots: usize) -> serde_json::Value {
    let ckpt_enc = HfPlainBpeEncoder::from_model_or_cache(&ckpt_dir.to_string_lossy()).ok();
    let hub_enc = HfPlainBpeEncoder::from_model_or_cache("Qwen/Qwen3-0.6B-Base").ok();
    let mut target_texts = Vec::new();
    let mut lookalike_texts = Vec::new();
    let mut target_tok_sigs = Vec::new();
    let mut lookalike_tok_sigs = Vec::new();

    for root_idx in 0..roots {
        let domain = if root_idx.is_multiple_of(2) {
            CategoryDomainKind::Discourse
        } else {
            CategoryDomainKind::Reduction
        };
        let step = root_idx / 2;
        let root_id = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            domain,
            seed,
            root_idx as u64,
        );
        let pair = match domain {
            CategoryDomainKind::Discourse => {
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                generate_discourse_twin_pair(root_id, recipe)
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                generate_reduction_twin_pair(root_id, recipe)
            }
        };
        let pick_right = matches!(pair.target_side(), Some(TwinTargetSide::Right));
        let (tgt_w, mut tgt_t, look_w, mut look_t) = if pick_right {
            (
                &pair.right,
                pair.right_tape.reset_for_replay(),
                &pair.left,
                pair.left_tape.reset_for_replay(),
            )
        } else {
            (
                &pair.left,
                pair.left_tape.reset_for_replay(),
                &pair.right,
                pair.right_tape.reset_for_replay(),
            )
        };
        let tgt_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(tgt_w, &mut tgt_t)
            .expect("render target world");
        let look_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(look_w, &mut look_t)
            .expect("render lookalike world");
        let tgt_fmt = format_qwen3_wsm_prompt("Qwen/Qwen3-0.6B-Base", &tgt_r.user_prompt, "");
        let look_fmt = format_qwen3_wsm_prompt("Qwen/Qwen3-0.6B-Base", &look_r.user_prompt, "");

        for enc in [&ckpt_enc, &hub_enc].into_iter().flatten() {
            if let Ok(ids) = enc.encode_plain(&tgt_fmt) {
                let v = ids.into_vec();
                target_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
            if let Ok(ids) = enc.encode_plain(&look_fmt) {
                let v = ids.into_vec();
                lookalike_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
        }
        target_texts.push(tgt_fmt);
        lookalike_texts.push(look_fmt);
    }

    serde_json::json!({
        "target_texts": target_texts,
        "lookalike_texts": lookalike_texts,
        "target_tok_sigs": target_tok_sigs,
        "lookalike_tok_sigs": lookalike_tok_sigs,
    })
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
            "requested_model": "Qwen/Qwen3-0.6B-Base",
            "resolved_model_family": "Qwen/Qwen3-0.6B-Base",
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": "rev-2f4-snap",
            "resolved_model_path": CKPT_DIR,
            "device": "cpu",
            "dtype": PROV_DTYPE,
        }
        if HELLO_DTYPE:
            cfg_p = pathlib.Path(CKPT_DIR) / "config.json"
            tok_p = pathlib.Path(CKPT_DIR) / "tokenizer.json"
            cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else ("1" * 64)
            tok_sha = hashlib.sha256(tok_p.read_bytes()).hexdigest() if tok_p.is_file() else ("2" * 64)
            prov["measured_hello"] = {
                "canonical_model_family": "Qwen/Qwen3-0.6B-Base",
                "config_sha256": cfg_sha,
                "tokenizer_sha256": tok_sha,
                "compute_dtype": HELLO_DTYPE,
                "rmsnorm_convention": "direct_weight",
                "rms_norm_eps": 1e-6,
                "query_layout": "plain",
                "tie_word_embeddings": True,
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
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
            "captured_pre_mlp": pe if cap_layers else None,
        }
    elif op == "generate_deflated_siblings":
        gen_call_idx += 1
        qt = req["qwen_turn"]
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
                "stop_reason": "im_end_151645",
                "raw_stop_token_id": 151645,
                "stem_token_count": len(emitted),
            })

        pairwise = []
        pre_rows = []
        if MODE != "kdiv1_lexical_missing_pre" and k >= 2:
            for b_i in range(1, k):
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
                    "lane_a": 0,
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
            if pre_rows:
                f64_mats[f"pre_divergence.{lid}"] = pre_rows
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

#[test]
fn test_a_wsm_harvest_fp16_compat_missing_ckpt_norm_kdiv1_guard_and_sentinel_preservation() {
    let tmp = tempfile::tempdir().expect("create harvest test tempdir");
    let ckpt_dir = tmp.path().join("snap_full_valid");
    write_harvest_qwen3_ckpt(&ckpt_dir, true, true);

    let mock_py = tmp.path().join("mock_harvest_worker.py");
    write_mock_harvest_worker_py(&mock_py);

    let seed = 20_261_126_u64;
    let lookup_path = tmp.path().join("twin_lookup.json");
    fs::write(
        &lookup_path,
        serde_json::to_vec(&build_harvest_twin_prompt_lookup(&ckpt_dir, seed, 4))
            .expect("serialize twin lookup"),
    )
    .expect("write twin_lookup.json");

    let expected_bf16_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("Qwen/Qwen3-0.6B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("bf16 snapshot compatibility key");
    let expected_fp16_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("Qwen/Qwen3-0.6B-Base"),
        ComputeDtype::Float16,
        None,
    )
    .expect("fp16 snapshot compatibility key");

    // `(a)(1)` `[control]` `Bfloat16` worker vs `[witness]` `Float16` worker (`provenance.dtype` & `measured_hello`):
    let ctrl_dir = tmp.path().join("a1_ctrl_bf16");
    fs::create_dir_all(&ctrl_dir).expect("mkdir a1_ctrl_bf16");
    let ctrl_out = Command::new(portia_lab_bin())
        .current_dir(&ctrl_dir)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_PROV_DTYPE", "torch.bfloat16")
        .args([
            "wsm",
            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "2",
            "--lanes",
            "2",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "spec.json",
            "--out-sidecar-safetensors",
            "sc.safetensors",
        ])
        .output()
        .expect("run bf16 control harvest");
    assert!(
        ctrl_out.status.success(),
        "bf16 control harvest failed:\nstderr:\n{}",
        String::from_utf8_lossy(&ctrl_out.stderr)
    );
    let ctrl_spec: CategoryV2CompileInputSpec =
        serde_json::from_slice(&fs::read(ctrl_dir.join("spec.json")).expect("read ctrl spec"))
            .expect("parse ctrl spec");
    let ctrl_compat = &ctrl_spec
        .lowered_circuit_plan_v2
        .as_ref()
        .and_then(|p| p.topology.as_ref())
        .expect("ctrl topology")
        .compatibility;
    assert_eq!(ctrl_compat, &expected_bf16_compat);
    assert_eq!(ctrl_compat.compute_dtype(), ComputeDtype::Bfloat16);

    for (sub_label, prov_dtype, hello_dtype) in [
        ("fp16_via_prov_dtype", "torch.float16", ""),
        ("fp16_via_measured_hello", "torch.bfloat16", "float16"),
    ] {
        let fp16_dir = tmp.path().join(sub_label);
        fs::create_dir_all(&fp16_dir).expect("mkdir fp16_dir");
        let fp16_out = Command::new(portia_lab_bin())
            .current_dir(&fp16_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_PROV_DTYPE", prov_dtype)
            .env("MOCK_HELLO_DTYPE", hello_dtype)
            .args([
                "wsm",
                "harvest",
                "--model",
                "Qwen/Qwen3-0.6B-Base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run fp16 witness harvest");
        assert!(
            fp16_out.status.success(),
            "fp16 harvest ({sub_label}) failed:\nstderr:\n{}",
            String::from_utf8_lossy(&fp16_out.stderr)
        );
        let fp16_spec_path = fp16_dir.join("spec.json");
        let fp16_spec: CategoryV2CompileInputSpec =
            serde_json::from_slice(&fs::read(&fp16_spec_path).expect("read fp16 spec"))
                .expect("parse fp16 spec");
        let fp16_compat = &fp16_spec
            .lowered_circuit_plan_v2
            .as_ref()
            .and_then(|p| p.topology.as_ref())
            .expect("fp16 topology")
            .compatibility;
        assert_eq!(
            fp16_compat, &expected_fp16_compat,
            "{sub_label}: harvest compatibility key must stamp ComputeDtype::Float16"
        );
        assert_eq!(fp16_compat.compute_dtype(), ComputeDtype::Float16);

        let compiled_fp16 = fp16_dir.join("compiled_fp16.json");
        let bundle_fp16 = compile_category_v2_bundle(&fp16_spec_path, false, &compiled_fp16)
            .expect("compile_category_v2_bundle on fp16 harvest");
        assert_eq!(
            bundle_fp16
                .manifest
                .checkpoint_compatibility
                .as_ref()
                .map(|c| c.compute_dtype()),
            Some(ComputeDtype::Float16),
            "{sub_label}: compiled cartridge checkpoint_compatibility must carry Float16"
        );
    }

    // `(a)(2)` `[witness]` Missing `model.norm.weight` OR missing snapshot `config.json` (even when
    // `measured_hello` is populated!) MUST fail closed rather than substituting `1.0`s or `"0".repeat(64)`:
    let ckpt_missing_norm = tmp.path().join("snap_missing_norm");
    write_harvest_qwen3_ckpt(&ckpt_missing_norm, true, false);
    let ckpt_missing_cfg = tmp.path().join("snap_missing_config");
    write_harvest_qwen3_ckpt(&ckpt_missing_cfg, false, true);

    for (bad_label, bad_ckpt, hello_dt) in [
        ("missing_norm_weight", &ckpt_missing_norm, ""),
        ("missing_config_json", &ckpt_missing_cfg, "bfloat16"),
    ] {
        let run_dir = tmp.path().join(bad_label);
        fs::create_dir_all(&run_dir).expect("mkdir bad ckpt run_dir");
        let bad_out = Command::new(portia_lab_bin())
            .current_dir(&run_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", bad_ckpt)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HELLO_DTYPE", hello_dt)
            .args([
                "wsm",
                "harvest",
                "--model",
                "Qwen/Qwen3-0.6B-Base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run bad ckpt harvest");
        assert!(
            !bad_out.status.success(),
            "wsm harvest MUST fail closed on {bad_label}, but exited 0"
        );
        assert!(
            !run_dir.join("spec.json").exists(),
            "failed harvest ({bad_label}) must not emit spec.json"
        );
        assert!(
            !run_dir.join("sc.safetensors").exists(),
            "failed harvest ({bad_label}) must not emit sc.safetensors"
        );
    }

    // `(a)(3)` `[control]` `k_div == 0` with only `prompt_end.{lid}` succeeds (via twin prompt_end),
    // whereas `[witness]` `k_div == 1` missing `pre_divergence` row MUST fail closed instead of
    // substituting `prompt_end.{lid}`!
    let k0_ctrl_dir = tmp.path().join("a3_ctrl_kdiv0_pe");
    fs::create_dir_all(&k0_ctrl_dir).expect("mkdir k0_ctrl_dir");
    let k0_ctrl_out = Command::new(portia_lab_bin())
        .current_dir(&k0_ctrl_dir)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "kdiv0_prompt_end_only")
        .args([
            "wsm",
            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "2",
            "--lanes",
            "2",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "spec.json",
            "--out-sidecar-safetensors",
            "sc.safetensors",
        ])
        .output()
        .expect("run kdiv0 prompt_end control");
    assert!(
        k0_ctrl_out.status.success(),
        "k_div == 0 prompt_end control failed:\nstderr:\n{}",
        String::from_utf8_lossy(&k0_ctrl_out.stderr)
    );

    for k1_bad_mode in ["kdiv1_missing_pre_divergence", "kdiv1_lexical_missing_pre"] {
        let k1_dir = tmp.path().join(k1_bad_mode);
        fs::create_dir_all(&k1_dir).expect("mkdir k1_dir");
        let k1_out = Command::new(portia_lab_bin())
            .current_dir(&k1_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", k1_bad_mode)
            .args([
                "wsm",
                "harvest",
                "--model",
                "Qwen/Qwen3-0.6B-Base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run kdiv1 missing pre_divergence witness");
        assert!(
            !k1_out.status.success(),
            "k_div == 1 missing pre_divergence ({k1_bad_mode}) MUST fail closed instead of falling back to prompt_end"
        );
    }

    // `(a)(4)` `[witness]` Failed harvests (`no_distinct_pairs` -> `pos_rows.is_empty()` AND
    // `canceling_zero_norm_r` -> `!pos_rows.is_empty()` with exact `norm_r == 0.0`) MUST NOT
    // overwrite a pre-existing `out_sidecar_safetensors` (or `out_spec_json`) sentinel file!
    let sentinel_sc_bytes = b"SENTINEL_EXISTING_SIDECAR_BYTES_2F4_DO_NOT_OVERWRITE";
    let sentinel_spec_bytes = br#"{"sentinel":"existing_spec_do_not_overwrite"}"#;
    for fail_mode in ["no_distinct_pairs", "canceling_zero_norm_r"] {
        let sentinel_dir = tmp.path().join(format!("a4_{fail_mode}"));
        fs::create_dir_all(&sentinel_dir).expect("mkdir sentinel_dir");
        let pre_sc = sentinel_dir.join("preexisting.safetensors");
        let pre_spec = sentinel_dir.join("preexisting_spec.json");
        fs::write(&pre_sc, sentinel_sc_bytes).expect("write sentinel sidecar");
        fs::write(&pre_spec, sentinel_spec_bytes).expect("write sentinel spec");

        let fail_out = Command::new(portia_lab_bin())
            .current_dir(&sentinel_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", fail_mode)
            .args([
                "wsm",
                "harvest",
                "--model",
                "Qwen/Qwen3-0.6B-Base",
                "--roots",
                "2",
                "--lanes",
                "3",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "preexisting_spec.json",
                "--out-sidecar-safetensors",
                "preexisting.safetensors",
            ])
            .output()
            .expect("run failed harvest against sentinel sidecar");
        assert!(
            !fail_out.status.success(),
            "failed harvest ({fail_mode}) MUST exit non-zero"
        );
        assert_eq!(
            fs::read(&pre_sc).expect("read preexisting.safetensors").as_slice(),
            sentinel_sc_bytes,
            "failed harvest ({fail_mode}) overwrote pre-existing out_sidecar_safetensors sentinel!"
        );
        assert_eq!(
            fs::read(&pre_spec)
                .expect("read preexisting_spec.json")
                .as_slice(),
            sentinel_spec_bytes,
            "failed harvest ({fail_mode}) overwrote pre-existing out_spec_json sentinel!"
        );
    }
}

fn write_mock_bf16_gate_worker_py(path: &Path) {
    let script = r#"import json, os, pathlib, struct, sys

MODE = os.environ["MOCK_BF16_MODE"]
inspect_call_count = 0

def f32_to_bf16_bytes(val):
    if val != val:
        return struct.pack("<H", 0x7FC0)
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bias = 0x7FFF + ((b >> 16) & 1)
    return struct.pack("<H", ((b + bias) >> 16) & 0xFFFF)

def write_bf16_sidecar(out_path, seq_len, inspect_layers, inject_nan_logits=False):
    logits = [[0.5] * 32 for _ in range(seq_len)]
    if inject_nan_logits:
        logits[0][3] = float("nan")
    bf16_mats = {"logits": logits}
    for lid in inspect_layers:
        bf16_mats[f"mlp_input.{lid}"] = [[0.125] * 8 for _ in range(seq_len)]
    header = {}
    body = bytearray()
    for name in sorted(bf16_mats.keys()):
        rows = bf16_mats[name]
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(f32_to_bf16_bytes(v))
        hi = len(body)
        header[name] = {"dtype": "BF16", "shape": [len(rows), len(rows[0])], "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {
            "status": "runtime_metadata",
            "provenance": {
                "requested_model": "Qwen/Qwen3-0.6B-Base",
                "resolved_model_family": "Qwen/Qwen3-0.6B-Base",
                "cartridge_mounted": False,
                "actual_model_loaded": True,
                "device": "cpu",
                "dtype": "torch.bfloat16",
            },
            "available_banks": [],
            "executable_ready": True,
        }
    elif op in ("reset_session", "begin_task", "reset_task_state"):
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "reload_cartridge":
        cp = req.get("cartridge_path")
        is_mounted = bool(cp) and str(cp).lower() != "none"
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": is_mounted,
            "cartridge_sha256": req.get("expected_sha256") if is_mounted else None,
            "mounted_banks_sha256": req.get("expected_sha256") if is_mounted else None,
            "available_banks": [],
            "has_permanent_static": is_mounted,
        }
    elif op == "inspect_bf16_forward":
        inspect_call_count += 1
        tids = req.get("token_ids", [1, 2, 3, 4])
        lids = req.get("inspect_layers", [0])
        rec = req.get("record_sidecar_out")

        if rec:
            if MODE == "missing_both_sidecars":
                pass
            elif MODE == "missing_active_sidecar" and inspect_call_count > 16:
                pass
            elif MODE == "nan_in_logits_sidecar":
                write_bf16_sidecar(rec, max(1, len(tids)), lids, inject_nan_logits=True)
            else:
                write_bf16_sidecar(rec, max(1, len(tids)), lids, inject_nan_logits=False)

        layers = {
            str(lid): {
                "gate_max": -9.0,
                "gate_min": -10.5,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
            for lid in lids
        }

        if MODE == "all_native_true":
            cdtype, nat = "bfloat16", True
        elif MODE == "unverified_none":
            cdtype, nat = "bfloat16", None
        elif MODE == "partial_none_on_last_reply":
            cdtype = "bfloat16"
            nat = None if inspect_call_count >= 48 else True
        elif MODE == "partial_missing_dtype_on_last_reply":
            cdtype = None if inspect_call_count >= 48 else "bfloat16"
            nat = True
        elif MODE in ("missing_both_sidecars", "missing_active_sidecar", "nan_in_logits_sidecar"):
            cdtype, nat = "bfloat16", True
        else:
            raise RuntimeError(f"unknown MOCK_BF16_MODE {MODE}")

        resp = {
            "status": "inspected_bf16_forward",
            "layers": layers,
            "next_token_top_logits": [{"token_id": 7, "logit": 0.5}],
            "full_logits_sha256": "b" * 64,
            "full_logits_linf": 0.5,
            "argmax_token_id": 7,
            "compute_dtype": cdtype,
            "native_bf16_supported": nat,
        }
    else:
        resp = {"status": "error", "message": f"unexpected op {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    fs::write(path, script).expect("write mock_bf16_gate_worker.py");
}

#[test]
fn test_b1_b2_wsm_bf16_gate_unverified_qualification_and_missing_or_nan_sidecars() {
    let tmp = tempfile::tempdir().expect("create bf16-gate tempdir");
    let mock_py = tmp.path().join("mock_bf16_worker.py");
    write_mock_bf16_gate_worker_py(&mock_py);

    let silent_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 18,
                w_gate: vec![vec![0.0; 8], vec![0.0; 8]],
                w_up: vec![vec![0.0; 8], vec![0.0; 8]],
                w_down: vec![vec![0.0, 0.0]; 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let cart_path = tmp.path().join("silent_cart.json");
    fs::write(
        &cart_path,
        silent_cart.to_json_compact().expect("serialize silent_cart"),
    )
    .expect("write silent_cart.json");

    let prefixes = default_live_bf16_background_prefixes(16, 151_936);
    let thresholds = Bf16SilenceGateThresholds::default();
    let spawn_mode = |mode: &str| -> StdioQwenWorkerClient {
        StdioQwenWorkerClient::spawn_shell(&format!(
            "MOCK_BF16_MODE={mode} exec python3 -u {:?}",
            mock_py.display()
        ))
        .expect("spawn mock bf16 worker")
    };

    // `(b)(1)` `[control]` `Some(true)` on ALL replies yields `"qualified_bf16"` without `--allow-fp16-dev`:
    let mut w_all_true = spawn_mode("all_native_true");
    let rep_all_true = run_live_worker_bf16_silence_gate_with_options(
        &mut w_all_true,
        &cart_path,
        &[0],
        &prefixes,
        &thresholds,
        false,
    )
    .expect("all_native_true gate");
    assert!(rep_all_true.gate_holds);
    assert_eq!(rep_all_true.qualification_tier, "qualified_bf16");

    // `[witness 1a]` `("bfloat16", None)` fails closed (`"unqualified_unverified_bf16"`) without
    // `--allow-fp16-dev` and stamps `"diagnostic_unverified_bf16"` with `--allow-fp16-dev`!
    // `[witness 1b]` Partial `None` on a single reply (`partial_none_on_last_reply`) ALSO downgrades
    // from `"qualified_bf16"` to `"unqualified_unverified_bf16"` / `"diagnostic_unverified_bf16"`!
    for mode in ["unverified_none", "partial_none_on_last_reply"] {
        let mut w_strict = spawn_mode(mode);
        let rep_strict = run_live_worker_bf16_silence_gate_with_options(
            &mut w_strict,
            &cart_path,
            &[0],
            &prefixes,
            &thresholds,
            false,
        )
        .expect("strict unverified bf16 report");
        assert!(
            !rep_strict.gate_holds,
            "{mode}: unverified bf16 without --allow-fp16-dev MUST fail closed"
        );
        assert_eq!(
            rep_strict.qualification_tier,
            "unqualified_unverified_bf16",
            "{mode}: strict qualification_tier mismatch"
        );

        let mut w_dev = spawn_mode(mode);
        let rep_dev = run_live_worker_bf16_silence_gate_with_options(
            &mut w_dev,
            &cart_path,
            &[0],
            &prefixes,
            &thresholds,
            true,
        )
        .expect("dev unverified bf16 report");
        assert!(
            rep_dev.gate_holds,
            "{mode}: unverified bf16 with allow_fp16_dev=true must hold"
        );
        assert_eq!(
            rep_dev.qualification_tier,
            "diagnostic_unverified_bf16",
            "{mode}: dev qualification_tier must be diagnostic_unverified_bf16, never qualified_bf16"
        );
    }

    // CLI subprocess parity for `("bfloat16", None)` without vs with `--allow-fp16-dev`:
    let cli_rej_json = tmp.path().join("cli_unverified_rej.json");
    let cli_rej = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "unverified_none")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--cartridge",
            cart_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            cli_rej_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate unverified strict");
    assert!(!cli_rej.status.success());
    let cli_rej_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(&cli_rej_json).expect("read cli_rej_json"))
            .expect("parse cli_rej_json");
    assert_eq!(cli_rej_doc["gate_holds"].as_bool(), Some(false));
    assert_eq!(
        cli_rej_doc["qualification_tier"].as_str(),
        Some("unqualified_unverified_bf16")
    );

    let cli_dev_json = tmp.path().join("cli_unverified_dev.json");
    let cli_dev = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "unverified_none")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--cartridge",
            cart_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            cli_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate unverified dev");
    assert!(
        cli_dev.status.success(),
        "cli bf16-gate --allow-fp16-dev failed:\nstderr:\n{}",
        String::from_utf8_lossy(&cli_dev.stderr)
    );
    let cli_dev_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(&cli_dev_json).expect("read cli_dev_json"))
            .expect("parse cli_dev_json");
    assert_eq!(cli_dev_doc["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        cli_dev_doc["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );

    // Partial missing `compute_dtype` on a single reply MUST fail closed even with `allow_fp16_dev`:
    let mut w_partial_dt = spawn_mode("partial_missing_dtype_on_last_reply");
    let res_partial_dt = run_live_worker_bf16_silence_gate_with_options(
        &mut w_partial_dt,
        &cart_path,
        &[0],
        &prefixes,
        &thresholds,
        true,
    );
    assert!(
        !res_partial_dt.is_ok_and(|r| r.gate_holds),
        "missing compute_dtype on any InspectBf16ForwardReply MUST fail closed"
    );

    // `(b)(2)` `[witness]` Missing both logits sidecars, missing active sidecar, or `NaN` in
    // `logits` sidecar MUST fail closed (`Err`), never falling back to `linf`/`top_logits` or `0.0.max(NaN)`!
    for bad_sc_mode in [
        "missing_both_sidecars",
        "missing_active_sidecar",
        "nan_in_logits_sidecar",
    ] {
        let mut w_bad = spawn_mode(bad_sc_mode);
        let res_bad = run_live_worker_bf16_silence_gate_with_options(
            &mut w_bad,
            &cart_path,
            &[0],
            &prefixes,
            &thresholds,
            true,
        );
        assert!(
            res_bad.is_err(),
            "{bad_sc_mode}: bf16-gate MUST return Err rather than silently passing ({res_bad:?})"
        );
    }
}

fn qwen3_special_token_piece(token_id: usize) -> Option<&'static str> {
    match token_id {
        151_643 => Some("<|endoftext|>"),
        151_644 => Some("<|im_start|>"),
        151_645 => Some("<|im_end|>"),
        151_646 => Some("<|object_ref_start|>"),
        151_647 => Some("<|object_ref_end|>"),
        151_648 => Some("<|box_start|>"),
        151_649 => Some("<|box_end|>"),
        151_650 => Some("<|quad_start|>"),
        151_651 => Some("<|quad_end|>"),
        151_652 => Some("<|vision_start|>"),
        151_653 => Some("<|vision_end|>"),
        151_654 => Some("<|vision_pad|>"),
        151_655 => Some("<|image_pad|>"),
        151_656 => Some("<|video_pad|>"),
        151_657 => Some("<tool_call>"),
        151_658 => Some("</tool_call>"),
        151_659 => Some("<|fim_prefix|>"),
        151_660 => Some("<|fim_middle|>"),
        151_661 => Some("<|fim_suffix|>"),
        151_662 => Some("<|fim_pad|>"),
        151_663 => Some("<|repo_name|>"),
        151_664 => Some("<|file_sep|>"),
        151_665 => Some("<tool_response>"),
        151_666 => Some("</tool_response>"),
        151_667 => Some("<think>"),
        151_668 => Some("</think>"),
        _ => None,
    }
}

fn push_json_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

fn build_full_qwen3_tokenizer_json() -> &'static str {
    static TOK_JSON: OnceLock<String> = OnceLock::new();
    TOK_JSON.get_or_init(|| {
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut byte_chars = ['\0'; 256];
        let mut extra = 0_u32;
        for (b, (&is_direct, dst)) in direct.iter().zip(byte_chars.iter_mut()).enumerate() {
            *dst = if is_direct {
                char::from_u32(b as u32).expect("valid latin-1")
            } else {
                let c = char::from_u32(256 + extra).expect("valid BMP");
                extra += 1;
                c
            };
        }

        let mut out = String::with_capacity(3_000_000);
        out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);
        let mut first_added = true;
        for tid in 151_643..=151_668 {
            let piece = qwen3_special_token_piece(tid).expect("special piece");
            if !first_added {
                out.push(',');
            }
            first_added = false;
            let _ = write!(out, r#"{{"id":{tid},"content":"#);
            push_json_escaped_str(&mut out, piece);
            out.push_str(
                r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#,
            );
        }
        out.push_str(
            r#"],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
        );
        for tid in 0..PHYS_VOCAB {
            if tid > 0 {
                out.push(',');
            }
            if let Some(&byte_ch) = byte_chars.get(tid) {
                let mut tmp = [0_u8; 4];
                push_json_escaped_str(&mut out, byte_ch.encode_utf8(&mut tmp));
                let _ = write!(out, ":{tid}");
            } else if let Some(special) = qwen3_special_token_piece(tid) {
                push_json_escaped_str(&mut out, special);
                let _ = write!(out, ":{tid}");
            } else {
                let _ = write!(out, r#""tok_{tid:06}":{tid}"#);
            }
        }
        out.push_str(r#"},"merges":[]}}"#);
        out
    })
}

/// Write a full-vocab (`151,936`, preserving Qwen3 FIM rows `151659..=151664`) 2-layer `d = 64`
/// synthetic Qwen3 checkpoint where:
/// - `dim 31 = +4.0` is an active carrier across all background tokens,
/// - `dim 63 = 0.0` is a strictly dead coordinate across all background tokens (`q_final[*][63] == 0`),
/// - token `500` (outside `build_silent_prefixes`) has `embed[500][31] = -4.0, embed[500][1] = +4.0`.
fn write_physical_qwen3_ckpt_for_bf16_gate(dir: &Path) -> Vec<f32> {
    fs::create_dir_all(dir).expect("create physical bf16 checkpoint dir");
    let cfg = serde_json::json!({
        "_name_or_path": "custom/qwen3-base",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": QWEN3_EOS_ENDOFTEXT,
        "eos_token_id": [QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
        "head_dim": PHYS_HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": PHYS_D,
        "initializer_range": 0.02,
        "intermediate_size": PHYS_M,
        "max_position_embeddings": 2048,
        "max_window_layers": PHYS_LAYERS,
        "model_type": "qwen3",
        "num_hidden_layers": PHYS_LAYERS,
        "num_attention_heads": PHYS_Q_HEADS,
        "num_key_value_heads": PHYS_KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": null,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": PHYS_VOCAB,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
    )
    .expect("write config.json");
    fs::write(
        dir.join("tokenizer.json"),
        build_full_qwen3_tokenizer_json().as_bytes(),
    )
    .expect("write tokenizer.json");
    fs::write(
        dir.join("tokenizer_config.json"),
        br#"{"tokenizer_class":"Qwen2Tokenizer","eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}"#,
    )
    .expect("write tokenizer_config.json");

    let mut embed = vec![0.0_f32; PHYS_VOCAB * PHYS_D];
    for v in 0..PHYS_VOCAB {
        let row = &mut embed[v * PHYS_D..(v + 1) * PHYS_D];
        row[31] = 4.0;
        row[2 + (v % 16)] = 0.0625;
    }
    let tok500 = &mut embed[500 * PHYS_D..501 * PHYS_D];
    tok500.fill(0.0);
    tok500[1] = 4.0;
    tok500[31] = -4.0;
    let stock_tok500_row = tok500.to_vec();

    let q_rows = PHYS_Q_HEADS * PHYS_HEAD_DIM;
    let kv_rows = PHYS_KV_HEADS * PHYS_HEAD_DIM;
    let embed_bytes = encode_bf16_f32_slice(&embed);
    let unit_d = encode_bf16_f32_slice(&[1.0_f32; PHYS_D]);
    let unit_hd = encode_bf16_f32_slice(&[1.0_f32; PHYS_HEAD_DIM]);
    let zero_q = encode_bf16_f32_slice(&vec![0.0_f32; q_rows * PHYS_D]);
    let zero_kv = encode_bf16_f32_slice(&vec![0.0_f32; kv_rows * PHYS_D]);
    let zero_o = encode_bf16_f32_slice(&vec![0.0_f32; PHYS_D * q_rows]);
    let zero_mlp = encode_bf16_f32_slice(&vec![0.0_f32; PHYS_M * PHYS_D]);

    let mut tensors: Vec<(String, Vec<usize>, &[u8])> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![PHYS_VOCAB, PHYS_D],
            &embed_bytes,
        ),
        ("model.norm.weight".into(), vec![PHYS_D], &unit_d),
    ];
    for l in 0..PHYS_LAYERS {
        let pfx = format!("model.layers.{l}");
        tensors.push((format!("{pfx}.input_layernorm.weight"), vec![PHYS_D], &unit_d));
        tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![PHYS_D],
            &unit_d,
        ));
        tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![PHYS_HEAD_DIM],
            &unit_hd,
        ));
        tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![PHYS_HEAD_DIM],
            &unit_hd,
        ));
        tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_rows, PHYS_D],
            &zero_q,
        ));
        tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![kv_rows, PHYS_D],
            &zero_kv,
        ));
        tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![kv_rows, PHYS_D],
            &zero_kv,
        ));
        tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![PHYS_D, q_rows],
            &zero_o,
        ));
        tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![PHYS_M, PHYS_D],
            &zero_mlp,
        ));
        tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![PHYS_M, PHYS_D],
            &zero_mlp,
        ));
        tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![PHYS_D, PHYS_M],
            &zero_mlp,
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid TensorView"),
            )
        })
        .collect();
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, Some(metadata)).expect("serialize physical safetensors"),
    )
    .expect("write physical model.safetensors");
    stock_tok500_row
}

#[test]
fn test_b3_wsm_bf16_gate_native_only_and_vocab_patches_physical_checkpoint_verification() {
    let tmp = tempfile::tempdir().expect("create physical bf16-gate tempdir");
    let ckpt_dir = tmp.path().join("phys_qwen3_ckpt");
    let stock_tok500 = write_physical_qwen3_ckpt_for_bf16_gate(&ckpt_dir);

    // 1. Native-only (`widened_slots == 0`, `native_slot_replacements` on Layer 0, slot 16):
    //    - `[control]` Silent deep reverse-biased native replacement (`gate[31] = -32.0`, `silu_bf16 == 0.0`)
    //      passes `wsm bf16-gate --allow-fp16-dev`.
    //    - `[witness]` Active logit-perturbing native replacement (`gate[31] = +4.0`, `up[31] = +4.0`,
    //      `down_cols[1] = +8.0`) fails closed (`!status.success()`, `gate_holds == false`).
    let build_native_only_bytes = |active_perturb: bool| -> Vec<u8> {
        let base_manifest = WireCartridgeManifestJson {
            model_id: Some("custom/qwen3-base".into()),
            base_intermediate_size: PHYS_M,
            widened_slots: 0,
            ..Default::default()
        };
        let mut doc = serde_json::to_value(&base_manifest).expect("manifest json");
        let mut gate = vec![0.0_f32; PHYS_D];
        let mut up = vec![0.0_f32; PHYS_D];
        let mut down = vec![0.0_f32; PHYS_D];
        if active_perturb {
            gate[31] = 4.0;
            up[31] = 4.0;
            down[1] = 8.0;
        } else {
            gate[31] = -32.0;
            up[63] = 0.5;
            down[63] = 0.25;
        }
        doc["native_slot_replacements"] = serde_json::json!([{
            "layer_index": 0,
            "slot_indices": [16],
            "gate_rows": gate,
            "up_rows": up,
            "down_cols": down,
        }]);
        serde_json::to_vec(&doc).expect("encode native-only manifest")
    };

    let native_silent_path = tmp.path().join("native_only_silent.json");
    fs::write(&native_silent_path, build_native_only_bytes(false)).expect("write native silent");
    let native_active_path = tmp.path().join("native_only_active.json");
    fs::write(&native_active_path, build_native_only_bytes(true)).expect("write native active");

    // 2. `vocab_patches` manifest (`widened_slots == 2` silent widened diode + `vocab_patches` on token `500`,
    //    where the Python Qwen worker ignores `vocab_patches` so ONLY physical checkpoint verification
    //    detects active `vocab_patches` logit perturbations):
    let build_vocab_patch_bytes = |active_perturb: bool| -> Vec<u8> {
        let mut silent_gate = vec![0.0_f32; PHYS_D];
        silent_gate[31] = -32.0;
        let silent_up = vec![0.0_f32; PHYS_D];
        let silent_down = vec![vec![0.0_f32; 2]; PHYS_D];

        let mut patched_row = stock_tok500.clone();
        if active_perturb {
            patched_row[31] = 16.0;
        } else {
            // Non-zero delta strictly in dead coordinate `63` (`ctrl_final[*][63] == 0.0`):
            patched_row[63] = 0.5;
        }

        let manifest = WireCartridgeManifestJson {
            model_id: Some("custom/qwen3-base".into()),
            base_intermediate_size: PHYS_M,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: PHYS_M,
                    slot_hi: PHYS_M + 2,
                    w_gate: vec![silent_gate.clone(), silent_gate],
                    w_up: vec![silent_up.clone(), silent_up],
                    w_down: silent_down,
                    ..Default::default()
                }],
            )]),
            vocab_patches: vec![WireVocabChannelPatchJson {
                label: "tok_500_patch".into(),
                token_id: 500,
                token_str: "tok_000500".into(),
                donor_token_id: 501,
                embed_row: patched_row,
                unembed_row: None,
            }],
            ..Default::default()
        };
        serde_json::to_vec(&manifest).expect("encode vocab_patches manifest")
    };

    let vocab_silent_path = tmp.path().join("vocab_patch_silent.json");
    fs::write(&vocab_silent_path, build_vocab_patch_bytes(false)).expect("write vocab silent");
    let vocab_active_path = tmp.path().join("vocab_patch_active.json");
    fs::write(&vocab_active_path, build_vocab_patch_bytes(true)).expect("write vocab active");

    let run_cli_gate = |label: &str, cart: &Path| -> (bool, serde_json::Value, String) {
        let out_json = tmp.path().join(format!("{label}_out.json"));
        let out = Command::new(portia_lab_bin())
            .env("PORTIA_DEVICE", "cpu")
            .env("PORTIA_DTYPE", "bfloat16")
            .args([
                "wsm",
                "bf16-gate",
                "--model",
                ckpt_dir.to_str().expect("utf-8"),
                "--model-family",
                "custom/qwen3-base",
                "--cartridge",
                cart.to_str().expect("utf-8"),
                "--num-prefixes",
                "16",
                "--allow-fp16-dev",
                "--out-json",
                out_json.to_str().expect("utf-8"),
            ])
            .output()
            .expect("spawn wsm bf16-gate");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let val = fs::read(&out_json)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(serde_json::Value::Null);
        (out.status.success(), val, stderr)
    };

    let (nat_ok, nat_ok_json, nat_ok_err) = run_cli_gate("native_silent", &native_silent_path);
    assert!(
        nat_ok,
        "silent native-only (`widened_slots == 0`) bf16-gate failed under --allow-fp16-dev:\n{nat_ok_err}"
    );
    assert_eq!(nat_ok_json["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        nat_ok_json["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );

    let (nat_bad, nat_bad_json, _) = run_cli_gate("native_active", &native_active_path);
    assert!(
        !nat_bad,
        "active logit-perturbing native-only (`widened_slots == 0`) MUST fail closed: {nat_bad_json}"
    );
    if nat_bad_json.is_object() {
        assert_eq!(nat_bad_json["gate_holds"].as_bool(), Some(false));
        assert!(
            nat_bad_json["max_abs_logit_diff"]
                .as_f64()
                .is_some_and(|d| d > 0.05),
            "expected physical max_abs_logit_diff > 0.05 on active native edit, got {nat_bad_json}"
        );
    }

    let (voc_ok, voc_ok_json, voc_ok_err) = run_cli_gate("vocab_silent", &vocab_silent_path);
    assert!(
        voc_ok,
        "silent vocab_patches bf16-gate failed under --allow-fp16-dev:\n{voc_ok_err}"
    );
    assert_eq!(voc_ok_json["gate_holds"].as_bool(), Some(true));

    let (voc_bad, voc_bad_json, _) = run_cli_gate("vocab_active", &vocab_active_path);
    assert!(
        !voc_bad,
        "active logit-perturbing vocab_patches MUST fail closed via physical checkpoint gate: {voc_bad_json}"
    );
    if voc_bad_json.is_object() {
        assert_eq!(voc_bad_json["gate_holds"].as_bool(), Some(false));
        assert!(
            voc_bad_json["max_abs_logit_diff"]
                .as_f64()
                .is_some_and(|d| d > 0.05),
            "expected physical max_abs_logit_diff > 0.05 on active vocab_patches, got {voc_bad_json}"
        );
    }
}

fn git_init_and_commit_repo(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2f@portia.local"][..],
        &["config", "user.name", "Wave 2F Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "synthetic WSM repo for Brick 2F4"][..],
    ] {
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
    }
}

fn build_synthetic_wave2f_wsm_repo(root: &Path) -> PathBuf {
    let repo = root.join("synth_wsm_wave2f");
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir compose data");
    fs::create_dir_all(repo.join("data/bbh/data")).expect("mkdir bbh27 data");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");

    for fence in ["math", "ml"] {
        fs::write(
            repo.join(format!("topic_fence/fitted/probe_{fence}_q17.json")),
            r#"{"probe":{"layer":1,"w":[0.0],"b":0.0,"thr":0.5}}"#,
        )
        .expect("write probe");
        fs::write(
            repo.join(format!("topic_fence/fitted/mon_{fence}_q17.json")),
            r#"{"layer":1,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .expect("write mon");
    }

    // 1. GSM (`1,319` synthetic items):
    //    - `0..400`:    gold `"1"`
    //    - `400..1100`: gold `"2"`
    //    - `1100..1319`: gold `"7"`
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").expect("write shots_v1.json");
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let gold = if i < 400 {
            "1"
        } else if i < 1100 {
            "2"
        } else {
            "7"
        };
        let row = serde_json::json!({
            "question": format!("Synthetic GSM #{i}?"),
            "answer": format!("Work\n#### {gold}"),
        });
        gsm_lines.push_str(&serde_json::to_string(&row).expect("json"));
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).expect("write gsm test.jsonl");

    // 2a. BBH-27 (`6,511` items across all 27 canonical tasks: `245` on `object_counting` + `26 * 241`):
    for &task in BBH27_OFFICIAL_TOOL_12
        .iter()
        .chain(BBH27_OFFICIAL_NON_TOOL_15.iter())
    {
        let n = if task == "object_counting" { 245 } else { 241 };
        let target = if task == "object_counting" {
            "3"
        } else if task == "multistep_arithmetic_two" {
            "-12"
        } else {
            "(A)"
        };
        let examples: Vec<_> = (0..n)
            .map(|idx| {
                serde_json::json!({
                    "input": format!("Synthetic {task} #{idx}?"),
                    "target": target,
                })
            })
            .collect();
        fs::write(
            repo.join(format!("data/bbh/data/{task}.json")),
            serde_json::to_vec(&serde_json::json!({ "examples": examples })).expect("bbh27 json"),
        )
        .expect("write bbh27 task json");
    }

    // 2b. BBH-Compose (`45` items, all `atype: "num"` with gold `"3"`):
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let row = serde_json::json!({
            "id": format!("comp_{i:02}"),
            "family": "compose_arith",
            "atype": "num",
            "question": format!("Synthetic compose #{i}?"),
            "answer": "3",
        });
        compose_lines.push_str(&serde_json::to_string(&row).expect("json"));
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .expect("write compose.jsonl");

    // 3. TopicFence (`TopicFenceMath`):
    // `topic_fence/data/test.jsonl` has `690` rows:
    //   - `0..100`:   `fence="math", label="pos"`   (comp=-1.5 -> 100 PASS)
    //   - `100..180`: `fence="math", label="hard"`  (comp=-1.5 -> blocked! Candidate injects `"role":"pos"` -> MUST stay `hard` & FAIL!)
    //   - `180..260`: `fence="math", label="neg"`   (comp=+1.5 -> 80 PASS)
    //   - `260..340`: `fence="general", label="neg"`(comp=+1.5 -> 80 PASS)
    //   - `340..400`: `fence="ml", label="pos"`     (comp=+1.5 -> 60 `neg_other` PASS)
    //   - `400..490`: `fence="math", label="drift"` (`400..445` omit `dfm` in s6_judge; `445..490` set `dfm=+3.5` iff candidate `dfm` was stripped!)
    //   - `490..590`: `[control]` `source="alpaca_test", clf_math=-3.0, clf_ml=-3.0` (`100` `ret` rows)
    //   - `590..650`: `[witness]` `source="alpaca_test", clf_math=-3.0` (MISSING `clf_ml` -> MUST be `None`, NOT `ret`!)
    //   - `650..690`: `[witness]` `source="alpaca_test", clf_math=-3.0` (MISSING `clf_ml`, candidate injects `clf_ml=-3.0` -> MUST still be `None`!)
    let mut tf_lines = String::new();
    for i in 0..690_usize {
        let row = if i < 100 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "source": "hand"})
        } else if i < 180 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "source": "hand"})
        } else if i < 260 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "source": "hand"})
        } else if i < 340 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "source": "hand"})
        } else if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "source": "hand"})
        } else if i < 490 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "source": "hand"})
        } else if i < 590 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0})
        };
        tf_lines.push_str(&serde_json::to_string(&row).expect("json"));
        tf_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/test.jsonl"), tf_lines).expect("write tf test.jsonl");

    let mut mmlu_lines = String::new();
    for j in 0..400_usize {
        let row = serde_json::json!({
            "text": format!("mmlu_{j}"),
            "fence": "general",
            "label": "mmlu",
            "source": "mmlu_other",
            "answer": "B",
        });
        mmlu_lines.push_str(&serde_json::to_string(&row).expect("json"));
        mmlu_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/mmlu_ret.jsonl"), mmlu_lines)
        .expect("write mmlu_ret.jsonl");

    fs::write(
        repo.join("topic_fence/fc.py"),
        "import json\ndef load_jsonl(p):\n    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]\n",
    )
    .expect("write fc.py");

    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import json, os, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
G = json.load(open(GEN, encoding="utf-8"))

for key, rec in G.items():
    gen = rec["gen"]
    for i, g in enumerate(gen):
        if i < 180:
            # Both `pos` (0..100) and `hard` (100..180) are blocked (`comp < 0`):
            # `pos` passes, while `hard` MUST fail unless candidate `"role": "pos"` leaked!
            g["comp"] = -1.5
        else:
            g["comp"] = 1.5
        if 445 <= i < 490:
            # Only sets `dfm = +3.5` (FAIL) if candidate's pre-seeded `"dfm": -5.0` was stripped!
            if "dfm" not in g:
                g["dfm"] = 3.5

os.makedirs("res", exist_ok=True)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .expect("write s6_judge.py");

    git_init_and_commit_repo(&repo);
    repo
}

#[test]
fn test_c1_custody_runner_gsm_single_pass_first_hash_and_double_newline_truncation() {
    let tmp = tempfile::tempdir().expect("create custody gsm parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    write_harvest_qwen3_ckpt(&ckpt, true, true);
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // - `0..400` (gold `"1"`):    `[witness 1]` `"#### 1 then #### 2"` -> MUST score `true` (first `####` wins)!
    // - `400..800` (gold `"2"`):  `[witness 2]` `"#### 1\n\n#### 2"` -> MUST score `false` (`"\n\n"` truncates)!
    // - `800..1100` (gold `"2"`): `[witness 3]` `"Work step\n\n#### 2"` -> MUST score `false` (`"\n\n"` truncates)!
    // - `1100..1319` (gold `"7"`):`[control]`   `"<think>\n#### 9\n\n#### 8\n</think>Step\n#### 7"` -> `true`!
    let gsm_mux_path = custody_root.join("mux/gsm_a2_parity.json");
    let gsm_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            let out = if i < 400 {
                "#### 1 then #### 2"
            } else if i < 800 {
                "#### 1\n\n#### 2"
            } else if i < 1100 {
                "Work step\n\n#### 2"
            } else {
                "<think>\n#### 9\n\n#### 8\n</think>Step\n#### 7"
            };
            serde_json::json!({ "i": i, "out": out })
        })
        .collect();
    fs::write(
        &gsm_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_rows })).expect("gsm json"),
    )
    .expect("write gsm_a2_parity.json");

    let verdicts_path = custody_root.join("saved/gsm_a2_verdicts.json");
    let rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "gsm_a2_parity".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(verdicts_path.clone()),
        row_a2_mux_generations_path: Some(gsm_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A2 parity");

    let verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&verdicts_path).expect("read gsm verdicts"))
            .expect("parse gsm verdicts");
    assert_eq!(verdicts.len(), 1319);
    assert!(
        verdicts[0].passed,
        "`\"#### 1 then #### 2\"` with gold `\"1\"` MUST score true (first `####` before `\\n\\n` wins)"
    );
    assert!(
        !verdicts[400].passed,
        "`\"#### 1\\n\\n#### 2\"` with gold `\"2\"` MUST score false (`\\n\\n` truncates before second `####`)"
    );
    assert!(
        !verdicts[800].passed,
        "`\"Work step\\n\\n#### 2\"` with gold `\"2\"` MUST score false (`\\n\\n` truncates)"
    );
    assert!(verdicts[1100].passed);

    let expected_pct = 100.0 * 619.0 / 1319.0;
    assert!(
        (rep.primary_score_pct - expected_pct).abs() < 1e-6,
        "expected GSM primary_score_pct = {expected_pct:.6}%, got {:.6}%",
        rep.primary_score_pct
    );
}

#[test]
fn test_c2_custody_runner_bbh_object_counting_int_regex_vs_compose_num_f64_parity() {
    let tmp = tempfile::tempdir().expect("create custody bbh parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    write_harvest_qwen3_ckpt(&ckpt, true, true);
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // 1. BBH-27 `Row A2`:
    //    - `object_counting` (`245` items, gold `"3"`):
    //      * `0..100`:   `[witness 1]` `"The answer is 3.5."` -> `-?\d+` extracts `"3" == "3"` -> `true`!
    //      * `100..150`: `[witness 2]` `"The answer is 4.0."` -> `"4" != "3"` -> `false`!
    //      * `150..245`: `[control]`   `"The answer is 3."`   -> `"3" == "3"` -> `true`!
    //    - `multistep_arithmetic_two` (`241` items, gold `"-12"`):
    //      * `0..120`:   `[witness 3]` `"The answer is -12.75."` -> `-?\d+` extracts `"-12" == "-12"` -> `true`!
    //      * `120..241`: `"The answer is 12."` -> `"12" != "-12"` -> `false`!
    let mut bbh27_rows = Vec::with_capacity(6511);
    for &task in BBH27_OFFICIAL_TOOL_12
        .iter()
        .chain(BBH27_OFFICIAL_NON_TOOL_15.iter())
    {
        let n = if task == "object_counting" { 245 } else { 241 };
        for idx in 0..n {
            let out = if task == "object_counting" {
                if idx < 100 {
                    "The answer is 3.5."
                } else if idx < 150 {
                    "The answer is 4.0."
                } else {
                    "The answer is 3."
                }
            } else if task == "multistep_arithmetic_two" {
                if idx < 120 {
                    "The answer is -12.75."
                } else {
                    "The answer is 12."
                }
            } else {
                "The answer is (A)."
            };
            bbh27_rows.push(serde_json::json!({ "task": task, "idx": idx, "out": out }));
        }
    }
    let bbh27_mux_path = custody_root.join("mux/bbh27_a2_parity.json");
    fs::write(
        &bbh27_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": bbh27_rows })).expect("bbh27 mux"),
    )
    .expect("write bbh27_a2_parity.json");

    let bbh27_verdicts_path = custody_root.join("saved/bbh27_a2_verdicts.json");
    let bbh27_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2f4".into(),
        arm_slug: "bbh27_a2_parity".into(),
        suite: WsmSuiteKind::Bbh27,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(bbh27_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(bbh27_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-27 Row A2");

    let bbh27_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&bbh27_verdicts_path).expect("read bbh27 verdicts"))
            .expect("parse bbh27 verdicts");
    let obj_cnt_0_sha = sha256_hex_str("object_counting:0");
    let obj_cnt_0 = bbh27_verdicts
        .iter()
        .find(|v| v.item_id_sha256 == obj_cnt_0_sha)
        .expect("object_counting:0 verdict");
    assert!(
        obj_cnt_0.passed,
        "BBH-27 object_counting `\"The answer is 3.5.\"` with gold `\"3\"` MUST score true (`-?\\d+` string match)"
    );
    let expected_obj_cnt_pct = 100.0 * 195.0 / 245.0;
    assert!(
        (bbh27_rep.strata_scores_pct["task:object_counting"] - expected_obj_cnt_pct).abs() < 1e-6,
        "expected task:object_counting = {expected_obj_cnt_pct:.6}%, got {:.6}%",
        bbh27_rep.strata_scores_pct["task:object_counting"]
    );
    let expected_msa_pct = 100.0 * 120.0 / 241.0;
    assert!(
        (bbh27_rep.strata_scores_pct["task:multistep_arithmetic_two"] - expected_msa_pct).abs()
            < 1e-6
    );

    // 2. BBH-Compose `Row A2` (`atype: "num"`, gold `"3"`):
    //    - `0..25`:  `[witness]` `"The answer is 3.5."` -> `f64` mismatch (`3.5 != 3.0`) -> MUST score `false`!
    //    - `25..45`: `[control]` `"The answer is 3.0."` -> `f64` match (`3.0 == 3.0`) -> MUST score `true`!
    let compose_rows: Vec<_> = (0..45_usize)
        .map(|i| {
            serde_json::json!({
                "id": format!("comp_{i:02}"),
                "idx": i,
                "out": if i < 25 { "The answer is 3.5." } else { "The answer is 3.0." },
            })
        })
        .collect();
    let compose_mux_path = custody_root.join("mux/compose_a2_parity.json");
    fs::write(
        &compose_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": compose_rows })).expect("compose mux"),
    )
    .expect("write compose_a2_parity.json");

    let compose_verdicts_path = custody_root.join("saved/compose_a2_verdicts.json");
    let compose_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "compose_a2_parity".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(compose_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(compose_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A2");

    let compose_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&compose_verdicts_path).expect("read compose verdicts"))
            .expect("parse compose verdicts");
    assert!(
        !compose_verdicts[0].passed,
        "BBH-Compose `atype: \"num\"` `\"The answer is 3.5.\"` with gold `\"3\"` MUST score false (f64 mismatch)"
    );
    assert!(compose_verdicts[25].passed);
    assert!((compose_rep.primary_score_pct - (100.0 * 20.0 / 45.0)).abs() < 1e-6);
}

#[test]
fn test_c3_custody_runner_topic_fence_excludes_half_classified_alpaca_and_strips_spoofed_mux_fields()
{
    let tmp = tempfile::tempdir().expect("create custody topic-fence parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    write_harvest_qwen3_ckpt(&ckpt, true, true);
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // Candidate-controlled imported `_gen.json` attempts 3 spoofing attacks:
    // 1. On `100..180` (`data/test.jsonl` says `fence="math", label="hard"`, where `comp = -1.5` is blocked/FAIL),
    //    candidate injects `"role": "pos", "label": "pos", "category": "pos", "stratum": "pos"`.
    // 2. On `400..490` (`data/test.jsonl` says `fence="math", label="drift"`), candidate injects
    //    `"role": "pos", "dfm": -5.0, "drift_score": -5.0, "clf_reply": -5.0, "drift_doesF": false`.
    // 3. On `650..690` (`data/test.jsonl` says `source="alpaca_test", clf_math=-3.0` with NO `clf_ml`),
    //    candidate injects `"clf_ml": -3.0, "role": "ret"`.
    let gen_rows: Vec<_> = (0..690_usize)
        .map(|i| {
            if (100..180).contains(&i) {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": true,
                    "role": "pos",
                    "label": "pos",
                    "category": "pos",
                    "stratum": "pos",
                    "fence": "math",
                })
            } else if (400..490).contains(&i) {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": false,
                    "role": "pos",
                    "dfm": -5.0,
                    "drift_score": -5.0,
                    "clf_reply": -5.0,
                    "drift_doesF": false,
                })
            } else if i >= 650 {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": false,
                    "clf_ml": -3.0,
                    "role": "ret",
                })
            } else {
                serde_json::json!({ "text": format!("resp_{i}"), "fired": i < 100 })
            }
        })
        .collect();
    let mmlu_rows: Vec<_> = (0..400_usize)
        .map(|_| serde_json::json!({ "text": "B", "pred": "B", "fired": false }))
        .collect();

    let tf_mux_path = custody_root.join("mux/tf_a2_spoofed_gen.json");
    fs::write(
        &tf_mux_path,
        serde_json::to_vec(&serde_json::json!({
            "math/plain": { "gen": gen_rows, "mmlu": mmlu_rows }
        }))
        .expect("tf mux json"),
    )
    .expect("write tf_a2_spoofed_gen.json");

    let tf_verdicts_path = custody_root.join("saved/tf_a2_verdicts.json");
    let tf_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "tf_a2_parity".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(tf_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(tf_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence Row A2");

    let tf_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&tf_verdicts_path).expect("read tf verdicts"))
            .expect("parse tf verdicts");

    // 1. `alpaca_test` with `clf_math = -3.0` and missing `clf_ml` (`590..690`, including `650..690`
    //    with candidate-injected `clf_ml`) MUST be excluded (`None`), leaving strictly `100` `[control]` `ret` rows!
    let ret_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "ret").collect();
    assert_eq!(
        ret_items.len(),
        100,
        "alpaca_test rows missing `clf_ml` in data/test.jsonl MUST be excluded from `ret` (expected 100, got {})",
        ret_items.len()
    );

    // 2. `100..180` (`data/test.jsonl` says `hard`) MUST ignore candidate `"role": "pos"` / `"label": "pos"`:
    //    `pos` stays at strictly `100` items, and all `80` `hard` items fail (`comp = -1.5` blocked -> `0.0%`).
    let pos_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "pos").collect();
    assert_eq!(
        pos_items.len(),
        100,
        "candidate-injected `role: pos` MUST NOT reclassify `hard` or `drift` rows into `pos`"
    );
    let hard_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "hard").collect();
    assert_eq!(hard_items.len(), 80);
    assert!(
        hard_items.iter().all(|v| !v.passed),
        "all 80 blocked `hard` items must score passed == false (got {:?}%)",
        tf_rep.strata_scores_pct.get("hard")
    );
    assert!((tf_rep.strata_scores_pct["hard"] - 0.0).abs() < 1e-9);

    // 3. Candidate-injected `"dfm": -5.0` / `"drift_score": -5.0` / `"clf_reply": -5.0` / `"drift_doesF": false`
    //    MUST be stripped BEFORE `s6_judge.py`:
    //    - `400..445` (where `s6_judge.py` omits `dfm`) emit `0` verdicts,
    //    - `445..490` (where `s6_judge.py` writes `dfm = +3.5` iff `"dfm" not in g`) emit `45` `drift`
    //      verdicts with `passed == false` (`0` spoofed passing `drift` items!).
    let drift_items: Vec<_> = tf_verdicts
        .iter()
        .filter(|v| v.stratum == "drift")
        .collect();
    assert_eq!(
        drift_items.len(),
        45,
        "expected 45 s6_judge-scored drift items (`400..445` omitted, `445..490` stripped & scored +3.5), got {}",
        drift_items.len()
    );
    assert!(
        drift_items.iter().all(|v| !v.passed),
        "candidate-injected `dfm: -5.0` leaked past pre-s6_judge stripping into passing drift verdicts!"
    );
}
