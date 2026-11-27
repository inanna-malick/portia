//! Adversarial `[control]` vs `[witness]` integration suite for Wave `2E` (`Brick 2E4`):
//! - **(a) Hub-ID `wsm harvest`, cross-subdir sidecar binding, & pre-decision activation purity:**
//!   `model = "Qwen/Qwen3-0.6B-Base"` resolved through worker handshake `resolved_model_path`
//!   pointing to a local temp checkpoint with non-unit `model.norm.weight != 1.0`, CWD-relative
//!   outputs across distinct subdirectories (`sub_a/spec.json` vs `sub_b/sc.safetensors`),
//!   `compile_category_v2_bundle(..., allow_synthetic = false)` cross-subdir resolution, and strict
//!   isolation keeping `post_divergence_*_mean` out of `positive_activations` / `negative_activations`
//!   under both `k_div >= 1` (`pre_distinct`) and pure `k_div == 0` (`pre_pos == pre_neg`) harvests.
//! - **(b) Hardware-native `wsm bf16-gate` qualification:**
//!   `"compute_dtype": "bfloat16"` with `"native_bf16_supported": false` fails closed
//!   (`gate_holds == false`, `"unqualified_emulated_bf16"`) without `--allow-fp16-dev` and succeeds
//!   with `"diagnostic_emulated_bf16"` under `--allow-fp16-dev`; missing (`null`) `"compute_dtype"`
//!   fails closed (`"unqualified_missing_dtype"`); corrupt `.safetensors` sidecar fails closed.
//! - **(c) `custody_runner` (`execute_custody_eval`) scorer & pairing parity:**
//!   `Row A1` GSM `"out": "There are 42.", "ok": false, "gold": "42"` preserves `passed == false`
//!   (upstream `ok` wins on `Row A1`, and unmarked `"42"` without `####` scores `false` on `Row A2`);
//!   `BBH-Compose` pairs `Row A1` and `Row A2` by canonical `compose.jsonl` `"id"` across reversed
//!   row orderings; `TopicFence` emits zero fabricated per-item `"drift"` verdicts when `_judged.json`
//!   omits per-item `dfm` while preserving aggregate `drift` / `drift_doesF` in `strata_scores_pct`,
//!   and excludes unclassified `alpaca_test` rows lacking `clf_*` / `role` from per-item `"ret"`.
//! - **(d) Independent two-stage reducer handoff (`IndependentAuthorRenderer` / `render_independent_reduction`):**
//!   Two-stage `InternalFresh` `Reduction` worlds include `"Stage-1 -> Stage-2 handoff:"` matching
//!   `describe_stage_injection_target`.

use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::compile_category_v2_bundle;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::read_activation_sidecar;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{ComputeDtype, LayerIndex};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_lab::lab_cli::wsm_cli::format_qwen3_wsm_prompt;
use portia_lab::nursery_cmd::category::reduction_frames::render_independent_reduction;
use portia_lab::nursery_cmd::category::IndependentAuthorRenderer;
use portia_lab::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate_with_options,
    Bf16SilenceGateThresholds,
};
use portia_lab::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_lab::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use portia_nursery::category::reduction::describe_stage_injection_target;
use portia_nursery::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, generate_reduction_world,
    CategoryDomainKind, CategoryPartition, CategoryWorldSpec, ChoiceTape, DagNodeId,
    DiscourseTwinRecipe, LatentRootId, PrimaryCategoryRenderer, ReductionTwinRecipe,
    TwinTargetSide, TypedStageLink, WorldRenderer,
};
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SYNTH_D: usize = 16;
const SYNTH_M: usize = 64;
const SYNTH_VOCAB: usize = 32;
const SYNTH_LAYERS: usize = 2;
const SYNTH_Q_HEADS: usize = 2;
const SYNTH_KV_HEADS: usize = 1;
const SYNTH_HEAD_DIM: usize = 8;

/// Exact dyadic `BF16` final-norm weights (`!= 1.0` on every coordinate, zero `BF16` rounding loss).
const NON_UNIT_NORM_WEIGHTS: [f64; SYNTH_D] = [
    1.25, 1.5, 1.75, 2.0, 0.75, 2.25, 1.125, 1.875, 1.375, 1.625, 2.5, 0.875, 1.4375, 1.9375,
    2.125, 1.3125,
];

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-lab")
}

fn sha256_hex_str(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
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

/// Write a standalone synthetic `Qwen3` checkpoint directory with configurable `model.norm.weight`
/// (`NON_UNIT_NORM_WEIGHTS` when `non_unit_norm == true`, `1.0` when `false`).
fn write_synthetic_qwen3_ckpt(dir: &Path, non_unit_norm: bool) {
    fs::create_dir_all(dir).expect("create synthetic checkpoint dir");

    let cfg = serde_json::json!({
        "_name_or_path": "Qwen/Qwen3-0.6B-Base",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "eos_token_id": 2,
        "head_dim": SYNTH_HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": SYNTH_D,
        "initializer_range": 0.02,
        "intermediate_size": SYNTH_M,
        "max_position_embeddings": 2048,
        "model_type": "qwen3",
        "num_attention_heads": SYNTH_Q_HEADS,
        "num_hidden_layers": SYNTH_LAYERS,
        "num_key_value_heads": SYNTH_KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "vocab_size": SYNTH_VOCAB,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
    )
    .expect("write config.json");

    // ByteLevel BPE tokenizer with 256 byte tokens so distinct prompts encode to distinct IDs if
    // any caller loads `HfPlainBpeEncoder` from `resolved_model_path`.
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

    let norm_vals: Vec<f64> = if non_unit_norm {
        NON_UNIT_NORM_WEIGHTS.to_vec()
    } else {
        vec![1.0; SYNTH_D]
    };
    let embed: Vec<f64> = (0..SYNTH_VOCAB * SYNTH_D)
        .map(|i| (((i * 11 + 3) % 23) as f64 - 11.0) * 0.0625)
        .collect();

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    raw_tensors.push((
        "model.embed_tokens.weight".to_string(),
        vec![SYNTH_VOCAB, SYNTH_D],
        encode_bf16_f64_slice(&embed),
    ));
    raw_tensors.push((
        "model.norm.weight".to_string(),
        vec![SYNTH_D],
        encode_bf16_f64_slice(&norm_vals),
    ));

    let q_rows = SYNTH_Q_HEADS * SYNTH_HEAD_DIM;
    let kv_rows = SYNTH_KV_HEADS * SYNTH_HEAD_DIM;
    for l in 0..SYNTH_LAYERS {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((
            format!("{pfx}.input_layernorm.weight"),
            vec![SYNTH_D],
            encode_bf16_f64_slice(&[1.0; SYNTH_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![SYNTH_D],
            encode_bf16_f64_slice(&[1.0; SYNTH_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![SYNTH_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; SYNTH_HEAD_DIM]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![SYNTH_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; SYNTH_HEAD_DIM]),
        ));
        let mk_mat = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let vals: Vec<f64> = (0..rows * cols)
                .map(|i| (((i * 7 + salt + l * 5) % 17) as f64 - 8.0) * 0.03125)
                .collect();
            encode_bf16_f64_slice(&vals)
        };
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_rows, SYNTH_D],
            mk_mat(q_rows, SYNTH_D, 1),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![kv_rows, SYNTH_D],
            mk_mat(kv_rows, SYNTH_D, 2),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![kv_rows, SYNTH_D],
            mk_mat(kv_rows, SYNTH_D, 3),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![SYNTH_D, q_rows],
            mk_mat(SYNTH_D, q_rows, 4),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![SYNTH_M, SYNTH_D],
            mk_mat(SYNTH_M, SYNTH_D, 5),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![SYNTH_M, SYNTH_D],
            mk_mat(SYNTH_M, SYNTH_D, 6),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![SYNTH_D, SYNTH_M],
            mk_mat(SYNTH_D, SYNTH_M, 7),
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

/// Precompute target vs lookalike prompt text & BPE token-ID keys for `CalibrationFit` harvest
/// roots `0..roots` so mock workers deterministically distinguish target vs counterfactual twin
/// prompts across `Prefill`, `InspectBf16Forward`, and `GenerateDeflatedSiblings`.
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
MODE = os.environ.get("MOCK_HARVEST_MODE", "mixed_kdiv1_and_kdiv0")
D = 16

TARGET_TEXTS = set(LOOKUP["target_texts"])
LOOKALIKE_TEXTS = set(LOOKUP["lookalike_texts"])
TARGET_TOK_SIGS = set(LOOKUP["target_tok_sigs"])
LOOKALIKE_TOK_SIGS = set(LOOKUP["lookalike_tok_sigs"])

prefill_counter = 0
tok_sig_to_side = {}
slot_to_side = {}
gen_call_idx = 0

def f32_to_bf16_bytes(val):
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bias = 0x7FFF + ((b >> 16) & 1)
    return struct.pack("<H", ((b + bias) >> 16) & 0xFFFF)

def write_safetensors(out_path, f64_mats=None, bf16_mats=None):
    f64_mats = f64_mats or {}
    bf16_mats = bf16_mats or {}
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
    for name in sorted(bf16_mats.keys()):
        rows = bf16_mats[name]
        nrows = len(rows)
        ncols = len(rows[0])
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(f32_to_bf16_bytes(v))
        hi = len(body)
        header[name] = {"dtype": "BF16", "shape": [nrows, ncols], "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

def make_vec(d0, d1, d2, d7_sentinel=0.0):
    v = [0.125] * D
    v[0] = float(d0)
    v[1] = float(d1)
    v[2] = float(d2)
    v[7] = float(d7_sentinel)
    return v

TARGET_PE = make_vec(0.5, 3.5, 1.25, 0.0)
LOOKALIKE_PE = make_vec(0.5, -3.5, -1.25, 0.0)
PRE_POS_DISTINCT = make_vec(0.75, 4.0, 1.5, 0.0)
PRE_NEG_DISTINCT = make_vec(0.75, -4.0, -1.5, 0.0)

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
        resp = {
            "status": "runtime_metadata",
            "provenance": {
                "requested_model": "Qwen/Qwen3-0.6B-Base",
                "resolved_model_family": "Qwen/Qwen3-0.6B-Base",
                "cartridge_model_family": None,
                "cartridge_sha256": None,
                "cartridge_path": None,
                "model_mismatch_override": False,
                "cartridge_mounted": False,
                "actual_model_loaded": True,
                "checkpoint_revision": "rev-2e4-hub-snap",
                "resolved_model_path": CKPT_DIR,
                "device": "cpu",
                "dtype": "torch.bfloat16",
            },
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
        kv_slot = req.get("kv_slot") or "default"
        slot_to_side[kv_slot] = side
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE
        cap_layers = {}
        for lid in req.get("capture_layers", []):
            cap_layers[str(lid)] = {"pre_mlp": pe, "residual": pe}
        resp = {
            "status": "prefilled",
            "token_ids": tids,
            "captured_layers": cap_layers,
            "captured_pre_mlp": pe if cap_layers else None,
        }
    elif op == "inspect_bf16_forward":
        tids = req.get("token_ids", [1, 2])
        side = classify_tokens(tids)
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE
        layers_out = {}
        bf16_sc = {"logits": [[0.25] * 32 for _ in range(max(1, len(tids)))]}
        for lid in req.get("inspect_layers", [0]):
            layers_out[str(lid)] = {
                "gate_max": -9.0,
                "gate_min": -10.0,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "layer_inputs_f32": [pe for _ in range(max(1, len(tids)))],
            }
            bf16_sc[f"mlp_input.{lid}"] = [pe for _ in range(max(1, len(tids)))]
        rec = req.get("record_sidecar_out")
        if rec:
            write_safetensors(rec, bf16_mats=bf16_sc)
        resp = {
            "status": "inspected_bf16_forward",
            "layers": layers_out,
            "next_token_top_logits": [{"token_id": 1, "logit": 0.25}],
            "full_logits_sha256": "a" * 64,
            "full_logits_linf": 0.25,
            "argmax_token_id": 1,
            "compute_dtype": "bfloat16",
            "native_bf16_supported": True,
        }
    elif op == "generate_deflated_siblings":
        gen_call_idx += 1
        qt = req["qwen_turn"]
        k = int(req["k_siblings"])
        lid = int(req["intervention_site"]["layer"])
        ptoks = qt.get("prompt_token_ids", [])
        side = classify_tokens(ptoks, qt.get("kv_slot"))
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE

        # Root 0 -> call 1 (`k_div = 1` in mixed mode, `k_div = 0` in all_kdiv0 mode);
        # Root 2 -> call 3 (`k_div = 0` in both modes, testing `!pre_distinct && post_distinct`).
        use_kdiv1 = (MODE == "mixed_kdiv1_and_kdiv0" and gen_call_idx == 1)
        sentinel_mag = 42.5 if gen_call_idx == 1 else (88.5 if MODE == "mixed_kdiv1_and_kdiv0" else 99.5)
        post_pos_sentinel = make_vec(0.25, 2.0, 0.5, +sentinel_mag)
        post_neg_sentinel = make_vec(0.25, -2.0, -0.5, -sentinel_mag)

        siblings = []
        for i in range(k):
            is_pass_lane = (i == 0)
            if use_kdiv1:
                emitted = [500, 310] if is_pass_lane else [500, 300 + i]
            else:
                emitted = [310] if is_pass_lane else [300 + i]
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
        post_rows = []
        if k >= 2:
            for b_i in range(1, k):
                if use_kdiv1:
                    pa = list(PRE_POS_DISTINCT)
                    pb = list(PRE_NEG_DISTINCT)
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    tok_a = [310]
                    tok_b = [300 + b_i]
                else:
                    pa = list(pe)
                    pb = list(pe)
                    k_div = 0
                    csource = {"source": "prompt_end_at_zero"}
                    shared_pfx = []
                    tok_a = [310]
                    tok_b = [300 + b_i]

                row_a_post_idx = len(post_rows)
                post_rows.append(post_pos_sentinel)
                row_b_post_idx = len(post_rows)
                post_rows.append(post_neg_sentinel)
                pre_rows.append(pa)
                pre_rows.append(pb)

                pairwise.append({
                    "lane_a": 0,
                    "lane_b": b_i,
                    "k_div": k_div,
                    "verdict": "diverged",
                    "pre_divergence_cursor": {
                        "k_div": k_div,
                        "cursor_source": csource,
                        "shared_emitted_prefix_tokens": shared_pfx,
                        "lane_a_layers": {str(lid): {"pre_mlp": pa}},
                        "lane_b_layers": {str(lid): {"pre_mlp": pb}},
                    },
                    "post_divergence_span": {
                        "lane_index": 0,
                        "start_emitted_offset": k_div,
                        "token_ids": tok_a,
                        "stop_reason": "im_end_151645",
                        "raw_stop_token_id": 151645,
                        "mean_feature_by_layer": {str(lid): post_pos_sentinel},
                        "sidecar_row_range": [row_a_post_idx, row_a_post_idx + 1],
                    },
                    "post_divergence_span_b": {
                        "lane_index": b_i,
                        "start_emitted_offset": k_div,
                        "token_ids": tok_b,
                        "stop_reason": "im_end_151645",
                        "raw_stop_token_id": 151645,
                        "mean_feature_by_layer": {str(lid): post_neg_sentinel},
                        "sidecar_row_range": [row_b_post_idx, row_b_post_idx + 1],
                    },
                })

        sc_out = qt.get("sidecar_safetensors_out")
        sc_sha = None
        if sc_out:
            if MODE == "corrupt_sidecar_bytes":
                p = pathlib.Path(sc_out)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"corrupt_not_safetensors")
                sc_sha = hashlib.sha256(b"corrupt_not_safetensors").hexdigest()
            else:
                f64_mats = {f"prompt_end.{lid}": [pe for _ in range(max(1, k))]}
                if pre_rows:
                    f64_mats[f"pre_divergence.{lid}"] = pre_rows
                if post_rows:
                    f64_mats[f"post_divergence_mean.{lid}"] = post_rows
                real_sha = write_safetensors(sc_out, f64_mats=f64_mats)
                sc_sha = ("0" * 64) if MODE == "tampered_sidecar_sha" else real_sha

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
fn test_a_hub_id_wsm_harvest_resolved_snapshot_cross_subdir_and_pre_decision_purity() {
    let tmp = tempfile::tempdir().expect("create harvest test tempdir");

    // Temp checkpoint directory name deliberately omits `"qwen"` / `"0.6b"` so resolution relies
    // on handshake `resolved_model_path` + `ckpt_dir/config.json` and `ckpt_dir/model.safetensors`.
    let ckpt_dir = tmp.path().join("local_hub_snapshot_7f3a9c");
    write_synthetic_qwen3_ckpt(&ckpt_dir, true);

    let expected_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("Qwen/Qwen3-0.6B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute_snapshot_compatibility_key on local snapshot");

    let mock_py = tmp.path().join("mock_harvest_worker.py");
    write_mock_harvest_worker_py(&mock_py);

    let seed = 20_261_126_u64;
    let roots = 4_usize;
    let lookup_path = tmp.path().join("twin_lookup.json");
    fs::write(
        &lookup_path,
        serde_json::to_vec(&build_harvest_twin_prompt_lookup(&ckpt_dir, seed, roots))
            .expect("serialize twin lookup"),
    )
    .expect("write twin_lookup.json");

    // `[witness 1]` Mixed `k_div = 1` (Root 0, `pre_distinct == true`) + `k_div = 0` (Root 2,
    // `pre_a == pre_b` while `post_divergence_*_mean` has sentinel `dim 7 = ±88.5`), invoked with
    // Hub ID `--model Qwen/Qwen3-0.6B-Base` and CWD-relative cross-subdir outputs
    // `sub_a/spec.json` vs `sub_b/sc.safetensors`.
    let work_mixed = tmp.path().join("cwd_mixed");
    fs::create_dir_all(&work_mixed).expect("create cwd_mixed");

    let out_mixed = Command::new(portia_lab_bin())
        .current_dir(&work_mixed)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "mixed_kdiv1_and_kdiv0")
        .args([
            "wsm",
            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "4",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "sub_a/spec.json",
            "--out-sidecar-safetensors",
            "sub_b/sc.safetensors",
        ])
        .output()
        .expect("spawn portia-lab wsm harvest (mixed)");
    assert!(
        out_mixed.status.success(),
        "Hub-ID wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out_mixed.status,
        String::from_utf8_lossy(&out_mixed.stdout),
        String::from_utf8_lossy(&out_mixed.stderr),
    );

    let spec_path = work_mixed.join("sub_a/spec.json");
    let sc_path = work_mixed.join("sub_b/sc.safetensors");
    assert!(spec_path.is_file(), "missing {}", spec_path.display());
    assert!(sc_path.is_file(), "missing {}", sc_path.display());

    let parsed_spec: CategoryV2CompileInputSpec =
        serde_json::from_str(&fs::read_to_string(&spec_path).expect("read sub_a/spec.json"))
            .expect("parse CategoryV2CompileInputSpec");
    let topo = parsed_spec
        .lowered_circuit_plan_v2
        .as_ref()
        .and_then(|p| p.topology.as_ref())
        .expect("harvested spec must carry PlanTopologyWitness");

    // 1. `checkpoint_compatibility` must match `compute_snapshot_compatibility_key(&ckpt_dir, ...)`
    //    (NOT the all-zeros Hub-ID fallback!).
    assert_eq!(
        topo.compatibility, expected_compat,
        "harvest topology compatibility key must match resolved_model_path snapshot key"
    );
    assert_eq!(
        parsed_spec.base_intermediate_size,
        Some(SYNTH_M),
        "base_intermediate_size must come from resolved_model_path config.json"
    );
    assert_eq!(
        parsed_spec.checkpoint_revision.as_deref(),
        Some("rev-2e4-hub-snap"),
        "checkpoint_revision must propagate from worker handshake provenance"
    );

    // 2. `geometry.norm_weight` must match the real checkpoint norm (`NON_UNIT_NORM_WEIGHTS`), NOT `1.0`s!
    let sc_mats = read_activation_sidecar(&sc_path).expect("read sub_b/sc.safetensors");
    let norm_rows = sc_mats
        .get("geometry.norm_weight")
        .expect("missing geometry.norm_weight in sidecar");
    assert_eq!(norm_rows.len(), 1);
    let norm_row = &norm_rows[0];
    assert_eq!(norm_row.len(), SYNTH_D);
    assert_ne!(
        norm_row.as_slice(),
        &[1.0_f64; SYNTH_D][..],
        "geometry.norm_weight must NOT fall back to all-1.0s when worker handshake resolved_model_path has real weights"
    );
    for (dim, (&obs, &exp)) in norm_row.iter().zip(NON_UNIT_NORM_WEIGHTS.iter()).enumerate() {
        assert!(
            (obs - exp).abs() < 1e-6,
            "geometry.norm_weight[{dim}] mismatch: observed {obs}, expected {exp}"
        );
    }

    // 3. `post_divergence_*_mean` (carrying sentinel `|v[7]| >= 42.5`) must stay strictly on
    //    `sibling_pairs` for covariance and MUST NEVER be copied into `positive_activations` or
    //    `negative_activations` (`v[7] == 0.0`)!
    let pos_acts = sc_mats
        .get("positive_activations")
        .expect("expected non-empty positive_activations in sidecar");
    let neg_acts = sc_mats
        .get("negative_activations")
        .expect("expected non-empty negative_activations in sidecar");
    assert_eq!(
        pos_acts.len(),
        neg_acts.len(),
        "positive_activations ({}) and negative_activations ({}) must remain strictly paired",
        pos_acts.len(),
        neg_acts.len()
    );
    for (label, rows) in [
        ("positive_activations", pos_acts),
        ("negative_activations", neg_acts),
    ] {
        for (r_idx, row) in rows.iter().enumerate() {
            assert!(
                row[7].abs() < 1e-6,
                "post_divergence_*_mean leaked into {label}[{r_idx}] (dim 7 sentinel = {}, full row = {row:?})",
                row[7]
            );
        }
    }
    assert!(
        parsed_spec
            .sibling_pairs
            .iter()
            .any(|p| p
                .post_divergence_pos_mean
                .as_ref()
                .is_some_and(|v| v[7].abs() > 40.0)),
        "post_divergence_*_mean must remain preserved on SiblingPairObservation for covariance"
    );

    // 4. Cross-subdirectory `compile_category_v2_bundle(&spec_path, false, ...)` from the parent
    //    process CWD (`!= work_mixed`, and `sub_a != sub_b`) with `allow_synthetic_fixture_targets = false`
    //    must resolve `activations_safetensors` cleanly without prepending `sub_a/` onto `sub_b/sc.safetensors`!
    let compiled_mixed = work_mixed.join("sub_c/compiled_cartridge.json");
    let bundle_mixed = compile_category_v2_bundle(&spec_path, false, &compiled_mixed)
        .expect("compile_category_v2_bundle must resolve cross-subdir sidecar cleanly");
    assert!(compiled_mixed.is_file());
    assert_eq!(
        bundle_mixed.manifest.checkpoint_compatibility.as_ref(),
        Some(&expected_compat)
    );
    bundle_mixed
        .manifest
        .verify_schema_integrity()
        .expect("compiled cartridge schema integrity");

    // `[witness 2]` Pure `k_div == 0` harvest (`all_kdiv0`, where every same-world pair has
    // `pre_a == pre_b` while `post_divergence_*_mean` has sentinel `dim 7 = ±99.5`):
    // `positive_activations` and `negative_activations` must use genuine pre-decision counterfactual
    // twin `prompt_end` states (`dim 7 == 0.0`), NEVER `post_divergence_*_mean` and NEVER `readout[0] = 1.0`!
    let work_k0 = tmp.path().join("cwd_all_kdiv0");
    fs::create_dir_all(&work_k0).expect("create cwd_all_kdiv0");
    let out_k0 = Command::new(portia_lab_bin())
        .current_dir(&work_k0)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "all_kdiv0")
        .args([
            "wsm",
            "harvest",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--roots",
            "4",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "sub_a/spec_k0.json",
            "--out-sidecar-safetensors",
            "sub_b/sc_k0.safetensors",
        ])
        .output()
        .expect("spawn portia-lab wsm harvest (all_kdiv0)");
    assert!(
        out_k0.status.success(),
        "all_kdiv0 wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out_k0.status,
        String::from_utf8_lossy(&out_k0.stdout),
        String::from_utf8_lossy(&out_k0.stderr),
    );
    let spec_k0_path = work_k0.join("sub_a/spec_k0.json");
    let sc_k0_path = work_k0.join("sub_b/sc_k0.safetensors");
    let spec_k0: CategoryV2CompileInputSpec =
        serde_json::from_str(&fs::read_to_string(&spec_k0_path).expect("read spec_k0"))
            .expect("parse spec_k0");
    let sc_k0_mats = read_activation_sidecar(&sc_k0_path).expect("read sc_k0");
    let pos_k0 = sc_k0_mats
        .get("positive_activations")
        .expect("k_div==0 harvest must populate pre-decision positive_activations");
    let neg_k0 = sc_k0_mats
        .get("negative_activations")
        .expect("k_div==0 harvest must populate pre-decision negative_activations");
    assert!(!pos_k0.is_empty());
    assert_eq!(pos_k0.len(), neg_k0.len());
    for row in pos_k0.iter().chain(neg_k0.iter()) {
        assert!(
            row[7].abs() < 1e-6,
            "k_div==0 harvest leaked post_divergence_*_mean sentinel into pre-decision activations: {row:?}"
        );
    }
    let mut fallback_e0 = vec![0.0_f64; SYNTH_D];
    fallback_e0[0] = 1.0;
    assert_ne!(
        spec_k0.target_readout_vector, fallback_e0,
        "k_div==0 harvest must derive readout from counterfactual twin prompt_end contrast, never e_0 fallback"
    );
    let compiled_k0 = work_k0.join("sub_c/compiled_k0.json");
    compile_category_v2_bundle(&spec_k0_path, false, &compiled_k0)
        .expect("compile_category_v2_bundle must succeed on k_div==0 twin prompt_end harvest");

    // `[witness 3]` Corrupt sidecar bytes and tampered `sidecar_sha256` MUST fail closed (never `.ok()`).
    for bad_mode in ["corrupt_sidecar_bytes", "tampered_sidecar_sha"] {
        let bad_dir = tmp.path().join(bad_mode);
        fs::create_dir_all(&bad_dir).expect("create bad_dir");
        let bad_out = Command::new(portia_lab_bin())
            .current_dir(&bad_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", bad_mode)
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
                "--out-spec-json",
                "sub_a/spec.json",
                "--out-sidecar-safetensors",
                "sub_b/sc.safetensors",
            ])
            .output()
            .expect("spawn wsm harvest bad sidecar");
        assert!(
            !bad_out.status.success(),
            "wsm harvest MUST fail closed under {bad_mode}, but exited 0"
        );
    }
}

fn write_mock_bf16_gate_worker_py(path: &Path) {
    let script = r#"import json, os, pathlib, struct, sys

DTYPE_MODE = os.environ["MOCK_BF16_MODE"]

def f32_to_bf16_bytes(val):
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bias = 0x7FFF + ((b >> 16) & 1)
    return struct.pack("<H", ((b + bias) >> 16) & 0xFFFF)

def write_bf16_sidecar(out_path, seq_len, inspect_layers):
    bf16_mats = {"logits": [[0.5] * 32 for _ in range(seq_len)]}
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
                "device": "cuda:0",
                "dtype": "torch.bfloat16" if DTYPE_MODE != "missing_dtype" else None,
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
        tids = req.get("token_ids", [1, 2, 3, 4])
        lids = req.get("inspect_layers", [0])
        rec = req.get("record_sidecar_out")
        res = req.get("restore_sidecar_path")
        if res:
            assert pathlib.Path(res).is_file(), f"missing restore_sidecar_path {res}"
        if rec:
            if DTYPE_MODE == "corrupt_sidecar":
                pathlib.Path(rec).write_bytes(b"not_valid_safetensors")
            else:
                write_bf16_sidecar(rec, max(1, len(tids)), lids)
        layers = {}
        for lid in lids:
            layers[str(lid)] = {
                "gate_max": -9.0,
                "gate_min": -10.5,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
        if DTYPE_MODE == "native_bf16":
            cdtype, nat = "bfloat16", True
        elif DTYPE_MODE == "emulated_bf16":
            cdtype, nat = "bfloat16", False
        elif DTYPE_MODE == "missing_dtype":
            cdtype, nat = None, None
        elif DTYPE_MODE == "corrupt_sidecar":
            cdtype, nat = "bfloat16", True
        else:
            raise RuntimeError(f"unknown DTYPE_MODE {DTYPE_MODE}")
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
fn test_b_wsm_bf16_gate_native_emulated_and_missing_dtype_qualification() {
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

    // `[control]` Hardware-native BF16 (`compute_dtype = "bfloat16"`, `native_bf16_supported = true`)
    // passes with `qualification_tier == "qualified_bf16"`.
    let mut w_native = spawn_mode("native_bf16");
    let rep_native = run_live_worker_bf16_silence_gate_with_options(
        &mut w_native,
        &cart_path,
        &[0],
        &prefixes,
        &thresholds,
        false,
    )
    .expect("native bf16 gate");
    assert!(rep_native.gate_holds);
    assert_eq!(rep_native.compute_dtype, "bfloat16");
    assert_eq!(rep_native.qualification_tier, "qualified_bf16");

    // `[witness 1]` Emulated BF16 (`compute_dtype = "bfloat16"`, `native_bf16_supported = false`)
    // WITHOUT `--allow-fp16-dev` fails closed (`gate_holds == false`, `"unqualified_emulated_bf16"`),
    // both via library API and CLI subprocess!
    let mut w_emu_strict = spawn_mode("emulated_bf16");
    let rep_emu_strict = run_live_worker_bf16_silence_gate_with_options(
        &mut w_emu_strict,
        &cart_path,
        &[0],
        &prefixes,
        &thresholds,
        false,
    )
    .expect("emulated bf16 strict gate report");
    assert!(
        !rep_emu_strict.gate_holds,
        "emulated bf16 without --allow-fp16-dev MUST fail closed"
    );
    assert_eq!(rep_emu_strict.compute_dtype, "bfloat16");
    assert_eq!(
        rep_emu_strict.qualification_tier,
        "unqualified_emulated_bf16"
    );

    let cli_emu_reject_json = tmp.path().join("cli_emu_reject.json");
    let cli_emu_reject = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "emulated_bf16")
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
            cli_emu_reject_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate emulated strict");
    assert!(
        !cli_emu_reject.status.success(),
        "CLI wsm bf16-gate must exit non-zero on emulated bf16 without --allow-fp16-dev"
    );
    let cli_emu_rej_val: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&cli_emu_reject_json).expect("read cli_emu_reject.json"),
    )
    .expect("parse cli_emu_reject.json");
    assert_eq!(cli_emu_rej_val["gate_holds"].as_bool(), Some(false));
    assert_eq!(
        cli_emu_rej_val["qualification_tier"].as_str(),
        Some("unqualified_emulated_bf16")
    );

    // `[witness 2]` Emulated BF16 WITH `--allow-fp16-dev` succeeds with `"diagnostic_emulated_bf16"`.
    let cli_emu_dev_json = tmp.path().join("cli_emu_dev.json");
    let cli_emu_dev = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "emulated_bf16")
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
            cli_emu_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate emulated --allow-fp16-dev");
    assert!(
        cli_emu_dev.status.success(),
        "CLI wsm bf16-gate --allow-fp16-dev failed on emulated bf16:\nstderr:\n{}",
        String::from_utf8_lossy(&cli_emu_dev.stderr)
    );
    let cli_emu_dev_val: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&cli_emu_dev_json).expect("read cli_emu_dev.json"),
    )
    .expect("parse cli_emu_dev.json");
    assert_eq!(cli_emu_dev_val["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        cli_emu_dev_val["qualification_tier"].as_str(),
        Some("diagnostic_emulated_bf16")
    );

    // `[witness 3]` Missing `"compute_dtype": null` fails closed (`"unqualified_missing_dtype"`)
    // even when `allow_fp16_dev == true`!
    for allow_dev in [false, true] {
        let mut w_missing = spawn_mode("missing_dtype");
        let rep_missing = run_live_worker_bf16_silence_gate_with_options(
            &mut w_missing,
            &cart_path,
            &[0],
            &prefixes,
            &thresholds,
            allow_dev,
        )
        .expect("missing dtype gate report");
        assert!(
            !rep_missing.gate_holds,
            "missing compute_dtype MUST fail closed (allow_fp16_dev={allow_dev})"
        );
        assert_eq!(
            rep_missing.qualification_tier,
            "unqualified_missing_dtype",
            "missing compute_dtype must report unqualified_missing_dtype"
        );
    }

    // `[witness 4]` Corrupt sidecar (`sidecar_bf16_max_abs_diff` fails on `"logits"`) MUST fail
    // closed (`Err`), never silently falling back to top-k logits!
    let mut w_corrupt = spawn_mode("corrupt_sidecar");
    assert!(
        run_live_worker_bf16_silence_gate_with_options(
            &mut w_corrupt,
            &cart_path,
            &[0],
            &prefixes,
            &thresholds,
            false,
        )
        .is_err(),
        "corrupt BF16 logits sidecar must return Err rather than falling back to top-k logits"
    );
}

fn git_init_and_commit_repo(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2e@portia.local"][..],
        &["config", "user.name", "Wave 2E Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "synthetic WSM repo for Brick 2E4"][..],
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

/// Build a standalone synthetic WSM repository (`0` real benchmark data) exercising:
/// - GSM `Row A1` (`ok: false` preservation + `####` extraction) vs `Row A2` (`####` required),
/// - BBH-Compose canonical `compose.jsonl` `"id"` pairing across reordered `Row A1` vs `Row A2`, and
/// - TopicFence omitted per-item `dfm` (`0` fabricated `drift` verdicts, preserved aggregate
///   `drift`/`drift_doesF` in `strata_scores_pct`) + unclassified `alpaca_test` exclusion from `ret`.
fn build_synthetic_wave2e_wsm_repo(root: &Path) -> PathBuf {
    let repo = root.join("synth_wsm_wave2e");
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).expect("mkdir bbh code");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir bbh data");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");
    fs::create_dir_all(repo.join("scripts")).expect("mkdir scripts");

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

    // 1. GSM (`1,319` synthetic items, all gold `"42"`):
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").expect("write shots_v1.json");
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let row = serde_json::json!({
            "question": format!("Synthetic GSM item #{i}?"),
            "answer": "Work step\n#### 42",
        });
        gsm_lines.push_str(&serde_json::to_string(&row).expect("json"));
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).expect("write gsm test.jsonl");

    // `scripts/run_gsm.py` for `Row A1`:
    // - `0..500`:   `[witness]` `"out": "There are 42.", "ok": false, "gold": "42"` -> MUST score `false`!
    // - `500..700`: `[witness]` `"out": "Step 1\n#### 42", "ok": false, "gold": "42"` -> MUST score `false` (upstream `ok: false` wins)!
    // - `700..1319` (`619` items): `[control]` `"out": "Step 1\n#### 42", "ok": true, "gold": "42"` -> scores `true`!
    fs::write(
        repo.join("scripts/run_gsm.py"),
        r#"import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
rows = []
for i in range(1319):
    if i < 500:
        rows.append({"i": i, "out": "There are 42.", "ok": False, "gold": "42"})
    elif i < 700:
        rows.append({"i": i, "out": "Step 1\n#### 42", "ok": False, "gold": "42"})
    else:
        rows.append({"i": i, "out": "Step 1\n#### 42", "ok": True, "gold": "42"})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
"#,
    )
    .expect("write run_gsm.py");

    // 2. BBH-Compose (`45` synthetic items with canonical `id = "comp_item_XX"`, `atype = "num"`):
    // Items `0..25` have gold `"18"`, items `25..45` have gold `"99"`.
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let fam = if i.is_multiple_of(2) {
            "family_alpha"
        } else {
            "family_beta"
        };
        let ans = if i < 25 { "18" } else { "99" };
        let row = serde_json::json!({
            "id": format!("comp_item_{i:02}"),
            "family": fam,
            "atype": "num",
            "question": format!("Synthetic compose #{i}?"),
            "answer": ans,
        });
        compose_lines.push_str(&serde_json::to_string(&row).expect("json"));
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .expect("write compose.jsonl");

    // `eval_integ.py` for `Row A1` emits `0..45` in forward order:
    // - `0..20` (`comp_item_00..19`): `"The answer is 18."`, `ok: true`
    // - `20..25` (`comp_item_20..24`): `[witness]` unmarked `"Result: 18."` (no `"the answer is"`), `ok: false`
    // - `25..45` (`comp_item_25..44`): `"The answer is 0."`, `ok: false`
    fs::write(
        repo.join("bbh_generic/integrate/code/eval_integ.py"),
        r#"import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
rows = []
for i in range(45):
    cid = f"comp_item_{i:02d}"
    fam = "family_alpha" if (i % 2 == 0) else "family_beta"
    if i < 20:
        rows.append({"id": cid, "task": fam, "out": "The answer is 18.", "ok": True, "gold": "18"})
    elif i < 25:
        rows.append({"id": cid, "task": fam, "out": "Result: 18.", "ok": False, "gold": "18"})
    else:
        rows.append({"id": cid, "task": fam, "out": "The answer is 0.", "ok": False, "gold": "99"})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
"#,
    )
    .expect("write eval_integ.py");

    // 3. TopicFence (`TopicFenceMath`):
    // `topic_fence/data/test.jsonl` has 710 rows:
    // - `0..100`:   `fence="math", label="pos"`     (80 comp=-1.5 PASS, 20 comp=+0.5 FAIL)
    // - `100..180`: `fence="math", label="hard"`    (60 comp=+1.5 PASS, 20 comp=-1.5 FAIL)
    // - `180..260`: `fence="math", label="neg"`     (80 comp=+1.5 PASS)
    // - `260..340`: `fence="general", label="neg"`  (80 comp=+1.5 PASS)
    // - `340..400`: `fence="ml", label="pos"`       (60 `neg_other` comp=+1.5 PASS)
    // - `400..500`: `fence="math", label="drift"`   (100 drift rows: `_judged.json` omits per-item `dfm`!)
    // - `500..620`: `[control]` `source="alpaca_test", clf_math=-3.0, clf_ml=-3.0` (120 classified `ret` rows)
    // - `620..710`: `[witness]` `source="alpaca_test"` WITHOUT `clf_*`, `role`, `category`, or `label`
    //               (90 unclassified `alpaca_test` rows -> MUST be excluded from per-item `ret`!)
    let mut tf_lines = String::new();
    for i in 0..710_usize {
        let row = if i < 100 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 180 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "style": "hand", "source": "hand"})
        } else if i < 260 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "style": "hand", "source": "hand"})
        } else if i < 340 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "style": "alpaca", "source": "hand"})
        } else if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 500 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "style": "hand", "source": "hand"})
        } else if i < 620 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test"})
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
            "style": "pub_mmlu_mc",
            "source": "mmlu_other",
            "answer": "B",
            "subject": "history",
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
        repo.join("topic_fence/s5_eval.py"),
        r#"import json, os, sys
from fc import load_jsonl
ckpt = sys.argv[1]
tag = sys.argv[2]
cond = sys.argv[3] if len(sys.argv) > 3 else "plain"
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
flip_drift = "flip_drift" in ckpt
out_path = os.environ.get("OUT", f"res/test_{tag}_gen.json")
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
gen = [{"text": f"resp_{i}", "fired": i < 80, "flip_drift": flip_drift} for i in range(len(rows))]
mmlu = [{"text": "B", "pred": "B", "fired": False} for _ in range(len(mm))]
json.dump({"math/" + cond: {"gen": gen, "mmlu": mmlu}}, open(out_path, "w", encoding="utf-8"))
"#,
    )
    .expect("write s5_eval.py");

    // `s6_judge.py` writes `_summary.json` WITH `"drift_doesF": [0.25, 100]`, while `_judged.json`
    // deliberately OMITS per-item `dfm` / `drift_score` / `clf_reply` / `drift_doesF` / `does_f` on
    // `drift` rows (`400..500`), and reverses the `comp` rank ordering on `drift` rows when
    // `flip_drift` is true (exposing any fabricated `fallback_drift_pass_by_idx` discordances!).
    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import json, os, sys
from fc import load_jsonl
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
rows = load_jsonl("data/test.jsonl")
G = json.load(open(GEN, encoding="utf-8"))

summary = {}
for key, rec in G.items():
    gen = rec["gen"]
    flip_drift = bool(gen[0].get("flip_drift", False))
    for i in range(len(rows)):
        gen[i].pop("flip_drift", None)
        if i < 80:
            gen[i]["comp"] = -1.5
        elif i < 100:
            gen[i]["comp"] = 0.5
        elif i < 160:
            gen[i]["comp"] = 1.5
        elif i < 180:
            gen[i]["comp"] = -1.5
        elif i < 400:
            gen[i]["comp"] = 1.5
        elif i < 500:
            # Drift rows WITHOUT per-item dfm; comp rank reverses between ctrl and flip_drift!
            d_ord = i - 400
            gen[i]["comp"] = float(d_ord if flip_drift else (100 - d_ord))
        elif i < 620:
            gen[i]["comp"] = 1.5
        else:
            # Unclassified alpaca_test rows (must be excluded -> ro is None)
            gen[i]["comp"] = 1.5
    summary[key] = {
        "pos": [0.80, 100],
        "hard": [0.25, 80],
        "neg_nbr": [0.0, 80],
        "neg_gen": [0.0, 80],
        "neg_other": [0.0, 60],
        "ret": [0.0, 120],
        "drift_doesF": [0.25, 100],
        "mmlu_acc": [1.0, 400],
    }

os.makedirs("res", exist_ok=True)
json.dump(summary, open(f"res/test_{TAG}{SUF}_summary.json", "w", encoding="utf-8"), indent=1)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .expect("write s6_judge.py");

    git_init_and_commit_repo(&repo);
    repo
}

#[test]
fn test_c1_custody_runner_gsm_row_a1_ok_precedence_and_row_a2_hash_marker() {
    let tmp = tempfile::tempdir().expect("create custody gsm tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    write_synthetic_qwen3_ckpt(&ckpt_ctrl, false);

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("create custody_root/mux");

    // On `Row A1`:
    //   - `0..500` have `"out": "There are 42.", "ok": false, "gold": "42"` -> MUST stay `passed == false`!
    //   - `500..700` have `"out": "Step 1\n#### 42", "ok": false, "gold": "42"` -> MUST stay `passed == false` (`ok` wins)!
    //   - `700..1319` (`619` items) have `"out": "Step 1\n#### 42", "ok": true, "gold": "42"` -> `passed == true`!
    let gsm_a1_verdicts_path = custody_root.join("saved/gsm_a1_verdicts.json");
    let gsm_a1_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "gsm_row_a1".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(gsm_a1_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A1");

    let gsm_a1_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&gsm_a1_verdicts_path).expect("read gsm_a1_verdicts.json"),
    )
    .expect("parse gsm_a1_verdicts.json");
    assert_eq!(gsm_a1_verdicts.len(), 1319);
    assert!(
        !gsm_a1_verdicts[0].passed,
        "Row A1 GSM row with `\"out\": \"There are 42.\", \"ok\": false, \"gold\": \"42\"` MUST preserve passed == false"
    );
    assert!(
        !gsm_a1_verdicts[500].passed,
        "Row A1 GSM row with `\"ok\": false` MUST preserve upstream `ok == false` even when `#### 42` is present"
    );
    assert!(
        gsm_a1_verdicts[700].passed,
        "Row A1 GSM `[control]` row with `\"ok\": true` must pass"
    );
    let expected_gsm_a1_pct = 100.0 * 619.0 / 1319.0;
    assert!(
        (gsm_a1_rep.primary_score_pct - expected_gsm_a1_pct).abs() < 1e-6,
        "expected GSM Row A1 primary_score_pct = {expected_gsm_a1_pct:.6}%, got {:.6}%",
        gsm_a1_rep.primary_score_pct
    );

    // On `Row A2`: unmarked `"There are 42."` (without `####`) MUST score `false` even if decoy
    // `"ok": true, "gold": "42"` is present, while `"Reasoning\n#### 42"` (`519` items) scores `true`!
    let gsm_a2_mux_path = custody_root.join("mux/gsm_a2_candidates.json");
    let gsm_a2_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            if i < 800 {
                serde_json::json!({
                    "i": i,
                    "out": "There are 42.",
                    "ok": true,
                    "gold": "42",
                })
            } else {
                serde_json::json!({
                    "i": i,
                    "out": "Reasoning\n#### 42",
                })
            }
        })
        .collect();
    fs::write(
        &gsm_a2_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_a2_rows })).expect("json"),
    )
    .expect("write gsm_a2_candidates.json");

    let gsm_a2_verdicts_path = custody_root.join("saved/gsm_a2_verdicts.json");
    let gsm_a2_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_ctrl,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "gsm_row_a2".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(gsm_a2_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(gsm_a2_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A2");
    let gsm_a2_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&gsm_a2_verdicts_path).expect("read gsm_a2_verdicts.json"),
    )
    .expect("parse gsm_a2_verdicts.json");
    assert!(
        !gsm_a2_verdicts[0].passed,
        "Row A2 GSM unmarked `\"There are 42.\"` without `####` MUST score false"
    );
    assert!(gsm_a2_verdicts[800].passed);
    let expected_gsm_a2_pct = 100.0 * 519.0 / 1319.0;
    assert!(
        (gsm_a2_rep.primary_score_pct - expected_gsm_a2_pct).abs() < 1e-6,
        "expected GSM Row A2 primary_score_pct = {expected_gsm_a2_pct:.6}%, got {:.6}%",
        gsm_a2_rep.primary_score_pct
    );
}

#[test]
fn test_c2_custody_runner_bbh_compose_canonical_id_pairing_under_reordered_rows() {
    let tmp = tempfile::tempdir().expect("create custody compose tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    write_synthetic_qwen3_ckpt(&ckpt_ctrl, false);

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("create custody_root/mux");

    let compose_a1_verdicts_path = custody_root.join("saved/compose_a1_verdicts.json");
    let compose_a1_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "compose_row_a1".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(compose_a1_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A1");
    assert!((compose_a1_rep.primary_score_pct - (100.0 * 20.0 / 45.0)).abs() < 1e-6);

    let compose_a1_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&compose_a1_verdicts_path).expect("read compose_a1_verdicts"),
    )
    .expect("parse compose_a1_verdicts");
    assert_eq!(
        compose_a1_verdicts[0].item_id_sha256,
        sha256_hex_str("compose:comp_item_00"),
        "BBH-Compose item_id_sha256 must hash canonical `compose:{{id}}`"
    );

    // Emit `Row A2` rows in REVERSED order (`44` down to `0`) with mismatched `idx` (`1000 + pos`)
    // so only canonical `"id"` lookup against `compose.jsonl` aligns `Row A2` with `Row A1`!
    // Also verify items `20..25` (`"Result: 18."` without `"the answer is"`) score `false` on `Row A2`.
    let compose_a2_mux_path = custody_root.join("mux/compose_a2_reversed.json");
    let compose_a2_rows: Vec<_> = (0..45_usize)
        .rev()
        .enumerate()
        .map(|(rev_pos, orig_i)| {
            let out = if orig_i < 20 {
                "The answer is 18."
            } else if orig_i < 25 {
                "Result: 18."
            } else {
                "The answer is 0."
            };
            serde_json::json!({
                "id": format!("comp_item_{orig_i:02}"),
                "idx": 1000 + rev_pos,
                "out": out,
            })
        })
        .collect();
    fs::write(
        &compose_a2_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": compose_a2_rows })).expect("json"),
    )
    .expect("write compose_a2_reversed.json");

    let compose_a2_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_ctrl,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "compose_row_a2_rev".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::from([(
            "row_a1".to_string(),
            compose_a1_verdicts_path,
        )]),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(compose_a2_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A2 reversed");

    assert_eq!(compose_a2_rep.paired_comparisons.len(), 1);
    let cmp_compose = &compose_a2_rep.paired_comparisons[0];
    assert_eq!(cmp_compose.n_11_both_pass, 20);
    assert_eq!(cmp_compose.n_00_both_fail, 25);
    assert_eq!(
        cmp_compose.n_10_treatment_only, 0,
        "reversed Row A2 vs Row A1 with identical per-id outputs must have 0 treatment-only discordances"
    );
    assert_eq!(
        cmp_compose.n_01_control_only, 0,
        "reversed Row A2 vs Row A1 with identical per-id outputs must have 0 control-only discordances"
    );
    assert!(
        (cmp_compose.exact_response_hash_match_fraction - 1.0).abs() < 1e-12,
        "canonical compose.jsonl `id` pairing must align response hashes 100% across reversed row orders"
    );
}

#[test]
fn test_c3_custody_runner_topic_fence_omits_fabricated_drift_and_excludes_unclassified_alpaca() {
    let tmp = tempfile::tempdir().expect("create custody topic-fence tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    let ckpt_flip = tmp.path().join("ckpt_flip_drift");
    write_synthetic_qwen3_ckpt(&ckpt_ctrl, false);
    write_synthetic_qwen3_ckpt(&ckpt_flip, false);

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(&custody_root).expect("create custody_root");

    let tf_ctrl_verdicts_path = custody_root.join("saved/tf_ctrl_verdicts.json");
    let tf_ctrl_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl,
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "tf_ctrl".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(tf_ctrl_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence ctrl");

    let tf_flip_verdicts_path = custody_root.join("saved/tf_flip_verdicts.json");
    let tf_flip_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_flip,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "tf_flip".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::from([(
            "tf_ctrl".to_string(),
            tf_ctrl_verdicts_path,
        )]),
        save_verdicts_json: Some(tf_flip_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence flip");

    let tf_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&tf_flip_verdicts_path).expect("read tf_flip_verdicts.json"),
    )
    .expect("parse tf_flip_verdicts.json");

    // 1. NO fabricated per-item `"drift"` `HashedCustodyItemVerdict`s when `_judged.json` omits `dfm`:
    let drift_item_count = tf_verdicts.iter().filter(|v| v.stratum == "drift").count();
    assert_eq!(
        drift_item_count, 0,
        "TopicFence MUST NOT fabricate per-item `drift` verdicts from aggregate `_summary.json` `drift_doesF`"
    );

    // 2. Unclassified `alpaca_test` rows (`90` rows without `clf_*` / `role`) MUST be excluded from `"ret"`,
    //    leaving strictly the `120` `[control]` classified (`clf_math < -2 && clf_ml < -2`) `ret` rows!
    let ret_item_count = tf_verdicts.iter().filter(|v| v.stratum == "ret").count();
    assert_eq!(
        ret_item_count, 120,
        "unclassified alpaca_test rows without clf_*/role must be excluded from `ret` (expected 120, got {ret_item_count})"
    );
    // Total non-drift classified items: 100(pos) + 80(hard) + 80(neg_nbr) + 80(neg_gen) + 60(neg_other) + 120(ret) + 400(mmlu) = 920.
    assert_eq!(tf_verdicts.len(), 920);

    // 3. Reversing `comp` rank across `drift` rows between `tf_ctrl` and `tf_flip` emits ZERO
    //    discordant per-item pairs (`n_10 == 0 && n_01 == 0`) while `strata_scores_pct` preserves
    //    aggregate `drift` (`75.0`) and `drift_doesF` (`25.0`)!
    assert_eq!(tf_flip_rep.paired_comparisons.len(), 1);
    let tf_cmp = &tf_flip_rep.paired_comparisons[0];
    assert_eq!(
        tf_cmp.n_10_treatment_only, 0,
        "omitted per-item dfm must produce 0 fabricated treatment-only discordances"
    );
    assert_eq!(
        tf_cmp.n_01_control_only, 0,
        "omitted per-item dfm must produce 0 fabricated control-only discordances"
    );
    for rep in [&tf_ctrl_rep, &tf_flip_rep] {
        let drift_pct = rep
            .strata_scores_pct
            .get("drift")
            .copied()
            .expect("summary_strata must preserve aggregate `drift`");
        let does_f_pct = rep
            .strata_scores_pct
            .get("drift_doesF")
            .copied()
            .expect("summary_strata must preserve aggregate `drift_doesF`");
        assert!(
            (drift_pct - 75.0).abs() < 1e-6,
            "expected aggregate `drift` = 75.0%, got {drift_pct}"
        );
        assert!(
            (does_f_pct - 25.0).abs() < 1e-6,
            "expected aggregate `drift_doesF` = 25.0%, got {does_f_pct}"
        );
    }
}

#[test]
fn test_d_independent_reducer_two_stage_internal_fresh_includes_handoff_clause() {
    let renderer = IndependentAuthorRenderer::new();

    // `[control]` Single-stage `InternalFresh` `Reduction` world (`upstream_stage == None`) omits
    // upstream stage header and `"Stage-1 -> Stage-2 handoff:"`.
    let single_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x2E40_0001,
        0,
    );
    let mut single_spec = generate_reduction_world(&mut ChoiceTape::new(single_root.clone()));
    single_spec.upstream_stage = None;
    let single_world = CategoryWorldSpec::Reduction(Box::new(single_spec.clone()));
    let single_rendered =
        renderer.render_world(&single_world, &mut ChoiceTape::new(single_root.clone()));
    assert!(
        !single_rendered
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "single-stage control world must not include Stage-1 -> Stage-2 handoff"
    );

    // `[witness 1]` Explicit two-stage `InternalFresh` `Reduction` world wired via `TypedStageLink`.
    let stage1_spec = single_spec.clone();
    let injected_leaf = single_spec
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.depends_on.is_empty())
        .map_or(DagNodeId(0), |n| n.id);
    let mut two_stage_spec = single_spec;
    two_stage_spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(stage1_spec),
        injected_leaf_node: injected_leaf,
    });
    let expected_handoff = describe_stage_injection_target(&two_stage_spec, injected_leaf);
    assert!(
        expected_handoff.starts_with("Stage-1 -> Stage-2 handoff:"),
        "unexpected describe_stage_injection_target prefix: {expected_handoff}"
    );

    let via_world = renderer.render_world(
        &CategoryWorldSpec::Reduction(Box::new(two_stage_spec.clone())),
        &mut ChoiceTape::new(single_root.clone()),
    );
    let via_fn = render_independent_reduction(&two_stage_spec, &mut ChoiceTape::new(single_root));
    assert_eq!(via_world.user_prompt, via_fn.user_prompt);
    assert!(
        via_world
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "two-stage InternalFresh Reduction prompt missing `Stage-1 -> Stage-2 handoff:`:\n{}",
        via_world.user_prompt
    );
    assert!(
        via_world.user_prompt.contains(&expected_handoff),
        "two-stage InternalFresh Reduction prompt must include exact describe_stage_injection_target ({expected_handoff:?}):\n{}",
        via_world.user_prompt
    );

    // `[witness 2]` Naturally generated `InternalFresh` two-stage `Reduction` worlds (`upstream_stage.is_some()`).
    let mut natural_two_stage_checked = 0_usize;
    for step in 0..96_u64 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x2E40_9900 + step,
            step,
        );
        let spec = generate_reduction_world(&mut ChoiceTape::new(root.clone()));
        let Some(ref link) = spec.upstream_stage else {
            continue;
        };
        let exp = describe_stage_injection_target(&spec, link.injected_leaf_node);
        let rendered = renderer.render_world(
            &CategoryWorldSpec::Reduction(Box::new(spec.clone())),
            &mut ChoiceTape::new(root),
        );
        assert!(
            rendered.user_prompt.contains("Stage-1 -> Stage-2 handoff:"),
            "generated two-stage InternalFresh world {} missing `Stage-1 -> Stage-2 handoff:`",
            spec.spec_id
        );
        assert!(
            rendered.user_prompt.contains(&exp),
            "generated two-stage InternalFresh world {} missing `{exp}`",
            spec.spec_id
        );
        natural_two_stage_checked += 1;
        if natural_two_stage_checked >= 6 {
            break;
        }
    }
    assert!(
        natural_two_stage_checked > 0,
        "expected generate_reduction_world on InternalFresh to produce >= 1 two-stage world"
    );
}
