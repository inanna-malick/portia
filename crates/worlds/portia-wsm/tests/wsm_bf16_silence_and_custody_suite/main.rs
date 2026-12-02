//! Adversarial `[control]` vs `[witness]` integration suite for Wave `2E` (`Brick 2E4`):
//! - **(a) Hub-ID `wsm harvest`, cross-subdir sidecar binding, & pre-decision activation purity:**
//!   `model = "Qwen/Qwen3-0.6B-Base"` resolved through worker handshake `resolved_model_path`
//!   pointing to a local temp checkpoint with non-unit `model.norm.weight != 1.0`, CWD-relative
//!   outputs across distinct subdirectories (`sub_a/spec.json` vs `sub_b/sc.safetensors`),
//!   native installed-category cross-subdir resolution, and strict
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

#[path = "../fixtures/harvest.rs"]
mod harvest_fixture;
use harvest_fixture::{HARVEST_D, HARVEST_M, NON_UNIT_NORM_WEIGHTS};

use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::{category_v2::realize_native_category, TargetReadoutPolicy};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::read_activation_sidecar;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{ComputeDtype, LayerIndex};
use portia_wsm::category::reduction_frames::render_independent_reduction;
use portia_wsm::category::IndependentAuthorRenderer;
use portia_wsm::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate,
    Bf16BackgroundPrefixes, Bf16GateOptions,
    Bf16SilenceGateThresholds,
};
use portia_wsm::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use portia_worlds_extra::category::reduction::describe_stage_injection_target;
use portia_worlds_extra::category::{
    generate_reduction_world,
    CategoryDomainKind, CategoryPartition, CategoryWorldSpec, ChoiceTape, DagNodeId,
    LatentRootId, TypedStageLink, WorldRenderer,
};
use portia_runtime::StdioQwenWorkerClient;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const CHECKPOINT: harvest_fixture::Checkpoint = harvest_fixture::Checkpoint {
    model: "Qwen/Qwen3-0.6B-Base",
    tokenizer_config: r#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
};

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-wsm")
}

fn sha256_hex_str(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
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
        }
    elif op == "inspect_bf16_forward":
        tids = req.get("token_ids", [1, 2])
        side = classify_tokens(tids)
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE
        layers_out = {}
        bf16_sc = {"logits": [[0.25] * 256 for _ in range(max(1, len(tids)))]}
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
            bf16_sc[f"residual.{lid}"] = [[2 * v for v in pe] for _ in range(max(1, len(tids)))]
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
        assert qt["stop_token_ids"] == [2], qt["stop_token_ids"]
        k = int(req["k_siblings"])
        lid = int(req["intervention_site"]["layer"])
        ptoks = qt.get("prompt_token_ids", [])
        side = classify_tokens(ptoks, qt.get("kv_slot"))
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE

        # Root 0 -> call 1 (`k_div = 1` in mixed mode, `k_div = 0` in all_kdiv0 mode);
        # Root 2 -> call 3 (`k_div = 0` in both modes, testing `!pre_distinct && post_distinct`).
        use_kdiv1 = (MODE == "mixed_kdiv1_and_kdiv0" and gen_call_idx in (1, 5))
        sentinel_mag = 42.5 if gen_call_idx in (1, 5) else (88.5 if MODE == "mixed_kdiv1_and_kdiv0" else 99.5)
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
                "stop_reason": {"kind": "stop_token", "token_id": 2},
                "stem_token_count": len(emitted),
            })

        pairwise = []
        pre_rows = []
        post_rows = []
        if k >= 2:
            from itertools import combinations
            for a_i, b_i in combinations(range(k), 2):
                if use_kdiv1:
                    pa = list(PRE_POS_DISTINCT if a_i == 0 else PRE_NEG_DISTINCT)
                    pb = list(PRE_NEG_DISTINCT)
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    tok_a = siblings[a_i]["emitted_token_ids"][k_div:]
                    tok_b = [300 + b_i]
                else:
                    pa = list(pe)
                    pb = list(pe)
                    k_div = 0
                    csource = {"source": "prompt_end_at_zero"}
                    shared_pfx = []
                    tok_a = siblings[a_i]["emitted_token_ids"][k_div:]
                    tok_b = [300 + b_i]

                row_a_post_idx = len(post_rows)
                side_a_post = post_pos_sentinel if a_i == 0 else post_neg_sentinel
                post_rows.append(side_a_post)
                row_b_post_idx = len(post_rows)
                post_rows.append(post_neg_sentinel)
                pre_rows.append(pa)
                pre_rows.append(pb)

                pairwise.append({
                    "lane_a": a_i,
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
                        "lane_index": a_i,
                        "start_emitted_offset": k_div,
                        "token_ids": tok_a,
                        "stop_reason": {"kind": "stop_token", "token_id": 2},
                        "mean_feature_by_layer": {str(lid): side_a_post},
                        "sidecar_row_range": [row_a_post_idx, row_a_post_idx + 1],
                    },
                    "post_divergence_span_b": {
                        "lane_index": b_i,
                        "start_emitted_offset": k_div,
                        "token_ids": tok_b,
                        "stop_reason": {"kind": "stop_token", "token_id": 2},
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
                f64_mats[f"prompt_end_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"prompt_end.{lid}"]]
                f64_mats[f"prompt_end_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"prompt_end.{lid}"]]
                if pre_rows:
                    f64_mats[f"pre_divergence.{lid}"] = pre_rows
                    f64_mats[f"pre_divergence_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"pre_divergence.{lid}"]]
                    f64_mats[f"pre_divergence_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"pre_divergence.{lid}"]]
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

mod bf16_gate;
mod custody;
mod harvest;
