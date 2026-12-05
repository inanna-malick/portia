//! Synthetic pure-Rust Qwen3.5 `.safetensors` checkpoint writer and exact normalized-prefix
//! dumb-tensor Python stdio worker fixture for procedural `oracle_capture` tests (`<= 350` LOC).

use portia_sql_types::EpistemicRuleTag;
use half::bf16;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    replay_reference_capture_prefixes,
    ScenarioBranchNode, ScenarioBranchTree, StepHarvestRole,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;

// These six free rows keep the procedural-only checkpoint small. Installed checkpoints supply their own IDs.
const SYNTHETIC_MODE_IDS: [usize; 6] = [300, 301, 302, 303, 304, 305];

pub(crate) fn write_synthetic_oracle_checkpoint_dir(dir: &Path) {
    write_oracle_checkpoint(dir, 38_000, SYNTHETIC_MODE_IDS);
}

pub(crate) fn write_oracle_checkpoint(dir: &Path, vocab: usize, mode_ids: [usize; 6]) {
    let (d, m) = (80usize, 32usize);
    std::fs::create_dir_all(dir).expect("create synth checkpoint dir");
    let cfg = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": d, "intermediate_size": m, "num_hidden_layers": 24,
            "vocab_size": vocab, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "tie_word_embeddings": false, "layer_types": vec!["full_attention"; 24],
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut emb = vec![0.0_f64; vocab * d];
    for r in 0..vocab {
        emb[r * d + 79] = 1.0;
    }
    let mut lm_head = vec![0.0_f64; vocab * d];
    for (dim, tid) in mode_ids.into_iter().enumerate() {
        lm_head[tid * d + 18 + dim] = 4.0;
    }
    for (tid, dim_i) in [
        (210, 50),
        (211, 51),
        (212, 52),
        (213, 53),
        (214, 54),
        (215, 55),
        (216, 56),
        (200, 57),
        (198, 58),
        (201, 59),
        (218, 47),
        (219, 48),
        (220, 71),
        (221, 72),
        (222, 73), // DML verb starters: UPDATE, INSERT, DELETE
    ] {
        lm_head[tid * d + dim_i] = 4.0;
    }

    let (mut w_gate, mut w_up, mut w_down) = (vec![0.0; m * d], vec![0.0; m * d], vec![0.0; d * m]);
    w_gate[70] = 1.0;
    w_gate[d + 70] = 0.5;
    w_up[70] = 1.0;
    w_up[d + 70] = 0.5;
    w_down[70 * m] = 0.25;
    w_down[70 * m + 1] = -0.25;

    let tensors: [(&str, Vec<usize>, Vec<f64>); 8] = [
        ("model.language_model.norm.weight", vec![d], vec![0.0; d]),
        ("model.language_model.embed_tokens.weight", vec![vocab, d], emb),
        ("lm_head.weight", vec![vocab, d], lm_head),
        (
            "model.language_model.layers.22.post_attention_layernorm.weight",
            vec![d],
            vec![0.125; d],
        ),
        (
            "model.language_model.layers.23.post_attention_layernorm.weight",
            vec![d],
            vec![0.0; d],
        ),
        (
            "model.language_model.layers.23.mlp.gate_proj.weight",
            vec![m, d],
            w_gate,
        ),
        (
            "model.language_model.layers.23.mlp.up_proj.weight",
            vec![m, d],
            w_up,
        ),
        (
            "model.language_model.layers.23.mlp.down_proj.weight",
            vec![d, m],
            w_down,
        ),
    ];

    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::with_capacity(vocab * d * 4 + 16_384);
    for (name, shape, values) in &tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&bf16::from_f64(v).to_bits().to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&header).expect("safetensors header");
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file_bytes).expect("write model.safetensors");
}

fn normalize_plan_lines_in_wire(wire: &str) -> String {
    let mut out = String::with_capacity(wire.len());
    let mut rest = wire;
    while let Some(pos) = rest.find("]\nPlan:") {
        out.push_str(&rest[..pos + "]\nPlan:".len()]);
        let after = &rest[pos + "]\nPlan:".len()..];
        if let Some(end_think) = after.find('\n') {
            out.push('\n');
            rest = &after[end_think + 1..];
        } else {
            out.push_str(after);
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn classify_dml_verb_dim(payload: &str) -> usize {
    let up = payload.trim_start().to_ascii_uppercase();
    if up.starts_with("INSERT") {
        77
    } else if up.starts_with("DELETE") {
        78
    } else {
        76
    }
}

/// Build a mock stdio worker command backed by an exact `(normalized_prefix_wire -> (rule_idx, write_verb_dim))`
/// table derived directly from `portia_nursery::procedural_sql::replay_reference_capture_prefixes`.
pub(crate) fn write_procedural_oracle_worker_for_trees(
    dir: &Path,
    checkpoint: &Path,
    trees: &[ScenarioBranchTree],
) -> String {
    let rooms = trees.iter().flat_map(|tree| tree.nodes.iter().map(move |node| (tree, node)));
    write_procedural_oracle_worker_for_rooms(dir, checkpoint, rooms)
}

pub(crate) fn write_procedural_oracle_worker_for_rooms<'a>(
    dir: &Path,
    checkpoint: &Path,
    rooms: impl IntoIterator<Item = (&'a ScenarioBranchTree, &'a ScenarioBranchNode)>,
) -> String {
    std::fs::create_dir_all(dir).expect("create mock worker dir");
    let mut route_map: BTreeMap<String, (std::collections::BTreeSet<usize>, usize)> = BTreeMap::new();
    let mut payloads = std::collections::BTreeSet::new();

    for (tree, node) in rooms {
        let prefixes = replay_reference_capture_prefixes(tree, node.node_id())
            .expect("procedural calibration lineage must replay");
        let harvested_payloads: Vec<(EpistemicRuleTag, &str)> = node
            .reference_steps
            .iter()
            .filter_map(|s| match s.harvest_role {
                StepHarvestRole::Harvest(rule) => Some((rule, s.payload.as_str())),
                _ => None,
            })
            .collect();
        let tail_start = prefixes.len() - harvested_payloads.len();
        for ((rule_a, prefix_wire, _), (rule_b, payload)) in prefixes[tail_start..]
            .iter()
            .zip(harvested_payloads)
        {
            assert_eq!(rule_a, &rule_b);
            payloads.insert((rule_b.expected_mode::<Mode>().as_str(), payload.trim_end_matches('\n').to_owned()));
            let rule_idx = EpistemicRuleTag::ALL
                .iter()
                .position(|r| r == rule_a)
                .expect("known rule");
            let verb_dim = if rule_a.expected_mode::<Mode>() == Mode::Write {
                classify_dml_verb_dim(payload)
            } else {
                76
            };
            let key = normalize_plan_lines_in_wire(prefix_wire);
            // Identical prefixes yield identical model activations, even when
            // the oracle takes different admissible actions on each replay.
            let (rules, write_dim) = route_map.entry(key).or_insert_with(|| (Default::default(), verb_dim));
            rules.insert(rule_idx);
            if rule_a.expected_mode::<Mode>() == Mode::Write {
                *write_dim = verb_dim;
            }
        }
    }

    let cmd = write_worker_command(dir, route_map, payloads, SYNTHETIC_MODE_IDS, None, &checkpoint.join("tokenizer.json"));
    let status = std::process::Command::new("python3")
        .arg(dir.join("procedural_oracle_mock_worker.py")).arg(dir.join("procedural_route_map.json"))
        .arg(checkpoint.join("tokenizer.json")).status().unwrap();
    assert!(status.success());
    cmd
}

pub(crate) fn write_worker_command(
    dir: &Path,
    route_map: BTreeMap<String, (std::collections::BTreeSet<usize>, usize)>,
    payloads: std::collections::BTreeSet<(&str, String)>,
    mode_ids: [usize; 6],
    tokenizer: Option<&Path>,
    artifact: &Path,
) -> String {
    let map_path = dir.join("procedural_route_map.json");
    let py_path = dir.join("procedural_oracle_mock_worker.py");
    let modes = Mode::ALL.into_iter().zip(mode_ids).map(|(mode, id)| (mode, mode.as_str(), id)).collect::<Vec<_>>();
    std::fs::write(&map_path, serde_json::to_vec(&(route_map, payloads, modes, tokenizer, artifact)).unwrap()).unwrap();
    std::fs::write(&py_path, PROCEDURAL_MOCK_WORKER_PY).unwrap();
    format!("PYTHONPATH={dir:?} PORTIA_SCRIPTS_DIR={dir:?} python3 {py_path:?} {map_path:?}")
}

const PROCEDURAL_MOCK_WORKER_PY: &str = r####"import codecs, hashlib, json, sys
from pathlib import Path
import re

ROUTE_MAP, payloads, modes, tokenizer_path, artifact = json.load(open(sys.argv[1], "r", encoding="utf-8"))
MODE_IDS = {label: tid for typed, label, tid in modes}
MODES = list(MODE_IDS)
pieces = {tid: (" " + label).encode() for label, tid in MODE_IDS.items()}
pieces.update({60: b"]", 198: b"\n", 201: b" Extra sentence.", 220: b"UPDATE", 221: b"INSERT", 222: b"DELETE"})
byte_base = 37000
pieces.update({byte_base + byte: bytes([byte]) for byte in range(256) if bytes([byte]) not in pieces.values()})
tokenizer = None
if tokenizer_path:
    from llguidance import LLTokenizer
    with open(tokenizer_path, encoding="utf-8") as f:
        tokenizer = LLTokenizer(f.read())
def token_bytes(tid):
    return tokenizer.decode_bytes([tid]) if tokenizer else pieces[tid]

D = 80
RULE_DIMS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 26, 27, 29]
THINK_OPEN = "<|im_start|>assistant\n<think>\n"
OPEN_CURSOR = "</think>\n\n[MODE:"

# Each synthetic piece has one stable byte meaning in both the worker and the checkpoint.
# The test uses alternate BPE partitions for exact payloads and bytewise user prefills.
for i, mode in enumerate(MODES):
    pieces[310 + i] = f" Execute on-policy {mode} step.".encode()
for i, piece in enumerate((" Ins", " Check", " I"), 1):
    pieces[i] = piece.encode()
by_bytes = {piece: tid for tid, piece in pieces.items()}
available = (i for i in range(1000, byte_base) if i not in pieces)

def fixture_payload(mode, target):
    dim = 28 + MODES.index(mode)
    if target.startswith("\n</"):
        parts = [(target[:1], 41 + MODES.index(mode), [200]), (target[1:], 60, [200])]
    elif mode == "Write" and len(target) > 7:
        parts = [(target[:6], 69, [200]), (target[6:], dim, [200])]
    elif mode == "Read" and target.startswith("SELECT ") and len(target) > 8:
        head, sep, tail = target[7:].partition(" ")
        parts = [(target[:6], 68, [219, 218]), (" " + head, 69, [200]), (sep + tail, dim, [200])]
    elif mode == "Result" and target.startswith(("RETURN rows\n", "RETURN empty\n")):
        head, tail = target.split("\n", 1)
        parts = [("RETURN", dim, [200]), (head[6:], dim, [200]), ("\n" + tail, dim, [200])]
    else:
        parts = [(target, dim, [200])]
    result = []
    for text, state, top in parts:
        # Bound the native trie's token depth even for multi-kilobyte result bodies.
        for start in range(0, len(text), 48):
            chunk = text[start:start + 48]
            raw = chunk.encode()
            if raw not in by_bytes:
                tid = next(available)
                by_bytes[raw] = tid
                pieces[tid] = raw
            result.append((by_bytes[raw], chunk, state, top))
    return result

for word in (" I", " The", " Proceed", " Set", " Update", " Confirm", "The", "SELECT",
             " Return", " Verify", " Ins", " Check", "\n\n", " \n", "RETURN", " rows", " empty", "</think>"):
    raw = word.encode()
    if raw not in by_bytes:
        tid = next(available)
        pieces[tid] = raw
        by_bytes[raw] = tid
for mode, payload in payloads:
    fixture_payload(mode, payload)
for mode, close in zip(MODES, ("sql", "sql", "to_user", "sql", "result", "to_user")):
    fixture_payload(mode, "\n</" + close + ">")

if len(sys.argv) == 3:
    from llguidance import LLTokenizer
    # Literal UTF-8 chunks and arbitrary singleton bytes share the worker's physical IDs.
    vocab = {(raw.decode() if len(raw) > 1 else f"<0x{raw[0]:02X}>"): tid for tid, raw in pieces.items()}
    vocab.update({f"fixture-unused-{i}": i for i in range(38000) if i not in pieces and i != 4})
    vocab["<eos>"] = 4
    added = [dict(id=tid, content=raw.decode(), single_word=False, lstrip=False, rstrip=False,
                  normalized=False, special=False) for tid, raw in pieces.items() if len(raw) > 1]
    added.append(dict(id=4, content="<eos>", single_word=False, lstrip=False, rstrip=False,
                      normalized=False, special=True))
    backend = json.dumps(dict(version="1.0", decoder=dict(type="ByteFallback"), added_tokens=added,
                              model=dict(type="BPE", byte_fallback=True, vocab=vocab, merges=[])))
    native = LLTokenizer(backend)
    for tid, raw in pieces.items():
        if raw == b"\xff":  # llguidance reserves this non-UTF-8 byte for special tokens.
            assert native.is_special_token(tid)
        else:
            assert native.decode_bytes([tid]) == raw, (tid, raw)
    for _, payload in payloads:
        assert native.decode_bytes(native.tokenize_str(payload, parse_special=True)) == payload.encode(), payload
    Path(sys.argv[2]).write_text(backend, encoding="utf-8")
    sys.exit(0)

def normalize_plan_lines(wire):
    out, rest = [], wire
    while True:
        pos = rest.find("]\nPlan:")
        if pos < 0:
            out.append(rest)
            break
        out.append(rest[:pos + 7])
        after = rest[pos + 7:]
        end_t = after.find("\n")
        if end_t < 0:
            out.append(after)
            break
        out.append("\n")
        rest = after[end_t + 1:]
    return "".join(out)

def unit_vec(idx, scale=1.0):
    v = [0.0] * D
    v[idx] = float(scale)
    return v

def payload_layer_state(idx):
    pre, res = unit_vec(idx, 6.0), unit_vec(idx, 6.0)
    pre[74], res[75] = 2.0, 8.0
    return {"pre_mlp": pre, "residual": res}

fixture_dir = Path(sys.argv[1]).parent
small_catalog_ask = (fixture_dir / "small-catalog-ask").is_file()
router_log = fixture_dir / "router-prefixes.log"
record_routers = router_log.is_file()
stance_marker_path = fixture_dir / "stance-test-marker"
stance_marker = stance_marker_path.read_text() if stance_marker_path.exists() else None
stop_file = fixture_dir / "stop-after-tree"
stop_parts = Path(stop_file.read_text()) if stop_file.is_file() else None

kv_slots = {"default": b""}
active_slot = "default"
cur_mode, cur_write_dim, router_bg_step, plan_step = "Read", 76, 0, 0
lit_queue, cur_next_idx, cur_next_top = [], 60, [200]
forced_body = None

def norm_slot(raw):
    s = "" if raw is None else str(raw).strip()
    return s if s else "default"

exported = Path(artifact).read_bytes()
exported_sha = hashlib.sha256(exported).hexdigest()
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        banks = ["OrientTrunk", "Prefill:User", "Prefill:ToolObs", "Prefill:Schema"] + [
            f"{bank}:{typed}" for bank in ("ModePlan", "ModePayload") for typed, _, _ in modes]
        # The stance trial uses this fixture with stock weights in both arms.
        # Other procedural callers still exercise measured non-Base banks.
        if stance_marker is not None:
            banks = []
        resp = {"status": "runtime_metadata", "executable_ready": True, "available_banks": banks,
                "provenance": {"effective_tokenizer_sha256": exported_sha, "checkpoint_revision": exported_sha, "dtype": "float32",
                               "numerical_backend_sha256": hashlib.sha256(b"portia.test.procedural-oracle.v1").hexdigest()}}
        print(json.dumps(resp), flush=True)
        continue
    if op == "effective_tokenizer_chunk":
        offset = req["offset"]
        print(json.dumps({"status": "effective_tokenizer_chunk", "total_bytes": len(exported),
                          "hex": exported[offset:offset + 512 * 1024].hex()}), flush=True)
        continue
    if op == "clone_kv_slot":
        src_id = norm_slot(req.get("src_kv_slot"))
        dst_id = norm_slot(req.get("dst_kv_slot"))
        existed = src_id in kv_slots
        if existed:
            kv_slots[dst_id] = kv_slots[src_id]
        else:
            kv_slots[dst_id] = b""
        resp = {"status": "kv_slot_cloned", "src_kv_slot": src_id, "dst_kv_slot": dst_id, "existed": existed}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
        continue
    if op == "drop_kv_slot":
        drop_id = norm_slot(req.get("kv_slot"))
        existed = kv_slots.pop(drop_id, None) is not None
        resp = {"status": "kv_slot_dropped", "kv_slot": drop_id, "existed": existed}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
        continue
    active_slot = norm_slot(req.get("kv_slot"))
    if active_slot not in kv_slots:
        kv_slots[active_slot] = b""
    if op == "reset_session":
        kv_slots[active_slot] = b""
        router_bg_step, plan_step, lit_queue = 0, 0, []
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "generate_raw_tokens" and (fixture_dir / "reject-thinking").is_file():
        if (fixture_dir / "modify-worker-after-launch").exists():
            with open(__file__, "a") as source:
                source.write("# changed on disk after worker was measured\n")
        piece = (fixture_dir / "reject-thinking").read_bytes()
        tokens = [by_bytes[piece]] * (req["max_new_tokens"] + 1)
        kv_slots[active_slot] += piece * len(tokens)
        resp = {"status": "generated_raw_tokens", "text": (piece * len(tokens)).decode(),
                "emitted_token_ids": tokens, "stop_reason": {"kind": "length_cap_censored"}}
    elif op == "generate_raw_tokens":
        # Split the lexical close so this fixture also exercises ordinary BPE delimiters.
        body = " I</think>"
        ids = ([tid for ch in body for tid in tokenizer.tokenize_str(ch, parse_special=True)]
               if tokenizer else [by_bytes[bytes([b])] for b in body.encode()])
        ids = ids[:req["max_new_tokens"]]
        raw = b"".join(token_bytes(tid) for tid in ids)
        kv_slots[active_slot] += raw
        reason = "stop_delimiter" if raw.endswith(b"</think>") else "length_cap_censored"
        resp = {"status":"generated_raw_tokens","emitted_token_ids":ids,"text":raw.decode(),
                "stop_reason":{"kind":reason}}
    elif op == "prefill":
        if req.get("reset_kv"):
            kv_slots[active_slot] = b""
        txt = req.get("text", "")
        if req.get("token_batches"):
            tids = [tid for batch in req["token_batches"] for tid in batch]
            raw = b"".join(token_bytes(tid) for tid in tids)
            txt = raw.decode(errors="surrogateescape")
        else:
            raw = txt.encode()
            tids = tokenizer.tokenize_str(txt, parse_special=True) if tokenizer else [by_bytes[bytes([byte])] for byte in raw]
        kv_slots[active_slot] += raw
        session_text = kv_slots[active_slot].decode(errors="surrogateescape")
        cap_layers = req.get("capture_layers") or []
        captured, top_ids = {}, []
        if cap_layers:
            lk = str(cap_layers[0])
            if session_text.endswith(THINK_OPEN):
                state = payload_layer_state(60)
                state["residual"][79] = 4.0 if stance_marker and stance_marker in session_text else 0.0
                captured[lk] = state
            elif session_text.endswith(OPEN_CURSOR):
                digest = hashlib.sha256(kv_slots[active_slot]).digest()
                if record_routers:
                    if stop_parts and any(stop_parts.glob("run_*/tree_0000")):
                        (fixture_dir / "interrupted-wire").write_bytes(kv_slots[active_slot])
                        sys.exit("fixture interrupted after first committed tree")
                    with router_log.open("a", encoding="ascii") as log:
                        print(digest.hex(), file=log)
                norm_key = normalize_plan_lines(session_text.rsplit(THINK_OPEN, 1)[0])
                assisted = stance_marker and stance_marker in norm_key
                if assisted:
                    norm_key = norm_key.replace("\n" + stance_marker, "")
                rule_indices, cur_write_dim = ([], 76) if tokenizer else ROUTE_MAP[norm_key]
                if tokenizer:
                    top_ids = [MODE_IDS["Read"]]
                    if small_catalog_ask:
                        counts = [int(n) for n in re.findall(r"^-- [^\n]*?\((\d+) rows\b", session_text, re.MULTILINE)]
                        if counts and max(counts) <= 8:
                            top_ids = [MODE_IDS["Ask"]]
                if stance_marker:
                    # A stock miss must be a legal sampled decision, not an
                    # unrelated top-logit ID that falls back to the first mode.
                    top_ids = [MODE_IDS["Probe" if assisted else "Ask"]]
                preferred_mode = next((label for label, tid in MODE_IDS.items() if tid in top_ids), "Hold")
                pre, res = [0.0] * D, [0.0] * D
                if assisted:
                    res[79] = 4.0
                for idx in rule_indices:
                    pre[RULE_DIMS[idx]] = res[RULE_DIMS[idx]] = 6.0
                pre[25], pre[28], res[24] = 2.0, digest[0] / 2048.0, 8.0
                if tokenizer and small_catalog_ask:
                    pre[29] = res[29] = float(top_ids == [MODE_IDS["Ask"]])
                captured[lk] = {"pre_mlp": pre, "residual": res}
                router_bg_step = 0
            elif txt == "\nPlan:":
                plan_step = 0
                captured[lk], top_ids = payload_layer_state(65), [200]
            elif txt in ("<sql>\n", "<to_user>\n", "<result>\n"):
                forced_body = b""
                mode_idx = MODES.index(cur_mode)
                if cur_mode == "Write":
                    captured[lk] = payload_layer_state(cur_write_dim)
                    top_ids = [200, 220, 221, 222]
                else:
                    captured[lk], top_ids = payload_layer_state(35 + mode_idx), [200]
        if req.get("pen") == "PayloadPen" and req.get("token_batches") and forced_body is not None:
            # Batched forced payload replay: walk every replayed token, exactly as consume_token does.
            for tid in tids:
                forced_body += token_bytes(tid)
                cur_next_idx, cur_next_top = 28 + MODES.index(cur_mode), [200]
                if cur_mode == "Read" and forced_body == b"SELECT":
                    cur_next_idx, cur_next_top = 68, [219, 218]
                elif cur_mode == "Write" and len(forced_body) == 6:
                    cur_next_idx = 69
                if forced_body.endswith((b"</sql>", b"</to_user>", b"</result>")):
                    forced_body = None
            if cap_layers:
                captured[lk], top_ids = payload_layer_state(cur_next_idx), list(cur_next_top)
        resp = {"status": "prefilled", "token_ids": tids, "captured_layers": captured, "top_token_ids": top_ids}
    elif op == "sample_token":
        phase = req.get("phase")
        if phase == "ModeLabel":
            grammar = req.get("grammar_spec")
            if grammar:
                labels = grammar["spec"]
                preferred = f" {preferred_mode}]"
                label = preferred if preferred in labels else labels[0].rstrip("\n")
                mode_queue = (list(tokenizer.tokenize_str(label, parse_special=True)) if tokenizer
                              else [MODE_IDS[label[1:-1]], by_bytes[b"]"]])
            tid = mode_queue.pop(0)
            piece = token_bytes(tid).decode()
            resp = {"status":"sampled_token", "token_id":tid, "token_piece":piece, "token_ids":[tid], "top_token_ids":[tid]}
        elif phase == "PlanBody":
            if tokenizer:
                text = [" Check", ".", "\n"][min(plan_step, 2)]
                tid, = tokenizer.tokenize_str(text, parse_special=True)
                plan_step += 1
                cur_next_idx, cur_next_top = 66, [tid]
                resp = {"status": "sampled_token", "token_id": tid, "token_piece": text, "token_ids": [tid], "top_token_ids": [tid]}
            elif plan_step == 0:
                plan_step, cur_next_idx, cur_next_top = 1, 66, [201]
                tid, piece = 310 + MODES.index(cur_mode), f" Execute on-policy {cur_mode} step."
                pieces[tid] = piece.encode()
                resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid], "top_token_ids": [tid, 200]}
            else:
                cur_next_idx, cur_next_top = 67, [200]
                resp = {"status": "sampled_token", "token_id": 201, "token_piece": " Extra sentence.", "token_ids": [201], "top_token_ids": [201, 198]}
        elif phase == "PayloadBody":
            gspec = req.get("grammar_spec")
            if gspec and gspec.get("kind") == "literal_set":
                target = gspec["spec"][0]
                mode_idx = MODES.index(cur_mode)
                if tokenizer:
                    decoder = codecs.getincrementaldecoder("utf-8")()
                    lit_queue = [(tid, decoder.decode(token_bytes(tid)), 28 + mode_idx, [200])
                                 for tid in tokenizer.tokenize_str(target, parse_special=True)]
                    assert not decoder.decode(b"", final=True)
                else:
                    lit_queue = fixture_payload(cur_mode, target)
            tid, piece, cur_next_idx, cur_next_top = lit_queue.pop(0)
            if not tokenizer:
                assert pieces.setdefault(tid, piece.encode()) == piece.encode()
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid], "top_token_ids": [200]}
        else:
            resp = {"status": "error", "message": f"unexpected phase {phase!r}"}
    elif op == "consume_token":
        tid, pen, cap_layers = int(req["token_id"]), req.get("pen"), req.get("capture_layers") or []
        kv_slots[active_slot] += token_bytes(tid)
        captured, top_ids = {}, []
        if pen == "RouterPen":
            if kv_slots[active_slot].endswith(b"]"):
                cur_mode = kv_slots[active_slot].rsplit(b"[MODE:", 1)[1][:-1].strip().decode()
                assert cur_mode in MODES
            if cap_layers:
                bg_dim = min(61 + router_bg_step, 64)
                router_bg_step += 1
                captured[str(cap_layers[0])] = {"pre_mlp": unit_vec(bg_dim, 6.0), "residual": unit_vec(bg_dim, 6.0)}
        elif pen == "PayloadPen":
            if forced_body is not None:
                piece = token_bytes(tid)
                forced_body += piece
                cur_next_idx, cur_next_top = 28 + MODES.index(cur_mode), [200]
                if cur_mode == "Read" and forced_body == b"SELECT":
                    cur_next_idx, cur_next_top = 68, [219, 218]
                elif cur_mode == "Write" and len(forced_body) == 6:
                    cur_next_idx = 69
                if forced_body.endswith((b"</sql>", b"</to_user>", b"</result>")):
                    forced_body = None
            if cap_layers:
                captured[str(cap_layers[0])], top_ids = payload_layer_state(cur_next_idx), list(cur_next_top)
        resp = {"status": "consumed_token", "token_ids": [tid], "captured_layers": captured, "top_token_ids": top_ids}
    else:
        resp = {"status": "unknown_op", "op": "" if op is None else str(op)}
    if resp.get("captured_layers"):
        primary_layer, *others = req["capture_layers"]
        primary = resp["captured_layers"][str(primary_layer)]
        for layer in others:
            resp["captured_layers"][str(layer)] = {
                "pre_mlp": [value + 0.01 for value in primary["pre_mlp"]],
                "residual": [value + 0.02 for value in primary["residual"]],
            } if tokenizer and small_catalog_ask else primary
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"####;
