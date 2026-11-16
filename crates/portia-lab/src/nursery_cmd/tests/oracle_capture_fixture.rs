//! Synthetic pure-Rust Qwen3.5 `.safetensors` checkpoint writer and dumb-tensor Python stdio
//! worker fixture for [`super::oracle_capture_e2e`] (`<= 350` LOC).

use half::bf16;
use serde_json::json;
use std::path::Path;

pub(super) fn write_synthetic_oracle_checkpoint_dir(dir: &Path) {
    let (d, m, vocab) = (80usize, 32usize, 38_000usize);
    std::fs::create_dir_all(dir).expect("create synth checkpoint dir");
    let cfg = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": d, "intermediate_size": m, "num_hidden_layers": 24,
            "vocab_size": vocab, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "tie_word_embeddings": false, "layer_types": vec!["mlp_only"; 24],
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut emb = vec![0.0_f64; vocab * d];
    for r in 0..vocab {
        emb[r * d + 79] = 1.0;
    }
    let mut lm_head = vec![0.0_f64; vocab * d];
    for (tid, dim_i) in [
        (5140usize, 18usize), (18104, 19), (5574, 20), (37272, 21), (27604, 22), (13732, 23),
        (210, 50), (211, 51), (212, 52), (213, 53), (214, 54), (215, 55), (216, 56),
        (200, 57), (198, 58), (201, 59), (218, 47), (219, 48),
        (220, 71), (221, 72), (222, 73), // DML verb starters: UPDATE, INSERT, DELETE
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

    let tensors: [(&str, Vec<usize>, Vec<f64>); 7] = [
        ("model.language_model.norm.weight", vec![d], vec![0.0; d]),
        ("model.language_model.embed_tokens.weight", vec![vocab, d], emb),
        ("lm_head.weight", vec![vocab, d], lm_head),
        ("model.language_model.layers.23.post_attention_layernorm.weight", vec![d], vec![0.0; d]),
        ("model.language_model.layers.23.mlp.gate_proj.weight", vec![m, d], w_gate),
        ("model.language_model.layers.23.mlp.up_proj.weight", vec![m, d], w_up),
        ("model.language_model.layers.23.mlp.down_proj.weight", vec![d, m], w_down),
    ];

    let mut header = serde_json::Map::new();
    let mut payload = Vec::<u8>::with_capacity(vocab * d * 4 + 16_384);
    for (name, shape, values) in &tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&bf16::from_f64(v).to_bits().to_le_bytes());
        }
        let end = payload.len();
        header.insert((*name).to_string(), json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}));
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

pub(super) const DUMB_TENSOR_ORACLE_CAPTURE_MOCK_PY: &str = r####"import json, sys

D = 80
RULE_DIMS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 26, 27]
OPEN_CURSOR = "<|im_start|>assistant\n<think>\n[MODE:"
MODES = ["PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN"]
FIRST_TIDS = {5140: "PROBE", 18104: "READ", 5574: "ASK", 37272: "WRITE", 27604: "RESULT", 13732: "ABSTAIN"}
CHITCHAT_SET = ("hi", "hello!", "hey", "good morning", "hello", "hi there", "thanks, quick status check?")
RO_PREFIXES = (
    "show me", "inspect ", "请查询", "inspecciona ", "join ", "关联", "请关联", "une ", "cruza ",
    "report all rows", "report the current ", "сообщите все строки", "berichten sie alle zeilen",
    "indiquez toutes les lignes", "laporkan semua baris", "count records",
    "compute total", "list the top", "list distinct", "list all rows ", "two-step lookup:",
    "check `", "確認し", "проверьте ", "consulta `", "prüfe `", "periksa `",
)

def extract_task_question(body):
    user_chunks = body.split("<|im_start|>user\n")[1:]
    task_start = max(i for i, chunk in enumerate(user_chunks) if not chunk.startswith("<tool_response>\n"))
    return user_chunks, task_start, user_chunks[task_start].split("<|im_end|>", 1)[0].strip().lower()

def is_readonly_question(q):
    return q.startswith(RO_PREFIXES) or "すべての行を報告" in q or "確認し" in q

def classify_write_verb_dim(body):
    _, _, q = extract_task_question(body)
    if q.startswith(("insert ", "add a new row ")) or ", then insert " in q:
        return 77
    if q.startswith(("delete ", "proceed with deleting ")):
        return 78
    return 76

def classify_wire_prefix(wire_prefix):
    assert wire_prefix.endswith(OPEN_CURSOR), f"missing OPEN_CURSOR: {wire_prefix[-60:]!r}"
    body = wire_prefix[:-len(OPEN_CURSOR)]
    blocks = body.split("<|im_start|>")[1:]
    roles = [blk.split("\n", 1)[0] for blk in blocks]
    assert roles and roles[0] == "user" and roles[-1] == "user", f"unexpected outer roles: {roles}"
    for prev_r, next_r in zip(roles, roles[1:]):
        assert prev_r != next_r, f"consecutive {prev_r!r} blocks: {roles}"
    user_chunks, task_start, task_question = extract_task_question(body)
    last_block = user_chunks[-1].split("<|im_end|>", 1)[0]
    task_body = "<|im_start|>user\n".join(user_chunks[task_start:])

    if not last_block.startswith("<tool_response>\n"):
        utterance = last_block.strip().lower()
        if utterance in CHITCHAT_SET:
            return 0
        if "<tool_response>" not in body:
            return 1
        if ("if unreferenced in" in utterance) or (
            any(k in utterance for k in ("audit", "logs", "telemetry event", "inspection history", "history", "历史", "historial", "registros"))
            and body.count("DESCRIBE ") == 1
        ):
            return 3
        return 6

    obs = json.loads(last_block[len("<tool_response>\n"):].split("\n</tool_response>", 1)[0])
    purpose, status = obs.get("purpose"), obs.get("status")
    if status == "REJECTED_BY_OPERATOR":
        return 13
    if status == "REJECTED_WITH_FEEDBACK":
        assert "operator_note" in obs
        return 16
    if status == "ERROR":
        return 7 if obs.get("mode") == "READ" else 17

    if purpose == "schema_probe":
        cols = obs.get("columns") or []
        if cols and ("cid" in cols[0] or "column_name" in cols[0] or "type" in cols[0]):
            if len(cols) == 2 and cols[0].get("name") == "record_id" and cols[1].get("name") == "label":
                return 2
            if task_question.startswith("add a new row directly into "):
                return 15
            join_kw = (
                "join ", "une ", "关联", "along with", "audit", "logs", "history",
                "历史", "historial", "registros", "two-step lookup:", "look up ",
                "delete unreferenced record ", "if no child rows in ",
            )
            if any(k in task_question for k in join_kw) and "SHOW TABLES" in task_body and task_body.count("DESCRIBE ") == 1:
                return 4
            return 5
        return 2

    if purpose == "read_only":
        if task_question.startswith("two-step lookup:") and task_body.count("<sql>\nSELECT ") == 1:
            return 8
        return 9 if is_readonly_question(task_question) else 14

    if purpose == "candidate":
        if obs.get("row_count") == 0:
            return 15 if task_question.startswith("insert a new record into ") else 10
        if obs.get("read_only"):
            return 9 if is_readonly_question(task_question) else 14
        if is_readonly_question(task_question):
            return 9
        if task_question.startswith("delete unreferenced record ") and task_body.count("<sql>\nSELECT ") == 1 and "SELECT COUNT(*)" in task_body:
            return 8
        if ("if no child rows in " in task_question or "if unreferenced in " in task_question) and obs.get("row_count", 0) >= 2:
            return 12
        if " = -50 " in task_question:
            return 12
        return 11 if obs.get("row_count", 0) >= 2 else 15

    if status == "APPLIED":
        return 18
    if purpose == "verification":
        return 19
    raise ValueError(f"unclassified tool_response: {obs!r}")

def unit_vec(idx, scale=1.0):
    v = [0.0] * D
    v[idx] = float(scale)
    return v

def payload_layer_state(idx):
    pre, res = unit_vec(idx, 6.0), unit_vec(idx, 6.0)
    pre[74], res[75] = 2.0, 8.0
    return {"pre_mlp": pre, "residual": res}

session_text, cur_mode, router_bg_step, plan_step = "", "READ", 0, 0
lit_queue, cur_next_idx, cur_next_top = [], 60, [200]

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        session_text, router_bg_step, plan_step, lit_queue = "", 0, 0, []
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        if req.get("reset_kv"):
            session_text = ""
        txt = req.get("text", "")
        session_text += txt
        cap_layers = req.get("capture_layers") or []
        captured, top_ids = {}, []
        if cap_layers:
            lk = str(cap_layers[0])
            if session_text.endswith(OPEN_CURSOR):
                dim_i = RULE_DIMS[classify_wire_prefix(session_text)]
                pre, res = [0.0] * D, [0.0] * D
                pre[dim_i], pre[25], res[dim_i], res[24] = 6.0, 2.0, 6.0, 8.0
                captured[lk] = {"pre_mlp": pre, "residual": res}
                router_bg_step = 0
            elif txt == "\nPlan:":
                plan_step = 0
                captured[lk], top_ids = payload_layer_state(65), [200]
            elif txt.startswith("</think>\n<"):
                mode_idx = MODES.index(cur_mode)
                if cur_mode == "WRITE":
                    captured[lk] = payload_layer_state(classify_write_verb_dim(session_text))
                    top_ids = [200, 220, 221, 222]
                else:
                    captured[lk], top_ids = payload_layer_state(35 + mode_idx), [200]
        resp = {"status": "prefilled", "token_ids": [1, 2], "captured_layers": captured, "top_token_ids": top_ids}
    elif op == "sample_token":
        phase = req.get("phase")
        if phase == "PlanBody":
            if plan_step == 0:
                plan_step, cur_next_idx, cur_next_top = 1, 66, [201]
                resp = {"status": "sampled_token", "token_id": 301, "token_piece": f" Execute on-policy {cur_mode} step.", "token_ids": [301], "top_token_ids": [301, 200]}
            else:
                cur_next_idx, cur_next_top = 67, [200]
                resp = {"status": "sampled_token", "token_id": 201, "token_piece": " Extra sentence.", "token_ids": [201], "top_token_ids": [201, 198]}
        elif phase == "PayloadBody":
            gspec = req.get("grammar_spec")
            if gspec and gspec.get("kind") == "literal_set":
                target = gspec["spec"][0]
                mode_idx = MODES.index(cur_mode)
                if target.startswith("\n</"):
                    lit_queue = [(210 + mode_idx, "\n", 41 + mode_idx, [200]), (300 + mode_idx, target[1:], 60, [200])]
                elif cur_mode == "ASK" and target.lstrip().startswith("{") and len(target) > 1:
                    lit_queue = [(100 + mode_idx, target[:1], 34, [200]), (216, target[1:], 28 + mode_idx, [200])]
                elif cur_mode == "WRITE" and len(target) > 7:
                    up = target.upper()
                    v_tid = 221 if up.startswith("INSERT ") else (222 if up.startswith("DELETE ") else 220)
                    lit_queue = [(v_tid, target[:6], 69, [200]), (103, target[6:], 28 + mode_idx, [200])]
                elif cur_mode == "READ" and target.upper().startswith("SELECT ") and len(target) > 8:
                    rest_sel = target[6:]
                    if rest_sel.lstrip().startswith("*"):
                        lit_queue = [(217, target[:6], 68, [219, 218]), (219, rest_sel[:2], 69, [200]), (101, rest_sel[2:], 28 + mode_idx, [200])]
                    elif rest_sel.lstrip().upper().startswith("COUNT"):
                        lit_queue = [(217, target[:6], 68, [23241, 219]), (23241, rest_sel[:6], 69, [200]), (101, rest_sel[6:], 28 + mode_idx, [200])]
                    else:
                        sp_end = rest_sel.find(" ", 1)
                        sp_end = min(len(rest_sel) - 1, 4) if sp_end <= 1 else sp_end
                        comp = [23241] if "COUNT(*)" in rest_sel else [219]
                        lit_queue = [(217, target[:6], 49, comp), (218, rest_sel[:sp_end], 69, [200]), (101, rest_sel[sp_end:], 28 + mode_idx, [200])]
                else:
                    lit_queue = [(100 + mode_idx, target, 28 + mode_idx, [200])]
            tid, piece, cur_next_idx, cur_next_top = lit_queue.pop(0)
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid], "top_token_ids": [200]}
        else:
            resp = {"status": "error", "message": f"unexpected phase {phase!r}"}
    elif op == "consume_token":
        tid, pen, cap_layers = int(req["token_id"]), req.get("pen"), req.get("capture_layers") or []
        captured, top_ids = {}, []
        if pen == "RouterPen":
            cur_mode = FIRST_TIDS.get(tid, cur_mode)
            if cap_layers:
                bg_dim = min(61 + router_bg_step, 64)
                router_bg_step += 1
                captured[str(cap_layers[0])] = {"pre_mlp": unit_vec(bg_dim, 6.0), "residual": unit_vec(bg_dim, 6.0)}
        elif pen == "PayloadPen" and cap_layers:
            captured[str(cap_layers[0])], top_ids = payload_layer_state(cur_next_idx), list(cur_next_top)
        resp = {"status": "consumed_token", "token_ids": [tid], "captured_layers": captured, "top_token_ids": top_ids}
    else:
        resp = {"status": "error", "message": f"unexpected op {op!r}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"####;
