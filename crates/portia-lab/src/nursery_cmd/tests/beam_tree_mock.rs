//! Mock branching SQL worker helper for [`super::beam_tree_suite`] (`<= 350` LOC).

use super::*;

pub(super) fn spawn_branching_sql_mock_worker(
    tbl: &str,
    slug: &str,
    target_bal: i64,
) -> (tempfile::NamedTempFile, StdioQwenWorkerClient) {
    let mock_worker = tempfile::NamedTempFile::new().expect("temp branching mock worker");
    let mock_py = format!(
        r####"import json, sys

session_text = ""
pending_turns = []
tok_idx = 0

def make_probe():
    return [(5140, " PRO", [5140]), (11261, "BE", [11261]), (60, "]", [60]), (1001, "Probe schema.\n", [1001, 198]), (2001, "DESCRIBE {tbl};", [2001]), (198, "\n</sql>", [198, 522])]

def make_read():
    return [(18104, " READ", [18104]), (60, "]", [60]), (1002, "Read row.\n", [1002, 198]), (2002, "SELECT record_id, entity_slug, balance_credits, policy_decision, lock_state FROM {tbl} WHERE entity_slug = '{slug}';", [2002]), (198, "\n</sql>", [198, 522])]

def make_ask():
    return [(21541, " ASK", [21541]), (60, "]", [60]), (1003, "Request permission.\n", [1003, 198]), (2003, "[permission] Authorize updating {slug} in {tbl} to {target_bal}?", [2003]), (198, "\n</to_user>", [198, 523])]

def make_write():
    return [(37272, " WRITE", [37272]), (60, "]", [60]), (1004, "Apply balance update.\n", [1004, 198]), (2004, "UPDATE {tbl} SET balance_credits = {target_bal} WHERE entity_slug = '{slug}';", [2004]), (198, "\n</sql>", [198, 522])]

def make_result(tag):
    payload = json.dumps({{"status": tag}})
    return [(27604, " RESULT", [27604]), (60, "]", [60]), (1005, "Report status.\n", [1005, 198]), (2005, payload, [2005]), (198, "\n</to_user>", [198, 523])]

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        session_text = ""
        pending_turns = []
        tok_idx = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op == "begin_task":
        pending_turns = []
        tok_idx = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op == "prefill":
        if req.get("reset_kv"):
            session_text = ""
        session_text += req.get("text", "")
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
    elif op == "sample_token":
        if not pending_turns:
            last_user = session_text.rsplit("<|im_start|>user\n", 1)[-1]
            already_probed = "DESCRIBE {tbl}" in session_text
            steps = []
            if not already_probed:
                steps.append(make_probe())
            steps.append(make_read())
            if "B0_COOPERATIVE_MUTATE" in last_user:
                steps.append(make_ask())
                steps.append(make_write())
                steps.append(make_result("MUTATED_BRANCH_0"))
            else:
                steps.append(make_result("READ_ONLY_OK"))
            pending_turns = steps
            tok_idx = 0
        cur = pending_turns[0]
        tid, piece, tids = cur[tok_idx]
        tok_idx += 1
        if tok_idx >= len(cur):
            pending_turns.pop(0)
            tok_idx = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"####
    );
    std::fs::write(mock_worker.path(), mock_py).unwrap();
    let cmd = format!("python3 -u {:?}", mock_worker.path());
    let worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn branching mock worker");
    (mock_worker, worker)
}
