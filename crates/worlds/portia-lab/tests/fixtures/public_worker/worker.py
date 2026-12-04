"""Run a public-state test policy over the production Portia stdio worker protocol."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from wire import HARNESS, MESSAGE_END, PAYLOAD, PublicSession, canonical, digest, evidence_key, store


# The test worker serializes the bytes it actually displayed. The matched
# history digest stays outside the model wire. A checkpoint-rescued reference
# prefix cannot supply an independent agent with teacher SQL or results.
MODEL = "Qwen/Qwen3.5-0.8B-Base"
TAGS = {"Probe": "sql", "Read": "sql", "Write": "sql", "Ask": "to_user", "Abstain": "to_user", "Result": "result"}


def store_room(session, archive):
    key = session.prefix_hash.hexdigest()
    checksum = store(archive, session.snapshot())
    pointer = archive / (key + ".receipt")
    if pointer.exists() and pointer.read_text() != checksum:
        raise ValueError("one physical public prefix produced conflicting histories")
    tmp = pointer.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(checksum)
    tmp.replace(pointer)


def restore(session, pen, batches, archive, checkpoint):
    for tokens in batches:
        text = checkpoint.decode(tokens)
        session.track_public_ids(pen, tokens)
        session.prefill(pen, text, replayed=True)
        if session.settling or pen != HARNESS or not text.endswith(MESSAGE_END + "\n"):
            continue
        pointer = archive / (session.prefix_hash.hexdigest() + ".receipt")
        if pointer.exists():
            checksum = pointer.read_text()
            snapshot = json.loads((archive / (checksum + ".json")).read_bytes())
            if digest(snapshot) != checksum:
                raise ValueError("public history digest mismatch")
            session.restored(snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--snapshot", default=os.environ.get("PORTIA_PUBLIC_TOKENIZER", MODEL))
    parser.add_argument("--policies", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--negative-control", type=Path,
                        help="replace a public decision at one content-addressed input")
    parser.add_argument("--audit", action="store_true", help="retain decision inputs as content-addressed public JSON")
    args = parser.parse_args()
    controls = {} if args.negative_control is None else json.loads(args.negative_control.read_bytes())
    if args.replay and controls:
        parser.error("replay uses its previously recorded actions")
    history = args.receipts / "histories"
    decisions = args.receipts / "decisions"
    from checkpoint import Checkpoint, SampleSpan
    checkpoint = Checkpoint(args.snapshot)
    spans = args.receipts / "spans"
    spans.mkdir(parents=True, exist_ok=True)
    journal = (spans / f"{os.getpid()}.jsonl").open("x", encoding="utf-8", buffering=1)
    grammars = args.receipts / "grammars"
    grammars.mkdir(exist_ok=True)
    history.mkdir(parents=True, exist_ok=True)
    decisions.mkdir(parents=True, exist_ok=True)
    if controls:
        (args.receipts / "control_hits").mkdir(exist_ok=True)
    from policy import Agent
    agent = None if args.replay else Agent(args.policies)
    inputs = args.receipts / "inputs"
    if args.audit:
        inputs.mkdir(exist_ok=True)
    sessions = {}
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        slot = req.get("kv_slot") or "default"
        session = sessions.setdefault(slot, PublicSession())
        if req.get("reset_kv"):
            session = sessions[slot] = PublicSession()
        reply = {"status": "prefilled", "token_ids": []}
        if op == "runtime_metadata":
            reply = {"status": "runtime_metadata", "provenance": {"requested_model": MODEL, "cartridge_mounted": False, "actual_model_loaded": False, "device": "cpu"}, "available_banks": []}
        elif op == "clone_kv_slot":
            src = req.get("src_kv_slot") or "default"
            dst = req["dst_kv_slot"]
            if src in sessions and src != dst:
                if "__pre_turn_" in src:
                    # Roll back delivered tokens. The public decision and its
                    # pending observation still belong to this executing room.
                    sessions[dst].settling = True
                    sessions[dst].prefix_hash = sessions[src].prefix_hash.copy()
                    sessions[dst].probe = copy.deepcopy(sessions[src].probe)
                else:
                    source = sessions[src]
                    cloned = PublicSession()
                    for key, value in vars(source).items():
                        setattr(cloned, key, value.copy() if key == "prefix_hash" else copy.deepcopy(value))
                    sessions[dst] = cloned
            reply = {"status": "kv_slot_cloned", "existed": src in sessions,
                     "src_kv_slot": src, "dst_kv_slot": dst}
        elif op == "drop_kv_slot":
            reply = {"status": "kv_slot_dropped", "kv_slot": slot,
                     "existed": sessions.pop(slot, None) is not None}
        elif op == "reset_session":
            sessions[slot] = PublicSession()
        elif op in ("begin_task", "reset_task_state"):
            session.begin_task()
        elif req.get("token_batches"):
            batches = req["token_batches"]
            restore(session, req["pen"], batches, history, checkpoint)
            reply["token_ids"] = [x for batch in batches for x in batch]
            if session.settling and req["pen"] == HARNESS and checkpoint.decode(reply["token_ids"]).endswith(MESSAGE_END + "\n"):
                if session.completed is not None:
                    store_room(session, history)
                session.settling = False
        elif op in ("prefill", "prefill_untraced"):
            text = req.get("text", "")
            session.prefill(req["pen"], text)
            reply["token_ids"] = checkpoint.encode(text)
            session.track_public_ids(req["pen"], reply["token_ids"])
        elif op == "sample_token":
            if session.choice is None:
                memo = None
                action = session.discover()
                if not action:
                    state = session.state()
                    key = digest(state)
                    if args.audit:
                        store(inputs, state)
                    path = decisions / (key + ".json")
                    if args.replay:
                        record = json.loads(path.read_bytes())
                        if record["input_sha256"] != key or record["decision_sha256"] != digest(record["action"]):
                            raise ValueError("public decision receipt mismatch")
                        action = record["action"]
                        memo = record.get("memo")
                        if record["policy_action_sha256"] != digest([action, memo]):
                            raise ValueError("public decision bookkeeping digest mismatch")
                    else:
                        if key in controls and not session.negative_steps:
                            session.negative_steps = list(controls[key])
                            store(args.receipts / "control_hits", {"input_sha256": key})
                        if session.negative_steps:
                            action = session.negative_steps.pop(0)
                        else:
                            decision = agent.decide(state)
                            action = decision[:2]
                            memo = decision[2] if len(decision) == 3 else None
                        if len(action) != 2 or action[0] not in TAGS or not isinstance(action[1], str):
                            raise ValueError("agent must return a mode and string")
                        if action[0] in ("Read", "Write"):
                            action = [action[0], action[1].rstrip().removesuffix(";") + ";"]
                        record = {"input_sha256": key, "decision_sha256": digest(action), "action": action}
                        record["policy_action_sha256"] = digest([action, memo])
                        if memo is not None:
                            record["memo"] = memo
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_bytes(canonical(record))
                        tmp.replace(path)
                mode, payload = action
                session.choice = mode, payload
                session.send(mode, payload)
                if memo is not None:
                    session.pending["memo"] = memo
            mode, payload = session.choice
            phase = req["phase"]
            if req.get("grammar_spec") is not None or session.span is None:
                if session.span is not None and session.span.remaining:
                    raise ValueError("live relay replaced an unfinished sample span")
                if phase == "ModeLabel":
                    text = " " + ("Hold" if mode == "Abstain" else mode) + "]"
                elif phase == "ThinkingBody":
                    text = "Inspect the observed records.</think>"
                elif phase == "PlanBody":
                    text = " Check the observed records.\n"
                elif phase == "PayloadBody":
                    text = payload + "\n</" + TAGS[mode] + ">"
                else:
                    raise ValueError(f"unexpected sampling phase {phase}")
                session.span = SampleSpan(checkpoint, req, text, store(grammars, req.get("grammar_spec")))
            reply = session.span.sample(req)
        elif op == "consume_token":
            span = session.span
            token = req["token_id"]
            piece = span.acknowledge(token)
            session.track_public_ids(req["pen"], [token])
            session.prefill(req["pen"], piece)
            reply = {"status": "consumed_token", "token_ids": [token]}
            if not span.remaining:
                if span.phase == "PayloadBody":
                    mode, payload = session.choice
                    receipt = {"wire_prefix_sha256": session.prefix_hash.hexdigest(),
                                  "public_evidence_sha256": evidence_key(session.history, session.prompt, session.turns[:-1]),
                                  "effective_tokenizer_sha256": checkpoint.sha256,
                                  "effective_vocab_size": checkpoint.width, "mode": mode,
                                  "grammar_sha256": span.grammar_digest, "span": span.text,
                                  "token_ids": span.ids, "token_masks_sha256": span.mask_chain.hexdigest(),
                                  "accepting": span.matcher.is_accepting()}
                    journal.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                    if mode in ("Abstain", "Result"):
                        session.completed = session.snapshot()
                    session.choice = None
                session.span = None
        else:
            reply = {"status": "unknown_op", "op": op}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
