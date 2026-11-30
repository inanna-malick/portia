"""Run a public-state test policy over the production Portia stdio worker protocol."""
import argparse
import json
import os
from pathlib import Path
import sys
from wire import PAYLOAD, PublicSession, canonical, digest, store


# The test worker serializes the bytes it actually displayed. The matched
# history digest stays outside the model wire. A checkpoint-rescued reference
# prefix cannot supply an independent agent with teacher SQL or results.
FIRST_BYTE = 3000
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


def token_for_span(text, vocabulary):
    # The scheduler records the sampled ID, not the optional accelerated
    # multi-token suffix. Give each complete fixture output a stable ID that
    # decodes back to exactly its displayed bytes in another worker process.
    token = int(digest(text)[:8], 16) | (1 << 31)
    path = vocabulary / str(token)
    if path.exists() and path.read_text() != text:
        raise ValueError("fixture vocabulary hash collision")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return token


def restore(session, pen, batches, archive, vocabulary):
    for tokens in batches:
        sampled = len(tokens) == 1 and tokens[0] >= (1 << 31)
        if sampled:
            text = (vocabulary / str(tokens[0])).read_text()
            if tokens[0] != (int(digest(text)[:8], 16) | (1 << 31)):
                raise ValueError("sampled vocabulary digest mismatch")
        elif tokens == [4]:
            text = ""
        elif tokens and all(FIRST_BYTE <= token < FIRST_BYTE + 256 for token in tokens):
            text = bytes(token - FIRST_BYTE for token in tokens).decode()
        else:
            raise ValueError("unrecognized token in public wire replay")
        session.prefill(pen, text, replayed=True)
        if not sampled or pen != PAYLOAD or not text.endswith(("\n</result>", "\n</to_user>")):
            continue
        key = session.prefix_hash.hexdigest()
        pointer = archive / (key + ".receipt")
        if pointer.exists():
            checksum = pointer.read_text()
            snapshot = json.loads((archive / (checksum + ".json")).read_bytes())
            if digest(snapshot) != checksum:
                raise ValueError("public history digest mismatch")
            session.restored(snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts", required=True, type=Path)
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
    vocabulary = args.receipts / "vocabulary"
    vocabulary.mkdir(parents=True, exist_ok=True)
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
        slot = req.get("kv_slot", "")
        session = sessions.setdefault(slot, PublicSession())
        reply = {"status": "prefilled", "token_ids": []}
        if op == "runtime_metadata":
            reply = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
        elif op == "reset_session":
            sessions[slot] = PublicSession()
        elif op == "begin_task":
            session.begin_task()
        elif req.get("token_batches"):
            batches = req["token_batches"]
            restore(session, req["pen"], batches, history, vocabulary)
            reply["token_ids"] = [x for batch in batches for x in batch]
        elif op in ("prefill", "prefill_untraced"):
            text = req.get("text", "")
            session.prefill(req["pen"], text)
            reply["token_ids"] = [FIRST_BYTE + x for x in text.encode()] or [4]
        elif op == "sample_token":
            if session.stage == 0:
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
                    else:
                        if key in controls and not session.negative_steps:
                            session.negative_steps = list(controls[key])
                            store(args.receipts / "control_hits", {"input_sha256": key})
                        if session.negative_steps:
                            action = session.negative_steps.pop(0)
                        else:
                            action = agent.decide(state)
                        if len(action) != 2 or action[0] not in TAGS or not isinstance(action[1], str):
                            raise ValueError("agent must return a mode and string")
                        record = {"input_sha256": key, "decision_sha256": digest(action), "action": action}
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_bytes(canonical(record))
                        tmp.replace(path)
                mode, payload = session.choice = action
                session.send(mode, payload)
            mode, payload = session.choice
            pieces = [(" "+mode.upper()+"]", 60), ("Check the observed records.\n", 198), (f"{payload}\n</{TAGS[mode]}>", 522)]
            piece, end = pieces[session.stage]
            ids = [token_for_span(piece, vocabulary)]
            session.prefill(req["pen"], piece)
            if session.stage == 2 and mode in ("Abstain", "Result"):
                store_room(session, history)
            ids.append(end)
            reply = {"status": "sampled_token", "token_id": ids[0], "token_piece": piece, "token_ids": ids}
            session.stage = (session.stage + 1) % 3
        elif op == "consume_token":
            reply = {"status": "consumed_token", "token_ids": [req["token_id"]]}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
