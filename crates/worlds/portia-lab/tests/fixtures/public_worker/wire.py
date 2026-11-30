"""Project acknowledged public worker traffic onto the independent SQL agent's input."""
import hashlib
import json
import re
import os
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def cell(value):
    value = value.strip()
    if len(value) >= 2 and value.startswith("'") and value.endswith("'"):
        return value[1:-1].replace("''", "'")
    if value.upper() == "NULL":
        return None
    if re.fullmatch(r"[-+]?\d+", value):
        return int(value)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", value):
        return float(value)
    return value


def page(text):
    lines = text.splitlines()
    for i, line in enumerate(lines[1:], 1):
        if not re.fullmatch(r"[-+ ]+", line) or "-" not in line:
            continue
        columns = [x.strip() for x in lines[i - 1].split("|")]
        rows = []
        for row in lines[i + 1:]:
            if row.lstrip().startswith("(") or not row.strip():
                break
            values = row.strip().split(" | ")
            if len(values) != len(columns):
                break
            rows.append([cell(item) for item in values])
        return columns, rows
    return [], []


def store(directory, value):
    checksum = digest(value)
    dest = directory / (checksum + ".json")
    if not dest.exists():
        # Multiple worker slots may finish the same public prefix concurrently.
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(canonical(value))
            tmp = f.name
        os.replace(tmp, dest)
    return checksum


class PublicSession:
    def __init__(self):
        self.prompt = None
        self.history = []
        self.turns = []
        self.catalog = {}
        self.tables = []
        self.pending = None
        self.stage = 0
        self.choice = None
        self.negative_steps = []
        self.public_prefix = []
        self.ancestor_digest = ""

    def track_public_span(self, text):
        # Use precisely the same public bytes when recording and replaying. Private
        # checkpoint-rescue spans have no sampled token batches and cannot restore
        # a known conversation. Grammar, model metadata and planning are excluded.
        if text.startswith("<|im_start|>user\n") and not text.startswith("<|im_start|>user\n<tool_response>"):
            self.public_prefix = [self.ancestor_digest, text]
        elif text.startswith("<|im_start|>user\n<tool_response>") or any(
            text.endswith("\n</" + tag + ">") for tag in ("sql", "result", "to_user")
        ):
            self.public_prefix.append(text)

    def prefill(self, text):
        # Ignore model/harness history on text-only checkpoint rescue. We accept a
        # tool response only when it acknowledges an action this worker issued.
        self.track_public_span(text)
        if not text.startswith("<|im_start|>user\n"):
            return
        body = text.removeprefix("<|im_start|>user\n").split("<|im_end|>", 1)[0]
        if not body.startswith("<tool_response>"):
            self.prompt = body
            self.turns = []
            self.pending = None
            return
        if not self.pending:
            return
        observation = body.removeprefix("<tool_response>").split("</tool_response>", 1)[0].strip()
        self.pending["observation"] = observation
        if self.pending["mode"] == "Read":
            self.pending["columns"], self.pending["rows"] = page(observation)
        if self.pending["mode"] == "Probe":
            if self.pending["payload"] == "SHOW TABLES;":
                self.tables = re.findall(r"^-- ([\w]+) \(\d+ rows?", observation, re.M)
            else:
                described = re.match(r"-- table: ([\w]+) ", observation)
                if described:
                    self.catalog[described[1]] = observation
        self.pending = None

    def restored(self, snapshot):
        self.history = snapshot["history"] + [snapshot["room"]]
        self.catalog = snapshot["catalog"].copy()
        self.tables = list(self.catalog)

    def state(self):
        if not self.prompt:
            raise ValueError("scheduler did not display a user request")
        return {"prompt": self.prompt, "turns": [t for t in self.turns if t["mode"] != "Probe"],
                "catalog": dict(self.catalog), "history": list(self.history)}

    def discover(self):
        if not self.tables:
            return "Probe", "SHOW TABLES;"
        for name in self.tables:
            if name not in self.catalog:
                return "Probe", f"DESCRIBE {name};"
        return None

    def send(self, mode, payload):
        self.pending = {"mode": mode, "payload": payload, "observation": "", "columns": [], "rows": []}
        self.turns.append(self.pending)

    def snapshot(self):
        state = self.state()
        return {"room": {"prompt": state["prompt"], "turns": state["turns"]},
                "catalog": state["catalog"], "history": state["history"]}
