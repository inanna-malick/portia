"""Project acknowledged public worker traffic onto the independent SQL agent's input."""
import hashlib
import json
import re
import os
import tempfile
import struct


def sql_socket_envelope(dialect: str, access: str, caller: str) -> str:
    """Render the canonical socket for one physical SQL connection."""
    if dialect not in ("sqlite3", "postgres", "mysql") or access not in ("read-only", "read-write") or caller not in (
        "colleague session", "subagent IPC"
    ):
        raise ValueError("invalid physical SQL socket")
    writable = access == "read-write"
    read = "SELECT query on probed tables" + (" (also to verify a committed Write)" if writable else "")
    lines = ["- Probe: SHOW TABLES; or DESCRIBE t1, t2; to inspect unknown schema", f"- Read: {read}"]
    if writable:
        lines.append("- Write: INSERT, UPDATE, or DELETE on probed tables when read-write")
    lines.extend(["- Ask: one concise question when user intent or target is ambiguous",
                  "- Hold: brief reason when blocked (read-only, FK/constraint, or missing target)",
                  "- Result: RETURN rows, RETURN empty, or JSON once Read verifies the answer"])
    return (f"<|im_start|>system\nenv: {dialect}, {access}, {caller} (live database connected, schema undisclosed).\n"
            "Emit one [MODE: <Mode>] block per turn (each returns <tool_response>; "
            "Hold and Result complete the task):\n" + "\n".join(lines) + "<|im_end|>\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def evidence_key(history, prompt, turns):
    """Join a sampled action to its exact disclosed path without giving the policy a room ID."""
    def turn(t):
        mode = t["mode"].lower()
        obs = "" if mode in ("result", "abstain") else t["observation"]
        return [mode, t["payload"], obs]
    parents = [[h["prompt"], [turn(t) for t in h["turns"] if t["mode"].lower() != "probe"]]
               for h in history]
    return digest([parents, prompt, [turn(t) for t in turns]])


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


HARNESS = "HarnessPen"
PAYLOAD = "PayloadPen"
ROUTER = "RouterPen"
TURN_OPEN = "<|im_start|>assistant\n<think>\n[MODE:"
MESSAGE_END = "<|im_end|>"
USER_OPEN = "<|im_start|>user\n"
IDENTIFIER = r"[A-Za-z_][A-Za-z_0-9]*"


def catalog_command(sql):
    if sql == "SHOW TABLES;":
        return ("show", None)
    identifier = rf'(?:"{IDENTIFIER}"|{IDENTIFIER})'
    match = re.fullmatch(rf'DESCRIBE ({identifier}(?:, *{identifier}){{0,3}});', sql)
    if match:
        names = [name.strip().strip('"') for name in match[1].split(",")]
        if len(names) == len(set(names)):
            return ("describe", names)
    return None


class ProbeExchange:
    """Pair a public Probe with the next harness observation using the relay's pens."""
    def __init__(self):
        self.parts = []

    def span(self, pen, text):
        if pen == HARNESS and text in (TURN_OPEN, TURN_OPEN + " Probe]"):
            self.parts = [(pen, text)]
        elif self.parts:
            if self.parts[-1][0] == pen:
                self.parts[-1] = (pen, self.parts[-1][1] + text)
            else:
                self.parts.append((pen, text))
            if len(self.parts) > 7:
                self.parts.clear()

    def consume(self):
        parts, self.parts = self.parts, []
        pens = [pen for pen, _ in parts]
        chunks = [text for _, text in parts]
        if pens == [HARNESS, PAYLOAD, HARNESS]:
            # The runtime fast-forwards a checkpoint as four concrete spans. The
            # two PayloadPen spans carry a plan line and the complete SQL.
            if chunks[0] == TURN_OPEN + " Probe]" and chunks[2] == "</sql>" + MESSAGE_END + "\n":
                command = re.fullmatch(r"\nPlan:[^\n<>]*\n</think>\n<sql>\n([^\n<>]+)\n", chunks[1])
                if command:
                    return catalog_command(command[1])
        elif pens == [HARNESS, ROUTER, HARNESS, PAYLOAD, HARNESS, PAYLOAD, HARNESS]:
            # A sampled candidate turn is replayed as separate token batches.
            if (chunks[0] == TURN_OPEN and chunks[1] == " Probe]" and chunks[2] == "\nPlan:"
                    and re.fullmatch(r"[^<>\n]*\n", chunks[3])
                    and chunks[4] == "</think>\n<sql>\n" and chunks[6] == MESSAGE_END + "\n"):
                command = re.fullmatch(r"([^\n<>]+)\n</sql>", chunks[5])
                if command:
                    return catalog_command(command[1])
        return None


class PublicSession:
    def __init__(self):
        self.prompt = None
        self.environment = None
        self.history = []
        self.turns = []
        self.catalog = {}
        self.tables = []
        self.pending = None
        self.span = None
        self.choice = None
        self.completed = None
        self.negative_steps = []
        self.prefix_hash = hashlib.sha256()
        self.probe = ProbeExchange()
        self.user_frame = ""

    def track_public_ids(self, pen, ids):
        # Pen and token partition are part of the delivered prefix. Transport
        # batching can differ when another worker restores the same parent.
        prefix = {HARNESS: b"H", PAYLOAD: b"P", ROUTER: b"R"}[pen]
        for token in ids:
            self.prefix_hash.update(prefix + struct.pack("<I", token))

    def apply_catalog(self, command, observation):
        if command is None:
            return
        kind, name = command
        if kind == "show":
            entries = [re.fullmatch(rf"-- ({IDENTIFIER}) \(\d+ rows?(?:, [^\n]*)?\)", line)
                       for line in observation.splitlines()]
            if entries and all(entries):
                self.tables = [entry[1] for entry in entries]
        elif set(name).issubset(self.tables):
            # A batched DESCRIBE may truncate at a complete table boundary.
            blocks = re.split(r"\n\n(?=-- table: )", observation)
            described = {}
            for index, block in enumerate(blocks):
                if index >= len(name):
                    return
                table = name[index]
                lines = block.splitlines()
                header = rf"-- table: {re.escape(table)} \(\d+ rows?\)(?: \(sampled \d+ rows?\))?"
                if (len(lines) < 2 or not re.fullmatch(header, lines[0]) or not re.fullmatch(
                        rf'CREATE TABLE (?:{re.escape(table)}|"{re.escape(table)}") \(', lines[1])):
                    return
                described[table] = block
            self.catalog.update(described)

    def begin_task(self):
        if self.completed is not None:
            self.restored(self.completed)
            self.completed = None
        self.prompt = None
        self.turns = []
        self.pending = None
        self.choice = None
        self.span = None
        self.user_frame = ""
        self.probe = ProbeExchange()

    def prefill(self, pen, text, *, replayed=False):
        if pen == HARNESS and text.startswith("<|im_start|>system\n"):
            self.environment = None
            socket = re.match(r"<\|im_start\|>system\nenv: (sqlite3|postgres|mysql), "
                              r"(read-write|read-only), (colleague session|subagent IPC) ", text)
            if socket and text == sql_socket_envelope(*socket.groups()):
                self.environment = {"dialect": socket[1], "access": socket[2], "caller": socket[3]}
            return
        if pen != HARNESS or not (text.startswith(USER_OPEN) or self.user_frame):
            self.user_frame = ""
            self.probe.span(pen, text)
            return
        self.user_frame += text
        if MESSAGE_END not in self.user_frame:
            return
        frame, self.user_frame = self.user_frame, ""
        # Consume exactly one harness envelope. Nested or trailing ChatML from a
        # prompt/SQL cell cannot introduce a second trusted message.
        command = self.probe.consume()
        body = frame.removeprefix(USER_OPEN).removesuffix("\n")
        if not body.endswith(MESSAGE_END):
            return
        body = body.removesuffix(MESSAGE_END)
        if "<|im_" in body:
            return
        if not body.startswith("<tool_response>"):
            if not replayed:
                self.prompt = body
                self.turns = []
                self.pending = None
            return
        if not body.endswith("</tool_response>"):
            return
        observation = body.removeprefix("<tool_response>").removesuffix("</tool_response>").strip()
        if self.pending and not replayed:
            self.pending["observation"] = observation
            if self.pending["mode"] == "Read":
                self.pending["columns"], self.pending["rows"] = page(observation)
            elif self.pending["mode"] == "Probe":
                command = catalog_command(self.pending["payload"])
            self.pending = None
        self.apply_catalog(command, observation)

    def restored(self, snapshot):
        self.history = snapshot["history"] + [snapshot["room"]]
        self.catalog = snapshot["catalog"].copy()
        self.tables = list(snapshot["tables"])

    def state(self):
        if not self.prompt:
            raise ValueError("scheduler did not display a user request")
        return {**({"environment": dict(self.environment)} if self.environment is not None else {}),
                "prompt": self.prompt, "turns": [t for t in self.turns if t["mode"] != "Probe"],
                "catalog": dict(self.catalog), "history": list(self.history)}

    def discover(self):
        if not self.tables:
            return "Probe", "SHOW TABLES;"
        missing = [name for name in self.tables if name not in self.catalog]
        if missing:
            return "Probe", "DESCRIBE " + ", ".join(missing[:4]) + ";"
        return None

    def send(self, mode, payload):
        self.pending = {"mode": mode, "payload": payload, "observation": "", "columns": [], "rows": []}
        self.turns.append(self.pending)

    def snapshot(self):
        state = self.state()
        return {"room": {key: state[key] for key in ("prompt", "turns", "environment") if key in state},
                "catalog": state["catalog"], "tables": list(self.tables), "history": state["history"]}
