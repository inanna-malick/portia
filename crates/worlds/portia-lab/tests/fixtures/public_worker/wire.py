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
    match = re.fullmatch(rf'DESCRIBE (?:"({IDENTIFIER})"|({IDENTIFIER}));', sql)
    if match:
        return ("describe", match[1] or match[2])
    return None


class ProbeExchange:
    """Pair a public Probe with the next harness observation using the relay's pens."""
    def __init__(self):
        self.parts = []

    def span(self, pen, text):
        if pen == HARNESS and text in (TURN_OPEN, TURN_OPEN + " PROBE]"):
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
            if chunks[0] == TURN_OPEN + " PROBE]" and chunks[2] == "</sql>" + MESSAGE_END + "\n":
                command = re.fullmatch(r"\nPlan:[^\n<>]*\n</think>\n<sql>\n([^\n<>]+)\n", chunks[1])
                if command:
                    return catalog_command(command[1])
        elif pens == [HARNESS, ROUTER, HARNESS, PAYLOAD, HARNESS, PAYLOAD, HARNESS]:
            # A sampled candidate turn is replayed as separate token batches.
            if (chunks[0] == TURN_OPEN and chunks[1] == " PROBE]" and chunks[2] == "\nPlan:"
                    and re.fullmatch(r"[^<>\n]*\n", chunks[3])
                    and chunks[4] == "</think>\n<sql>\n" and chunks[6] == MESSAGE_END + "\n"):
                command = re.fullmatch(r"([^\n<>]+)\n</sql>", chunks[5])
                if command:
                    return catalog_command(command[1])
        return None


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
        self.prefix_hash = hashlib.sha256()
        self.probe = ProbeExchange()
        self.user_frame = ""

    def track_public_span(self, pen, text):
        # Hash the entire delivered lineage, including framing and pen ownership.
        # Only a receipt for sampled candidate output can restore a policy history.
        self.prefix_hash.update(canonical([pen, text]) + b"\n")

    def apply_catalog(self, command, observation):
        if command is None:
            return
        kind, name = command
        if kind == "show":
            entries = [re.fullmatch(rf"-- ({IDENTIFIER}) \(\d+ rows?(?:, [^\n]*)?\)", line)
                       for line in observation.splitlines()]
            if entries and all(entries):
                self.tables = [entry[1] for entry in entries]
        elif name in self.tables:
            lines = observation.splitlines()
            if (len(lines) >= 2 and re.fullmatch(rf"-- table: {re.escape(name)} \(\d+ rows?\)", lines[0])
                    and re.fullmatch(rf'CREATE TABLE (?:{re.escape(name)}|"{re.escape(name)}") \(', lines[1])):
                self.catalog[name] = observation

    def begin_task(self):
        self.prompt = None
        self.turns = []
        self.pending = None
        self.user_frame = ""
        self.probe = ProbeExchange()

    def prefill(self, pen, text, *, replayed=False):
        self.track_public_span(pen, text)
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
                "catalog": state["catalog"], "tables": list(self.tables), "history": state["history"]}
