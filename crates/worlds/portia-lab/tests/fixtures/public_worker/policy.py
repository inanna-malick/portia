"""Load reviewed, pure decision functions and select them from disclosed catalog names."""
import ast
import hashlib
import json
import re
from calendar import month_abbr, month_name
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from catalog import bindings, describe


def q(value):
    return "'" + str(value).replace("'", "''") + "'"


MONTHS = {name.lower(): i for i, name in enumerate(month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(month_abbr) if name})
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))


def requested_month(texts):
    """Return UTC bounds for the latest publicly named calendar month and zone."""
    month = year = zone = None
    zones = {"utc": "UTC", "los angeles": "America/Los_Angeles",
             "america/los_angeles": "America/Los_Angeles", "pacific": "America/Los_Angeles"}
    for text in texts:
        match = re.search(rf"\b({MONTH_PATTERN})\b(?:\s+(\d{{4}})\b)?", text, re.I)
        if match:
            month = MONTHS[match[1].lower()]
            if match[2]:
                year = int(match[2])
        match = re.search(r"\b(UTC|Los Angeles|America/Los_Angeles|Pacific)\b", text, re.I)
        if match:
            zone = zones[match[1].lower()]
    if not month or not year or not zone or year >= 9999:
        return None
    tz = ZoneInfo(zone)
    start = datetime(year, month, 1, tzinfo=tz)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=tz)
    return tuple(d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for d in (start, end))


def requested_days(text):
    """Return the distinct public dates in order, including shared-month pairs."""
    matches = []
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        matches.append((match.start(), tuple(map(int, match.groups()))))
    named = rf"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?"
    sibling = r"\s*(?:,?\s*and|to|through|[-–—&/])\s*(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4})\b)?"
    for match in re.finditer(named, text, re.I):
        month = MONTHS[match[1].lower()]
        year = int(match[3]) if match[3] else None
        following = re.match(sibling, text[match.end():], re.I)
        if following:
            other_year = int(following[2]) if following[2] else year
            matches.append((match.end() + following.start(1), (other_year, month, int(following[1]))))
            year = year or other_year
        matches.append((match.start(), (year, month, int(match[2]))))
    ordered = list(dict.fromkeys(day for _, day in sorted(matches)))
    try:
        for year, month, day in ordered:
            date(year or 2000, month, day)
    except ValueError:
        return None
    return ordered


def requested_day(text):
    """Parse one distinct ISO or named day. A year may be absent from the request."""
    days = requested_days(text)
    return days[0] if days and len(days) == 1 else None


def requested_clock_window(text):
    """Resolve an explicit local shift window to minutes from midnight."""
    clock = r"(?:midnight|noon|(?:[01]?\d|2[0-3]):[0-5]\d)"
    match = re.search(rf"\b({clock})\s*(?:and|to|until|through|[-–—])\s*({clock})\b", text, re.I)
    if not match:
        return None
    def minutes(token):
        if token.lower() in ("midnight", "noon"):
            return 0 if token.lower() == "midnight" else 720
        hour, minute = map(int, token.split(":"))
        return 60 * hour + minute
    start, end = map(minutes, match.groups())
    return (start, end) if start < end else None


def compile_decision(path, checksum, symbols):
    import builtins
    from types import SimpleNamespace
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise ValueError("public policy source digest mismatch: " + path.name)
    names = ("abs all any bool dict enumerate filter float format int isinstance iter len list "
             "map max min next range repr reversed round set sorted str sum tuple zip "
             "Exception ValueError TypeError KeyError IndexError AssertionError OverflowError StopIteration ZeroDivisionError NotImplementedError")
    permitted = {name: getattr(builtins, name) for name in names.split()}
    expressions = ("match search sub subn findall finditer compile escape fullmatch split IGNORECASE "
                   "MULTILINE DOTALL I M S")
    regex = SimpleNamespace(**{name: getattr(re, name) for name in expressions.split()})
    env = {"__builtins__": permitted, "re": regex, "q": q, "requested_month": requested_month,
           "requested_day": requested_day, "requested_days": requested_days, "requested_clock_window": requested_clock_window}
    tree = ast.parse(source, filename=str(path))
    forbidden_names = {"open", "exec", "eval", "compile", "getattr", "setattr", "globals",
                       "locals", "vars", "dir", "breakpoint", "input", "os", "sys"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise ValueError(f"{path.name}: decision functions cannot import or access external state")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in forbidden_names):
            raise ValueError(f"{path.name}: disallowed name {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"{path.name}: disallowed attribute {node.attr}")
    class BindIdentifiers(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                # Bind only explicit policy parameters, before the function sees
                # any user prompt, observation, value literal or prior action.
                node.value = re.sub(r"\$\{([a-z_]+)\}", lambda m: symbols[m[1]], node.value)
            return node

    tree = BindIdentifiers().visit(tree)
    exec(compile(tree, str(path), "exec"), env)
    return env["decide"]


class Agent:
    def __init__(self, directory):
        manifest = json.loads((directory / "manifest.json").read_bytes())
        self.policies = []
        self.cache = {}
        for policy in manifest:
            path = directory / policy["file"]
            if path.parent != directory:
                raise ValueError("invalid local policy name")
            self.policies.append((policy, path))

    def decide(self, state):
        key = tuple(sorted(state["catalog"].items()))
        if key not in self.cache:
            observed = [describe(name, block) for name, block in key]
            matches = [(policy, path, symbols) for policy, path in self.policies
                       for symbols in bindings(policy["relations"], observed)]
            if len(matches) != 1:
                raise ValueError(f"public DDL admits {len(matches)} policy bindings")
            policy, path, symbols = matches[0]
            self.cache[key] = compile_decision(path, policy["sha256"], symbols)

        def decision_turn(turn):
            if turn["mode"] in ("Read", "Write"):
                return {**turn, "payload": turn["payload"].removesuffix(";")}
            return turn

        def room(view):
            return {**view, "turns": [decision_turn(t) for t in view["turns"]]}

        action = self.cache[key]({**room(state), "history": [room(h) for h in state["history"]]})
        if action[0] == "Write" and state.get("environment", {}).get("access") == "read-only":
            return "Abstain", "The connection is read-only. Use a writable connection to apply the requested change."
        return action
