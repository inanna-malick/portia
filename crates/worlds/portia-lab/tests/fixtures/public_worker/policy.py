"""Load reviewed, pure decision functions and select them from disclosed catalog names."""
import ast
import hashlib
import json
import re
from pathlib import Path


def q(value):
    return "'" + str(value).replace("'", "''") + "'"


def compile_decision(path, checksum):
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
    env = {"__builtins__": permitted, "re": regex, "q": q}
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
    exec(compile(tree, str(path), "exec"), env)
    return env["decide"]


class Agent:
    def __init__(self, directory):
        manifest = json.loads((directory / "manifest.json").read_bytes())
        self.functions = []
        for policy in manifest:
            path = directory / policy["file"]
            if path.parent != directory:
                raise ValueError("invalid local policy name")
            self.functions.append((frozenset(policy["tables"]),
                                   compile_decision(path, policy["sha256"])))

    def decide(self, state):
        observed = frozenset(state["catalog"])
        matches = [(len(observed & tables), fn) for tables, fn in self.functions]
        best = max((n for n, _ in matches), default=0)
        winners = [fn for n, fn in matches if n == best]
        if best < 2 or len(winners) != 1:
            raise ValueError("no unique policy for the disclosed catalog " + repr(sorted(observed)))
        return winners[0](state)
