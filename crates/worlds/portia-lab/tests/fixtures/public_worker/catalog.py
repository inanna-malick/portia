"""Bind the public policy's relational roles to tables and columns in delivered DESCRIBE blocks."""
from contextlib import closing
from dataclasses import dataclass
from itertools import product
import re
import sqlite3


@dataclass(frozen=True)
class Relation:
    name: str
    fields: tuple
    shape: str
    references: tuple


def describe(name, block):
    # Parse only the one CREATE TABLE emitted by the physical schema renderer.
    # SQLite owns identifier quoting, compound keys, comments, constraints and FK syntax.
    _, ddl = block.split("\n", 1)
    statement = []
    for line in ddl.splitlines():
        statement.append(line)
        if ";" in line and sqlite3.complete_statement("\n".join(statement)):
            break
    sql = "\n".join(statement)
    if not sql.startswith("CREATE TABLE ") or not sqlite3.complete_statement(sql):
        raise ValueError(f"incomplete public CREATE TABLE for {name}")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(sql)
        columns = list(db.execute("SELECT name,type FROM pragma_table_xinfo(?) ORDER BY cid", (name,)))
        refs = tuple(db.execute('SELECT "from","table","to" FROM pragma_foreign_key_list(?)', (name,)))
    # Computed sketch columns have no writable definition in the rendered DDL. They
    # remain visible to policies through the original DESCRIBE block.
    generated = {m[1].replace('""', '"') if m[1] is not None else m[2]
                 for m in re.finditer(r'^  (?:"((?:[^"]|"")+)"|(\w+)) [^\n]*?-- generated ',
                                      sql, re.M)}
    fields = [(field, ty.upper()) for field, ty in columns if field not in generated]
    types = {"INTEGER": "i", "TEXT": "s", "TIMESTAMP": "d", "REAL": "r"}
    return Relation(name, tuple(field for field, _ in fields),
                    "".join(types.get(ty, "?") for _, ty in fields), refs)


def bindings(layout, observed):
    roles = list(layout)
    candidates = []
    for role, relation in layout.items():
        tables = [table for table in observed if table.shape == relation["shape"]]
        if relation["optional"]:
            tables.append(None)
        elif not tables:
            return
        candidates.append(tables)
    # A key appearing on several sides of a join has to be the same disclosed
    # column on every side. Every actual FK must connect the matching roles.
    best = -1
    winners = []
    for assignment in product(*candidates):
        selected = {table.name: role for role, table in zip(roles, assignment) if table}
        count = sum(table is not None for table in assignment)
        if len(selected) != count or count < best:
            continue
        symbols = {}
        qualified = {}
        for role, table in zip(roles, assignment):
            if table is None:
                continue
            symbols[role] = table.name
            for symbol, field in zip(layout[role]["fields"], table.fields):
                if symbols.setdefault(symbol, field) != field:
                    break
                qualified[(table.name, field)] = symbol
            else:
                continue
            break
        else:
            links = [(qualified.get((table.name, field)), qualified.get((other, remote)))
                     for table in assignment if table
                     for field, other, remote in table.references if other in selected]
            if any(not local or local != remote for local, remote in links):
                continue
            if any(not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name) for name in symbols.values()):
                continue
            if count > best:
                winners.clear()
                best = count
            for role, relation in layout.items():
                if relation["optional"]:
                    for symbol in [role, *relation["fields"]]:
                        symbols.setdefault(symbol, "")
            winners.append(symbols)
    yield from winners
