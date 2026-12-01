"""Reproduce the two FK-closed database slices from pinned upstream sources, offline with --cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import urllib.request

ROOT = Path(__file__).resolve().parent
CHINOOK = "4a944a942426e1f3263fe539155fb7ef92b04b4a"
SAKILA = "e089a5b1ec9af0df7a9c6a5d47d49fa1736a4e84"
SOURCES = {
    "chinook.db": (f"https://raw.githubusercontent.com/lerocha/chinook-database/{CHINOOK}/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite", "bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a"),
    "sakila-schema": (f"https://raw.githubusercontent.com/jOOQ/sakila/{SAKILA}/sqlite-sakila-db/sqlite-sakila-schema.sql", "b1db76b3a5192f98493901a9ac40fecb9dba918feb5604b7ef6b74230a385f12"),
    "sakila-rows": (f"https://raw.githubusercontent.com/jOOQ/sakila/{SAKILA}/sqlite-sakila-db/sqlite-sakila-insert-data.sql", "4d69a56acbd3f60501e45737353707df0cf51fdb7fcab65cc9db3a72c8c85f34"),
}

# Use complete invoices so summing their lines reconciles with the upstream header.
INVOICED_TRACKS = "SELECT TrackId FROM InvoiceLine WHERE InvoiceId <= 206"
TRACKS = f"AlbumId IN (SELECT AlbumId FROM Album WHERE ArtistId <= 12) OR TrackId IN ({INVOICED_TRACKS})"
ALBUMS = f"ArtistId <= 12 OR AlbumId IN (SELECT AlbumId FROM Track WHERE TrackId IN ({INVOICED_TRACKS}))"

# Keep the complete checkout history for the last 26 titles, including outstanding loans.
RENTED_INVENTORY = "SELECT inventory_id FROM inventory WHERE film_id BETWEEN 175 AND 200"
RENTALS = f"inventory_id IN ({RENTED_INVENTORY})"
PAYMENTS = f"rental_id IN (SELECT rental_id FROM rental WHERE {RENTALS})"
TABLES = {
    "chinook": {
        "Artist": f"ArtistId IN (SELECT ArtistId FROM Album WHERE {ALBUMS})",
        "Genre": "1", "MediaType": "1", "Album": ALBUMS, "Track": TRACKS,
        "Employee": "1", "Customer": "1", "Invoice": "InvoiceId <= 206",
        "InvoiceLine": "InvoiceId <= 206",
    },
    "sakila": {
        "language": "1", "category": "1",
        "actor": "actor_id IN (SELECT actor_id FROM film_actor WHERE film_id <= 200)",
        "film": "film_id <= 200", "film_actor": "film_id <= 200", "film_category": "film_id <= 200",
        "country": "1", "city": "1", "address": "1", "store": "1", "staff": "1",
        "customer": f"customer_id IN (SELECT customer_id FROM rental WHERE {RENTALS}) "
                    f"OR customer_id IN (SELECT customer_id FROM payment WHERE {PAYMENTS})",
        "inventory": "film_id <= 200", "rental": RENTALS, "payment": PAYMENTS,
    },
}

def read_source(name, cache):
    url, digest = SOURCES[name]
    data = (cache / name).read_bytes() if cache else urllib.request.urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"upstream SHA-256 mismatch: {name}")
    return data

def export(dataset, cache):
    db = sqlite3.connect(":memory:")
    if dataset == "chinook":
        db.deserialize(read_source("chinook.db", cache))
    else:
        db.executescript(read_source("sakila-schema", cache).decode())
        # The upstream installation triggers replace supplied historical timestamps with wall time.
        # Restore the original triggers after historical data loading, both here and in the slice.
        triggers = db.execute("SELECT name,sql FROM sqlite_schema WHERE type='trigger' ORDER BY name").fetchall()
        for name, _ in triggers:
            db.execute(f'DROP TRIGGER "{name}"')
        db.executescript(read_source("sakila-rows", cache).decode())
        for _, declaration in triggers:
            db.execute(declaration)
    ddl, seeds, after_rows, counts = [], [], [], {}
    for table, predicate in TABLES[dataset].items():
        objects = db.execute("SELECT type,sql FROM sqlite_schema WHERE tbl_name=? AND sql IS NOT NULL ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END,name", (table,))
        for kind, declaration in objects:
            statement = "\n".join(line.rstrip() for line in declaration.splitlines())
            (after_rows if kind == "trigger" else ddl).append(statement + ";")
        columns = db.execute(f'PRAGMA table_info("{table}")').fetchall()
        key = ",".join('"'+c[1]+'"' for c in sorted(columns,key=lambda c:c[5]) if c[5])
        values = ",".join(f'quote("{c[1]}")' for c in columns)
        rows = db.execute(f'SELECT {values} FROM "{table}" WHERE {predicate} ORDER BY {key}').fetchall()
        for start in range(0, len(rows), 64):
            tuples = ",\n".join("(" + ",".join(row) + ")" for row in rows[start:start + 64])
            seeds.append(f'INSERT INTO "{table}" VALUES {tuples};')
        counts[table] = len(rows)
    target = ROOT / dataset
    # The upstream Sakila staff and store tables reference each other. The outer
    # loader may already own a transaction; a savepoint also works standalone.
    seeds = ["SAVEPOINT upstream_slice;", "PRAGMA defer_foreign_keys=ON;", *seeds,
             "RELEASE upstream_slice;"]
    files = {"schema.sql": "\n".join(ddl)+"\n", "rows.sql": "\n".join(seeds+after_rows)+"\n"}
    for name, text in files.items():
        (target / name).write_bytes(text.encode())
    test = sqlite3.connect(":memory:")
    test.executescript("PRAGMA foreign_keys=ON;\n"+files["schema.sql"]+files["rows.sql"])
    if test.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("slice is not FK closed")
    for table, predicate in TABLES[dataset].items():
        columns = db.execute(f'PRAGMA table_info("{table}")').fetchall()
        key = ",".join('"'+col[1]+'"' for col in sorted(columns, key=lambda col: col[5]) if col[5])
        source_rows = db.execute(f'SELECT * FROM "{table}" WHERE {predicate} ORDER BY {key}').fetchall()
        delivered_rows = test.execute(f'SELECT * FROM "{table}" ORDER BY {key}').fetchall()
        if source_rows != delivered_rows:
            raise ValueError(f"{dataset}.{table}: delivered values differ from pinned upstream records")
    manifest = {
        "dataset": dataset, "revision": CHINOOK if dataset=="chinook" else SAKILA,
        "sources": [{"url": url, "sha256": digest} for name,(url,digest) in SOURCES.items() if name.startswith(dataset)],
        "files": {name: hashlib.sha256(text.encode()).hexdigest() for name,text in files.items()},
        "base_table_rows": counts,
        "notices": [(target / name).read_text() for name in ("LICENSE", "NOTICES") if (target / name).exists()],
    }
    (target / "manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    for dataset in TABLES:
        export(dataset, args.cache)
