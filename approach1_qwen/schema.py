"""Turn a database schema into text for the prompt.

Approach 1 keeps its own format here (CREATE TABLE lines read from tables.json), because
the trained adapters expect exactly this text. The other approaches use common/schema.py.
"""
import json

from common import paths

_cache = {}


def load_schemas(dataset, split):
    """db_id -> its tables.json entry. Each file is read once and cached."""
    key = (dataset, "test" if split == "test" else ("dev" if split == "dev" else "train"))
    if dataset == "spider" and key[1] != "test":
        key = ("spider", "train")  # Spider train and dev share one tables.json
    if key not in _cache:
        with open(paths.tables_json(dataset, "dev" if key[1] == "dev" else key[1]), encoding="utf-8") as f:
            _cache[key] = {db["db_id"]: db for db in json.load(f)}
    return _cache[key]


def quote(name):
    # SQLite wants quotes around names with spaces or symbols
    return name if name.replace("_", "").isalnum() else '"%s"' % name


def schema_text(db):
    """One CREATE TABLE line per table, then one comment line with the foreign keys."""
    tables = db["table_names_original"]
    cols = db["column_names_original"]   # list of [table index, column name], index 0 is "*"
    types = db["column_types"]
    pks = set()
    for pk in db["primary_keys"]:
        pks.update(pk if isinstance(pk, list) else [pk])

    lines = []
    for t, table in enumerate(tables):
        parts = []
        for i, (ti, name) in enumerate(cols):
            if ti != t:
                continue
            part = "%s %s" % (quote(name), types[i])
            if i in pks:
                part += " primary key"
            parts.append(part)
        lines.append("CREATE TABLE %s (%s);" % (quote(table), ", ".join(parts)))

    fks = []
    for a, b in db["foreign_keys"]:
        fks.append("%s.%s = %s.%s" % (quote(tables[cols[a][0]]), quote(cols[a][1]),
                                      quote(tables[cols[b][0]]), quote(cols[b][1])))
    if fks:
        lines.append("-- foreign keys: " + ", ".join(fks))
    return "\n".join(lines)


def get_schema_text(dataset, db_id, split):
    return schema_text(load_schemas(dataset, split)[db_id])


def schema_from_sqlite(db_file):
    """Build the same dict as a tables.json entry, but straight from a SQLite file.
    The demo uses this so it works on any database, with no tables.json needed."""
    import sqlite3
    conn = sqlite3.connect("file:" + db_file + "?mode=ro", uri=True)
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    db = {"table_names_original": tables, "column_names_original": [[-1, "*"]], "column_types": ["text"],
          "primary_keys": [], "foreign_keys": []}
    index = {}   # (table, column) -> position in column_names_original, for the foreign keys
    for t, table in enumerate(tables):
        for cid, name, ctype, notnull, default, pk in conn.execute('PRAGMA table_info("%s")' % table):
            index[(table.lower(), name.lower())] = len(db["column_names_original"])
            db["column_names_original"].append([t, name])
            db["column_types"].append((ctype or "text").lower())
            if pk:
                db["primary_keys"].append(len(db["column_names_original"]) - 1)
    for table in tables:
        for row in conn.execute('PRAGMA foreign_key_list("%s")' % table):
            other, col, other_col = row[2], row[3], row[4]
            a, b = index.get((table.lower(), col.lower())), index.get((other.lower(), (other_col or "").lower()))
            if a is not None and b is not None:
                db["foreign_keys"].append([a, b])
    conn.close()
    return db
