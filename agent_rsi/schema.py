"""Schema text for the prompt: CREATE TABLE statements plus up to n sample values per column (fixed format, not editable)."""
import sqlite3

_CACHE = {}


def _q(name):
    return '"' + name.replace('"', '""') + '"'


def schema_text(path, n_samples=3, max_len=40):
    key = (path, n_samples)
    if key in _CACHE:
        return _CACHE[key]
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    parts = []
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        parts.append(sql.strip() + ";")
        if n_samples > 0:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({_q(name)})")]
            lines = []
            for c in cols:
                vals = []
                try:  # first non-null values from a bounded scan: never a full-table DISTINCT on big tables
                    for (v,) in con.execute(f"SELECT {_q(c)} FROM {_q(name)} WHERE {_q(c)} IS NOT NULL LIMIT 200"):
                        s = str(v)[:max_len]
                        if s not in vals:
                            vals.append(s)
                        if len(vals) >= n_samples:
                            break
                except sqlite3.Error:
                    pass
                if vals:
                    lines.append(f"--   {c}: " + " | ".join(vals))
            if lines:
                parts.append(f"-- sample values of {name}:\n" + "\n".join(lines))
    con.close()
    text = "\n".join(parts)
    _CACHE[key] = text
    return text


def lookup_values(path, table, column, keyword, limit=20):
    """The executor's tool. Names are validated against the schema; the keyword is bound as a parameter."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = {r[0].lower(): r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        t = tables.get(str(table).strip("`\"[] ").lower())
        if t is None:
            return {"error": f"no table named {table}"}
        cols = {r[1].lower(): r[1] for r in con.execute(f"PRAGMA table_info({_q(t)})")}
        c = cols.get(str(column).strip("`\"[] ").lower())
        if c is None:
            return {"error": f"no column named {column} in {t}"}
        rows = con.execute(f"SELECT DISTINCT {_q(c)} FROM {_q(t)} WHERE CAST({_q(c)} AS TEXT) LIKE ? LIMIT ?",
                           (f"%{keyword}%", limit)).fetchall()
        return {"table": t, "column": c, "values": [r[0] for r in rows]}
    except sqlite3.Error as e:
        return {"error": str(e)[:200]}
    finally:
        con.close()
