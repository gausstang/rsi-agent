"""Read-only SQL execution with a timeout and a (database, SQL text) result cache (MOP engineering convention)."""
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

try:  # raise the soft open-file limit to the hard limit (containers often start at 1024)
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _hard != resource.RLIM_INFINITY and _soft < _hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except Exception:
    pass

from .common import result_hash


def db_file(bird_root, qid, db_id):
    part = "train" if qid.startswith("train_") else "dev"  # T (dev*) uses the dev databases
    return os.path.join(bird_root, part, f"{part}_databases", db_id, f"{db_id}.sqlite")


class SQLRunner:
    def __init__(self, bird_root, timeout=30.0, workers=16, max_open_per_thread=4):
        self.root, self.timeout, self.workers, self.max_open = bird_root, timeout, workers, max_open_per_thread
        self.cache, self.lock, self.local = {}, threading.Lock(), threading.local()
        self.hits = self.misses = 0

    def _conn(self, path):
        """Per-thread LRU of at most max_open connections: bounded open files however many databases a batch touches."""
        conns = getattr(self.local, "conns", None)
        if conns is None:
            conns = self.local.conns = OrderedDict()
        con = conns.get(path)
        if con is not None:
            conns.move_to_end(path)
            return con
        while len(conns) >= self.max_open:
            _, old = conns.popitem(last=False)
            old.close()
        for attempt in (1, 2):
            try:
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
                break
            except sqlite3.OperationalError as e:
                for c in conns.values():  # free this thread's connections and retry once
                    c.close()
                conns.clear()
                if attempt == 2:  # an infrastructure failure must stop the run, never be scored as a wrong answer
                    raise RuntimeError(f"cannot open database {path}: {e} (missing file or open-file limit)") from e
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conns[path] = con
        return con

    def run(self, path, sql, max_rows=None):
        key = (path, sql)
        with self.lock:
            if key in self.cache:
                self.hits += 1
                return self.cache[key]
            self.misses += 1
        con = self._conn(path)
        deadline = time.time() + self.timeout
        con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
        t = time.time()
        try:
            rows = con.execute(sql).fetchall()
            res = {"status": "ok", "exec_s": round(time.time() - t, 4), "n_rows": len(rows),
                   "result_hash": result_hash(rows), "rows": rows[:max_rows] if max_rows else None}
        except sqlite3.OperationalError as e:
            st = "timeout" if "interrupt" in str(e).lower() else "error"
            res = {"status": st, "exec_s": round(time.time() - t, 4), "error": str(e)[:300]}
        except Exception as e:
            res = {"status": "error", "exec_s": round(time.time() - t, 4), "error": f"{type(e).__name__}: {str(e)[:280]}"}
        with self.lock:
            self.cache[key] = res
        return res

    def run_many(self, jobs):
        """jobs: list of (path, sql). Threads are fine: sqlite3 releases the GIL while a query runs."""
        if not jobs:
            return []
        order = sorted(range(len(jobs)), key=lambda i: jobs[i][0])  # same database together: few open connections
        out = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for i, res in zip(order, ex.map(lambda i: self.run(*jobs[i]), order, chunksize=8)):
                out[i] = res
        return out
