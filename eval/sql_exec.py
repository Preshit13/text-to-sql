"""Run SQL on a SQLite file without being able to hurt it (read-only, with a timeout)."""
import sqlite3
import time


def execute_sql(db_path, sql, timeout=5.0, max_rows=None):
    """Run one query. Returns (rows, None) if it worked, and (None, error message) if it
    failed or ran past `timeout` seconds."""
    conn = None
    try:
        # open read-only so a bad generated query can't change the db
        conn = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        start = time.time()

        def too_slow():
            # sqlite calls this every 10000 steps, returning 1 aborts the query
            return 1 if time.time() - start > timeout else 0

        conn.set_progress_handler(too_slow, 10000)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(max_rows) if max_rows else cur.fetchall()
        return rows, None
    except Exception as e:
        msg = str(e)
        if "interrupted" in msg:
            msg = "timeout after %s seconds" % timeout
        return None, msg
    finally:
        if conn is not None:
            conn.close()


def same_result(pred_rows, gold_rows):
    """Compared as sets, so row order doesn't matter. The BIRD script does it the same way."""
    return set(pred_rows) == set(gold_rows)
