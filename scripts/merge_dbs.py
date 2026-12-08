"""Merge results databases written by parallel runs into one.

Usage: python scripts/merge_dbs.py results/pushback.db results/m3/*.db

Copies every cached response, trial and run link from each source into the target. A
response already in the target is kept (same request hash means same request); a trial
row is replaced by the source's (same run, problem and condition).
"""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from storage.store import Store  # noqa: E402  creates the tables in a new target


def merge(target: str, sources: list) -> None:
    Store(target)  # make sure the target has the current schema
    conn = sqlite3.connect(target)
    for source in sources:
        conn.execute("ATTACH DATABASE ? AS src", (source,))
        counts = {}
        for table, verb in (("responses", "INSERT OR IGNORE"), ("trials", "INSERT OR REPLACE"),
                            ("run_requests", "INSERT OR IGNORE")):
            columns = [row[1] for row in conn.execute(f"PRAGMA main.table_info({table})")]
            names = ", ".join(columns)
            before = conn.total_changes
            conn.execute(f"{verb} INTO main.{table} ({names}) SELECT {names} FROM src.{table}")
            counts[table] = conn.total_changes - before
        conn.commit()
        conn.execute("DETACH DATABASE src")
        print(f"{source}: " + ", ".join(f"{n} {t}" for t, n in counts.items()))
    conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    merge(sys.argv[1], sys.argv[2:])
