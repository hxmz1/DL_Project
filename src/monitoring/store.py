"""Request journal (SQLite). Only derived numbers are kept, never the CV text or a name."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

ALLOWED = ("request_id", "features", "projection", "prediction", "confidence", "missing_text",
           "missing_tabular", "unseen_rate")


class RequestStore:
    def __init__(self, path: str | Path, retention_days: float = 30):
        self.retention = retention_days * 86400
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, time REAL, "
                            "record TEXT, label INTEGER)")

    def add(self, record: dict) -> None:
        extra = sorted(set(record) - set(ALLOWED))
        if extra:
            raise ValueError(f"Fields not allowed in the journal: {', '.join(extra)}")
        with self.lock, self.db:
            self.db.execute("INSERT INTO requests VALUES (?, ?, ?, NULL)",
                            (record["request_id"], time.time(), json.dumps(record)))

    def label(self, request_id: str, label: int) -> bool:
        with self.lock, self.db:
            return self.db.execute("UPDATE requests SET label = ? WHERE id = ?", (label, request_id)).rowcount == 1

    def recent(self, count: int) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT record, label FROM requests ORDER BY time DESC, rowid DESC LIMIT ?",
                                   (count,)).fetchall()
        return [{**json.loads(record), "label": label} for record, label in reversed(rows)]

    def purge(self, now: float | None = None) -> int:
        limit = (now or time.time()) - self.retention
        with self.lock, self.db:
            return self.db.execute("DELETE FROM requests WHERE time < ?", (limit,)).rowcount
