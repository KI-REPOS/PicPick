from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterator


def create_connection(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.row_factory = sqlite3.Row
    return conn


def get_read_connection(db_path: str | Path) -> sqlite3.Connection:
    return create_connection(db_path)


__all__ = ["create_connection", "get_read_connection"]
