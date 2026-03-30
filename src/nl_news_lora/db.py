from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            published_at TEXT,
            source_feed TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            label_json TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_label ON items(label_json)")
    conn.commit()


def insert_item(
    conn: sqlite3.Connection,
    *,
    url: str,
    title: str,
    summary: str,
    published_at: str | None,
    source_feed: str,
    fetched_at: str,
) -> bool:
    """Returns True if inserted, False if duplicate URL."""
    try:
        conn.execute(
            """
            INSERT INTO items (url, title, summary, published_at, source_feed, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (url, title, summary, published_at, source_feed, fetched_at),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        conn.rollback()
        return False


def update_label(conn: sqlite3.Connection, item_id: int, label_json: str) -> None:
    conn.execute("UPDATE items SET label_json = ? WHERE id = ?", (label_json, item_id))
    conn.commit()


def count_items(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) AS c FROM items").fetchone()
    return int(row["c"]) if row else 0


def fetch_unlabeled(conn: sqlite3.Connection, limit: int | None = None) -> list[sqlite3.Row]:
    q = "SELECT * FROM items WHERE label_json IS NULL ORDER BY id"
    params: tuple[Any, ...] = ()
    if limit is not None:
        q += " LIMIT ?"
        params = (int(limit),)
    return list(conn.execute(q, params))


def fetch_labeled(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT * FROM items WHERE label_json IS NOT NULL ORDER BY id"
        )
    )
