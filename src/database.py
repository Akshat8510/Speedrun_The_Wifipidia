# src/database.py
import sqlite3
import json

DB_NAME = "history.db"


def init_db():
    """Create the runs table and its lookup index if they do not already exist.

    Safe to call on an existing database — both CREATE statements use
    IF NOT EXISTS, so no data is lost and no schema migration is required.
    """
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        '''CREATE TABLE IF NOT EXISTS runs
           (start_page TEXT, target_page TEXT, path_json TEXT, clicks INTEGER)'''
    )
    # Index makes (start_page, target_page) lookups fast even with many rows.
    c.execute(
        '''CREATE INDEX IF NOT EXISTS idx_runs_start_target
           ON runs (start_page, target_page)'''
    )
    conn.commit()
    conn.close()


def save_run(start, target, path):
    """Persist a successful run if it has not been stored before."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        "SELECT 1 FROM runs WHERE start_page=? AND target_page=?",
        (start, target),
    )
    if not c.fetchone():
        c.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?)",
            (start, target, json.dumps(path), len(path) - 1),
        )
        conn.commit()
    conn.close()


def check_memory(start, target):
    """Return the stored path list for (start, target), or None if unknown."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        "SELECT path_json FROM runs WHERE start_page=? AND target_page=?",
        (start, target),
    )
    result = c.fetchone()
    conn.close()
    if result:
        return json.loads(result[0])
    return None
