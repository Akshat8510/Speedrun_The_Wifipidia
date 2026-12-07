"""Tests for src/database.py

Each test uses an isolated in-memory or temp-file SQLite database so the
real history.db on disk is never touched.
"""
import sqlite3
import json
import os
import tempfile
import pytest

import src.database as db_module


# ---------------------------------------------------------------------------
# Fixture: redirect DB_NAME to a temporary file for each test
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Point db_module.DB_NAME at a fresh temporary file for every test."""
    temp_db = str(tmp_path / "test_history.db")
    monkeypatch.setattr(db_module, "DB_NAME", temp_db)
    yield temp_db


# ---------------------------------------------------------------------------
# init_db
# ---------------------------------------------------------------------------

class TestInitDb:
    def test_creates_runs_table(self, isolated_db):
        db_module.init_db()
        conn = sqlite3.connect(isolated_db)
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='runs'")
        assert c.fetchone() is not None
        conn.close()

    def test_creates_index(self, isolated_db):
        db_module.init_db()
        conn = sqlite3.connect(isolated_db)
        c = conn.cursor()
        c.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_runs_start_target'"
        )
        assert c.fetchone() is not None
        conn.close()

    def test_idempotent_on_existing_database(self, isolated_db):
        db_module.init_db()
        # Calling init_db a second time must not raise or destroy data.
        db_module.save_run("A", "B", ["A", "X", "B"])
        db_module.init_db()
        assert db_module.check_memory("A", "B") == ["A", "X", "B"]


# ---------------------------------------------------------------------------
# save_run + check_memory
# ---------------------------------------------------------------------------

class TestSaveAndCheckMemory:
    def test_saved_path_is_retrievable(self, isolated_db):
        db_module.init_db()
        path = ["SpongeBob SquarePants", "Animation", "Nuclear Power"]
        db_module.save_run("SpongeBob SquarePants", "Nuclear Power", path)
        result = db_module.check_memory("SpongeBob SquarePants", "Nuclear Power")
        assert result == path

    def test_check_memory_returns_none_for_unknown_pair(self, isolated_db):
        db_module.init_db()
        assert db_module.check_memory("Start", "Target") is None

    def test_duplicate_save_does_not_create_second_row(self, isolated_db):
        db_module.init_db()
        path = ["A", "B", "C"]
        db_module.save_run("A", "C", path)
        db_module.save_run("A", "C", path)  # second call — must be ignored
        conn = sqlite3.connect(isolated_db)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM runs WHERE start_page='A' AND target_page='C'")
        count = c.fetchone()[0]
        conn.close()
        assert count == 1

    def test_clicks_stored_correctly(self, isolated_db):
        db_module.init_db()
        path = ["Start", "Middle", "End"]
        db_module.save_run("Start", "End", path)
        conn = sqlite3.connect(isolated_db)
        c = conn.cursor()
        c.execute("SELECT clicks FROM runs WHERE start_page='Start' AND target_page='End'")
        clicks = c.fetchone()[0]
        conn.close()
        # clicks = len(path) - 1 = 2
        assert clicks == 2

    def test_multiple_different_pairs_stored_independently(self, isolated_db):
        db_module.init_db()
        db_module.save_run("A", "B", ["A", "B"])
        db_module.save_run("X", "Y", ["X", "M", "Y"])
        assert db_module.check_memory("A", "B") == ["A", "B"]
        assert db_module.check_memory("X", "Y") == ["X", "M", "Y"]

    def test_path_survives_json_round_trip(self, isolated_db):
        db_module.init_db()
        # Titles with special characters / spaces
        path = ["Achyuta Samanta", "KIIT University", "Odisha", "India"]
        db_module.save_run(path[0], path[-1], path)
        assert db_module.check_memory(path[0], path[-1]) == path
