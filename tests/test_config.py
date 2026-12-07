"""Tests for search configuration constants in app.py.

These tests ensure the named constants exist, have the expected types, and
sit within sensible bounds.  They do not start Streamlit.
"""
import importlib
import types
import pytest


def _load_app_constants():
    """Import app.py as a module without executing any Streamlit UI code.

    Strategy:
    - Replace the `streamlit` module with a minimal stub.
    - `st.button` returns False so the entire execution block is skipped.
    - `st.columns` returns a two-element list so the unpacking succeeds.
    - `st.cache_resource` acts as a plain pass-through decorator.
    - All heavy src.* modules are replaced with MagicMocks so torch and
      wikipedia-api are never imported.
    """
    import sys
    import importlib
    from unittest.mock import MagicMock

    st_stub = MagicMock()
    st_stub.cache_resource = lambda f: f          # decorator: return function unchanged
    st_stub.columns.return_value = [MagicMock(), MagicMock()]  # unpack col1, col2
    st_stub.button.return_value = False           # execution block is never entered

    db_stub      = MagicMock()
    scraper_stub = MagicMock()
    ai_stub      = MagicMock()
    vis_stub     = MagicMock()

    # Provide a src package stub so "from src import ..." works
    src_stub = MagicMock()
    src_stub.database  = db_stub
    src_stub.scraper   = scraper_stub
    src_stub.ai_logic  = ai_stub
    src_stub.visualizer = vis_stub

    overrides = {
        "streamlit":             st_stub,
        "streamlit.components":  MagicMock(),
        "streamlit.components.v1": MagicMock(),
        "src":                   src_stub,
        "src.database":          db_stub,
        "src.scraper":           scraper_stub,
        "src.ai_logic":          ai_stub,
        "src.visualizer":        vis_stub,
    }

    # Remove a cached "app" module from previous test runs
    sys.modules.pop("app", None)

    old = {k: sys.modules.pop(k, None) for k in overrides}
    sys.modules.update(overrides)
    try:
        app = importlib.import_module("app")
    finally:
        # Restore the original module state
        for k in overrides:
            sys.modules.pop(k, None)
        for k, v in old.items():
            if v is not None:
                sys.modules[k] = v
    return app


@pytest.fixture(scope="module")
def app():
    return _load_app_constants()


class TestSearchConstants:
    def test_beam_width_exists(self, app):
        assert hasattr(app, "BEAM_WIDTH")

    def test_max_steps_exists(self, app):
        assert hasattr(app, "MAX_STEPS")

    def test_max_links_exists(self, app):
        assert hasattr(app, "MAX_LINKS")

    def test_beam_width_is_int(self, app):
        assert isinstance(app.BEAM_WIDTH, int)

    def test_max_steps_is_int(self, app):
        assert isinstance(app.MAX_STEPS, int)

    def test_max_links_is_int(self, app):
        assert isinstance(app.MAX_LINKS, int)

    def test_beam_width_default_value(self, app):
        assert app.BEAM_WIDTH == 3

    def test_max_steps_default_value(self, app):
        assert app.MAX_STEPS == 50

    def test_max_links_default_value(self, app):
        assert app.MAX_LINKS == 100

    def test_beam_width_is_positive(self, app):
        assert app.BEAM_WIDTH > 0

    def test_max_steps_is_positive(self, app):
        assert app.MAX_STEPS > 0

    def test_max_links_is_positive(self, app):
        assert app.MAX_LINKS > 0
