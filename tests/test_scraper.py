"""Tests for src/scraper.py

The Wikipedia API is fully mocked — no network calls are made.
"""
from unittest.mock import MagicMock, patch
import pytest

from src.scraper import get_valid_links, resolve_redirect


# ---------------------------------------------------------------------------
# Helpers — build fake page objects
# ---------------------------------------------------------------------------

def _make_page(exists=True, title="Test Page", links=None):
    page = MagicMock()
    page.exists.return_value = exists
    page.title = title
    page.links = {k: MagicMock() for k in (links or [])}
    return page


def _make_wiki(page):
    wiki = MagicMock()
    wiki.page.return_value = page
    return wiki


# ---------------------------------------------------------------------------
# get_valid_links
# ---------------------------------------------------------------------------

class TestGetValidLinks:
    def test_returns_empty_list_for_nonexistent_page(self):
        page = _make_page(exists=False)
        assert get_valid_links(page) == []

    def test_filters_out_namespace_links(self):
        page = _make_page(links=[
            "Normal Article",
            "Category:Science",
            "File:Image.png",
            "Wikipedia:About",
            "Template:Infobox",
            "Another Article",
        ])
        result = get_valid_links(page)
        assert "Normal Article"  in result
        assert "Another Article" in result
        assert "Category:Science"    not in result
        assert "File:Image.png"      not in result
        assert "Wikipedia:About"     not in result
        assert "Template:Infobox"    not in result

    def test_returns_all_plain_links(self):
        page = _make_page(links=["Physics", "Chemistry", "Biology"])
        result = get_valid_links(page)
        assert set(result) == {"Physics", "Chemistry", "Biology"}

    def test_returns_empty_list_for_page_with_no_links(self):
        page = _make_page(links=[])
        assert get_valid_links(page) == []

    def test_returns_empty_list_on_api_exception(self):
        page = MagicMock()
        page.exists.return_value = True
        page.title = "Broken Page"
        type(page).links = property(lambda self: (_ for _ in ()).throw(RuntimeError("API error")))
        result = get_valid_links(page)
        assert result == []


# ---------------------------------------------------------------------------
# resolve_redirect
# ---------------------------------------------------------------------------

class TestResolveRedirect:
    def test_returns_canonical_title_when_page_exists(self):
        page = _make_page(exists=True, title="Canonical Title")
        wiki = _make_wiki(page)
        assert resolve_redirect(wiki, "canonical title") == "Canonical Title"

    def test_returns_original_title_when_page_does_not_exist(self):
        page = _make_page(exists=False, title="")
        wiki = _make_wiki(page)
        assert resolve_redirect(wiki, "NonExistentPage") == "NonExistentPage"
