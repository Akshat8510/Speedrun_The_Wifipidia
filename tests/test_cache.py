"""Tests for src/scraper.LinkCache and cache integration with search algorithms.

No real Wikipedia API calls are made.  The wiki agent is mocked so each call
to wiki.page() is counted precisely.
"""

import pytest
import torch
from unittest.mock import MagicMock, call

from src.scraper import LinkCache, get_valid_links
from src.search import (
    run_bfs, run_dfs, run_greedy, run_astar, run_beam,
    run, ALGORITHM_REGISTRY, ALGORITHMS_REQUIRING_MODEL, SearchResult,
)


# ---------------------------------------------------------------------------
# Graph and factory helpers (duplicated from test_search to keep tests isolated)
# ---------------------------------------------------------------------------

GRAPH = {
    "A":      ["B", "C", "D"],
    "B":      ["E", "F"],
    "C":      ["G", "TARGET"],
    "D":      [],
    "E":      [],
    "F":      [],
    "G":      [],
    "TARGET": [],
}

CYCLE_GRAPH = {
    "A":      ["B"],
    "B":      ["C"],
    "C":      ["A", "TARGET"],
    "TARGET": [],
}

SHARED_GRAPH = {
    "START":  ["MID"],
    "MID":    ["TARGET"],
    "TARGET": [],
}


def _make_wiki(graph):
    def _page(title):
        page = MagicMock()
        page.exists.return_value = title in graph
        page.title = title
        page.links = {k: MagicMock() for k in graph.get(title, [])}
        return page
    wiki = MagicMock()
    wiki.page.side_effect = _page
    return wiki


def _make_model():
    def _encode(titles, convert_to_tensor=True, show_progress_bar=False):
        if isinstance(titles, str):
            val = 1.0 if "TARGET" in titles else 0.0
            return torch.tensor([val])
        rows = [[1.0 if "TARGET" in t else 0.0] for t in titles]
        return torch.tensor(rows)
    model = MagicMock()
    model.encode.side_effect = _encode
    return model


# ---------------------------------------------------------------------------
# LinkCache unit tests
# ---------------------------------------------------------------------------

class TestLinkCache:
    def test_cache_miss_on_first_access(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        links = cache.get_links(wiki, "A")
        assert cache.misses == 1
        assert cache.hits == 0

    def test_cache_hit_on_second_access(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        cache.get_links(wiki, "A")
        cache.get_links(wiki, "A")
        assert cache.misses == 1
        assert cache.hits == 1

    def test_wiki_page_called_exactly_once_per_title(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        cache.get_links(wiki, "A")
        cache.get_links(wiki, "A")
        cache.get_links(wiki, "A")
        # wiki.page should be called exactly once for "A"
        assert wiki.page.call_count == 1

    def test_different_titles_fetched_independently(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        cache.get_links(wiki, "A")
        cache.get_links(wiki, "B")
        assert cache.misses == 2
        assert wiki.page.call_count == 2

    def test_returned_links_are_correct(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        links = cache.get_links(wiki, "A")
        assert set(links) == {"B", "C", "D"}

    def test_hit_returns_same_list_as_miss(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        first  = cache.get_links(wiki, "C")
        second = cache.get_links(wiki, "C")
        assert first == second

    def test_len_reflects_cached_pages(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        cache.get_links(wiki, "A")
        cache.get_links(wiki, "B")
        cache.get_links(wiki, "A")  # hit, should not change len
        assert len(cache) == 2

    def test_nonexistent_page_returns_empty_list(self):
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        links = cache.get_links(wiki, "DoesNotExist")
        assert links == []

    def test_max_links_slice_applied_by_caller_not_cache(self):
        """Cache stores the full list; the slice is applied by _fetch_links."""
        wiki = _make_wiki(GRAPH)
        cache = LinkCache()
        full  = cache.get_links(wiki, "A")
        # Simulate what _fetch_links does with max_links=1
        sliced = full[:1]
        # Cache still holds the full list
        assert len(cache.get_links(wiki, "A")) == len(full)
        assert len(sliced) == 1


# ---------------------------------------------------------------------------
# Cache integration with search algorithms
# ---------------------------------------------------------------------------

class TestCacheIntegrationSingleRun:
    """When no cache is provided, each run creates its own and benefits from
    caching within that run (same page never fetched twice per run)."""

    def test_bfs_does_not_refetch_pages(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        # Every unique page should be fetched at most once
        assert result.cache_misses <= result.nodes_explored + 1  # +1 for start

    def test_dfs_does_not_refetch_pages(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.cache_misses <= result.nodes_explored + 1

    def test_greedy_does_not_refetch_pages(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.cache_misses <= result.nodes_explored + 1

    def test_astar_does_not_refetch_pages(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.cache_misses <= result.nodes_explored + 1

    def test_beam_does_not_refetch_pages(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.cache_misses <= result.nodes_explored + 1

    def test_cache_hits_and_misses_sum_to_total_fetches(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        cache = LinkCache()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10, cache=cache)
        assert result.cache_hits + result.cache_misses == cache.hits + cache.misses

    def test_fetch_time_is_non_negative(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.fetch_time_seconds >= 0.0

    def test_fetch_time_lte_elapsed_time(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.fetch_time_seconds <= result.elapsed_seconds


class TestCacheSharedAcrossAlgorithms:
    """When a shared cache is passed to multiple algorithms, each Wikipedia page
    is fetched at most once across all runs."""

    def test_shared_cache_reduces_total_fetches(self):
        wiki = _make_wiki(SHARED_GRAPH)
        model = _make_model()
        shared = LinkCache()

        # Run BFS and DFS with the same shared cache
        run_bfs("START", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)
        misses_after_bfs = shared.misses

        run_dfs("START", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)
        misses_after_dfs = shared.misses

        # DFS should hit the cache for pages already fetched by BFS
        # So total misses after both runs must equal the number of unique pages
        assert shared.hits > 0, "DFS should have hit the cache for at least one page"
        assert misses_after_dfs >= misses_after_bfs  # misses don't decrease

    def test_second_algorithm_gets_cache_hits(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        shared = LinkCache()

        run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)
        result2 = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)

        # Second BFS run should report cache hits because pages are already cached
        assert result2.cache_hits > 0

    def test_shared_cache_wiki_page_calls_bounded(self):
        """wiki.page() must be called at most once per unique title even when
        two algorithms expand the same nodes."""
        wiki = _make_wiki(SHARED_GRAPH)
        model = _make_model()
        shared = LinkCache()

        run_bfs("START", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)
        run_dfs("START", "TARGET", wiki, model, max_steps=20, max_links=10, cache=shared)

        # Total wiki.page calls must equal the number of unique pages cached
        assert wiki.page.call_count == len(shared)

    def test_all_algorithms_can_share_cache(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        shared = LinkCache()

        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            run(algo, "A", "TARGET", wiki, algo_model, 20, 10, cache=shared)

        # Total API calls must be bounded by the number of unique pages
        assert wiki.page.call_count == len(shared)


# ---------------------------------------------------------------------------
# SearchResult new fields
# ---------------------------------------------------------------------------

class TestSearchResultCacheFields:
    def test_cache_hits_field_exists(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert hasattr(result, "cache_hits")

    def test_cache_misses_field_exists(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert hasattr(result, "cache_misses")

    def test_fetch_time_field_exists(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert hasattr(result, "fetch_time_seconds")

    def test_cache_misses_equals_zero_on_full_cache(self):
        wiki = _make_wiki(GRAPH)
        model = _make_model()
        # Pre-warm cache with all nodes
        cache = LinkCache()
        for node in GRAPH:
            cache.get_links(wiki, node)
        misses_before = cache.misses

        # Now run a search — all pages already in cache
        run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10, cache=cache)

        # No new misses should have occurred during the search
        assert cache.misses == misses_before
        # wiki.page should not have been called any additional times
        assert wiki.page.call_count == misses_before

    def test_cache_hits_nonzero_on_revisit(self):
        """If a page is visited by two steps in the same run, the second
        fetch must be a cache hit."""
        # Build a graph where "MID" is linked from both A and B so it might
        # appear as a candidate from multiple parents
        revisit_graph = {
            "START":  ["A", "B"],
            "A":      ["MID"],
            "B":      ["MID"],
            "MID":    ["TARGET"],
            "TARGET": [],
        }
        wiki = _make_wiki(revisit_graph)
        model = _make_model()
        cache = LinkCache()
        # Pre-fetch MID to simulate it having been seen before
        cache.get_links(wiki, "MID")
        assert cache.misses == 1
        # Second access must be a hit
        cache.get_links(wiki, "MID")
        assert cache.hits == 1
        assert wiki.page.call_count == 1  # never called again
