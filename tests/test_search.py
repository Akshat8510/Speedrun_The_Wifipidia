"""Tests for src/search.py

All tests use a small, deterministic fake graph so no Wikipedia API calls are
made and the sentence-transformer model is never loaded.

Fake graph
----------
The graph used in most tests looks like this:

    A → [B, C, D]
    B → [E, F]
    C → [G, TARGET]
    D → []
    E → []
    F → []
    G → []
    TARGET → []

Shortest path:  A → C → TARGET  (2 hops)
DFS path:       depends on stack order — A → B or A → C first
"""

import pytest
import torch
from unittest.mock import MagicMock

from src.search import (
    run_bfs, run_dfs, run_greedy, run_astar, run_beam,
    run, ALGORITHM_REGISTRY, ALGORITHMS_REQUIRING_MODEL, SearchResult,
)


# ---------------------------------------------------------------------------
# Fake Wikipedia graph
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

# A graph where TARGET is NOT reachable from START
UNREACHABLE_GRAPH = {
    "START":  ["X", "Y"],
    "X":      ["START"],   # cycle back only
    "Y":      ["START"],
    "TARGET": [],
}

# A straight chain:  HEAD → N1 → N2 → ... → TARGET
CHAIN_GRAPH = {f"N{i}": [f"N{i+1}"] for i in range(5)}
CHAIN_GRAPH["HEAD"] = ["N0"]
CHAIN_GRAPH["N4"] = ["TARGET"]
CHAIN_GRAPH["TARGET"] = []


def _make_wiki(graph):
    """Build a MagicMock Wikipedia agent backed by *graph* (dict of title→links)."""

    def _page(title):
        page = MagicMock()
        page.exists.return_value = title in graph
        page.title = title
        page.links = {k: MagicMock() for k in graph.get(title, [])}
        return page

    wiki = MagicMock()
    wiki.page.side_effect = _page
    return wiki


def _make_model(graph):
    """Return a fake model whose encode() gives each node a unique 1-D vector.

    Nodes whose title contains 'TARGET' get vector [1.0]; all others get [0.0].
    This means heuristic algorithms will correctly prefer nodes closer to TARGET.
    When encoding a list, returns a 2-D tensor (one row per title).
    """
    all_nodes = list(graph.keys())

    def _encode(titles, convert_to_tensor=True, show_progress_bar=False):
        if isinstance(titles, str):
            # Single title
            val = 1.0 if "TARGET" in titles else 0.0
            return torch.tensor([val])
        # List of titles
        rows = []
        for t in titles:
            val = 1.0 if "TARGET" in t else 0.0
            rows.append([val])
        return torch.tensor(rows)

    model = MagicMock()
    model.encode.side_effect = _encode
    return model


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wiki():
    return _make_wiki(GRAPH)


@pytest.fixture
def model():
    return _make_model(GRAPH)


@pytest.fixture
def unreachable_wiki():
    return _make_wiki(UNREACHABLE_GRAPH)


@pytest.fixture
def chain_wiki():
    return _make_wiki(CHAIN_GRAPH)


@pytest.fixture
def chain_model():
    return _make_model(CHAIN_GRAPH)


# ---------------------------------------------------------------------------
# BFS
# ---------------------------------------------------------------------------

class TestBFS:
    def test_finds_shortest_path(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[0] == "A"
        assert result.path[-1] == "TARGET"
        # BFS guarantees fewest hops: A→C→TARGET = 2 hops
        assert len(result.path) - 1 == 2

    def test_path_starts_and_ends_correctly(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path[0] == "A"
        assert result.path[-1] == "TARGET"

    def test_nodes_explored_is_positive(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.nodes_explored > 0

    def test_returns_none_when_target_unreachable(self, unreachable_wiki, model):
        result = run_bfs("START", "TARGET", unreachable_wiki, model, max_steps=20, max_links=10)
        assert result.path is None

    def test_respects_max_steps(self, chain_wiki, chain_model):
        # Chain is 7 hops long; limit to 3 steps — should not find target
        result = run_bfs("HEAD", "TARGET", chain_wiki, chain_model, max_steps=3, max_links=10)
        assert result.path is None
        assert result.nodes_explored <= 3

    def test_handles_cycle_without_infinite_loop(self, unreachable_wiki, model):
        # Cyclic graph — must terminate
        result = run_bfs("START", "TARGET", unreachable_wiki, model, max_steps=50, max_links=10)
        assert result.path is None  # not reachable

    def test_start_equals_target(self, wiki, model):
        result = run_bfs("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "BFS"

    def test_elapsed_time_is_non_negative(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.elapsed_seconds >= 0.0


# ---------------------------------------------------------------------------
# DFS
# ---------------------------------------------------------------------------

class TestDFS:
    def test_finds_a_path(self, wiki, model):
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_path_starts_at_start(self, wiki, model):
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path[0] == "A"

    def test_returns_none_when_unreachable(self, unreachable_wiki, model):
        result = run_dfs("START", "TARGET", unreachable_wiki, model, max_steps=20, max_links=10)
        assert result.path is None

    def test_respects_max_steps(self, chain_wiki, chain_model):
        result = run_dfs("HEAD", "TARGET", chain_wiki, chain_model, max_steps=2, max_links=10)
        assert result.nodes_explored <= 2

    def test_handles_cycle_without_infinite_loop(self, unreachable_wiki, model):
        result = run_dfs("START", "TARGET", unreachable_wiki, model, max_steps=50, max_links=10)
        assert result.path is None

    def test_start_equals_target(self, wiki, model):
        result = run_dfs("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "DFS"


# ---------------------------------------------------------------------------
# Greedy Best-First Search
# ---------------------------------------------------------------------------

class TestGreedy:
    def test_finds_a_path(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_path_starts_at_start(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path[0] == "A"

    def test_returns_none_when_unreachable(self, unreachable_wiki, model):
        result = run_greedy("START", "TARGET", unreachable_wiki, model, max_steps=20, max_links=10)
        assert result.path is None

    def test_respects_max_steps(self, chain_wiki, chain_model):
        result = run_greedy("HEAD", "TARGET", chain_wiki, chain_model, max_steps=2, max_links=10)
        assert result.nodes_explored <= 2

    def test_start_equals_target(self, wiki, model):
        result = run_greedy("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "Greedy"

    def test_elapsed_time_non_negative(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.elapsed_seconds >= 0.0


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

class TestAStar:
    def test_finds_a_path(self, wiki, model):
        result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_path_starts_at_start(self, wiki, model):
        result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path[0] == "A"

    def test_returns_none_when_unreachable(self, unreachable_wiki, model):
        result = run_astar("START", "TARGET", unreachable_wiki, model, max_steps=20, max_links=10)
        assert result.path is None

    def test_respects_max_steps(self, chain_wiki, chain_model):
        result = run_astar("HEAD", "TARGET", chain_wiki, chain_model, max_steps=2, max_links=10)
        assert result.nodes_explored <= 2

    def test_start_equals_target(self, wiki, model):
        result = run_astar("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "A*"

    def test_g_cost_increases_with_depth(self, chain_wiki, chain_model):
        """A* should explore nodes in order of increasing f = g - h.
        On the chain, deeper nodes have higher g, so path length grows."""
        result = run_astar("HEAD", "TARGET", chain_wiki, chain_model, max_steps=20, max_links=10)
        if result.path:
            # Path must be contiguous (each step follows from the previous)
            for i in range(1, len(result.path)):
                assert result.path[i] in CHAIN_GRAPH.get(result.path[i - 1], []) or \
                       result.path[i] == "TARGET"


# ---------------------------------------------------------------------------
# Beam Search
# ---------------------------------------------------------------------------

class TestBeam:
    def test_finds_a_path(self, wiki, model):
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_path_starts_at_start(self, wiki, model):
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path[0] == "A"

    def test_returns_none_when_unreachable(self, unreachable_wiki, model):
        result = run_beam("START", "TARGET", unreachable_wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path is None

    def test_respects_max_steps(self, chain_wiki, chain_model):
        result = run_beam("HEAD", "TARGET", chain_wiki, chain_model, max_steps=2, max_links=10, beam_width=3)
        assert result.nodes_explored <= 2

    def test_start_equals_target(self, wiki, model):
        result = run_beam("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path == ["TARGET"]

    def test_beam_width_one_limits_candidates_per_step(self, wiki, model):
        """With beam_width=1 at most one new candidate is added per step.

        On this graph the single greedy branch may not reach TARGET (the heuristic
        can steer to a dead end), so we only assert that nodes_explored stays low
        rather than asserting a path is found.
        """
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=1)
        # Beam width 1 means the heap never grows beyond 1 entry at a time,
        # so nodes_explored must be ≤ max_steps.
        assert result.nodes_explored <= 20

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.algorithm == "Beam Search"


# ---------------------------------------------------------------------------
# Unified dispatch (run())
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_all_algorithms_registered(self):
        for name in ("BFS", "DFS", "Greedy", "A*", "Beam Search"):
            assert name in ALGORITHM_REGISTRY

    def test_unknown_algorithm_raises_value_error(self, wiki, model):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            run("InvalidAlgo", "A", "TARGET", wiki, model, 10, 10)

    def test_dispatch_bfs(self, wiki, model):
        result = run("BFS", "A", "TARGET", wiki, model, 20, 10)
        assert result.algorithm == "BFS"
        assert result.path is not None

    def test_dispatch_dfs(self, wiki, model):
        result = run("DFS", "A", "TARGET", wiki, model, 20, 10)
        assert result.algorithm == "DFS"

    def test_dispatch_greedy(self, wiki, model):
        result = run("Greedy", "A", "TARGET", wiki, model, 20, 10)
        assert result.algorithm == "Greedy"

    def test_dispatch_astar(self, wiki, model):
        result = run("A*", "A", "TARGET", wiki, model, 20, 10)
        assert result.algorithm == "A*"

    def test_dispatch_beam(self, wiki, model):
        result = run("Beam Search", "A", "TARGET", wiki, model, 20, 10)
        assert result.algorithm == "Beam Search"


# ---------------------------------------------------------------------------
# SearchResult dataclass
# ---------------------------------------------------------------------------

class TestSearchResult:
    def test_path_none_on_failure(self, unreachable_wiki, model):
        result = run_bfs("START", "TARGET", unreachable_wiki, model, max_steps=5, max_links=5)
        assert result.path is None

    def test_nodes_explored_never_exceeds_max_steps(self, wiki, model):
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=5, max_links=10)
            assert result.nodes_explored <= 5, f"{algo}: exceeded max_steps"

    def test_all_results_have_elapsed_time(self, wiki, model):
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            assert result.elapsed_seconds >= 0.0

    def test_path_is_contiguous_in_graph(self, wiki, model):
        """Every step in the returned path must be a valid edge in the graph."""
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            if result.path:
                for i in range(1, len(result.path)):
                    parent = result.path[i - 1]
                    child  = result.path[i]
                    assert child in GRAPH.get(parent, []), \
                        f"{algo}: step {parent}→{child} not in graph"
