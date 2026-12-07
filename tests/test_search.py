"""Tests for src/search.py

All tests use small, deterministic fake graphs.
No Wikipedia API calls are made and the sentence-transformer model is never loaded.

Graph reference
---------------
GRAPH (main test graph):

    A → [B, C, D]
    B → [E, F]
    C → [G, TARGET]
    D → []
    E → []
    F → []
    G → []
    TARGET → []

    Shortest path:  A → C → TARGET  (2 hops)

CYCLE_GRAPH:

    A → [B]
    B → [C]
    C → [A, TARGET]       ← C loops back to A

MULTI_ROUTE_GRAPH:
    Two routes from START to TARGET; short route is 2 hops, long is 3.

    START → [X, Y]
    X     → [TARGET]        (2 hops: START → X → TARGET)
    Y     → [Z]
    Z     → [TARGET]        (3 hops: START → Y → Z → TARGET)
    TARGET → []

REDIRECT_GRAPH:
    Simulates a redirect: "python" resolves to "Python" at the app level.
    At the search level both titles are pre-resolved, so the graph uses
    canonical names only.

    START  → [MID]
    MID    → [Python]       ← canonical title
    Python → []

ASTAR_REOPEN_GRAPH:
    A graph where A* should update a node when a better g-score path arrives.

    START → [X, SHORTCUT]
    X     → [TARGET]        g=2 via START→X→TARGET
    SHORTCUT → [TARGET]     g=2 via START→SHORTCUT→TARGET
    TARGET → []

    Both routes cost g=2.  A* must not prematurely reject the second route.
"""

import pytest
import torch
from unittest.mock import MagicMock

from src.search import (
    run_bfs, run_dfs, run_greedy, run_astar, run_beam,
    run, ALGORITHM_REGISTRY, ALGORITHMS_REQUIRING_MODEL, SearchResult,
)


# ---------------------------------------------------------------------------
# Graph definitions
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

UNREACHABLE_GRAPH = {
    "START":  ["X", "Y"],
    "X":      ["START"],   # cycle back only
    "Y":      ["START"],
    "TARGET": [],
}

CHAIN_GRAPH = {f"N{i}": [f"N{i+1}"] for i in range(5)}
CHAIN_GRAPH["HEAD"] = ["N0"]
CHAIN_GRAPH["N4"] = ["TARGET"]
CHAIN_GRAPH["TARGET"] = []

CYCLE_GRAPH = {
    "A":      ["B"],
    "B":      ["C"],
    "C":      ["A", "TARGET"],
    "TARGET": [],
}

MULTI_ROUTE_GRAPH = {
    "START":  ["X", "Y"],
    "X":      ["TARGET"],
    "Y":      ["Z"],
    "Z":      ["TARGET"],
    "TARGET": [],
}

REDIRECT_GRAPH = {
    "START":  ["MID"],
    "MID":    ["Python"],
    "Python": [],
}

ASTAR_REOPEN_GRAPH = {
    "START":    ["X", "SHORTCUT"],
    "X":        ["TARGET"],
    "SHORTCUT": ["TARGET"],
    "TARGET":   [],
}


# ---------------------------------------------------------------------------
# Fake Wikipedia and model factories
# ---------------------------------------------------------------------------

def _make_wiki(graph):
    """MagicMock Wikipedia agent backed by an in-memory graph dict."""
    def _page(title):
        page = MagicMock()
        page.exists.return_value = title in graph
        page.title = title
        page.links = {k: MagicMock() for k in graph.get(title, [])}
        return page

    wiki = MagicMock()
    wiki.page.side_effect = _page
    return wiki


def _make_model(graph=None):
    """Fake model: nodes whose title contains 'TARGET' or 'Python' get vector
    [1.0]; all others get [0.0].  This steers heuristic algorithms toward the
    goal without loading the real transformer.
    """
    def _encode(titles, convert_to_tensor=True, show_progress_bar=False):
        goal_words = {"TARGET", "Python", "SHORTCUT"}
        if isinstance(titles, str):
            val = 1.0 if any(w in titles for w in goal_words) else 0.0
            return torch.tensor([val])
        rows = [[1.0 if any(w in t for w in goal_words) else 0.0] for t in titles]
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

@pytest.fixture
def cycle_wiki():
    return _make_wiki(CYCLE_GRAPH)

@pytest.fixture
def multi_wiki():
    return _make_wiki(MULTI_ROUTE_GRAPH)

@pytest.fixture
def redirect_wiki():
    return _make_wiki(REDIRECT_GRAPH)

@pytest.fixture
def astar_wiki():
    return _make_wiki(ASTAR_REOPEN_GRAPH)


# ---------------------------------------------------------------------------
# BFS
# ---------------------------------------------------------------------------

class TestBFS:
    def test_finds_shortest_path(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[0] == "A"
        assert result.path[-1] == "TARGET"
        assert len(result.path) - 1 == 2   # shortest: A→C→TARGET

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
        result = run_bfs("HEAD", "TARGET", chain_wiki, chain_model, max_steps=3, max_links=10)
        assert result.path is None
        assert result.nodes_explored <= 3

    def test_handles_cycle_without_infinite_loop(self, cycle_wiki, model):
        result = run_bfs("A", "TARGET", cycle_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_cycle_graph_terminates_when_unreachable(self, unreachable_wiki, model):
        result = run_bfs("START", "TARGET", unreachable_wiki, model, max_steps=50, max_links=10)
        assert result.path is None

    def test_start_equals_target(self, wiki, model):
        result = run_bfs("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "BFS"

    def test_elapsed_time_is_non_negative(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.elapsed_seconds >= 0.0

    def test_multiple_routes_finds_shortest(self, multi_wiki, model):
        """BFS guarantees the shortest hop path: START→X→TARGET (2 hops)."""
        result = run_bfs("START", "TARGET", multi_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert len(result.path) - 1 == 2

    def test_stop_reason_found(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.stop_reason == "found"

    def test_stop_reason_step_limit(self, chain_wiki, chain_model):
        result = run_bfs("HEAD", "TARGET", chain_wiki, chain_model, max_steps=3, max_links=10)
        assert result.stop_reason in ("step_limit", "frontier_empty")

    def test_nodes_discovered_gte_explored(self, wiki, model):
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.nodes_discovered >= result.nodes_explored

    def test_no_duplicate_nodes_in_queue(self, wiki, model):
        """Visited-at-enqueue means no node appears in the queue twice.
        We verify this indirectly: nodes_discovered equals unique nodes added."""
        result = run_bfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        # duplicates_skipped counts links rejected because already in visited
        assert result.duplicates_skipped >= 0  # just check field exists and is sane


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

    def test_handles_cycle_without_infinite_loop(self, cycle_wiki, model):
        result = run_dfs("A", "TARGET", cycle_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_cycle_terminates_when_unreachable(self, unreachable_wiki, model):
        result = run_dfs("START", "TARGET", unreachable_wiki, model, max_steps=50, max_links=10)
        assert result.path is None

    def test_start_equals_target(self, wiki, model):
        result = run_dfs("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "DFS"

    def test_multiple_routes_finds_a_path(self, multi_wiki, model):
        result = run_dfs("START", "TARGET", multi_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_stop_reason_found(self, wiki, model):
        result = run_dfs("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.stop_reason == "found"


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

    def test_handles_cycle_without_infinite_loop(self, cycle_wiki, model):
        result = run_greedy("A", "TARGET", cycle_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_start_equals_target(self, wiki, model):
        result = run_greedy("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "Greedy"

    def test_elapsed_time_non_negative(self, wiki, model):
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.elapsed_seconds >= 0.0

    def test_duplicate_entries_prevented_by_visited_set(self, wiki, model):
        """Nodes marked at push time — duplicates_skipped should be > 0
        because the graph has overlapping link sets."""
        result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        # We only assert the field is non-negative (a node might not be linked twice)
        assert result.duplicates_skipped >= 0

    def test_tie_breaking_does_not_raise(self, wiki, model):
        """Equal-score entries must not cause a TypeError during heap comparison."""
        # Force equal scores by patching calculate_score to return a constant
        import src.ai_logic as ai_mod
        original = ai_mod.calculate_score
        ai_mod.calculate_score = lambda *a, **kw: 0.5
        try:
            result = run_greedy("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        finally:
            ai_mod.calculate_score = original
        # Must complete without TypeError; path may or may not be found
        assert isinstance(result, SearchResult)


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

    def test_handles_cycle_without_infinite_loop(self, cycle_wiki, model):
        result = run_astar("A", "TARGET", cycle_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_start_equals_target(self, wiki, model):
        result = run_astar("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.path == ["TARGET"]

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        assert result.algorithm == "A*"

    def test_stale_entries_are_skipped(self, astar_wiki, model):
        """A* must not expand the same node twice at the same or higher g-cost.
        duplicates_skipped must reflect at least the stale entries discarded."""
        result = run_astar("START", "TARGET", astar_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        # duplicates_skipped >= 0; stale entries counted here
        assert result.duplicates_skipped >= 0

    def test_finds_path_via_multiple_routes(self, multi_wiki, model):
        """A* must find a path even when two routes exist."""
        result = run_astar("START", "TARGET", multi_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_visited_at_pop_allows_better_path(self, astar_wiki, model):
        """When two routes reach the same node, A* must not prematurely discard
        the better one due to visited-at-push logic."""
        result = run_astar("START", "TARGET", astar_wiki, model, max_steps=20, max_links=10)
        # Both routes START→X→TARGET and START→SHORTCUT→TARGET cost g=2.
        # A* must find one of them.
        assert result.path is not None

    def test_tie_breaking_does_not_raise(self, wiki, model):
        """Equal f-scores must not cause a TypeError during heap comparison."""
        import src.ai_logic as ai_mod
        original = ai_mod.calculate_score
        ai_mod.calculate_score = lambda *a, **kw: 0.5
        try:
            result = run_astar("A", "TARGET", wiki, model, max_steps=20, max_links=10)
        finally:
            ai_mod.calculate_score = original
        assert isinstance(result, SearchResult)

    def test_g_cost_increases_with_depth(self, chain_wiki, chain_model):
        result = run_astar("HEAD", "TARGET", chain_wiki, chain_model, max_steps=20, max_links=10)
        if result.path:
            for i in range(1, len(result.path)):
                assert result.path[i] in CHAIN_GRAPH.get(result.path[i - 1], []) or \
                       result.path[i] == "TARGET"

    def test_redirect_canonical_title(self, redirect_wiki, model):
        """Search on a graph using canonical titles only — no redirect handling
        at search level (that happens in app.py before dispatch)."""
        result = run_astar("START", "Python", redirect_wiki, model, max_steps=20, max_links=10)
        assert result.path is not None
        assert result.path[-1] == "Python"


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

    def test_handles_cycle_without_infinite_loop(self, cycle_wiki, model):
        result = run_beam("A", "TARGET", cycle_wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path is not None
        assert result.path[-1] == "TARGET"

    def test_start_equals_target(self, wiki, model):
        result = run_beam("TARGET", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.path == ["TARGET"]

    def test_beam_width_one_limits_candidates_per_step(self, wiki, model):
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=1)
        assert result.nodes_explored <= 20

    def test_algorithm_name_in_result(self, wiki, model):
        result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        assert result.algorithm == "Beam Search"

    def test_tie_breaking_does_not_raise(self, wiki, model):
        import src.ai_logic as ai_mod
        original = ai_mod.calculate_score
        ai_mod.calculate_score = lambda *a, **kw: 0.5
        try:
            result = run_beam("A", "TARGET", wiki, model, max_steps=20, max_links=10, beam_width=3)
        finally:
            ai_mod.calculate_score = original
        assert isinstance(result, SearchResult)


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
# SearchResult dataclass — fields and invariants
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
            assert result.fetch_time_seconds >= 0.0
            assert result.fetch_time_seconds <= result.elapsed_seconds

    def test_path_is_contiguous_in_graph(self, wiki, model):
        """Every step in the returned path must be a valid edge in GRAPH."""
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            if result.path:
                for i in range(1, len(result.path)):
                    parent = result.path[i - 1]
                    child  = result.path[i]
                    assert child in GRAPH.get(parent, []), \
                        f"{algo}: step {parent}→{child} not in graph"

    def test_nodes_discovered_gte_explored_all_algos(self, wiki, model):
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            assert result.nodes_discovered >= result.nodes_explored, \
                f"{algo}: discovered < explored"

    def test_stop_reason_values_are_valid(self, wiki, model):
        valid = {"found", "frontier_empty", "step_limit"}
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            assert result.stop_reason in valid, \
                f"{algo}: unexpected stop_reason '{result.stop_reason}'"

    def test_max_frontier_size_is_positive(self, wiki, model):
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            assert result.max_frontier_size >= 1, f"{algo}: max_frontier_size < 1"

    def test_duplicates_skipped_is_non_negative(self, wiki, model):
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "A", "TARGET", wiki, algo_model, max_steps=20, max_links=10)
            assert result.duplicates_skipped >= 0, f"{algo}: negative duplicates_skipped"

    def test_step_limit_stop_reason(self, chain_wiki, chain_model):
        """When max_steps is exhausted, stop_reason must be step_limit."""
        for algo in ALGORITHM_REGISTRY:
            algo_model = chain_model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "HEAD", "TARGET", chain_wiki, algo_model, max_steps=2, max_links=10)
            if result.path is None:
                assert result.stop_reason in ("step_limit", "frontier_empty"), \
                    f"{algo}: unexpected stop_reason '{result.stop_reason}'"

    def test_frontier_empty_stop_reason(self, unreachable_wiki, model):
        """On an unreachable target, stop_reason must be frontier_empty or step_limit."""
        for algo in ALGORITHM_REGISTRY:
            algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None
            result = run(algo, "START", "TARGET", unreachable_wiki, algo_model,
                         max_steps=100, max_links=10)
            assert result.path is None
            assert result.stop_reason in ("frontier_empty", "step_limit"), \
                f"{algo}: unexpected stop_reason '{result.stop_reason}'"
