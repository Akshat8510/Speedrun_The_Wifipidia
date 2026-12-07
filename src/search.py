# src/search.py
"""
Search algorithms for Wikipedia pathfinding.

Each public function accepts:
    start       : str   — canonical start article title
    target      : str   — canonical target article title
    wiki        : wikipediaapi.Wikipedia — shared wiki agent
    model       : SentenceTransformer | None — only required by heuristic algorithms
    max_steps   : int   — hard cap on iterations (nodes popped from the frontier)
    max_links   : int   — maximum links evaluated per page per step

Each function returns a SearchResult dataclass.

Heuristic
---------
Greedy, A* and Beam Search all use ai_logic.calculate_score as the heuristic
h(n).  This score is a *composite* of cosine similarity between sentence
embeddings of the link title and the target title, a keyword-overlap bonus, and
a hub-article bonus.  It is NOT an admissible heuristic (it can exceed the
true remaining cost), so A* here is best-effort, not provably optimal.

g(n) for A*
-----------
g(n) = len(path) - 1, the number of hops taken so far.  This is exact.

Completeness / Optimality
-------------------------
BFS      : complete on finite graphs; optimal (fewest hops).
DFS      : complete with a visited set; NOT optimal.
Greedy   : NOT complete (can loop in infinite graph); NOT optimal.
A*       : NOT optimal here because h(n) is inadmissible.
Beam     : NOT complete; NOT optimal (pruning discards candidates).
"""

import collections
import heapq
import time
from dataclasses import dataclass, field
from typing import List, Optional

from src import scraper, ai_logic


@dataclass
class SearchResult:
    """Outcome of a single search run."""
    algorithm:       str
    path:            Optional[List[str]]   # None when target was not reached
    nodes_explored:  int                   # number of pages actually visited
    elapsed_seconds: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_target(title: str, target: str) -> bool:
    return title.lower() == target.lower()


def _quick_win(links: List[str], target: str) -> Optional[str]:
    """Return the matching link title if the target appears directly."""
    for link in links:
        if _is_target(link, target):
            return link
    return None


def _fetch_links(wiki, title: str, max_links: int) -> List[str]:
    page = wiki.page(title)
    return scraper.get_valid_links(page)[:max_links]


def _score_links(links, target_title, model, target_embedding):
    """Return list of (score, link) sorted descending."""
    if not links:
        return []
    link_vectors = model.encode(links, convert_to_tensor=True, show_progress_bar=False)
    scored = [
        (ai_logic.calculate_score(link, target_title, link_vectors[i], target_embedding), link)
        for i, link in enumerate(links)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# BFS — Breadth-First Search
# ---------------------------------------------------------------------------

def run_bfs(start: str, target: str, wiki, model, max_steps: int, max_links: int,
            **_) -> SearchResult:
    """Uninformed BFS using a FIFO queue.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them.

    Complete  : yes (explores all reachable nodes within max_steps)
    Optimal   : yes (finds the shortest hop-count path, subject to max_steps)
    """
    t0 = time.perf_counter()
    queue: collections.deque = collections.deque([[start]])
    visited = {start}
    nodes_explored = 0

    while queue and nodes_explored < max_steps:
        path = queue.popleft()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult("BFS", path, nodes_explored, time.perf_counter() - t0)

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            return SearchResult("BFS", path + [match], nodes_explored, time.perf_counter() - t0)

        for link in links:
            if link not in visited:
                visited.add(link)
                queue.append(path + [link])

    return SearchResult("BFS", None, nodes_explored, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# DFS — Depth-First Search
# ---------------------------------------------------------------------------

def run_dfs(start: str, target: str, wiki, model, max_steps: int, max_links: int,
            **_) -> SearchResult:
    """Uninformed DFS using a LIFO stack.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them (reversed so the first link is tried first).

    Complete  : yes with visited set (avoids infinite loops)
    Optimal   : NO — depth-first order does not guarantee fewest hops
    """
    t0 = time.perf_counter()
    stack: List[List[str]] = [[start]]
    visited = {start}
    nodes_explored = 0

    while stack and nodes_explored < max_steps:
        path = stack.pop()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult("DFS", path, nodes_explored, time.perf_counter() - t0)

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            return SearchResult("DFS", path + [match], nodes_explored, time.perf_counter() - t0)

        # Push in reverse order so the first link is on top of the stack.
        for link in reversed(links):
            if link not in visited:
                visited.add(link)
                stack.append(path + [link])

    return SearchResult("DFS", None, nodes_explored, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Greedy Best-First Search
# ---------------------------------------------------------------------------

def run_greedy(start: str, target: str, wiki, model, max_steps: int, max_links: int,
               **_) -> SearchResult:
    """Greedy Best-First Search — always expands the node with the highest h(n).

    Uses ai_logic.calculate_score as the heuristic h(n).

    Complete  : NO — can get stuck cycling between high-scoring non-target nodes
    Optimal   : NO — ignores path cost g(n)
    """
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    # Heap stores (-score, path).  Negated because heapq is a min-heap.
    heap = [(-0.0, [start])]
    visited = {start}
    nodes_explored = 0

    while heap and nodes_explored < max_steps:
        neg_score, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult("Greedy", path, nodes_explored, time.perf_counter() - t0)

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            return SearchResult("Greedy", path + [match], nodes_explored, time.perf_counter() - t0)

        scored = _score_links(links, target, model, target_embedding)
        for score, link in scored:
            if link not in visited:
                visited.add(link)
                heapq.heappush(heap, (-score, path + [link]))

    return SearchResult("Greedy", None, nodes_explored, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# A* Search
# ---------------------------------------------------------------------------

def run_astar(start: str, target: str, wiki, model, max_steps: int, max_links: int,
              **_) -> SearchResult:
    """A* Search using f(n) = g(n) + h(n).

    g(n) = number of hops taken so far (exact path cost).
    h(n) = ai_logic.calculate_score (heuristic; NOT admissible).

    Because h(n) can overestimate the true remaining cost, A* here is
    NOT guaranteed to find the optimal path.  It balances path cost and
    heuristic quality better than pure Greedy.

    Complete  : NO (heuristic may focus search away from the goal)
    Optimal   : NO (inadmissible heuristic)
    """
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)

    # Heap stores (f_score, g_score, path).
    # f = g + h, negated h so that higher heuristic = lower f (preferred).
    # We store g separately to reconstruct it cheaply.
    heap = [(0.0, 0, [start])]
    visited = {start}
    nodes_explored = 0

    while heap and nodes_explored < max_steps:
        f, g, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult("A*", path, nodes_explored, time.perf_counter() - t0)

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            return SearchResult("A*", path + [match], nodes_explored, time.perf_counter() - t0)

        scored = _score_links(links, target, model, target_embedding)
        new_g = g + 1  # each hop costs 1
        for score, link in scored:
            if link not in visited:
                visited.add(link)
                # f = g_new - h  (minus because higher h should mean lower f cost)
                new_f = new_g - score
                heapq.heappush(heap, (new_f, new_g, path + [link]))

    return SearchResult("A*", None, nodes_explored, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Beam Search (original algorithm — preserved exactly)
# ---------------------------------------------------------------------------

def run_beam(start: str, target: str, wiki, model, max_steps: int, max_links: int,
             beam_width: int = 3, **_) -> SearchResult:
    """Beam Search — keeps only the best `beam_width` candidates at each step.

    This is the original algorithm from the project, preserved without change
    to its scoring or traversal logic.

    Complete  : NO — pruning can discard the correct path
    Optimal   : NO
    """
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    heap = [(-0.0, [start])]
    visited = {start}
    nodes_explored = 0

    while heap and nodes_explored < max_steps:
        nodes_explored += 1
        score, path = heapq.heappop(heap)
        current = path[-1]

        if _is_target(current, target):
            return SearchResult("Beam Search", path, nodes_explored, time.perf_counter() - t0)

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            return SearchResult("Beam Search", path + [match], nodes_explored, time.perf_counter() - t0)

        scored = _score_links(links, target, model, target_embedding)

        added = 0
        for s, link in scored:
            if link not in visited:
                visited.add(link)
                heapq.heappush(heap, (-s, path + [link]))
                added += 1
                if added >= beam_width:
                    break

    return SearchResult("Beam Search", None, nodes_explored, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Unified dispatch
# ---------------------------------------------------------------------------

ALGORITHM_REGISTRY = {
    "BFS":         run_bfs,
    "DFS":         run_dfs,
    "Greedy":      run_greedy,
    "A*":          run_astar,
    "Beam Search": run_beam,
}

ALGORITHMS_REQUIRING_MODEL = {"Greedy", "A*", "Beam Search"}


def run(algo: str, start: str, target: str, wiki, model,
        max_steps: int, max_links: int, beam_width: int = 3) -> SearchResult:
    """Dispatch to the chosen algorithm by name.

    Parameters
    ----------
    algo        : one of ALGORITHM_REGISTRY keys
    start       : canonical start article title
    target      : canonical target article title
    wiki        : Wikipedia agent from scraper.get_wiki_agent()
    model       : SentenceTransformer (may be None for BFS / DFS)
    max_steps   : hard iteration cap
    max_links   : links evaluated per page
    beam_width  : only used by Beam Search
    """
    if algo not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from {list(ALGORITHM_REGISTRY)}")
    fn = ALGORITHM_REGISTRY[algo]
    return fn(
        start=start,
        target=target,
        wiki=wiki,
        model=model,
        max_steps=max_steps,
        max_links=max_links,
        beam_width=beam_width,
    )
