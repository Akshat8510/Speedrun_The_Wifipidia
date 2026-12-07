# src/search.py
"""
Search algorithms for Wikipedia pathfinding.

Each public function accepts:
    start       : str        — canonical start article title
    target      : str        — canonical target article title
    wiki        : wikipediaapi.Wikipedia — shared wiki agent
    model       : SentenceTransformer | None — only required by heuristic algorithms
    max_steps   : int        — number of nodes that may be EXPANDED (popped from frontier)
    max_links   : int        — maximum links evaluated per page per step
    cache       : LinkCache | None — optional shared link cache; created internally
                              when None so single-algorithm runs still benefit from
                              caching within that run

Each function returns a SearchResult dataclass.

Performance
-----------
Every call to _fetch_links goes through the LinkCache.  Each Wikipedia page is
fetched at most once per cache lifetime.  Pass a shared cache instance to all
algorithms in a compare-all run so that pages visited by an earlier algorithm
need not be re-fetched by a later one.

Heuristic
---------
Greedy, A* and Beam Search all use ai_logic.calculate_score as the heuristic
h(n).  This is a composite of cosine similarity between sentence embeddings,
a keyword-overlap bonus, and a hub-article bonus.  It is NOT an admissible
heuristic (it can exceed the true remaining cost), so A* here is best-effort,
not provably optimal.

g(n) for A*
-----------
g(n) = len(path) - 1, the number of hops taken so far.  This is exact.

Completeness / Optimality
--------------------------
BFS      : complete on finite graphs; optimal (fewest hops).
DFS      : complete with a visited set; NOT optimal.
Greedy   : NOT complete (can focus on high-scoring dead ends); NOT optimal.
A*       : NOT optimal here because h(n) is inadmissible.
Beam     : NOT complete; NOT optimal (pruning discards candidates).

Tie-breaking
------------
Every heap tuple includes a unique monotonically increasing counter as its
second element.  This prevents Python from comparing list objects when two
entries have equal priority, which would raise TypeError.

A* visited-set strategy
-----------------------
For A*, nodes are marked visited at POP time (not at push time), and a
g_best dict records the best g-score seen for each node.  Stale heap entries
(where the recorded g equals or exceeds the best known g) are skipped on pop.

For BFS, DFS, Greedy and Beam Search, nodes are marked visited at PUSH time,
which is correct for those algorithms and prevents duplicate frontier entries.
"""

import collections
import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src import scraper, ai_logic
from src.scraper import LinkCache

# Shared counter for tie-breaking heap entries.
_counter = itertools.count()


@dataclass
class SearchResult:
    """Outcome of a single search run."""
    algorithm:          str
    path:               Optional[List[str]]  # None when target was not reached
    nodes_explored:     int    # nodes actually expanded (popped and processed)
    nodes_discovered:   int    # unique nodes ever added to the frontier
    duplicates_skipped: int    # stale/duplicate entries discarded without expansion
    max_frontier_size:  int    # peak size of the frontier structure
    elapsed_seconds:    float  # total wall-clock time for the search
    fetch_time_seconds: float  # time spent waiting for Wikipedia API calls
    stop_reason:        str    # "found" | "frontier_empty" | "step_limit"
    cache_hits:         int    # pages served from cache
    cache_misses:       int    # pages that required a live API call


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_target(title: str, target: str) -> bool:
    return title.lower() == target.lower()


def _quick_win(links: List[str], target: str) -> Optional[str]:
    """Return the matching link title if the target appears directly in links."""
    for link in links:
        if _is_target(link, target):
            return link
    return None


def _fetch_links(cache: LinkCache, wiki, title: str, max_links: int) -> tuple:
    """Return (links[:max_links], fetch_seconds) using the cache.

    fetch_seconds is the wall-clock time consumed by this call.  It will be
    near-zero on a cache hit and reflect real network latency on a miss.
    """
    t = time.perf_counter()
    links = cache.get_links(wiki, title)
    return links[:max_links], time.perf_counter() - t


def _score_links(links, target_title, model, target_embedding):
    """Return list of (score, link) sorted descending by score."""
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
            cache: Optional[LinkCache] = None, **_) -> SearchResult:
    """Uninformed BFS using a FIFO queue.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them.

    Visited-set strategy: nodes are marked at ENQUEUE time, preventing
    duplicate entries in the queue and preserving shortest-path behaviour.

    Complete  : yes (explores all reachable nodes within max_steps)
    Optimal   : yes (finds the fewest-hop path, subject to max_steps)
    """
    if cache is None:
        cache = LinkCache()

    t0 = time.perf_counter()
    queue: collections.deque = collections.deque([[start]])
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1
    total_fetch = 0.0

    while queue and nodes_explored < max_steps:
        path = queue.popleft()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "BFS", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        links, ft = _fetch_links(cache, wiki, current, max_links)
        total_fetch += ft

        match = _quick_win(links, target)
        if match:
            return SearchResult(
                "BFS", path + [match], nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        for link in links:
            if link not in visited:
                visited.add(link)
                queue.append(path + [link])
                nodes_discovered += 1
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(queue))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "BFS", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier,
        time.perf_counter() - t0, total_fetch, stop,
        cache.hits, cache.misses,
    )


# ---------------------------------------------------------------------------
# DFS — Depth-First Search
# ---------------------------------------------------------------------------

def run_dfs(start: str, target: str, wiki, model, max_steps: int, max_links: int,
            cache: Optional[LinkCache] = None, **_) -> SearchResult:
    """Uninformed DFS using a LIFO stack.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them (reversed so the first link is tried first).

    Visited-set strategy: nodes are marked at PUSH time, preventing revisits
    through cycles and avoiding duplicate stack entries.

    Complete  : yes with visited set (terminates on finite graphs)
    Optimal   : NO — depth-first order does not minimise hop count
    """
    if cache is None:
        cache = LinkCache()

    t0 = time.perf_counter()
    stack: List[List[str]] = [[start]]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1
    total_fetch = 0.0

    while stack and nodes_explored < max_steps:
        path = stack.pop()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "DFS", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        links, ft = _fetch_links(cache, wiki, current, max_links)
        total_fetch += ft

        match = _quick_win(links, target)
        if match:
            return SearchResult(
                "DFS", path + [match], nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        for link in reversed(links):
            if link not in visited:
                visited.add(link)
                stack.append(path + [link])
                nodes_discovered += 1
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(stack))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "DFS", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier,
        time.perf_counter() - t0, total_fetch, stop,
        cache.hits, cache.misses,
    )


# ---------------------------------------------------------------------------
# Greedy Best-First Search
# ---------------------------------------------------------------------------

def run_greedy(start: str, target: str, wiki, model, max_steps: int, max_links: int,
               cache: Optional[LinkCache] = None, **_) -> SearchResult:
    """Greedy Best-First Search — always expands the node with the highest h(n).

    Uses ai_logic.calculate_score as the heuristic h(n).

    Visited-set strategy: nodes are marked at PUSH time.  This is correct for
    Greedy because h(n) is static — a node's priority does not improve once
    computed, so there is no benefit to re-exploring it via a different path.

    Tie-breaking: a unique counter is inserted as the second heap element to
    prevent Python from comparing path lists when scores are equal.

    Complete  : NO — can focus on high-scoring dead ends and exhaust max_steps
    Optimal   : NO — ignores path cost g(n)
    """
    if cache is None:
        cache = LinkCache()

    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    heap = [(-0.0, next(_counter), [start])]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1
    total_fetch = 0.0

    while heap and nodes_explored < max_steps:
        neg_score, _, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "Greedy", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        links, ft = _fetch_links(cache, wiki, current, max_links)
        total_fetch += ft

        match = _quick_win(links, target)
        if match:
            return SearchResult(
                "Greedy", path + [match], nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        scored = _score_links(links, target, model, target_embedding)
        for score, link in scored:
            if link not in visited:
                visited.add(link)
                heapq.heappush(heap, (-score, next(_counter), path + [link]))
                nodes_discovered += 1
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(heap))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "Greedy", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier,
        time.perf_counter() - t0, total_fetch, stop,
        cache.hits, cache.misses,
    )


# ---------------------------------------------------------------------------
# A* Search
# ---------------------------------------------------------------------------

def run_astar(start: str, target: str, wiki, model, max_steps: int, max_links: int,
              cache: Optional[LinkCache] = None, **_) -> SearchResult:
    """A* Search using f(n) = g(n) + h(n).

    g(n) = number of hops taken so far (exact path cost, integer).
    h(n) = ai_logic.calculate_score (heuristic; NOT admissible).

    Because h(n) can overestimate the true remaining cost, A* here is
    NOT guaranteed to find the optimal path.

    Visited-set strategy: nodes are marked at POP time (not push time).
    A g_best dict records the best g-score seen so far for each node.
    Stale heap entries (g >= g_best[node] at pop time) are skipped without
    consuming a step counter increment.

    Tie-breaking: a unique counter prevents list comparison errors on equal f.

    Complete  : NO (inadmissible heuristic may focus search away from the goal)
    Optimal   : NO (inadmissible heuristic)
    """
    if cache is None:
        cache = LinkCache()

    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    heap = [(0.0, next(_counter), 0, [start])]
    g_best: Dict[str, int] = {}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1
    total_fetch = 0.0

    while heap and nodes_explored < max_steps:
        f, _, g, path = heapq.heappop(heap)
        current = path[-1]

        if current in g_best and g >= g_best[current]:
            duplicates_skipped += 1
            continue

        g_best[current] = g
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "A*", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        links, ft = _fetch_links(cache, wiki, current, max_links)
        total_fetch += ft

        match = _quick_win(links, target)
        if match:
            return SearchResult(
                "A*", path + [match], nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        scored = _score_links(links, target, model, target_embedding)
        new_g = g + 1
        for score, link in scored:
            if link not in g_best or new_g < g_best[link]:
                new_f = new_g - score
                heapq.heappush(heap, (new_f, next(_counter), new_g, path + [link]))
                if link not in g_best:
                    nodes_discovered += 1
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(heap))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "A*", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier,
        time.perf_counter() - t0, total_fetch, stop,
        cache.hits, cache.misses,
    )


# ---------------------------------------------------------------------------
# Beam Search (original algorithm — logic preserved exactly)
# ---------------------------------------------------------------------------

def run_beam(start: str, target: str, wiki, model, max_steps: int, max_links: int,
             beam_width: int = 3, cache: Optional[LinkCache] = None, **_) -> SearchResult:
    """Beam Search — keeps only the best `beam_width` new candidates per step.

    Semantic scoring logic preserved without change from the original project.
    Only tie-breaking, diagnostic tracking and cache support have been added.

    Visited-set strategy: nodes are marked at PUSH time (same as Greedy).
    At most beam_width new candidates are pushed per expansion.

    Tie-breaking: a unique counter prevents list comparison errors.

    Complete  : NO — pruning can discard the correct path
    Optimal   : NO
    """
    if cache is None:
        cache = LinkCache()

    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    heap = [(-0.0, next(_counter), [start])]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1
    total_fetch = 0.0

    while heap and nodes_explored < max_steps:
        neg_score, _, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "Beam Search", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        links, ft = _fetch_links(cache, wiki, current, max_links)
        total_fetch += ft

        match = _quick_win(links, target)
        if match:
            return SearchResult(
                "Beam Search", path + [match], nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier,
                time.perf_counter() - t0, total_fetch, "found",
                cache.hits, cache.misses,
            )

        scored = _score_links(links, target, model, target_embedding)

        added = 0
        for s, link in scored:
            if link not in visited:
                visited.add(link)
                heapq.heappush(heap, (-s, next(_counter), path + [link]))
                nodes_discovered += 1
                added += 1
                if added >= beam_width:
                    break
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(heap))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "Beam Search", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier,
        time.perf_counter() - t0, total_fetch, stop,
        cache.hits, cache.misses,
    )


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
        max_steps: int, max_links: int, beam_width: int = 3,
        cache: Optional[LinkCache] = None) -> SearchResult:
    """Dispatch to the chosen algorithm by name.

    Parameters
    ----------
    algo        : one of ALGORITHM_REGISTRY keys
    start       : canonical start article title
    target      : canonical target article title
    wiki        : Wikipedia agent from scraper.get_wiki_agent()
    model       : SentenceTransformer (may be None for BFS / DFS)
    max_steps   : maximum nodes to expand (pop from frontier)
    max_links   : links evaluated per Wikipedia page per step
    beam_width  : only used by Beam Search
    cache       : shared LinkCache; a fresh one is created when None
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
        cache=cache,
    )
