# src/search.py
"""
Search algorithms for Wikipedia pathfinding.

Each public function accepts:
    start       : str   — canonical start article title
    target      : str   — canonical target article title
    wiki        : wikipediaapi.Wikipedia — shared wiki agent
    model       : SentenceTransformer | None — only required by heuristic algorithms
    max_steps   : int   — number of nodes that may be EXPANDED (popped from frontier)
    max_links   : int   — maximum links evaluated per page per step

Each function returns a SearchResult dataclass.

Heuristic
---------
Greedy, A* and Beam Search all use ai_logic.calculate_score as the heuristic
h(n).  This score is a composite of cosine similarity between sentence
embeddings of the link title and the target title, a keyword-overlap bonus, and
a hub-article bonus.  It is NOT an admissible heuristic (it can exceed the
true remaining cost), so A* here is best-effort, not provably optimal.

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
(where the recorded g exceeds the best known g) are skipped on pop.

For BFS, DFS, Greedy and Beam Search, nodes are marked visited at PUSH time,
which is correct for those algorithms and prevents duplicate frontier entries.
"""

import collections
import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import List, Optional

from src import scraper, ai_logic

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
    elapsed_seconds:    float
    stop_reason:        str    # "found" | "frontier_empty" | "step_limit"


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


def _fetch_links(wiki, title: str, max_links: int) -> List[str]:
    page = wiki.page(title)
    return scraper.get_valid_links(page)[:max_links]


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
            **_) -> SearchResult:
    """Uninformed BFS using a FIFO queue.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them.

    Visited-set strategy: nodes are marked at ENQUEUE time, preventing
    duplicate entries in the queue and preserving shortest-path behaviour.

    Complete  : yes (explores all reachable nodes within max_steps)
    Optimal   : yes (finds the fewest-hop path, subject to max_steps)
    """
    t0 = time.perf_counter()
    queue: collections.deque = collections.deque([[start]])
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1  # start node
    duplicates_skipped = 0
    max_frontier = 1

    while queue and nodes_explored < max_steps:
        path = queue.popleft()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "BFS", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            new_path = path + [match]
            return SearchResult(
                "BFS", new_path, nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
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
        duplicates_skipped, max_frontier, time.perf_counter() - t0, stop
    )


# ---------------------------------------------------------------------------
# DFS — Depth-First Search
# ---------------------------------------------------------------------------

def run_dfs(start: str, target: str, wiki, model, max_steps: int, max_links: int,
            **_) -> SearchResult:
    """Uninformed DFS using a LIFO stack.

    Does NOT use the embedding model.  Links are explored in the order
    the Wikipedia API returns them (reversed so the first link is tried first).

    Visited-set strategy: nodes are marked at PUSH time, preventing revisits
    through cycles and avoiding duplicate stack entries.

    Complete  : yes with visited set (terminates on finite graphs)
    Optimal   : NO — depth-first order does not minimise hop count
    """
    t0 = time.perf_counter()
    stack: List[List[str]] = [[start]]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1

    while stack and nodes_explored < max_steps:
        path = stack.pop()
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "DFS", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            new_path = path + [match]
            return SearchResult(
                "DFS", new_path, nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        # Push in reverse order so the first link ends up on top of the stack.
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
        duplicates_skipped, max_frontier, time.perf_counter() - t0, stop
    )


# ---------------------------------------------------------------------------
# Greedy Best-First Search
# ---------------------------------------------------------------------------

def run_greedy(start: str, target: str, wiki, model, max_steps: int, max_links: int,
               **_) -> SearchResult:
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
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    # Heap entry: (-score, tie_break, path)
    heap = [(-0.0, next(_counter), [start])]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1

    while heap and nodes_explored < max_steps:
        neg_score, _, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "Greedy", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            new_path = path + [match]
            return SearchResult(
                "Greedy", new_path, nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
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
        duplicates_skipped, max_frontier, time.perf_counter() - t0, stop
    )


# ---------------------------------------------------------------------------
# A* Search
# ---------------------------------------------------------------------------

def run_astar(start: str, target: str, wiki, model, max_steps: int, max_links: int,
              **_) -> SearchResult:
    """A* Search using f(n) = g(n) + h(n).

    g(n) = number of hops taken so far (exact path cost, integer).
    h(n) = ai_logic.calculate_score (heuristic; NOT admissible).

    Because h(n) can overestimate the true remaining cost, A* here is
    NOT guaranteed to find the optimal path.

    Visited-set strategy: nodes are marked at POP time (not push time).
    A g_best dict records the best g-score seen so far for each node.
    When a node is pushed with a new path, it is only rejected if a path
    with an equal-or-better g-score has already been EXPANDED for that node.
    Stale heap entries (g > g_best[node]) are skipped without consuming a step.

    This is the correct strategy for A* because:
    - Marking at push time causes A* to reject better paths found later via a
      different route, which corrupts path reconstruction.
    - Stale-entry skipping keeps the heap clean without a closed-set size penalty.

    Tie-breaking: a unique counter prevents list comparison errors on equal f.

    Complete  : NO (inadmissible heuristic may focus search away from the goal)
    Optimal   : NO (inadmissible heuristic)
    """
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)

    # Heap entry: (f_score, tie_break, g_score, path)
    heap = [(0.0, next(_counter), 0, [start])]
    # Best g-score seen for each expanded node. Nodes not yet expanded are absent.
    g_best: dict = {}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1

    while heap and nodes_explored < max_steps:
        f, _, g, path = heapq.heappop(heap)
        current = path[-1]

        # Skip stale entries: a better path to this node was already expanded.
        if current in g_best and g >= g_best[current]:
            duplicates_skipped += 1
            continue

        g_best[current] = g
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "A*", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            new_path = path + [match]
            return SearchResult(
                "A*", new_path, nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        scored = _score_links(links, target, model, target_embedding)
        new_g = g + 1
        for score, link in scored:
            # Push if we haven't expanded this node yet, or if we have a better g.
            if link not in g_best or new_g < g_best[link]:
                new_f = new_g - score  # higher h → lower f → higher priority
                heapq.heappush(heap, (new_f, next(_counter), new_g, path + [link]))
                if link not in g_best:
                    nodes_discovered += 1
            else:
                duplicates_skipped += 1

        max_frontier = max(max_frontier, len(heap))

    stop = "step_limit" if nodes_explored >= max_steps else "frontier_empty"
    return SearchResult(
        "A*", None, nodes_explored, nodes_discovered,
        duplicates_skipped, max_frontier, time.perf_counter() - t0, stop
    )


# ---------------------------------------------------------------------------
# Beam Search (original algorithm — logic preserved exactly)
# ---------------------------------------------------------------------------

def run_beam(start: str, target: str, wiki, model, max_steps: int, max_links: int,
             beam_width: int = 3, **_) -> SearchResult:
    """Beam Search — keeps only the best `beam_width` new candidates per step.

    This is the original algorithm from the project, with the semantic scoring
    logic preserved without change.  Only the tie-breaking and diagnostic
    tracking have been added.

    Visited-set strategy: nodes are marked at PUSH time (same as Greedy).
    At most beam_width new candidates are pushed per expansion.

    Tie-breaking: a unique counter prevents list comparison errors.

    Complete  : NO — pruning can discard the correct path
    Optimal   : NO
    """
    t0 = time.perf_counter()
    target_embedding = model.encode(target, convert_to_tensor=True)
    # Heap entry: (-score, tie_break, path)
    heap = [(-0.0, next(_counter), [start])]
    visited = {start}
    nodes_explored = 0
    nodes_discovered = 1
    duplicates_skipped = 0
    max_frontier = 1

    while heap and nodes_explored < max_steps:
        neg_score, _, path = heapq.heappop(heap)
        current = path[-1]
        nodes_explored += 1

        if _is_target(current, target):
            return SearchResult(
                "Beam Search", path, nodes_explored, nodes_discovered,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
            )

        links = _fetch_links(wiki, current, max_links)

        match = _quick_win(links, target)
        if match:
            new_path = path + [match]
            return SearchResult(
                "Beam Search", new_path, nodes_explored, nodes_discovered + 1,
                duplicates_skipped, max_frontier, time.perf_counter() - t0, "found"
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
        duplicates_skipped, max_frontier, time.perf_counter() - t0, stop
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
        max_steps: int, max_links: int, beam_width: int = 3) -> SearchResult:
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
