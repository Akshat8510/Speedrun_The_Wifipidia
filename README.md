# 🧠 AI Wikipedia Speedrunner

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://speedrunthewifipidia-9xmzusx2yu2aqiuc2t5yue.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![AI](https://img.shields.io/badge/AI-Sentence--Transformers-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![License](https://img.shields.io/badge/License-MIT-purple)

An AI agent that plays the **Wikipedia Game**: navigate from a start article to a target article using only internal Wikipedia hyperlinks. Choose from five search algorithms and compare their performance.

🔴 **Live Demo:** [Try it on Streamlit Cloud](https://wifispeedrunner8510.streamlit.app/)

---

## The Problem

The Wikipedia Game is deceptively hard for a simple bot. Any Wikipedia article can link to hundreds of other articles. A naive search would have to explore an enormous graph. The challenge is to pick the *right* link at each step without looking ahead — using only the text of link titles and optionally a semantic similarity model.

---

## Algorithms

The application supports five search algorithms. You select one from a dropdown before starting, or tick **Compare all** to run all five on the same pair and display their results side by side.

### 1. BFS — Breadth-First Search

**Type:** Uninformed (no heuristic, no model)

Explores Wikipedia links level by level using a **FIFO queue**. Every article at distance *k* is visited before any article at distance *k+1*. Links are explored in the order the Wikipedia API returns them.

| Property | Value |
|---|---|
| Data structure | `collections.deque` |
| Uses model | No |
| Complete | Yes — finds all reachable nodes within `MAX_STEPS` |
| Optimal | Yes — finds the fewest-hop path, subject to `MAX_STEPS` |
| Time complexity | O(b^d) where b = branching factor, d = depth of solution |
| Space complexity | O(b^d) — stores all frontier paths |

### 2. DFS — Depth-First Search

**Type:** Uninformed (no heuristic, no model)

Explores Wikipedia links by going as deep as possible using a **LIFO stack**. A visited set prevents infinite loops in cyclic graphs. Links are explored in the order the Wikipedia API returns them.

| Property | Value |
|---|---|
| Data structure | `list` as stack |
| Uses model | No |
| Complete | Yes with visited set (terminates on finite graphs) |
| Optimal | **No** — depth-first order does not minimise hop count |
| Time complexity | O(b^m) where m = maximum depth reached |
| Space complexity | O(b·m) — only the current path and stack are stored |

### 3. Greedy Best-First Search

**Type:** Informed (uses semantic heuristic)

Always expands the article with the highest heuristic score h(n), regardless of path cost. Uses a **min-heap** (scores negated).

| Property | Value |
|---|---|
| Data structure | `heapq` min-heap |
| Uses model | Yes — `all-MiniLM-L6-v2` |
| Heuristic h(n) | `ai_logic.calculate_score` (see below) |
| Complete | **No** — can cycle between high-scoring non-target nodes |
| Optimal | **No** — ignores path cost entirely |
| Time complexity | O(b^m) worst case |
| Space complexity | O(b^m) worst case |

### 4. A\* Search

**Type:** Informed (uses semantic heuristic + path cost)

Expands the article with the lowest **f(n) = g(n) + h(n)** where:
- **g(n)** = exact path cost = number of hops taken so far
- **h(n)** = `ai_logic.calculate_score` (heuristic estimate of remaining cost)

> ⚠️ **Important:** `calculate_score` is **not an admissible heuristic** — it can exceed the true remaining cost (e.g. the keyword bonus can push the score above 1.0). Therefore A\* here is **not guaranteed to be optimal**. It balances exploration and exploitation better than pure Greedy but does not provide formal optimality guarantees.

| Property | Value |
|---|---|
| Data structure | `heapq` min-heap on f score |
| Uses model | Yes — `all-MiniLM-L6-v2` |
| g(n) | Hop count (exact) |
| h(n) | `ai_logic.calculate_score` (inadmissible) |
| Complete | **No** (inadmissible heuristic may focus search away from goal) |
| Optimal | **No** (inadmissible heuristic) |

### 5. Beam Search (original algorithm)

**Type:** Informed (uses semantic heuristic), memory-bounded

Keeps only the best `BEAM_WIDTH` candidates at each step. All candidates not in the top `BEAM_WIDTH` are discarded. This makes it faster than Greedy or A\* on large graphs but means it can miss the correct path entirely.

This is the original algorithm from the project, preserved without change to its logic.

| Property | Value |
|---|---|
| Data structure | `heapq` min-heap, capped at `BEAM_WIDTH` additions per step |
| Uses model | Yes — `all-MiniLM-L6-v2` |
| Heuristic | Same as Greedy — `ai_logic.calculate_score` |
| Complete | **No** — pruning can discard the correct path |
| Optimal | **No** |
| `BEAM_WIDTH` | Configurable (default: 3) |

---

## Scoring Function (heuristic for Greedy, A\*, Beam Search)

```
score = cosine_similarity(embed(link_title), embed(target_title))
      + len(keyword_overlap) × KEYWORD_BONUS        # default 0.25 per word
      + HUB_BONUS  (if applicable)                  # default 0.4
```

**Vector similarity** — `all-MiniLM-L6-v2` produces 384-dimensional sentence embeddings. Cosine similarity captures conceptual proximity: *Physics* scores highly against *Mathematics* even though they share no words.

**Keyword bonus** — After removing stop-words, every non-trivial word shared between the link title and the target title adds 0.25. This fixes cases where semantically similar words don't help (e.g. distinguishing *Nuclear Power* from *Nuclear Physics*).

**Hub rescue** — If base score < 0.5 and there is no keyword overlap, the agent adds 0.4 for a small set of well-connected "hub" articles (`india`, `united states`, `science`, etc.). These act as stepping stones when stuck in an unrelated corner.

> BFS and DFS do **not** use this scoring function. They are uninformed algorithms that explore links in raw API order.

---

## Project Structure

```
Speedrun_The_Wifipidia/
│
├── src/
│   ├── __init__.py      # Marks src as a Python package
│   ├── search.py        # All five search algorithms + SearchResult dataclass
│   ├── ai_logic.py      # Sentence embedding model, scoring function, hub list
│   ├── scraper.py       # Wikipedia API wrapper (page fetching, link filtering)
│   ├── database.py      # SQLite persistence (save and recall solved paths)
│   └── visualizer.py    # Pyvis interactive graph generation
│
├── tests/
│   ├── __init__.py
│   ├── test_search.py     # Unit tests for all five algorithms
│   ├── test_ai_logic.py   # Unit tests for calculate_score()
│   ├── test_scraper.py    # Unit tests for get_valid_links(), resolve_redirect()
│   ├── test_database.py   # Unit tests for init_db(), save_run(), check_memory()
│   └── test_config.py     # Tests that search constants exist and have correct values
│
├── app.py               # Streamlit entry point, UI, algorithm selection
├── Dockerfile           # Production container (python:3.9-slim)
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

---

## How algorithms share code

All five algorithms in `src/search.py` call the same two helper functions:

```
_fetch_links(wiki, title, max_links)   →  scraper.get_valid_links(page)[:max_links]
_score_links(links, target, model, embedding)  →  ai_logic.calculate_score(...)
```

BFS and DFS call `_fetch_links` only. Greedy, A\* and Beam Search call both. The `model` parameter is passed as `None` for uninformed algorithms — they never touch it.

---

## Technology Stack

| Technology | Role |
|---|---|
| Python 3.9+ | Primary language |
| Streamlit | Web UI |
| sentence-transformers (`all-MiniLM-L6-v2`) | Semantic text embeddings |
| PyTorch | Tensor backend for sentence-transformers |
| wikipedia-api | Live Wikipedia page and link fetching |
| SQLite3 (stdlib) | Persistent path memory |
| Pyvis | Interactive HTML graph rendering |
| pytest | Automated testing |
| Docker | Containerised deployment |

---

## Installation and Running

### Local Python

```bash
git clone https://github.com/Akshat8510/Speedrun_The_Wifipidia.git
cd Speedrun_The_Wifipidia
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. On first run, `all-MiniLM-L6-v2` (~80 MB) is downloaded from Hugging Face.

### Docker

```bash
docker build -t wiki-speedrunner .
docker run -p 8501:8501 wiki-speedrunner
```

> **Note:** `history.db` is written inside the container and lost when it stops. Mount a volume to persist it:
> ```bash
> docker run -p 8501:8501 -v $(pwd):/app/data wiki-speedrunner
> ```

---

## Running the Tests

```bash
pytest tests/ -v
```

The test suite makes **no network calls** and does **not download the model**. The Wikipedia API is mocked with `unittest.mock`. All five algorithms are tested on a small hand-crafted deterministic graph. The suite runs in under 10 seconds.

```
88 passed in 5.48s
```

---

## Configuration

Three constants at the top of `app.py` control search behaviour across all algorithms:

```python
BEAM_WIDTH = 3    # Candidates kept per step in Beam Search
MAX_STEPS  = 50   # Hard iteration cap for all algorithms
MAX_LINKS  = 100  # Links evaluated per Wikipedia page per step
```

The scoring bonuses and hub list live in `src/ai_logic.py`.

---

## Performance Comparison

After each run the UI displays:

| Metric | Description |
|---|---|
| **Path length** | Number of hops from start to target |
| **Nodes explored** | Number of pages actually visited during search |
| **Time (s)** | Wall-clock time for the search (excludes Wikipedia API latency per call, not total) |

Use **Compare all algorithms** to run all five on the same pair in one click and compare these metrics directly.

> **Note on fairness:** BFS and DFS explore links in raw API order. Greedy, A\* and Beam Search use the semantic model. This means heuristic algorithms will generally find shorter paths in fewer nodes on semantically structured searches, but the comparison is not between equal strategies — it is between different tradeoff choices.

---

## Known Limitations

- **Beam Search is not complete.** With beam width 3, it can prune the correct path early.
- **A\* is not optimal here** because `calculate_score` is not an admissible heuristic.
- **BFS/DFS path quality depends on API link order**, which is alphabetical. This is not necessarily the most direct path.
- **No page-level caching.** Every hop fetches links live from the Wikipedia API, which dominates runtime.
- **Single-language.** English Wikipedia only.
- **SQLite memory is only used in single-algorithm mode.** Compare-all mode skips the cache to show each algorithm's raw performance.

---

## Possible Future Work

These are not currently implemented:

- **Bidirectional BFS**: expand from both start and target simultaneously and meet in the middle.
- **Admissible heuristic for A\***: if a distance function with the admissibility property could be defined, A\* would become optimal.
- **Caching page link data** to avoid repeated Wikipedia API calls for the same article.
- **Embedding full article summaries** instead of just titles for a richer similarity signal.
- **Learning the hub list** from historical search data rather than hardcoding it.

---

## License

MIT License. Built by [Akshat8510](https://github.com/Akshat8510).
