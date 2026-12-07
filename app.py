import os
import streamlit as st

from src import scraper, ai_logic, database, visualizer
from src.scraper import LinkCache
from src.search import run as run_search, ALGORITHM_REGISTRY, ALGORITHMS_REQUIRING_MODEL

# ---------------------------------------------------------------------------
# Search configuration
# ---------------------------------------------------------------------------
BEAM_WIDTH = 3    # Number of best candidates kept at each Beam Search step.
MAX_STEPS  = 50   # Hard cap on search iterations for all algorithms.
MAX_LINKS  = 100  # Maximum links evaluated per Wikipedia page per step.

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Wiki Speedrun Pro", page_icon="🧠", layout="centered")
database.init_db()


@st.cache_resource
def load_resources():
    model = ai_logic.load_model()
    wiki  = scraper.get_wiki_agent()
    return model, wiki


model, wiki = load_resources()

# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------
st.title("🧠 AI Wikipedia Speedrunner")
st.markdown("Navigate from one Wikipedia article to another using an AI search algorithm.")

col1, col2 = st.columns(2)
with col1:
    start_input = st.text_input("Start Page", placeholder="e.g. SpongeBob SquarePants")
with col2:
    target_input = st.text_input("Target Page", placeholder="e.g. Nuclear Power")

algo_names = list(ALGORITHM_REGISTRY.keys())

col3, col4 = st.columns([2, 1])
with col3:
    selected_algo = st.selectbox(
        "Search Algorithm", algo_names, index=algo_names.index("Beam Search")
    )
with col4:
    compare_all = st.checkbox("Compare all algorithms")

start_btn = st.button("🚀 Start Speedrun", type="primary")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _render_graph(path):
    graph_file = None
    try:
        graph_file = visualizer.create_graph(path)
        with open(graph_file, 'r', encoding='utf-8') as f:
            st.components.v1.html(f.read(), height=410)
    except Exception as e:
        st.warning(f"Could not generate graph: {e}")
    finally:
        if graph_file and os.path.exists(graph_file):
            try:
                os.remove(graph_file)
            except OSError:
                pass


def _display_metrics(result):
    """Show algorithm performance metrics in two rows."""
    # Row 1 — outcome metrics
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Path length",      len(result.path) - 1 if result.path else "—")
    col_b.metric("Nodes expanded",   result.nodes_explored)
    col_c.metric("Total time (s)",   f"{result.elapsed_seconds:.2f}")
    col_d.metric("Fetch time (s)",   f"{result.fetch_time_seconds:.2f}")

    # Row 2 — cache / search internals
    col_e, col_f, col_g, col_h = st.columns(4)
    col_e.metric("Cache hits",        result.cache_hits)
    col_f.metric("Cache misses",      result.cache_misses)
    col_g.metric("Duplicates skipped",result.duplicates_skipped)
    col_h.metric("Stop reason",       result.stop_reason)


def _run_and_display(algo: str, start_title: str, target_title: str,
                     use_memory: bool = True,
                     cache: LinkCache = None) -> None:
    """Run one algorithm and render its result.

    Parameters
    ----------
    cache : shared LinkCache instance.  When None a fresh one is created
            inside run_search, which is correct for single-algorithm runs.
            Pass a shared instance for compare-all to avoid redundant fetches.
    """
    st.subheader(f"🔍 {algo}")

    if use_memory:
        cached_path = database.check_memory(start_title, target_title)
        if cached_path:
            st.success("🧠 Memory Recalled! Found path in database.")
            st.write(f"**Path:** {' ➡️ '.join(cached_path)}")
            st.caption(f"Path length: {len(cached_path) - 1} hop(s)  |  Source: cache")
            _render_graph(cached_path)
            return

    algo_model = model if algo in ALGORITHMS_REQUIRING_MODEL else None

    with st.spinner(f"Running {algo}…"):
        result = run_search(
            algo=algo,
            start=start_title,
            target=target_title,
            wiki=wiki,
            model=algo_model,
            max_steps=MAX_STEPS,
            max_links=MAX_LINKS,
            beam_width=BEAM_WIDTH,
            cache=cache,
        )

    if result.path:
        st.success(f"✅ Target reached in {len(result.path) - 1} hop(s).")
        st.write(f"**Path:** {' ➡️ '.join(result.path)}")
        _display_metrics(result)
        if use_memory:
            database.save_run(start_title, target_title, result.path)
        _render_graph(result.path)
    else:
        st.error(
            f"❌ {algo} did not find a path within {MAX_STEPS} steps "
            f"({result.elapsed_seconds:.1f}s, {result.cache_misses} API calls)."
        )
        _display_metrics(result)


# ---------------------------------------------------------------------------
# Execution logic
# ---------------------------------------------------------------------------
if start_btn:
    if not start_input or not target_input:
        st.warning("Please enter both pages.")
        st.stop()

    start_title  = scraper.resolve_redirect(wiki, start_input)
    target_title = scraper.resolve_redirect(wiki, target_input)

    if compare_all:
        # One shared cache for the entire compare-all run so each Wikipedia
        # page is fetched at most once across all five algorithms.
        shared_cache = LinkCache()
        st.info(
            f"Comparing all algorithms: **{start_title}** ➡️ **{target_title}**  "
            f"*(pages are cached and shared across algorithms)*"
        )
        st.markdown("---")
        for algo in ALGORITHM_REGISTRY:
            _run_and_display(
                algo, start_title, target_title,
                use_memory=False, cache=shared_cache,
            )
            st.markdown("---")
        st.caption(
            f"Shared cache summary: "
            f"{shared_cache.hits} hits, {shared_cache.misses} misses, "
            f"{len(shared_cache)} unique pages cached."
        )
    else:
        _run_and_display(selected_algo, start_title, target_title, use_memory=True)
