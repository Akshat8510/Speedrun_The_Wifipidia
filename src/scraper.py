# src/scraper.py
import logging
from typing import Dict, List, Optional

import wikipediaapi

logger = logging.getLogger(__name__)


def get_wiki_agent():
    return wikipediaapi.Wikipedia(
        user_agent='SpeedrunBot/MediumProject (educational)',
        language='en'
    )


def resolve_redirect(wiki_obj, title):
    """Return the canonical Wikipedia title for *title*, following redirects.

    Falls back to the original title string if the page does not exist.
    """
    page = wiki_obj.page(title)
    if page.exists():
        return page.title
    return title


def get_valid_links(page_obj):
    """Return a list of plain article titles linked from *page_obj*.

    Filters out namespace links (anything containing ':'), which covers
    Category:, File:, Wikipedia:, Template:, etc.
    Returns an empty list if the page does not exist or the API call fails.
    """
    links = []
    try:
        if not page_obj.exists():
            return []
        for title in page_obj.links.keys():
            if ":" not in title:
                links.append(title)
    except Exception as e:
        logger.warning("Failed to retrieve links for page '%s': %s", page_obj.title, e)
    return links


# ---------------------------------------------------------------------------
# Page-level link cache
# ---------------------------------------------------------------------------

class LinkCache:
    """In-memory cache mapping canonical article title → filtered link list.

    One cache instance should be created per search session (or shared across
    all algorithms in a compare-all run) so that each Wikipedia page is fetched
    at most once per session regardless of how many algorithms visit it.

    The cache stores the full unsliced link list.  Callers apply their own
    max_links slice so the cache remains useful regardless of the caller's limit.

    Thread safety: not thread-safe.  Streamlit runs each user session in a
    single thread, so this is acceptable.
    """

    def __init__(self):
        self._store: Dict[str, List[str]] = {}
        self.hits   = 0   # number of times a cached result was returned
        self.misses = 0   # number of live API calls made

    def get_links(self, wiki, title: str) -> List[str]:
        """Return filtered links for *title*, fetching from Wikipedia if needed."""
        if title in self._store:
            self.hits += 1
            return self._store[title]

        self.misses += 1
        page = wiki.page(title)
        links = get_valid_links(page)
        self._store[title] = links
        logger.debug("Cache miss for '%s': fetched %d links", title, len(links))
        return links

    def __len__(self):
        return len(self._store)
