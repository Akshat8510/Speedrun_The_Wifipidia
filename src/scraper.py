# src/scraper.py
import logging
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
