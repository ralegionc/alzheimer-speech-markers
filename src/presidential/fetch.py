"""Polite fetcher for American Presidency Project document pages.

## Read this before running it

presidency.ucsb.edu publishes a robots.txt that blocks named AI crawlers
outright, including ClaudeBot, GPTBot, CCBot and several commercial SEO bots.
For everything else it sets ``Crawl-delay: 10`` and does not disallow
``/documents/``.

This module is written for that second case: a human researcher collecting
public presidential records for a study, at one request every ten seconds,
caching each page so it is never fetched twice. It identifies itself honestly
through ``user_agent``, which you should set to something that names your
project and gives a contact address. Do not point it at a browser
user-agent string to look like ordinary traffic. The site operators asked not
to be crawled by automated AI tooling, and disguising the client to get around
that is exactly what they asked people not to do.

If you would rather not have a script touch the site at all, the offline path
is fully supported and needs no network: save the pages from your browser into
``data/raw/app/`` and the parser reads them directly. ``discover_from_saved_search``
also pulls document links out of a search-results page you saved yourself, so
discovery can happen entirely in your browser.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://www.presidency.ucsb.edu"
DEFAULT_CACHE = Path("data/raw/app")

# The site's robots.txt sets this. Do not lower it.
CRAWL_DELAY_SECONDS = 10.0

DEFAULT_USER_AGENT = (
    "SET-ME/0.1 (linguistic research on public presidential transcripts; "
    "contact: YOUR-EMAIL@example.org)"
)


class PolitenessError(RuntimeError):
    """Raised when the fetcher is configured in a way the site asked against."""


@dataclass
class FetchStats:
    requested: int = 0
    from_cache: int = 0
    downloaded: int = 0
    failed: int = 0

    def __str__(self) -> str:
        return (f"{self.requested} requested, {self.from_cache} cached, "
                f"{self.downloaded} downloaded, {self.failed} failed")


def slug_for(url: str) -> str:
    """Stable filename for a document URL."""
    path = urlparse(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] or "index"
    return re.sub(r"[^A-Za-z0-9._-]", "_", slug) + ".html"


def _check_user_agent(ua: str) -> None:
    if "SET-ME" in ua or "YOUR-EMAIL" in ua:
        raise PolitenessError(
            "Set a real user_agent naming your project and a contact address. "
            "The site blocks anonymous AI crawlers, so identifying yourself is "
            "the condition under which this access is reasonable."
        )
    low = ua.lower()
    if any(tok in low for tok in ("mozilla/", "chrome/", "safari/", "edg/")):
        raise PolitenessError(
            "Refusing to use a browser user-agent string. presidency.ucsb.edu "
            "blocks automated AI clients by name; imitating a browser to evade "
            "that is the thing they asked people not to do. Use an honest "
            "identifier, or use the offline path and save pages from your "
            "browser instead."
        )


def fetch_documents(
    urls: list[str],
    cache_dir: str | Path = DEFAULT_CACHE,
    user_agent: str = DEFAULT_USER_AGENT,
    delay: float = CRAWL_DELAY_SECONDS,
    max_downloads: int | None = None,
    timeout: int = 30,
    verbose: bool = True,
) -> tuple[list[Path], FetchStats]:
    """Fetch document pages into ``cache_dir``, skipping anything already there.

    Returns the local paths and a summary. ``max_downloads`` caps new network
    requests per run, so a large collection can be gathered over several
    sessions rather than in one burst.
    """
    _check_user_agent(user_agent)
    if delay < CRAWL_DELAY_SECONDS:
        raise PolitenessError(
            f"delay={delay}s is below the Crawl-delay: {CRAWL_DELAY_SECONDS} "
            "that this site's robots.txt requests."
        )

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    stats = FetchStats()
    paths: list[Path] = []
    session = requests.Session()
    session.headers["User-Agent"] = user_agent

    for url in urls:
        stats.requested += 1
        if not url.startswith("http"):
            url = urljoin(BASE, url)
        dest = cache / slug_for(url)

        if dest.exists() and dest.stat().st_size > 0:
            stats.from_cache += 1
            paths.append(dest)
            continue

        if max_downloads is not None and stats.downloaded >= max_downloads:
            if verbose:
                print(f"  reached max_downloads={max_downloads}; stopping")
            break

        if stats.downloaded > 0:
            time.sleep(delay)  # only between actual network requests

        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
        except Exception as e:
            stats.failed += 1
            if verbose:
                print(f"  ! {url}: {type(e).__name__}: {e}")
            continue

        dest.write_text(r.text, encoding="utf-8")
        stats.downloaded += 1
        paths.append(dest)
        if verbose:
            print(f"  [{stats.downloaded}] {dest.name}")

    return paths, stats


def discover_from_saved_search(html_path: str | Path) -> list[str]:
    """Extract document URLs from a search-results page you saved yourself.

    This is the recommended discovery route. Run the search in your own browser
    on the Presidency Project's advanced search (filter by president and by the
    news-conference category, and raise the items-per-page), save the results
    page, then point this at the saved file. No automated searching happens, and
    the tool only ever fetches the documents you selected.
    """
    soup = BeautifulSoup(Path(html_path).read_text(encoding="utf-8", errors="replace"),
                         "lxml")
    seen: dict[str, None] = {}
    skip = {"presidential-documents-archive-guidebook", "category-attributes"}
    for a in soup.select("a[href*='/documents/']"):
        href = (a.get("href") or "").split("?")[0].split("#")[0]
        if not href:
            continue
        slug = href.rstrip("/").rsplit("/", 1)[-1]
        if slug in skip or not slug:
            continue
        seen.setdefault(urljoin(BASE, href), None)
    return list(seen)


def read_manifest(path: str | Path) -> list[str]:
    """Read a newline-delimited list of URLs, ignoring blanks and # comments."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out
