"""Discover news-conference URLs from the American Presidency Project.

The advanced search takes a president id and a document-category id:

    /advanced-search?person2=<id>&category2[]=73&items_per_page=100&page=<n>

Category 73 is "News Conferences". The ids come from the search form's own
select elements, so they are the site's values rather than guesses. Reagan is
200296 and George H.W. Bush is 200297; the Reagan query returns 46 conferences,
which matches the count the published analyses use and is a useful check that
the filter is right.

Not every news conference is comparable to the others, so each row is
classified rather than silently pooled:

``solo``             the President alone, taking questions from the usual press
                     corps. These are the comparable ones.
``joint_leader``     held with a foreign head of state or government. Two
                     principals, often interpreters, and questions split
                     between delegations: a different speech event.
``special_audience`` regional reporters, foreign journalists, visiting
                     correspondents. The President is alone, but the question
                     pool is unusual, and the question side is exactly what the
                     analysis controls for.

Only ``solo`` is fetched by default. The others stay in the manifest so the
choice is visible and reversible instead of hidden in a download script.
"""

from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src.presidential.fetch import (
    BASE, CRAWL_DELAY_SECONDS, PolitenessError, _check_user_agent,
)

SEARCH_PATH = "/advanced-search"
CATEGORY_NEWS_CONFERENCES = 73

# Ids read from the search form's own <select name="person2">.
PRESIDENT_IDS: dict[str, int] = {
    "reagan": 200296,
    "bush": 200297,          # George H. W. Bush
    "eisenhower": 200290,
    "carter": 200295,
    "clinton": 200298,
    "gw_bush": 200299,
    "obama": 200300,
}

# A second principal: "With President Mitterrand", "With French President
# Mitterrand", "Joint News Conference ...". The optional adjective matters,
# since "With French President" does not match a bare "with president".
_RE_JOINT = re.compile(
    r"\bjoint\b"
    r"|\bwith\s+(?:\w+\s+){0,3}"
    r"(?:president|prime\s+minister|chancellor|king|queen|premier|chairman|"
    r"secretary[- ]general|president-elect|crown\s+prince|taoiseach)\b"
    r"|\bfollowing\s+discussions\s+with\b",
    re.I,
)

# The President alone, but in front of an unusual press pool.
_RE_SPECIAL_AUDIENCE = re.compile(
    r"regional\s+reporters"
    r"|foreign\s+(?:journalists|correspondents)"
    r"|before\s+foreign\s+correspondents"
    r"|journalists\s+from"
    r"|with\s+(?:the\s+)?(?:drug\s+summit\s+participants|journalists)"
    r"|editors|publishers|broadcasters",
    re.I,
)

SOLO = "solo"
JOINT = "joint_leader"
SPECIAL = "special_audience"


def classify(title: str) -> str:
    """Classify a conference from its title."""
    if _RE_JOINT.search(title):
        return JOINT
    if _RE_SPECIAL_AUDIENCE.search(title):
        return SPECIAL
    return SOLO


@dataclass
class Record:
    url: str
    date: str
    title: str
    kind: str
    president: str


_RE_DATE = re.compile(r"([A-Z][a-z]{2,8}\.?\s+\d{1,2},\s+\d{4})")


def _parse_listing(html: str, president: str) -> list[Record]:
    soup = BeautifulSoup(html, "lxml")
    out: list[Record] = []
    skip = {"presidential-documents-archive-guidebook", "category-attributes"}
    seen: set[str] = set()

    for a in soup.select("a[href*='/documents/']"):
        href = (a.get("href") or "").split("?")[0].split("#")[0]
        slug = href.rstrip("/").rsplit("/", 1)[-1]
        if not slug or slug in skip or href in seen:
            continue
        seen.add(href)

        row = a.find_parent("tr") or a.find_parent(class_="views-row")
        row_text = row.get_text(" ", strip=True) if row else ""
        m = _RE_DATE.search(row_text)
        title = a.get_text(" ", strip=True)
        out.append(Record(
            url=BASE + href if href.startswith("/") else href,
            date=m.group(1) if m else "",
            title=title,
            kind=classify(title),
            president=president,
        ))
    return out


def discover(
    president: str,
    user_agent: str,
    category: int = CATEGORY_NEWS_CONFERENCES,
    max_pages: int = 10,
    delay: float = CRAWL_DELAY_SECONDS,
    verbose: bool = True,
) -> list[Record]:
    """Page through the search results for one president."""
    _check_user_agent(user_agent)
    if delay < CRAWL_DELAY_SECONDS:
        raise PolitenessError(
            f"delay={delay}s is below the site's requested Crawl-delay: "
            f"{CRAWL_DELAY_SECONDS}"
        )
    key = president.lower()
    if key not in PRESIDENT_IDS:
        raise KeyError(f"unknown president {president!r}; "
                       f"known: {sorted(PRESIDENT_IDS)}")

    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    found: list[Record] = []
    seen: set[str] = set()

    for page in range(max_pages):
        params = {
            "person2": PRESIDENT_IDS[key],
            "category2[]": category,
            "items_per_page": 100,
            "order": "field_docs_start_date_time",
            "sort": "asc",
            "page": page,
        }
        if page:
            time.sleep(delay)
        r = session.get(BASE + SEARCH_PATH, params=params, timeout=40)
        r.raise_for_status()
        rows = [x for x in _parse_listing(r.text, key) if x.url not in seen]
        if not rows:
            break
        for x in rows:
            seen.add(x.url)
        found.extend(rows)
        if verbose:
            print(f"  page {page}: +{len(rows)} (total {len(found)})")
        if len(rows) < 100:
            break

    found.sort(key=lambda x: _sort_key(x.date))
    return found


def _sort_key(datestr: str) -> tuple[int, int, int]:
    from datetime import datetime

    for fmt in ("%B %d, %Y", "%b %d, %Y", "%b. %d, %Y"):
        try:
            d = datetime.strptime(datestr, fmt)
            return (d.year, d.month, d.day)
        except ValueError:
            continue
    return (0, 0, 0)


def write_manifest(records: list[Record], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["president", "date", "kind", "title", "url"])
        for r in records:
            w.writerow([r.president, r.date, r.kind, r.title, r.url])
    return p


def read_manifest(path: str | Path, kinds: set[str] | None = None) -> list[str]:
    """Read URLs from a manifest, optionally restricted to certain kinds."""
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if kinds and row["kind"] not in kinds:
                continue
            out.append(row["url"])
    return out
