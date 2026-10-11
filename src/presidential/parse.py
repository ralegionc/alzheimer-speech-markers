"""Parse American Presidency Project news-conference pages into speaker turns.

APP document pages carry the transcript in ``div.field-docs-content`` as a run
of ``<p>`` tags, with the speaker marked inline at the start of a paragraph::

    THE PRESIDENT. My apologies for being a little early; ...
    Q. Kenneth Scheibel, Gannett Newspapers: Mr. President, a number of ...

A paragraph with no marker continues the previous speaker, which matters: the
President's long answers routinely run over several paragraphs, and treating
each as a new turn would wreck every per-turn measure.

Separating reporters from the President is the whole point of this module. The
2024 critique of the Reagan analysis argues that his apparent decline in unique
words tracks changes in how reporters questioned him, not changes in him. You
cannot test that claim without the question side of the transcript, so the
parser keeps both and the feature layer reads them independently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from src.data.chat_parser import Transcript, from_turns

# Speaker markers at the start of a paragraph.
# The President: "THE PRESIDENT." and its variants.
_RE_PRESIDENT = re.compile(
    r"^\s*(?:THE\s+PRESIDENT|The\s+President)\s*[.:]\s*", re.I
)
# A question. Usually "Q." or "Q:", but a bare "Q" before the question text also
# occurs. The lookahead on the bare form requires a following capital letter so
# an ordinary sentence cannot be mistaken for a speaker label, and Q is matched
# case-sensitively so a word like "quite" at a paragraph start is unaffected.
_RE_QUESTION = re.compile(r"^\s*Q(?:\s*[.:]|\s+(?=[A-Z]))\s*")
# Named non-president speakers. Two conventions appear in APP transcripts, and
# both must be caught: an aide is written mixed-case with a colon
# ("Mr. Hagerty: Four o'clock.") while formal speakers appear in caps
# ("SECRETARY BAKER."). Missing either one silently credits someone else's
# words to the President, which contaminates every downstream feature.
_TITLES = r"MR|MRS|MS|DR|SECRETARY|GENERAL|SENATOR|GOVERNOR|ADMIRAL|AMBASSADOR"
_RE_OTHER_SPEAKER = re.compile(
    # caps form, terminator may be . or :
    rf"^\s*((?:{_TITLES})\.?\s+[A-Z][A-Z'\-]+)\s*[.:]\s*"
    # mixed-case form, colon required so ordinary prose ("Dr. Smith said ...")
    # is not mistaken for a speaker label
    rf"|^\s*((?:{_TITLES})\.?\s+[A-Z][A-Za-z'\-]+)\s*:\s*",
    re.I,
)
# Editorial interjections the transcriber added, not speech.
_RE_EDITORIAL = re.compile(r"^\s*\[.*\]\s*$")
# Attribution inside a question turn: "Kenneth Scheibel, Gannett Newspapers:"
_RE_ATTRIBUTION = re.compile(r"^\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3},?"
                             r"\s*[A-Z][A-Za-z .'\-&]{2,40})\s*:\s*")

PRESIDENT = "PAR"   # the person under study, in CHAT's speaker vocabulary
REPORTER = "INV"    # the interviewer
OTHER = "OTH"


@dataclass
class Turn:
    speaker: str
    text: str
    attribution: str | None = None

    @property
    def n_words(self) -> int:
        return len(self.text.split())


@dataclass
class PressConference:
    """One news conference: metadata plus speaker-attributed turns."""

    url: str
    title: str = ""
    president: str = ""
    conf_date: date | None = None
    turns: list[Turn] = field(default_factory=list)
    source_path: str | None = None

    def speaker_turns(self, speaker: str) -> list[Turn]:
        return [t for t in self.turns if t.speaker == speaker]

    @property
    def n_questions(self) -> int:
        return len(self.speaker_turns(REPORTER))

    @property
    def president_words(self) -> int:
        return sum(t.n_words for t in self.speaker_turns(PRESIDENT))

    @property
    def reporter_words(self) -> int:
        return sum(t.n_words for t in self.speaker_turns(REPORTER))

    @property
    def mean_question_words(self) -> float:
        qs = self.speaker_turns(REPORTER)
        return sum(t.n_words for t in qs) / len(qs) if qs else 0.0

    @property
    def mean_answer_words(self) -> float:
        a = self.speaker_turns(PRESIDENT)
        return sum(t.n_words for t in a) / len(a) if a else 0.0

    def to_transcript(self) -> Transcript:
        """Convert to a Transcript so the shared feature layer applies.

        Each paragraph becomes one utterance. That is the right granularity
        here: sentence splitting on decades-old transcribed speech is
        unreliable, and paragraph breaks in APP transcripts track turn
        structure rather than syntax.
        """
        meta = {
            "group": self.president,
            "age": "",
            "sex": "",
            "education": "",
            "custom": "",
        }
        return from_turns(
            [(t.speaker, t.text) for t in self.turns],
            path=self.url,
            meta=meta,
        )


def _extract_meta(soup: BeautifulSoup) -> tuple[str, str, date | None]:
    title_el = soup.select_one("div.field-ds-doc-title, h1")
    title = title_el.get_text(" ", strip=True) if title_el else ""

    person_el = soup.select_one("div.field-docs-person")
    president = ""
    if person_el:
        raw = person_el.get_text(" ", strip=True)
        # "Dwight D. Eisenhower 34th President of the United States: 1953 - 1961 ..."
        m = re.match(r"\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3}?)\s+\d+(?:st|nd|rd|th)\s+President",
                     raw)
        president = m.group(1).strip() if m else raw.split("  ")[0].strip()

    conf_date = None
    date_el = soup.select_one("div.field-docs-start-date-time, span.date-display-single")
    if date_el:
        txt = date_el.get_text(" ", strip=True)
        for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
            try:
                conf_date = datetime.strptime(txt, fmt).date()
                break
            except ValueError:
                continue
    return title, president, conf_date


def parse_html(html: str, url: str = "", source_path: str | None = None) -> PressConference:
    """Parse one APP document page into a :class:`PressConference`."""
    soup = BeautifulSoup(html, "lxml")
    title, president, conf_date = _extract_meta(soup)
    pc = PressConference(url=url, title=title, president=president,
                         conf_date=conf_date, source_path=source_path)

    content = soup.select_one("div.field-docs-content")
    if content is None:
        return pc

    current = PRESIDENT  # APP transcripts open with the President in most cases
    for p in content.find_all("p"):
        raw = p.get_text(" ", strip=True)
        raw = raw.replace("‐", "-").replace("‑", "-")
        if not raw:
            continue
        if _RE_EDITORIAL.match(raw):
            continue  # "[Laughter]", "[At this point ...]" are not speech

        attribution = None

        if m := _RE_PRESIDENT.match(raw):
            current = PRESIDENT
            body = raw[m.end():]
        elif m := _RE_QUESTION.match(raw):
            current = REPORTER
            body = raw[m.end():]
            if a := _RE_ATTRIBUTION.match(body):
                attribution = a.group(1).strip()
                body = body[a.end():]
        elif m := _RE_OTHER_SPEAKER.match(raw):
            current = OTHER
            attribution = (m.group(1) or m.group(2)).strip()
            body = raw[m.end():]
        else:
            body = raw  # continuation of the current speaker

        body = body.strip()
        if not body:
            continue

        # Merge a continuation into the preceding turn so multi-paragraph
        # answers stay one turn for per-turn measures.
        if (pc.turns and pc.turns[-1].speaker == current
                and attribution is None and not _is_new_turn_marker(raw)):
            pc.turns[-1].text += " " + body
        else:
            pc.turns.append(Turn(speaker=current, text=body,
                                 attribution=attribution))

    return pc


def _is_new_turn_marker(raw: str) -> bool:
    return bool(
        _RE_PRESIDENT.match(raw) or _RE_QUESTION.match(raw)
        or _RE_OTHER_SPEAKER.match(raw)
    )


def parse_file(path: str | Path) -> PressConference:
    p = Path(path)
    html = p.read_text(encoding="utf-8", errors="replace")
    return parse_html(html, url=f"file://{p.name}", source_path=str(p))


def parse_dir(root: str | Path, pattern: str = "*.html") -> list[PressConference]:
    """Parse every cached page under ``root``, newest-first by conference date."""
    out: list[PressConference] = []
    for f in sorted(Path(root).glob(pattern)):
        try:
            pc = parse_file(f)
        except Exception as e:
            print(f"  ! failed {f.name}: {e}")
            continue
        if not pc.turns:
            print(f"  ! no transcript content in {f.name}")
            continue
        out.append(pc)
    return sorted(out, key=lambda c: (c.conf_date or date.min))
