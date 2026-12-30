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

# Reporters named in the transcript, either where the President calls on them
# ("Helen [Helen Thomas, United Press International]") or in a question
# attribution. Collected per document so that a later turn labelled
# "Ms. Thomas." is recognised as a reporter rather than an aide.
_RE_BRACKET_NAME = re.compile(r"\[([^\[\]]{3,80})\]")
# Attribution inside a question turn: "Kenneth Scheibel, Gannett Newspapers:"
# or a bare "Helen Thomas:". The comma form requires the comma, and the bare
# form requires every token to be capitalised. An earlier version made the
# comma optional, which matched the opening clause of questions like
# "Q. If I could just follow that up: ..." and silently deleted those words
# from the question side, the very thing the analysis controls for.
_RE_ATTRIBUTION = re.compile(
    r"^\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3}"
    r",\s*[A-Z][A-Za-z .'\-&]{2,40})\s*:\s*"
    r"|^\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,2})\s*:\s+(?=[A-Z])"
)

PRESIDENT = "PAR"   # the person under study, in CHAT's speaker vocabulary
REPORTER = "INV"    # the interviewer
OTHER = "OTH"

# Segments of a conference. Most presidents open by reading a prepared
# statement, which is written text delivered aloud, often drafted by staff. Its
# vocabulary and fluency say nothing about the speaker's spontaneous language,
# so mixing it into the features dilutes exactly the signal we are after. Worse,
# the length and frequency of prepared openings changed over Reagan's terms, so
# leaving them in builds a confound into the outcome variable itself, where no
# covariate can reach it.
OPENING = "opening"  # prepared remarks, before questions begin
QA = "qa"            # spontaneous answers to reporters' questions

# Explicit handoffs from statement to questions. Used only to close an opening
# that has not already been closed by the first question.
_RE_HANDOFF = re.compile(
    r"\b(?:"
    r"(?:I|we)\s+(?:will|shall|'ll)\s+(?:now\s+)?(?:be\s+glad\s+to\s+|be\s+happy\s+to\s+)?"
    r"(?:take|entertain|answer)\s+(?:your\s+)?questions"
    r"|(?:now\s+)?(?:I|we)\s+(?:will|'ll)\s+(?:start|begin)\s+(?:with\s+)?the\s+questions"
    r"|(?:we|let\s+us|let's)\s+(?:will\s+)?(?:start|begin)\s+the\s+questions"
    r"|(?:glad|happy|ready)\s+to\s+take\s+(?:your\s+)?questions"
    r"|(?:first|now)\s+question"
    r"|go\s+(?:a)?head\s+with\s+(?:the\s+)?questions"
    r")\b",
    re.I,
)


@dataclass
class Turn:
    speaker: str
    text: str
    attribution: str | None = None
    segment: str = OPENING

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
    headings: list[str] = field(default_factory=list)

    def speaker_turns(self, speaker: str, segment: str | None = None) -> list[Turn]:
        """Turns by speaker, optionally restricted to one segment.

        ``segment=None`` returns the whole conference, which is right for
        descriptive counts and wrong for the language features: use
        ``segment=QA`` for those, so prepared remarks stay out.
        """
        return [
            t for t in self.turns
            if t.speaker == speaker and (segment is None or t.segment == segment)
        ]

    @property
    def n_questions(self) -> int:
        return len(self.speaker_turns(REPORTER))

    @property
    def president_words(self) -> int:
        return sum(t.n_words for t in self.speaker_turns(PRESIDENT))

    # --- prepared vs spontaneous -------------------------------------------

    @property
    def opening_turns(self) -> list[Turn]:
        return self.speaker_turns(PRESIDENT, OPENING)

    @property
    def qa_turns(self) -> list[Turn]:
        return self.speaker_turns(PRESIDENT, QA)

    @property
    def opening_words(self) -> int:
        """Length of the prepared statement.

        Kept as a covariate in its own right: if presidents began reading
        longer or shorter statements over a term, that is a change in the
        event, not in the speaker, and it belongs in the model rather than in
        the outcome.
        """
        return sum(t.n_words for t in self.opening_turns)

    @property
    def qa_words(self) -> int:
        return sum(t.n_words for t in self.qa_turns)

    @property
    def opening_share(self) -> float:
        """Fraction of the President's words that were prepared remarks."""
        total = self.president_words
        return self.opening_words / total if total else 0.0

    @property
    def has_opening(self) -> bool:
        return self.opening_words > 0

    @property
    def reporter_words(self) -> int:
        return sum(t.n_words for t in self.speaker_turns(REPORTER))

    @property
    def mean_question_words(self) -> float:
        qs = self.speaker_turns(REPORTER)
        return sum(t.n_words for t in qs) / len(qs) if qs else 0.0

    @property
    def mean_answer_words(self) -> float:
        a = self.qa_turns or self.speaker_turns(PRESIDENT)
        return sum(t.n_words for t in a) / len(a) if a else 0.0

    def to_transcript(self, segment: str | None = QA) -> Transcript:
        """Convert to a Transcript so the shared feature layer applies.

        Each paragraph becomes one utterance. That is the right granularity
        here: sentence splitting on decades-old transcribed speech is
        unreliable, and paragraph breaks in APP transcripts track turn
        structure rather than syntax.

        ``segment`` defaults to ``QA``: only spontaneous answers reach the
        feature layer, because a prepared statement is written text read aloud
        and its vocabulary belongs to whoever drafted it. Pass ``None`` for the
        whole conference, or ``OPENING`` to study the statements themselves.
        Reporter turns are always kept, since the analysis needs the question
        side to build its covariates.
        """
        meta = {
            "group": self.president,
            "age": "",
            "sex": "",
            "education": "",
            "custom": "",
        }
        turns = [
            t for t in self.turns
            if t.speaker != PRESIDENT or segment is None or t.segment == segment
        ]
        return from_turns(
            [(t.speaker, t.text) for t in turns],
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

    paragraphs = [
        p.get_text(" ", strip=True).replace("‐", "-").replace("‑", "-")
        for p in content.find_all("p")
    ]
    reporter_names = _collect_reporter_names(paragraphs)

    current = PRESIDENT  # APP transcripts open with the President in most cases
    segment = OPENING     # until questions begin
    for raw in paragraphs:
        if not raw:
            continue
        if _RE_EDITORIAL.match(raw):
            continue  # "[Laughter]", "[At this point ...]" are not speech
        if _is_topic_heading(raw):
            pc.headings.append(raw)
            continue  # an editor's subject heading, not anybody's speech

        attribution = None

        if m := _RE_PRESIDENT.match(raw):
            current = PRESIDENT
            body = raw[m.end():]
        elif m := _RE_QUESTION.match(raw):
            current = REPORTER
            # The first question ends the prepared remarks. This structural cue
            # is the reliable one; wording cues below are only a fallback for
            # the rare transcript that signals the handoff and then continues.
            segment = QA
            body = raw[m.end():]
            if a := _RE_ATTRIBUTION.match(body):
                attribution = (a.group(1) or a.group(2)).strip()
                body = body[a.end():]
        elif m := _RE_OTHER_SPEAKER.match(raw):
            attribution = (m.group(1) or m.group(2)).strip()
            surname = attribution.split()[-1].strip(".'-").lower()
            # A named speaker introduced earlier as a journalist is a reporter
            # asking a follow-up, not a third party. Anyone else (a press
            # secretary, a cabinet member) stays OTHER.
            current = REPORTER if surname in reporter_names else OTHER
            if current == REPORTER:
                segment = QA
            body = raw[m.end():]
        else:
            body = raw  # continuation of the current speaker

        body = body.strip()
        if not body:
            continue

        # Merge a continuation into the preceding turn so multi-paragraph
        # answers stay one turn for per-turn measures. A continuation inherits
        # the segment of the turn it joins, so a handoff detected mid-statement
        # cannot retroactively relabel the prepared remarks before it.
        if (pc.turns and pc.turns[-1].speaker == current
                and attribution is None and not _is_new_turn_marker(raw)):
            pc.turns[-1].text += " " + body
        else:
            pc.turns.append(Turn(speaker=current, text=body,
                                 attribution=attribution, segment=segment))

        # A spoken handoff closes the opening for whatever follows. Checked
        # after the turn is stored so the sentence containing the handoff stays
        # in the prepared remarks, where it was spoken.
        if segment == OPENING and _RE_HANDOFF.search(body):
            segment = QA

    return pc


def _is_topic_heading(raw: str) -> bool:
    """True for an editorial topic heading such as "U.S. Relations with Iran".

    APP transcripts break long conferences up with subject headings, written as
    bare short paragraphs with no speaker label. They are the editor's words,
    not the speaker's, and left in they merge into whichever turn precedes
    them, adding vocabulary nobody said. They are recognised by shape: short,
    no sentence-ending punctuation, and mostly capitalised words.
    """
    s = raw.strip()
    if not s or s.endswith((".", "!", "?", ":", ";", ",")):
        return False
    words = s.split()
    if not 1 <= len(words) <= 10:
        return False
    if _is_new_turn_marker(s):
        return False
    # Ignore short function words when judging capitalisation: headings are
    # written "U.S. Relations with Iran", not "U.S. Relations With Iran".
    significant = [w for w in words if len(w) > 3]
    if not significant:
        return False
    capped = sum(1 for w in significant if w[:1].isupper())
    return capped / len(significant) >= 0.75


def _collect_reporter_names(paragraphs: list[str]) -> set[str]:
    """Surnames of reporters named anywhere in this transcript.

    Two sources: a bracketed introduction where the President calls on someone,
    and the attribution line on a question. Without this, a follow-up turn
    labelled "Ms. Thomas." is read as a third party and its words are dropped
    from the question-side covariates that the whole analysis controls for.
    """
    names: set[str] = set()

    def add(full: str) -> None:
        person = full.split(",")[0].strip()
        parts = [w for w in re.split(r"\s+", person) if w]
        if 2 <= len(parts) <= 4:
            surname = parts[-1].strip(".'-")
            if len(surname) > 2 and surname[:1].isupper():
                names.add(surname.lower())

    for raw in paragraphs:
        for m in _RE_BRACKET_NAME.finditer(raw):
            inner = m.group(1)
            # A bracketed introduction names an outlet; editorial notes such as
            # "[Laughter]" or "[At this point ...]" do not.
            if "," in inner and not inner.lower().startswith(("at this point", "laughter")):
                add(inner)
        body = raw
        if m := _RE_QUESTION.match(body):
            if a := _RE_ATTRIBUTION.match(body[m.end():]):
                add(a.group(1) or a.group(2))
    return names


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
