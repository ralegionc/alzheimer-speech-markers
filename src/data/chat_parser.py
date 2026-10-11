"""Parser for CHAT-format transcripts (TalkBank / DementiaBank Pitt corpus).

CHAT is the CHILDES/TalkBank annotation format. A Pitt corpus file looks like::

    @Begin
    @Languages:	eng
    @Participants:	PAR Participant, INV Investigator
    @ID:	eng|Pitt|PAR|67;|female|ProbableAD|||Participant|18||
    @ID:	eng|Pitt|INV|||||Investigator|||
    *INV:	okay . tell me everything you see going on in that picture .
    *PAR:	well &uh [/] there is a young boy uh [//] getting a cookie jar .
    %mor:	co|well n|boy
    *PAR:	and it is a stool and he is in +...
    @End

The annotation is dense, and most of it is signal rather than noise: ``[/]``
marks a repetition, ``[//]`` a retracing (self-correction), ``&uh`` a filler,
``(..)`` a pause, ``xxx`` unintelligible speech. Those are exactly the
disfluency markers that discriminate AD speech, so we count them first and
only then strip them to produce a clean word sequence for lexical measures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

NAK = "\x15"  # timestamp delimiter in CHAT media bullets

# @ID tier field order, per the CHAT manual.
ID_FIELDS = [
    "language", "corpus", "code", "age", "sex", "group",
    "race", "ses", "role", "education", "custom",
]


@dataclass
class Utterance:
    """One ``*SPEAKER:`` line, with annotation counts kept apart from words."""

    speaker: str
    raw: str
    words: list[str] = field(default_factory=list)
    start_ms: int | None = None
    end_ms: int | None = None
    n_fillers: int = 0
    n_repetitions: int = 0
    n_retracings: int = 0
    n_unintelligible: int = 0
    n_pauses: int = 0
    n_short_pauses: int = 0
    n_long_pauses: int = 0
    trailing_off: bool = False
    interrupted: bool = False

    @property
    def n_words(self) -> int:
        return len(self.words)

    @property
    def duration_ms(self) -> int | None:
        if self.start_ms is None or self.end_ms is None:
            return None
        return self.end_ms - self.start_ms


@dataclass
class Transcript:
    """A parsed .cha file: participant metadata plus utterances."""

    path: str
    utterances: list[Utterance] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)
    participants: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def meta(self) -> dict[str, str]:
        """Metadata for the participant of interest (PAR)."""
        return self.participants.get("PAR", {})

    @property
    def group(self) -> str | None:
        return self.meta.get("group") or None

    @property
    def label(self) -> int | None:
        """1 = AD spectrum, 0 = control, None = unknown.

        Pitt uses ProbableAD / PossibleAD / Control / MCI / Vascular / Memory.
        Only the AD-spectrum and control labels get a binary value; everything
        else stays None so ambiguous groups cannot silently pollute a
        case-control benchmark.
        """
        g = (self.group or "").lower()
        if g in {"probablead", "possiblead", "ad", "dementia"}:
            return 1
        if g in {"control", "hc", "healthy"}:
            return 0
        return None

    @property
    def age(self) -> float | None:
        """CHAT ages are ``years;months.days``; return decimal years."""
        m = re.match(r"(\d+)(?:;(\d*)(?:\.(\d*))?)?", self.meta.get("age", ""))
        if not m or not m.group(1):
            return None
        months = int(m.group(2)) if m.group(2) else 0
        return int(m.group(1)) + months / 12.0

    @property
    def sex(self) -> str | None:
        return self.meta.get("sex") or None

    @property
    def education(self) -> float | None:
        try:
            return float(self.meta.get("education", "").strip())
        except ValueError:
            return None

    @property
    def mmse(self) -> float | None:
        """Pitt stores MMSE in the @ID custom field for many files."""
        m = re.search(r"\d+(?:\.\d+)?", self.meta.get("custom", "").strip())
        if not m:
            return None
        val = float(m.group(0))
        return val if 0 <= val <= 30 else None

    def speaker_utterances(self, speaker: str = "PAR") -> list[Utterance]:
        return [u for u in self.utterances if u.speaker == speaker]

    def words(self, speaker: str = "PAR") -> list[str]:
        return [w for u in self.speaker_utterances(speaker) for w in u.words]

    def text(self, speaker: str = "PAR") -> str:
        return " ".join(self.words(speaker))


_RE_TIMESTAMP = re.compile(NAK + r"(\d+)_(\d+)" + NAK)
_RE_SCOPED_REPEAT = re.compile(r"<[^<>]*>\s*\[/\]")
_RE_SCOPED_RETRACE = re.compile(r"<[^<>]*>\s*\[//+\]")
_RE_WORD_REPEAT = re.compile(r"\S+\s*\[/\]")
_RE_WORD_RETRACE = re.compile(r"\S+\s*\[//+\]")
# A filler is &uh / &-um / &+w, but NOT an event (&=laughs) or a phonological
# fragment code (&*). The lookahead keeps those out of the filler count instead
# of subtracting them afterwards, which previously double-discounted them.
_RE_FILLER = re.compile(r"&(?![=*])[-+]?[a-zA-Z]+")
_RE_EVENT = re.compile(r"&=\S+")
_RE_REPLACEMENT = re.compile(r"\S+\s*\[:\s*([^\]]*)\]")
_RE_BRACKET = re.compile(r"\[[^\[\]]*\]")
_RE_PAREN_PAUSE = re.compile(r"\((\.+)\)")
_RE_PAUSE_TIMED = re.compile(r"\((\d+(?:\.\d+)?)\)")
_RE_PARENS_OMIT = re.compile(r"\(([^()]*)\)")
_RE_POSTCODE = re.compile(r"\[\+[^\]]*\]")
_RE_SPECIAL_FORM = re.compile(r"@[a-zA-Z:]+")
_RE_PUNCT = re.compile(r"[,\"!?.;:/\\+^~=<>_“”]")
_RE_WS = re.compile(r"\s+")

_UNINTELLIGIBLE = {"xxx", "yyy", "www", "xx", "yy"}


def _clean_words(raw: str) -> tuple[list[str], dict]:
    """Strip CHAT annotation, returning clean words plus annotation counts."""
    counts = {
        "n_fillers": 0, "n_repetitions": 0, "n_retracings": 0,
        "n_unintelligible": 0, "n_pauses": 0,
        "n_short_pauses": 0, "n_long_pauses": 0,
    }
    s = raw

    # Counts are taken before the markers are removed.
    counts["n_repetitions"] = len(re.findall(r"\[/\](?!/)", s))
    counts["n_retracings"] = len(re.findall(r"\[//+\]", s))
    counts["n_fillers"] = len(_RE_FILLER.findall(s))

    for dots in _RE_PAREN_PAUSE.findall(s):
        counts["n_pauses"] += 1
        if len(dots) >= 3:
            counts["n_long_pauses"] += 1
        else:
            counts["n_short_pauses"] += 1
    for secs in _RE_PAUSE_TIMED.findall(s):
        counts["n_pauses"] += 1
        if float(secs) >= 1.0:
            counts["n_long_pauses"] += 1
        else:
            counts["n_short_pauses"] += 1

    trailing = "+..." in s
    interrupted = "+/." in s or "+//." in s

    # A replacement [: word] means the spoken form was an error; keep the
    # intended word and drop the error token.
    s = _RE_REPLACEMENT.sub(r"\1", s)

    # Drop the material that a repetition/retracing marker scopes over. It is
    # already counted, and keeping it would inflate word counts and deflate TTR.
    s = _RE_SCOPED_REPEAT.sub(" ", s)
    s = _RE_SCOPED_RETRACE.sub(" ", s)
    s = _RE_WORD_REPEAT.sub(" ", s)
    s = _RE_WORD_RETRACE.sub(" ", s)

    s = _RE_TIMESTAMP.sub(" ", s)
    s = _RE_EVENT.sub(" ", s)
    s = _RE_FILLER.sub(" ", s)
    s = _RE_POSTCODE.sub(" ", s)
    s = _RE_BRACKET.sub(" ", s)
    s = _RE_PAREN_PAUSE.sub(" ", s)
    s = _RE_PAUSE_TIMED.sub(" ", s)
    s = _RE_PARENS_OMIT.sub(r"\1", s)  # (be)cause -> because
    s = _RE_SPECIAL_FORM.sub("", s)
    s = _RE_PUNCT.sub(" ", s)
    s = s.replace("&", " ")

    words: list[str] = []
    for tok in _RE_WS.split(s.strip()):
        if not tok:
            continue
        t = tok.lower().strip("-")
        if not t:
            continue
        if t in _UNINTELLIGIBLE:
            counts["n_unintelligible"] += 1
            continue
        if not re.search(r"[a-z]", t):
            continue
        words.append(t)

    counts["trailing_off"] = trailing
    counts["interrupted"] = interrupted
    return words, counts


def parse_cha(path: str | Path, encoding: str = "utf-8") -> Transcript:
    """Parse one .cha file into a :class:`Transcript`."""
    p = Path(path)
    try:
        text = p.read_text(encoding=encoding)
    except UnicodeDecodeError:
        text = p.read_text(encoding="latin-1")

    tr = Transcript(path=str(p))

    # Continuation lines in CHAT are indented; join them onto their owner.
    logical: list[str] = []
    for line in text.splitlines():
        if line[:1] in ("\t", " ") and logical:
            logical[-1] += " " + line.strip()
        else:
            logical.append(line.rstrip())

    for line in logical:
        if not line.strip():
            continue

        if line.startswith("@"):
            key, _, val = line[1:].partition(":")
            key, val = key.strip(), val.strip()
            if key == "ID":
                parts = val.split("|")
                rec = {
                    ID_FIELDS[i]: parts[i].strip()
                    for i in range(min(len(parts), len(ID_FIELDS)))
                }
                code = rec.get("code", "").strip()
                if code:
                    tr.participants[code] = rec
            elif key:
                tr.headers[key] = val
            continue

        if line.startswith("%"):
            continue  # dependent tiers (%mor, %gra, %com): not used yet

        if line.startswith("*"):
            head, _, body = line[1:].partition(":")
            ts = _RE_TIMESTAMP.search(body)
            words, counts = _clean_words(body)
            tr.utterances.append(
                Utterance(
                    speaker=head.strip().upper(),
                    raw=body.strip(),
                    words=words,
                    start_ms=int(ts.group(1)) if ts else None,
                    end_ms=int(ts.group(2)) if ts else None,
                    n_fillers=counts["n_fillers"],
                    n_repetitions=counts["n_repetitions"],
                    n_retracings=counts["n_retracings"],
                    n_unintelligible=counts["n_unintelligible"],
                    n_pauses=counts["n_pauses"],
                    n_short_pauses=counts["n_short_pauses"],
                    n_long_pauses=counts["n_long_pauses"],
                    trailing_off=counts["trailing_off"],
                    interrupted=counts["interrupted"],
                )
            )

    return tr


def from_turns(
    turns: list[tuple[str, str]],
    path: str = "<turns>",
    meta: dict[str, str] | None = None,
) -> Transcript:
    """Build a Transcript from (speaker, raw_text) pairs.

    Lets non-CHAT sources reuse the feature layer. Speaker codes follow the
    CHAT convention the rest of the code expects: ``PAR`` for the person being
    studied, ``INV`` for the interviewer. Raw text still goes through
    ``_clean_words``, so any CHAT-style annotation present is honoured and
    plain prose passes through unharmed.
    """
    tr = Transcript(path=path)
    if meta:
        tr.participants["PAR"] = dict(meta)
    for speaker, text in turns:
        words, counts = _clean_words(text)
        tr.utterances.append(
            Utterance(
                speaker=speaker.upper(),
                raw=text.strip(),
                words=words,
                n_fillers=counts["n_fillers"],
                n_repetitions=counts["n_repetitions"],
                n_retracings=counts["n_retracings"],
                n_unintelligible=counts["n_unintelligible"],
                n_pauses=counts["n_pauses"],
                n_short_pauses=counts["n_short_pauses"],
                n_long_pauses=counts["n_long_pauses"],
                trailing_off=counts["trailing_off"],
                interrupted=counts["interrupted"],
            )
        )
    return tr


def parse_corpus(root: str | Path, pattern: str = "**/*.cha") -> list[Transcript]:
    """Parse every .cha under ``root``, reporting files that fail."""
    out: list[Transcript] = []
    for f in sorted(Path(root).glob(pattern)):
        try:
            out.append(parse_cha(f))
        except Exception as e:  # keep going, report per file
            print(f"  ! failed {f.name}: {e}")
    return out
