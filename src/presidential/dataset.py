"""Turn parsed press conferences into a per-conference feature table."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from src.features.linguistic import extract_features
from src.presidential.parse import (
    OTHER, PRESIDENT, QA, REPORTER, PressConference, parse_dir,
)

# Kept for the topic-drift proxy. Closed-class words carry no topic, so they are
# excluded before taking the most frequent terms.
_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "that", "this", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "there", "here", "what",
    "which", "who", "when", "where", "how", "why", "not", "no", "yes", "so",
    "very", "just", "well", "now", "then", "also", "about", "up", "out", "one",
    "all", "any", "some", "more", "most", "other", "than", "into", "over",
    "think", "know", "going", "get", "got", "said", "say", "says", "mr",
    "president", "question", "thank", "much",
}


def _top_content_words(words: list[str], k: int = 40) -> str:
    counts = Counter(w for w in words if w not in _STOP and len(w) > 3)
    return "|".join(w for w, _ in counts.most_common(k))


def conference_row(
    pc: PressConference,
    use_spacy: bool = True,
    segment: str | None = QA,
) -> dict[str, object]:
    """Feature row for one conference: speaker-side features plus context.

    ``segment`` defaults to spontaneous answers only. Pass ``None`` to include
    prepared remarks, which is useful for showing what difference they make but
    not for the trend analysis.
    """
    tr = pc.to_transcript(segment=segment)

    # Content units are Cookie Theft specific and meaningless here.
    fs = extract_features(
        tr, speaker=PRESIDENT, use_spacy=use_spacy,
        include_information_units=False,
    )
    row = dict(fs.values)

    pres_words = tr.words(PRESIDENT)
    row["n_unique_words"] = float(len(set(pres_words)))

    # Interviewer-side context. These are the covariates the whole analysis
    # turns on, so they are computed from the reporter turns directly rather
    # than inferred from the president's side.
    row.update({
        "speaker": pc.president,
        "conf_date": pc.conf_date.isoformat() if pc.conf_date else None,
        "title": pc.title,
        "url": pc.url,
        "source_file": Path(pc.source_path).name if pc.source_path else None,
        "n_questions": float(pc.n_questions),
        "question_words": float(pc.reporter_words),
        "mean_question_words": pc.mean_question_words,
        # answer_words counts spontaneous speech only, matching the features.
        # The prepared statement is reported separately so a change in how much
        # was read aloud shows up as a covariate instead of hiding in the
        # outcome.
        "answer_words": float(pc.qa_words),
        "opening_words": float(pc.opening_words),
        "opening_share": pc.opening_share,
        "total_president_words": float(pc.president_words),
        "n_qa_turns": float(len(pc.qa_turns)),
        "mean_answer_words": pc.mean_answer_words,
        "n_other_turns": float(len(pc.speaker_turns(OTHER))),
        "other_words": float(sum(t.n_words for t in pc.speaker_turns(OTHER))),
        "top_words": _top_content_words(pres_words),
    })
    return row


def build_presidential_dataset(
    cache_dir: str | Path,
    use_spacy: bool = True,
    min_president_words: int = 500,
    segment: str | None = QA,
    pattern: str = "*.html",
) -> pd.DataFrame:
    """Parse cached pages and return one row per conference.

    Conferences where the President spoke less than ``min_president_words``
    spontaneously are dropped. Short exchanges (a two-question doorstep, a joint
    appearance where someone else did the talking) make rate features unstable
    and are not comparable to a full news conference.

    The threshold counts Q&A words, not total words, because the features are
    built from Q&A. A conference that is a long prepared statement with three
    questions after it would otherwise pass on its statement length and then
    yield unstable features from very little spontaneous speech.
    """
    confs = parse_dir(cache_dir, pattern=pattern)
    if not confs:
        raise FileNotFoundError(f"no parseable pages under {cache_dir}")

    rows, skipped = [], 0
    for pc in confs:
        if pc.conf_date is None:
            skipped += 1
            continue
        spoken = pc.qa_words if segment == QA else pc.president_words
        if spoken < min_president_words:
            skipped += 1
            continue
        rows.append(conference_row(pc, use_spacy=use_spacy, segment=segment))

    if skipped:
        print(f"  skipped {skipped} conference(s): no date or under "
              f"{min_president_words} spontaneous presidential words")
    if not rows:
        raise ValueError("no usable conferences after filtering")

    df = pd.DataFrame(rows)
    return df.sort_values(["speaker", "conf_date"]).reset_index(drop=True)
