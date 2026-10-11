"""Generate synthetic APP-format pages that test the confound logic itself.

This does more than exercise the plumbing. It plants two known ground truths so
the analysis can be checked against them:

``Genuine Decline``  vocabulary diversity really falls over the term, while the
                     reporters' behaviour stays constant. The trend should
                     survive every specification.

``Spurious Decline`` the speaker never changes. Instead the reporters' questions
                     get longer over time, which shortens his answers, which
                     mechanically lowers raw unique-word counts. The trend
                     should appear under ``raw`` and die once answer length or
                     reporter behaviour is controlled.

That second case is Beckmann's objection to the Reagan analysis, reproduced on
data where the answer is known. If the pipeline flags Spurious Decline as
robust, the pipeline is wrong. It is much easier to trust a controlled analysis
of real transcripts after watching it correctly reject a planted artifact.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

_TEMPLATE = """<!DOCTYPE html>
<html><head><title>{title}</title></head><body>
<div class="field-ds-doc-title"><h1>{title}</h1></div>
<div class="field-docs-person">{president} 99th President of the United States: 1981 - 1989 {title}</div>
<div class="field-docs-start-date-time"><span class="date-display-single">{datestr}</span></div>
<div class="field-docs-content">
{paragraphs}
</div>
</body></html>
"""

# A broad pool for the speaker with an intact vocabulary.
_RICH = """budget deficit economy inflation employment negotiation treaty alliance
diplomacy legislation congress senate committee proposal amendment agriculture
manufacturing exports tariffs currency interest housing education healthcare
veterans infrastructure highways energy petroleum nuclear disarmament summit
ambassador sanctions humanitarian refugees drought harvest technology research
universities scholarship apprenticeship regulation deregulation antitrust
enforcement judiciary appointment confirmation testimony oversight subsidy
procurement contractor shipyard aerospace satellite telecommunications railways
immigration citizenship naturalization census districts referendum coalition
parliament chancellor minister delegation communique protocol ratification""".split()

# A narrowed pool, plus vague fillers, for the declining speaker.
_VAGUE = """thing things stuff something anything situation matter area problem
issue business way people place time point part number lot kind sort""".split()

_CONNECT = """well now look you know I think that we have to say the of and in on
it is are was were this these those there here for with about but so as they
our their very much many some any what which when where how why not no yes
going get got said say very quite rather perhaps certainly obviously""".split()


def _answer(rng: random.Random, n_words: int, richness: float) -> str:
    """Compose an answer with a given proportion of specific content words."""
    words = []
    while len(words) < n_words:
        r = rng.random()
        if r < richness * 0.30:
            words.append(rng.choice(_RICH))
        elif r < 0.30:
            words.append(rng.choice(_VAGUE))
        else:
            words.append(rng.choice(_CONNECT))
    text = " ".join(words)
    # Break into sentence-ish units so utterance measures are not degenerate.
    parts = text.split()
    out, i = [], 0
    while i < len(parts):
        step = rng.randint(9, 22)
        out.append(" ".join(parts[i:i + step]))
        i += step
    return ". ".join(out) + "."


def _question(rng: random.Random, n_words: int) -> str:
    words = [rng.choice(_CONNECT + _RICH) for _ in range(max(6, n_words))]
    return "Mr. President, " + " ".join(words) + "?"


def _conference_html(
    rng: random.Random,
    president: str,
    when: date,
    n_exchanges: int,
    answer_len: int,
    question_len: int,
    richness: float,
) -> str:
    paras = ["<p>THE PRESIDENT. Good afternoon. I have a short statement, and then "
             + _answer(rng, 60, richness) + "</p>"]
    for _ in range(n_exchanges):
        paras.append(f"<p>Q. {_question(rng, question_len)}</p>")
        ans = _answer(rng, max(30, int(rng.gauss(answer_len, answer_len * 0.18))),
                      richness)
        paras.append(f"<p>THE PRESIDENT. {ans}</p>")
        # Some answers run to a second paragraph, as real transcripts do.
        if rng.random() < 0.35:
            paras.append(f"<p>{_answer(rng, rng.randint(40, 90), richness)}</p>")
    paras.append("<p>[Laughter]</p>")
    return _TEMPLATE.format(
        title="The President's News Conference",
        president=president,
        datestr=when.strftime("%B %d, %Y"),
        paragraphs="\n".join(paras),
    )


def write_demo_pages(
    out_dir: str | Path,
    n_conferences: int = 32,
    seed: int = 11,
) -> Path:
    """Write synthetic APP-format pages for two speakers with known ground truth."""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("demo_*.html"):
        f.unlink()

    start = date(1981, 2, 10)

    for i in range(n_conferences):
        frac = i / max(1, n_conferences - 1)
        when = start + timedelta(days=int(frac * 7.5 * 365))

        # Genuine: vocabulary narrows; reporters behave consistently.
        (out / f"demo_genuine_{i:03d}.html").write_text(
            _conference_html(
                rng, "Genuine Decline", when,
                n_exchanges=rng.randint(11, 15),
                answer_len=int(rng.gauss(150, 12)),
                question_len=int(rng.gauss(28, 4)),
                richness=1.0 - 0.75 * frac,
            ),
            encoding="utf-8",
        )

        # Spurious: speaker constant; questions lengthen and answers shorten,
        # which drags raw vocabulary counts down with no change in the speaker.
        (out / f"demo_spurious_{i:03d}.html").write_text(
            _conference_html(
                rng, "Spurious Decline", when,
                n_exchanges=rng.randint(11, 15),
                answer_len=int(240 - 150 * frac + rng.gauss(0, 12)),
                question_len=int(18 + 55 * frac + rng.gauss(0, 4)),
                richness=0.85,
            ),
            encoding="utf-8",
        )

    return out


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/demo_app"
    p = write_demo_pages(target)
    print(f"wrote {len(list(p.glob('demo_*.html')))} synthetic APP pages to {p}")
