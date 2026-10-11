"""Tests for the press-conference parser and the confound-control analysis.

Run with: python tests/test_presidential.py

The parser tests use a cached real page from the American Presidency Project
(tests/fixtures/), so they check behaviour against actual markup rather than
markup I imagined. The analysis tests check something stronger than "the code
runs": they assert that a deliberately planted artifact is correctly rejected
and a deliberately planted real trend is correctly kept. If those two ever swap,
the analysis is worthless no matter what it reports.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = ROOT / "tests" / "fixtures" / "app_news_conference_sample.html"

_checks = 0
_failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    global _checks
    _checks += 1
    if not cond:
        _failures.append(msg)
        print(f"  FAIL  {msg}")


def eq(actual, expected, msg: str) -> None:
    check(actual == expected, f"{msg}: expected {expected!r}, got {actual!r}")


# --- parser ------------------------------------------------------------------

def test_parse_real_page() -> None:
    print("parse real APP page")
    from src.presidential.parse import OTHER, PRESIDENT, REPORTER, parse_file

    if not FIXTURE.exists():
        print("  SKIP: fixture missing")
        return

    pc = parse_file(FIXTURE)
    eq(pc.president, "Dwight D. Eisenhower", "president name")
    eq(str(pc.conf_date), "1954-02-17", "conference date")
    check(pc.n_questions > 10, f"found reporter questions (got {pc.n_questions})")
    check(pc.president_words > 1000, f"president words (got {pc.president_words})")

    # An aide speaking must not be credited to the President. This is the bug
    # the fixture caught: "Mr. Hagerty: Four o'clock." was being merged into the
    # President's turn because the speaker pattern was case-sensitive.
    others = pc.speaker_turns(OTHER)
    check(len(others) >= 1, "aide turns detected as a separate speaker")
    if others:
        check(any("Hagerty" in (t.attribution or "") for t in others),
              "aide attributed by name")

    # Reporter attributions are captured and stripped from the question text.
    qs = pc.speaker_turns(REPORTER)
    check(any(t.attribution for t in qs), "at least one question has attribution")
    attributed = [t for t in qs if t.attribution]
    if attributed:
        check(not attributed[0].text.startswith(attributed[0].attribution),
              "attribution removed from question body")

    # Editorial interjections are not speech.
    check(not any(t.text.strip() in ("[Laughter]", "[Laughter.]") for t in pc.turns),
          "editorial interjections excluded")


def test_turn_merging() -> None:
    print("multi-paragraph turn merging")
    from src.presidential.parse import PRESIDENT, REPORTER, parse_html

    html = """<div class="field-docs-content">
    <p>THE PRESIDENT. First paragraph of the answer.</p>
    <p>Second paragraph, same answer, no speaker marker.</p>
    <p>Q. A question here?</p>
    <p>THE PRESIDENT. A new answer.</p>
    </div>"""
    pc = parse_html(html)
    eq(len(pc.turns), 3, "continuation merged rather than counted as a new turn")
    eq(pc.turns[0].speaker, PRESIDENT, "first turn is the president")
    check("Second paragraph" in pc.turns[0].text, "continuation text merged in")
    eq(pc.turns[1].speaker, REPORTER, "question parsed")
    eq(pc.turns[2].speaker, PRESIDENT, "marked turn starts a new turn")


def test_speaker_variants() -> None:
    print("speaker label variants")
    from src.presidential.parse import OTHER, PRESIDENT, REPORTER, parse_html

    html = """<div class="field-docs-content">
    <p>THE PRESIDENT. Answer one.</p>
    <p>The President: Answer two with colon form.</p>
    <p>Q Unmarked question form?</p>
    <p>Mr. Hagerty: An aide speaks.</p>
    <p>SECRETARY BAKER. A cabinet member speaks.</p>
    <p>Dr. Smith said something in ordinary prose.</p>
    </div>"""
    pc = parse_html(html)
    by = [t.speaker for t in pc.turns]
    eq(by[0], PRESIDENT, "caps president form")
    eq(by[1], PRESIDENT, "colon president form")
    eq(by[2], REPORTER, "bare Q form")
    eq(by[3], OTHER, "mixed-case aide with colon")
    eq(by[4], OTHER, "caps cabinet member")
    # Ordinary prose beginning with a title must not be read as a speaker label,
    # since that would silently reassign the sentence to a different speaker.
    check(pc.turns[-1].speaker == OTHER and "ordinary prose" in pc.turns[-1].text,
          "prose starting 'Dr. Smith said' stays with the current speaker")


def test_transcript_conversion() -> None:
    print("conversion to shared feature layer")
    from src.features.linguistic import extract_features
    from src.presidential.parse import PRESIDENT, parse_html

    html = """<div class="field-docs-content">
    <p>THE PRESIDENT. The budget deficit remains a serious economic problem.</p>
    <p>Q. What about inflation, Mr. President?</p>
    <p>THE PRESIDENT. Inflation has moderated considerably this year.</p>
    </div>"""
    pc = parse_html(html)
    tr = pc.to_transcript()

    pres_words = tr.words(PRESIDENT)
    check("budget" in pres_words, "president words extracted")
    check("inflation" in pres_words, "second answer included")
    # The reporter's words must stay out of the president's feature vector.
    check("what" not in pres_words or "mr" not in pres_words,
          "question text excluded from president words")

    fs = extract_features(tr, speaker=PRESIDENT, use_spacy=False,
                          include_information_units=False)
    check(fs.values["n_words"] > 0, "features computed")
    check(not any(k.startswith("iu_") for k in fs.values),
          "Cookie Theft content units suppressed for non-picture tasks")


# --- analysis ----------------------------------------------------------------

def test_planted_artifact_is_rejected() -> None:
    """The load-bearing test: a spurious trend must not be reported as robust."""
    print("planted artifact rejection (this is the important one)")
    import tempfile

    from src.presidential.dataset import build_presidential_dataset
    from src.presidential.longitudinal import (
        add_context_covariates, describe_confounds, fit_trends,
    )
    from src.presidential.make_demo_pages import write_demo_pages

    with tempfile.TemporaryDirectory() as td:
        write_demo_pages(td, n_conferences=30, seed=3)
        df = build_presidential_dataset(td, use_spacy=False)
        df = add_context_covariates(df)

        eq(df["speaker"].nunique(), 2, "two synthetic speakers parsed")

        # The confound detector should flag the reporter-side drift that was
        # planted for the spurious speaker, and only for that speaker.
        conf = describe_confounds(df)
        spur_q = conf[(conf["speaker"] == "Spurious Decline")
                      & (conf["confound"] == "question_words")]
        gen_q = conf[(conf["speaker"] == "Genuine Decline")
                     & (conf["confound"] == "question_words")]
        check(not spur_q.empty and bool(spur_q["trends"].iloc[0]),
              "reporter drift detected for the spurious speaker")
        check(not gen_q.empty and not bool(gen_q["trends"].iloc[0]),
              "no reporter drift claimed for the genuine speaker")

        rob = fit_trends(df, min_conferences=8).robustness()
        check(not rob.empty, "robustness table produced")

        def row(speaker: str, feature: str):
            r = rob[(rob["speaker"] == speaker) & (rob["feature"] == feature)]
            return None if r.empty else r.iloc[0]

        # n_unique_words is the measure the real dispute is about. For the
        # spurious speaker it must look significant raw and fail once answer
        # length is controlled.
        s = row("Spurious Decline", "n_unique_words")
        if s is not None:
            check(not bool(s["robust"]),
                  "spurious unique-word trend must NOT be reported as robust")
            check("+length" not in str(s["surviving_specs"]),
                  "spurious unique-word trend must die under length control")

        # A length-robust measure should not have been fooled in the first place.
        m = row("Spurious Decline", "mattr_50")
        if m is not None:
            check(not bool(m["robust"]),
                  "MATTR must not show a robust trend for a speaker who did not change")

        # The genuine speaker's vocabulary narrowing must survive every spec.
        g = row("Genuine Decline", "mattr_50")
        if g is not None:
            check(bool(g["robust"]),
                  "genuine MATTR decline must survive all specifications")
        gi = row("Genuine Decline", "indefinite_rate")
        if gi is not None:
            check(bool(gi["robust"]),
                  "genuine rise in indefinite terms must survive all specifications")


def test_fdr_tolerates_undefined_tests() -> None:
    print("FDR with non-finite p-values")
    import numpy as np
    import pandas as pd

    from src.presidential.longitudinal import _add_bh_fdr

    df = pd.DataFrame({
        "feature": ["a", "b", "c", "d"],
        "p": [0.0001, 0.20, 0.60, np.nan],
    })
    out = _add_bh_fdr(df, "p")
    # A single NaN previously propagated through the cumulative minimum and
    # voided every result, which silently reported nothing as significant.
    check(bool(out.loc[out["feature"] == "a", "significant_fdr_05"].iloc[0]),
          "a strong result survives FDR despite a NaN elsewhere")
    check(bool(out["p_fdr"].notna().sum() == 3), "three finite corrected values")
    check(not bool(out.loc[out["feature"] == "d", "significant_fdr_05"].iloc[0]),
          "undefined test is not called significant")


def test_politeness_guard() -> None:
    print("fetcher politeness guard")
    from src.presidential.fetch import PolitenessError, fetch_documents

    for ua, label in [
        ("SET-ME/0.1 (contact: YOUR-EMAIL@example.org)", "placeholder user agent"),
        ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120", "browser user agent"),
    ]:
        try:
            fetch_documents(["/documents/x"], user_agent=ua, verbose=False)
            check(False, f"{label} should be refused")
        except PolitenessError:
            check(True, f"{label} refused")
        except Exception as e:
            check(False, f"{label}: expected PolitenessError, got {type(e).__name__}")

    # Sub-robots crawl delay must also be refused.
    try:
        fetch_documents(["/documents/x"], user_agent="proj/0.1 (me@example.org)",
                        delay=1.0, verbose=False)
        check(False, "delay below Crawl-delay should be refused")
    except PolitenessError:
        check(True, "delay below Crawl-delay refused")
    except Exception as e:
        check(False, f"delay guard: expected PolitenessError, got {type(e).__name__}")


def main() -> int:
    for fn in (
        test_parse_real_page,
        test_turn_merging,
        test_speaker_variants,
        test_transcript_conversion,
        test_fdr_tolerates_undefined_tests,
        test_politeness_guard,
        test_planted_artifact_is_rejected,
    ):
        fn()

    print(f"\n{_checks - len(_failures)}/{_checks} checks passed")
    if _failures:
        print(f"{len(_failures)} FAILURE(S)")
        for f in _failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
