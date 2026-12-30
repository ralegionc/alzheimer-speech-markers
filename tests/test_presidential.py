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
    # to_transcript() defaults to spontaneous speech, so the pre-question
    # paragraph counts as prepared remarks and is excluded. See
    # test_opening_statement_separation for why that default is right.
    check("inflation" in pres_words, "spontaneous answer included")
    check("budget" not in pres_words,
          "pre-question remarks excluded from the default transcript")
    check("budget" in pc.to_transcript(segment=None).words(PRESIDENT),
          "prepared remarks available when explicitly requested")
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




def test_opening_statement_separation() -> None:
    """Prepared remarks must be split off from spontaneous answers."""
    print("prepared statement separation")
    from src.presidential.parse import OPENING, PRESIDENT, QA, parse_file, parse_html

    # Structural rule: everything before the first question is prepared.
    html = """<div class="field-docs-content">
    <p>THE PRESIDENT. I have a statement on the budget proposal.</p>
    <p>It continues here with more prepared material.</p>
    <p>Q. Mr. President, what about inflation?</p>
    <p>THE PRESIDENT. Inflation has moderated this year.</p>
    <p>Q. And unemployment?</p>
    <p>THE PRESIDENT. Unemployment is falling steadily.</p>
    </div>"""
    pc = parse_html(html)
    eq(len(pc.opening_turns), 1, "prepared remarks merged into one opening turn")
    eq(len(pc.qa_turns), 2, "two spontaneous answers")
    check("budget proposal" in pc.opening_turns[0].text, "statement text in opening")
    check(all("Inflation" in t.text or "Unemployment" in t.text
              for t in pc.qa_turns), "answers land in Q&A")
    check(pc.opening_words > 0 and pc.qa_words > 0, "both word counts populated")
    eq(pc.president_words, pc.opening_words + pc.qa_words,
       "segments partition the president's words")

    # A conference with no statement has no opening.
    html2 = """<div class="field-docs-content">
    <p>Q. Mr. President, a question to start?</p>
    <p>THE PRESIDENT. Here is my answer.</p>
    </div>"""
    pc2 = parse_html(html2)
    check(not pc2.has_opening, "no prepared remarks when questions come first")
    eq(len(pc2.qa_turns), 1, "the answer is spontaneous")

    # A spoken handoff ends the opening even without an intervening question,
    # and the sentence containing it stays in the prepared remarks.
    html3 = """<div class="field-docs-content">
    <p>THE PRESIDENT. A brief statement first.</p>
    <p>THE PRESIDENT. That is all I have, so I will take your questions.</p>
    <p>THE PRESIDENT. Something said after the handoff.</p>
    </div>"""
    pc3 = parse_html(html3)
    eq([t.segment for t in pc3.speaker_turns(PRESIDENT)],
       [OPENING, OPENING, QA],
       "handoff closes the opening for what follows, not for itself")

    # Features must be built from spontaneous speech only by default.
    tr_qa = pc.to_transcript()
    tr_all = pc.to_transcript(segment=None)
    check(len(tr_all.words(PRESIDENT)) > len(tr_qa.words(PRESIDENT)),
          "default transcript excludes prepared remarks")
    check("budget" not in tr_qa.words(PRESIDENT),
          "statement vocabulary absent from the default transcript")
    check("budget" in tr_all.words(PRESIDENT),
          "statement vocabulary present when explicitly requested")
    # Reporter turns survive either way: the covariates need the question side.
    check(len(tr_qa.words("INV")) > 0, "question side retained for covariates")

    # On the real fixture the opening is a substantial share, which is the
    # reason this separation matters at all.
    if FIXTURE.exists():
        real = parse_file(FIXTURE)
        check(real.opening_words > 100,
              f"real page has a real prepared statement ({real.opening_words} words)")
        check(real.qa_words > real.opening_words,
              "spontaneous speech is the larger part")
        check(0.0 < real.opening_share < 0.5,
              f"opening share plausible (got {real.opening_share:.2f})")


def test_dataset_uses_spontaneous_speech() -> None:
    print("dataset wiring for prepared remarks")
    import tempfile

    from src.presidential.dataset import build_presidential_dataset
    from src.presidential.make_demo_pages import write_demo_pages

    with tempfile.TemporaryDirectory() as td:
        write_demo_pages(td, n_conferences=10, seed=5)
        df = build_presidential_dataset(td, use_spacy=False)

        for col in ("opening_words", "opening_share", "total_president_words",
                    "answer_words", "n_qa_turns"):
            check(col in df.columns, f"{col} present in the table")

        # answer_words is the spontaneous count, so it must not exceed the total.
        check(bool((df["answer_words"] <= df["total_president_words"]).all()),
              "spontaneous words never exceed total words")
        check(bool((df["opening_words"] > 0).any()),
              "demo pages contain prepared statements to exclude")
        check(bool((df["answer_words"] > 0).all()),
              "every retained conference has spontaneous speech")


def test_conference_classification() -> None:
    print("conference kind classification")
    from src.presidential.discover import (
        JOINT, SOLO, SPECIAL, classify, read_manifest, write_manifest, Record,
    )

    cases = [
        ("The President's News Conference", SOLO),
        ("The President's News Conference in Toronto, Canada", SOLO),
        ("The President's News Conference on the Persian Gulf Crisis", SOLO),
        ("The President's News Conference Following the Houston Economic Summit", SOLO),
        ("The President's News Conference With President Mitterrand of France", JOINT),
        # The adjective is the trap: a bare "with president" pattern misses
        # "With French President", and those conferences then pool with the
        # solo ones.
        ("The President's News Conference With French President Francois Mitterrand",
         JOINT),
        ("Joint News Conference of the President and Prime Minister Brian Mulroney",
         JOINT),
        ("The President's News Conference With Soviet President Mikhail Gorbachev",
         JOINT),
        ("The President's News Conference With the Regional Reporters Association",
         SPECIAL),
        ("The President's News Conference Before Foreign Correspondents", SPECIAL),
    ]
    for title, want in cases:
        eq(classify(title), want, f"classify {title[:50]!r}")

    # Manifest round-trip, including the kind filter.
    import tempfile

    recs = [
        Record("https://x/a", "Jan 29, 1981", "A", SOLO, "reagan"),
        Record("https://x/b", "Feb 06, 1989", "B", JOINT, "bush"),
        Record("https://x/c", "Mar 07, 1989", "C", SOLO, "bush"),
    ]
    with tempfile.TemporaryDirectory() as td:
        path = write_manifest(recs, f"{td}/m.csv")
        eq(read_manifest(path, kinds={SOLO}), ["https://x/a", "https://x/c"],
           "kind filter selects only solo")
        eq(len(read_manifest(path)), 3, "no filter returns everything")


def test_topic_headings_and_named_reporters() -> None:
    """Editorial headings and named follow-up questioners."""
    print("topic headings / named reporters")
    from src.presidential.parse import (
        OTHER, PRESIDENT, QA, REPORTER, _is_topic_heading, parse_html,
    )

    # Headings are recognised by shape: short, unpunctuated, capitalised.
    for heading in ("The National Economy", "U.S. Relations with Iran",
                    "Reductions in Federal Spending"):
        check(_is_topic_heading(heading), f"heading detected: {heading!r}")
    for not_heading in ("Four o'clock.", "Well, I am not thinking of revenge.",
                        "THE PRESIDENT. Yes.", "Q. And unemployment?",
                        "I think that the United States will honor the "
                        "obligations it has entered into"):
        check(not _is_topic_heading(not_heading),
              f"speech not treated as a heading: {not_heading[:40]!r}")

    html = """<div class="field-docs-content">
    <p>The President. I have a brief opening statement.</p>
    <p>The National Economy</p>
    <p>Spending must come down, and we have begun that work today.</p>
    <p>Now I'll be happy to take your questions. Helen [Helen Thomas, United Press International].</p>
    <p>U.S. Relations with Iran</p>
    <p>Q. Mr. President, will your policy toward Iran be one of revenge?</p>
    <p>The President. I am certainly not thinking of revenge.</p>
    <p>Ms. Thomas. Could you follow up on the hostages?</p>
    <p>The President. We will honor our obligations.</p>
    <p>Mr. Speakes. That is all the time we have.</p>
    </div>"""
    pc = parse_html(html)

    eq(len(pc.headings), 2, "both editorial headings captured")
    check("The National Economy" in pc.headings, "heading recorded")
    all_text = " ".join(t.text for t in pc.turns)
    check("National Economy" not in all_text,
          "heading text kept out of every speaker's words")
    check("Relations with Iran" not in all_text,
          "second heading kept out of the turns")

    # A journalist introduced in brackets is a reporter on her follow-up, while
    # the press secretary is not.
    rep_attrs = [t.attribution for t in pc.speaker_turns(REPORTER) if t.attribution]
    oth_attrs = [t.attribution for t in pc.speaker_turns(OTHER)]
    check(any("Thomas" in a for a in rep_attrs),
          f"named journalist counted as a reporter (got {rep_attrs})")
    check(any("Speakes" in a for a in oth_attrs),
          f"press secretary stays a third party (got {oth_attrs})")

    # The President's words must contain neither the aide's nor the reporter's.
    pres = " ".join(t.text for t in pc.speaker_turns(PRESIDENT))
    check("time we have" not in pres, "aide speech not credited to the President")
    check("follow up on the hostages" not in pres,
          "reporter follow-up not credited to the President")

    # A question's opening clause must not be eaten as a false attribution.
    html2 = """<div class="field-docs-content">
    <p>Q. Mr. President, a first question?</p>
    <p>The President. An answer.</p>
    <p>Q. If I could just follow that up: what about the arms control report?</p>
    <p>The President. Another answer.</p>
    </div>"""
    pc2 = parse_html(html2)
    qs = pc2.speaker_turns(REPORTER)
    eq(len(qs), 2, "two questions parsed")
    check("If I could just follow that up" in qs[1].text,
          f"question clause retained, not stripped as a name (got {qs[1].text[:60]!r})")
    check(all(a is None or "follow" not in a.lower()
              for a in [q.attribution for q in qs]),
          "no question clause recorded as an attribution")


def main() -> int:
    for fn in (
        test_parse_real_page,
        test_turn_merging,
        test_speaker_variants,
        test_transcript_conversion,
        test_conference_classification,
        test_topic_headings_and_named_reporters,
        test_opening_statement_separation,
        test_dataset_uses_spontaneous_speech,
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
