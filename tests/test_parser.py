"""Tests for the CHAT parser and feature extraction.

Run with: python tests/test_parser.py   (or pytest tests/)

The parser tests are the ones worth keeping strict. Every feature and every
metric downstream is a function of its output, so a silent change in how
annotation is stripped would move published numbers with no visible cause.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.chat_parser import parse_cha  # noqa: E402
from src.features.information_units import score_information_units  # noqa: E402
from src.features.linguistic import extract_features, mattr  # noqa: E402

NAK = "\x15"

HEADER = [
    "@Begin",
    "@Languages:\teng",
    "@Participants:\tPAR Participant, INV Investigator",
    "@ID:\teng|Pitt|PAR|67;3.|female|ProbableAD|||Participant|14|22|",
    "@ID:\teng|Pitt|INV|||||Investigator|||",
]


def write_cha(par_lines: list[str], header: list[str] | None = None) -> str:
    lines = list(header or HEADER)
    lines += [f"*PAR:\t{b}" for b in par_lines]
    lines.append("@End")
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".cha", delete=False, encoding="utf-8"
    )
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    return tmp.name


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


def close(actual: float, expected: float, msg: str, tol: float = 1e-6) -> None:
    check(abs(actual - expected) < tol,
          f"{msg}: expected {expected}, got {actual}")


# --- metadata ----------------------------------------------------------------

def test_metadata() -> None:
    print("metadata")
    tr = parse_cha(write_cha(["the boy takes a cookie ."]))
    eq(tr.group, "ProbableAD", "group")
    eq(tr.label, 1, "label for ProbableAD")
    close(tr.age, 67.25, "age 67;3. -> 67.25")
    eq(tr.sex, "female", "sex")
    eq(tr.education, 14.0, "education")
    eq(tr.mmse, 22.0, "mmse from custom field")

    ctrl_header = [h.replace("ProbableAD", "Control") for h in HEADER]
    eq(parse_cha(write_cha(["ok ."], ctrl_header)).label, 0, "label for Control")

    # An out-of-scope group must yield None, not a silent 0.
    mci_header = [h.replace("ProbableAD", "MCI") for h in HEADER]
    eq(parse_cha(write_cha(["ok ."], mci_header)).label, None, "label for MCI")


# --- annotation stripping ----------------------------------------------------

def test_repetition_and_retracing() -> None:
    print("repetition / retracing")
    tr = parse_cha(write_cha(["the the [/] boy is ."]))
    u = tr.speaker_utterances()[0]
    eq(u.words, ["the", "boy", "is"], "word-level repetition removed")
    eq(u.n_repetitions, 1, "repetition counted")

    tr = parse_cha(write_cha(["<the boy> [/] the boy runs ."]))
    u = tr.speaker_utterances()[0]
    eq(u.words, ["the", "boy", "runs"], "scoped repetition removed")
    eq(u.n_repetitions, 1, "scoped repetition counted")

    tr = parse_cha(write_cha(["he is [//] she is here ."]))
    u = tr.speaker_utterances()[0]
    eq(u.words, ["he", "she", "is", "here"], "retracing removes only marked token")
    eq(u.n_retracings, 1, "retracing counted")
    eq(u.n_repetitions, 0, "[//] must not count as a repetition")


def test_fillers_events_pauses() -> None:
    print("fillers / events / pauses")
    u = parse_cha(write_cha(["&uh the &um boy &=laughs fell ."])).speaker_utterances()[0]
    eq(u.words, ["the", "boy", "fell"], "fillers and events stripped")
    eq(u.n_fillers, 2, "two fillers counted, event excluded")

    u = parse_cha(write_cha(["the (.) boy (...) fell (2.5) down ."])).speaker_utterances()[0]
    eq(u.words, ["the", "boy", "fell", "down"], "pause markers stripped")
    eq(u.n_pauses, 3, "three pauses counted")
    eq(u.n_short_pauses, 1, "one short pause")
    eq(u.n_long_pauses, 2, "(...) and (2.5) are long")


def test_unintelligible_and_replacement() -> None:
    print("unintelligible / replacement")
    u = parse_cha(write_cha(["the xxx boy xxx ."])).speaker_utterances()[0]
    eq(u.words, ["the", "boy"], "xxx excluded from words")
    eq(u.n_unintelligible, 2, "unintelligible counted")

    u = parse_cha(write_cha(["the boy is fallin [: falling] down ."])).speaker_utterances()[0]
    eq(u.words, ["the", "boy", "is", "falling", "down"],
       "replacement keeps intended form only")

    u = parse_cha(write_cha(["(be)cause he fell ."])).speaker_utterances()[0]
    eq(u.words, ["because", "he", "fell"], "omitted-letter parens restored")


def test_terminators_and_timing() -> None:
    print("terminators / timing")
    u = parse_cha(write_cha(["and then he +..."])).speaker_utterances()[0]
    eq(u.trailing_off, True, "trailing off detected")
    eq(u.words, ["and", "then", "he"], "terminator not a word")

    u = parse_cha(write_cha([f"the boy fell . {NAK}1000_4000{NAK}"])).speaker_utterances()[0]
    eq(u.start_ms, 1000, "timestamp start")
    eq(u.end_ms, 4000, "timestamp end")
    eq(u.duration_ms, 3000, "duration")
    eq(u.words, ["the", "boy", "fell"], "timestamp not a word")


def test_speaker_separation_and_continuation() -> None:
    print("speaker separation / continuation lines")
    lines = list(HEADER) + [
        "*INV:\ttell me what you see .",
        "*PAR:\ta boy on a stool",
        "\tand a girl beside him .",
        "%mor:\tdet|a n|boy",
        "@End",
    ]
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".cha", delete=False,
                                      encoding="utf-8")
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    tr = parse_cha(tmp.name)
    eq(len(tr.speaker_utterances("PAR")), 1, "continuation joined, not a new utterance")
    eq(tr.words("PAR"),
       ["a", "boy", "on", "a", "stool", "and", "a", "girl", "beside", "him"],
       "continuation content included")
    eq(len(tr.speaker_utterances("INV")), 1, "investigator kept separately")
    check("tell" not in tr.words("PAR"), "investigator speech excluded from PAR words")


# --- information units -------------------------------------------------------

def test_information_units() -> None:
    print("information units")
    iu = score_information_units([
        ["the", "boy", "is", "taking", "a", "cookie", "from", "the", "jar"],
        ["the", "mother", "is", "washing", "the", "dishes", "at", "the", "sink"],
        ["the", "water", "is", "overflowing", "onto", "the", "floor"],
    ])
    check(iu.present["subj_boy"], "boy detected")
    check(iu.present["subj_woman"], "mother counts as woman")
    check(iu.present["obj_cookie"], "cookie detected")
    check(iu.present["act_boy_taking_cookie"], "boy-taking-cookie action")
    check(iu.present["act_woman_washing_dishes"], "woman-washing action")
    check(iu.present["act_water_overflowing"], "water-overflowing action")
    check(not iu.present["subj_girl"], "girl not hallucinated")

    # An action needs its required object, not just agent plus predicate.
    iu2 = score_information_units([["the", "boy", "is", "taking", "his", "time"]])
    check(not iu2.present["act_boy_taking_cookie"],
          "action requires the cookie/jar object")

    # Negation suppresses an action.
    iu3 = score_information_units([
        ["she", "is", "not", "washing", "the", "dishes"]])
    check(not iu3.present["act_woman_washing_dishes"],
          "negated action not counted")

    # Efficiency is a rate, so a padded narrative scores lower.
    lean = score_information_units([["boy", "takes", "cookie", "from", "jar"]])
    padded = score_information_units([
        ["boy", "takes", "cookie", "from", "jar"] + ["well"] * 45])
    check(padded.n_total == lean.n_total, "padding does not change unit count")
    check(padded.efficiency < lean.efficiency, "padding lowers efficiency")


# --- length robustness -------------------------------------------------------

def test_mattr_is_length_stable() -> None:
    print("MATTR length stability")
    import random

    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(80)]
    short = [rng.choice(vocab) for _ in range(120)]
    long = short + [rng.choice(vocab) for _ in range(600)]

    ttr_short = len(set(short)) / len(short)
    ttr_long = len(set(long)) / len(long)
    check(ttr_short - ttr_long > 0.2,
          f"raw TTR should fall sharply with length ({ttr_short:.2f} -> {ttr_long:.2f})")

    m_short, m_long = mattr(short, 50), mattr(long, 50)
    check(abs(m_short - m_long) < 0.06,
          f"MATTR should be stable ({m_short:.3f} vs {m_long:.3f})")


def test_features_on_empty_and_tiny() -> None:
    print("degenerate inputs")
    tr = parse_cha(write_cha(["xxx ."]))
    fs = extract_features(tr, use_spacy=False)
    eq(fs.values["n_words"], 0.0, "all-unintelligible utterance yields zero words")
    check(all(isinstance(v, (int, float)) for v in fs.values.values()),
          "no non-numeric feature values on empty input")

    fs = extract_features(parse_cha(write_cha(["the boy ."])), use_spacy=False)
    check(fs.values["n_words"] == 2, "tiny sample still parses")
    check(0 <= fs.values["mattr_50"] <= 1, "MATTR in range on tiny sample")
    check(fs.values["honore_r"] >= 0, "Honore statistic finite on tiny sample")


def test_disfluency_rates_are_normalised() -> None:
    print("disfluency normalisation")
    base = ["&uh the boy is on the stool ."]
    doubled = base * 2
    f1 = extract_features(parse_cha(write_cha(base)), use_spacy=False).values
    f2 = extract_features(parse_cha(write_cha(doubled)), use_spacy=False).values
    close(f1["filler_rate"], f2["filler_rate"],
          "filler rate per 100 words invariant to repeating the sample", tol=1e-9)
    check(f2["n_words"] == 2 * f1["n_words"], "word count did double")


def main() -> int:
    for fn in (
        test_metadata,
        test_repetition_and_retracing,
        test_fillers_events_pauses,
        test_unintelligible_and_replacement,
        test_terminators_and_timing,
        test_speaker_separation_and_continuation,
        test_information_units,
        test_mattr_is_length_stable,
        test_features_on_empty_and_tiny,
        test_disfluency_rates_are_normalised,
    ):
        fn()

    print(f"\n{_checks - len(_failures)}/{_checks} checks passed")
    if _failures:
        print(f"{len(_failures)} FAILURE(S)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
