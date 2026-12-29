# Alzheimer Speech Markers: technical write-up

For a plain-language introduction, start with the [README](../README.md).

Detecting Alzheimer's disease from spontaneous speech, built around
interpretable clinical features rather than a black-box text classifier.

Input is CHAT-format transcripts of the Cookie Theft picture description task
(DementiaBank Pitt corpus). Output is a feature table, cross-validated scores, a
feature-group ablation, and per-feature group contrasts with effect sizes.

## Why this design

Language degrades early in Alzheimer's, often before standard cognitive tests
move. The specific pattern is well characterised: speech stays fluent and
grammatical while carrying steadily less information. Speakers substitute
pronouns and indefinite terms ("that thing", "the stuff") for specific nouns,
narrow their vocabulary, and produce more self-corrections and pauses.

Most published pipelines feed raw transcripts to a transformer and report an
accuracy. That works on one corpus and tells you nothing about mechanism, so it
neither transfers to a new corpus nor tells a clinician anything actionable.
This project inverts the priority: build the features that encode the known
mechanism, check they carry real signal, and only then ask whether a black-box
model adds anything on top.

Three things get taken seriously that usually do not:

**Content scoring.** `src/features/information_units.py` implements the Boston
Diagnostic Aphasia Examination content-unit scheme for the Cookie Theft
picture: a fixed inventory of subjects, places, objects and actions, scored
leniently on wording and strictly on structure (an action needs its agent and
predicate in the same utterance, and negation suppresses it). Content-unit
count, and especially units per 100 words, is one of the strongest single
discriminators in the literature, and unlike an embedding it means something.

**Length control.** Word count differs between groups and is the easiest thing
for a model to latch onto. Raw type-token ratio falls mechanically as a sample
gets longer, so a model using it can learn "controls talk more" while appearing
to measure language. Every lexical measure here is length-robust (MATTR,
Honore's R, Brunet's W), sample length is kept as an explicit feature so its
contribution is auditable, and the pipeline always fits a **length-only
baseline** that the real model has to beat.

**Participant grouping.** Pitt followed many participants across several annual
visits, so the same person appears in multiple files. Splitting by file leaks a
speaker's idiolect from train to test and inflates accuracy substantially. Every
split is a `StratifiedGroupKFold` grouped by participant id.

## Run it

Nothing here needs the real corpus to run. The synthetic generator produces
CHAT files in the Pitt format so the whole pipeline is exercisable immediately.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m src.data.make_demo_corpus data/demo
python tests/test_parser.py
python scripts/run_pipeline.py --corpus data/demo --out results/demo
```

Then, once you have DementiaBank access (see [DATA_ACCESS.md](../DATA_ACCESS.md)):

```bash
python scripts/run_pipeline.py --corpus data/raw/Pitt --out results/pitt
```

**The demo numbers are not results.** The generator writes the group
differences in by hand, so a classifier separates them trivially. A perfect AUC
there confirms the parser, features, splitting and metrics work end to end, and
confirms nothing about Alzheimer's disease.

## Layout

```
src/data/chat_parser.py            CHAT/TalkBank parser: annotation counts + clean words
src/data/make_demo_corpus.py       synthetic Pitt-format corpus for testing
src/features/information_units.py  BDAE Cookie Theft content scoring
src/features/linguistic.py         lexical, syntactic, emptiness, disfluency, timing
src/models/evaluate.py             grouped CV, ablation, contrasts, interpretation
src/presidential/                  the open-data track (see PRESIDENTIAL.md)
scripts/run_pipeline.py            Cookie Theft, end to end
scripts/run_presidential.py        press conferences, end to end
tests/test_parser.py               55 checks, mostly on the parser
tests/test_presidential.py         40 checks, incl. planted-artifact rejection
```

The parser is the load-bearing piece. CHAT annotation is dense and most of it is
signal: `[/]` is a repetition, `[//]` a retracing, `&uh` a filler, `(..)` a
pause, `xxx` unintelligible speech, `[: word]` a transcriber correction. All of
it is counted first and stripped second, so disfluency measures stay available
while lexical measures see clean text. Getting this wrong silently corrupts
every downstream number, which is why the tests concentrate there.

## Two tracks

**Cookie Theft (DementiaBank).** The main study. Needs controlled access, which
is granted to established researchers rather than to individuals, so a student
needs a supervisor to file the request. See [DATA_ACCESS.md](../DATA_ACCESS.md).

**Presidential press conferences.** A second study on fully public transcripts,
needing no agreement and no waiting. It reuses this feature layer to adjudicate
a live methodological dispute about whether Reagan's language declined during his
presidency, or whether the reported decline was an artifact of how reporters
questioned him. See [PRESIDENTIAL.md](../PRESIDENTIAL.md).

The second track exists because the first one is gated on institutional access.
It is not a consolation prize: the confound controls it required are the same
ones the Cookie Theft analysis needs, and the shared code is stronger for having
been used twice.

## Feature groups

| Group | Contents |
|---|---|
| `length` | word and utterance counts, mean and SD utterance length |
| `lexical` | MATTR, Honore's R, Brunet's W, hapax ratio, word length |
| `syntactic` | propositional idea density, pronoun/noun ratio, subordination |
| `emptiness` | indefinite terms, light verbs, content units per 100 words |
| `disfluency` | fillers, repetitions, retracings, pauses, trailing off |
| `content` | BDAE information units by category, and first-action position |
| `timing` | speech rate and mean utterance duration from media bullets |

POS-dependent features use spaCy when available and fall back to closed-class
word lists otherwise. The fallback is accurate for pronouns, determiners and
prepositions (effectively closed classes in English) and crude for content
words. `has_spacy` records which path ran, so runs are never silently
incomparable.

## Expected real-world performance

Transcript-only AD versus control on Pitt: roughly **0.80 to 0.88 AUC** in the
published literature. Treat anything above 0.95 as a leak and check participant
grouping first.

Report on the age-and-sex-matched ADReSS set rather than raw Pitt. The AD group
in Pitt is older, so part of any raw-Pitt result is demographic confound.

## Where the open problem is

Case versus control is a solved benchmark and a crowded one. The genuinely open
question is **predicting rate of future decline from baseline speech**. Pitt is
longitudinal, with participants recorded across multiple visits and MMSE
recorded at each, which makes the following tractable:

1. Extract features per visit, fit a per-participant MMSE trajectory.
2. Ask whether baseline speech features predict the slope, not just the level.
3. Test the cognitive reserve prediction directly: whether high-education
   participants decline faster once they cross the impairment threshold.

The parser already surfaces `mmse`, `age`, `education` and visit-bearing
filenames, so the data model supports this without changes. Longitudinal speech
data is thin everywhere, which is exactly why the question is still open.

## Limitations

- Information-unit scoring is lexical matching, not semantic parsing. It will
  miss a paraphrase that no synonym set anticipates, and the inventory is
  specific to the Cookie Theft picture.
- Idea density without spaCy is a suffix heuristic and should not be compared
  across runs with different tagging paths.
- Transcript pause markers depend on transcriber judgement. Signal-derived pause
  timing from the audio is more reliable; `librosa` and `soundfile` are in the
  requirements for that layer, which is not yet implemented.
- This is a research instrument. It is not a diagnostic and must not be
  presented as one.
